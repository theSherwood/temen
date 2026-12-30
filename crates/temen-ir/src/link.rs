//! Static linking, import resolution, PIC unit layout, and runtime unit loading (`#3490`).
//!
//! Re-exported at the crate root so callers continue to use `temen_ir::*`.

use alloc::format;
use alloc::string::{String, ToString};
#[cfg(test)]
use alloc::vec;
use alloc::vec::Vec;

use crate::{
    cap_id, data_funcref_targets, import_slot_mut, trap_func, CapCall, Data, DataExport,
    DataFuncref, DataPtr, DataPtrTarget, DebugInfo, Export, Field, Func, FuncIdx, FuncName,
    FuncType, IfaceOp, ImplExport, Import, ImportShape, Inst, Loc, Memory, Module, Terminator,
    TypeDef, TypeEntry, TypeId, VarInfo, VarLoc, GLOBAL_SCOPE, HEAP_BASE_SYM, POWERBOX_STACK_ALIGN,
    POWERBOX_STACK_RESERVE, TLS_END_SYM, TLS_IMAGE_SYM, TLS_ROOT_SYM,
};
#[cfg(test)]
use crate::{powerbox_entry_sp, ImportMode, ValType};

/// A capability binding resolved from an import name at link time (§7 / DESIGN.md §22): the
/// concrete interface `type_id` and operation `op` a name bound to. Returned by the resolver
/// passed to [`resolve_imports_with`] (as [`Resolved::Cap`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ResolvedCap {
    pub type_id: u32,
    pub op: u32,
}

/// The reference **powerbox ABI**: the standard `name → (type_id, op)` binding an import name
/// resolves to when a host binds a manifest module's slots (IMPORTS.md §2.1). One definition, shared
/// by every host that offers the §3e powerbox — the native runner, the browser cdylib and the
/// debugger used to keep hand-written twins of this table, and a divergence between them meant the
/// *same guest* bound different capabilities per host (#912; the class INVARIANTS #9 bans).
///
/// Names are the bare operation names (no `__vm_` prefix); the capability **handle** is chosen by
/// the host from what it actually granted ([`PowerboxHandles::bind`]), never by this policy — so two
/// names can share an interface and differ only by which handle their slots bind (`write`/`read` are
/// both `Stream`, bound to stdout vs stdin). This is the vocabulary the bundled toolchain agrees on;
/// a *different* host binds these (or entirely new) names to its own capabilities through the §7
/// late binding instead.
pub fn default_cap_resolver(name: &str) -> Option<ResolvedCap> {
    let (type_id, op): (u32, u32) = match name {
        // Stream — the *handle* (stdout/stdin/stderr) selects the endpoint. `write` and `stderr` are
        // both write (op 1); the binding uses the name to pick stdout vs the stderr handle.
        "write" => (cap_id::STREAM, 1),
        "read" => (cap_id::STREAM, 0),
        "stderr" => (cap_id::STREAM, 1),
        // The frontend's *raw*-stream builtins (`__vm_stream_write`/`__vm_stream_read` →
        // `call.sym "stream_write"/"stream_read"`, chibicc `codegen_ir.c`). Exact aliases of
        // `write`/`read`: same interface, same op, same stdout/stdin handle (`PowerboxHandles::bind`
        // keys off `(type_id, op)`), so they carry no authority those two don't already have. They
        // exist because a libc that *defines* fd-dispatching `write`/`read` shadows the fd-less
        // builtins of those names, and then needs a distinct spelling to reach stdout/stdin without
        // recursing into its own definition.
        "stream_write" => (cap_id::STREAM, 1),
        "stream_read" => (cap_id::STREAM, 0),
        // Exit (noreturn).
        "exit" => (cap_id::EXIT, 0),
        // Memory management (§3e/§4).
        "vm_map" => (cap_id::ADDRESS_SPACE, 0),
        "vm_unmap" => (cap_id::ADDRESS_SPACE, 1),
        "vm_protect" => (cap_id::ADDRESS_SPACE, 2),
        "vm_page_size" => (cap_id::ADDRESS_SPACE, 3),
        "vm_map_any" => (cap_id::ADDRESS_SPACE, 5),
        // AddressSpace / SharedRegion aliasing (§13/§14).
        "vm_region_create" => (cap_id::ADDRESS_SPACE, 4),
        "vm_region_map" => (cap_id::SHARED_REGION, 0),
        "vm_region_unmap" => (cap_id::SHARED_REGION, 1),
        "vm_region_page_size" => (cap_id::SHARED_REGION, 3),
        "vm_region_close" => (cap_id::SHARED_REGION, 4),
        "vm_region_map_any" => (cap_id::SHARED_REGION, 9),
        // Guest-driven JIT (§22).
        "vm_jit_compile" => (cap_id::JIT, 0),
        "vm_jit_compile_linked" => (cap_id::JIT, 5),
        "vm_jit_invoke2" => (cap_id::JIT, 1),
        "vm_jit_release" => (cap_id::JIT, 2),
        "vm_jit_install" => (cap_id::JIT, 3),
        "vm_jit_uninstall" => (cap_id::JIT, 4),
        "vm_jit_unit_info" => (cap_id::JIT, 6),
        "vm_jit_compact" => (cap_id::JIT, 8),
        _ => return None,
    };
    Some(ResolvedCap { type_id, op })
}

/// Expected `(param_range, result_range)` arities for canonical built-in capability ops
/// resolved by [`default_cap_resolver`] (and `clock`), used to reject retained C-ABI
/// function-symbol imports carrying a leading data-SP parameter (`#1524`, Invariant #15).
///
/// Returns `None` for ops with open/variadic signatures (e.g. `Jit.invoke`, op 1).
pub fn canonical_op_arity(type_id: u32, op: u32) -> Option<((usize, usize), (usize, usize))> {
    match (type_id, op) {
        (cap_id::STREAM, 0 | 1) => Some(((2, 2), (1, 1))),
        (cap_id::STREAM, 2) => Some(((0, 0), (0, 0))),
        (cap_id::EXIT, 0) => Some(((1, 1), (0, 0))),
        (cap_id::CLOCK, 0) => Some(((0, 0), (1, 1))),
        (cap_id::ADDRESS_SPACE, 0) => Some(((3, 3), (1, 1))), // map(off, len, prot) -> i64
        (cap_id::ADDRESS_SPACE, 1) => Some(((2, 2), (1, 1))), // unmap(off, len) -> i64
        (cap_id::ADDRESS_SPACE, 2) => Some(((3, 3), (1, 1))), // protect(off, len, prot) -> i64
        (cap_id::ADDRESS_SPACE, 3) => Some(((0, 0), (1, 1))), // page_size() -> i64
        (cap_id::ADDRESS_SPACE, 4) => Some(((1, 1), (1, 1))), // create_region(len) -> h
        (cap_id::ADDRESS_SPACE, 5) => Some(((3, 3), (1, 1))), // map_any(len, align, prot) -> off
        (cap_id::SHARED_REGION, 0) => Some(((4, 4), (1, 1))), // map(win_off, reg_off, len, prot)
        (cap_id::SHARED_REGION, 1) => Some(((2, 2), (1, 1))), // unmap(win_off, len)
        (cap_id::SHARED_REGION, 2 | 3 | 4 | 6 | 7) => Some(((0, 0), (1, 1))),
        (cap_id::SHARED_REGION, 5) => Some(((2, 2), (1, 1))), // post(off, badge)
        (cap_id::SHARED_REGION, 8) => Some(((5, 5), (1, 1))), // notify_and_wait(...)
        (cap_id::SHARED_REGION, 9) => Some(((3, 4), (1, 1))), // map_any(reg_off, len, prot[, rep])
        (cap_id::JIT, 0) => Some(((2, 2), (1, 1))),           // compile(ir_ptr, ir_len)
        (cap_id::JIT, 2..=4) => Some(((1, 1), (1, 1))),       // release / install / uninstall
        (cap_id::JIT, 5 | 6) => Some(((4, 4), (1, 1))),       // compile_linked / unit_info
        (cap_id::JIT, 7) => Some(((3, 3), (1, 1))),           // link_library(code_h, sym_ptr, len)
        (cap_id::JIT, 8) => Some(((0, 0), (1, 1))),           // compact()
        _ => None,
    }
}

/// True if a flat `ImportShape::Func(ty_idx)` signature is compatible with `(type_id, op)`'s
/// canonical arity (or if the op has no pinned fixed arity).
pub fn canonical_op_arity_matches(
    shape: ImportShape,
    types: &[TypeEntry],
    type_id: u32,
    op: u32,
) -> bool {
    let (ImportShape::Func(t), Some(((min_p, max_p), (min_r, max_r)))) =
        (shape, canonical_op_arity(type_id, op))
    else {
        return true;
    };
    matches!(
        types.get(t as usize),
        Some(TypeEntry::Func(ft))
            if (min_p..=max_p).contains(&ft.params.len())
                && (min_r..=max_r).contains(&ft.results.len())
    )
}

/// The handles a host granted for the canonical powerbox, in [`POWERBOX_CAP_NAMES`] order. The five
/// of the §3e prefix are mandatory (`temen_interp::Host::grant_powerbox_prefix` grants exactly
/// those); `jit` and `stderr` are `None` for a host that does not grant them, and an import naming
/// one it did not grant is left **unbound** — fail-closed at dispatch, never silently bound to the
/// wrong endpoint.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PowerboxHandles {
    pub stdout: i32,
    pub stdin: i32,
    pub exit: i32,
    pub memory: i32,
    pub addrspace: i32,
    pub jit: Option<i32>,
    pub stderr: Option<i32>,
}

impl PowerboxHandles {
    /// The §3e prefix alone (`[stdout, stdin, exit, memory, addrspace]`, the grant order of
    /// `POWERBOX_CAP_NAMES[..5]`), with no `jit`/`stderr`.
    pub fn prefix([stdout, stdin, exit, memory, addrspace]: [i32; 5]) -> PowerboxHandles {
        PowerboxHandles {
            stdout,
            stdin,
            exit,
            memory,
            addrspace,
            jit: None,
            stderr: None,
        }
    }

    /// Bind one manifest import: the capability `name` denotes **and** the handle this host granted
    /// for it. `None` ⇒ leave the slot unbound (a dispatch through it is a fail-closed `CapFault`):
    /// an unknown name, a dynamic-mode-only interface (`SharedRegion` is minted at runtime, never a
    /// manifest slot), or a capability this host chose not to grant.
    pub fn bind(&self, name: &str) -> Option<(ResolvedCap, i32)> {
        let cap = default_cap_resolver(name)?;
        // `write` and `stderr` are both `Stream` write (op 1), so op alone cannot break the tie —
        // only the name can.
        let handle = if name == "stderr" {
            self.stderr?
        } else {
            match (cap.type_id, cap.op) {
                (cap_id::STREAM, 1) => self.stdout,
                (cap_id::STREAM, _) => self.stdin,
                (cap_id::EXIT, _) => self.exit,
                // One kind post-§4 (op-keyed like Stream): the vm_map family (ops 0–3 and 5
                // `vm_map_any`) binds the whole-window grant; region_create binds the sized one.
                (cap_id::ADDRESS_SPACE, 0..=3 | 5) => self.memory,
                (cap_id::ADDRESS_SPACE, _) => self.addrspace,
                (cap_id::JIT, _) => self.jit?,
                _ => return None,
            }
        };
        Some((cap, handle))
    }
}

/// What an import **name** binds to when [`resolve_imports_with`] lowers it — **link-time symbol
/// resolution** (IMPORTS.md §2.5: the linker legitimately produces new module bytes; the runtime
/// never rewrites — a manifest module's imports bind to slots at instantiation instead). The §7
/// capability case (`Cap`) is the host-ABI binding a guest loader's symbol table can deliver;
/// `Func` is the **compile-time (static) linking** case — the name resolved to a concrete
/// function index, so the call lowers to a direct [`Inst::Call`]. (A data-symbol binding —
/// lowering to a constant window offset — is a natural follow-up.)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Resolved {
    /// A host capability: lower to a `call.cap` on the import's handle operand (§7).
    Cap(ResolvedCap),
    /// Another function in the **same** linked module (by index): lower to a direct `call`. The
    /// static-linking case — a symbol resolved to a function merged into this module at link time.
    Func(FuncIdx),
    /// A function reached through the shared `call.dyn` **table slot** (the *dynamic*-linking
    /// case): lower to `call.dyn <slot>`, so a separately-compiled unit can call a function it
    /// doesn't share an index space with (e.g. a plugin calling the host program it was loaded into).
    /// The import's handle operand must be a `ConstI32` placeholder — it is patched to `slot` and
    /// reused as the `call.dyn` index (a 1:1 rewrite, no value renumbering).
    Slot(u32),
}

impl From<ResolvedCap> for Resolved {
    fn from(c: ResolvedCap) -> Self {
        Resolved::Cap(c)
    }
}

/// Why [`resolve_imports_with`] failed (fail-closed: a missing/garbled import never silently
/// becomes a no-op or a wrong call).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ImportError {
    /// The resolver returned no binding for this import name.
    Unresolved(String),
    /// A `CallImport` referenced an import index past the module's [`Module::imports`].
    BadImportIndex(u32),
    /// A [`Resolved::Slot`] binding had a handle operand that is **not** a `ConstI32` placeholder
    /// (the frontend must emit one for these imports, since resolution patches it to the
    /// `call.dyn` slot index).
    SlotHandleNotConst,
}

/// The **link-time** §7 symbol-resolution pass (IMPORTS.md §2.5: this survives in the linker
/// only — [`link`], `compile_linked` — which legitimately produces new module bytes;
/// instantiation never rewrites). A name may bind to a host capability ([`Resolved::Cap`] →
/// `call.cap` on the placeholder's handle operand — per-call-site-handle *dynamic* dispatch),
/// another function in the linked module ([`Resolved::Func`] → a direct `call`), or a
/// `call.dyn` table slot ([`Resolved::Slot`]). `Func` is the compile-time (static)
/// linking step the in-window loader builds on. Each [`Inst::CallSym`] rewrites **1:1** (no
/// value renumbering) — a `Func` binding drops the unused handle operand. Fails closed on an
/// unresolved name, so a missing symbol surfaces at link, never as a silent miscompile. The
/// result is symbol-free (verifier/both backends accept it; the linked module is re-verified —
/// and a surviving `CallSym` is itself a verify error, so nothing unresolved slips through).
pub fn resolve_imports_with(
    module: &Module,
    mut resolve: impl FnMut(&str) -> Option<Resolved>,
) -> Result<Module, ImportError> {
    // Resolve each declared import once, up front (so a name binds consistently and a
    // missing one fails before any rewriting).
    let bound: Vec<Resolved> = module
        .imports
        .iter()
        .map(|imp| resolve(&imp.name).ok_or_else(|| ImportError::Unresolved(imp.name.clone())))
        .collect::<Result<_, _>>()?;
    let mut out = module.clone();
    let fn_results: Vec<usize> = out.funcs.iter().map(|f| f.results.len()).collect();
    // Snapshot imports and types so `result_count` and `CallSym` signature resolution can read
    // them while `out.funcs` is mutably borrowed below.
    let imports = out.imports.clone();
    let types = out.types.clone();
    for f in &mut out.funcs {
        // Map each flat ValIdx to its defining index in `f.insts` (block params -> `None`).
        let mut def_of: Vec<Option<usize>> = Vec::new();
        for b in &f.blocks {
            def_of.resize(def_of.len() + b.params.len(), None);
            for idx in b.insts.range() {
                for _ in 0..f.insts[idx].result_count(&fn_results, &imports, &types) {
                    def_of.push(Some(idx));
                }
            }
        }
        for bi in 0..f.blocks.len() {
            let span = f.blocks[bi].insts;
            for i in span.range() {
                let (import, handle, args) = match f.insts[i] {
                    Inst::CallSym {
                        import,
                        handle,
                        args,
                    } => (import, handle, args),
                    _ => continue,
                };
                let bind = *bound
                    .get(import as usize)
                    .ok_or(ImportError::BadImportIndex(import))?;
                let sig = crate::import_op_sig_idx(&imports, &types, import, 0)
                    .map(|(t, _)| t)
                    .ok_or(ImportError::BadImportIndex(import))?;
                let replacement = match bind {
                    Resolved::Cap(cap) => {
                        let idx = f.push_cap_call(CapCall {
                            type_id: cap.type_id,
                            op: cap.op,
                            handle,
                            args,
                        });
                        Inst::CapCall { sig, idx }
                    }
                    Resolved::Func(func) => Inst::Call { func, args },
                    Resolved::Slot(slot) => {
                        patch_placeholder(&mut f.insts, &def_of, handle, slot as i32)?;
                        Inst::CallIndirect {
                            ty: sig,
                            idx: handle,
                            args,
                        }
                    }
                };
                f.insts[i] = replacement;
            }
        }
    }
    out.imports.clear();
    Ok(out)
}

/// Patch the `ConstI32` placeholder defining flat value `handle` to `value` — the
/// [`Resolved::Slot`] rewrite. Fails closed if the operand's defining instruction is not a
/// `ConstI32`.
fn patch_placeholder(
    insts: &mut [Inst],
    def_of: &[Option<usize>],
    handle: u32,
    value: i32,
) -> Result<(), ImportError> {
    let def = def_of
        .get(handle as usize)
        .copied()
        .flatten()
        .ok_or(ImportError::SlotHandleNotConst)?;
    match &mut insts[def] {
        Inst::ConstI32(c) => {
            *c = value;
            Ok(())
        }
        _ => Err(ImportError::SlotHandleNotConst),
    }
}

/// One unit to statically link: a module plus the symbols it **exports**. Function symbols
/// (`exports`) and the unit's named `Module::imports` (`call.sym`) resolve against the other units
/// by [`link`]; `data_exports` name window offsets within the unit's (un-relocated) data, which the
/// unit's [`Inst::DataSym`] / `data.ptr` references bind to. A unit's own data addresses ride in the
/// instruction stream ([`Inst::DataSelf`] / [`Inst::DataSym`]) and in `data.ptr` slots, not in a
/// side table — the linker rewrites them in place once it has placed the unit's data.
#[derive(Clone, Debug, Default)]
pub struct LinkUnit {
    pub module: Module,
    /// Function symbols this unit provides: `name → local function index`.
    pub exports: Vec<(String, FuncIdx)>,
    /// Data symbols this unit provides: a name and a byte offset within the unit's (un-relocated)
    /// data — or, for a thread-local ([`DataExport::tls`]), within its thread-local template.
    pub data_exports: Vec<DataExport>,
}

/// Why [`link`] failed (fail-closed; the linked module is also re-verified before it runs).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LinkError {
    /// Two units export the same symbol.
    DuplicateSymbol(String),
    /// An export names a function index past its unit's `funcs`.
    BadExport { symbol: String, index: FuncIdx },
    /// A unit imports a symbol no unit exports.
    Unresolved(String),
    /// A `data.ptr` slot (`at`) does not lie within any of the unit's data segments — the frontend
    /// must emit an 8-byte placeholder in a `data` segment covering `[at, at+8)`. A malformed unit.
    BadDataPtr { at: u64 },
    /// A `CallImport` referenced an out-of-range import (a malformed unit).
    BadImportIndex(u32),
    /// Retained-manifest linking ([`link_with_manifest`]) found units disagreeing on a shared
    /// import's structural shape or mode, a malformed shape reference, or a grouped
    /// (interface-shaped) call site whose name resolved to a single exported function. The
    /// message names the import and the disagreement.
    ImportShapeMismatch(String),
    /// An `import.attach` targeted an import whose name resolved to an exported **function** —
    /// a statically-linked call has no slot to rebind (the unit meant a runtime-bound name).
    AttachResolved(String),
    /// A thread-local reference named a plain data export, or a plain data reference named a
    /// thread-local export (#1715) — the units disagree on whether the variable is `_Thread_local`.
    TlsMismatch(String),
    /// A unit placed into a running window ([`place_loaded_unit`]) carries something only a
    /// whole-program link can lay out; the payload names it.
    NotLoadable(&'static str),
}

/// The reason in a C linker's words where one applies, so an embedder can show it as it stands (#2297).
impl core::fmt::Display for LinkError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            LinkError::DuplicateSymbol(name) => write!(f, "multiple definition of `{name}`"),
            LinkError::BadExport { symbol, index } => {
                write!(
                    f,
                    "export `{symbol}` names function {index}, past the unit's functions"
                )
            }
            LinkError::Unresolved(name) => write!(f, "undefined reference to `{name}`"),
            LinkError::BadDataPtr { at } => {
                write!(
                    f,
                    "a data pointer slot at {at:#x} lies outside the unit's data segments"
                )
            }
            LinkError::BadImportIndex(i) => {
                write!(
                    f,
                    "a call names import {i}, which the unit does not declare"
                )
            }
            LinkError::ImportShapeMismatch(why) => f.write_str(why),
            LinkError::AttachResolved(name) => {
                write!(
                    f,
                    "`{name}` is attached at run time but names an exported function"
                )
            }
            LinkError::TlsMismatch(name) => {
                write!(f, "`{name}` is thread-local in one unit and not in another")
            }
            LinkError::NotLoadable(what) => write!(f, "a loaded unit cannot carry {what}"),
        }
    }
}

/// **Statically link** units into one module — the compile-time loader (dynamic-linking milestones
/// 1–2). Concatenate the units' functions into one list, **reindexing** each unit's internal function
/// references by its base offset; place each unit's **data** in a non-overlapping window region and
/// rewrite its link-form data addresses ([`Inst::DataSelf`]/[`Inst::DataSym`], `data.ptr`) to
/// concrete `ConstI64`s so they follow the data; build function + data symbol tables from all
/// exports; and resolve every unit's named imports — a `call` symbol to a **direct call**, a data
/// symbol to a **constant address** — against them. The result is one import-free, relocated module —
/// re-verify it before running, since a unit is untrusted like any frontend output (a cross-unit
/// signature mismatch is caught there).
pub fn link(units: &[LinkUnit]) -> Result<Module, LinkError> {
    let refs: Vec<LinkUnitRef<'_>> = units.iter().map(LinkUnitRef::from).collect();
    link_impl(&refs, false, false)
}

/// [`link`], for **separate-artifact frontends** (a runtime library carrying live §7 capability
/// imports, linked against program units — the jacl shape): cross-unit symbols resolve exactly as
/// [`link`] does, but an import **no unit exports is retained** in the merged module's manifest
/// instead of failing the link — the host binds it at instantiation, per DESIGN §7 ("the same
/// named-import mechanism generalizes to cross-unit linking"). Same-named retained imports dedup
/// to one slot when their structural shape and mode agree (D59 — meaning, not type indices);
/// disagreement fails closed ([`LinkError::ImportShapeMismatch`]). Slot references
/// (`call.import`, `call.sym`, `import.attach`) reindex into the merged manifest; a `call.sym`
/// to a retained name stays symbolic (executable slot dispatch at wire v8). Fail-closed moves to
/// instantiation for retained names (an unregistered name still cannot run); data symbols are
/// unaffected (an unresolved one is still [`LinkError::Unresolved`]). Feed the result to
/// [`synth_manifest_start`] for a runnable powerbox module, and re-verify like any linked output.
pub fn link_with_manifest(units: &[LinkUnit]) -> Result<Module, LinkError> {
    let refs: Vec<LinkUnitRef<'_>> = units.iter().map(LinkUnitRef::from).collect();
    link_impl(&refs, true, false)
}

/// A [`LinkUnit`] by reference — the unit's module and symbol tables **borrowed** for one link.
/// The linker only ever reads a unit (it clones each unit's functions into the merged module as
/// it relocates them), so an embedder that links the *same* library against many programs — the
/// browser's live-editing path (#1373: decode the runtime once, re-link only each program) — keeps
/// one decoded `Module` resident and links through this without cloning it into a `LinkUnit` first.
#[derive(Clone, Copy)]
pub struct LinkUnitRef<'a> {
    pub module: &'a Module,
    /// See [`LinkUnit::exports`].
    pub exports: &'a [(String, FuncIdx)],
    /// See [`LinkUnit::data_exports`].
    pub data_exports: &'a [DataExport],
    /// Which of the unit's functions the caller knows something can reach, by local index (#1373).
    /// The link copies a trap in place of each `false` one — the body [`stub_unreachable_funcs`]
    /// leaves — so a resident library's unreached bodies are never copied into each program linked
    /// against it. `None` (and an index past the mask) copies the function. A function the mask
    /// wrongly marks unreached traps when called; nothing else changes.
    pub live: Option<&'a [bool]>,
}

impl<'a> From<&'a LinkUnit> for LinkUnitRef<'a> {
    fn from(u: &'a LinkUnit) -> Self {
        LinkUnitRef {
            module: &u.module,
            exports: &u.exports,
            data_exports: &u.data_exports,
            live: None,
        }
    }
}

/// [`link_with_manifest`] over **borrowed** units ([`LinkUnitRef`]) — byte-for-byte the same merged
/// module; only the ownership of the inputs differs.
pub fn link_with_manifest_ref(units: &[LinkUnitRef<'_>]) -> Result<Module, LinkError> {
    link_impl(units, true, false)
}

/// [`link`] over **borrowed** units ([`LinkUnitRef`]), as [`link_with_manifest_ref`] is to
/// [`link_with_manifest`].
pub fn link_ref(units: &[LinkUnitRef<'_>]) -> Result<Module, LinkError> {
    link_impl(units, false, false)
}

/// Merge several units into one **Stage 4 PIC [`LinkUnit`]** (`KIND_OBJECT`, #3294): resolves
/// intra-bundle functions, data pointers, and symbols across `units`, while keeping the merged
/// artifact position-independent (`data.self`, `data.top`, `data.ptr`, `tls`, and unresolved
/// cross-library `call.sym`/`ref.sym`/`data.sym`/`data.funcref` imports intact) so
/// `compile_library_*` + `link_libraries` can bind it against shared compile-once PIC libraries
/// via per-domain GOTs.
pub fn link_pic_unit_ref(units: &[LinkUnitRef<'_>]) -> Result<LinkUnit, LinkError> {
    let module = link_impl(units, true, true)?;
    let exports = module
        .exports
        .iter()
        .map(|e| (e.name.clone(), e.func))
        .collect();
    let data_exports = module.data_exports.clone();
    Ok(LinkUnit {
        module,
        exports,
        data_exports,
    })
}

/// [`link_pic_unit_ref`] over owned [`LinkUnit`]s.
pub fn link_pic_unit(units: &[LinkUnit]) -> Result<LinkUnit, LinkError> {
    let refs: Vec<LinkUnitRef<'_>> = units.iter().map(LinkUnitRef::from).collect();
    link_pic_unit_ref(&refs)
}

/// **Lay library units out once** (#1373): [`link_with_manifest_ref`] over them alone, as a base
/// that every program linked against the same libraries starts from as unit 0. Linking the base and
/// a program gives the module linking the libraries and the program together would: the base sits at
/// function, type and data base 0 either way, so nothing in it moves, and an import it kept resolves
/// against the program then as it would have before.
///
/// `None` when a later unit could change what the base resolved: a thread-local (the per-thread
/// block is placed above *all* data), `data.top` (the top of all data), a reference to the
/// thread-local symbols (placed with the block), or a reference only a later unit can satisfy (the
/// link fails). Such libraries link with each program instead.
pub fn link_base(units: &[LinkUnitRef<'_>]) -> Option<Module> {
    let synthetic_sym = |name: &[u8]| {
        [TLS_IMAGE_SYM, TLS_END_SYM, TLS_ROOT_SYM, HEAP_BASE_SYM]
            .iter()
            .any(|s| s.as_bytes() == name)
    };
    let placed_alone = units.iter().all(|u| {
        let m = u.module;
        m.tls.is_empty()
            && u.data_exports.iter().all(|e| !e.tls)
            && m.data_ptrs.iter().all(|p| match &p.target {
                DataPtrTarget::SelfOff(_) => !p.tls,
                DataPtrTarget::Sym { name, .. } => !p.tls && !synthetic_sym(name.as_bytes()),
            })
            && !m.funcs.iter().any(|f| {
                f.iter_insts().any(|i| match *i {
                    Inst::DataTop => true,
                    Inst::DataSym { name, tls, .. } => tls || synthetic_sym(f.sym(name)),
                    Inst::DataSelf { tls, .. } => tls,
                    _ => false,
                })
            })
    });
    placed_alone
        .then(|| link_impl(units, true, false).ok())
        .flatten()
}

fn link_impl(units: &[LinkUnitRef<'_>], retain: bool, pic_unit: bool) -> Result<Module, LinkError> {
    let page_align = |x: u64| (x + (POWERBOX_STACK_ALIGN - 1)) & !(POWERBOX_STACK_ALIGN - 1);
    let mut fbases = Vec::with_capacity(units.len());
    let mut dbases = Vec::with_capacity(units.len());
    let (mut ftotal, mut dtotal): (u32, u64) = (0, 0);
    for u in units {
        fbases.push(ftotal);
        ftotal += u.module.funcs.len() as u32;
        let dbase = page_align(dtotal);
        dbases.push(dbase);
        dtotal = dbase + unit_data_span(u.module);
    }
    let tls_bases: Vec<u64> = units
        .iter()
        .scan(0u64, |acc, u| {
            let base = (*acc + 15) & !15;
            *acc = base + tls_span(u.module);
            Some(base)
        })
        .collect();
    let tls_size = units
        .iter()
        .zip(&tls_bases)
        .map(|(u, b)| b + tls_span(u.module))
        .max()
        .unwrap_or(0);
    let (tls_image, tls_root) = if tls_size == 0 {
        (dtotal, dtotal)
    } else {
        let image = page_align(dtotal);
        let root = page_align(image + tls_size);
        dtotal = root + tls_size;
        (image, root)
    };
    let mut funcs_tab: alloc::collections::BTreeMap<String, FuncIdx> =
        alloc::collections::BTreeMap::new();
    let mut data_tab: alloc::collections::BTreeMap<String, u64> =
        alloc::collections::BTreeMap::new();
    let mut tls_tab: alloc::collections::BTreeMap<String, u64> =
        alloc::collections::BTreeMap::new();
    let mut exports: Vec<Export> = Vec::new();
    let mut data_exports: Vec<DataExport> = Vec::new();
    for ((u, (&fbase, &dbase)), &tbase) in
        units.iter().zip(fbases.iter().zip(&dbases)).zip(&tls_bases)
    {
        for (name, local) in u.exports {
            if *local as usize >= u.module.funcs.len() {
                return Err(LinkError::BadExport {
                    symbol: name.clone(),
                    index: *local,
                });
            }
            if funcs_tab.insert(name.clone(), fbase + local).is_some()
                || data_tab.contains_key(name)
                || tls_tab.contains_key(name)
            {
                return Err(LinkError::DuplicateSymbol(name.clone()));
            }
            exports.push(Export {
                name: name.clone(),
                func: fbase + local,
            });
        }
        for e in u.data_exports {
            let (tab, addr) = if e.tls {
                (&mut tls_tab, tbase + e.offset)
            } else {
                (&mut data_tab, dbase + e.offset)
            };
            if tab.insert(e.name.clone(), addr).is_some() {
                return Err(LinkError::DuplicateSymbol(e.name.clone()));
            }
            if !e.tls || pic_unit {
                data_exports.push(DataExport {
                    name: e.name.clone(),
                    offset: addr,
                    tls: e.tls,
                });
            }
        }
    }
    let entry_sp = dtotal
        .max(POWERBOX_STACK_ALIGN)
        .div_ceil(POWERBOX_STACK_ALIGN)
        * POWERBOX_STACK_ALIGN;
    let has_data_top = units.iter().any(|u| {
        u.module.funcs.iter().enumerate().any(|(i, f)| {
            u.live.is_none_or(|l| l.get(i).copied().unwrap_or(true))
                && f.iter_insts().any(|inst| matches!(inst, Inst::DataTop))
        })
    });
    let merged_memory = units
        .iter()
        .filter_map(|u| u.module.memory)
        .map(|m| m.size_log2)
        .max()
        .map(|declared| {
            let cover = if has_data_top {
                entry_sp + POWERBOX_STACK_RESERVE
            } else {
                dtotal
            };
            let need = if cover <= 1 {
                0
            } else {
                (64 - (cover - 1).leading_zeros()) as u8
            };
            Memory {
                size_log2: declared.max(need),
            }
        });
    let heap_base = merged_memory.map_or(entry_sp, |m| 1u64 << m.size_log2);
    for (name, addr) in [
        (TLS_IMAGE_SYM, tls_image),
        (TLS_END_SYM, tls_image + tls_size),
        (TLS_ROOT_SYM, tls_root),
        (HEAP_BASE_SYM, heap_base),
    ] {
        if pic_unit {
            if data_tab.contains_key(name)
                || tls_tab.contains_key(name)
                || funcs_tab.contains_key(name)
            {
                return Err(LinkError::DuplicateSymbol(name.into()));
            }
        } else if data_tab.insert(name.into(), addr).is_some() {
            return Err(LinkError::DuplicateSymbol(name.into()));
        }
    }
    if let Some(name) = data_tab
        .keys()
        .chain(tls_tab.keys())
        .find(|n| funcs_tab.contains_key(*n))
        .or_else(|| tls_tab.keys().find(|n| data_tab.contains_key(*n)))
    {
        return Err(LinkError::DuplicateSymbol(name.clone()));
    }
    let tbases: Vec<u32> = units
        .iter()
        .scan(0u32, |acc, u| {
            let b = *acc;
            *acc += u.module.types.len() as u32;
            Some(b)
        })
        .collect();
    let mut merged_imports: Vec<Import> = Vec::new();
    let mut merged_shapes: Vec<ResolvedShape> = Vec::new();
    let mut merged_by_name: alloc::collections::BTreeMap<String, u32> =
        alloc::collections::BTreeMap::new();
    let mut disps: Vec<Vec<ImportDisp>> = Vec::with_capacity(units.len());
    for (u, &tbase) in units.iter().zip(&tbases) {
        let mut d = Vec::with_capacity(u.module.imports.len());
        for imp in &u.module.imports {
            if let Some(&f) = funcs_tab.get(&imp.name) {
                d.push(ImportDisp::Func(f));
                continue;
            }
            if !retain {
                return Err(LinkError::Unresolved(imp.name.clone()));
            }
            let shape = resolved_import_shape(u.module, imp.shape).ok_or_else(|| {
                LinkError::ImportShapeMismatch(format!(
                    "import `{}` has a malformed type-section reference",
                    imp.name
                ))
            })?;
            if let Some(&j) = merged_by_name.get(&imp.name) {
                let prev = &merged_imports[j as usize];
                if prev.mode != imp.mode || merged_shapes[j as usize] != shape {
                    return Err(LinkError::ImportShapeMismatch(format!(
                        "units disagree on import `{}` (structural shape or mode)",
                        imp.name
                    )));
                }
                d.push(ImportDisp::Keep(j));
            } else {
                let j = merged_imports.len() as u32;
                merged_imports.push(Import {
                    name: imp.name.clone(),
                    shape: match imp.shape {
                        ImportShape::Func(t) => ImportShape::Func(tbase + t),
                        ImportShape::Interface(t) => ImportShape::Interface(tbase + t),
                    },
                    mode: imp.mode,
                });
                merged_shapes.push(shape);
                merged_by_name.insert(imp.name.clone(), j);
                d.push(ImportDisp::Keep(j));
            }
        }
        disps.push(d);
    }
    let mut funcs: Vec<Func> = Vec::with_capacity(ftotal as usize);
    let mut data: Vec<Data> = Vec::new();
    let mut merged_tls: Vec<Data> = Vec::new();
    let mut merged_data_ptrs: Vec<DataPtr> = Vec::new();
    let mut merged_data_funcrefs: Vec<DataFuncref> = Vec::new();
    let mut data_funcref_slots: Vec<u64> = Vec::new();
    for (((u, ((&fbase, &dbase), &tbase)), disp), &tls_base) in units
        .iter()
        .zip(fbases.iter().zip(&dbases).zip(&tbases))
        .zip(&disps)
        .zip(&tls_bases)
    {
        let live = |i: usize| u.live.is_none_or(|l| l.get(i).copied().unwrap_or(true));
        let mut m = Module {
            funcs: u
                .module
                .funcs
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    if live(i) {
                        f.clone()
                    } else {
                        trap_func(f.params.clone(), f.results.clone())
                    }
                })
                .collect(),
            data: u.module.data.clone(),
            data_ptrs: u.module.data_ptrs.clone(),
            data_funcrefs: u.module.data_funcrefs.clone(),
            data_funcref_slots: u.module.data_funcref_slots.clone(),
            tls: u.module.tls.clone(),
            imports: u.module.imports.clone(),
            ..Module::default()
        };
        offset_type_indices(&mut m, tbase);
        // Place this unit's data in its assigned window region (or rebase relative to the merged
        // PIC unit when `pic_unit` is true, #3294).
        let env = DataEnv {
            data: &data_tab,
            tls: &tls_tab,
            funcs: &funcs_tab,
            fbase,
            tls_base,
            entry_sp,
        };
        if pic_unit {
            let rebased = rebase_unit_data_for_pic(&mut m, dbase, &env)?;
            merged_data_ptrs.extend(rebased.data_ptrs);
            merged_data_funcrefs.extend(rebased.data_funcrefs);
            data_funcref_slots.extend(rebased.data_funcref_slots);
            for mut t in core::mem::take(&mut m.tls) {
                t.offset += tls_base;
                merged_tls.push(t);
            }
        } else {
            let (_data_top, slots) = place_unit_data(&mut m, dbase, &env)?;
            data_funcref_slots.extend(slots);
            // …and its thread-local template into both copies of the merged block (#1715).
            for t in core::mem::take(&mut m.tls) {
                let at = tls_base + t.offset;
                m.data.push(Data {
                    offset: tls_root + at,
                    readonly: false,
                    bytes: t.bytes.clone(),
                });
                m.data.push(Data {
                    offset: tls_image + at,
                    readonly: true,
                    bytes: t.bytes,
                });
            }
        }
        offset_func_indices(&mut m, fbase);
        resolve_unit_func_syms(&mut m, &funcs_tab, pic_unit)?;
        rewrite_unit_imports(&mut m, disp)?;
        funcs.extend(m.funcs);
        data.extend(m.data);
    }
    // Merge the units' impl surfaces (offers + the type section, IMPORTS.md §3.2/OQ3): type
    // entries concatenate with a per-unit index offset (declarations only — identity is
    // structural, so cross-unit duplicates are harmless; the host intern canonicalizes at
    // wiring), interface entries reindex their element references, and each offer reindexes
    // its interface reference and its op funcidxs. Offer names share the export namespace,
    // so a collision is the same `DuplicateSymbol` a function export would raise.
    let mut merged_types: Vec<TypeEntry> = Vec::new();
    let mut merged_impls: Vec<ImplExport> = Vec::new();
    for (u, &fbase) in units.iter().zip(&fbases) {
        let tbase = merged_types.len() as u32;
        merged_types.extend(u.module.types.iter().map(|t| {
            match t {
                TypeEntry::Func(ft) => TypeEntry::Func(ft.clone()),
                TypeEntry::Interface(elems) => TypeEntry::Interface(
                    elems
                        .iter()
                        .map(|e| IfaceOp {
                            name: e.name.clone(),
                            ty: tbase + e.ty,
                        })
                        .collect(),
                ),
            }
        }));
        for e in &u.module.impl_exports {
            if funcs_tab.contains_key(&e.name)
                || data_tab.contains_key(&e.name)
                || merged_impls.iter().any(|o| o.name == e.name)
            {
                return Err(LinkError::DuplicateSymbol(e.name.clone()));
            }
            merged_impls.push(ImplExport {
                name: e.name.clone(),
                interface: tbase + e.interface,
                ops: e.ops.iter().map(|&f| fbase + f).collect(),
                threaded: e.threaded,
            });
        }
    }
    Ok(Module {
        funcs,
        // The merged window (one shared linear memory) must (a) be at least as large as any unit
        // declared, (b) cover every relocated data segment — the units' data is **stacked** into
        // non-overlapping windows, so the top (`dtotal`) can exceed any single unit's 64 KiB — and
        // (c) when the program has a `data.top` data stack, reserve [`POWERBOX_STACK_RESERVE`] above
        // `entry_sp` for the stack (as [`synth_manifest_start`] does for the on-ramp entry), since
        // the entry unit sized its own window for a stack that has since been pushed up by the other
        // units' data. Grow to the smallest power-of-two window that holds the max of these — never
        // shrinking a unit's request. No heap is reserved: a program's allocator starts in what the
        // rounding leaves above the stack and commits the window's reserved tail with `vm_map` as it
        // grows, so a heap floor here would only be window an exec'd process zeroes and never touches
        // (#2346). No unit declaring memory ⇒ no data segments, so `None` stays `None`.
        memory: merged_memory,
        data,
        // Empty for [`link`]; the deduped host-bound / cross-library slots for manifest & PIC links.
        imports: merged_imports,
        exports,
        // Every unit's data symbols at their merged window/TLS offsets (symmetric with `exports`).
        data_exports,
        // Empty for runnable modules; rebased relocations for a Stage 4 PIC link unit (#3294).
        data_ptrs: merged_data_ptrs,
        data_funcrefs: merged_data_funcrefs,
        // …and each baked funcref is recorded where it sits (#1830). Units are stacked in window
        // order, so the record ascends unit by unit; within a unit it is sorted where it is made.
        data_funcref_slots,
        // Empty for runnable modules; merged TLS templates for a Stage 4 PIC link unit (#3294).
        tls: merged_tls,
        // Interfaces + impl exports (offers, §3.2) merge across units below — see
        // `merge_impl_surfaces`; a link unit's own module may carry both.
        impl_exports: merged_impls,
        types: merged_types,
        // Per-unit debug info merges like every other index space (#1392): see `merge_debug_info`.
        debug_info: merge_debug_info(
            units,
            &fbases,
            &dbases,
            &tls_bases,
            (!pic_unit && tls_size > 0).then_some(tls_root),
        ),
    })
}

/// Merge every unit's [`DebugInfo`] into one table set for the linked module (#1392), reindexing each
/// unit's entries exactly as the linker reindexes its code:
///
/// * **function indices** (`locs`, `vars`, `func_names`) shift by the unit's `fbase` — the same shift
///   the unit's functions took. A [`GLOBAL_SCOPE`] var is a sentinel, not a funcidx, so it is left
///   alone (matching `offset_func_indices`).
/// * **file and type indices** shift by the running length of the merged tables, since each unit's
///   `files`/`types` are appended. Nested type references ([`TypeDef::Pointer::pointee`],
///   [`TypeDef::Array::elem`], [`Field::ty`]) shift with them. Identical file paths in two units stay
///   two entries — consumers key on the string, and deduping would buy nothing but a map.
/// * a global's absolute [`VarLoc::Fixed`] window address shifts by the unit's `dbase`, exactly as its
///   data segments did, and a thread-local's [`VarLoc::Tls`] offset by the unit's base in the merged
///   per-thread block; [`DebugInfo::tls_root`] is the root block the linker placed (#1715). Every
///   other [`VarLoc`] is **frame**-relative (`Window` is `data-SP + off`) or
///   value-indexed (`Ssa`/`SsaList`/`WindowVia`), so it survives relocation unchanged.
///
/// `None` when the merged tables would be empty — no unit carried debug info, or each carried only a
/// vacuous one (`parse_module_debug` yields an empty `DebugInfo` for a module with no `debug.*`
/// directives) — so a stripped release link still produces exactly what it did before this merge.
/// [`ProducerBlob`]s pass through verbatim: they are opaque to the middle (§6 / D-DBG-7) and nothing
/// parses them yet, but note that indices *inside* a blob remain unit-relative — a future DWARF/DI
/// re-emitter linking multiple units must relocate them itself.
fn merge_debug_info(
    units: &[LinkUnitRef<'_>],
    fbases: &[u32],
    dbases: &[u64],
    tls_bases: &[u64],
    tls_root: Option<u64>,
) -> Option<DebugInfo> {
    let mut out = DebugInfo {
        tls_root,
        ..DebugInfo::default()
    };
    for (((u, &fbase), &dbase), &tls_base) in units.iter().zip(fbases).zip(dbases).zip(tls_bases) {
        let Some(di) = &u.module.debug_info else {
            continue;
        };
        let file_base = out.files.len() as u32;
        let type_base = out.types.len() as TypeId;
        out.files.extend(di.files.iter().cloned());
        out.types
            .extend(di.types.iter().map(|t| offset_type_def(t, type_base)));
        out.locs.extend(di.locs.iter().map(|l| Loc {
            func: l.func + fbase,
            file: l.file + file_base,
            ..*l
        }));
        out.vars.extend(di.vars.iter().map(|v| VarInfo {
            func: if v.func == GLOBAL_SCOPE {
                GLOBAL_SCOPE
            } else {
                v.func + fbase
            },
            type_id: v.type_id.map(|t| t + type_base),
            loc: match &v.loc {
                VarLoc::Fixed { addr } => VarLoc::Fixed { addr: addr + dbase },
                VarLoc::Tls { off } => VarLoc::Tls {
                    off: off + tls_base,
                },
                other => other.clone(),
            },
            ..v.clone()
        }));
        out.func_names
            .extend(di.func_names.iter().map(|n| FuncName {
                func: n.func + fbase,
                name: n.name.clone(),
            }));
        out.lib_files
            .extend(di.lib_files.iter().map(|f| f + file_base));
        out.blobs.extend(di.blobs.iter().cloned());
    }
    // Vacuous in ⇒ nothing out.
    if out.is_vacuous() {
        return None;
    }
    Some(out)
}

/// One [`TypeDef`] with its nested [`TypeId`] references shifted by `base` (see `merge_debug_info`).
fn offset_type_def(t: &TypeDef, base: TypeId) -> TypeDef {
    match t {
        TypeDef::Pointer {
            name,
            pointee,
            size,
        } => TypeDef::Pointer {
            name: name.clone(),
            pointee: pointee + base,
            size: *size,
        },
        TypeDef::Array { name, elem, count } => TypeDef::Array {
            name: name.clone(),
            elem: elem + base,
            count: *count,
        },
        TypeDef::Aggregate { name, size, fields } => TypeDef::Aggregate {
            name: name.clone(),
            size: *size,
            fields: fields
                .iter()
                .map(|f| Field {
                    name: f.name.clone(),
                    offset: f.offset,
                    ty: f.ty + base,
                })
                .collect(),
        },
        // No nested type references.
        TypeDef::Base { .. } | TypeDef::Opaque { .. } => t.clone(),
    }
}

/// How one unit-local import is handled by [`link`]/[`link_with_manifest`]: statically resolved
/// to a merged function index, or kept as a host-bound slot at its merged-manifest index.
enum ImportDisp {
    Func(FuncIdx),
    Keep(u32),
}

/// An [`ImportShape`] with its type reference **resolved** — what the shape *means*, so cross-unit
/// dedup compares structure (D59 identity), never unit-local type indices. `None`-producing
/// references (out of range, wrong entry kind) fail the link closed before any merge.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ResolvedShape {
    Func(FuncType),
    Interface(Vec<(String, FuncType)>),
}

/// Resolve an [`ImportShape`] against a module's `types` table into structural meaning (D59).
pub fn resolve_import_shape_from_types(
    types: &[TypeEntry],
    shape: ImportShape,
) -> Option<ResolvedShape> {
    match shape {
        ImportShape::Func(t) => match types.get(t as usize)? {
            TypeEntry::Func(ft) => Some(ResolvedShape::Func(ft.clone())),
            TypeEntry::Interface(_) => None,
        },
        ImportShape::Interface(t) => {
            let TypeEntry::Interface(ops) = types.get(t as usize)? else {
                return None;
            };
            let mut out = Vec::with_capacity(ops.len());
            for op in ops {
                let TypeEntry::Func(ft) = types.get(op.ty as usize)? else {
                    return None;
                };
                out.push((op.name.clone(), ft.clone()));
            }
            Some(ResolvedShape::Interface(out))
        }
    }
}

fn resolved_import_shape(m: &Module, shape: ImportShape) -> Option<ResolvedShape> {
    resolve_import_shape_from_types(&m.types, shape)
}

/// Rewrite one unit's import references per its dispositions — the [`link_impl`] counterpart of
/// Resolve a unit's [`Inst::RefSym`]s to [`Inst::RefFunc`] at the merged index the function
/// exported as `name` sits at (`funcs_tab`, the table a named `data.funcref` resolves through).
/// Runs after [`offset_func_indices`] has shifted the unit's own indices, so a resolved index is
/// not shifted again. Fail-closed on an unexported name ([`LinkError::Unresolved`]).
fn resolve_unit_func_syms(
    m: &mut Module,
    funcs_tab: &alloc::collections::BTreeMap<String, FuncIdx>,
    retain_unresolved: bool,
) -> Result<(), LinkError> {
    for f in &mut m.funcs {
        for bi in 0..f.blocks.len() {
            let span = f.blocks[bi].insts;
            for i in span.range() {
                if let Inst::RefSym { name } = f.insts[i] {
                    let bytes = f.sym(name);
                    if let Some(&func) = core::str::from_utf8(bytes)
                        .ok()
                        .and_then(|s| funcs_tab.get(s))
                    {
                        f.insts[i] = Inst::RefFunc { func };
                    } else if !retain_unresolved {
                        return Err(LinkError::Unresolved(
                            String::from_utf8_lossy(bytes).into_owned(),
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// [`resolve_imports_with`]'s `Func` case, extended with slot **retention**.
fn rewrite_unit_imports(m: &mut Module, disps: &[ImportDisp]) -> Result<(), LinkError> {
    let names: Vec<String> = m.imports.iter().map(|i| i.name.clone()).collect();
    for f in &mut m.funcs {
        for bi in 0..f.blocks.len() {
            let span = f.blocks[bi].insts;
            for inst in span.slice_mut(&mut f.insts) {
                let slot = match import_slot_mut(inst) {
                    Some(slot) => *slot,
                    None => continue,
                };
                let disp = disps
                    .get(slot as usize)
                    .ok_or(LinkError::BadImportIndex(slot))?;
                match (disp, *inst) {
                    (ImportDisp::Func(func), Inst::CallSym { args, .. }) => {
                        *inst = Inst::Call { func: *func, args };
                    }
                    (ImportDisp::Func(func), Inst::CallImport { op, args, .. }) => {
                        if op != 0 {
                            return Err(LinkError::ImportShapeMismatch(format!(
                                "grouped `call.import` op {} of `{}` cannot resolve to a single \
                                 exported function",
                                op, names[slot as usize]
                            )));
                        }
                        *inst = Inst::Call { func: *func, args };
                    }
                    (ImportDisp::Func(_), Inst::ImportAttach { .. }) => {
                        return Err(LinkError::AttachResolved(names[slot as usize].clone()));
                    }
                    (ImportDisp::Keep(j), _) => {
                        *import_slot_mut(inst).expect("an import-bearing instruction") = *j
                    }
                    _ => unreachable!("slot extraction and rewrite match the same instructions"),
                }
            }
        }
    }
    m.imports.clear();
    Ok(())
}

/// The high-water mark of a unit's own (un-relocated) data: the end of its last data segment. A
/// frontend that ends its data in zero-initialized globals marks the top with a segment, so this is
/// the room the unit's data needs wherever it is placed.
pub fn unit_data_span(m: &Module) -> u64 {
    m.data
        .iter()
        .map(|d| d.offset.saturating_add(d.bytes.len() as u64))
        .max()
        .unwrap_or(0)
}

/// What a unit's link-form data references resolve against when its data is placed: data symbols
/// (window addresses), thread-locals (per-thread block offsets), the exported functions a
/// `data.funcref` names (at their merged indices, the unit's own shifted by `fbase`), and where the
/// unit's thread-locals and a `data.top` sit.
struct DataEnv<'a> {
    data: &'a alloc::collections::BTreeMap<String, u64>,
    tls: &'a alloc::collections::BTreeMap<String, u64>,
    funcs: &'a alloc::collections::BTreeMap<String, FuncIdx>,
    fbase: FuncIdx,
    tls_base: u64,
    entry_sp: u64,
}

/// Place one unit's data at window address `dbase`: patch its `data.ptr` and `data.funcref` slots
/// (while segment offsets are still unit-local, so a slot and its covering segment share one frame),
/// shift its segments into place, and rewrite its `data.self`/`data.sym`/`data.top` to constant
/// addresses — the data twin of the `call.sym → call` rewrite, 1:1 and position-independent. [`link`]
/// takes this step for every unit it lays out, and [`place_loaded_unit`] for a unit a guest places
/// in its own window (#2167), so a unit's data is relocated by one path wherever it lands. Returns
/// whether the unit uses `data.top`, and the window offsets of the funcrefs it baked, ascending.
fn place_unit_data(
    m: &mut Module,
    dbase: u64,
    env: &DataEnv<'_>,
) -> Result<(bool, Vec<u64>), LinkError> {
    apply_unit_data_ptrs(m, dbase, env.data, env.tls)?;
    let slots = apply_unit_data_funcrefs(m, env.funcs, env.fbase)?;
    for d in &mut m.data {
        d.offset += dbase;
    }
    let data_top =
        resolve_unit_data_addrs(m, dbase, env.tls_base, env.entry_sp, env.data, env.tls)?;
    Ok((data_top, slots.into_iter().map(|at| at + dbase).collect()))
}

struct RebasedPicData {
    data_ptrs: Vec<DataPtr>,
    data_funcrefs: Vec<DataFuncref>,
    data_funcref_slots: Vec<u64>,
}

/// Rebase one unit's data, relocations, and code data-address instructions into a merged Stage 4
/// PIC [`LinkUnit`] (#3294): intra-bundle symbols resolve to `SelfOff`/`DataSelf` offsets relative
/// to the merged unit's own data/TLS base, while external or synthetic symbols (`__heap_base`,
/// `__tls_*`, or another PIC library's exports) remain symbolic for `link_libraries`.
fn rebase_unit_data_for_pic(
    m: &mut Module,
    dbase: u64,
    env: &DataEnv<'_>,
) -> Result<RebasedPicData, LinkError> {
    // 1. Rebase `data_ptrs`: keep every slot relative to the merged unit (do not bake window addrs).
    let mut out_ptrs = Vec::with_capacity(m.data_ptrs.len());
    for p in core::mem::take(&mut m.data_ptrs) {
        let base_off = if p.tls { env.tls_base } else { dbase };
        let at = base_off
            .checked_add(p.at)
            .ok_or(LinkError::BadDataPtr { at: p.at })?;
        let target = match p.target {
            DataPtrTarget::SelfOff(off) => DataPtrTarget::SelfOff(dbase.wrapping_add(off)),
            DataPtrTarget::Sym { name, addend } => {
                if let Some(&base) = env.data.get(&name) {
                    DataPtrTarget::SelfOff(base.wrapping_add(addend as u64))
                } else {
                    DataPtrTarget::Sym { name, addend }
                }
            }
        };
        out_ptrs.push(DataPtr {
            at,
            tls: p.tls,
            target,
        });
    }

    // 2. Shift already-baked unit-local funcref slots by `fbase`; resolve intra-bundle
    //    `data_funcrefs` into baked slots and keep external PIC library `data_funcrefs` symbolic.
    let held: Vec<(u64, FuncIdx)> = m
        .data_funcref_slots
        .iter()
        .zip(data_funcref_targets(m))
        .map(|(&at, f)| Ok((at, f.ok_or(LinkError::BadDataPtr { at })? + env.fbase)))
        .collect::<Result<_, LinkError>>()?;
    let mut bakes = held;
    let mut out_funcrefs = Vec::new();
    for r in core::mem::take(&mut m.data_funcrefs) {
        if let Some(&func) = env.funcs.get(r.name.as_str()) {
            bakes.push((r.at, func));
        } else {
            out_funcrefs.push(DataFuncref {
                at: r.at + dbase,
                name: r.name,
            });
        }
    }
    let mut slots = Vec::with_capacity(bakes.len());
    for (at, func) in bakes {
        let end = at.checked_add(4).ok_or(LinkError::BadDataPtr { at })?;
        let seg = m
            .data
            .iter_mut()
            .rev()
            .find(|d| {
                d.offset <= at
                    && d.offset
                        .checked_add(d.bytes.len() as u64)
                        .is_some_and(|seg_end| end <= seg_end)
            })
            .ok_or(LinkError::BadDataPtr { at })?;
        let lo = (at - seg.offset) as usize;
        seg.bytes[lo..lo + 4].copy_from_slice(&func.to_le_bytes());
        slots.push(at + dbase);
    }
    m.data_funcref_slots.clear();
    slots.sort_unstable();
    slots.dedup();

    // 3. Shift data segments by `dbase`.
    for d in &mut m.data {
        d.offset += dbase;
    }

    // 4. Rebase code data-address instructions without baking constants.
    for f in &mut m.funcs {
        for bi in 0..f.blocks.len() {
            let span = f.blocks[bi].insts;
            for i in span.range() {
                match f.insts[i] {
                    Inst::DataSelf { offset, tls } => {
                        let base = if tls { env.tls_base } else { dbase };
                        f.insts[i] = Inst::DataSelf {
                            offset: base.wrapping_add(offset),
                            tls,
                        };
                    }
                    Inst::DataTop => {}
                    Inst::DataSym { name, addend, tls } => {
                        if let Ok(key) = core::str::from_utf8(f.sym(name)) {
                            let tab = if tls { env.tls } else { env.data };
                            if let Some(&base) = tab.get(key) {
                                f.insts[i] = Inst::DataSelf {
                                    offset: base.wrapping_add(addend as u64),
                                    tls,
                                };
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(RebasedPicData {
        data_ptrs: out_ptrs,
        data_funcrefs: out_funcrefs,
        data_funcref_slots: slots,
    })
}

/// Place a unit a guest loads into its **running** window (DESIGN.md §22, #2167).
pub fn place_loaded_unit(
    m: &mut Module,
    base: u64,
    data_syms: &alloc::collections::BTreeMap<String, u64>,
) -> Result<(), LinkError> {
    let tls_inst = m.funcs.iter().flat_map(|f| f.iter_insts()).any(|i| {
        matches!(
            i,
            Inst::DataSelf { tls: true, .. } | Inst::DataSym { tls: true, .. }
        )
    });
    if tls_inst
        || !m.tls.is_empty()
        || m.data_ptrs.iter().any(|p| p.tls)
        || m.data_exports.iter().any(|e| e.tls)
    {
        return Err(LinkError::NotLoadable("thread-local data"));
    }
    if !m.data_funcrefs.is_empty() || !m.data_funcref_slots.is_empty() {
        return Err(LinkError::NotLoadable("function indices in data"));
    }
    let insts = || m.funcs.iter().flat_map(|f| f.iter_insts());
    if insts().any(|i| matches!(i, Inst::RefSym { .. })) {
        return Err(LinkError::NotLoadable("ref.sym"));
    }
    if insts().any(|i| matches!(i, Inst::DataTop)) {
        return Err(LinkError::NotLoadable("data.top"));
    }
    let mut data = data_syms.clone();
    for e in &m.data_exports {
        data.insert(e.name.clone(), base.wrapping_add(e.offset));
    }
    let none = alloc::collections::BTreeMap::new();
    let env = DataEnv {
        data: &data,
        tls: &none,
        funcs: &alloc::collections::BTreeMap::new(),
        fbase: 0,
        tls_base: 0,
        entry_sp: 0,
    };
    place_unit_data(m, base, &env)?;
    m.data_exports.clear();
    Ok(())
}

/// A guest's **symbol table** for a unit it loads into its running window (DESIGN.md §22,
/// `compile_linked`): everything the unit links against.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SymbolTable {
    /// Function symbols: a name → a `call.dyn` table slot or a host capability.
    pub funcs: alloc::collections::BTreeMap<String, Resolved>,
    /// Data symbols: a name → the window address of a datum the guest placed (another loaded unit's
    /// global, or one of the program's own).
    pub data: alloc::collections::BTreeMap<String, u64>,
    /// Where the unit's own data goes: a window address with [`unit_data_span`] bytes of room.
    pub place: Option<u64>,
}

/// A loaded unit's data, relocated to the window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataImage {
    pub base: u64,
    pub span: u64,
    pub data: Vec<Data>,
}

/// Why [`load_unit`] refused a unit.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LoadError {
    /// A §7 import found no binding, or a malformed one.
    Import(ImportError),
    /// The unit's data could not be placed ([`place_loaded_unit`]).
    Link(LinkError),
    /// The unit has data of its own, and the symbol table names no place for it.
    Unplaced,
    /// The room `[base, base + span)` runs past the end of the address space, so no window holds it.
    OutOfWindow,
    /// A runnable module (not a link unit) carries data: its offsets are fixed window addresses,
    /// which a unit joining a running window would write over.
    ModuleData,
    /// A link unit declares more memory than the window it joins.
    Memory,
}

/// Link a unit a guest submits to its running window (DESIGN.md §22).
pub fn load_unit(
    m: &Module,
    object: bool,
    table: &SymbolTable,
    mem_log2: Option<u8>,
) -> Result<(Module, Option<DataImage>), LoadError> {
    let mut m = resolve_imports_with(m, |name| table.funcs.get(name).copied())
        .map_err(LoadError::Import)?;
    if !object {
        return if m.data.is_empty() {
            Ok((m, None))
        } else {
            Err(LoadError::ModuleData)
        };
    }
    if m.memory.map(|mc| mc.size_log2) > mem_log2 {
        return Err(LoadError::Memory);
    }
    m.memory = mem_log2.map(|size_log2| Memory { size_log2 });
    let span = unit_data_span(&m);
    let own_data = span > 0
        || !m.data_exports.is_empty()
        || m.data_ptrs
            .iter()
            .any(|p| matches!(p.target, DataPtrTarget::SelfOff(_)))
        || m.funcs
            .iter()
            .flat_map(|f| f.iter_insts())
            .any(|i| matches!(i, Inst::DataSelf { .. }));
    let base = match table.place {
        Some(base) => base,
        None if !own_data => 0,
        None => return Err(LoadError::Unplaced),
    };
    if base.checked_add(span).is_none() {
        return Err(LoadError::OutOfWindow);
    }
    place_loaded_unit(&mut m, base, &table.data).map_err(LoadError::Link)?;
    let data = core::mem::take(&mut m.data);
    Ok((m, (span > 0).then_some(DataImage { base, span, data })))
}

/// Resolve a unit's **link-form data addresses** to concrete `ConstI64`s.
fn resolve_unit_data_addrs(
    m: &mut Module,
    dbase: u64,
    tls_base: u64,
    entry_sp: u64,
    data_tab: &alloc::collections::BTreeMap<String, u64>,
    tls_tab: &alloc::collections::BTreeMap<String, u64>,
) -> Result<bool, LinkError> {
    let mut saw_data_top = false;
    for f in &mut m.funcs {
        for bi in 0..f.blocks.len() {
            let span = f.blocks[bi].insts;
            for i in span.range() {
                let addr = match f.insts[i] {
                    Inst::DataSelf { offset, tls } => {
                        let base = if tls { tls_base } else { dbase };
                        base.wrapping_add(offset)
                    }
                    Inst::DataTop => {
                        saw_data_top = true;
                        entry_sp
                    }
                    Inst::DataSym { name, addend, tls } => {
                        let bytes = f.sym(name);
                        let key = core::str::from_utf8(bytes).map_err(|_| {
                            LinkError::Unresolved(String::from_utf8_lossy(bytes).into_owned())
                        })?;
                        let base = lookup_data_sym(key, tls, data_tab, tls_tab)?;
                        base.wrapping_add(addend as u64)
                    }
                    _ => continue,
                };
                f.insts[i] = Inst::ConstI64(addr as i64);
            }
        }
    }
    Ok(saw_data_top)
}

/// Apply a unit's **data-image pointer relocations** ([`Module::data_ptrs`], the data→data case):
/// for each [`DataPtr`], resolve its `target` to an absolute window address — `SelfOff(off)` →
/// `dbase + off` (own data), `Sym { name, addend }` → `addr(name) + addend` (fail-closed on an
/// unexported name) — and overwrite the 8 little-endian bytes at slot `at` in the covering data
/// segment. Called with segment offsets still **unit-local**, so `at` indexes directly into the
/// segment whose `[offset, offset+len)` contains `[at, at+8)`; a slot with no covering segment (or
/// one whose tail would run past the segment end) is fail-closed ([`LinkError::BadDataPtr`]). Clears
/// `data_ptrs` on success — the linked module carries none, mirroring the `data.sym`/`data.self`
/// rewrite that leaves no link form behind.
fn apply_unit_data_ptrs(
    m: &mut Module,
    dbase: u64,
    data_tab: &alloc::collections::BTreeMap<String, u64>,
    tls_tab: &alloc::collections::BTreeMap<String, u64>,
) -> Result<(), LinkError> {
    for p in &m.data_ptrs {
        let addr: u64 = match &p.target {
            DataPtrTarget::SelfOff(off) => dbase.wrapping_add(*off),
            DataPtrTarget::Sym { name, addend } => {
                let base = lookup_data_sym(name, false, data_tab, tls_tab)?;
                base.wrapping_add(*addend as u64)
            }
        };
        // Find the segment covering `[at, at+8)` and overwrite those 8 bytes (little-endian).
        // Untrusted unit: use checked arithmetic so a bogus offset fails closed, never panics.
        let end =
            p.at.checked_add(8)
                .ok_or(LinkError::BadDataPtr { at: p.at })?;
        // A thread-local's initializer lives in the unit's template, not its data (#1715).
        let segs = if p.tls { &mut m.tls } else { &mut m.data };
        let seg = segs.iter_mut().find(|d| {
            d.offset <= p.at
                && d.offset
                    .checked_add(d.bytes.len() as u64)
                    .is_some_and(|seg_end| end <= seg_end)
        });
        let seg = seg.ok_or(LinkError::BadDataPtr { at: p.at })?;
        let lo = (p.at - seg.offset) as usize;
        seg.bytes[lo..lo + 8].copy_from_slice(&addr.to_le_bytes());
    }
    m.data_ptrs.clear();
    Ok(())
}

/// Resolve an exported data symbol for a link-form reference: a window address from `data_tab`, or
/// for a thread-local reference (`tls`) a per-thread block offset from `tls_tab` (#1715). A name
/// exported only in the other table is [`LinkError::TlsMismatch`]; one in neither is
/// [`LinkError::Unresolved`].
pub fn lookup_data_sym(
    name: &str,
    tls: bool,
    data_tab: &alloc::collections::BTreeMap<String, u64>,
    tls_tab: &alloc::collections::BTreeMap<String, u64>,
) -> Result<u64, LinkError> {
    let (tab, other) = if tls {
        (tls_tab, data_tab)
    } else {
        (data_tab, tls_tab)
    };
    match tab.get(name) {
        Some(&v) => Ok(v),
        None if other.contains_key(name) => Err(LinkError::TlsMismatch(name.into())),
        None => Err(LinkError::Unresolved(name.into())),
    }
}

/// The byte span of a unit's thread-local template ([`Module::tls`]): the end of its last segment.
pub fn tls_span(m: &Module) -> u64 {
    m.tls
        .iter()
        .map(|d| d.offset.saturating_add(d.bytes.len() as u64))
        .max()
        .unwrap_or(0)
}

/// Deterministic per-library Global Offset Table (GOT) layout for Stage 4 compile-once PIC shared
/// libraries (`#3192`).
///
/// Computed once from a `LinkUnit`'s `Module` so `Engine::Cranelift`, `Engine::Bytecode`, and
/// `temen-jit`'s x86-64 machine-code validator agree on every GOT offset and slot index.
///
/// Flat 8-byte-aligned `[u64]` layout:
/// - `+0`  (word 0): `data_base` (`Inst::DataSelf { tls: false }`)
/// - `+8`  (word 1): `tls_base` (`Inst::DataSelf { tls: true }`)
/// - `+16` (word 2): `data_top` (`Inst::DataTop`)
/// - `+24` (word 3): `ref_func_base` (`Inst::RefFunc`, `Inst::ThreadSpawn`)
/// - `+32` (word 4): `type_base` (`CapSelfTypeId`, `CapSelfCovers`, `CallImportDyn`)
/// - `data_syms`: `[u64; data_syms.len()]` (window/TLS address per `Inst::DataSym`)
/// - `ref_syms`: `[u64; ref_syms.len()]` (`fn_table` slot per `Inst::RefSym`)
/// - `call_syms`: `[(u64, u64); call_syms.len()]` (`(code_ptr, callee_got)` per `Inst::CallSym`)
/// - `import_slots`: `[u64; num_imports]` (domain merged manifest slot per `Module::imports` entry)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PicLayout {
    pub data_syms: Vec<(String, bool)>,
    pub ref_syms: Vec<String>,
    /// Distinct `Module::imports` indices referenced by `Inst::CallSym`, in encounter order.
    pub call_syms: Vec<u32>,
    /// Total `Module::imports.len()`.
    pub num_imports: u32,
    /// True if any function executes `Inst::DataTop`.
    pub uses_data_top: bool,
}

impl PicLayout {
    pub const OFF_DATA_BASE: i32 = 0;
    pub const OFF_TLS_BASE: i32 = 8;
    pub const OFF_DATA_TOP: i32 = 16;
    pub const OFF_REF_FUNC_BASE: i32 = 24;
    pub const OFF_TYPE_BASE: i32 = 32;
    pub const OFF_UNIT_ID: i32 = 40;
    pub const HEADER_WORDS: usize = 6;
    pub const HEADER_BYTES: usize = Self::HEADER_WORDS * 8;

    /// Build the canonical deterministic GOT layout for `m`.
    pub fn from_module(m: &Module) -> Self {
        let mut data_syms: Vec<(String, bool)> = Vec::new();
        let mut data_seen: alloc::collections::BTreeSet<(String, bool)> =
            alloc::collections::BTreeSet::new();
        let mut ref_syms: Vec<String> = Vec::new();
        let mut ref_seen: alloc::collections::BTreeSet<String> =
            alloc::collections::BTreeSet::new();
        let mut call_syms: Vec<u32> = Vec::new();
        let mut call_seen: alloc::collections::BTreeSet<u32> = alloc::collections::BTreeSet::new();
        let mut uses_data_top = false;

        for f in &m.funcs {
            for inst in f.iter_insts() {
                match *inst {
                    Inst::DataSym { name, tls, .. } => {
                        let name = core::str::from_utf8(f.sym(name))
                            .unwrap_or_default()
                            .to_string();
                        let key = (name.clone(), tls);
                        if data_seen.insert(key) {
                            data_syms.push((name, tls));
                        }
                    }
                    Inst::RefSym { name } => {
                        let name = core::str::from_utf8(f.sym(name))
                            .unwrap_or_default()
                            .to_string();
                        if ref_seen.insert(name.clone()) {
                            ref_syms.push(name);
                        }
                    }
                    Inst::CallSym { import, .. } => {
                        if call_seen.insert(import) {
                            call_syms.push(import);
                        }
                    }
                    Inst::DataTop => uses_data_top = true,
                    _ => {}
                }
            }
        }

        Self {
            data_syms,
            ref_syms,
            call_syms,
            num_imports: m.imports.len() as u32,
            uses_data_top,
        }
    }

    #[inline]
    pub fn data_sym_word(&self, idx: usize) -> usize {
        Self::HEADER_WORDS + idx
    }

    #[inline]
    pub fn ref_sym_word(&self, idx: usize) -> usize {
        Self::HEADER_WORDS + self.data_syms.len() + idx
    }

    #[inline]
    pub fn call_sym_word(&self, idx: usize) -> usize {
        Self::HEADER_WORDS + self.data_syms.len() + self.ref_syms.len() + idx * 2
    }

    #[inline]
    pub fn import_slot_word(&self, import_idx: u32) -> usize {
        Self::HEADER_WORDS
            + self.data_syms.len()
            + self.ref_syms.len()
            + self.call_syms.len() * 2
            + import_idx as usize
    }

    #[inline]
    pub fn total_words(&self) -> usize {
        Self::HEADER_WORDS
            + self.data_syms.len()
            + self.ref_syms.len()
            + self.call_syms.len() * 2
            + self.num_imports as usize
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        (self.total_words() as u64) * 8
    }

    #[inline]
    pub fn data_sym_off(&self, idx: usize) -> i32 {
        (self.data_sym_word(idx) * 8) as i32
    }

    #[inline]
    pub fn ref_sym_off(&self, idx: usize) -> i32 {
        (self.ref_sym_word(idx) * 8) as i32
    }

    #[inline]
    pub fn call_sym_off(&self, idx: usize) -> i32 {
        (self.call_sym_word(idx) * 8) as i32
    }

    #[inline]
    pub fn import_slot_off(&self, import_idx: u32) -> i32 {
        (self.import_slot_word(import_idx) * 8) as i32
    }

    #[inline]
    pub fn call_syms_byte_start(&self) -> u64 {
        ((Self::HEADER_WORDS + self.data_syms.len() + self.ref_syms.len()) as u64) * 8
    }
}

/// Bitflags summarizing per-unit IR properties carried on Stage 4 PIC metadata so a pre-compiled
/// `CompiledLibrary` can be linked into any domain's `Jit` table without re-decoding IR (`#3273`).
pub mod pic_flag {
    pub const USES_REF_FUNC: u8 = 1 << 0;
    pub const USES_THREADS: u8 = 1 << 1;
    pub const USES_FIBERS: u8 = 1 << 2;
    pub const USES_SETJMP: u8 = 1 << 3;
    pub const USES_DATA_SELF: u8 = 1 << 4;
    pub const USES_TLS_SELF: u8 = 1 << 5;
}

/// Scan `m`'s function bodies once and summarize its [`pic_flag`] properties.
pub fn pic_unit_flags(m: &Module) -> u8 {
    let mut flags = 0u8;
    for f in &m.funcs {
        for b in &f.blocks {
            for inst in f.insts_of(b) {
                match inst {
                    Inst::RefFunc { .. } => flags |= pic_flag::USES_REF_FUNC,
                    Inst::ThreadSpawn { .. } => {
                        flags |= pic_flag::USES_REF_FUNC | pic_flag::USES_THREADS;
                    }
                    Inst::ContNew { .. } | Inst::ContResume { .. } | Inst::Suspend { .. } => {
                        flags |= pic_flag::USES_FIBERS;
                    }
                    Inst::SetJmp { .. } => {
                        flags |= pic_flag::USES_SETJMP;
                    }
                    Inst::DataSelf { tls: true, .. } => {
                        flags |= pic_flag::USES_DATA_SELF | pic_flag::USES_TLS_SELF;
                    }
                    Inst::DataSelf { tls: false, .. } => flags |= pic_flag::USES_DATA_SELF,
                    _ => {}
                }
            }
            if matches!(b.term, Terminator::LongJmp { .. }) {
                flags |= pic_flag::USES_SETJMP;
            }
        }
    }
    flags
}

/// Relocate one compiled PIC library's initial `data` and `tls` segments for a domain link without
/// touching any code (the code reads `LibraryGot` instead of baked constants). Reuses the exact
/// `apply_unit_data_ptrs` and `apply_unit_data_funcrefs` rules as [`link`] (Invariant 15).
#[allow(clippy::too_many_arguments)]
pub fn relocate_pic_data(
    data: &[Data],
    tls: &[Data],
    data_ptrs: &[DataPtr],
    data_funcrefs: &[DataFuncref],
    data_funcref_slots: &[u64],
    dbase: u64,
    fbase: FuncIdx,
    data_tab: &alloc::collections::BTreeMap<String, u64>,
    tls_tab: &alloc::collections::BTreeMap<String, u64>,
    funcs_tab: &alloc::collections::BTreeMap<String, FuncIdx>,
) -> Result<(Vec<Data>, Vec<Data>), LinkError> {
    let mut scratch = Module {
        data: data.to_vec(),
        tls: tls.to_vec(),
        data_ptrs: data_ptrs.to_vec(),
        data_funcrefs: data_funcrefs.to_vec(),
        data_funcref_slots: data_funcref_slots.to_vec(),
        ..Module::default()
    };
    apply_unit_data_ptrs(&mut scratch, dbase, data_tab, tls_tab)?;
    let _ = apply_unit_data_funcrefs(&mut scratch, funcs_tab, fbase)?;
    for d in &mut scratch.data {
        d.offset += dbase;
    }
    Ok((scratch.data, scratch.tls))
}

/// Apply a unit's **data-image funcref relocations** ([`Module::data_funcrefs`], the data→code
/// case): for each [`DataFuncref`], resolve `name` to its merged funcidx via `funcs_tab` (fail-closed
/// [`LinkError::Unresolved`] if unexported) and write it as a 4-byte little-endian `i32` into the
/// covering data segment — the value `ref.func name` yields. A slot the unit already holds
/// ([`Module::data_funcref_slots`]: a module linked before, or a pointer to one of the unit's own
/// functions) is rewritten shifted by the unit's `fbase`. A slot not covered by a segment (or one
/// whose 4 bytes run past a segment end) fails closed ([`LinkError::BadDataPtr`]). Clears both
/// lists and returns every slot written, unit-local and ascending — the linked module records them
/// (#1830) where `data_ptrs` leaves nothing.
fn apply_unit_data_funcrefs(
    m: &mut Module,
    funcs_tab: &alloc::collections::BTreeMap<String, FuncIdx>,
    fbase: FuncIdx,
) -> Result<Vec<u64>, LinkError> {
    // A slot the unit already holds names one of its own functions: it shifts with the unit's
    // functions, as `offset_func_indices` shifts its code.
    let held: Vec<(u64, FuncIdx)> = m
        .data_funcref_slots
        .iter()
        .zip(data_funcref_targets(m))
        .map(|(&at, f)| Ok((at, f.ok_or(LinkError::BadDataPtr { at })? + fbase)))
        .collect::<Result<_, LinkError>>()?;
    let resolved = m.data_funcrefs.iter().map(|r| {
        let func = *funcs_tab
            .get(r.name.as_str())
            .ok_or_else(|| LinkError::Unresolved(r.name.clone()))?;
        Ok((r.at, func))
    });
    let mut slots = Vec::with_capacity(held.len() + m.data_funcrefs.len());
    for bake in held.into_iter().map(Ok).chain(resolved) {
        let (at, func) = bake?;
        let end = at.checked_add(4).ok_or(LinkError::BadDataPtr { at })?;
        let seg = m
            .data
            .iter_mut()
            .rev() // the last segment laid over the slot is the one its bytes come from
            .find(|d| {
                d.offset <= at
                    && d.offset
                        .checked_add(d.bytes.len() as u64)
                        .is_some_and(|seg_end| end <= seg_end)
            })
            .ok_or(LinkError::BadDataPtr { at })?;
        let lo = (at - seg.offset) as usize;
        seg.bytes[lo..lo + 4].copy_from_slice(&func.to_le_bytes());
        slots.push(at);
    }
    m.data_funcrefs.clear();
    m.data_funcref_slots.clear();
    slots.sort_unstable();
    slots.dedup();
    Ok(slots)
}

/// Add `offset` to every **static function index** in `m` (the merged-module reindex): `call`,
/// `ref.func`, `thread.spawn`, and the `return_call` terminator. `call.dyn`/`cont.*` dispatch on
/// runtime funcref *values*, not static indices, so they are untouched. `call.import` carries an
/// import index (not a function index) and is likewise untouched — it is resolved separately.
/// Add `offset` to every **type-section index** carried by an instruction (`call.import`
/// dynamic mode, `self.type_id`, `self.covers`) — the merged-module type reindex.
/// Section-level references (`ImportShape`, `ImplExport::interface`, interface elements) are
/// remapped where their sections merge, not here.
fn offset_type_indices(m: &mut Module, offset: u32) {
    if offset == 0 {
        return;
    }
    for f in &mut m.funcs {
        for bi in 0..f.blocks.len() {
            let span = f.blocks[bi].insts;
            for inst in span.slice_mut(&mut f.insts) {
                match inst {
                    Inst::CapSelfTypeId { ty }
                    | Inst::CapSelfCovers { ty, .. }
                    | Inst::CallIndirect { ty, .. }
                    | Inst::CallImportDyn { ty, .. } => *ty += offset,
                    Inst::CapCall { sig, .. } => *sig += offset,
                    _ => {}
                }
            }
            if let Terminator::ReturnCallIndirect { ty, .. } = &mut f.blocks[bi].term {
                *ty += offset;
            }
        }
    }
}

pub(crate) fn offset_func_indices(m: &mut Module, offset: u32) {
    if offset == 0 {
        return;
    }
    for f in &mut m.funcs {
        for bi in 0..f.blocks.len() {
            let span = f.blocks[bi].insts;
            for inst in span.slice_mut(&mut f.insts) {
                match inst {
                    Inst::Call { func, .. }
                    | Inst::RefFunc { func }
                    | Inst::ThreadSpawn { func, .. } => *func += offset,
                    _ => {}
                }
            }
            if let Terminator::ReturnCall { func, .. } = &mut f.blocks[bi].term {
                *func += offset;
            }
        }
    }
    for e in &mut m.exports {
        e.func += offset;
    }
    for e in &mut m.impl_exports {
        for f in &mut e.ops {
            *f += offset;
        }
    }
    if let Some(di) = &mut m.debug_info {
        for l in &mut di.locs {
            l.func += offset;
        }
        for v in &mut di.vars {
            if v.func != GLOBAL_SCOPE {
                v.func += offset;
            }
        }
        for n in &mut di.func_names {
            n.func += offset;
        }
    }
    let targets = data_funcref_targets(m);
    for (&at, target) in m.data_funcref_slots.iter().zip(targets) {
        let Some(func) = target else {
            continue;
        };
        for (b, byte) in (func + offset).to_le_bytes().into_iter().enumerate() {
            let x = at + b as u64;
            for d in &mut m.data {
                if x >= d.offset && x < d.offset + d.bytes.len() as u64 {
                    d.bytes[(x - d.offset) as usize] = byte;
                }
            }
        }
    }
}

#[cfg(test)]
mod import_tests {
    use super::*;

    fn module_with_imports() -> Module {
        let sig_write = FuncType {
            params: vec![ValType::I64, ValType::I64],
            results: vec![ValType::I64],
        };
        let sig_exit = FuncType {
            params: vec![ValType::I32],
            results: vec![],
        };
        let mut f = Func::new(vec![ValType::I32], vec![]);
        let call_write = f.call_sym(0, 0, &[1, 2]);
        let call_exit = f.call_sym(1, 0, &[4]);
        f.push_block(
            0,
            &[ValType::I32],
            &[
                Inst::ConstI64(0),
                Inst::ConstI64(3),
                call_write,
                Inst::ConstI32(0),
                call_exit,
            ],
            Terminator::Unreachable,
        );
        let mut m = Module {
            funcs: vec![f],
            ..Module::default()
        };
        m.add_func_import("write", sig_write, ImportMode::Required);
        m.add_func_import("exit", sig_exit, ImportMode::Required);
        m
    }

    fn policy(name: &str) -> Option<ResolvedCap> {
        match name {
            "write" => Some(ResolvedCap { type_id: 0, op: 1 }),
            "exit" => Some(ResolvedCap { type_id: 1, op: 0 }),
            _ => None,
        }
    }

    #[test]
    fn resolves_callsyms_to_capcalls() {
        let m = module_with_imports();
        let r = resolve_imports_with(&m, |n| policy(n).map(Resolved::Cap)).expect("resolve");
        assert!(r.imports.is_empty());
        let f = &r.funcs[0];
        let insts = f.block_insts(0);
        assert!(
            !insts.iter().any(|i| matches!(i, Inst::CallSym { .. })),
            "all symbols must be lowered"
        );
        match insts[2] {
            Inst::CapCall { sig, idx } => {
                let c = f.cap_call(idx);
                assert_eq!((c.type_id, c.op, c.handle), (0, 1, 0));
                assert_eq!(f.vals(c.args), &[1, 2]);
                let TypeEntry::Func(ft) = &r.types[sig as usize] else {
                    panic!("call.cap sig must name a func type");
                };
                assert_eq!(ft.results.len(), 1);
            }
            other => panic!("expected CapCall, got {other:?}"),
        }
        match insts[4] {
            Inst::CapCall { idx, .. } => {
                let c = f.cap_call(idx);
                assert_eq!((c.type_id, c.op), (1, 0));
                assert_eq!(f.vals(c.args), &[4]);
            }
            other => panic!("expected CapCall, got {other:?}"),
        }
    }

    #[test]
    fn unresolved_import_fails_closed() {
        let m = module_with_imports();
        let err = resolve_imports_with(&m, |n| {
            (n == "write").then_some(Resolved::Cap(ResolvedCap { type_id: 0, op: 1 }))
        })
        .expect_err("must fail closed");
        assert_eq!(err, ImportError::Unresolved("exit".into()));
    }

    #[test]
    fn module_without_imports_is_unchanged() {
        let mut m = module_with_imports();
        m.imports.clear();
        m.funcs[0].replace_block_insts(0, &[]);
        m.funcs[0].blocks[0].term = Terminator::Return(crate::ValSpan::EMPTY);
        let r = resolve_imports_with(&m, |n| policy(n).map(Resolved::Cap)).expect("resolve");
        assert_eq!(r, m, "a no-import module round-trips identically");
    }
}

#[cfg(test)]
mod link_layout_tests {
    use super::*;

    fn data_unit(seg_offset: u64, len: usize, readonly: bool) -> LinkUnit {
        LinkUnit {
            module: Module {
                memory: Some(Memory { size_log2: 16 }),
                data: vec![Data {
                    offset: seg_offset,
                    readonly,
                    bytes: vec![0u8; len],
                }],
                ..Module::default()
            },
            exports: vec![],
            data_exports: vec![],
        }
    }

    #[test]
    fn borrowed_units_link_identically_to_owned() {
        let a = data_unit(0, 4096 + 32, true);
        let b = data_unit(32, 64, false);
        let owned = link_with_manifest(&[a.clone(), b.clone()]).expect("owned link");
        let refs = [LinkUnitRef::from(&a), LinkUnitRef::from(&b)];
        let borrowed = link_with_manifest_ref(&refs).expect("borrowed link");
        assert_eq!(owned, borrowed);
        assert_eq!(link_with_manifest_ref(&refs).unwrap(), owned);
    }

    #[test]
    fn stacked_units_never_share_a_host_page_between_ro_and_rw() {
        let a = data_unit(0, 4096 + 32, true);
        let b = data_unit(32, 64, false);
        let linked = link_with_manifest(&[a, b]).expect("link ro-provider + rw-consumer");

        let page = POWERBOX_STACK_ALIGN;
        let mut ro_pages = alloc::collections::BTreeSet::new();
        let mut rw_pages = alloc::collections::BTreeSet::new();
        for d in &linked.data {
            if d.bytes.is_empty() {
                continue;
            }
            let first = d.offset / page;
            let last = (d.offset + d.bytes.len() as u64 - 1) / page;
            for p in first..=last {
                if d.readonly {
                    ro_pages.insert(p);
                } else {
                    rw_pages.insert(p);
                }
            }
        }
        let shared: Vec<_> = ro_pages.intersection(&rw_pages).collect();
        assert!(
            shared.is_empty(),
            "no host page may mix read-only and writable data; shared pages: {shared:?}"
        );

        let rw = linked
            .data
            .iter()
            .find(|d| !d.readonly)
            .expect("writable segment present");
        assert_eq!(
            rw.offset % page,
            32,
            "unit base page-aligned; seg keeps in-unit offset 32"
        );
        assert!(
            rw.offset >= page,
            "unit B relocated to a fresh host page above unit A"
        );
    }

    fn data_top_unit(data_len: usize) -> LinkUnit {
        let mut f = Func::new(vec![], vec![]);
        f.push_block(
            0,
            &[],
            &[Inst::DataTop],
            Terminator::Return(crate::ValSpan::EMPTY),
        );
        LinkUnit {
            module: Module {
                funcs: vec![f],
                memory: Some(Memory { size_log2: 16 }),
                data: vec![Data {
                    offset: 0,
                    readonly: false,
                    bytes: vec![0u8; data_len],
                }],
                ..Module::default()
            },
            exports: vec![],
            data_exports: vec![],
        }
    }

    #[test]
    fn powerbox_window_covers_the_stack_and_no_more() {
        let linked = link(&[data_top_unit(4096)]).expect("link data.top unit");
        let mem = linked.memory.expect("has a window");
        let win = 1u64 << mem.size_log2;
        let cover = powerbox_entry_sp(&linked) + POWERBOX_STACK_RESERVE;
        assert!(
            win >= cover,
            "window {win:#x} must cover the stack's top {cover:#x}"
        );
        assert!(
            win / 2 < cover,
            "window {win:#x} is the smallest that covers the stack's top {cover:#x}"
        );
        assert!(
            mem.size_log2 > 16,
            "window grew past the declared 64 KiB to hold the stack (got 2^{})",
            mem.size_log2
        );
    }
}

#[cfg(test)]
mod load_unit_tests {
    use super::*;

    const ROOM: u64 = 0x1_0000;

    fn unit() -> Module {
        let mut f = Func::new(vec![], vec![ValType::I64, ValType::I64, ValType::I64]);
        let g = f.data_sym(b"g", 0, false);
        let ext = f.data_sym(b"ext", 4, false);
        let ret = f.ret(&[0, 1, 2]);
        f.push_block(
            0,
            &[],
            &[
                Inst::DataSelf {
                    offset: 40,
                    tls: false,
                },
                g,
                ext,
            ],
            ret,
        );
        Module {
            memory: Some(Memory { size_log2: 17 }),
            data: vec![
                Data {
                    offset: 16,
                    readonly: false,
                    bytes: vec![0; 8],
                },
                Data {
                    offset: 40,
                    readonly: false,
                    bytes: vec![7, 0, 0, 0, 0, 0, 0, 0],
                },
            ],
            data_ptrs: vec![DataPtr {
                at: 16,
                tls: false,
                target: DataPtrTarget::SelfOff(40),
            }],
            data_exports: vec![DataExport {
                name: "g".into(),
                offset: 40,
                tls: false,
            }],
            funcs: vec![f],
            ..Module::default()
        }
    }

    fn table(place: Option<u64>) -> SymbolTable {
        let mut t = SymbolTable {
            place,
            ..SymbolTable::default()
        };
        t.data.insert("ext".into(), 0x5000);
        t
    }

    fn consts(m: &Module) -> Vec<i64> {
        m.funcs[0]
            .block_insts(0)
            .iter()
            .map(|i| match i {
                Inst::ConstI64(v) => *v,
                other => panic!("a link form survived: {other:?}"),
            })
            .collect()
    }

    #[test]
    fn a_link_unit_is_relocated_to_its_room() {
        let (m, image) = load_unit(&unit(), true, &table(Some(ROOM)), Some(20)).expect("loads");
        let g = (ROOM + 40) as i64;
        assert_eq!(consts(&m), [g, g, 0x5004]);
        assert!(m.data.is_empty() && m.data_ptrs.is_empty() && m.data_exports.is_empty());
        assert_eq!(m.memory.map(|mc| mc.size_log2), Some(20));
        let image = image.expect("the unit has data");
        assert_eq!((image.base, image.span), (ROOM, 48));
        let at: Vec<u64> = image.data.iter().map(|d| d.offset).collect();
        assert_eq!(at, [ROOM + 16, ROOM + 40]);
        assert_eq!(image.data[0].bytes, (ROOM + 40).to_le_bytes());
    }

    #[test]
    fn the_units_own_export_wins_over_the_guests_name() {
        let mut t = table(Some(ROOM));
        t.data.insert("g".into(), 0x9000);
        let (m, _) = load_unit(&unit(), true, &t, Some(20)).expect("loads");
        assert_eq!(consts(&m)[1], (ROOM + 40) as i64);
    }

    #[test]
    fn a_unit_without_data_needs_no_room() {
        let mut m = unit();
        m.data.clear();
        m.data_ptrs.clear();
        m.data_exports.clear();
        m.funcs[0].replace_block_insts(0, &[]);
        m.funcs[0].blocks[0].term = Terminator::Return(crate::ValSpan::EMPTY);
        m.funcs[0].results.clear();
        let (_, image) = load_unit(&m, true, &table(None), Some(20)).expect("loads");
        assert_eq!(image, None);
    }

    #[test]
    fn what_a_running_window_cannot_take_is_refused() {
        let t = table(Some(ROOM));
        assert_eq!(
            load_unit(&unit(), true, &table(None), Some(20)).err(),
            Some(LoadError::Unplaced)
        );
        let wraps = table(Some(u64::MAX - 8));
        assert_eq!(
            load_unit(&unit(), true, &wraps, Some(20)).err(),
            Some(LoadError::OutOfWindow)
        );
        assert_eq!(
            load_unit(&unit(), true, &t, Some(16)).err(),
            Some(LoadError::Memory)
        );
        assert_eq!(
            load_unit(&unit(), false, &t, Some(17)).err(),
            Some(LoadError::ModuleData)
        );
        let mut no_ext = t.clone();
        no_ext.data.clear();
        assert_eq!(
            load_unit(&unit(), true, &no_ext, Some(20)).err(),
            Some(LoadError::Link(LinkError::Unresolved("ext".into())))
        );
        let mut tls = unit();
        tls.tls.push(Data {
            offset: 0,
            readonly: false,
            bytes: vec![1],
        });
        let mut funcref = unit();
        funcref.data_funcrefs.push(DataFuncref {
            at: 16,
            name: "f".into(),
        });
        let mut top = unit();
        top.funcs[0].block_insts_mut(0)[0] = Inst::DataTop;
        for (m, what) in [
            (tls, "thread-local data"),
            (funcref, "function indices in data"),
            (top, "data.top"),
        ] {
            assert_eq!(
                load_unit(&m, true, &t, Some(20)).err(),
                Some(LoadError::Link(LinkError::NotLoadable(what)))
            );
        }
    }
}
