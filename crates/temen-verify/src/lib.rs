//! The verifier — security-critical TCB (`DESIGN.md` §2a, invariants I2/I3/I4;
//! §3b "verifier validity rules").
//!
//! A single linear forward pass, O(module size), no dominance analysis and no
//! fixups (block parameters make cross-block dataflow explicit). For each block we
//! seed a local type vector with the block's declared parameter types, walk the
//! instructions (checking each operand is defined *earlier* and exactly the right
//! type, then appending the result type), and finally check the terminator's branch
//! arguments against each target block's declared parameter types.
//!
//! Result types are computed here from opcode + operand types (§3a "inferred result
//! types"); for the one polymorphic op (`select`) the result is the operand type.
//!
//! **Fail-closed:** any violation returns `Err`; the verifier never panics on any
//! input (that property is fuzzed — see the `temen` crate). A module that verifies is
//! the precondition for the escape-freedom contract (§2a); soundness of *this code*
//! is the separate hard problem (§18).
#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]

extern crate alloc;
use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use temen_ir::{Block, BlockIdx, Func, Inst, Module, Terminator, VShape, ValIdx, ValType};

/// Why verification rejected a module. Carries enough location to debug, never
/// enough to be load-bearing for safety (the boolean accept/reject is the contract).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum VerifyError {
    /// Entry block parameter types must equal the function signature's parameters.
    EntryParamsMismatch { func: u32 },
    /// A branch/return references a block index that does not exist.
    BlockOutOfRange { func: u32, block: u32, target: u32 },
    /// A block's dominance-certificate parent is not an earlier block (#2454), or the entry block
    /// names one.
    ParentNotEarlier { func: u32, block: u32, parent: u32 },
    /// Rule 1 of the dominance certificate (#2454): an edge from `block` enters `target`, whose
    /// parent is neither `block` nor an ancestor of it.
    ParentNotDominating { func: u32, block: u32, target: u32 },
    /// Rule 2 of the dominance certificate (#2454): a capture names a block that is not a proper
    /// ancestor of the capturing block.
    CaptureNotAncestor {
        func: u32,
        block: u32,
        captured: u32,
    },
    /// A capture names a value its block does not have.
    CaptureOutOfRange {
        func: u32,
        block: u32,
        captured: u32,
        value: ValIdx,
    },
    /// An operand references a value index not yet defined in this block.
    ValueOutOfRange {
        func: u32,
        block: u32,
        value: ValIdx,
        defined: u32,
    },
    /// An operand had the wrong type for its opcode.
    TypeMismatch {
        func: u32,
        block: u32,
        expected: ValType,
        found: ValType,
    },
    /// Branch argument count did not match the target block's parameter count.
    ArgCountMismatch {
        func: u32,
        block: u32,
        target: u32,
        expected: usize,
        found: usize,
    },
    /// Return value count did not match the function's result count.
    ResultCountMismatch {
        func: u32,
        block: u32,
        expected: usize,
        found: usize,
    },
    /// A load/store appeared but the module declares no linear memory.
    MemoryNotDeclared { func: u32, block: u32 },
    /// The declared window size (`1 << size_log2`) is not representable.
    MemorySizeTooLarge { size_log2: u8 },
    /// A `data` segment was declared but the module has no linear memory to place it in.
    DataWithoutMemory { seg: u32 },
    /// A `data` segment's `[offset, offset+len)` does not fit within the declared window.
    DataOutOfWindow { seg: u32 },
    /// A `data.ptr` relocation survived into a would-be-runnable module. Unlike the code→data
    /// link forms (which trap at execution), a data-image pointer has no execution site, so its
    /// placeholder bytes would be read unpatched — fail-closed here. `link` clears these; a
    /// module still carrying one was never linked.
    UnlinkedDataPtr { at: u64 },
    /// A `data.funcref` relocation survived into a would-be-runnable module — the funcref twin of
    /// [`UnlinkedDataPtr`](VerifyError::UnlinkedDataPtr). Its placeholder bytes (a would-be function
    /// index) would be loaded and `call.dyn`'d unpatched, so it is fail-closed here. `link`
    /// resolves and clears these; a survivor was never linked.
    UnlinkedDataFuncref { at: u64 },
    /// A recorded data-image funcref slot (#1830, [`Module::data_funcref_slots`]) that does not
    /// describe the image: out of ascending order or overlapping the one before, not laid down by
    /// the data segments, or holding no function of the module. The record is what an analysis of
    /// indirect calls trusts to name every function the data image can hand out.
    DataFuncrefSlot { slot: u32 },
    /// A runnable module still carries a thread-local template ([`Module::tls`], #1715): only
    /// [`temen_ir::link`] places one in the window, so it was never linked.
    UnlinkedTls,
    /// A runnable module exports a thread-local symbol ([`temen_ir::DataExport::tls`]): a linked
    /// module carries none, since a thread-local has no one window address.
    UnlinkedTlsExport { export: usize },
    /// A `call` referenced a function index that does not exist.
    CallFuncOutOfRange { func: u32, block: u32, callee: u32 },
    /// A `call`'s argument count did not match the callee's parameter count.
    CallArgCountMismatch {
        func: u32,
        block: u32,
        expected: usize,
        found: usize,
    },
    /// A `thread.spawn` named a function whose signature is not the fixed entry type
    /// `(i64, i64) -> i64` (§12).
    ThreadEntrySignature { func: u32, block: u32, callee: u32 },
    /// A `<shape>.extract_lane`/`replace_lane` named a lane index `>= shape.lanes()`, or an
    /// `i8x16.shuffle` byte index `>= 32` (§17). Lane indices are immediates, so this is a
    /// structural check.
    BadSimdLane { func: u32, block: u32 },
    /// A lane-wise op was given a shape of the wrong category — an integer op on a float shape
    /// or a float op on an integer shape (§17).
    BadSimdShape { func: u32, block: u32 },
    /// An `i32` [`Inst::IntBinImm`] or [`Inst::IntCmpImm`] carried an immediate that is not an
    /// `i32` sign-extended to 64 bits (#2585): each constant has one spelling.
    ImmOutOfRange { func: u32, block: u32 },
    /// A [`Inst::CallImport`] referenced an import index at or past the end of the module's
    /// [`Module::imports`] manifest (§7 / IMPORTS.md phase 1). A `call.import` is executable when
    /// its index names a declared import; one that names nothing is fail-closed. (This variant also
    /// covers the pre-manifest legacy shape — a `CallImport` in a module with an empty import
    /// section is by definition out of range.)
    UnresolvedImport { func: u32, block: u32, import: u32 },
    /// A [`Inst::CallImport`]'s self-describing `sig` disagreed with the declared signature of the
    /// import it references (IMPORTS.md phase 1). The manifest is the canonical interface; a call
    /// site asserting a different one is fail-closed (the §7 structural signature check).
    ImportSigMismatch { func: u32, block: u32, import: u32 },
    /// A call variant's interned signature index (FuncType interning, #922) is out of range or
    /// does not name a [`temen_ir::TypeEntry::Func`]. Fail-closed: the index feeds arg/result
    /// typing and SSA-slot layout ([`temen_ir::Inst::result_count`]), so a bad index is rejected.
    CallSigInvalid { func: u32, block: u32, sig: u32 },
    /// #2534 — a host-dispatched call ([`temen_ir::Inst::host_call`]) whose signature has more than
    /// [`temen_ir::CAP_MAX_ARITY`] parameters or results.
    HostCallArity { func: u32, block: u32, sig: u32 },
    /// Two [`Module::imports`] entries share a name — imports must be uniquely resolvable by the
    /// host's instantiation policy (IMPORTS.md phase 1), mirroring [`VerifyError::DuplicateExport`].
    DuplicateImport { import: u32 },
    /// An [`Inst::ImportAttach`] targeted an import that is not declared
    /// [`temen_ir::ImportMode::Rebindable`] (IMPORTS.md phase 2). `required` bindings are
    /// immutable-per-instance by construction — that immutability is what makes them always legal
    /// to devirtualize — so attaching to one is fail-closed here, statically.
    AttachNotRebindable { func: u32, block: u32, import: u32 },
    /// A named [`Module::exports`] entry points at a funcidx past the end of `funcs`.
    ExportFuncOutOfRange { export: u32, func: u32 },
    /// Two [`Module::exports`] entries share a name — exports must be uniquely addressable.
    DuplicateExport { export: u32 },
    /// An [`Module::impl_exports`] offer's op list names a funcidx past the end of `funcs`.
    ImplExportFuncOutOfRange { export: u32, op: u32, func: u32 },
    /// An [`Module::impl_exports`] offer with an empty op list — an interface with no operations
    /// can never be wired; fail-closed at verify rather than at wiring.
    ImplExportEmpty { export: u32 },
    /// Two export entries share a name. Function exports and impl exports (interface offers,
    /// IMPORTS.md §3.2) are one namespace: the host addresses both by name.
    DuplicateImplExport { export: u32 },
    /// An [`Module::impl_exports`] offer's `iface` does not name a well-formed
    /// [`temen_ir::TypeDef::Interface`] in [`Module::types`] (out of range, a `Func` entry, or
    /// an interface whose elements don't all name `Func` entries).
    ImplExportIfaceOutOfRange { export: u32, iface: u32 },
    /// An [`Module::impl_exports`] offer does not implement its declared interface: the op
    /// count differs, or op `op`'s function type differs from the interface's op-`op`
    /// signature (structural, exact — IMPORTS.md OQ3/v6).
    ImplExportIfaceMismatch { export: u32, op: u32 },
    /// A [`Module::imports`] entry's shape reference (§3.5, v7) does not name a well-formed
    /// type-section entry of its declared kind (`func` → a `Func` entry; `interface` → an
    /// `Interface` entry whose elements all resolve to `Func` entries).
    ImportShapeInvalid { import: u32 },
    /// A [`Inst::CallImport`]'s `op` immediate is out of range for the import's declared
    /// shape (a flat `func` import has exactly op 0; a grouped import has its interface's
    /// op count).
    ImportOpOutOfRange {
        func: u32,
        block: u32,
        import: u32,
        op: u32,
    },
    /// A §3.5 instruction's type-section reference (`call.import.dyn`, `self.type_id`,
    /// `self.covers`) does not name a well-formed interface entry, or its `op` is out of
    /// range / its self-describing `sig` differs from the type-section resolution.
    DynIfaceInvalid { func: u32, block: u32, ty: u32 },
    /// An [`Inst::ExportHandle`]'s index is past the end of [`Module::impl_exports`].
    ExportHandleOutOfRange { func: u32, block: u32, export: u32 },
    /// An object-dialect unit's v20 `HeaderPicFacts` section disagreed with its metadata or
    /// function bodies (missing, extra, duplicate, out-of-order entry, or flag mismatch, `#3472`).
    HeaderPicFactsMismatch,
}

/// Error returned by zero-AST streaming wire verification ([`verify_encoded_module`] /
/// [`verify_scanned_module`], `#3416`): either wire decoding or structural/type verification failed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum EncodedVerifyError {
    Decode(temen_encode::DecodeError),
    Verify(VerifyError),
}

impl From<temen_encode::DecodeError> for EncodedVerifyError {
    fn from(e: temen_encode::DecodeError) -> Self {
        Self::Decode(e)
    }
}

impl From<VerifyError> for EncodedVerifyError {
    fn from(e: VerifyError) -> Self {
        Self::Verify(e)
    }
}

/// Uniform view over either decoded `&[Func]` or scanned `&[temen_ir::FuncType]` so `type_inst`,
/// `check_terminator`, and module metadata checks share one single implementation (Invariant 15).
trait FuncSigTable {
    fn len(&self) -> usize;
    fn sig(&self, idx: usize) -> Option<(&[ValType], &[ValType])>;
}

impl FuncSigTable for [Func] {
    fn len(&self) -> usize {
        self.len()
    }
    fn sig(&self, idx: usize) -> Option<(&[ValType], &[ValType])> {
        let f = self.get(idx)?;
        Some((&f.params, &f.results))
    }
}

impl FuncSigTable for temen_encode::ScannedModule<'_> {
    fn len(&self) -> usize {
        self.func_count()
    }
    fn sig(&self, idx: usize) -> Option<(&[ValType], &[ValType])> {
        self.func_sig(idx)
    }
}

/// Scan and eagerly verify a wire-encoded runnable module directly off `&[u8]` in parallel without
/// materializing `Vec<Func>` / `Vec<Block>` / `Vec<Inst>` ASTs (`#3416`).
///
/// Enforces the exact same fail-closed acceptance predicate as `temen_encode::decode_module`
/// followed by [`verify_module`], returning the verified [`temen_encode::ScannedModule`] so callers
/// (e.g. lazy JITs) can decode individual function bodies on demand.
pub fn verify_encoded_module(
    bytes: &[u8],
) -> Result<temen_encode::ScannedModule<'_>, EncodedVerifyError> {
    let scanned = temen_encode::scan_module(bytes)?;
    verify_scanned_module(&scanned)?;
    Ok(scanned)
}

/// Scan and eagerly verify a wire-encoded link unit (object dialect) or runnable module directly
/// off `&[u8]` in parallel without materializing function ASTs (`#3470`).
pub fn verify_encoded_unit(
    bytes: &[u8],
) -> Result<temen_encode::ScannedModule<'_>, EncodedVerifyError> {
    let scanned = temen_encode::scan_unit(bytes)?;
    verify_scanned_module(&scanned)?;
    Ok(scanned)
}

/// Verify only the module/unit-level metadata sections of an already-scanned
/// [`temen_encode::ScannedModule`] (everything outside function bodies, `#3470`).
///
/// Used on warm `CodeDir` hits where the exact cryptographic wire digest already passed full
/// [`verify_scanned_module`] on this executable before the `CodeDir` entry was written.
pub fn verify_scanned_meta(m: &temen_encode::ScannedModule<'_>) -> Result<(), EncodedVerifyError> {
    verify_pre_body_meta(
        m.memory.as_ref(),
        &m.data,
        &m.data_funcref_slots,
        &m.data_ptrs,
        &m.data_funcrefs,
        &m.tls,
        &m.data_exports,
        &m.imports,
        &m.types,
        m.func_count(),
        m.object,
    )?;
    let _ = verify_header_pic_facts_meta(m)?;
    verify_post_body_meta(&m.exports, &m.impl_exports, &m.types, m)?;
    Ok(())
}

/// Stream-verify a single function body `fi` of an already-scanned [`temen_encode::ScannedModule`]
/// with zero AST materialization (`#3470`).
pub fn verify_scanned_func_at(
    m: &temen_encode::ScannedModule<'_>,
    fi: usize,
) -> Result<(), EncodedVerifyError> {
    if fi >= m.bodies.len() || fi >= m.func_count() {
        return Err(temen_encode::DecodeError::UnexpectedEof.into());
    }
    let mut scratch = StreamScratch::default();
    let (f_params, f_results) = m
        .func_sig(fi)
        .ok_or(temen_encode::DecodeError::UnexpectedEof)?;
    let _ = verify_scanned_func(
        fi as u32,
        m.bodies[fi],
        m.body_blocks_off[fi],
        m.object,
        m.syms.as_ref(),
        f_params,
        f_results,
        m,
        &m.imports,
        &m.types,
        m.impl_exports.len(),
        m.memory.is_some(),
        None,
        &mut scratch,
    )?;
    Ok(())
}

/// Eagerly verify an already-scanned [`temen_encode::ScannedModule`] in parallel across v17 body
/// slices with zero AST materialization (`#3416`).
pub fn verify_scanned_module(
    m: &temen_encode::ScannedModule<'_>,
) -> Result<(), EncodedVerifyError> {
    let threads = temen_ir::par::threads(m.body_bytes() >= 1 << 16);
    verify_scanned_module_on(m, threads)
}

/// Like [`verify_scanned_module`], bounding body verification to `threads` threads.
pub fn verify_scanned_module_on(
    m: &temen_encode::ScannedModule<'_>,
    threads: usize,
) -> Result<(), EncodedVerifyError> {
    verify_pre_body_meta(
        m.memory.as_ref(),
        &m.data,
        &m.data_funcref_slots,
        &m.data_ptrs,
        &m.data_funcrefs,
        &m.tls,
        &m.data_exports,
        &m.imports,
        &m.types,
        m.func_count(),
        m.object,
    )?;
    let pic_check = verify_header_pic_facts_meta(m)?;
    verify_scanned_funcs(m, pic_check.as_ref(), threads)?;
    verify_post_body_meta(&m.exports, &m.impl_exports, &m.types, m)?;
    Ok(())
}

/// Verify an entire module. `Ok(())` is the only "accept".
pub fn verify_module(m: &Module) -> Result<(), VerifyError> {
    verify_module_on(m, threads_for(m))
}

/// Verify an object-dialect [`temen_ir::LinkUnit`]'s module for Stage 4 compile-once PIC shared
/// libraries (`#3192`). Runs the exact same single linear verification pass as [`verify_module`],
/// differing only in allowing pre-link object relocations (`data_ptrs`, `data_funcrefs`, `tls`,
/// and `tls` `data_exports`) that the domain linker relocates per domain at link time.
pub fn verify_link_unit_module(m: &Module) -> Result<(), VerifyError> {
    verify_module_impl(m, threads_for(m), true)
}

/// [`verify_module`], checking function bodies on up to `threads` threads (#2596). Every check is the
/// same, and so is the answer: the module-level checks run in order on the calling thread, and the
/// error from the bodies is the one an in-order pass meets first ([`verify_funcs`]). A build without
/// `temen-ir`'s `std` feature checks the bodies in order on the calling thread, whatever `threads`
/// says.
pub fn verify_module_on(m: &Module, threads: usize) -> Result<(), VerifyError> {
    verify_module_impl(m, threads, false)
}

fn verify_module_impl(m: &Module, threads: usize, object_unit: bool) -> Result<(), VerifyError> {
    verify_pre_body_meta(
        m.memory.as_ref(),
        &m.data,
        &m.data_funcref_slots,
        &m.data_ptrs,
        &m.data_funcrefs,
        &m.tls,
        &m.data_exports,
        &m.imports,
        &m.types,
        m.funcs.len(),
        object_unit,
    )?;
    verify_funcs(m, threads)?;
    verify_post_body_meta(&m.exports, &m.impl_exports, &m.types, m.funcs.as_slice())
}

#[allow(clippy::too_many_arguments)]
fn verify_pre_body_meta(
    memory: Option<&temen_ir::Memory>,
    data: &[temen_ir::Data],
    slots: &[u64],
    data_ptrs: &[temen_ir::DataPtr],
    data_funcrefs: &[temen_ir::DataFuncref],
    tls: &[temen_ir::Data],
    data_exports: &[temen_ir::DataExport],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
    n_funcs: usize,
    object_unit: bool,
) -> Result<(), VerifyError> {
    // A declared window must have a representable size (`1 << size_log2`, with the
    // mask `size - 1` well-defined). `size_log2 == 63` is the largest window.
    if let Some(mem) = memory {
        if mem.size_log2 >= 64 {
            return Err(VerifyError::MemorySizeTooLarge {
                size_log2: mem.size_log2,
            });
        }
    }
    // Data segments must fit within the declared window `[0, size)` (§3a / D40). The runtime
    // copies them in (and protects `readonly` ones) at instantiation, so an out-of-window or
    // memory-less segment is rejected here, fail-closed.
    for (i, d) in data.iter().enumerate() {
        let seg = i as u32;
        let Some(mem) = memory else {
            return Err(VerifyError::DataWithoutMemory { seg });
        };
        // Reject if `offset + len` overflows (`None`) or exceeds the window. Written as an explicit
        // match (not `is_none_or`, stabilized in 1.82) so this crate also compiles on the on-ramp's
        // pinned `rustc 1.81` (LLVM-18) toolchain — see DESIGN.md §20c.
        let end = d.offset.checked_add(d.bytes.len() as u64);
        let out_of_window = match end {
            Some(e) => e > mem.size(),
            None => true,
        };
        if out_of_window {
            return Err(VerifyError::DataOutOfWindow { seg });
        }
    }
    if !object_unit {
        // A runnable module carries no `data.ptr` relocations — `link` resolves them into the data
        // image and clears the list. A survivor means the module was never linked; its placeholder
        // bytes would be read unpatched, so it is fail-closed here (a data pointer has no execution
        // site to trap at, unlike the `data.sym`/`data.self` instruction forms).
        if let Some(p) = data_ptrs.first() {
            return Err(VerifyError::UnlinkedDataPtr { at: p.at });
        }
        // Likewise a runnable module carries no `data.funcref` relocations — `link` resolves each
        // into a baked function index and clears the list. A survivor was never linked; its
        // placeholder bytes would be loaded and dispatched unpatched.
        if let Some(r) = data_funcrefs.first() {
            return Err(VerifyError::UnlinkedDataFuncref { at: r.at });
        }
    }
    // #1830 — what `link` recorded of those it baked: the slots ascend, each clear of the one
    // before, and each is four bytes the data image lays down that name a function of this module.
    if let Some(i) = (1..slots.len()).find(|&i| slots[i] < slots[i - 1].saturating_add(4)) {
        return Err(VerifyError::DataFuncrefSlot { slot: i as u32 });
    }
    for (i, f) in temen_ir::data_funcref_targets_in(data, slots)
        .into_iter()
        .enumerate()
    {
        if !matches!(f, Some(f) if (f as usize) < n_funcs) {
            return Err(VerifyError::DataFuncrefSlot { slot: i as u32 });
        }
    }
    if !object_unit {
        // Likewise a thread-local template (#1715): `link` places it in the window as plain data,
        // and a runnable module carries no thread-local export.
        if !tls.is_empty() {
            return Err(VerifyError::UnlinkedTls);
        }
        if let Some(i) = data_exports.iter().position(|e| e.tls) {
            return Err(VerifyError::UnlinkedTlsExport { export: i });
        }
    }
    // Validate the import manifest (§7 / IMPORTS.md phase 1) in one pass, before `verify_func`
    // checks any call against it. Two properties per entry:
    //   - names must be uniquely resolvable — the instantiation policy binds by name, so an
    //     ambiguous manifest is fail-closed here, mirroring the export-name check below;
    //   - §3.5 shape: every import must reference a well-formed type-section entry of its declared
    //     kind — a `func` import a `Func` entry, an `interface` import an `Interface` entry whose
    //     elements all resolve to `Func` entries. Fail-closed before any binding act.
    for (ii, imp) in imports.iter().enumerate() {
        if imports[..ii].iter().any(|o| o.name == imp.name) {
            return Err(VerifyError::DuplicateImport { import: ii as u32 });
        }
        let shape_ok = match imp.shape {
            temen_ir::ImportShape::Func(t) => {
                matches!(types.get(t as usize), Some(temen_ir::TypeEntry::Func(_)))
            }
            temen_ir::ImportShape::Interface(t) => iface_well_formed(types, t),
        };
        if !shape_ok {
            return Err(VerifyError::ImportShapeInvalid { import: ii as u32 });
        }
    }
    Ok(())
}

fn verify_post_body_meta<F: FuncSigTable + ?Sized>(
    exports: &[temen_ir::Export],
    impl_exports: &[temen_ir::ImplExport],
    types: &[temen_ir::TypeEntry],
    funcs: &F,
) -> Result<(), VerifyError> {
    let n_funcs = funcs.len();
    // Named exports must point at a real function and be uniquely addressable (backends ignore the
    // table, but the host resolves `call("name")` through it, so a dangling/ambiguous name is
    // fail-closed here). The names seen so far are a set, so the check is linear in the exports
    // rather than quadratic (#2586); a repeated name fails at its second occurrence, as before.
    let mut export_names = BTreeSet::new();
    for (ei, e) in exports.iter().enumerate() {
        if e.func as usize >= n_funcs {
            return Err(VerifyError::ExportFuncOutOfRange {
                export: ei as u32,
                func: e.func,
            });
        }
        if !export_names.insert(e.name.as_str()) {
            return Err(VerifyError::DuplicateExport { export: ei as u32 });
        }
    }
    // Interface offers (IMPORTS.md §3.2): every per-op funcidx must be a real function (op `i`'s
    // signature IS that function's declared type, so a dangling index would leave the interface
    // unspecifiable), the op list must be non-empty, and names must be unique across *both*
    // export namespaces (the host wires offers by name).
    let mut impl_names = BTreeSet::new();
    for (ei, e) in impl_exports.iter().enumerate() {
        if e.ops.is_empty() {
            return Err(VerifyError::ImplExportEmpty { export: ei as u32 });
        }
        for (oi, &f) in e.ops.iter().enumerate() {
            if f as usize >= n_funcs {
                return Err(VerifyError::ImplExportFuncOutOfRange {
                    export: ei as u32,
                    op: oi as u32,
                    func: f,
                });
            }
        }
        // v6 (OQ3): the offer must implement its **declared** interface exactly — same op
        // count, and op `i`'s function type equal to the interface's op-`i` signature
        // (resolved through the type section's one index space). Makes "implemented the
        // wrong interface" a verify error, not a wiring surprise.
        let Some(iface) = resolve_interface_ops(types, e.interface) else {
            return Err(VerifyError::ImplExportIfaceOutOfRange {
                export: ei as u32,
                iface: e.interface,
            });
        };
        if e.ops.len() != iface.len() {
            return Err(VerifyError::ImplExportIfaceMismatch {
                export: ei as u32,
                op: e.ops.len().min(iface.len()) as u32,
            });
        }
        for (oi, (&f, want)) in e.ops.iter().zip(&iface).enumerate() {
            let Some((f_params, f_results)) = funcs.sig(f as usize) else {
                return Err(VerifyError::ImplExportFuncOutOfRange {
                    export: ei as u32,
                    op: oi as u32,
                    func: f,
                });
            };
            if f_params != want.params.as_slice() || f_results != want.results.as_slice() {
                return Err(VerifyError::ImplExportIfaceMismatch {
                    export: ei as u32,
                    op: oi as u32,
                });
            }
        }
        if !impl_names.insert(e.name.as_str()) || export_names.contains(e.name.as_str()) {
            return Err(VerifyError::DuplicateImplExport { export: ei as u32 });
        }
    }
    Ok(())
}

/// Resolve an interface type entry to its op signatures, returning `None` if malformed.
fn resolve_interface_ops(
    types: &[temen_ir::TypeEntry],
    t: u32,
) -> Option<Vec<&temen_ir::FuncType>> {
    match types.get(t as usize)? {
        temen_ir::TypeEntry::Interface(elems) => {
            let mut out = Vec::with_capacity(elems.len());
            for elem in elems {
                match types.get(elem.ty as usize)? {
                    temen_ir::TypeEntry::Func(ft) => out.push(ft),
                    temen_ir::TypeEntry::Interface(_) => return None,
                }
            }
            Some(out)
        }
        temen_ir::TypeEntry::Func(_) => None,
    }
}

/// Whether `m`'s capability egress is **manifest-complete** (IMPORTS.md §2.2): the module contains
/// no dynamic-mode capability dispatch (`call.cap` — dispatch on a runtime handle value), so the
/// import manifest is the *complete* list of interfaces the module can ever drive. A statically
/// checkable per-module property — tooling can report it, and a host policy may require it for
/// high-assurance slots. Reflection (`self.*`) is authority-neutral and does not affect the
/// bit: discovering a handle confers nothing without a `call.cap` to drive it, which the bit
/// catches. That exemption extends to a `call.cap` whose `type_id` **immediate** is the reserved
/// [`temen_ir::CAP_SELF_TYPE_ID`] and [`temen_ir::CAP_ATTEST_TYPE_ID`] — the self and attestation
/// namespaces' dispatch-form ops are authority-neutral reflection, statically identifiable from the
/// immediate, so querying them does not cost the completeness bit. Modules needing open-world
/// discovery (shells, plugin hosts) legitimately report `false` — their egress is bounded by
/// grants instead (the ocap bound).
pub fn manifest_complete(m: &Module) -> bool {
    m.funcs.iter().all(|f| {
        f.blocks.iter().all(|b| {
            !b.insts.iter().any(|i| {
                matches!(
                    i,
                    Inst::CapCall(c)
                        if c.type_id != temen_ir::CAP_SELF_TYPE_ID
                            && c.type_id != temen_ir::CAP_ATTEST_TYPE_ID
                )
                    // §3.5: dynamic-mode dispatch by type-section reference is dispatch on a
                    // runtime handle value — it costs the bit exactly like `call.cap`.
                    || matches!(i, Inst::CallImportDyn(_))
            })
        })
    })
}

/// Resolve import `import`'s op-`op` signature through the type section (the §3.5 view):
/// a flat `func` import has exactly op 0; a grouped import resolves its interface element.
fn import_op_sig<'a>(
    imports: &[temen_ir::Import],
    ts: &'a [temen_ir::TypeEntry],
    import: u32,
    op: u32,
) -> Option<&'a temen_ir::FuncType> {
    match imports.get(import as usize)?.shape {
        temen_ir::ImportShape::Func(t) => match (op, ts.get(t as usize)?) {
            (0, temen_ir::TypeEntry::Func(ft)) => Some(ft),
            _ => None,
        },
        temen_ir::ImportShape::Interface(t) => iface_op_sig(ts, t, op),
    }
}

/// Resolve an interned signature index (FuncType interning, #922) to its `FuncType`: the index
/// must be in range and name a `TypeEntry::Func`. `None` is a fail-closed verify error.
fn func_sig(ts: &[temen_ir::TypeEntry], t: u32) -> Option<&temen_ir::FuncType> {
    match ts.get(t as usize)? {
        temen_ir::TypeEntry::Func(ft) => Some(ft),
        temen_ir::TypeEntry::Interface(_) => None,
    }
}

/// Resolve interface entry `t`'s op-`op` signature, or `None` if `t` is not a well-formed
/// interface reference or `op` is out of range.
fn iface_op_sig(ts: &[temen_ir::TypeEntry], t: u32, op: u32) -> Option<&temen_ir::FuncType> {
    match ts.get(t as usize)? {
        temen_ir::TypeEntry::Interface(elems) => {
            match ts.get(elems.get(op as usize)?.ty as usize)? {
                temen_ir::TypeEntry::Func(ft) => Some(ft),
                temen_ir::TypeEntry::Interface(_) => None,
            }
        }
        temen_ir::TypeEntry::Func(_) => None,
    }
}

/// Whether `t` names a well-formed interface entry (every element a `Func` reference).
fn iface_well_formed(ts: &[temen_ir::TypeEntry], t: u32) -> bool {
    match ts.get(t as usize) {
        Some(temen_ir::TypeEntry::Interface(elems)) => elems
            .iter()
            .all(|e| matches!(ts.get(e.ty as usize), Some(temen_ir::TypeEntry::Func(_)))),
        _ => false,
    }
}

/// How many threads [`verify_module`] checks `m`'s function bodies on: the host's, for a module of at
/// least 16K instructions, about half a millisecond of checking against the tens of microseconds
/// threads take to start (#2596), else one.
fn threads_for(m: &Module) -> usize {
    let insts: usize = m
        .funcs
        .iter()
        .flat_map(|f| &f.blocks)
        .map(|b| b.insts.len())
        .sum();
    temen_ir::par::threads(insts >= 1 << 14)
}

/// Every function body ([`verify_func`]), shared among up to `threads` threads (#2596). The error is
/// the lowest-numbered failing function's, the one an in-order pass meets first
/// ([`temen_ir::par::try_each`]).
fn verify_funcs(m: &Module, threads: usize) -> Result<(), VerifyError> {
    let has_memory = m.memory.is_some();
    let fn_results: Vec<usize> = m.funcs.iter().map(|f| f.results.len()).collect();
    let scratch = || Scratch {
        fn_results: fn_results.clone(),
        ..Scratch::default()
    };
    let check = |scratch: &mut Scratch, fi: usize| {
        verify_func(
            fi as u32,
            &m.funcs[fi],
            &m.funcs,
            &m.imports,
            &m.types,
            m.impl_exports.len(),
            has_memory,
            scratch,
        )
    };
    temen_ir::par::try_each(m.funcs.len(), threads, scratch, check).map(drop)
}

/// Pre-built O(1) lookup tables for fail-closed verification of a v20 object unit's
/// `HeaderPicFacts` against its function bodies (`#3472`).
struct HeaderPicCheck {
    /// Indexed by `sym.0 * 2 + tls as usize`: `u32::MAX` if undeclared, else slot in `data_syms`.
    data_slot_by_sym: Vec<u32>,
    /// Indexed by `sym.0`: `u32::MAX` if undeclared, else slot in `ref_syms`.
    ref_slot_by_sym: Vec<u32>,
    /// Indexed by `import_idx`: `u32::MAX` if undeclared, else slot in `call_syms`.
    call_slot_by_import: Vec<u32>,
    data_len: usize,
    ref_len: usize,
    call_len: usize,
    expected_uses_data_top: bool,
    expected_flags: u8,
}

impl HeaderPicCheck {
    #[inline]
    fn data_slot(&self, sym: temen_encode::SymId, tls: bool) -> u32 {
        self.data_slot_by_sym
            .get((sym.0 as usize).saturating_mul(2) + tls as usize)
            .copied()
            .unwrap_or(u32::MAX)
    }

    #[inline]
    fn ref_slot(&self, sym: temen_encode::SymId) -> u32 {
        self.ref_slot_by_sym
            .get(sym.0 as usize)
            .copied()
            .unwrap_or(u32::MAX)
    }

    #[inline]
    fn call_slot(&self, import: u32) -> u32 {
        self.call_slot_by_import
            .get(import as usize)
            .copied()
            .unwrap_or(u32::MAX)
    }
}

/// Per-function PIC observations returned from parallel `verify_scanned_func` so the caller can
/// verify exact whole-unit coverage and canonical first-occurrence order against `HeaderPicFacts`.
#[derive(Default)]
struct FuncPicObserved {
    flags: u8,
    uses_data_top: bool,
    first_data: Vec<(u32, u32)>,
    first_ref: Vec<(u32, u32)>,
    first_call: Vec<(u32, u32)>,
}

fn verify_header_pic_facts_meta(
    m: &temen_encode::ScannedModule<'_>,
) -> Result<Option<HeaderPicCheck>, VerifyError> {
    let Some(ref hpf) = m.header_pic_facts else {
        return if m.object {
            Err(VerifyError::HeaderPicFactsMismatch)
        } else {
            Ok(None)
        };
    };
    if !m.object || (hpf.flags & !temen_encode::PIC_FLAGS_VALID_MASK != 0) {
        return Err(VerifyError::HeaderPicFactsMismatch);
    }

    let mut data_map: alloc::collections::BTreeMap<(&[u8], bool), u32> =
        alloc::collections::BTreeMap::new();
    for (idx, &(sym, tls)) in hpf.data_syms.iter().enumerate() {
        let bytes = m.syms.get(sym).ok_or(VerifyError::HeaderPicFactsMismatch)?;
        if data_map.insert((bytes, tls), idx as u32).is_some() {
            return Err(VerifyError::HeaderPicFactsMismatch);
        }
    }

    let mut ref_map: alloc::collections::BTreeMap<&[u8], u32> = alloc::collections::BTreeMap::new();
    for (idx, &sym) in hpf.ref_syms.iter().enumerate() {
        let bytes = m.syms.get(sym).ok_or(VerifyError::HeaderPicFactsMismatch)?;
        if ref_map.insert(bytes, idx as u32).is_some() {
            return Err(VerifyError::HeaderPicFactsMismatch);
        }
    }

    let mut call_slot_by_import = alloc::vec![u32::MAX; m.imports.len()];
    for (idx, &imp) in hpf.call_syms.iter().enumerate() {
        let Some(slot) = call_slot_by_import.get_mut(imp as usize) else {
            return Err(VerifyError::HeaderPicFactsMismatch);
        };
        if *slot != u32::MAX {
            return Err(VerifyError::HeaderPicFactsMismatch);
        }
        *slot = idx as u32;
    }

    let nsyms = m.syms.len();
    let mut data_slot_by_sym = alloc::vec![u32::MAX; nsyms.saturating_mul(2)];
    let mut ref_slot_by_sym = alloc::vec![u32::MAX; nsyms];
    for i in 0..nsyms {
        let bytes = m
            .syms
            .get(temen_encode::SymId(i as u32))
            .ok_or(VerifyError::HeaderPicFactsMismatch)?;
        if let Some(&slot) = data_map.get(&(bytes, false)) {
            data_slot_by_sym[i * 2] = slot;
        }
        if let Some(&slot) = data_map.get(&(bytes, true)) {
            data_slot_by_sym[i * 2 + 1] = slot;
        }
        if let Some(&slot) = ref_map.get(bytes) {
            ref_slot_by_sym[i] = slot;
        }
    }

    Ok(Some(HeaderPicCheck {
        data_slot_by_sym,
        ref_slot_by_sym,
        call_slot_by_import,
        data_len: hpf.data_syms.len(),
        ref_len: hpf.ref_syms.len(),
        call_len: hpf.call_syms.len(),
        expected_uses_data_top: hpf.uses_data_top,
        expected_flags: hpf.flags,
    }))
}

#[inline]
fn record_first_pic_slot(
    seen: &mut Vec<u32>,
    epoch: u32,
    slot: u32,
    ord: u32,
    out: &mut Vec<(u32, u32)>,
) {
    let idx = slot as usize;
    if seen.len() <= idx {
        seen.resize(idx + 1, 0);
    }
    if seen[idx] != epoch {
        seen[idx] = epoch;
        out.push((slot, ord));
    }
}

fn check_canonical_pic_order(first_seen: &[Option<(usize, u32)>]) -> Result<(), VerifyError> {
    let mut prev: Option<(usize, u32)> = None;
    for &entry in first_seen {
        let pos = entry.ok_or(VerifyError::HeaderPicFactsMismatch)?;
        if let Some(p) = prev {
            if pos <= p {
                return Err(VerifyError::HeaderPicFactsMismatch);
            }
        }
        prev = Some(pos);
    }
    Ok(())
}

/// Reusable per-worker buffers for zero-AST streaming function verification (`#3416`).
struct StreamScratch<'a> {
    stream: temen_encode::FuncStream<'a>,
    tree: Tree,
    types: Vec<ValType>,
    start: Vec<usize>,
    end: Vec<usize>,
    block_parents: Vec<u32>,
    block_param_tys: Vec<ValType>,
    block_param_spans: Vec<(usize, usize)>,
    cur_params: Vec<ValType>,
    cur_captures: Vec<(BlockIdx, ValIdx)>,
    deferred_captures: Vec<(u32, u32)>,
    deferred_edges: Vec<(u32, BlockIdx, usize, usize)>,
    deferred_edge_tys: Vec<ValType>,
    pic_epoch: u32,
    pic_data_seen: Vec<u32>,
    pic_ref_seen: Vec<u32>,
    pic_call_seen: Vec<u32>,
}

impl Default for StreamScratch<'_> {
    fn default() -> Self {
        Self {
            stream: temen_encode::FuncStream::new(),
            tree: Tree::default(),
            types: Vec::new(),
            start: Vec::new(),
            end: Vec::new(),
            block_parents: Vec::new(),
            block_param_tys: Vec::new(),
            block_param_spans: Vec::new(),
            cur_params: Vec::new(),
            cur_captures: Vec::new(),
            deferred_captures: Vec::new(),
            deferred_edges: Vec::new(),
            deferred_edge_tys: Vec::new(),
            pic_epoch: 0,
            pic_data_seen: Vec::new(),
            pic_ref_seen: Vec::new(),
            pic_call_seen: Vec::new(),
        }
    }
}

/// Stream-verify every v20 function body slice in parallel with zero AST materialization (`#3416`),
/// checking object-dialect `HeaderPicFacts` parity in the same pass (`#3472`).
fn verify_scanned_funcs<'a>(
    m: &'a temen_encode::ScannedModule<'_>,
    pic_check: Option<&HeaderPicCheck>,
    threads: usize,
) -> Result<(), EncodedVerifyError> {
    let has_memory = m.memory.is_some();
    let syms = m.syms.as_ref();
    let check = |scratch: &mut StreamScratch<'a>, fi: usize| {
        let (f_params, f_results) = m
            .func_sig(fi)
            .ok_or(temen_encode::DecodeError::UnexpectedEof)?;
        verify_scanned_func(
            fi as u32,
            m.bodies[fi],
            m.body_blocks_off[fi],
            m.object,
            syms,
            f_params,
            f_results,
            m,
            &m.imports,
            &m.types,
            m.impl_exports.len(),
            has_memory,
            pic_check,
            scratch,
        )
    };
    let observed =
        temen_ir::par::try_each(m.bodies.len(), threads, StreamScratch::<'a>::default, check)?;
    if let Some(pc) = pic_check {
        let mut all_flags = 0u8;
        let mut all_data_top = false;
        let mut first_data: Vec<Option<(usize, u32)>> = alloc::vec![None; pc.data_len];
        let mut first_ref: Vec<Option<(usize, u32)>> = alloc::vec![None; pc.ref_len];
        let mut first_call: Vec<Option<(usize, u32)>> = alloc::vec![None; pc.call_len];
        for (fi, obs) in observed.iter().enumerate() {
            all_flags |= obs.flags;
            all_data_top |= obs.uses_data_top;
            for &(slot, ord) in &obs.first_data {
                if let Some(cell) = first_data.get_mut(slot as usize) {
                    cell.get_or_insert((fi, ord));
                }
            }
            for &(slot, ord) in &obs.first_ref {
                if let Some(cell) = first_ref.get_mut(slot as usize) {
                    cell.get_or_insert((fi, ord));
                }
            }
            for &(slot, ord) in &obs.first_call {
                if let Some(cell) = first_call.get_mut(slot as usize) {
                    cell.get_or_insert((fi, ord));
                }
            }
        }
        if all_flags != pc.expected_flags || all_data_top != pc.expected_uses_data_top {
            return Err(VerifyError::HeaderPicFactsMismatch.into());
        }
        check_canonical_pic_order(&first_data)?;
        check_canonical_pic_order(&first_ref)?;
        check_canonical_pic_order(&first_call)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn verify_scanned_func<'a, F: FuncSigTable + ?Sized>(
    fi: u32,
    body: &'a [u8],
    blocks_off: usize,
    object: bool,
    syms: temen_encode::SymTableRef<'a>,
    f_params: &[ValType],
    f_results: &[ValType],
    funcs: &F,
    imports: &[temen_ir::Import],
    type_section: &[temen_ir::TypeEntry],
    n_impl_exports: usize,
    has_memory: bool,
    pic_check: Option<&HeaderPicCheck>,
    s: &mut StreamScratch<'a>,
) -> Result<FuncPicObserved, EncodedVerifyError> {
    let nblocks = s.stream.open(body, blocks_off, object, syms)?;
    if nblocks == 0 {
        // Ensure zero trailing bytes even on empty-block malformed bodies.
        s.stream.finish()?;
        return Err(VerifyError::EntryParamsMismatch { func: fi }.into());
    }
    s.types.clear();
    s.start.clear();
    s.end.clear();
    s.block_parents.clear();
    s.block_param_tys.clear();
    s.block_param_spans.clear();
    s.deferred_captures.clear();
    s.deferred_edges.clear();
    s.deferred_edge_tys.clear();
    let mut obs = FuncPicObserved::default();
    if pic_check.is_some() {
        s.pic_epoch = s.pic_epoch.wrapping_add(1);
        if s.pic_epoch == 0 {
            s.pic_data_seen.fill(0);
            s.pic_ref_seen.fill(0);
            s.pic_call_seen.fill(0);
            s.pic_epoch = 1;
        }
    }
    let mut inst_ord: u32 = 0;

    while let Some((bi, parent, ninsts)) = s
        .stream
        .next_block(&mut s.cur_params, &mut s.cur_captures)?
    {
        if bi == 0 && s.cur_params.as_slice() != f_params {
            return Err(VerifyError::EntryParamsMismatch { func: fi }.into());
        }
        if parent as usize >= (bi as usize).max(1) {
            return Err(VerifyError::ParentNotEarlier {
                func: fi,
                block: bi,
                parent,
            }
            .into());
        }
        s.block_parents.push(parent);
        let p_lo = s.block_param_tys.len();
        s.block_param_tys.extend_from_slice(&s.cur_params);
        s.block_param_spans.push((p_lo, s.block_param_tys.len()));

        let lo = s.types.len();
        s.start.push(lo);
        s.types.extend_from_slice(&s.cur_params);

        for &(a, v) in &s.cur_captures {
            if bi == 0 || a >= bi {
                return Err(VerifyError::CaptureNotAncestor {
                    func: fi,
                    block: bi,
                    captured: a,
                }
                .into());
            }
            let ancestor = &s.types[s.start[a as usize]..s.end[a as usize]];
            let t = ancestor
                .get(v as usize)
                .copied()
                .ok_or(VerifyError::CaptureOutOfRange {
                    func: fi,
                    block: bi,
                    captured: a,
                    value: v,
                })?;
            s.types.push(t);
            s.deferred_captures.push((bi, a));
        }

        for _ in 0..ninsts {
            let inst = s.stream.next_inst()?;
            if let Some(pc) = pic_check {
                let ord = inst_ord;
                inst_ord = inst_ord.wrapping_add(1);
                match &inst {
                    temen_encode::StreamInst::DataSym { sym, tls, .. } => {
                        let slot = pc.data_slot(*sym, *tls);
                        if slot == u32::MAX {
                            return Err(VerifyError::HeaderPicFactsMismatch.into());
                        }
                        record_first_pic_slot(
                            &mut s.pic_data_seen,
                            s.pic_epoch,
                            slot,
                            ord,
                            &mut obs.first_data,
                        );
                    }
                    temen_encode::StreamInst::RefSym { sym, .. } => {
                        let slot = pc.ref_slot(*sym);
                        if slot == u32::MAX {
                            return Err(VerifyError::HeaderPicFactsMismatch.into());
                        }
                        record_first_pic_slot(
                            &mut s.pic_ref_seen,
                            s.pic_epoch,
                            slot,
                            ord,
                            &mut obs.first_ref,
                        );
                    }
                    temen_encode::StreamInst::CallSym { import, .. } => {
                        let slot = pc.call_slot(*import);
                        if slot == u32::MAX {
                            return Err(VerifyError::HeaderPicFactsMismatch.into());
                        }
                        record_first_pic_slot(
                            &mut s.pic_call_seen,
                            s.pic_epoch,
                            slot,
                            ord,
                            &mut obs.first_call,
                        );
                    }
                    temen_encode::StreamInst::Plain(Inst::DataTop) => {
                        if !pc.expected_uses_data_top {
                            return Err(VerifyError::HeaderPicFactsMismatch.into());
                        }
                        obs.uses_data_top = true;
                    }
                    temen_encode::StreamInst::Plain(Inst::RefFunc { .. }) => {
                        obs.flags |= temen_ir::pic_flag::USES_REF_FUNC;
                    }
                    temen_encode::StreamInst::Plain(Inst::ThreadSpawn { .. }) => {
                        obs.flags |=
                            temen_ir::pic_flag::USES_REF_FUNC | temen_ir::pic_flag::USES_THREADS;
                    }
                    temen_encode::StreamInst::Plain(
                        Inst::ContNew { .. } | Inst::ContResume { .. } | Inst::Suspend { .. },
                    ) => {
                        obs.flags |= temen_ir::pic_flag::USES_FIBERS;
                    }
                    temen_encode::StreamInst::Plain(Inst::SetJmp { .. } | Inst::LongJmp { .. }) => {
                        obs.flags |= temen_ir::pic_flag::USES_SETJMP;
                    }
                    temen_encode::StreamInst::Plain(Inst::DataSelf { tls: true, .. }) => {
                        obs.flags |=
                            temen_ir::pic_flag::USES_DATA_SELF | temen_ir::pic_flag::USES_TLS_SELF;
                    }
                    temen_encode::StreamInst::Plain(Inst::DataSelf { tls: false, .. }) => {
                        obs.flags |= temen_ir::pic_flag::USES_DATA_SELF;
                    }
                    _ => {}
                }
                if obs.flags & !pc.expected_flags != 0 {
                    return Err(VerifyError::HeaderPicFactsMismatch.into());
                }
            }
            type_stream_inst(
                fi,
                bi,
                &inst,
                &s.stream,
                &s.types[lo..],
                has_memory,
                funcs,
                imports,
                type_section,
                n_impl_exports,
            )?
            .append_to(&mut s.types);
        }

        let term = s.stream.read_term()?;
        let deferred_edges = &mut s.deferred_edges;
        let deferred_edge_tys = &mut s.deferred_edge_tys;
        check_stream_terminator(
            fi,
            bi,
            term,
            &s.stream,
            &s.types[lo..],
            type_section,
            f_results,
            funcs,
            |cx, target, args| {
                let e_lo = deferred_edge_tys.len();
                for &v in args {
                    deferred_edge_tys.push(cx.type_of(v)?);
                }
                deferred_edges.push((cx.bi, target, e_lo, deferred_edge_tys.len()));
                Ok(())
            },
        )?;
        s.end.push(s.types.len());
    }
    s.stream.finish()?;

    // Build the O(1) dominance certificate tree once from `block_parents` and check all captures
    // and branch edges against it (exact parity with `verify_func`).
    s.tree.build_from_parents(fi, &s.block_parents)?;
    for &(bi, captured) in &s.deferred_captures {
        if !s.tree.is_ancestor(captured, s.block_parents[bi as usize]) {
            return Err(VerifyError::CaptureNotAncestor {
                func: fi,
                block: bi,
                captured,
            }
            .into());
        }
    }
    for &(src_bi, target, e_lo, e_hi) in &s.deferred_edges {
        let Some(&(p_lo, p_hi)) = s.block_param_spans.get(target as usize) else {
            return Err(VerifyError::BlockOutOfRange {
                func: fi,
                block: src_bi,
                target,
            }
            .into());
        };
        if target != 0 && !s.tree.is_ancestor(s.block_parents[target as usize], src_bi) {
            return Err(VerifyError::ParentNotDominating {
                func: fi,
                block: src_bi,
                target,
            }
            .into());
        }
        let want = &s.block_param_tys[p_lo..p_hi];
        let got = &s.deferred_edge_tys[e_lo..e_hi];
        if got.len() != want.len() {
            return Err(VerifyError::ArgCountMismatch {
                func: fi,
                block: src_bi,
                target,
                expected: want.len(),
                found: got.len(),
            }
            .into());
        }
        for (&found, &expected) in got.iter().zip(want.iter()) {
            if found != expected {
                return Err(VerifyError::TypeMismatch {
                    func: fi,
                    block: src_bi,
                    expected,
                    found,
                }
                .into());
            }
        }
    }
    Ok(obs)
}

/// What [`verify_func`] keeps from one function of a module to the next, so the functions share one
/// set of buffers.
#[derive(Default)]
struct Scratch {
    /// Each function's result count, for `Inst::result_count` (used to trace a `gc.roots` constant
    /// mask through the block's value numbering).
    fn_results: Vec<usize>,
    tree: Tree,
    /// The value types of the function's checked blocks, end to end: each block's params, its
    /// captures', then its results'. The block being checked is the tail, and a capture reads its
    /// value's type from an earlier block's run.
    types: Vec<ValType>,
    /// Where each checked block's run starts in `types`.
    start: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn verify_func(
    fi: u32,
    f: &Func,
    funcs: &[Func],
    imports: &[temen_ir::Import],
    type_section: &[temen_ir::TypeEntry],
    n_impl_exports: usize,
    has_memory: bool,
    s: &mut Scratch,
) -> Result<(), VerifyError> {
    // Per function: the entry block's parameters are the function's parameters.
    match f.blocks.first() {
        Some(entry) if entry.params == f.params => {}
        Some(_) => return Err(VerifyError::EntryParamsMismatch { func: fi }),
        // A function with no blocks cannot return; treat as ill-formed.
        None => return Err(VerifyError::EntryParamsMismatch { func: fi }),
    }

    s.tree.build(fi, f)?;
    s.types.clear();
    s.start.clear();
    for (bi, b) in f.blocks.iter().enumerate() {
        let bi = bi as u32;
        // Seed the block's types with its declared parameter types, then its captures'.
        let lo = s.types.len();
        s.start.push(lo);
        s.types.extend_from_slice(&b.params);
        for &(a, v) in &b.captures {
            // Rule 2: a capture names a proper ancestor, which dominates this block by rule 1. An
            // ancestor comes before its descendants, so its types are already checked.
            if bi == 0 || !s.tree.is_ancestor(a, b.parent) {
                return Err(VerifyError::CaptureNotAncestor {
                    func: fi,
                    block: bi,
                    captured: a,
                });
            }
            let ancestor = &s.types[s.start[a as usize]..s.start[a as usize + 1]];
            let t = ancestor
                .get(v as usize)
                .copied()
                .ok_or(VerifyError::CaptureOutOfRange {
                    func: fi,
                    block: bi,
                    captured: a,
                    value: v,
                })?;
            s.types.push(t);
        }

        for inst in &b.insts {
            // The single per-instruction dispatch (#895): check operands + append result types.
            let before = s.types.len();
            type_inst(
                fi,
                bi,
                inst,
                &s.types[lo..],
                has_memory,
                funcs,
                imports,
                type_section,
                n_impl_exports,
                true,
            )?
            .append_to(&mut s.types);
            // The appended arity is the value-numbering contract `const_i64_in_block` reads back
            // through `result_count`; a drift would mis-trace the `gc.roots` constant mask. One
            // dispatch now feeds both, so this asserts they agree (debug builds; the fuzz gates the
            // release contract).
            debug_assert_eq!(
                s.types.len() - before,
                inst.result_count(&s.fn_results, type_section),
                "type_inst arity disagrees with Inst::result_count"
            );
        }

        let tree = &s.tree;
        check_terminator(
            fi,
            bi,
            &b.term,
            &s.types[lo..],
            type_section,
            &f.results,
            funcs,
            |cx, target, args| check_edge(cx, target, args, tree, f),
        )?;
    }
    Ok(())
}

/// A function's dominance certificate (#2454, DESIGN.md §3a), numbered so that "is `a` an
/// ancestor of `b`" costs O(1): each block's pre-order position and subtree size. Building it is two
/// linear loops, and needs no recursion, because every parent comes before its children.
#[derive(Default)]
struct Tree {
    pre: Vec<u32>,
    size: Vec<u32>,
}

impl Tree {
    /// Check that the entry names no parent and every other block an earlier one, then number
    /// `f`'s tree into this one's buffers.
    fn build(&mut self, fi: u32, f: &Func) -> Result<(), VerifyError> {
        let n = f.blocks.len();
        for (bi, b) in f.blocks.iter().enumerate() {
            if b.parent as usize >= bi.max(1) {
                return Err(VerifyError::ParentNotEarlier {
                    func: fi,
                    block: bi as u32,
                    parent: b.parent,
                });
            }
        }
        self.number_from(n, |b| f.blocks[b].parent as usize);
        Ok(())
    }

    /// Build from a flat `parents` slice (used by zero-AST streaming verification, `#3416`).
    fn build_from_parents(&mut self, fi: u32, parents: &[u32]) -> Result<(), VerifyError> {
        for (bi, &parent) in parents.iter().enumerate() {
            if parent as usize >= bi.max(1) {
                return Err(VerifyError::ParentNotEarlier {
                    func: fi,
                    block: bi as u32,
                    parent,
                });
            }
        }
        self.number_from(parents.len(), |b| parents[b] as usize);
        Ok(())
    }

    fn number_from(&mut self, n: usize, parent_of: impl Fn(usize) -> usize) {
        let (pre, size) = (&mut self.pre, &mut self.size);
        size.clear();
        size.resize(n, 1);
        pre.clear();
        pre.resize(n, 0);
        // A block's subtree takes the positions after its own, its children's one after another,
        // last child first. Walking back, a block's subtree is complete when it is reached, and its
        // parent's size so far is its offset from its parent: one, plus its later siblings' sizes.
        for b in (1..n).rev() {
            let p = parent_of(b);
            pre[b] = size[p];
            size[p] += size[b];
        }
        for b in 1..n {
            pre[b] += pre[parent_of(b)];
        }
    }

    /// Whether `a` is `b` or an ancestor of `b`.
    fn is_ancestor(&self, a: BlockIdx, b: BlockIdx) -> bool {
        match (self.pre.get(a as usize), self.pre.get(b as usize)) {
            (Some(&pa), Some(&pb)) => pa <= pb && pb < pa + self.size[a as usize],
            _ => false,
        }
    }
}

/// Per-block SSA value **types** for a function: each block's declared params, its captures' types,
/// then every instruction's result type(s) — exactly the assignment [`verify_func`] performs while
/// checking.
/// Indexing `func_value_types(..)[block][value_idx]` gives the type of block-local value
/// `value_idx`, which the interpreter's debugger uses to reconstruct a typed value from its
/// (untyped) storage slot. Assumes `f` is **verified**: it derives every value's type from the
/// *same* [`type_inst`] dispatch `verify_func` uses (run with `check = false`), so the two cannot
/// drift — the "keep in sync" hazard the `gc.roots` mask-trace once depended on is gone. On an
/// unverified function it degrades gracefully (a value whose type can't be derived is simply absent
/// from the vector) rather than erroring.
pub fn func_value_types(
    f: &Func,
    funcs: &[Func],
    type_section: &[temen_ir::TypeEntry],
    has_memory: bool,
) -> Vec<Vec<ValType>> {
    let mut out: Vec<Vec<ValType>> = Vec::with_capacity(f.blocks.len());
    for b in &f.blocks {
        // A capture has its ancestor's value's type; an ancestor comes first, so it is typed.
        let mut types = b.params.clone();
        types.extend(b.captures.iter().filter_map(|&(a, v)| {
            out.get(a as usize)
                .and_then(|t: &Vec<ValType>| t.get(v as usize))
                .copied()
        }));
        out.push(type_insts(b, types, funcs, type_section, has_memory));
    }
    out
}

/// [`func_value_types`] for one block of `f`: its params, its captures', then every instruction's
/// result type(s). For a caller that needs one block's types, without paying for the whole
/// function's (temen-opt's inliner types the block it splits, once per splice), unless the block
/// captures: a capture's type is its ancestor's.
pub fn block_value_types(
    f: &Func,
    bi: usize,
    funcs: &[Func],
    type_section: &[temen_ir::TypeEntry],
    has_memory: bool,
) -> Vec<ValType> {
    let b = &f.blocks[bi];
    if !b.captures.is_empty() {
        return func_value_types(f, funcs, type_section, has_memory).swap_remove(bi);
    }
    type_insts(b, b.params.clone(), funcs, type_section, has_memory)
}

/// Number of SSA result values produced by `inst` in `m`, derived from the single [`type_inst`]
/// dispatch (`check = false`, zero allocation).
pub fn inst_result_count(inst: &Inst, m: &Module) -> usize {
    match type_inst(
        0,
        0,
        inst,
        &[],
        m.memory.is_some(),
        m.funcs.as_slice(),
        &m.imports,
        &m.types,
        m.impl_exports.len(),
        false,
    ) {
        Ok(InstResults::None) | Err(_) => 0,
        Ok(InstResults::One(_)) => 1,
        Ok(InstResults::Two(_, _)) => 2,
        Ok(InstResults::Row(row)) => row.len(),
    }
}

/// Extend a block's types (`types`: its params' and captures') with its instructions' results.
fn type_insts(
    b: &Block,
    mut types: Vec<ValType>,
    funcs: &[Func],
    type_section: &[temen_ir::TypeEntry],
    has_memory: bool,
) -> Vec<ValType> {
    for inst in &b.insts {
        // The typing-only walk shares the one [`type_inst`] dispatch with `check = false`: operand
        // and structural checks short-circuit, so it derives result types from an unverified function
        // without rejecting it (`imports`/`n_impl_exports` are only read on the checked paths, so the
        // empties here are never consulted). An op whose type can't be derived contributes nothing.
        if let Ok(res) = type_inst(
            0,
            0,
            inst,
            &types,
            has_memory,
            funcs,
            &[],
            type_section,
            0,
            false,
        ) {
            res.append_to(&mut types);
        }
    }
    types
}

/// The result types one instruction appends to the running SSA type vector — the return of the
/// single [`type_inst`] dispatch. Alloc-free for the common 0/1/2-result cases; a call's variable
/// result row is a borrow of the callee/signature it resolved (`funcs`/`types` outlive the walk).
enum InstResults<'a> {
    /// No value (`store`, the bulk-memory ops, `longjmp`, `set`, a bare fence).
    None,
    /// One result — the vast majority of ops.
    One(ValType),
    /// A `(status, value)` pair: `cont.resume`'s `(i32, i64)`, `thread.join`'s `(i64, i64)`.
    Two(ValType, ValType),
    /// A call's result row (`callee.results` / `types[sig].results`).
    Row(&'a [ValType]),
}

impl InstResults<'_> {
    /// Append these results to the running type vector, in order.
    fn append_to(&self, out: &mut Vec<ValType>) {
        match self {
            InstResults::None => {}
            InstResults::One(t) => out.push(*t),
            InstResults::Two(a, b) => {
                out.push(*a);
                out.push(*b);
            }
            InstResults::Row(r) => out.extend_from_slice(r),
        }
    }
}

/// A resolved signature's result row, or nothing when it didn't resolve — the typing-only
/// (`check = false`) shape for the call-import ops: [`block_value_types`] derives result types from
/// the interned `sig` when it resolves and simply omits the value otherwise (graceful degradation on
/// an unverified function), never rejecting.
fn row_or_none(ft: Option<&temen_ir::FuncType>) -> InstResults<'_> {
    match ft {
        Some(ft) => InstResults::Row(&ft.results),
        None => InstResults::None,
    }
}

/// Check one instruction's operands against the running type vector and return the
/// result type to append (`None` for `Store`). Operands must reference
/// strictly-earlier indices.
/// The **one** per-instruction dispatch (#895): check an instruction's operands against the running
/// SSA type vector and return the result types it appends. Every opcode lives in exactly one arm —
/// the whole-module-dependent ops (`call`/`call.dyn`/`call.cap`/the import & iface calls,
/// `ref.func`, `thread.spawn`, `cont.resume`, the reflection ops) fold in here rather than being
/// checked in a parallel chain in [`verify_func`], so there is no ordering-sensitive `if let` cascade
/// and no `unreachable!()` arm. `check` selects the two callers: `verify_func` runs `check = true`
/// (operands + structural rules enforced); [`block_value_types`] runs `check = false`, where the
/// checks short-circuit and the same dispatch derives result types from an unverified function
/// (`Cx::check`). Operands must reference strictly-earlier indices. `Store` and the other no-result
/// ops return [`InstResults::None`].
#[allow(clippy::too_many_arguments)]
fn type_inst<'a, F: FuncSigTable + ?Sized>(
    fi: u32,
    bi: u32,
    inst: &Inst,
    types: &[ValType],
    has_memory: bool,
    funcs: &'a F,
    imports: &[temen_ir::Import],
    type_section: &'a [temen_ir::TypeEntry],
    n_impl_exports: usize,
    check: bool,
) -> Result<InstResults<'a>, VerifyError> {
    let cx = Cx {
        fi,
        bi,
        types,
        check,
    };
    // #2534 — every host-dispatched call fits the JIT's argument buffer (`CAP_MAX_ARITY` words each
    // way). A signature index that names no function is the arm's own `CallSigInvalid` below.
    if let (true, Some((sig, _))) = (check, inst.host_call()) {
        check_host_call_arity(&cx, type_section, sig)?;
    }
    // `Store` is the only instruction that yields no value; handle it up front so the
    // main match can produce a single result type.
    if let Inst::Store {
        op, addr, value, ..
    } = inst
    {
        if !has_memory {
            return Err(VerifyError::MemoryNotDeclared {
                func: fi,
                block: bi,
            });
        }
        cx.expect(*addr, ValType::I64)?;
        cx.expect(*value, op.info().1)?;
        return Ok(InstResults::None);
    }
    // Bulk-memory ops (from `llvm.memcpy`/`memmove`/`memset`) — no-result, whole-span confined.
    // `dst`/`src`/`len` are `i64`; `MemFill`'s `val` is the `i32` fill byte.
    if let Inst::MemCopy { dst, src, len } | Inst::MemMove { dst, src, len } = inst {
        if !has_memory {
            return Err(VerifyError::MemoryNotDeclared {
                func: fi,
                block: bi,
            });
        }
        cx.expect(*dst, ValType::I64)?;
        cx.expect(*src, ValType::I64)?;
        cx.expect(*len, ValType::I64)?;
        return Ok(InstResults::None);
    }
    if let Inst::MemFill { dst, val, len } = inst {
        if !has_memory {
            return Err(VerifyError::MemoryNotDeclared {
                func: fi,
                block: bi,
            });
        }
        cx.expect(*dst, ValType::I64)?;
        cx.expect(*val, ValType::I32)?;
        cx.expect(*len, ValType::I64)?;
        return Ok(InstResults::None);
    }
    // §12 atomic store — the other no-result memory op.
    if let Inst::AtomicStore {
        ty, addr, value, ..
    } = inst
    {
        if !has_memory {
            return Err(VerifyError::MemoryNotDeclared {
                func: fi,
                block: bi,
            });
        }
        cx.expect(*addr, ValType::I64)?;
        cx.expect(*value, ty.val())?;
        return Ok(InstResults::None);
    }
    // §17 `v128.store` — the third no-result memory op (a 16-byte masked access).
    if let Inst::V128Store { addr, value, .. } = inst {
        if !has_memory {
            return Err(VerifyError::MemoryNotDeclared {
                func: fi,
                block: bi,
            });
        }
        cx.expect(*addr, ValType::I64)?;
        cx.expect(*value, ValType::V128)?;
        return Ok(InstResults::None);
    }
    // `setjmp`/`longjmp` (the non-local jump): both touch the guest `jmp_buf` token in window memory,
    // so both require a declared window. `setjmp` takes an `i64` buffer address, yields `i32` (0 on the
    // direct call, the long-jump value on re-entry); `longjmp` takes the `i64` address + an `i32` value
    // and yields no result (a `noreturn` control op).
    if let Inst::SetJmp { buf } = inst {
        if !has_memory {
            return Err(VerifyError::MemoryNotDeclared {
                func: fi,
                block: bi,
            });
        }
        cx.expect(*buf, ValType::I64)?;
        return Ok(InstResults::One(ValType::I32));
    }
    if let Inst::LongJmp { buf, val } = inst {
        if !has_memory {
            return Err(VerifyError::MemoryNotDeclared {
                func: fi,
                block: bi,
            });
        }
        cx.expect(*buf, ValType::I64)?;
        cx.expect(*val, ValType::I32)?;
        return Ok(InstResults::None);
    }
    let ty = match inst {
        Inst::ConstI32(_) => ValType::I32,
        Inst::ConstI64(_) => ValType::I64,
        // Link-form data addresses (the `call.sym` analogue for data): type as the `i64` address
        // they resolve to, so a pre-link *unit* type-checks. `link` rewrites them to `ConstI64`
        // before anything runs; if one ever survives into an executed module the backends fail
        // closed (they never reach a legitimate execution path).
        Inst::DataSym(_) | Inst::DataSelf { .. } | Inst::DataTop => ValType::I64,
        // The link-form function reference (#2203) likewise types as the `i32` funcref `link`
        // rewrites it to (`ref.func`).
        Inst::RefSym { .. } => ValType::I32,
        // §7 executable named import (IMPORTS.md phase 1): the index must name a declared import
        // and the call's self-describing `sig` must equal the manifest's — the canonical-interface
        // check `call.cap` cannot have (its sig is self-asserted). No handle operand (v8): the slot
        // binding identifies the capability. Appends the interned sig's result row.
        Inst::CallImport(c) => {
            return check_call_import(&cx, imports, type_section, c.import, c.op, c.sig, &c.args);
        }
        // §3.5 dynamic-mode dispatch by type-section reference: `ty` names a well-formed interface,
        // `op` in range, and the self-describing `sig` equals the resolution — the same
        // canonical-interface check as static mode, at load.
        Inst::CallImportDyn(c) => {
            return check_call_import_dyn(&cx, type_section, c.ty, c.op, c.sig, c.handle, &c.args);
        }
        // §7/§22 symbolic call (v8): `call.sym` verifies exactly like a *flat* manifest import call
        // (op 0), plus its legacy handle operand (i32, ignored by manifest dispatch — live only to
        // the linker). Executable when the instance binds the name; the linker's rewrite target when
        // resolved first. One rule, both consumers.
        Inst::CallSym(c) => {
            return check_call_sym(
                &cx,
                imports,
                type_section,
                c.import,
                c.sig,
                c.handle,
                &c.args,
            );
        }
        // Phase-2 `import.attach`: the index must name a declared **rebindable** import (attaching to
        // a `required` slot would break its immutability-per-instance); the handle is an ordinary
        // forgeable `i32` (validity is the runtime's §3c check at attach). Appends the `i32` status.
        Inst::ImportAttach { import, handle } => {
            if check {
                if imports.get(*import as usize).is_none() {
                    return Err(VerifyError::UnresolvedImport {
                        func: fi,
                        block: bi,
                        import: *import,
                    });
                }
                if imports[*import as usize].mode != temen_ir::ImportMode::Rebindable {
                    return Err(VerifyError::AttachNotRebindable {
                        func: fi,
                        block: bi,
                        import: *import,
                    });
                }
                cx.expect(*handle, ValType::I32)?;
            }
            return Ok(InstResults::One(ValType::I32));
        }
        // §3.5 `export.handle`: the index must name a declared impl export; appends the reified `i32`.
        Inst::ExportHandle { export } => {
            if check && *export as usize >= n_impl_exports {
                return Err(VerifyError::ExportHandleOutOfRange {
                    func: fi,
                    block: bi,
                    export: *export,
                });
            }
            return Ok(InstResults::One(ValType::I32));
        }
        // §3.5 reflection: reference a well-formed interface entry of *this* module's type section;
        // `covers` also takes a forgeable `i32` handle. Each appends an `i32`.
        Inst::CapSelfTypeId { ty } => {
            if check && !iface_well_formed(type_section, *ty) {
                return Err(VerifyError::DynIfaceInvalid {
                    func: fi,
                    block: bi,
                    ty: *ty,
                });
            }
            return Ok(InstResults::One(ValType::I32));
        }
        Inst::CapSelfCovers { handle, ty } => {
            if check && !iface_well_formed(type_section, *ty) {
                return Err(VerifyError::DynIfaceInvalid {
                    func: fi,
                    block: bi,
                    ty: *ty,
                });
            }
            cx.expect(*handle, ValType::I32)?;
            return Ok(InstResults::One(ValType::I32));
        }
        // §12 per-vCPU TLS register: ambient, no memory/module dependency. `get` yields an i64;
        // `set` consumes an i64 and yields nothing (handled like `store`).
        Inst::VcpuTlsGet => ValType::I64,
        // Durable-runtime-internal op retired (#3319).
        // §12 per-vCPU TLS register.
        Inst::VcpuTlsSet { val } => {
            cx.expect(*val, ValType::I64)?;
            return Ok(InstResults::None);
        }
        Inst::IntBin { ty, a, b, .. } => {
            let t = ty.val();
            cx.expect(*a, t)?;
            cx.expect(*b, t)?;
            t
        }
        Inst::IntCmp { ty, a, b, .. } => {
            let t = ty.val();
            cx.expect(*a, t)?;
            cx.expect(*b, t)?;
            ValType::I32
        }
        Inst::IntBinImm { ty, a, imm, .. } | Inst::IntCmpImm { ty, a, imm, .. } => {
            let t = ty.val();
            cx.expect(*a, t)?;
            if *ty == temen_ir::IntTy::I32 && i32::try_from(*imm).is_err() {
                return Err(VerifyError::ImmOutOfRange {
                    func: fi,
                    block: bi,
                });
            }
            match inst {
                Inst::IntBinImm { .. } => t,
                _ => ValType::I32,
            }
        }
        Inst::IntUn { ty, a, .. } => {
            cx.expect(*a, ty.val())?;
            ty.val()
        }
        Inst::Eqz { ty, a } => {
            cx.expect(*a, ty.val())?;
            ValType::I32
        }
        Inst::Convert { op, a } => {
            let (_, src, dst) = op.sig();
            cx.expect(*a, src)?;
            dst
        }
        Inst::Select { cond, a, b } => {
            cx.expect(*cond, ValType::I32)?;
            // Polymorphic: `a` defines the result type, `b` must match it.
            let t = cx.type_of(*a)?;
            cx.expect(*b, t)?;
            t
        }
        Inst::ConstF32(_) => ValType::F32,
        Inst::ConstF64(_) => ValType::F64,
        Inst::FBin { ty, a, b, .. } => {
            let t = ty.val();
            cx.expect(*a, t)?;
            cx.expect(*b, t)?;
            t
        }
        Inst::FUn { ty, a, .. } => {
            cx.expect(*a, ty.val())?;
            ty.val()
        }
        // Scalar fused multiply-add: all three operands and the result are `ty`.
        Inst::Fma { ty, a, b, c } => {
            let t = ty.val();
            cx.expect(*a, t)?;
            cx.expect(*b, t)?;
            cx.expect(*c, t)?;
            t
        }
        Inst::FCmp { ty, a, b, .. } => {
            let t = ty.val();
            cx.expect(*a, t)?;
            cx.expect(*b, t)?;
            ValType::I32
        }
        Inst::FToISat { op, a } | Inst::FToITrap { op, a } => {
            let (from, to, _) = op.parts();
            cx.expect(*a, from.val())?;
            to.val()
        }
        Inst::IToFConv { op, a } => {
            let (from, to, _) = op.parts();
            cx.expect(*a, from.val())?;
            to.val()
        }
        Inst::Cast { op, a } => {
            let (_, src, dst) = op.sig();
            cx.expect(*a, src)?;
            dst
        }
        Inst::Load { op, addr, .. } => {
            if !has_memory {
                return Err(VerifyError::MemoryNotDeclared {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*addr, ValType::I64)?;
            op.info().1
        }
        Inst::AtomicLoad { ty, addr, .. } => {
            if !has_memory {
                return Err(VerifyError::MemoryNotDeclared {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*addr, ValType::I64)?;
            ty.val()
        }
        Inst::AtomicRmw {
            ty, addr, value, ..
        } => {
            if !has_memory {
                return Err(VerifyError::MemoryNotDeclared {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*addr, ValType::I64)?;
            cx.expect(*value, ty.val())?;
            ty.val()
        }
        Inst::AtomicCmpxchg {
            ty,
            addr,
            expected,
            replacement,
            ..
        } => {
            if !has_memory {
                return Err(VerifyError::MemoryNotDeclared {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*addr, ValType::I64)?;
            cx.expect(*expected, ty.val())?;
            cx.expect(*replacement, ty.val())?;
            ty.val()
        }
        // §12 fibers. `cont.new` takes an i32 funcref, yields an i64 handle (16-bit slot +
        // 48-bit generation); `suspend` takes an i64, yields the i64 of the next resume.
        // (`cont.resume` is multi-result and handled in the main loop.)
        Inst::ContNew { func, arg0 } => {
            cx.expect(*func, ValType::I32)?;
            cx.expect(*arg0, ValType::I64)?; // the entry's first argument, the creator's
            ValType::I64
        }
        Inst::Suspend { value } => {
            cx.expect(*value, ValType::I64)?;
            ValType::I64
        }
        // §12 futex wait: i64 addr, `ty` expected value, i64 timeout ⇒ i32 status. Touches memory.
        Inst::MemoryWait {
            ty,
            addr,
            expected,
            timeout,
        } => {
            if !has_memory {
                return Err(VerifyError::MemoryNotDeclared {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*addr, ValType::I64)?;
            cx.expect(*expected, ty.val())?;
            cx.expect(*timeout, ValType::I64)?;
            ValType::I32
        }
        // §12 futex notify: i64 addr, i32 count ⇒ i32 woken. Requires declared memory.
        Inst::MemoryNotify { addr, count } => {
            if !has_memory {
                return Err(VerifyError::MemoryNotDeclared {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*addr, ValType::I64)?;
            cx.expect(*count, ValType::I32)?;
            ValType::I32
        }
        // A standalone fence produces no value and needs no memory or operands (any ordering is
        // valid for a fence) — accept it directly.
        Inst::AtomicFence { .. } => return Ok(InstResults::None),

        // ----- §17 SIMD (D58): total lane-typing rules -----
        Inst::ConstV128(_) => ValType::V128,
        Inst::V128Load { addr, .. } => {
            if !has_memory {
                return Err(VerifyError::MemoryNotDeclared {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*addr, ValType::I64)?;
            ValType::V128
        }
        Inst::Splat { shape, a } => {
            cx.expect(*a, shape.lane_val())?;
            ValType::V128
        }
        Inst::ExtractLane { shape, lane, a, .. } => {
            if *lane >= shape.lanes() {
                return Err(VerifyError::BadSimdLane {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            shape.lane_val()
        }
        Inst::ReplaceLane {
            shape, lane, a, b, ..
        } => {
            if *lane >= shape.lanes() {
                return Err(VerifyError::BadSimdLane {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, shape.lane_val())?;
            ValType::V128
        }
        Inst::VIntBin { shape, a, b, .. } => {
            if shape.is_float() {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            ValType::V128
        }
        Inst::VIntCmp { shape, a, b, .. } => {
            if shape.is_float() {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            ValType::V128
        }
        Inst::VShift { shape, a, amt, .. } => {
            if shape.is_float() {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            cx.expect(*amt, ValType::I32)?;
            ValType::V128
        }
        Inst::VFloatBin { shape, a, b, .. }
        | Inst::VFloatCmp { shape, a, b, .. }
        | Inst::VPMinMax { shape, a, b, .. } => {
            if !shape.is_float() {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            ValType::V128
        }
        // Fused multiply-add (`relaxed_madd`/`nmadd`): a ternary float-lane op.
        Inst::VFma { shape, a, b, c, .. } => {
            if !shape.is_float() {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            cx.expect(*c, ValType::V128)?;
            ValType::V128
        }
        Inst::VFloatUn { shape, a, .. } => {
            if !shape.is_float() {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            ValType::V128
        }
        Inst::VIntUn { shape, a, .. } => {
            if shape.is_float() {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            ValType::V128
        }
        // `i8x16.popcnt`: shape is fixed (i8x16), so there is no lane rule to enforce.
        Inst::VPopcnt { a } => {
            cx.expect(*a, ValType::V128)?;
            ValType::V128
        }
        // Saturating add/sub is `i8x16`/`i16x8` only (the wasm spec has no wider sat).
        Inst::VSatBin { shape, a, b, .. } => {
            if !matches!(shape, VShape::I8x16 | VShape::I16x8) {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            ValType::V128
        }
        // Unsigned rounding average: `i8x16`/`i16x8` only (the only shapes wasm defines `avgr_u`).
        Inst::VAvgr { shape, a, b } => {
            if !matches!(shape, VShape::I8x16 | VShape::I16x8) {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            ValType::V128
        }
        // Dot product: fixed shapes (i16x8 → i32x4), so there is no lane rule to enforce.
        Inst::VDot { a, b } | Inst::VDotI8 { a, b } => {
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            ValType::V128
        }
        // Extended multiply: the result `shape` must be a wide integer shape (has a half-width
        // source to widen from) — same rule as widen.
        Inst::VExtMul { shape, a, b, .. } => {
            if shape.narrower().is_none() {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            ValType::V128
        }
        // Extended pairwise add: wide integer result only. `i16x8`/`i32x4` (i64x2 has no wasm op,
        // but a half-width source exists, so restrict to the two wasm shapes explicitly).
        Inst::VExtAddPairwise { shape, a, .. } => {
            if !matches!(shape, VShape::I16x8 | VShape::I32x4) {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            ValType::V128
        }
        // Q15 rounding multiply: fixed `i16x8`, so there is no lane rule to enforce.
        Inst::VQ15MulrSat { a, b } => {
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            ValType::V128
        }
        // Widen: the result shape must be an integer shape that has a (half-width) source.
        Inst::VWiden { shape, a, .. } => {
            if shape.narrower().is_none() {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            ValType::V128
        }
        // Narrow: `i8x16`/`i16x8` results only (the wasm spec has no wider narrow).
        Inst::VNarrow { shape, a, b, .. } => {
            if !matches!(shape, VShape::I8x16 | VShape::I16x8) {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            ValType::V128
        }
        // Lane conversions: `v128` → `v128`, fully described by the op.
        Inst::VConvert { a, .. } => {
            cx.expect(*a, ValType::V128)?;
            ValType::V128
        }
        // Boolean reductions: a `v128` → an `i32`. `all_true`/`bitmask` carry an integer shape;
        // `any_true` is shape-agnostic.
        Inst::VAnyTrue { a } => {
            cx.expect(*a, ValType::V128)?;
            ValType::I32
        }
        Inst::VAllTrue { shape, a } | Inst::VBitmask { shape, a } => {
            if shape.is_float() {
                return Err(VerifyError::BadSimdShape {
                    func: fi,
                    block: bi,
                });
            }
            cx.expect(*a, ValType::V128)?;
            ValType::I32
        }
        Inst::VBitBin { a, b, .. } => {
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            ValType::V128
        }
        Inst::VNot { a } => {
            cx.expect(*a, ValType::V128)?;
            ValType::V128
        }
        Inst::Bitselect { a, b, mask } => {
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            cx.expect(*mask, ValType::V128)?;
            ValType::V128
        }
        Inst::Shuffle { lanes, a, b } => return check_shuffle(&cx, lanes, *a, *b),
        Inst::Swizzle { a, b } => {
            cx.expect(*a, ValType::V128)?;
            cx.expect(*b, ValType::V128)?;
            ValType::V128
        }

        // ----- whole-module-dependent calls (results are a callee/signature row) -----
        // `call` needs the callee's signature; a dangling funcidx is rejected (and appends nothing
        // in the typing-only walk, where `result_count` also reports 0).
        Inst::Call { func, args } => return check_direct_call(&cx, funcs, *func, args),
        // `ref.func` materializes a function reference (`i32`); the index must name a function.
        Inst::RefFunc { func } => {
            if check && *func as usize >= funcs.len() {
                return Err(VerifyError::CallFuncOutOfRange {
                    func: fi,
                    block: bi,
                    callee: *func,
                });
            }
            return Ok(InstResults::One(ValType::I32));
        }
        // `call.dyn`: the interned `sig` (#922) must name a `Func`; `idx` is the `i32` table slot.
        Inst::CallIndirect(c) => {
            return check_call_indirect(&cx, type_section, c.ty, c.idx, &c.args);
        }
        // `call.cap`: self-asserted signature (no manifest to resolve against), so the interned `sig`
        // need only name a `Func`; the runtime use-site check (host-owned table type_id/generation)
        // carries safety, not typing. `handle` is a forgeable `i32`.
        Inst::CapCall(c) => return check_cap_call(&cx, type_section, c.sig, c.handle, &c.args),
        // §12 `cont.resume` (blocking and non-blocking) appends `(status: i32, value: i64)`; the
        // `block` flag does not affect typing. `k` is a forgeable i64 fiber handle, `arg` an i64.
        Inst::ContResume { k, arg, block: _ } => {
            cx.expect(*k, ValType::I64)?;
            cx.expect(*arg, ValType::I64)?;
            return Ok(InstResults::Two(ValType::I32, ValType::I64));
        }
        // §12 thread join: an i32 thread handle in, `(status: i64, value: i64)` out, the shape of
        // `Instantiator.join` (#2667). (The handle is forgeable; safety is the runtime use-site
        // check, like a fiber/capability handle.)
        Inst::ThreadJoin { handle } => {
            cx.expect(*handle, ValType::I32)?;
            return Ok(InstResults::Two(ValType::I64, ValType::I64));
        }
        // §12 `thread.spawn` resolves a static funcidx whose signature must be the fixed entry type
        // `(i64, i64) -> i64`; appends the spawned vCPU handle (`i32`).
        Inst::ThreadSpawn { func, arg0, arg1 } => {
            if check {
                let (params, results) =
                    funcs
                        .sig(*func as usize)
                        .ok_or(VerifyError::CallFuncOutOfRange {
                            func: fi,
                            block: bi,
                            callee: *func,
                        })?;
                if params != [ValType::I64, ValType::I64] || results != [ValType::I64] {
                    return Err(VerifyError::ThreadEntrySignature {
                        func: fi,
                        block: bi,
                        callee: *func,
                    });
                }
                cx.expect(*arg0, ValType::I64)?;
                cx.expect(*arg1, ValType::I64)?;
            }
            return Ok(InstResults::One(ValType::I32));
        }

        // Handled by the no-result pre-match guards above; listed for exhaustiveness (never reached —
        // each `return`s before the match — so a new op forces a decision here, no `_` catch-all).
        Inst::Store { .. }
        | Inst::MemCopy { .. }
        | Inst::MemMove { .. }
        | Inst::MemFill { .. }
        | Inst::AtomicStore { .. }
        | Inst::V128Store { .. }
        | Inst::SetJmp { .. }
        | Inst::LongJmp { .. } => return Ok(InstResults::None),
    };
    Ok(InstResults::One(ty))
}

fn check_host_call_arity(
    cx: &Cx,
    type_section: &[temen_ir::TypeEntry],
    sig: u32,
) -> Result<(), VerifyError> {
    if let Some(ft) = func_sig(type_section, sig) {
        if ft.params.len() > temen_ir::CAP_MAX_ARITY || ft.results.len() > temen_ir::CAP_MAX_ARITY {
            return Err(VerifyError::HostCallArity {
                func: cx.fi,
                block: cx.bi,
                sig,
            });
        }
    }
    Ok(())
}

fn check_shuffle(
    cx: &Cx,
    lanes: &[u8; 16],
    a: ValIdx,
    b: ValIdx,
) -> Result<InstResults<'static>, VerifyError> {
    // Each byte index selects from the 32-byte `a ++ b`; ≥32 is structurally invalid.
    if lanes.iter().any(|&l| l >= 32) {
        return Err(VerifyError::BadSimdLane {
            func: cx.fi,
            block: cx.bi,
        });
    }
    cx.expect(a, ValType::V128)?;
    cx.expect(b, ValType::V128)?;
    Ok(InstResults::One(ValType::V128))
}

fn check_direct_call<'a, F: FuncSigTable + ?Sized>(
    cx: &Cx,
    funcs: &'a F,
    func: u32,
    args: &[ValIdx],
) -> Result<InstResults<'a>, VerifyError> {
    let (params, results) = match funcs.sig(func as usize) {
        Some(s) => s,
        None => {
            return if cx.check {
                Err(VerifyError::CallFuncOutOfRange {
                    func: cx.fi,
                    block: cx.bi,
                    callee: func,
                })
            } else {
                Ok(InstResults::None)
            };
        }
    };
    cx.check_args(args, params)?;
    Ok(InstResults::Row(results))
}

fn check_call_indirect<'a>(
    cx: &Cx,
    type_section: &'a [temen_ir::TypeEntry],
    ty: u32,
    idx: ValIdx,
    args: &[ValIdx],
) -> Result<InstResults<'a>, VerifyError> {
    if cx.check {
        let Some(ft) = func_sig(type_section, ty) else {
            return Err(VerifyError::CallSigInvalid {
                func: cx.fi,
                block: cx.bi,
                sig: ty,
            });
        };
        cx.expect(idx, ValType::I32)?;
        cx.check_args(args, &ft.params)?;
        return Ok(InstResults::Row(&ft.results));
    }
    Ok(row_or_none(func_sig(type_section, ty)))
}

fn check_cap_call<'a>(
    cx: &Cx,
    type_section: &'a [temen_ir::TypeEntry],
    sig: u32,
    handle: ValIdx,
    args: &[ValIdx],
) -> Result<InstResults<'a>, VerifyError> {
    if cx.check {
        let Some(ft) = func_sig(type_section, sig) else {
            return Err(VerifyError::CallSigInvalid {
                func: cx.fi,
                block: cx.bi,
                sig,
            });
        };
        cx.expect(handle, ValType::I32)?;
        cx.check_args(args, &ft.params)?;
        return Ok(InstResults::Row(&ft.results));
    }
    Ok(row_or_none(func_sig(type_section, sig)))
}

fn check_call_import<'a>(
    cx: &Cx,
    imports: &[temen_ir::Import],
    type_section: &'a [temen_ir::TypeEntry],
    import: u32,
    op: u32,
    sig: u32,
    args: &[ValIdx],
) -> Result<InstResults<'a>, VerifyError> {
    if cx.check {
        if imports.get(import as usize).is_none() {
            return Err(VerifyError::UnresolvedImport {
                func: cx.fi,
                block: cx.bi,
                import,
            });
        }
        let Some(want) = import_op_sig(imports, type_section, import, op) else {
            return Err(VerifyError::ImportOpOutOfRange {
                func: cx.fi,
                block: cx.bi,
                import,
                op,
            });
        };
        let Some(sig_ft) = func_sig(type_section, sig) else {
            return Err(VerifyError::CallSigInvalid {
                func: cx.fi,
                block: cx.bi,
                sig,
            });
        };
        if want != sig_ft {
            return Err(VerifyError::ImportSigMismatch {
                func: cx.fi,
                block: cx.bi,
                import,
            });
        }
        cx.check_args(args, &sig_ft.params)?;
        return Ok(InstResults::Row(&sig_ft.results));
    }
    Ok(row_or_none(func_sig(type_section, sig)))
}

fn check_call_sym<'a>(
    cx: &Cx,
    imports: &[temen_ir::Import],
    type_section: &'a [temen_ir::TypeEntry],
    import: u32,
    sig: u32,
    handle: ValIdx,
    args: &[ValIdx],
) -> Result<InstResults<'a>, VerifyError> {
    if cx.check {
        if imports.get(import as usize).is_none() {
            return Err(VerifyError::UnresolvedImport {
                func: cx.fi,
                block: cx.bi,
                import,
            });
        }
        let Some(want) = import_op_sig(imports, type_section, import, 0) else {
            return Err(VerifyError::ImportOpOutOfRange {
                func: cx.fi,
                block: cx.bi,
                import,
                op: 0,
            });
        };
        let Some(sig_ft) = func_sig(type_section, sig) else {
            return Err(VerifyError::CallSigInvalid {
                func: cx.fi,
                block: cx.bi,
                sig,
            });
        };
        if want != sig_ft {
            return Err(VerifyError::ImportSigMismatch {
                func: cx.fi,
                block: cx.bi,
                import,
            });
        }
        cx.expect(handle, ValType::I32)?;
        cx.check_args(args, &sig_ft.params)?;
        return Ok(InstResults::Row(&sig_ft.results));
    }
    Ok(row_or_none(func_sig(type_section, sig)))
}

fn check_call_import_dyn<'a>(
    cx: &Cx,
    type_section: &'a [temen_ir::TypeEntry],
    ty: u32,
    op: u32,
    sig: u32,
    handle: ValIdx,
    args: &[ValIdx],
) -> Result<InstResults<'a>, VerifyError> {
    if cx.check {
        let Some(want) = iface_op_sig(type_section, ty, op) else {
            return Err(VerifyError::DynIfaceInvalid {
                func: cx.fi,
                block: cx.bi,
                ty,
            });
        };
        let Some(sig_ft) = func_sig(type_section, sig) else {
            return Err(VerifyError::CallSigInvalid {
                func: cx.fi,
                block: cx.bi,
                sig,
            });
        };
        if want != sig_ft {
            return Err(VerifyError::DynIfaceInvalid {
                func: cx.fi,
                block: cx.bi,
                ty,
            });
        }
        cx.expect(handle, ValType::I32)?;
        cx.check_args(args, &sig_ft.params)?;
        return Ok(InstResults::Row(&sig_ft.results));
    }
    Ok(row_or_none(func_sig(type_section, sig)))
}

/// Zero-allocation streaming instruction verifier (`#3473`): delegates the ~70 non-allocating
/// opcodes directly to [`type_inst`] and validates the 9 call/symbol/shuffle opcodes through the
/// exact same helpers without materializing `Box`/`Vec` (Invariant #15).
#[allow(clippy::too_many_arguments)]
fn type_stream_inst<'a, F: FuncSigTable + ?Sized>(
    fi: u32,
    bi: u32,
    inst: &temen_encode::StreamInst<'_>,
    stream: &temen_encode::FuncStream<'_>,
    types: &[ValType],
    has_memory: bool,
    funcs: &'a F,
    imports: &[temen_ir::Import],
    type_section: &'a [temen_ir::TypeEntry],
    n_impl_exports: usize,
) -> Result<InstResults<'a>, VerifyError> {
    use temen_encode::StreamInst;
    let cx = Cx {
        fi,
        bi,
        types,
        check: true,
    };
    match inst {
        StreamInst::Plain(plain) => type_inst(
            fi,
            bi,
            plain,
            types,
            has_memory,
            funcs,
            imports,
            type_section,
            n_impl_exports,
            true,
        ),
        StreamInst::DataSym { .. } => Ok(InstResults::One(ValType::I64)),
        StreamInst::RefSym { .. } => Ok(InstResults::One(ValType::I32)),
        StreamInst::Shuffle { lanes, a, b } => check_shuffle(&cx, lanes, *a, *b),
        StreamInst::Call { func, args } => check_direct_call(&cx, funcs, *func, stream.vals(*args)),
        StreamInst::CallIndirect { ty, idx, args } => {
            check_call_indirect(&cx, type_section, *ty, *idx, stream.vals(*args))
        }
        StreamInst::CapCall {
            sig, handle, args, ..
        } => {
            check_host_call_arity(&cx, type_section, *sig)?;
            check_cap_call(&cx, type_section, *sig, *handle, stream.vals(*args))
        }
        StreamInst::CallImport {
            import,
            op,
            sig,
            args,
        } => {
            check_host_call_arity(&cx, type_section, *sig)?;
            check_call_import(
                &cx,
                imports,
                type_section,
                *import,
                *op,
                *sig,
                stream.vals(*args),
            )
        }
        StreamInst::CallSym {
            import,
            sig,
            handle,
            args,
        } => {
            check_host_call_arity(&cx, type_section, *sig)?;
            check_call_sym(
                &cx,
                imports,
                type_section,
                *import,
                *sig,
                *handle,
                stream.vals(*args),
            )
        }
        StreamInst::CallImportDyn {
            ty,
            op,
            sig,
            handle,
            args,
        } => {
            check_host_call_arity(&cx, type_section, *sig)?;
            check_call_import_dyn(
                &cx,
                type_section,
                *ty,
                *op,
                *sig,
                *handle,
                stream.vals(*args),
            )
        }
    }
}

fn check_return_vals(
    cx: &Cx,
    vals: &[ValIdx],
    func_results: &[ValType],
) -> Result<(), VerifyError> {
    if vals.len() != func_results.len() {
        return Err(VerifyError::ResultCountMismatch {
            func: cx.fi,
            block: cx.bi,
            expected: func_results.len(),
            found: vals.len(),
        });
    }
    for (v, want) in vals.iter().zip(func_results) {
        cx.expect(*v, *want)?;
    }
    Ok(())
}

fn check_return_call<F: FuncSigTable + ?Sized>(
    cx: &Cx,
    funcs: &F,
    func: u32,
    args: &[ValIdx],
    func_results: &[ValType],
) -> Result<(), VerifyError> {
    let (callee_params, callee_results) =
        funcs
            .sig(func as usize)
            .ok_or(VerifyError::CallFuncOutOfRange {
                func: cx.fi,
                block: cx.bi,
                callee: func,
            })?;
    check_tail_call(cx, args, callee_params, callee_results, func_results)
}

fn check_return_call_indirect(
    cx: &Cx,
    type_section: &[temen_ir::TypeEntry],
    ty: u32,
    idx: ValIdx,
    args: &[ValIdx],
    func_results: &[ValType],
) -> Result<(), VerifyError> {
    let Some(ftype) = func_sig(type_section, ty) else {
        return Err(VerifyError::CallSigInvalid {
            func: cx.fi,
            block: cx.bi,
            sig: ty,
        });
    };
    cx.expect(idx, ValType::I32)?;
    check_tail_call(cx, args, &ftype.params, &ftype.results, func_results)
}

#[allow(clippy::too_many_arguments)]
fn check_stream_terminator<F: FuncSigTable + ?Sized>(
    fi: u32,
    bi: u32,
    term: temen_encode::StreamTerm,
    stream: &temen_encode::FuncStream<'_>,
    types: &[ValType],
    type_section: &[temen_ir::TypeEntry],
    func_results: &[ValType],
    funcs: &F,
    mut on_edge: impl FnMut(&Cx, BlockIdx, &[ValIdx]) -> Result<(), VerifyError>,
) -> Result<(), VerifyError> {
    use temen_encode::StreamTerm;
    let cx = Cx {
        fi,
        bi,
        types,
        check: true,
    };
    match term {
        StreamTerm::Br { target, args } => on_edge(&cx, target, stream.vals(args))?,
        StreamTerm::BrIf {
            cond,
            then_blk,
            then_args,
            else_blk,
            else_args,
        } => {
            cx.expect(cond, ValType::I32)?;
            on_edge(&cx, then_blk, stream.vals(then_args))?;
            on_edge(&cx, else_blk, stream.vals(else_args))?;
        }
        StreamTerm::BrTable {
            idx,
            targets_len,
            default,
        } => {
            cx.expect(idx, ValType::I32)?;
            for &(t, args) in &stream.edges()[..targets_len as usize] {
                on_edge(&cx, t, stream.vals(args))?;
            }
            on_edge(&cx, default.0, stream.vals(default.1))?;
        }
        StreamTerm::Return(args) => check_return_vals(&cx, stream.vals(args), func_results)?,
        StreamTerm::ReturnCall { func, args } => {
            check_return_call(&cx, funcs, func, stream.vals(args), func_results)?;
        }
        StreamTerm::ReturnCallIndirect { ty, idx, args } => {
            check_return_call_indirect(
                &cx,
                type_section,
                ty,
                idx,
                stream.vals(args),
                func_results,
            )?;
        }
        StreamTerm::Unreachable => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_terminator<F: FuncSigTable + ?Sized>(
    fi: u32,
    bi: u32,
    term: &Terminator,
    types: &[ValType],
    type_section: &[temen_ir::TypeEntry],
    func_results: &[ValType],
    funcs: &F,
    mut on_edge: impl FnMut(&Cx, BlockIdx, &[ValIdx]) -> Result<(), VerifyError>,
) -> Result<(), VerifyError> {
    let cx = Cx {
        fi,
        bi,
        types,
        check: true,
    };
    match term {
        Terminator::Br { target, args } => on_edge(&cx, *target, args)?,
        Terminator::BrIf {
            cond,
            then_blk,
            then_args,
            else_blk,
            else_args,
        } => {
            cx.expect(*cond, ValType::I32)?;
            on_edge(&cx, *then_blk, then_args)?;
            on_edge(&cx, *else_blk, else_args)?;
        }
        Terminator::BrTable {
            idx,
            targets,
            default,
        } => {
            cx.expect(*idx, ValType::I32)?;
            for (t, args) in targets {
                on_edge(&cx, *t, args)?;
            }
            on_edge(&cx, default.0, &default.1)?;
        }
        Terminator::Return(vals) => check_return_vals(&cx, vals, func_results)?,
        Terminator::ReturnCall { func, args } => {
            check_return_call(&cx, funcs, *func, args, func_results)?;
        }
        Terminator::ReturnCallIndirect { ty, idx, args } => {
            check_return_call_indirect(&cx, type_section, *ty, *idx, args, func_results)?;
        }
        // Aborts unconditionally; references nothing, so nothing to check.
        Terminator::Unreachable => {}
    }
    Ok(())
}

/// Shared checks for `return_call`/`return_call.dyn`: the args match the
/// callee's parameters, and the callee's results equal *this* function's results
/// (a tail call returns the callee's results as our own).
fn check_tail_call(
    cx: &Cx,
    args: &[ValIdx],
    callee_params: &[ValType],
    callee_results: &[ValType],
    func_results: &[ValType],
) -> Result<(), VerifyError> {
    cx.check_args(args, callee_params)?;
    if callee_results != func_results {
        return Err(VerifyError::ResultCountMismatch {
            func: cx.fi,
            block: cx.bi,
            expected: func_results.len(),
            found: callee_results.len(),
        });
    }
    Ok(())
}

/// Check a single branch edge: target in range, its parent this block or an ancestor of it (rule 1
/// of the dominance certificate, #2454, which makes every ancestor of a block dominate it), and arg
/// count + types match the target block's declared parameters exactly.
fn check_edge(
    cx: &Cx,
    target: BlockIdx,
    args: &[ValIdx],
    tree: &Tree,
    f: &Func,
) -> Result<(), VerifyError> {
    let Some(t) = f.blocks.get(target as usize) else {
        return Err(VerifyError::BlockOutOfRange {
            func: cx.fi,
            block: cx.bi,
            target,
        });
    };
    // The entry has no parent: whatever re-enters it, it is still the root of every path.
    if target != 0 && !tree.is_ancestor(t.parent, cx.bi) {
        return Err(VerifyError::ParentNotDominating {
            func: cx.fi,
            block: cx.bi,
            target,
        });
    }
    let target_params = &t.params;
    if args.len() != target_params.len() {
        return Err(VerifyError::ArgCountMismatch {
            func: cx.fi,
            block: cx.bi,
            target,
            expected: target_params.len(),
            found: args.len(),
        });
    }
    for (v, want) in args.iter().zip(target_params) {
        cx.expect(*v, *want)?;
    }
    Ok(())
}

/// Bundles the location + running type vector for concise operand checks. `check` distinguishes the
/// two callers of [`type_inst`]: `verify_func` runs with `check = true` (operand checks enforced);
/// the typing-only walk [`block_value_types`] runs with `check = false`, where `expect`/`check_args`
/// short-circuit to `Ok` so the walk derives result types from the *same* dispatch without rejecting
/// an unverified function — the leniency `func_value_types`' consumers (the debugger, `temen-opt`)
/// rely on. Structural checks that aren't operand-typing (import range, sig/iface resolution, SIMD
/// shape) are likewise gated on `check` at their sites.
struct Cx<'a> {
    fi: u32,
    bi: u32,
    types: &'a [ValType],
    check: bool,
}

impl Cx<'_> {
    /// The type of an earlier-defined operand, or `ValueOutOfRange`.
    fn type_of(&self, v: ValIdx) -> Result<ValType, VerifyError> {
        self.types
            .get(v as usize)
            .copied()
            .ok_or(VerifyError::ValueOutOfRange {
                func: self.fi,
                block: self.bi,
                value: v,
                defined: self.types.len() as u32,
            })
    }

    /// Check a call's arguments: exactly `params.len()` of them, each defined earlier in this
    /// block with `params[i]`'s type. The shared body behind every call-shaped op — `call`,
    /// `call.dyn`, `call.cap`, `call.sym`, `call.import`, `call.import.dyn`, and the two
    /// `return_call` forms (via [`check_tail_call`]) — mirroring [`check_edge`] on the terminator
    /// side. (Handle/index operands, where present, are checked by the caller before this.)
    fn check_args(&self, args: &[ValIdx], params: &[ValType]) -> Result<(), VerifyError> {
        if !self.check {
            return Ok(());
        }
        if args.len() != params.len() {
            return Err(VerifyError::CallArgCountMismatch {
                func: self.fi,
                block: self.bi,
                expected: params.len(),
                found: args.len(),
            });
        }
        for (a, want) in args.iter().zip(params) {
            self.expect(*a, *want)?;
        }
        Ok(())
    }

    /// An operand must be defined earlier in this block and have exactly `want`'s type.
    fn expect(&self, v: ValIdx, want: ValType) -> Result<(), VerifyError> {
        if !self.check {
            return Ok(());
        }
        let found = self.type_of(v)?;
        // `cap` is `i32`-width data in guest code (IMPORTS.md §3.5): the two are value-compatible
        // everywhere operands flow — a `cap` is usable as a handle (`i32`), and an `i32` fills a
        // `cap` slot. They stay *distinct* in signatures, so structural interface matching and the
        // boundary `cap` translation both still key on the marker; those compare `FuncType`s
        // directly, never through `expect`.
        let ok = found == want
            || matches!(
                (found, want),
                (ValType::I32 | ValType::Cap, ValType::I32 | ValType::Cap)
            );
        if !ok {
            return Err(VerifyError::TypeMismatch {
                func: self.fi,
                block: self.bi,
                expected: want,
                found,
            });
        }
        Ok(())
    }
}

/// Bounded model checking proofs for verifier core invariants (`#3382`):
/// 1. D74 dominance-certificate (`Tree`) Euler-tour `is_ancestor` soundness & completeness.
/// 2. Invariant 11 handle-table generation masking (`temen_ir::handles::pack`/`slot_of`/`generation_of`).
/// Run with: `cargo kani -p temen-verify`.
#[cfg(kani)]
mod kani_proofs {
    use super::*;

    /// Brute-force reference: walk parent pointers from `b` up to root `0`.
    fn walk_is_ancestor(parents: &[u32; 5], a: u32, mut cur: u32) -> bool {
        if a >= 5 || cur >= 5 {
            return false;
        }
        for _ in 0..5 {
            if cur == a {
                return true;
            }
            if cur == 0 {
                return false;
            }
            cur = parents[cur as usize];
        }
        false
    }

    #[kani::proof]
    #[kani::unwind(7)]
    fn dom_cert_is_ancestor_matches_parent_walk_for_all_5_node_trees() {
        let parents: [u32; 5] = kani::any();
        let blocks: Vec<Block> = parents
            .iter()
            .map(|&p| Block {
                parent: p,
                params: Vec::new(),
                captures: Vec::new(),
                insts: Vec::new(),
                term: Terminator::Return(Vec::new()),
            })
            .collect();
        let func = Func {
            params: Vec::new(),
            results: Vec::new(),
            blocks,
        };
        let valid =
            parents[0] == 0 && parents[1] < 1 && parents[2] < 2 && parents[3] < 3 && parents[4] < 4;

        let mut dom = Tree::default();
        match dom.build(0, &func) {
            Ok(()) => {
                assert!(valid);
                let a: u32 = kani::any();
                let b: u32 = kani::any();
                kani::assume(a < 5 && b < 5);
                assert_eq!(dom.is_ancestor(a, b), walk_is_ancestor(&parents, a, b));
            }
            Err(_) => assert!(!valid),
        }
    }

    #[kani::proof]
    fn handle_generation_packing_non_negative_and_bijective() {
        let slot: u32 = kani::any();
        let gen: u32 = kani::any();
        kani::assume((slot as usize) < temen_ir::handles::SLOTS);
        let h = temen_ir::handles::pack(slot, gen);
        // Bit 31 is always clear so a live handle never collides with a negative `-errno`.
        assert!(h >= 0);
        assert_eq!(temen_ir::handles::slot_of(h), slot as usize);
        assert_eq!(
            temen_ir::handles::generation_of(h),
            gen & temen_ir::handles::GEN_MASK
        );
    }
}

#[cfg(test)]
mod streaming_tests {
    use super::*;
    use temen_ir::{BinOp, CmpOp, Export, FuncType, IntTy, Memory, TypeEntry};

    fn sample_complex_module(n_extra: usize) -> Module {
        let mut m = Module {
            memory: Some(Memory { size_log2: 16 }),
            ..Module::default()
        };
        m.types.push(TypeEntry::Func(FuncType {
            params: alloc::vec![ValType::I64],
            results: alloc::vec![ValType::I64],
        }));
        // func 0: loop with capture, forward + backward branches, direct call, indirect call.
        m.funcs.push(Func {
            params: alloc::vec![ValType::I64],
            results: alloc::vec![ValType::I64],
            blocks: alloc::vec![
                Block {
                    parent: 0,
                    params: alloc::vec![ValType::I64],
                    captures: alloc::vec![],
                    insts: alloc::vec![Inst::ConstI64(0)],
                    term: Terminator::Br {
                        target: 1,
                        args: alloc::vec![1, 1],
                    },
                },
                Block {
                    parent: 0,
                    params: alloc::vec![ValType::I64, ValType::I64],
                    captures: alloc::vec![(0, 0)], // capture param 0 from block 0
                    insts: alloc::vec![Inst::IntCmp {
                        ty: IntTy::I64,
                        op: CmpOp::GeS,
                        a: 0,
                        b: 2,
                    }],
                    term: Terminator::BrIf {
                        cond: 3,
                        then_blk: 3,
                        then_args: alloc::vec![1],
                        else_blk: 2,
                        else_args: alloc::vec![0, 1],
                    },
                },
                Block {
                    parent: 1,
                    params: alloc::vec![ValType::I64, ValType::I64],
                    captures: alloc::vec![],
                    insts: alloc::vec![
                        Inst::ConstI64(1),
                        Inst::IntBin {
                            ty: IntTy::I64,
                            op: BinOp::Add,
                            a: 0,
                            b: 2,
                        },
                        Inst::Call {
                            func: 1,
                            args: alloc::vec![1].into_boxed_slice(),
                        },
                    ],
                    term: Terminator::Br {
                        target: 1,
                        args: alloc::vec![3, 4],
                    },
                },
                Block {
                    parent: 1,
                    params: alloc::vec![ValType::I64],
                    captures: alloc::vec![],
                    insts: alloc::vec![
                        Inst::RefFunc { func: 1 },
                        Inst::CallIndirect(alloc::boxed::Box::new(temen_ir::CallIndirect {
                            ty: 0,
                            idx: 1,
                            args: alloc::vec![0].into_boxed_slice(),
                        })),
                    ],
                    term: Terminator::Return(alloc::vec![2]),
                },
            ],
        });
        // func 1..=n_extra: simple helpers with tail calls to test parallel body verification.
        for i in 0..=n_extra {
            let term = if i < n_extra {
                Terminator::ReturnCall {
                    func: (i + 2) as u32,
                    args: alloc::vec![2],
                }
            } else {
                Terminator::Return(alloc::vec![2])
            };
            m.funcs.push(Func {
                params: alloc::vec![ValType::I64],
                results: alloc::vec![ValType::I64],
                blocks: alloc::vec![Block {
                    parent: 0,
                    params: alloc::vec![ValType::I64],
                    captures: alloc::vec![],
                    insts: alloc::vec![
                        Inst::ConstI64(1),
                        Inst::IntBin {
                            ty: IntTy::I64,
                            op: BinOp::Add,
                            a: 0,
                            b: 1,
                        },
                    ],
                    term,
                }],
            });
        }
        m.exports.push(Export {
            name: "main".into(),
            func: 0,
        });
        m
    }

    #[test]
    fn streaming_verify_matches_ast_verify_on_valid_and_parallel_modules() {
        let m = sample_complex_module(256);
        let wire = temen_encode::encode_module(&m);
        verify_module(&m).expect("AST verify");
        let scanned = verify_encoded_module(&wire).expect("streaming verify");
        assert_eq!(scanned.bodies.len(), m.funcs.len());
        assert_eq!(scanned.func_count(), m.funcs.len());
        // On-demand single-function decode matches the full AST identically.
        assert_eq!(scanned.decode_func(0).expect("decode f0"), m.funcs[0]);
        assert_eq!(
            scanned.decode_func(m.funcs.len() - 1).expect("decode last"),
            *m.funcs.last().unwrap()
        );
        // Explicit multi-threaded streaming verification matches single-threaded.
        verify_scanned_module_on(&scanned, 4).expect("parallel streaming verify");
        assert_eq!(scanned.decode_all().expect("decode_all"), m);
    }

    #[test]
    fn streaming_verify_rejects_same_malformed_and_corrupted_inputs_as_ast() {
        // 1. Dead malformed function (fail-fast eager parity — must reject even if func 0 is valid).
        let mut bad_dead = sample_complex_module(4);
        bad_dead.funcs[3].blocks[0].insts.push(Inst::IntBin {
            ty: IntTy::I32, // type mismatch against i64 param 0!
            op: BinOp::Add,
            a: 0,
            b: 0,
        });
        let wire_dead = temen_encode::encode_module(&bad_dead);
        assert!(verify_module(&bad_dead).is_err());
        assert!(verify_encoded_module(&wire_dead).is_err());

        // 2. Non-dominating forward branch edge (Rule 1).
        let mut bad_dom = Module::default();
        bad_dom.funcs.push(Func {
            params: alloc::vec![ValType::I32],
            results: alloc::vec![],
            blocks: alloc::vec![
                Block {
                    parent: 0,
                    params: alloc::vec![ValType::I32],
                    captures: alloc::vec![],
                    insts: alloc::vec![],
                    term: Terminator::BrIf {
                        cond: 0,
                        then_blk: 1,
                        then_args: alloc::vec![],
                        else_blk: 2,
                        else_args: alloc::vec![],
                    },
                },
                Block {
                    parent: 0,
                    params: alloc::vec![],
                    captures: alloc::vec![],
                    insts: alloc::vec![],
                    term: Terminator::Return(alloc::vec![]),
                },
                Block {
                    // parent=1 does NOT dominate block 0, yet block 0 branches to block 2!
                    parent: 1,
                    params: alloc::vec![],
                    captures: alloc::vec![],
                    insts: alloc::vec![],
                    term: Terminator::Return(alloc::vec![]),
                },
            ],
        });
        let wire_dom = temen_encode::encode_module(&bad_dom);
        assert!(verify_module(&bad_dom).is_err());
        assert!(verify_encoded_module(&wire_dom).is_err());

        // 3. Non-ancestor capture (Rule 2).
        let mut bad_cap = Module::default();
        bad_cap.funcs.push(Func {
            params: alloc::vec![ValType::I32],
            results: alloc::vec![ValType::I32],
            blocks: alloc::vec![
                Block {
                    parent: 0,
                    params: alloc::vec![ValType::I32],
                    captures: alloc::vec![],
                    insts: alloc::vec![],
                    term: Terminator::BrIf {
                        cond: 0,
                        then_blk: 1,
                        then_args: alloc::vec![],
                        else_blk: 2,
                        else_args: alloc::vec![],
                    },
                },
                Block {
                    parent: 0,
                    params: alloc::vec![],
                    captures: alloc::vec![],
                    insts: alloc::vec![Inst::ConstI32(7)],
                    term: Terminator::Return(alloc::vec![0]),
                },
                Block {
                    parent: 0,
                    params: alloc::vec![],
                    // Block 1 is a sibling, NOT an ancestor of block 2!
                    captures: alloc::vec![(1, 0)],
                    insts: alloc::vec![],
                    term: Terminator::Return(alloc::vec![0]),
                },
            ],
        });
        let wire_cap = temen_encode::encode_module(&bad_cap);
        assert!(verify_module(&bad_cap).is_err());
        assert!(verify_encoded_module(&wire_cap).is_err());

        // 4. Exhaustive single-byte mutations + truncations on a valid module: boolean accept/reject
        // parity between `decode_module` + `verify_module` and `verify_encoded_module`.
        let valid = sample_complex_module(3);
        let wire = temen_encode::encode_module(&valid);
        for cut in 0..wire.len() {
            let slice = &wire[..cut];
            let ast_ok = temen_encode::decode_module(slice)
                .ok()
                .and_then(|m| verify_module(&m).ok())
                .is_some();
            let stream_ok = verify_encoded_module(slice).is_ok();
            assert_eq!(ast_ok, stream_ok, "truncation parity mismatch at len={cut}");
        }
        for pos in 0..wire.len() {
            let mut mutated = wire.clone();
            mutated[pos] ^= 0x5A;
            let ast_ok = temen_encode::decode_module(&mutated)
                .ok()
                .and_then(|m| verify_module(&m).ok())
                .is_some();
            let stream_ok = verify_encoded_module(&mutated).is_ok();
            assert_eq!(
                ast_ok, stream_ok,
                "single-byte mutation parity mismatch at byte {pos}"
            );
        }
    }

    #[test]
    fn header_pic_facts_verified_fail_closed_3472() {
        let m = Module {
            funcs: alloc::vec![Func {
                params: alloc::vec![],
                results: alloc::vec![ValType::I64],
                blocks: alloc::vec![Block {
                    parent: 0,
                    params: alloc::vec![],
                    captures: alloc::vec![],
                    insts: alloc::vec![
                        Inst::DataSym(alloc::boxed::Box::new(temen_ir::DataSym {
                            name: b"sym_a".to_vec().into_boxed_slice(),
                            addend: 0,
                            tls: false,
                        })),
                        Inst::DataSym(alloc::boxed::Box::new(temen_ir::DataSym {
                            name: b"sym_b".to_vec().into_boxed_slice(),
                            addend: 0,
                            tls: false,
                        })),
                        Inst::DataTop,
                        Inst::RefFunc { func: 0 },
                    ],
                    term: Terminator::Return(alloc::vec![0]),
                }],
            }],
            ..Module::default()
        };
        let wire = temen_encode::encode_unit(&m);
        let scanned = verify_encoded_unit(&wire).expect("valid v20 unit must verify");

        // 1. Forged flags (missing USES_REF_FUNC or spurious USES_THREADS) must fail closed.
        let mut wrong_flag = temen_encode::scan_unit(&wire).unwrap();
        wrong_flag.header_pic_facts.as_mut().unwrap().flags = 0;
        assert_eq!(
            verify_scanned_module(&wrong_flag),
            Err(EncodedVerifyError::Verify(
                VerifyError::HeaderPicFactsMismatch
            ))
        );

        let mut extra_flag = temen_encode::scan_unit(&wire).unwrap();
        extra_flag.header_pic_facts.as_mut().unwrap().flags |= temen_ir::pic_flag::USES_THREADS;
        assert_eq!(
            verify_scanned_module(&extra_flag),
            Err(EncodedVerifyError::Verify(
                VerifyError::HeaderPicFactsMismatch
            ))
        );

        // 2. Lying about uses_data_top must fail closed.
        let mut wrong_top = temen_encode::scan_unit(&wire).unwrap();
        wrong_top.header_pic_facts.as_mut().unwrap().uses_data_top = false;
        assert_eq!(
            verify_scanned_module(&wrong_top),
            Err(EncodedVerifyError::Verify(
                VerifyError::HeaderPicFactsMismatch
            ))
        );

        // 3. Swapping canonical first-occurrence order of data_syms must fail closed.
        let mut swapped = temen_encode::scan_unit(&wire).unwrap();
        swapped
            .header_pic_facts
            .as_mut()
            .unwrap()
            .data_syms
            .swap(0, 1);
        assert_eq!(
            verify_scanned_module(&swapped),
            Err(EncodedVerifyError::Verify(
                VerifyError::HeaderPicFactsMismatch
            ))
        );

        // 4. Omitting a referenced DataSym must fail closed.
        let mut omitted = temen_encode::scan_unit(&wire).unwrap();
        omitted.header_pic_facts.as_mut().unwrap().data_syms.pop();
        assert_eq!(
            verify_scanned_module(&omitted),
            Err(EncodedVerifyError::Verify(
                VerifyError::HeaderPicFactsMismatch
            ))
        );

        // 5. Adding an unused RefSym in header must fail closed.
        let mut extra_ref = temen_encode::scan_unit(&wire).unwrap();
        extra_ref
            .header_pic_facts
            .as_mut()
            .unwrap()
            .ref_syms
            .push(temen_encode::SymId(0));
        assert_eq!(
            verify_scanned_module(&extra_ref),
            Err(EncodedVerifyError::Verify(
                VerifyError::HeaderPicFactsMismatch
            ))
        );

        // Sanity: unmodified scanned unit verifies on parallel path too.
        verify_scanned_module_on(&scanned, 2).expect("parallel verify");
    }
}
