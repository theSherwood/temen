//! Stage 4 compile-once PIC library emission and cross-library eligibility analysis for
//! `temen-wasm-jit` (`#3515` Slice 2).
//!
//! Each PIC [`temen_ir::LinkUnit`] / object-dialect [`Module`] compiles **once** into a
//! position-independent WebAssembly module (keyed by its content digest) that can be instantiated
//! into any number of isolated domains sharing the compiled `WebAssembly.Module`:
//!
//! - Imports: `env.memory`, `env.trap`, `env.call_interp`, `env.__indirect_function_table` (min 0).
//! - Globals: `fuel` (0), `mapped` (1), `win` (2), `pagestate` (3), `got` (4, mut `i32`).
//! - All memory accesses reuse the exact unified SoftMMU 1-level PTE lowering (`softmmu.rs`,
//!   `INVARIANTS.md` #2).
//! - All PIC address/slot loads read host-populated constant offsets from the domain's immutable
//!   linear-memory GOT (`global.get $got`), mirroring Cranelift's `LibraryGot` and bytecode's
//!   `BytecodeGot` 1:1 (`INVARIANTS.md` #15).
//! - Cross-library `Inst::CallSym` dispatches via `call_indirect` through the domain's shared
//!   `WebAssembly.Table` at the slot stored in `got.call_syms[sym_idx]`.
//! - Guest `Inst::CallIndirect` / `Terminator::ReturnCallIndirect` masks dynamically against
//!   `got.table_mask` (`(1 << domain_table_log2) - 1`), so the compiled library module is
//!   independent of the linking domain's total function/table size and guest indirect calls can
//!   never reach out-of-mask host-import bounce slots placed at `>= table_size`.

use std::collections::{HashMap, HashSet};

use temen_ir::{FuncType, ImportShape, Inst, Module, PicLayout, Terminator, TypeEntry, ValType};

use super::{
    cap_oversized, emit_module_inner, est_emitted_size, func_callees, func_in_subset_inner,
    resumes_a_fiber, resumes_blocking, rewrites_stack_or_image, serves_or_calls_a_server, sig_of,
    starts_or_joins, Error, IMPORTED_FUNCS, MAX_EST_EMITTED_MODULE_BYTES, XCALL_MAX_SLOTS,
};

/// The wasm global index of a PIC library's per-domain GOT linear-memory base pointer (`mut i32`,
/// exported as `"got"`). Emitted only for PIC library modules.
pub(crate) const GOT_GLOBAL_IDX: u32 = 4;

/// Byte offsets of the 5-word fixed GOT header (all 8-byte aligned `u64` slots in host linear
/// memory, matching `BytecodeGot` / `LibraryGot`).
pub const PIC_GOT_DATA_BASE_OFF: u32 = 0;
pub const PIC_GOT_TLS_BASE_OFF: u32 = 8;
pub const PIC_GOT_DATA_TOP_OFF: u32 = 16;
pub const PIC_GOT_REF_FUNC_BASE_OFF: u32 = 24;
pub const PIC_GOT_TABLE_MASK_OFF: u32 = 32;
/// Fixed header size in bytes (5 × `u64`). Variable tail follows in `PicLayout` order:
/// `data_syms[D]`, `ref_syms[R]`, `call_syms[C]` (each one `u64` word).
pub const PIC_GOT_HEADER_BYTES: u32 = 40;
/// Number of `u64` words in the fixed GOT header.
pub const PIC_GOT_HEADER_WORDS: usize = 5;

/// High-bit tag on `env.call_interp(target, args_ptr)` targets indicating a bounce to a retained
/// domain powerbox import (`domain_import_slot = target & !PIC_IMPORT_BOUNCE_BASE`) rather than a
/// dispatch-table function slot. Placed in table slots `>= table_size` (outside `got.table_mask`)
/// so guest `call.dyn` can never invoke them directly (`INVARIANTS.md` #2).
pub const PIC_IMPORT_BOUNCE_BASE: u32 = 0x8000_0000;

/// Total `u64` words in a library's linear-memory GOT for `layout`.
#[inline]
pub fn pic_got_word_count(layout: &PicLayout) -> usize {
    PIC_GOT_HEADER_WORDS + layout.data_syms.len() + layout.ref_syms.len() + layout.call_syms.len()
}

/// Precomputed byte offsets and symbol lookup maps for emitting one PIC library module.
pub(crate) struct PicEmitCtx<'a> {
    pub data_syms_off: u32,
    pub ref_syms_off: u32,
    pub call_syms_off: u32,
    data_sym_map: HashMap<(&'a [u8], bool), u32>,
    ref_sym_map: HashMap<&'a [u8], u32>,
    call_sym_map: HashMap<u32, u32>,
}

impl<'a> PicEmitCtx<'a> {
    pub(crate) fn new(layout: &'a PicLayout) -> Self {
        let data_syms_off = PIC_GOT_HEADER_BYTES;
        let ref_syms_off = data_syms_off + (layout.data_syms.len() as u32) * 8;
        let call_syms_off = ref_syms_off + (layout.ref_syms.len() as u32) * 8;
        let data_sym_map = layout
            .data_syms
            .iter()
            .enumerate()
            .map(|(i, (name, tls))| ((name.as_bytes(), *tls), i as u32))
            .collect();
        let ref_sym_map = layout
            .ref_syms
            .iter()
            .enumerate()
            .map(|(i, name)| (name.as_bytes(), i as u32))
            .collect();
        let call_sym_map = layout
            .call_syms
            .iter()
            .enumerate()
            .map(|(i, &imp)| (imp, i as u32))
            .collect();
        Self {
            data_syms_off,
            ref_syms_off,
            call_syms_off,
            data_sym_map,
            ref_sym_map,
            call_sym_map,
        }
    }

    #[inline]
    pub(crate) fn data_sym_off(&self, name: &[u8], tls: bool) -> Option<u32> {
        let idx = *self.data_sym_map.get(&(name, tls))?;
        Some(self.data_syms_off + idx * 8)
    }

    #[inline]
    pub(crate) fn ref_sym_off(&self, name: &[u8]) -> Option<u32> {
        let idx = *self.ref_sym_map.get(name)?;
        Some(self.ref_syms_off + idx * 8)
    }

    #[inline]
    pub(crate) fn call_sym_off(&self, import: u32) -> Option<u32> {
        let idx = *self.call_sym_map.get(&import)?;
        Some(self.call_syms_off + idx * 8)
    }
}

/// Static per-function call-graph and serviceability summary computed once during
/// [`compile_library_wasm`] so link-time eligibility across a [`LinkedProgram`] runs in O(V+E)
/// without re-decoding any library IR.
#[derive(Clone, Debug)]
pub struct PicLibSummary {
    /// True if function `i` directly contains a non-bounceable seed that cannot run even under a
    /// parking JSPI bounce (`suspend`, `setjmp`, `clone_caller`/`exec_module`, `thread.spawn`, or
    /// a `non_bounceable_imports` call).
    pub local_bad: Vec<bool>,
    /// True if function `i` directly contains an op that may park its task (`svc_wait`, non-builtin
    /// interface `CapCall`, blocking `STREAM`/`CHANNEL`/`TIMER`/`INSTANTIATOR` `CapCall`,
    /// `CallImportDyn`, futex `memory.atomic.wait`, or blocking `cont.resume`). Bounceable when
    /// `compute_linked_pic_eligibility` is called with `parks = true`; excluded when `parks = false`.
    pub may_park: Vec<bool>,
    /// True if function `i` executes `cont.resume` (becomes bad if any function in the linked
    /// program is bad, matching `bounce_serviceable`'s `a_fiber_may_stop` rule).
    pub resumes_fiber: Vec<bool>,
    /// Distinct `FuncType` signatures used by `CallIndirect` / `ReturnCallIndirect` in function `i`.
    pub indirect_sigs: Vec<Vec<FuncType>>,
    /// Intra-library direct callees (`Call` / `ReturnCall`) of function `i`.
    pub direct_callees: Vec<Vec<u32>>,
    /// `PicLayout::call_syms` indices invoked by `Inst::CallSym` in function `i`.
    pub sym_callees: Vec<Vec<u32>>,
    /// Exact `(params, results)` signature of every function `i` in this library.
    pub func_sigs: Vec<FuncType>,
    /// True if `!emitted[i]` and function `i` has a scalar, arity-bounded signature that
    /// [`crate::emit_named_trampoline_bundle`] can wrap in a B2 bounce shim.
    pub bounceable_leaf: Vec<bool>,
    /// True if all params & results of function `i` are scalar (`i32`/`i64`/`f32`/`f64`) so
    /// `COOP_RUN_TIERUP` can marshal calls directly across the JS↔wasm boundary.
    pub tierup_sig_ok: Vec<bool>,
}

/// Output of [`compile_library_wasm`]: one compile-once position-independent WebAssembly module
/// plus its link-time eligibility summary.
#[derive(Clone, Debug)]
pub struct PicWasmLib {
    /// Compiled PIC WebAssembly module bytes.
    pub wasm: Vec<u8>,
    /// Per-function bitmap: `emitted[i]` ⇒ `wasm` exports `"f{i}"`.
    pub emitted: Vec<bool>,
    /// `PicLayout` describing the GOT tail order (`data_syms`, `ref_syms`, `call_syms`).
    pub layout: PicLayout,
    /// Precomputed static summary for [`compute_linked_pic_eligibility`].
    pub summary: PicLibSummary,
}

/// Resolved target of one `PicLayout::call_syms[sym_idx]` entry at domain link time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PicGotCallTarget {
    /// Cross-library call to `libs[lib_idx]` function `func_idx`.
    LibFunc { lib_idx: usize, func_idx: u32 },
    /// Retained domain powerbox import at `domain_import_slot`. `bounceable` is `true` only when
    /// the host verified this import is synchronous (cannot park or rewrite stack/image) and has a
    /// scalar, arity-bounded signature.
    Import {
        domain_import_slot: u32,
        bounceable: bool,
    },
}

/// Link-time tier-up eligibility and B2 trampoline plan computed across all libraries of a
/// `LinkedProgram` by [`compute_linked_pic_eligibility`].
#[derive(Clone, Debug)]
pub struct LinkedPicEligibility {
    /// Per global dispatch slot (`0..total_funcs`): true iff eligible to tier up on `COOP_RUN_TIERUP`.
    pub eligible: Vec<bool>,
    /// Per global dispatch slot (`0..total_funcs`): exact `(params, results)` signature for
    /// `COOP_RUN_TIERUP` scalar marshaling and B2 bounce shims.
    pub sigs: Vec<FuncType>,
    /// Global slots `0..total_funcs` that are NOT emitted in their library's wasm yet ARE
    /// `bounceable_leaf && !bad`, so they need a B2 bounce shim in `table[slot]`.
    pub func_bounce_slots: Vec<u32>,
    /// Retained bounceable domain imports assigned synthetic table slots `table_size + j` (outside
    /// `got.table_mask`), paired as `(table_slot, domain_import_slot, sig)`.
    pub import_bounce_slots: Vec<(u32, u32, FuncType)>,
    /// Map from `domain_import_slot` → assigned synthetic table slot `>= table_size`.
    pub import_slot_map: HashMap<u32, u32>,
}

#[inline]
fn is_scalar_sig(f: &FuncType) -> bool {
    let ok = |t: &ValType| matches!(t, ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64);
    f.params.iter().all(ok)
        && f.results.iter().all(ok)
        && f.params.len() <= XCALL_MAX_SLOTS
        && f.results.len() <= XCALL_MAX_SLOTS
}

#[inline]
fn is_scalar_func(f: &temen_ir::Func) -> bool {
    let ok = |t: &ValType| matches!(t, ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64);
    f.params.iter().all(ok)
        && f.results.iter().all(ok)
        && f.params.len() <= XCALL_MAX_SLOTS
        && f.results.len() <= XCALL_MAX_SLOTS
}

/// Compile one verified object-dialect PIC [`Module`] (`LinkUnit::module`) into a compile-once
/// position-independent [`PicWasmLib`].
///
/// Reuses `emit_module_inner` / `emit_func` with the unified `#3446` SoftMMU PTE lowering
/// (`INVARIANTS.md` #2, #15). `non_bounceable_imports` lists host import names (e.g.
/// `temen_posix::NON_BOUNCEABLE_IMPORTS`) whose calls rewrite stack/image and cannot run inside a
/// synchronous `call_interp` bounce.
pub fn compile_library_wasm(
    m: &Module,
    shared_memory: bool,
    page_log2: u8,
    non_bounceable_imports: &[&str],
) -> Result<PicWasmLib, Error> {
    let layout = PicLayout::from_module(m);
    let pic_ctx = PicEmitCtx::new(&layout);
    let n = m.funcs.len();

    // Compute always-bad serviceability and direct callees BEFORE emitting wasm so functions that
    // can never be eligible in any domain (`local_bad` or direct intra-library callers of
    // `local_bad`) are excluded from `emit_module_inner`. Functions that merely `may_park` are
    // kept as bounceable leaves so their callers emit once and work under both `parks = false`
    // (filtered at link time) and `parks = true` (JSPI parking bounces).
    let mut local_bad: Vec<bool> = m
        .funcs
        .iter()
        .map(|f| {
            f.uses_suspend()
                || rewrites_stack_or_image(m, f, non_bounceable_imports)
                || f.uses_threads()
        })
        .collect();
    let may_park: Vec<bool> = m
        .funcs
        .iter()
        .map(|f| {
            serves_or_calls_a_server(f, true)
                || pic_cap_or_dyn_import_may_park(f)
                || f.uses_futex()
                || starts_or_joins(f)
                || resumes_blocking(f)
        })
        .collect();
    let direct_callees: Vec<Vec<u32>> = m.funcs.iter().map(func_callees).collect();
    loop {
        let mut changed = false;
        for i in 0..n {
            if local_bad[i] {
                continue;
            }
            if direct_callees[i]
                .iter()
                .any(|&c| (c as usize) < n && local_bad[c as usize])
            {
                local_bad[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut in_subset: Vec<bool> = m
        .funcs
        .iter()
        .enumerate()
        .map(|(i, f)| !local_bad[i] && func_in_subset_inner(m, f, true))
        .collect();
    cap_oversized(m, &mut in_subset);
    let est: Vec<usize> = m.funcs.iter().map(est_emitted_size).collect();
    let mut est_total: usize = (0..n).filter(|&i| in_subset[i]).map(|i| est[i]).sum();
    while est_total > MAX_EST_EMITTED_MODULE_BYTES {
        let Some(worst) = (0..n).filter(|&i| in_subset[i]).max_by_key(|&i| est[i]) else {
            break;
        };
        in_subset[worst] = false;
        est_total -= est[worst];
    }

    // Intra-library bounce leaves: any non-subset, non-bad function whose signature fits the
    // scalar B2 scratch transport (`emit_named_trampoline_bundle`).
    let leaf: Vec<bool> = (0..n)
        .map(|i| !in_subset[i] && !local_bad[i] && is_scalar_func(&m.funcs[i]))
        .collect();

    let mut emit: Vec<bool> = in_subset.clone();
    loop {
        let mut changed = false;
        for i in 0..n {
            if !emit[i] {
                continue;
            }
            for &c in &direct_callees[i] {
                let c = c as usize;
                if c >= n || (!emit[c] && !leaf[c]) {
                    emit[i] = false;
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut wasm_of: Vec<Option<u32>> = vec![None; n];
    let mut emitted: Vec<usize> = Vec::new();
    for (i, &e) in emit.iter().enumerate() {
        if e {
            wasm_of[i] = Some(IMPORTED_FUNCS + emitted.len() as u32);
            emitted.push(i);
        }
    }

    let mut wasm = if emitted.is_empty() {
        Vec::new()
    } else {
        emit_module_inner(
            m,
            shared_memory,
            &emitted,
            &wasm_of,
            &leaf,
            None,
            Some(page_log2),
            &[],
            &[],
            &[],
            &[],
            false,
            Some(&pic_ctx),
            false,
        )?
    };
    wasm.shrink_to_fit();

    // Build static call-graph & serviceability summary in one linear pass over `m.funcs`.
    let mut resumes_fiber = Vec::with_capacity(n);
    let mut indirect_sigs = Vec::with_capacity(n);
    let mut sym_callees = Vec::with_capacity(n);
    let mut func_sigs = Vec::with_capacity(n);
    let mut bounceable_leaf = Vec::with_capacity(n);
    let mut tierup_sig_ok = Vec::with_capacity(n);

    for (i, f) in m.funcs.iter().enumerate() {
        resumes_fiber.push(resumes_a_fiber(f));

        let mut isigs: Vec<FuncType> = Vec::new();
        let mut syms: Vec<u32> = Vec::new();
        for b in &f.blocks {
            for inst in f.insts_of(b) {
                match inst {
                    Inst::CallIndirect { ty, .. } => {
                        let ft = sig_of(&m.types, *ty);
                        if !isigs.contains(ft) {
                            isigs.push(ft.clone());
                        }
                    }
                    Inst::CallSym { import, .. } => {
                        if let Some(&sidx) = pic_ctx.call_sym_map.get(import) {
                            if !syms.contains(&sidx) {
                                syms.push(sidx);
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let Terminator::ReturnCallIndirect { ty, .. } = &b.term {
                let ft = sig_of(&m.types, *ty);
                if !isigs.contains(ft) {
                    isigs.push(ft.clone());
                }
            }
        }
        indirect_sigs.push(isigs);
        sym_callees.push(syms);

        let sig = FuncType {
            params: f.params.clone(),
            results: f.results.clone(),
        };
        let scalar_ok = is_scalar_sig(&sig);
        func_sigs.push(sig);
        bounceable_leaf.push(!emit[i] && !local_bad[i] && scalar_ok);
        tierup_sig_ok.push(scalar_ok);
    }

    let summary = PicLibSummary {
        local_bad,
        may_park,
        resumes_fiber,
        indirect_sigs,
        direct_callees,
        sym_callees,
        func_sigs,
        bounceable_leaf,
        tierup_sig_ok,
    };

    Ok(PicWasmLib {
        wasm,
        emitted: emit,
        layout,
        summary,
    })
}

/// Compute cross-library tier-up eligibility and the B2 bounce-shim plan over a linked set of
/// [`PicWasmLib`]s.
///
/// - `libs[k]` is `(wasm_lib, fbase, call_sym_targets)` where `call_sym_targets` is aligned 1:1
///   with `wasm_lib.layout.call_syms`.
/// - `import_sigs` maps each retained `domain_import_slot` to its `(FuncType)` (from
///   `LinkedProgram::merged_imports` + `merged_types`) so bounceable host imports receive
///   trampolines at slots `table_size + j`.
/// - `table_size` is the domain's power-of-two `BytecodeFnTable::len()`.
/// - `holds_jit` is `true` when the domain holds a `GrantKind::Jit` capability (dynamic `Jit.install`
///   slots `>= total_funcs` are not mirrored into the static PIC table, so functions using
///   `CallIndirect` stay on the interpreter to preserve oracle parity, `INVARIANTS.md` #9).
/// - `parks` is `true` when the host driver runs emitted frames under JSPI suspending bounces
///   (`WebAssembly.Suspending` / `WebAssembly.promising`), allowing `may_park` leaves to bounce
///   and park cleanly.
pub fn compute_linked_pic_eligibility(
    libs: &[(&PicWasmLib, u32, &[PicGotCallTarget])],
    import_sigs: &HashMap<u32, FuncType>,
    table_size: u32,
    holds_jit: bool,
    parks: bool,
) -> LinkedPicEligibility {
    let total_funcs: usize = libs.iter().map(|(l, _, _)| l.emitted.len()).sum();
    let mut emitted = vec![false; total_funcs];
    let mut bounceable_leaf = vec![false; total_funcs];
    let mut tierup_sig_ok = vec![false; total_funcs];
    let mut sigs = vec![
        FuncType {
            params: Vec::new(),
            results: Vec::new(),
        };
        total_funcs
    ];
    let mut bad = vec![false; total_funcs];
    let mut resumes_fiber = vec![false; total_funcs];
    let mut direct_edges: Vec<Vec<usize>> = vec![Vec::new(); total_funcs];
    let mut indirect_sigs: Vec<&[FuncType]> = vec![&[]; total_funcs];

    // Assign synthetic table slots `>= table_size` for bounceable host imports referenced by any
    // emitted library's `CallSym`.
    let mut import_slot_map: HashMap<u32, u32> = HashMap::new();
    let mut import_bounce_slots: Vec<(u32, u32, FuncType)> = Vec::new();
    let mut next_import_table_slot = table_size;

    for &(lib, fbase, call_targets) in libs {
        let fbase_usize = fbase as usize;
        let s = &lib.summary;
        for fi in 0..lib.emitted.len() {
            let g = fbase_usize + fi;
            emitted[g] = lib.emitted[fi];
            bounceable_leaf[g] = s.bounceable_leaf[fi];
            tierup_sig_ok[g] = s.tierup_sig_ok[fi];
            sigs[g] = s.func_sigs[fi].clone();
            resumes_fiber[g] = s.resumes_fiber[fi];
            indirect_sigs[g] = &s.indirect_sigs[fi];

            let mut is_bad = s.local_bad[fi]
                || (!parks && s.may_park[fi])
                || (!lib.emitted[fi] && !s.bounceable_leaf[fi]);
            if holds_jit && !s.indirect_sigs[fi].is_empty() {
                is_bad = true;
            }

            for &c in &s.direct_callees[fi] {
                let target = fbase_usize + c as usize;
                if target < total_funcs {
                    direct_edges[g].push(target);
                } else {
                    is_bad = true;
                }
            }
            for &sym_idx in &s.sym_callees[fi] {
                match call_targets.get(sym_idx as usize).copied() {
                    Some(PicGotCallTarget::LibFunc { lib_idx, func_idx }) => {
                        if let Some(&(_, tfbase, _)) = libs.get(lib_idx) {
                            let target = tfbase as usize + func_idx as usize;
                            if target < total_funcs {
                                direct_edges[g].push(target);
                            } else {
                                is_bad = true;
                            }
                        } else {
                            is_bad = true;
                        }
                    }
                    Some(PicGotCallTarget::Import {
                        domain_import_slot,
                        bounceable,
                    }) => {
                        if bounceable {
                            if let Some(ft) = import_sigs.get(&domain_import_slot) {
                                if is_scalar_sig(ft) {
                                    import_slot_map.entry(domain_import_slot).or_insert_with(
                                        || {
                                            let slot = next_import_table_slot;
                                            next_import_table_slot += 1;
                                            import_bounce_slots.push((
                                                slot,
                                                domain_import_slot,
                                                ft.clone(),
                                            ));
                                            slot
                                        },
                                    );
                                } else {
                                    is_bad = true;
                                }
                            } else {
                                is_bad = true;
                            }
                        } else {
                            is_bad = true;
                        }
                    }
                    None => is_bad = true,
                }
            }
            bad[g] = is_bad;
        }
    }

    // If any function in the linked program is bad, any `cont.resume` could resume into a bad
    // frame (matching `bounce_serviceable`'s `a_fiber_may_stop` rule).
    if bad.iter().any(|&b| b) {
        for g in 0..total_funcs {
            if resumes_fiber[g] {
                bad[g] = true;
            }
        }
    }

    // Monotone fixpoint with signature-precise indirect reachability: a `CallIndirect(sig)` can
    // only ever invoke a function whose exact `FuncType` equals `sig` (both wasm and the bytecode
    // interpreter trap `IndirectCallType` on any signature mismatch, `INVARIANTS.md` #9).
    let mut bad_sigs: HashSet<&FuncType> = HashSet::new();
    for g in 0..total_funcs {
        if bad[g] {
            bad_sigs.insert(&sigs[g]);
        }
    }
    loop {
        let mut changed = false;
        for g in 0..total_funcs {
            if bad[g] {
                continue;
            }
            let reaches_bad = direct_edges[g].iter().any(|&c| bad[c])
                || indirect_sigs[g].iter().any(|ft| bad_sigs.contains(ft));
            if reaches_bad {
                bad[g] = true;
                bad_sigs.insert(&sigs[g]);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let eligible: Vec<bool> = (0..total_funcs)
        .map(|g| emitted[g] && !bad[g] && tierup_sig_ok[g])
        .collect();
    let func_bounce_slots: Vec<u32> = (0..total_funcs)
        .filter(|&g| !emitted[g] && bounceable_leaf[g] && !bad[g])
        .map(|g| g as u32)
        .collect();

    LinkedPicEligibility {
        eligible,
        sigs,
        func_bounce_slots,
        import_bounce_slots,
        import_slot_map,
    }
}

/// Helper for checking whether a `CallSym` import's signature is valid in the PIC wasm subset.
pub(crate) fn call_sym_sig(m: &Module, import: u32) -> Option<&FuncType> {
    let imp = m.imports.get(import as usize)?;
    let ImportShape::Func(ty_idx) = imp.shape else {
        return None;
    };
    match m.types.get(ty_idx as usize) {
        Some(TypeEntry::Func(ft)) => Some(ft),
        _ => None,
    }
}

/// Fail-closed check for `CapCall` / `CallImportDyn` instructions that may park inside a
/// non-JSPI `CoopPump::bounce` (e.g. `STREAM` reads/writes, `INSTANTIATOR`, `JIT`, `SELF::REAP`,
/// or non-builtin interface calls). Purely synchronous builtins (`ADDRESS_SPACE`, `SHARED_REGION`,
/// `POST`, `CLOCK`, `EXIT`, `CODE`, `BUDGET` `op <= 3`, `ATTESTER`, non-blocking `SELF` ops)
/// remain bounceable so allocators and event posting do not poison callers.
fn pic_cap_or_dyn_import_may_park(f: &temen_ir::Func) -> bool {
    use temen_ir::cap_id;
    f.iter_insts().any(|i| match i {
        Inst::CallImportDyn { .. } => true,
        Inst::CapCall { idx, .. } => {
            let c = f.cap_call(*idx);
            match c.type_id {
                cap_id::ADDRESS_SPACE
                | cap_id::SHARED_REGION
                | cap_id::POST
                | cap_id::CLOCK
                | cap_id::EXIT
                | cap_id::MODULE_LOADER
                | cap_id::CODE
                | cap_id::ATTESTER
                | temen_ir::CAP_ATTEST_TYPE_ID => false,
                cap_id::BUDGET => c.op > 3,
                temen_ir::CAP_SELF_TYPE_ID => matches!(
                    c.op & 0xFF,
                    temen_ir::self_op::SVC_WAIT
                        | temen_ir::self_op::CLONE_CALLER
                        | temen_ir::self_op::EXEC_MODULE
                        | temen_ir::self_op::REAP
                ),
                _ => true,
            }
        }
        _ => false,
    })
}

/// Magic header + version for [`PicWasmLib::encode_meta`] / [`PicWasmLib::decode_meta`] (`#3589`).
const PIC_META_MAGIC: [u8; 4] = *b"TPIC";
pub const PIC_META_CODEC_VERSION: u32 = 1;

fn val_type_to_u8(t: ValType) -> u8 {
    match t {
        ValType::I32 => 0,
        ValType::I64 => 1,
        ValType::F32 => 2,
        ValType::F64 => 3,
        ValType::V128 => 4,
        ValType::Ref => 5,
        ValType::Cap => 6,
    }
}

fn u8_to_val_type(b: u8) -> Option<ValType> {
    match b {
        0 => Some(ValType::I32),
        1 => Some(ValType::I64),
        2 => Some(ValType::F32),
        3 => Some(ValType::F64),
        4 => Some(ValType::V128),
        5 => Some(ValType::Ref),
        6 => Some(ValType::Cap),
        _ => None,
    }
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn put_bits(out: &mut Vec<u8>, bits: &[bool]) {
    put_u32(out, bits.len() as u32);
    let mut byte = 0u8;
    for (i, &b) in bits.iter().enumerate() {
        if b {
            byte |= 1 << (i & 7);
        }
        if (i & 7) == 7 {
            out.push(byte);
            byte = 0;
        }
    }
    if (bits.len() & 7) != 0 {
        out.push(byte);
    }
}

fn put_func_type(out: &mut Vec<u8>, ft: &FuncType) {
    put_u32(out, ft.params.len() as u32);
    for &p in &ft.params {
        out.push(val_type_to_u8(p));
    }
    put_u32(out, ft.results.len() as u32);
    for &r in &ft.results {
        out.push(val_type_to_u8(r));
    }
}

fn get_u8(cur: &mut &[u8]) -> Option<u8> {
    let (&b, rest) = cur.split_first()?;
    *cur = rest;
    Some(b)
}

fn get_u32(cur: &mut &[u8]) -> Option<u32> {
    if cur.len() < 4 {
        return None;
    }
    let (head, rest) = cur.split_at(4);
    *cur = rest;
    Some(u32::from_le_bytes(head.try_into().ok()?))
}

fn get_str(cur: &mut &[u8]) -> Option<String> {
    let len = get_u32(cur)? as usize;
    if cur.len() < len {
        return None;
    }
    let (head, rest) = cur.split_at(len);
    *cur = rest;
    core::str::from_utf8(head).ok().map(String::from)
}

fn get_bits(cur: &mut &[u8]) -> Option<Vec<bool>> {
    let len = get_u32(cur)? as usize;
    let nbytes = len.div_ceil(8);
    if cur.len() < nbytes {
        return None;
    }
    let (head, rest) = cur.split_at(nbytes);
    *cur = rest;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        out.push((head[i >> 3] & (1 << (i & 7))) != 0);
    }
    Some(out)
}

fn get_func_type(cur: &mut &[u8]) -> Option<FuncType> {
    let np = get_u32(cur)? as usize;
    if cur.len() < np {
        return None;
    }
    let mut params = Vec::with_capacity(np);
    for _ in 0..np {
        params.push(u8_to_val_type(get_u8(cur)?)?);
    }
    let nr = get_u32(cur)? as usize;
    if cur.len() < nr {
        return None;
    }
    let mut results = Vec::with_capacity(nr);
    for _ in 0..nr {
        results.push(u8_to_val_type(get_u8(cur)?)?);
    }
    Some(FuncType { params, results })
}

impl PicWasmLib {
    /// Serialize `emitted`, `layout`, and `summary` (everything except `wasm`) into a compact
    /// deterministic binary blob for out-of-process persistent caching (`#3589`).
    pub fn encode_meta(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4096);
        out.extend_from_slice(&PIC_META_MAGIC);
        put_u32(&mut out, PIC_META_CODEC_VERSION);
        put_bits(&mut out, &self.emitted);
        put_u32(&mut out, self.layout.data_syms.len() as u32);
        for (name, tls) in &self.layout.data_syms {
            put_str(&mut out, name);
            out.push(u8::from(*tls));
        }
        put_u32(&mut out, self.layout.ref_syms.len() as u32);
        for name in &self.layout.ref_syms {
            put_str(&mut out, name);
        }
        put_u32(&mut out, self.layout.call_syms.len() as u32);
        for &imp in &self.layout.call_syms {
            put_u32(&mut out, imp);
        }
        put_u32(&mut out, self.layout.num_imports);
        out.push(u8::from(self.layout.uses_data_top));

        put_bits(&mut out, &self.summary.local_bad);
        put_bits(&mut out, &self.summary.may_park);
        put_bits(&mut out, &self.summary.resumes_fiber);
        put_bits(&mut out, &self.summary.bounceable_leaf);
        put_bits(&mut out, &self.summary.tierup_sig_ok);

        put_u32(&mut out, self.summary.indirect_sigs.len() as u32);
        for sigs in &self.summary.indirect_sigs {
            put_u32(&mut out, sigs.len() as u32);
            for ft in sigs {
                put_func_type(&mut out, ft);
            }
        }
        put_u32(&mut out, self.summary.direct_callees.len() as u32);
        for callees in &self.summary.direct_callees {
            put_u32(&mut out, callees.len() as u32);
            for &c in callees {
                put_u32(&mut out, c);
            }
        }
        put_u32(&mut out, self.summary.sym_callees.len() as u32);
        for callees in &self.summary.sym_callees {
            put_u32(&mut out, callees.len() as u32);
            for &c in callees {
                put_u32(&mut out, c);
            }
        }
        put_u32(&mut out, self.summary.func_sigs.len() as u32);
        for ft in &self.summary.func_sigs {
            put_func_type(&mut out, ft);
        }
        out
    }

    /// Reconstruct a [`PicWasmLib`] from a [`Self::encode_meta`] blob + cached `wasm` bytes.
    /// Fails closed (`None`) on magic/version mismatch, truncation, or trailing garbage.
    pub fn decode_meta(meta: &[u8], wasm: Vec<u8>) -> Option<Self> {
        if meta.len() < 8 || meta[..4] != PIC_META_MAGIC {
            return None;
        }
        let mut cur = &meta[4..];
        if get_u32(&mut cur)? != PIC_META_CODEC_VERSION {
            return None;
        }
        let emitted = get_bits(&mut cur)?;
        let n_data = get_u32(&mut cur)? as usize;
        let mut data_syms = Vec::with_capacity(n_data.min(4096));
        for _ in 0..n_data {
            let name = get_str(&mut cur)?;
            let tls = get_u8(&mut cur)? != 0;
            data_syms.push((name, tls));
        }
        let n_ref = get_u32(&mut cur)? as usize;
        let mut ref_syms = Vec::with_capacity(n_ref.min(4096));
        for _ in 0..n_ref {
            ref_syms.push(get_str(&mut cur)?);
        }
        let n_call = get_u32(&mut cur)? as usize;
        let mut call_syms = Vec::with_capacity(n_call.min(4096));
        for _ in 0..n_call {
            call_syms.push(get_u32(&mut cur)?);
        }
        let num_imports = get_u32(&mut cur)?;
        let uses_data_top = get_u8(&mut cur)? != 0;

        let local_bad = get_bits(&mut cur)?;
        let may_park = get_bits(&mut cur)?;
        let resumes_fiber = get_bits(&mut cur)?;
        let bounceable_leaf = get_bits(&mut cur)?;
        let tierup_sig_ok = get_bits(&mut cur)?;

        let n_ind = get_u32(&mut cur)? as usize;
        let mut indirect_sigs = Vec::with_capacity(n_ind.min(4096));
        for _ in 0..n_ind {
            let m = get_u32(&mut cur)? as usize;
            let mut v = Vec::with_capacity(m.min(64));
            for _ in 0..m {
                v.push(get_func_type(&mut cur)?);
            }
            indirect_sigs.push(v);
        }
        let n_dir = get_u32(&mut cur)? as usize;
        let mut direct_callees = Vec::with_capacity(n_dir.min(4096));
        for _ in 0..n_dir {
            let m = get_u32(&mut cur)? as usize;
            let mut v = Vec::with_capacity(m.min(64));
            for _ in 0..m {
                v.push(get_u32(&mut cur)?);
            }
            direct_callees.push(v);
        }
        let n_sym = get_u32(&mut cur)? as usize;
        let mut sym_callees = Vec::with_capacity(n_sym.min(4096));
        for _ in 0..n_sym {
            let m = get_u32(&mut cur)? as usize;
            let mut v = Vec::with_capacity(m.min(64));
            for _ in 0..m {
                v.push(get_u32(&mut cur)?);
            }
            sym_callees.push(v);
        }
        let n_sigs = get_u32(&mut cur)? as usize;
        let mut func_sigs = Vec::with_capacity(n_sigs.min(4096));
        for _ in 0..n_sigs {
            func_sigs.push(get_func_type(&mut cur)?);
        }
        if !cur.is_empty() {
            return None;
        }
        let n = emitted.len();
        if local_bad.len() != n
            || may_park.len() != n
            || resumes_fiber.len() != n
            || bounceable_leaf.len() != n
            || tierup_sig_ok.len() != n
            || indirect_sigs.len() != n
            || direct_callees.len() != n
            || sym_callees.len() != n
            || func_sigs.len() != n
        {
            return None;
        }
        Some(Self {
            wasm,
            emitted,
            layout: PicLayout {
                data_syms,
                ref_syms,
                call_syms,
                num_imports,
                uses_data_top,
            },
            summary: PicLibSummary {
                local_bad,
                may_park,
                resumes_fiber,
                indirect_sigs,
                direct_callees,
                sym_callees,
                func_sigs,
                bounceable_leaf,
                tierup_sig_ok,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use wasmi::{Caller, Engine, Func, Linker, Memory, MemoryType, Store, Table, TableType, Val};

    fn parse_and_verify(src: &str) -> Module {
        let m = temen_text::parse_module(src).expect("parse module");
        temen_verify::verify_link_unit_module(&m).expect("verify unit");
        m
    }

    #[test]
    fn pic_library_reused_across_two_isolated_domains_with_cross_lib_and_dyn_calls() {
        // Library B: exports `add_secret(i32) -> i32`, reads `data.self 0`, returns `x + secret`.
        let lib_b_src = r#"
memory 18
data 0 "\x0a\x00\x00\x00"
export 0 func "add_secret" 0
func (i32) -> (i32) {
block 0 (vx: i32) {
  vp = data.self 0
  vs = i32.load vp
  vr = i32.add vx vs
  return vr
}
}
"#;
        // Library A:
        //   f0(i32) -> i32: computes `add_secret(x) + data.self[0] + (data.top as i32) + dyn(ref.func 1, x)`
        //   f1(i32) -> i32: returns `x * 2`
        let lib_a_src = r#"
memory 18
data 0 "\x03\x00\x00\x00"
type 0 func (i32) -> (i32)
import 0 func "add_secret" 0
export 0 func "run" 0
func (i32) -> (i32) {
block 0 (vx: i32) {
  vd = i32.const 0
  va = call.sym 0 vd (vx)
  vp = data.self 0
  vb = i32.load vp
  vt = data.top
  vti = i32.wrap_i64 vt
  vf = ref.func 1
  vc = call.dyn (i32) -> (i32) vf (vx)
  vs1 = i32.add va vb
  vs2 = i32.add vs1 vti
  vs3 = i32.add vs2 vc
  return vs3
}
}
func (i32) -> (i32) {
block 0 (vx: i32) {
  v2 = i32.const 2
  vr = i32.mul vx v2
  return vr
}
}
"#;
        let lib_a = compile_library_wasm(&parse_and_verify(lib_a_src), false, 12, &[])
            .expect("compile lib A");
        let lib_b = compile_library_wasm(&parse_and_verify(lib_b_src), false, 12, &[])
            .expect("compile lib B");

        wasmparser::Validator::new()
            .validate_all(&lib_a.wasm)
            .expect("lib A wasm validates");
        wasmparser::Validator::new()
            .validate_all(&lib_b.wasm)
            .expect("lib B wasm validates");
        assert_eq!(lib_a.emitted, vec![true, true]);
        assert_eq!(lib_b.emitted, vec![true]);

        // Compile each library's wasmi::Module ONCE and instantiate in TWO isolated domains with
        // distinct GOT bases, data_top, ref_func_base, and SoftMMU page mappings!
        let engine = Engine::default();
        let mod_a = wasmi::Module::new(&engine, &lib_a.wasm).expect("wasmi mod A");
        let mod_b = wasmi::Module::new(&engine, &lib_b.wasm).expect("wasmi mod B");

        let run_domain = |data_a_secret: i32,
                          data_b_secret: i32,
                          data_top: u64,
                          fbase_a: u32,
                          fbase_b: u32,
                          table_size: u32,
                          arg: i32|
         -> i32 {
            let mut store = Store::new(&engine, ());
            let mem = Memory::new(&mut store, MemoryType::new(16, None)).expect("mem");
            let table = Table::new(
                &mut store,
                TableType::new(wasmi::core::ValType::FuncRef, table_size, None),
                Val::FuncRef(wasmi::FuncRef::null()),
            )
            .expect("table");

            // Layout in linear memory (page_log2 = 12 => 4096 B pages):
            //   page 0 (0x0000): env cell (256 B) + PTE table (at 0x400) + GOT A (at 0x800) + GOT B (at 0x900)
            //   guest vpage 1 (0x1000) -> host 0x2000 (lib A data)
            //   guest vpage 2 (0x2000) -> host 0x3000 (lib B data)
            let env_ptr = 0u32;
            let pte_ptr = 0x400u32;
            let got_a_ptr = 0x800u32;
            let got_b_ptr = 0x900u32;
            let host_page_a = 0x2000u32;
            let host_page_b = 0x3000u32;

            // Write guest data into the two host pages.
            mem.write(
                &mut store,
                host_page_a as usize,
                &data_a_secret.to_le_bytes(),
            )
            .unwrap();
            mem.write(
                &mut store,
                host_page_b as usize,
                &data_b_secret.to_le_bytes(),
            )
            .unwrap();

            // Write SoftMMU PTEs (prot = RW = 3 in low bits, physical address in upper bits).
            let write_pte = |store: &mut Store<()>, vpage: usize, host_addr: u32| {
                let pte: u32 = (host_addr & !0xfff) | 3;
                mem.write(store, pte_ptr as usize + vpage * 4, &pte.to_le_bytes())
                    .unwrap();
            };
            write_pte(&mut store, 1, host_page_a);
            write_pte(&mut store, 2, host_page_b);

            let table_mask = table_size - 1;
            let write_got =
                |store: &mut Store<()>, ptr: u32, data_base: u64, fbase: u32, call_syms: &[u64]| {
                    let mut words = vec![
                        data_base,
                        0,
                        data_top,
                        u64::from(fbase),
                        u64::from(table_mask),
                    ];
                    words.extend_from_slice(call_syms);
                    for (i, w) in words.iter().enumerate() {
                        mem.write(&mut *store, ptr as usize + i * 8, &w.to_le_bytes())
                            .unwrap();
                    }
                };
            write_got(
                &mut store,
                got_a_ptr,
                0x1000,
                fbase_a,
                &[u64::from(fbase_b)],
            );
            write_got(&mut store, got_b_ptr, 0x2000, fbase_b, &[]);

            let mut linker = Linker::new(&engine);
            linker.define("env", "memory", mem).unwrap();
            linker
                .define("env", "__indirect_function_table", table)
                .unwrap();
            let trap_fn = Func::wrap(&mut store, |_c: Caller<'_, ()>, code: i32| -> () {
                panic!("unexpected env.trap({code})");
            });
            let bounce_fn = Func::wrap(&mut store, |_c: Caller<'_, ()>, _t: i32, _p: i32| -> () {
                panic!("unexpected env.call_interp");
            });
            linker.define("env", "trap", trap_fn).unwrap();
            linker.define("env", "call_interp", bounce_fn).unwrap();

            let inst_a = linker
                .instantiate(&mut store, &mod_a)
                .unwrap()
                .start(&mut store)
                .unwrap();
            let inst_b = linker
                .instantiate(&mut store, &mod_b)
                .unwrap()
                .start(&mut store)
                .unwrap();

            for (inst, got_ptr) in [(&inst_a, got_a_ptr), (&inst_b, got_b_ptr)] {
                inst.get_global(&store, "got")
                    .unwrap()
                    .set(&mut store, Val::I32(got_ptr as i32))
                    .unwrap();
                inst.get_global(&store, "fuel")
                    .unwrap()
                    .set(&mut store, Val::I64(1_000_000))
                    .unwrap();
                inst.get_global(&store, "mapped")
                    .unwrap()
                    .set(&mut store, Val::I64(0x10000))
                    .unwrap();
                inst.get_global(&store, "pagestate")
                    .unwrap()
                    .set(&mut store, Val::I32(pte_ptr as i32))
                    .unwrap();
            }

            // Populate shared indirect table at each domain's chosen `fbase_a` / `fbase_b`.
            let fa0 = inst_a.get_func(&store, "f0").unwrap();
            let fa1 = inst_a.get_func(&store, "f1").unwrap();
            let fb0 = inst_b.get_func(&store, "f0").unwrap();
            table
                .set(
                    &mut store,
                    u64::from(fbase_a),
                    Val::FuncRef(wasmi::FuncRef::new(fa0)),
                )
                .unwrap();
            table
                .set(
                    &mut store,
                    u64::from(fbase_a + 1),
                    Val::FuncRef(wasmi::FuncRef::new(fa1)),
                )
                .unwrap();
            table
                .set(
                    &mut store,
                    u64::from(fbase_b),
                    Val::FuncRef(wasmi::FuncRef::new(fb0)),
                )
                .unwrap();

            let typed = fa0.typed::<(i32, i32, i32), i32>(&store).expect("typed f0");
            typed.call(&mut store, (0, env_ptr as i32, arg)).unwrap()
        };

        // Domain 1: secret_a=3, secret_b=10, data_top=100, fbase_a=0, fbase_b=2, table=4, arg=7
        // Result = (7 + 10) + 3 + 100 + (7 * 2) = 134.
        assert_eq!(run_domain(3, 10, 100, 0, 2, 4, 7), 134);

        // Domain 2: same compiled modules, DIFFERENT secrets/data_top/fbase/table_size!
        // secret_a=50, secret_b=200, data_top=1000, fbase_a=4, fbase_b=1, table=8, arg=5
        // Result = (5 + 200) + 50 + 1000 + (5 * 2) = 1265.
        assert_eq!(run_domain(50, 200, 1000, 4, 1, 8, 5), 1265);
    }

    #[test]
    fn linked_pic_eligibility_is_signature_precise_and_respects_holds_jit_and_imports() {
        // Library with:
        //   f0: (i32) -> (i32), does call.dyn (i32) -> (i32)
        //   f1: (i64) -> (i64), does call.dyn (i64) -> (i64)
        //   f2: (i64) -> (i64), calls non-bounceable import 0 (`non_bounce`) -> bad!
        //   f3: (i32) -> (i32), calls bounceable sync import 1 (`sync_host`) -> eligible!
        let src = r#"
memory 18
type 0 func (i64) -> (i64)
type 1 func (i32) -> (i32)
import 0 func "non_bounce" 0
import 1 func "sync_host" 1
func (i32) -> (i32) {
block 0 (vx: i32) {
  vf = i32.const 0
  vr = call.dyn (i32) -> (i32) vf (vx)
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vf = i32.const 1
  vr = call.dyn (i64) -> (i64) vf (vx)
  return vr
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vd = i32.const 0
  vr = call.sym 0 vd (vx)
  return vr
}
}
func (i32) -> (i32) {
block 0 (vx: i32) {
  vd = i32.const 0
  vr = call.sym 1 vd (vx)
  return vr
}
}
"#;
        let lib = compile_library_wasm(&parse_and_verify(src), false, 12, &["non_bounce"])
            .expect("compile lib");
        let call_targets = [
            PicGotCallTarget::Import {
                domain_import_slot: 0,
                bounceable: false,
            },
            PicGotCallTarget::Import {
                domain_import_slot: 1,
                bounceable: true,
            },
        ];
        let mut import_sigs = HashMap::new();
        import_sigs.insert(
            0,
            FuncType {
                params: vec![ValType::I64],
                results: vec![ValType::I64],
            },
        );
        import_sigs.insert(
            1,
            FuncType {
                params: vec![ValType::I32],
                results: vec![ValType::I32],
            },
        );

        // Without `holds_jit`:
        //   f2 is bad (non-bounceable import, sig (i64)->(i64))
        //   f1 is bad (call.dyn (i64)->(i64) could hit f2)
        //   f0 stays ELIGIBLE (call.dyn (i32)->(i32) cannot hit f2!)
        //   f3 stays ELIGIBLE (bounceable sync import 1 gets synthetic table slot >= 4)
        let elig = compute_linked_pic_eligibility(
            &[(&lib, 0, &call_targets)],
            &import_sigs,
            4,
            false,
            false,
        );
        assert_eq!(elig.eligible, vec![true, false, false, true]);
        assert_eq!(elig.import_slot_map.get(&1), Some(&4));
        assert_eq!(elig.import_bounce_slots.len(), 1);
        assert_eq!(elig.import_bounce_slots[0].0, 4);
        assert_eq!(elig.import_bounce_slots[0].1, 1);

        // With `holds_jit = true`: f0 (which has `call.dyn`) also becomes ineligible, while f3
        // (direct `call.sym` to sync host import, no `call.dyn`) stays eligible!
        let elig_jit = compute_linked_pic_eligibility(
            &[(&lib, 0, &call_targets)],
            &import_sigs,
            4,
            true,
            false,
        );
        assert_eq!(elig_jit.eligible, vec![false, false, false, true]);

        // Verify batched bounce-shim bundle for the synthetic import slot validates cleanly.
        let (_, dom_slot, ref ft) = elig.import_bounce_slots[0];
        let shims = crate::emit_named_trampoline_bundle(
            &[(
                4,
                PIC_IMPORT_BOUNCE_BASE | dom_slot,
                &ft.params,
                &ft.results,
            )],
            false,
        )
        .expect("emit shims");
        wasmparser::Validator::new()
            .validate_all(&shims)
            .expect("shim bundle validates");
    }

    #[test]
    fn pic_parks_flag_admits_may_park_callers_and_sync_call_import_does_not_poison() {
        // f0: calls f1 (a may_park non-builtin interface CapCall leaf) and f2 (a sync CallImport leaf).
        // f1: executes CapCall to non-builtin iface 0x1000_0000 (may_park = true, local_bad = false).
        // f2: executes CallImport 0 (not in non_bounceable_imports -> bounceable leaf, !may_park).
        // f3: calls f2 only (eligible even when parks = false!).
        let src = r#"
memory 18
type 0 func (i32) -> (i32)
import 0 func "sync_host" 0
func (i32) -> (i32) {
block 0 (vx: i32) {
  va = call 1 (vx)
  vb = call 2 (va)
  return vb
}
}
func (i32) -> (i32) {
block 0 (vx: i32) {
  vh = i32.const 1
  vr = call.cap 268435456 0 (i32) -> (i32) vh (vx)
  return vr
}
}
func (i32) -> (i32) {
block 0 (vx: i32) {
  vr = call.import 0 (vx)
  return vr
}
}
func (i32) -> (i32) {
block 0 (vx: i32) {
  vr = call 2 (vx)
  return vr
}
}
"#;
        let lib =
            compile_library_wasm(&parse_and_verify(src), false, 12, &["posix_fork"]).expect("pic");
        wasmparser::Validator::new()
            .validate_all(&lib.wasm)
            .expect("pic wasm validates");
        // f0 and f3 emit; f1 (CapCall) and f2 (CallImport) are bounceable leaves.
        assert_eq!(lib.emitted, vec![true, false, false, true]);
        assert_eq!(lib.summary.local_bad, vec![false, false, false, false]);
        assert_eq!(lib.summary.may_park, vec![false, true, false, false]);
        assert_eq!(lib.summary.bounceable_leaf, vec![false, true, true, false]);

        let import_sigs = HashMap::new();
        // parks = false: f1 is bad (may_park) -> f0 is ineligible; f3 (calls sync f2 only) stays eligible!
        let elig_no_park =
            compute_linked_pic_eligibility(&[(&lib, 0, &[])], &import_sigs, 4, false, false);
        assert_eq!(elig_no_park.eligible, vec![false, false, false, true]);
        assert_eq!(elig_no_park.func_bounce_slots, vec![2]);

        // parks = true: f1 is bounceable under JSPI -> both f0 and f3 are eligible, and both f1 & f2 get bounce shims!
        let elig_park =
            compute_linked_pic_eligibility(&[(&lib, 0, &[])], &import_sigs, 4, false, true);
        assert_eq!(elig_park.eligible, vec![true, false, false, true]);
        assert_eq!(elig_park.func_bounce_slots, vec![1, 2]);
    }

    #[test]
    fn pic_meta_codec_round_trips_and_rejects_corrupt_input() {
        let src = r#"
memory 18
type 0 func (i32) -> (i32)
import 0 func "sync_host" 0
func (i32) -> (i32) {
block 0 (vx: i32) {
  va = call 1 (vx)
  return va
}
}
func (i32) -> (i32) {
block 0 (vx: i32) {
  vr = call.import 0 (vx)
  return vr
}
}
"#;
        let lib =
            compile_library_wasm(&parse_and_verify(src), false, 12, &["posix_fork"]).expect("pic");
        let meta = lib.encode_meta();
        let restored = PicWasmLib::decode_meta(&meta, lib.wasm.clone()).expect("decode_meta");
        assert_eq!(restored.wasm, lib.wasm);
        assert_eq!(restored.emitted, lib.emitted);
        assert_eq!(restored.layout.data_syms, lib.layout.data_syms);
        assert_eq!(restored.layout.ref_syms, lib.layout.ref_syms);
        assert_eq!(restored.layout.call_syms, lib.layout.call_syms);
        assert_eq!(restored.layout.num_imports, lib.layout.num_imports);
        assert_eq!(restored.layout.uses_data_top, lib.layout.uses_data_top);
        assert_eq!(restored.summary.local_bad, lib.summary.local_bad);
        assert_eq!(restored.summary.may_park, lib.summary.may_park);
        assert_eq!(restored.summary.resumes_fiber, lib.summary.resumes_fiber);
        assert_eq!(restored.summary.indirect_sigs, lib.summary.indirect_sigs);
        assert_eq!(restored.summary.direct_callees, lib.summary.direct_callees);
        assert_eq!(restored.summary.sym_callees, lib.summary.sym_callees);
        assert_eq!(restored.summary.func_sigs, lib.summary.func_sigs);
        assert_eq!(
            restored.summary.bounceable_leaf,
            lib.summary.bounceable_leaf
        );
        assert_eq!(restored.summary.tierup_sig_ok, lib.summary.tierup_sig_ok);
        // Truncated or bad-magic input fails closed.
        assert!(PicWasmLib::decode_meta(&meta[..meta.len() - 1], Vec::new()).is_none());
        let mut bad = meta.clone();
        bad[0] ^= 0xff;
        assert!(PicWasmLib::decode_meta(&bad, Vec::new()).is_none());
    }
}
