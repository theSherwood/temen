#![forbid(unsafe_code)]
#![cfg_attr(not(test), no_std)]
//! `temen-opt` — the generic temen-IR AOT optimizer (see `OPT.md`, `DESIGN.md` §20a/§20c).
//!
//! A pure, closed-module `Module -> Module` transform: it rewrites verified IR into faster/smaller
//! verified IR, and its output is **re-verified** (`temen_verify::verify_module`) before it runs, so a
//! bug here is a clean verify error, never an escape (untrusted-for-escape posture, §20a). This crate
//! is also the home of the shared **constant-fold machinery** ([`Known`] + the `fold_*` helpers),
//! which the specializer in `temen-peval` (the first Futamura projection) reuses — `temen-peval` depends
//! on this crate and re-exports [`optimize_module`] for backward compatibility.
//!
//! The optimizer is a closed-module, semantics-preserving pass that proves the
//! `rewrite → re-verify → run` loop end to end. It iterates the following to a fixpoint:
//!
//! 1. **Constant folding.** A pure, single-result integer op whose operands are all known
//!    constants is replaced *in place* with the equivalent `const`. Because the
//!    replacement has the same result arity (1), block-local value indices are untouched,
//!    so every downstream operand stays valid with zero renumbering. Folding matches the
//!    reference interpreter's arithmetic **exactly** (`bin32`/`bin64`/`cmp*`/`intun*`/
//!    conversions), and an op that *would trap* (div/rem by zero, signed `INT_MIN/-1`) is
//!    deliberately **left alone** so the residual traps identically.
//! 2. **Branch resolution.** A `br_if`/`br_table` whose selector folded to a constant is
//!    rewritten to an unconditional `br` to the taken edge — using the interpreter's own
//!    selection rule (`cond != 0`; `targets[idx as u32] else default`).
//! 3. **Dead-block elimination.** After branch resolution, blocks unreachable from the
//!    entry are dropped and the remaining blocks renumbered (terminator targets remapped).
//! 4. **Dead-value elimination (Stage 0.x).** Within each block, an instruction that is
//!    pure *and* cannot trap *and* has no side effect (see [`is_removable_if_dead`]) is
//!    removed when none of its results are used by a live instruction or the terminator.
//!    This is the transform that makes folding *pay off* — once a `br_if` resolves, the
//!    code that computed its condition becomes dead and disappears. Removing an instruction
//!    shifts every later block-local value index, so this is the one transform that
//!    **renumbers values**: it relies on the exhaustive operand remapper ([`map_operands`]
//!    / [`map_term_operands`]) to rewrite every surviving operand. Conservatism is by
//!    design — anything that can fault (loads, atomics, trapping conversions) or has an
//!    effect (stores, calls, fences, fiber/thread ops) is *kept* even if its result is
//!    unused, so trap and effect behavior is identical to the source.
//! 5. **Block merging.** A block reached by exactly one edge — an unconditional `br` from its
//!    sole predecessor — is fused into that predecessor (its parameters bind to the branch
//!    arguments). This collapses the `br`-chains the specializer emits into straight-line code.
//! 6. **Dead block-parameter elimination.** A block parameter never referenced in its block is
//!    dropped, along with the matching argument in every predecessor edge — a cross-edge
//!    transform, paired with merging so residuals don't carry threaded-through dead state.
//! 7. **Copy propagation + algebraic identities.** Within a block, a value that is a *copy* of an
//!    earlier value — a constant-condition `select`, or an identity (`x+0`/`x-0`/`x*1`/`x<<0`,
//!    `x|0`/`x&-1`/`x^0`, `x&x`/`x|x`) — has its uses rewritten to that earlier value, so the copy
//!    becomes dead for step 4. Absorbing / self-cancelling forms that yield a *constant* even with
//!    one operand unknown (`x*0`/`x&0` → 0, `x|-1` → -1, `x-x`/`x^x` → 0, `x%1` → 0) fold in step 1.
//!
//! **Untrusted for escape (§2a / §20a posture).** Like the LLVM on-ramp, this pass is
//! *not* in the escape-TCB: its output is meant to be re-verified with
//! `temen_verify::verify_module` before it runs, so a bug here is a clean verify error, never
//! an escape. The differential harness (`tests/optimize.rs`) is the correctness spec:
//! `optimized(args) == original(args)` on the reference interpreter, for results *and*
//! traps — including a randomized fuzz over dead-heavy arithmetic DAGs that stresses the
//! renumbering/remapper.
//!
//! **Float and v128 (SIMD) constant folding** are done — `f32`/`f64` arithmetic / compares / FMA /
//! conversions / casts, and **every** SIMD lane op folds bit-for-bit the interpreter: the common ones
//! (splat, extract/replace, lane int+float arithmetic / compares / shifts, bitwise, shuffle, swizzle)
//! and the exotic ones (saturating add/sub, widen/narrow, lane convert, dot, pairwise, pmin/pmax,
//! avgr, popcnt, any/all-true, bitmask, q15). Float lanes reuse the scalar folds, so NaN/rounding
//! fidelity carries over. The specialization layers that build on this fold machinery (cross-function
//! `call` inlining, narrow renameable cells, value-stack renaming) live in `temen-peval`.
//!
//! **`no_std` + `alloc`.** This crate compiles `no_std` (gated on `not(test)`; its own test harness
//! gets `std`) so it can itself be translated to temen-IR through the Rust on-ramp and run *inside* temen
//! (DESIGN.md §20c). The transform is a pure `Module -> Module` — no I/O, threads, or time — so
//! `core + alloc` suffices; the `std`-only float methods (`sqrt`/`ceil`/`floor`/`trunc`/round-ties-even
//! /`fma`) route through the `libm` crate, which is bit-identical for these correctly-rounded ops.

extern crate alloc;
use alloc::collections::BTreeMap;
use alloc::vec; // the `vec!` macro
use alloc::vec::Vec;

use temen_ir::{
    BinOp, Block, CastOp, CmpOp, ConvOp, FBinOp, FCmpOp, FToI, FUnOp, FloatTy, Func, IToF, Inst,
    IntTy, IntUnOp, LoadOp, Module, StoreOp, Terminator, VBinOp, VBitBinOp, VCvtOp, VFCmpOp,
    VFloatBinOp, VFloatUnOp, VICmpOp, VIntBinOp, VIntUnOp, VNarrowOp, VPMinMaxOp, VReduceOp,
    VSatBinOp, VShape, VShiftOp, VTernaryOp, VUnOp, VWidenOp, ValIdx,
};

/// The CFG utilities live in temen-ir, beside the passes that need dominators there (#2454).
pub use temen_ir::cfg;

/// `m` in block-local form (#2454), its constants unfolded from the ops that carry them (#2585): the
/// form every pass here reads. Each reasons one block at a time, renumbers a block's values or
/// reshapes the CFG without the blocks that would capture them, and sees a constant operand as the
/// constant it is. Borrowed when `m` already is (no block captures, every parent the entry, no
/// immediate). Debug info follows the values.
pub fn block_local(m: &Module) -> alloc::borrow::Cow<'_, Module> {
    let fn_results: Vec<usize> = m.funcs.iter().map(|f| f.results.len()).collect();
    let local = |f: &Func| {
        f.blocks.iter().all(|b| {
            b.parent == 0
                && !f
                    .insts_of(b)
                    .iter()
                    .any(|i| matches!(i, Inst::IntBinImm { .. } | Inst::IntCmpImm { .. }))
        }) && !f.has_cross_block_uses(&fn_results, &m.imports, &m.types)
    };
    if m.funcs.iter().all(local) {
        return alloc::borrow::Cow::Borrowed(m);
    }
    let mut out = m.clone();
    let out_results: Vec<usize> = out.funcs.iter().map(|f| f.results.len()).collect();
    for i in 0..out.funcs.len() {
        let f = &out.funcs[i];
        let needs_loc = f.has_cross_block_uses(&out_results, &out.imports, &out.types);
        let types = if needs_loc {
            temen_verify::func_value_types(f, &out.funcs, &out.imports, &out.types)
        } else {
            Vec::new()
        };
        let moves = out.funcs[i].localize(&types, &out_results, &out.imports, &out.types);
        if let Some(di) = &mut out.debug_info {
            moves.remap_debug(di, i as u32);
        }
    }
    out.unfold_immediates();
    alloc::borrow::Cow::Owned(out)
}

/// Semantic equality on pure instructions whose operands have been canonicalized: compares
/// `Shuffle` by lane mask bytes and `DataSym`/`RefSym` by symbol name bytes rather than raw
/// pool indices.
pub(crate) fn pure_inst_eq(pools: temen_ir::FuncPools<'_>, a: &Inst, b: &Inst) -> bool {
    match (*a, *b) {
        (
            Inst::Shuffle {
                lanes: l1,
                a: a1,
                b: b1,
            },
            Inst::Shuffle {
                lanes: l2,
                a: a2,
                b: b2,
            },
        ) => a1 == a2 && b1 == b2 && pools.shuffle(l1) == pools.shuffle(l2),
        (
            Inst::DataSym {
                name: n1,
                addend: a1,
                tls: t1,
            },
            Inst::DataSym {
                name: n2,
                addend: a2,
                tls: t2,
            },
        ) => a1 == a2 && t1 == t2 && pools.sym(n1) == pools.sym(n2),
        (Inst::RefSym { name: n1 }, Inst::RefSym { name: n2 }) => pools.sym(n1) == pools.sym(n2),
        (
            Inst::WideMul {
                signed: s1,
                a: a1,
                b: b1,
            },
            Inst::WideMul {
                signed: s2,
                a: a2,
                b: b2,
            },
        ) => s1 == s2 && ((a1 == a2 && b1 == b2) || (a1 == b2 && b1 == a2)),
        (
            Inst::WideAddSub {
                sub: false,
                a_lo: al1,
                a_hi: ah1,
                b_lo: bl1,
                b_hi: bh1,
            },
            Inst::WideAddSub {
                sub: false,
                a_lo: al2,
                a_hi: ah2,
                b_lo: bl2,
                b_hi: bh2,
            },
        ) => {
            (al1 == al2 && ah1 == ah2 && bl1 == bl2 && bh1 == bh2)
                || (al1 == bl2 && ah1 == bh2 && bl1 == al2 && bh1 == ah2)
        }
        _ => a == b,
    }
}

pub(crate) fn shift_func_to_local(
    f: &mut Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) {
    f.shift_blocks_to_local(fn_results, imports, types);
}

pub(crate) fn shift_func_to_flat(
    f: &mut Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) {
    f.shift_blocks_to_flat(fn_results, imports, types);
}
pub mod gvn;
pub mod instrument;
pub mod interproc;
pub mod licm;
pub mod load_elim;
pub mod reassociate;
pub mod sccp;
pub mod ssa;
mod thread;
pub mod vn;

/// A value known to be a constant at optimization time. Tracks scalar integers/floats and `v128`.
/// Floats and `v128` are held as **raw bits/bytes** so equality/hashing are exact and NaN-safe
/// (needed for the specializer's memo key) and folds preserve NaN payloads. Shared with the
/// [`specialize`] engine.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Known {
    I32(i32),
    I64(i64),
    F32(u32),
    F64(u64),
    V128([u8; 16]),
}

impl Known {
    /// The constant an immediate operand ([`Inst::IntBinImm`]) of type `ty` stands for.
    pub fn of_imm(ty: IntTy, imm: i64) -> Known {
        match ty {
            IntTy::I32 => Known::I32(imm as i32),
            IntTy::I64 => Known::I64(imm),
        }
    }

    /// The `const` instruction that materializes this value (the in-place fold result).
    pub fn to_const_inst(self) -> Inst {
        match self {
            Known::I32(v) => Inst::ConstI32(v),
            Known::I64(v) => Inst::ConstI64(v),
            Known::F32(b) => Inst::ConstF32(b),
            Known::F64(b) => Inst::ConstF64(b),
            Known::V128(b) => Inst::ConstV128(b),
        }
    }
    /// The raw `v128` bytes, if this is one.
    pub fn as_v128(self) -> Option<[u8; 16]> {
        match self {
            Known::V128(b) => Some(b),
            _ => None,
        }
    }
    /// A scalar's low lane bits — the value a `splat`/`replace_lane` writes into a lane.
    pub fn lane_bits(self) -> u64 {
        match self {
            Known::I32(v) => v as u32 as u64,
            Known::I64(v) => v as u64,
            Known::F32(b) => b as u64,
            Known::F64(b) => b,
            Known::V128(_) => 0, // not a scalar; unreachable on a verified module
        }
    }
    pub fn as_i32(self) -> Option<i32> {
        match self {
            Known::I32(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_i64(self) -> Option<i64> {
        match self {
            Known::I64(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_f32(self) -> Option<f32> {
        match self {
            Known::F32(b) => Some(f32::from_bits(b)),
            _ => None,
        }
    }
    pub fn as_f64(self) -> Option<f64> {
        match self {
            Known::F64(b) => Some(f64::from_bits(b)),
            _ => None,
        }
    }
}

/// Which optional passes the optimizer runs. Every field defaults to **on** ([`OptConfig::all`], the
/// pipeline [`optimize_module`] uses); turning one off is what lets the benchmark harness attribute a
/// size/speed delta to a single pass (leave-one-out ablation — see `OPT.md` Phase 2(d) / Phase 5).
///
/// Only the *global/analysis* passes are togglable. The intra-block canonicalization the fixpoint
/// always runs — constant folding, branch resolution, copy propagation, dead-value elimination, block
/// merging, dead-block/param pruning — is the shared substrate every other pass leans on to pay off
/// (e.g. GVN only helps once the duplicate it exposes is DCE'd), so it stays on unconditionally; that
/// is also the honest "no optimization" baseline against which the toggled passes are measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptConfig {
    /// Sparse conditional constant propagation (`temen_opt::sccp`).
    pub sccp: bool,
    /// Constant reassociation of `(x OP c1) OP c2` chains (`temen_opt::reassociate`).
    pub reassociate: bool,
    /// Global value numbering / cross-block redundancy elimination (`temen_opt::gvn`).
    pub gvn: bool,
    /// Loop-invariant code motion (`temen_opt::licm`).
    pub licm: bool,
    /// Intra-block common-subexpression elimination (`local_cse`).
    pub local_cse: bool,
    /// Jump threading through empty conditional forwarders (`jump_thread`).
    pub jump_thread: bool,
    /// Constant-funcref devirtualization (`temen_opt::interproc::devirtualize`) — module-level, runs
    /// before inlining (a devirtualized call becomes an inlining candidate).
    pub devirt: bool,
    /// Interprocedural constant propagation (`temen_opt::interproc::const_prop`) — module-level;
    /// substitutes a parameter that is the same constant at every direct call site into the callee.
    pub const_prop: bool,
    /// Budgeted direct-call inlining (`temen_opt::interproc::inline_calls`) — module-level, runs once
    /// before the per-function passes.
    pub inline: bool,
    /// Dead-function elimination (`temen_opt::interproc::dead_func_elim`) — module-level, runs once
    /// after the per-function passes.
    pub dfe: bool,
    /// Memory forwarding (`mem_forward`): intra-block redundant-load elimination + store-to-load
    /// forwarding (OPT.md Phase 4).
    pub mem: bool,
    /// Cross-block redundant-load elimination (`temen_opt::load_elim`) — module-level, runs with the
    /// other whole-function passes before `optimize_func` (OPT.md Phase 4).
    pub load_elim: bool,
    /// Fold float and vector ops: scalar float arithmetic, comparisons and conversions, and SIMD
    /// lanes. Not a pass, so [`OptConfig::none`] keeps it on. [`optimize_linked`] turns it off: a
    /// link must come out the same from a host linker and an in-guest one, and a float fold can
    /// differ between them (a NaN's payload, or the libm ops an in-guest temen-opt cannot fold).
    pub floats: bool,
}

impl OptConfig {
    /// Everything on — the full pipeline (what [`optimize_module`] runs).
    pub const fn all() -> Self {
        OptConfig {
            sccp: true,
            reassociate: true,
            gvn: true,
            licm: true,
            local_cse: true,
            jump_thread: true,
            devirt: true,
            const_prop: true,
            inline: true,
            dfe: true,
            mem: true,
            load_elim: true,
            floats: true,
        }
    }
    /// Every optional pass off — only the always-on intra-block canonicalization runs. The ablation
    /// baseline.
    pub const fn none() -> Self {
        OptConfig {
            sccp: false,
            reassociate: false,
            gvn: false,
            licm: false,
            local_cse: false,
            jump_thread: false,
            devirt: false,
            const_prop: false,
            inline: false,
            dfe: false,
            mem: false,
            load_elim: false,
            floats: true,
        }
    }
}

impl Default for OptConfig {
    fn default() -> Self {
        OptConfig::all()
    }
}

/// Optimize every function in a module with the full pipeline. Memory/data/imports are carried
/// through unchanged. The per-function passes are order-preserving, but the module-level
/// dead-function elimination ([`interproc::dead_func_elim`], OPT.md Phase 3) may drop and **renumber**
/// functions — so every static funcidx reference and each **export**'s target are remapped with the
/// survivors (export *names* stay valid). `debug_info` is **dropped** because its `(func, block,
/// inst)` positions go stale once we fold instructions, drop blocks, and renumber functions (it is
/// strippable and untrusted for escape, §3a).
pub fn optimize_module(m: &Module) -> Module {
    optimize_module_with(m, &OptConfig::all())
}

/// Optimize every function in a module, running only the passes enabled in `cfg`. [`optimize_module`]
/// is this with [`OptConfig::all`]; the benchmark harness varies `cfg` to measure each pass.
pub fn optimize_module_with(m: &Module, cfg: &OptConfig) -> Module {
    let local = block_local(m);
    let m: &Module = &local;
    // Interprocedural pre-passes (OPT.md Phase 3), at module scope. Devirtualization turns a constant
    // `call.dyn` into a direct `call`; interprocedural constant propagation substitutes a
    // parameter that is the same constant at every call site into the callee (so the per-function passes
    // fold through it); inlining splices small callees into their callers so those passes fold through
    // the inlined bodies; and dead-function elimination at the end sweeps the now-uncalled leaves (its
    // indirect-dispatch gate having lifted once devirt ran). All preserve every function's signature, so
    // funcidxs and `fn_results` stay valid.
    let devirt = if cfg.devirt {
        interproc::devirtualize(m)
    } else {
        m.clone()
    };
    let cp = if cfg.const_prop {
        interproc::const_prop(&devirt)
    } else {
        devirt
    };
    // Re-devirtualize: a constant funcref that const_prop propagated into a dispatcher's parameter now
    // makes its `call.dyn` index constant, so devirt can resolve it to a direct call. Idempotent
    // when const_prop changed nothing, so it is a no-op with const_prop off.
    let cp = if cfg.devirt && cfg.const_prop {
        interproc::devirtualize(&cp)
    } else {
        cp
    };
    let inlined = if cfg.inline {
        interproc::inline_calls(&cp)
    } else {
        cp
    };
    let m = &inlined;
    let fn_results: Vec<usize> = m.funcs.iter().map(|f| f.results.len()).collect();
    let imports = &m.imports;
    let types = &m.types;
    let optimized = Module {
        data_ptrs: m.data_ptrs.clone(),
        data_funcrefs: m.data_funcrefs.clone(),
        data_funcref_slots: m.data_funcref_slots.clone(),
        tls: m.tls.clone(),
        funcs: m
            .funcs
            .iter()
            .map(|f| {
                // Global value numbering (OPT.md Phase 2) runs before the per-function cleanup: it
                // eliminates cross-block redundant pure computations (threading the dominating value
                // through block params), then `optimize_func` (SCCP + fixpoint) DCEs the dead
                // duplicates and drops any parameter left unused.
                let g = if cfg.gvn {
                    gvn::gvn(f, &m.funcs, imports, &m.types)
                } else {
                    f.clone()
                };
                // Loop-invariant code motion (OPT.md Phase 2): hoist pure, non-trapping invariants
                // out of loops; the fixpoint below DCEs the emptied-out originals.
                let g = if cfg.licm {
                    licm::licm(&g, &m.funcs, imports, &m.types)
                } else {
                    g
                };
                // Cross-block redundant-load elimination (OPT.md Phase 4): remove a load whose location
                // a dominating access already established with no write between, threading that value
                // in — the memory analogue of GVN. Runs after GVN so addresses are already congruent.
                let g = if cfg.load_elim {
                    load_elim::load_elim(&g, &m.funcs, imports, &m.types)
                } else {
                    g
                };
                optimize_func_with(&g, &fn_results, imports, types, cfg)
            })
            .collect(),
        memory: m.memory,
        data: m.data.clone(),
        imports: m.imports.clone(),
        exports: m.exports.clone(),
        data_exports: m.data_exports.clone(),
        impl_exports: m.impl_exports.clone(),
        types: m.types.clone(),
        debug_info: None,
    };
    // Dead-function elimination (OPT.md Phase 3) is the one module-level pass — it drops functions no
    // reachable code can call and renumbers the survivors, so it runs once over the assembled module
    // after the per-function passes (which are order-preserving and never change the call graph).
    let mut out = if cfg.dfe {
        interproc::dead_func_elim(&optimized)
    } else {
        optimized
    };
    // The passes read block-local form; what they hand back is in dominance form (#2454), its integer
    // ops' constants as immediates (#2585).
    out.raise();
    out.fold_immediates();
    out
}

/// Optimize a single function with the full pipeline (see [`optimize_func_with`]).
pub fn optimize_func(
    f: &Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) -> Func {
    optimize_func_with(f, fn_results, imports, types, &OptConfig::all())
}

/// Optimize a single function to a fixpoint, running only the passes enabled in `cfg`: fold + resolve
/// branches, prune dead blocks, merge straight-line chains, drop dead block parameters, and drop dead
/// values — repeating until nothing changes. Every pass only simplifies, so this terminates; the cap
/// guards pathologies.
pub fn optimize_func_with(
    f: &Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
    cfg: &OptConfig,
) -> Func {
    // SCCP (OPT.md Phase 2) runs first: it propagates constants *globally* — through block
    // parameters and around loops, with conditional reachability — folding what the per-block passes
    // below cannot see. It materializes constants and resolves constant branches; the fixpoint then
    // prunes the newly-unreachable blocks, DCEs the dead selector code, merges, and re-folds.
    let f = if cfg.sccp {
        sccp::sccp(f, fn_results, imports, types, cfg.floats)
    } else {
        f.clone()
    };
    // Constant reassociation (OPT.md Phase 2): fold `(x OP c1) OP c2` chains so the fixpoint below
    // then folds the combined constants and DCEs the dead inner ops.
    let mut f = if cfg.reassociate {
        reassociate::reassociate(&f, fn_results, imports, types)
    } else {
        f
    };
    shift_func_to_local(&mut f, fn_results, imports, types);
    fold_func(&mut f, fn_results, imports, types, cfg.floats);
    for _ in 0..1000 {
        let mut changed = false;
        changed |= prune_unreachable(&mut f);
        changed |= merge_blocks(&mut f, fn_results, imports, types);
        changed |= drop_dead_params(&mut f, fn_results, imports, types);
        // Copy propagation + identity forwarding: rewrite uses of a value that is a copy of an
        // earlier one (a constant-condition `select`, or an algebraic identity like `x+0`/`x*1`)
        // to that earlier value, so the copy instruction becomes dead for the DCE pass below.
        changed |= copy_propagate_func(&mut f, fn_results, imports, types);
        // Common-subexpression elimination: dedup redundant *pure* computations within a block, so
        // the duplicates become dead for the DCE below.
        if cfg.local_cse {
            changed |= local_cse_func(&mut f, fn_results, imports, types);
        }
        // Memory forwarding (OPT.md Phase 4): within a block, drop a load made redundant by an earlier
        // identical load or a matching store (store-to-load forwarding), forwarding its result. Runs
        // after CSE so recomputed addresses share one value (making the address keys match).
        if cfg.mem {
            changed |= mem_forward_func(&mut f, fn_results, imports, types);
        }
        changed |= dce_func(&mut f, fn_results, imports, types);
        // Re-fold: merging brings a constant's definition into the same block as its use, and
        // dropping params can expose new constants — both newly foldable here.
        changed |= fold_func(&mut f, fn_results, imports, types, cfg.floats);
        // Jump threading: redirect an edge that reaches an empty conditional forwarder with a
        // constant selector straight to the resolved target (correlated branches). The next
        // iteration's prune/merge cleans up any forwarder left with no predecessors.
        if cfg.jump_thread {
            changed |= jump_thread(&mut f, fn_results, imports, types);
        }
        if !changed {
            break;
        }
        f.compact();
    }
    f.compact();
    shift_func_to_flat(&mut f, fn_results, imports, types);
    f
}

/// Forward pass over every block: replace foldable instructions with constants in place (expanding
/// a foldable 2-result pure op like `WideMul`/`WideAddSub` into two `ConstI64`s, which preserves
/// every value index), then resolve terminators against the constants discovered.
fn fold_func(
    f: &mut Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
    floats: bool,
) -> bool {
    let mut changed = false;
    for bi in 0..f.blocks.len() {
        // `known[i]` is the constant value (if any) of block-local value index `i`. Seed with the
        // block params (always unknown), then extend by each instruction's result arity in order.
        let mut known: Vec<Option<Known>> = vec![None; f.blocks[bi].params.len()];
        let span = f.blocks[bi].insts;
        let mut rebuilt: Option<Vec<Inst>> = None;

        for ii in span.range() {
            let inst = f.insts[ii];
            let rc = inst.result_count(fn_results, imports, types);
            if rc == 1 {
                let out_inst = if let Some(k) = try_fold(&inst, &f.shuffles, &known, floats) {
                    let ni = k.to_const_inst();
                    if ni != inst {
                        changed = true;
                    }
                    known.push(Some(k));
                    ni
                } else {
                    known.push(const_value(&inst));
                    inst
                };
                if let Some(ref mut v) = rebuilt {
                    v.push(out_inst);
                } else if out_inst != inst {
                    f.insts[ii] = out_inst;
                }
            } else if rc == 2 {
                if let Some([k0, k1]) = try_fold_wide(&inst, &known) {
                    let v =
                        rebuilt.get_or_insert_with(|| f.insts[span.start as usize..ii].to_vec());
                    v.push(k0.to_const_inst());
                    v.push(k1.to_const_inst());
                    known.push(Some(k0));
                    known.push(Some(k1));
                    changed = true;
                } else {
                    if let Some(ref mut v) = rebuilt {
                        v.push(inst);
                    }
                    known.push(None);
                    known.push(None);
                }
            } else {
                if let Some(ref mut v) = rebuilt {
                    v.push(inst);
                }
                for _ in 0..rc {
                    known.push(None);
                }
            }
        }
        if let Some(new_insts) = rebuilt {
            f.blocks[bi].insts = f.push_insts(&new_insts);
        }

        let old_term = f.blocks[bi].term;
        let new_term = resolve_term(f, &old_term, &known);
        if new_term != old_term {
            f.blocks[bi].term = new_term;
            changed = true;
        }
    }
    changed
}

/// Try to constant-fold a pure 2-result wide-arithmetic instruction (`WideMul` / `WideAddSub`)
/// using the exact semantics of `temen-interp::eval_wide` (#3543).
pub(crate) fn try_fold_wide(inst: &Inst, known: &[Option<Known>]) -> Option<[Known; 2]> {
    match *inst {
        Inst::WideMul { signed, a, b } => {
            let av = get(known, a)?.as_i64()?;
            let bv = get(known, b)?.as_i64()?;
            let (lo, hi) = if signed {
                let p = i128::from(av) * i128::from(bv);
                (p as i64, (p >> 64) as i64)
            } else {
                let p = u128::from(av as u64) * u128::from(bv as u64);
                (p as i64, (p >> 64) as i64)
            };
            Some([Known::I64(lo), Known::I64(hi)])
        }
        Inst::WideAddSub {
            sub,
            a_lo,
            a_hi,
            b_lo,
            b_hi,
        } => {
            let al = get(known, a_lo)?.as_i64()? as u64;
            let ah = get(known, a_hi)?.as_i64()? as u64;
            let bl = get(known, b_lo)?.as_i64()? as u64;
            let bh = get(known, b_hi)?.as_i64()? as u64;
            let av = (u128::from(ah) << 64) | u128::from(al);
            let bv = (u128::from(bh) << 64) | u128::from(bl);
            let r = if sub {
                av.wrapping_sub(bv)
            } else {
                av.wrapping_add(bv)
            };
            Some([Known::I64(r as i64), Known::I64((r >> 64) as i64)])
        }
        _ => None,
    }
}

/// The constant an instruction *is*, if it is a literal `const` (after folding, every folded
/// op has become one of these). Other instructions carry no statically-known value.
pub(crate) fn const_value(inst: &Inst) -> Option<Known> {
    match *inst {
        Inst::ConstI32(v) => Some(Known::I32(v)),
        Inst::ConstI64(v) => Some(Known::I64(v)),
        Inst::ConstF32(b) => Some(Known::F32(b)),
        Inst::ConstF64(b) => Some(Known::F64(b)),
        Inst::ConstV128(b) => Some(Known::V128(b)),
        _ => None,
    }
}

/// Read a block-local value as a known constant, if it is one.
pub(crate) fn get(known: &[Option<Known>], idx: ValIdx) -> Option<Known> {
    known.get(idx as usize).copied().flatten()
}

/// Try to fold a pure, single-result integer instruction to a constant. Returns `None` when
/// an operand is not known, the op is not foldable, or folding it would trap (div/rem by
/// zero or signed overflow) — in which case the original instruction is kept so the residual
/// traps identically to the source. Without `floats` ([`OptConfig::floats`]) only the integer
/// ops and `select`, which evaluates nothing, fold.
pub(crate) fn try_fold(
    inst: &Inst,
    shuffles: &[[u8; 16]],
    known: &[Option<Known>],
    floats: bool,
) -> Option<Known> {
    let integer = matches!(
        inst,
        Inst::IntBin { .. }
            | Inst::IntCmp { .. }
            | Inst::IntUn { .. }
            | Inst::Convert { .. }
            | Inst::Select { .. }
    );
    if !floats && !integer {
        return None;
    }
    match *inst {
        Inst::IntBin { ty, op, a, b } => {
            // Both operands known: the exact arithmetic fold.
            if let (Some(x), Some(y)) = (get(known, a), get(known, b)) {
                if let Some(k) = fold_int_bin(ty, op, x, y) {
                    return Some(k);
                }
            }
            // Absorbing-element / self-cancelling identities that yield a *constant* with only one
            // operand known (or `a == b`): `x*0`/`x&0` → 0, `x|-1` → -1, `x-x`/`x^x` → 0, `x%1` → 0.
            fold_absorbing(ty, op, a, b, known)
        }
        Inst::IntCmp { ty, op, a, b } => {
            // Self-comparison folds without knowing the value: `x == x`/`x <= x`/`x >= x` are 1,
            // `x != x`/`x < x`/`x > x` are 0. Integer only — this is unsound for floats (NaN), but
            // float compares are `FCmp`, never here. (The other self-ops — `x-x`, `x^x`, `x&x`,
            // `x|x` — are handled by `fold_absorbing` / `forward_to_operand`.)
            if a == b {
                let is_true = matches!(
                    op,
                    CmpOp::Eq | CmpOp::LeS | CmpOp::LeU | CmpOp::GeS | CmpOp::GeU
                );
                return Some(Known::I32(is_true as i32));
            }
            fold_int_cmp(ty, op, get(known, a)?, get(known, b)?)
        }
        Inst::IntUn { ty, op, a } => fold_int_un(ty, op, get(known, a)?),
        Inst::Convert { op, a } => match op {
            ConvOp::ExtendI32S => Some(Known::I64(get(known, a)?.as_i32()? as i64)),
            ConvOp::ExtendI32U => Some(Known::I64(get(known, a)?.as_i32()? as u32 as i64)),
            ConvOp::WrapI64 => Some(Known::I32(get(known, a)?.as_i64()? as i32)),
        },
        // `select` with a constant condition folds only when the chosen operand is *itself*
        // a known constant (Stage 0 has no copy/forward op to splice a non-constant through).
        Inst::Select { cond, a, b } => {
            let chosen = if get(known, cond)?.as_i32()? != 0 {
                a
            } else {
                b
            };
            get(known, chosen)
        }
        // Scalar float folds — bit-for-bit the interpreter's `fbin*`/`fun*`/`fcmp*`/`fto_i`/
        // `i_to_f`/`cast`. `FToITrap` folds only when in range (else it is kept so it still traps).
        Inst::FBin { ty, op, a, b } => fold_fbin(ty, op, get(known, a)?, get(known, b)?),
        Inst::FUn { ty, op, a } => fold_fun(ty, op, get(known, a)?),
        Inst::FCmp { ty, op, a, b } => fold_fcmp(ty, op, get(known, a)?, get(known, b)?),
        Inst::Fma { ty, a, b, c } => fold_fma(ty, get(known, a)?, get(known, b)?, get(known, c)?),
        Inst::FToISat { op, a } => fold_ftoi_sat(op, get(known, a)?),
        Inst::FToITrap { op, a } => fold_ftoi_trap(op, get(known, a)?),
        Inst::IToFConv { op, a } => fold_itof(op, get(known, a)?),
        Inst::Cast { op, a } => fold_cast(op, get(known, a)?),
        // v128 (SIMD) lane folds.
        _ => fold_simd(inst, shuffles, |i| get(known, i)),
    }
}

// ----- scalar float constant folding (mirrors `temen-interp`'s scalar helpers exactly) -----
//
// Floats flow through as raw bits and the math is done in `f32`/`f64`, so NaN payloads and the
// wasm-specific min/max/nearest rules are preserved. The differential harness (interp vs residual,
// on both backends, with NaN/±0/±inf/tie inputs) is the spec.

/// Evaluate a `libm`-only float fold. With the `libm-floats` feature the expression runs; without it
/// (the in-temen temen-IR build, which can't translate libm's inline-asm/i128) the op is never reached —
/// the fold dispatch returns `None` first ([`op_needs_libm`]) — so the arm is `unreachable!`.
macro_rules! libm_only {
    ($e:expr) => {{
        #[cfg(feature = "libm-floats")]
        {
            $e
        }
        #[cfg(not(feature = "libm-floats"))]
        {
            unreachable!("libm float fold reached without the `libm-floats` feature")
        }
    }};
}

/// The unary float ops that need `libm` (no `core` impl): `sqrt`/`ceil`/`floor`/`trunc`/round-ties-
/// even. `abs`/`neg` are pure `core`. The in-temen build (no `libm-floats`) leaves these unfolded.
fn fun_needs_libm(op: FUnOp) -> bool {
    matches!(
        op,
        FUnOp::Sqrt | FUnOp::Ceil | FUnOp::Floor | FUnOp::Trunc | FUnOp::Nearest
    )
}

/// `|a|` in pure `core` (clear the sign bit) — bit-identical to `libm::fabs`/`f*::abs`, so it folds in
/// every build (no libm).
fn fabs32(a: f32) -> f32 {
    f32::from_bits(a.to_bits() & 0x7fff_ffff)
}
fn fabs64(a: f64) -> f64 {
    f64::from_bits(a.to_bits() & 0x7fff_ffff_ffff_ffff)
}
/// `copysign(a, b)` in pure `core` (a's magnitude, b's sign) — bit-identical to `libm::copysign`.
fn fcopysign32(a: f32, b: f32) -> f32 {
    f32::from_bits((a.to_bits() & 0x7fff_ffff) | (b.to_bits() & 0x8000_0000))
}
fn fcopysign64(a: f64, b: f64) -> f64 {
    f64::from_bits((a.to_bits() & 0x7fff_ffff_ffff_ffff) | (b.to_bits() & 0x8000_0000_0000_0000))
}

fn fbin32(op: FBinOp, a: f32, b: f32) -> f32 {
    match op {
        FBinOp::Add => a + b,
        FBinOp::Sub => a - b,
        FBinOp::Mul => a * b,
        FBinOp::Div => a / b,
        FBinOp::Min => fmin32(a, b),
        FBinOp::Max => fmax32(a, b),
        FBinOp::Copysign => fcopysign32(a, b),
    }
}
fn fbin64(op: FBinOp, a: f64, b: f64) -> f64 {
    match op {
        FBinOp::Add => a + b,
        FBinOp::Sub => a - b,
        FBinOp::Mul => a * b,
        FBinOp::Div => a / b,
        FBinOp::Min => fmin64(a, b),
        FBinOp::Max => fmax64(a, b),
        FBinOp::Copysign => fcopysign64(a, b),
    }
}
fn fun32(op: FUnOp, a: f32) -> f32 {
    match op {
        // `abs`/`neg` are pure `core` and fold in every build. `sqrt`/`ceil`/`floor`/`trunc`/round-
        // ties-even are not in `core` (std-only) — folded via `libm` only with the `libm-floats`
        // feature; the in-temen build leaves them unfolded (the dispatch returns `None` first).
        FUnOp::Abs => fabs32(a),
        FUnOp::Neg => -a,
        FUnOp::Sqrt => libm_only!(libm::sqrtf(a)),
        FUnOp::Ceil => libm_only!(libm::ceilf(a)),
        FUnOp::Floor => libm_only!(libm::floorf(a)),
        FUnOp::Trunc => libm_only!(libm::truncf(a)),
        FUnOp::Nearest => libm_only!(libm::rintf(a)), // default FP env: round to nearest, ties to even
    }
}
fn fun64(op: FUnOp, a: f64) -> f64 {
    match op {
        FUnOp::Abs => fabs64(a),
        FUnOp::Neg => -a,
        FUnOp::Sqrt => libm_only!(libm::sqrt(a)),
        FUnOp::Ceil => libm_only!(libm::ceil(a)),
        FUnOp::Floor => libm_only!(libm::floor(a)),
        FUnOp::Trunc => libm_only!(libm::trunc(a)),
        FUnOp::Nearest => libm_only!(libm::rint(a)), // default FP env: round to nearest, ties to even
    }
}
// wasm min/max: NaN propagates; for ±0, min prefers -0 and max prefers +0.
fn fmin32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == b {
        if a.is_sign_negative() {
            a
        } else {
            b
        }
    } else if a < b {
        a
    } else {
        b
    }
}
fn fmax32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == b {
        if a.is_sign_negative() {
            b
        } else {
            a
        }
    } else if a > b {
        a
    } else {
        b
    }
}
fn fmin64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == b {
        if a.is_sign_negative() {
            a
        } else {
            b
        }
    } else if a < b {
        a
    } else {
        b
    }
}
fn fmax64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == b {
        if a.is_sign_negative() {
            b
        } else {
            a
        }
    } else if a > b {
        a
    } else {
        b
    }
}

/// Fold a binary float op; operands and result are `ty`.
pub fn fold_fbin(ty: FloatTy, op: FBinOp, a: Known, b: Known) -> Option<Known> {
    Some(match ty {
        FloatTy::F32 => Known::F32(fbin32(op, a.as_f32()?, b.as_f32()?).to_bits()),
        FloatTy::F64 => Known::F64(fbin64(op, a.as_f64()?, b.as_f64()?).to_bits()),
    })
}
/// Fold a unary float op; operand and result are `ty`.
pub fn fold_fun(ty: FloatTy, op: FUnOp, a: Known) -> Option<Known> {
    // The in-temen build (no `libm-floats`) can't fold the libm ops — pass them through unfolded.
    if !cfg!(feature = "libm-floats") && fun_needs_libm(op) {
        return None;
    }
    Some(match ty {
        FloatTy::F32 => Known::F32(fun32(op, a.as_f32()?).to_bits()),
        FloatTy::F64 => Known::F64(fun64(op, a.as_f64()?).to_bits()),
    })
}
/// Fold a float compare (result is `i32` 0/1).
pub fn fold_fcmp(ty: FloatTy, op: FCmpOp, a: Known, b: Known) -> Option<Known> {
    let r = match ty {
        FloatTy::F32 => {
            let (a, b) = (a.as_f32()?, b.as_f32()?);
            match op {
                FCmpOp::Eq => a == b,
                FCmpOp::Ne => a != b,
                FCmpOp::Lt => a < b,
                FCmpOp::Le => a <= b,
                FCmpOp::Gt => a > b,
                FCmpOp::Ge => a >= b,
            }
        }
        FloatTy::F64 => {
            let (a, b) = (a.as_f64()?, b.as_f64()?);
            match op {
                FCmpOp::Eq => a == b,
                FCmpOp::Ne => a != b,
                FCmpOp::Lt => a < b,
                FCmpOp::Le => a <= b,
                FCmpOp::Gt => a > b,
                FCmpOp::Ge => a >= b,
            }
        }
    };
    Some(Known::I32(r as i32))
}
/// Fold a fused multiply-add `a·b + c` (single rounding) with the interpreter's own function (#2519).
/// FMA needs `libm` (correctly-rounded software FMA → x86 inline-asm + i128), so it folds only with
/// the `libm-floats` feature; the in-temen build leaves `fma` unfolded (sound — it runs at runtime).
#[cfg(feature = "libm-floats")]
pub fn fold_fma(ty: FloatTy, a: Known, b: Known, c: Known) -> Option<Known> {
    Some(match ty {
        // `libm::fmaf`/`fma`, the correctly-rounded IEEE FMA the interpreters compute with, so a
        // folded result is bit-identical to the one the residual would compute.
        FloatTy::F32 => Known::F32(libm::fmaf(a.as_f32()?, b.as_f32()?, c.as_f32()?).to_bits()),
        FloatTy::F64 => Known::F64(libm::fma(a.as_f64()?, b.as_f64()?, c.as_f64()?).to_bits()),
    })
}
#[cfg(not(feature = "libm-floats"))]
pub fn fold_fma(_ty: FloatTy, _a: Known, _b: Known, _c: Known) -> Option<Known> {
    None // in-temen build: FMA needs libm (i128/inline-asm), so leave it unfolded
}
/// The `f64` value of a float operand, promoting `f32` exactly (matching the interpreter).
fn ftoi_input(op: FToI, a: Known) -> Option<f64> {
    Some(match op.parts().0 {
        FloatTy::F32 => a.as_f32()? as f64,
        FloatTy::F64 => a.as_f64()?,
    })
}
/// Fold a **saturating** float→int conversion (`trunc_sat`): NaN → 0, out-of-range saturates —
/// Rust's `as` cast matches wasm exactly, so it never fails.
pub fn fold_ftoi_sat(op: FToI, a: Known) -> Option<Known> {
    let f = ftoi_input(op, a)?;
    let (_, to, signed) = op.parts();
    Some(match (to, signed) {
        (IntTy::I32, true) => Known::I32(f as i32),
        (IntTy::I32, false) => Known::I32(f as u32 as i32),
        (IntTy::I64, true) => Known::I64(f as i64),
        (IntTy::I64, false) => Known::I64(f as u64 as i64),
    })
}
/// Fold a **trapping** float→int conversion (`trunc`) — but only when it would *not* trap (the
/// input is finite and truncates into range). On a NaN/out-of-range input, return `None` so the
/// op is kept and traps at runtime exactly as the source would. Bounds mirror `trunc_trap`.
pub fn fold_ftoi_trap(op: FToI, a: Known) -> Option<Known> {
    let f = ftoi_input(op, a)?;
    let (_, to, signed) = op.parts();
    if f.is_nan() {
        return None;
    }
    #[allow(clippy::manual_range_contains)]
    let in_range = match (to, signed) {
        (IntTy::I32, true) => f > -2_147_483_649.0 && f < 2_147_483_648.0,
        (IntTy::I32, false) => f > -1.0 && f < 4_294_967_296.0,
        (IntTy::I64, true) => f >= -9_223_372_036_854_775_808.0 && f < 9_223_372_036_854_775_808.0,
        (IntTy::I64, false) => f > -1.0 && f < 18_446_744_073_709_551_616.0,
    };
    if !in_range {
        return None;
    }
    fold_ftoi_sat(op, a)
}
/// Fold an int→float conversion, matching the interpreter's `i_to_f`.
pub fn fold_itof(op: IToF, a: Known) -> Option<Known> {
    Some(match op {
        IToF::I32F32S => Known::F32((a.as_i32()? as f32).to_bits()),
        IToF::I32F32U => Known::F32((a.as_i32()? as u32 as f32).to_bits()),
        IToF::I64F32S => Known::F32((a.as_i64()? as f32).to_bits()),
        IToF::I64F32U => Known::F32((a.as_i64()? as u64 as f32).to_bits()),
        IToF::I32F64S => Known::F64((a.as_i32()? as f64).to_bits()),
        IToF::I32F64U => Known::F64((a.as_i32()? as u32 as f64).to_bits()),
        IToF::I64F64S => Known::F64((a.as_i64()? as f64).to_bits()),
        IToF::I64F64U => Known::F64((a.as_i64()? as u64 as f64).to_bits()),
    })
}
/// Fold a `demote`/`promote`/`reinterpret` cast, matching the interpreter's `cast`.
pub fn fold_cast(op: CastOp, a: Known) -> Option<Known> {
    Some(match op {
        CastOp::Demote => Known::F32((a.as_f64()? as f32).to_bits()),
        CastOp::Promote => Known::F64((a.as_f32()? as f64).to_bits()),
        CastOp::ReinterpI32F32 => Known::F32(a.as_i32()? as u32),
        CastOp::ReinterpF32I32 => Known::I32(a.as_f32()?.to_bits() as i32),
        CastOp::ReinterpI64F64 => Known::F64(a.as_i64()? as u64),
        CastOp::ReinterpF64I64 => Known::I64(a.as_f64()?.to_bits() as i64),
    })
}

// ----- v128 (SIMD) constant folding (mirrors `temen-interp`'s `simd_*` lane helpers exactly) -----
//
// All ops work on raw `[u8; 16]` bytes; float lanes reuse the scalar `fbin*`/`fun*`/`fcmp*` helpers
// above, so the deliberate NaN/rounding fidelity carries over to vectors for free. The common ops
// fold; the exotic ones (saturating add/sub, widen/narrow, int↔float convert, dot, pairwise,
// pmin/pmax, avgr, popcnt, any/all-true, bitmask, q15) pass through to the residual unfolded.

/// Read lane `lane` (`bytes` wide) of a `v128` as a zero-extended `u64`.
fn lane_read(v: &[u8; 16], lane: usize, bytes: usize) -> u64 {
    let mut x = 0u64;
    for k in 0..bytes {
        x |= (v[lane * bytes + k] as u64) << (8 * k);
    }
    x
}

/// Write the low `bytes` of `x` into lane `lane`.
fn lane_write(v: &mut [u8; 16], lane: usize, bytes: usize, x: u64) {
    for k in 0..bytes {
        v[lane * bytes + k] = (x >> (8 * k)) as u8;
    }
}

/// Sign-extend the low `bytes` of a zero-extended lane value to a full `i64`.
fn lane_sext(x: u64, bytes: usize) -> i64 {
    let bits = bytes * 8;
    if bits >= 64 {
        x as i64
    } else {
        let shift = 64 - bits;
        ((x << shift) as i64) >> shift
    }
}

/// Fold a pure `v128` lane op whose operands are all known. `get(i)` returns operand `i`'s constant
/// (or `None`). Returns `None` for a non-foldable / dynamic / not-yet-supported op (which then
/// passes through to the residual unfolded).
pub fn fold_simd(
    inst: &Inst,
    shuffles: &[[u8; 16]],
    get: impl Fn(ValIdx) -> Option<Known>,
) -> Option<Known> {
    let v = |i: ValIdx| get(i)?.as_v128();
    Some(match *inst {
        Inst::ConstV128(b) => Known::V128(b),
        Inst::Splat { shape, a } => Known::V128(simd_splat(shape, get(a)?.lane_bits())),
        Inst::ExtractLane {
            shape,
            lane,
            signed,
            a,
        } => simd_extract(shape, lane, signed, v(a)?),
        Inst::ReplaceLane { shape, lane, a, b } => {
            Known::V128(simd_replace(shape, lane, v(a)?, get(b)?.lane_bits()))
        }
        Inst::VShift { shape, op, a, amt } => {
            Known::V128(simd_vshift(shape, op, v(a)?, get(amt)?.as_i32()? as u32))
        }
        Inst::Shuffle { lanes, a, b } => {
            Known::V128(simd_shuffle(&shuffles[lanes as usize], v(a)?, v(b)?))
        }
        Inst::VUn { op, a } => match op {
            VUnOp::Int(shape, op) => Known::V128(simd_vint_un(shape, op, v(a)?)),
            // SIMD `sqrt`/`ceil`/`floor`/`trunc`/nearest per lane need libm (like the scalar path);
            // fold only with `libm-floats`. `abs`/`neg` lanes are pure `core`, so they still fold.
            VUnOp::Float(shape, op)
                if cfg!(feature = "libm-floats") || !fun_needs_libm(vf_un(op)) =>
            {
                Known::V128(simd_vfloat_un(shape, op, v(a)?))
            }
            VUnOp::Float(..) => return None,
            VUnOp::Not => Known::V128(simd_vnot(v(a)?)),
            VUnOp::Widen(shape, op) => Known::V128(simd_widen(shape, op, v(a)?)),
            VUnOp::Convert(op) => Known::V128(simd_convert(op, v(a)?)),
            VUnOp::Popcnt => {
                let x = v(a)?;
                let mut o = [0u8; 16];
                for i in 0..16 {
                    o[i] = x[i].count_ones() as u8;
                }
                Known::V128(o)
            }
            VUnOp::ExtAddPairwise { shape, signed } => {
                Known::V128(simd_extadd_pairwise(shape, signed, v(a)?))
            }
        },
        Inst::VBin { op, a, b } => Known::V128(match op {
            VBinOp::Int(shape, op) => simd_vint_bin(shape, op, v(a)?, v(b)?),
            VBinOp::IntCmp(shape, op) => simd_vint_cmp(shape, op, v(a)?, v(b)?),
            VBinOp::Float(shape, op) => simd_vfloat_bin(shape, op, v(a)?, v(b)?),
            VBinOp::FloatCmp(shape, op) => simd_vfloat_cmp(shape, op, v(a)?, v(b)?),
            VBinOp::Bit(op) => simd_vbit_bin(op, v(a)?, v(b)?),
            VBinOp::Swizzle => simd_swizzle(v(a)?, v(b)?),
            VBinOp::Sat(shape, op) => simd_vsat_bin(shape, op, v(a)?, v(b)?),
            VBinOp::Narrow(shape, op) => simd_narrow(shape, op, v(a)?, v(b)?),
            VBinOp::PMinMax(shape, op) => simd_pminmax(shape, op, v(a)?, v(b)?),
            VBinOp::Avgr(shape) => simd_avgr(shape, v(a)?, v(b)?),
            VBinOp::Dot => simd_dot(v(a)?, v(b)?),
            VBinOp::DotI8 => simd_dot_i8(v(a)?, v(b)?),
            VBinOp::ExtMul(shape, op) => simd_extmul(shape, op, v(a)?, v(b)?),
            VBinOp::Q15MulrSat => simd_q15mulr(v(a)?, v(b)?),
        }),
        Inst::VTernary { op, a, b, c } => match op {
            VTernaryOp::Bitselect => Known::V128(simd_bitselect(v(a)?, v(b)?, v(c)?)),
            // SIMD FMA needs libm (i128/inline-asm); fold only with `libm-floats`.
            #[cfg(feature = "libm-floats")]
            VTernaryOp::Fma { shape, neg } => {
                Known::V128(simd_fma(shape, neg, v(a)?, v(b)?, v(c)?))
            }
            #[cfg(not(feature = "libm-floats"))]
            VTernaryOp::Fma { .. } => return None,
        },
        Inst::VReduce { op, a } => Known::I32(match op {
            VReduceOp::AnyTrue => v(a)?.iter().any(|&b| b != 0) as i32,
            VReduceOp::AllTrue(shape) => simd_all_true(shape, v(a)?),
            VReduceOp::Bitmask(shape) => simd_bitmask(shape, v(a)?),
        }),
        _ => return None,
    })
}

// ---- exotic lane-op helpers (ported from `temen-interp`'s `simd_*`, kept bit-identical) ----------

fn simd_vsat_bin(shape: VShape, op: VSatBinOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let bits = bytes as u32 * 8;
    // Saturating add/sub exist only for 8/16-bit lanes (wasm), so every value and sum fits `i64` —
    // no need for `i128` (which the temen-IR on-ramp can't translate; see DESIGN.md §20c).
    let max_u = (1i64 << bits) - 1;
    let max_s = (1i64 << (bits - 1)) - 1;
    let min_s = -(1i64 << (bits - 1));
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        let (xu, yu) = (
            lane_read(&a, i, bytes) as i64,
            lane_read(&b, i, bytes) as i64,
        );
        let (xs, ys) = (
            lane_sext(lane_read(&a, i, bytes), bytes),
            lane_sext(lane_read(&b, i, bytes), bytes),
        );
        let r = match op {
            VSatBinOp::AddU => (xu + yu).min(max_u),
            VSatBinOp::SubU => (xu - yu).max(0),
            VSatBinOp::AddS => (xs + ys).clamp(min_s, max_s),
            VSatBinOp::SubS => (xs - ys).clamp(min_s, max_s),
        };
        lane_write(&mut o, i, bytes, r as u64);
    }
    o
}

fn simd_widen(out: VShape, op: VWidenOp, a: [u8; 16]) -> [u8; 16] {
    let (low, signed) = op.parts();
    let out_bytes = out.lane_bytes() as usize;
    let src_bytes = out_bytes / 2;
    let n = out.lanes() as usize;
    let base = if low { 0 } else { n };
    let mut o = [0u8; 16];
    for i in 0..n {
        let s = lane_read(&a, base + i, src_bytes);
        let v = if signed {
            lane_sext(s, src_bytes) as u64
        } else {
            s
        };
        lane_write(&mut o, i, out_bytes, v);
    }
    o
}

fn simd_narrow(out: VShape, op: VNarrowOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let out_bytes = out.lane_bytes() as usize;
    let src = out.wider().expect("verifier ensures a wider source");
    let src_bytes = src.lane_bytes() as usize;
    let src_lanes = src.lanes() as usize; // = out.lanes() / 2
    let bits = out_bytes as u32 * 8;
    // Narrow targets 8/16-bit lanes from 16/32-bit sources, so the clamp bounds and sign-extended
    // sources all fit `i64` (no `i128` — the on-ramp can't translate it).
    let (min, max) = match op {
        VNarrowOp::S => (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1),
        VNarrowOp::U => (0i64, (1i64 << bits) - 1),
    };
    let mut o = [0u8; 16];
    for i in 0..src_lanes {
        let s = lane_sext(lane_read(&a, i, src_bytes), src_bytes);
        lane_write(&mut o, i, out_bytes, s.clamp(min, max) as u64);
    }
    for i in 0..src_lanes {
        let s = lane_sext(lane_read(&b, i, src_bytes), src_bytes);
        lane_write(&mut o, src_lanes + i, out_bytes, s.clamp(min, max) as u64);
    }
    o
}

fn simd_extmul(out: VShape, op: VWidenOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let (low, signed) = op.parts();
    let out_bytes = out.lane_bytes() as usize;
    let src_bytes = out_bytes / 2;
    let n = out.lanes() as usize;
    let base = if low { 0 } else { n };
    let mut o = [0u8; 16];
    for i in 0..n {
        let ra = lane_read(&a, base + i, src_bytes);
        let rb = lane_read(&b, base + i, src_bytes);
        // Widening multiply: source lanes are ≤32-bit, so the 2× product fits 64 bits — `i64` for
        // signed, `u64` for unsigned (`u32×u32` can exceed `i64::MAX` but fits `u64`). `i128` was
        // unnecessary, and the on-ramp can't translate it (DESIGN.md §20c).
        let prod = if signed {
            lane_sext(ra, src_bytes).wrapping_mul(lane_sext(rb, src_bytes)) as u64
        } else {
            ra.wrapping_mul(rb)
        };
        lane_write(&mut o, i, out_bytes, prod);
    }
    o
}

fn simd_extadd_pairwise(out: VShape, signed: bool, a: [u8; 16]) -> [u8; 16] {
    let out_bytes = out.lane_bytes() as usize;
    let src_bytes = out_bytes / 2;
    let n = out.lanes() as usize;
    // Pairwise widen-add of 8/16-bit lanes into 16/32-bit lanes — sums of two ≤16-bit values fit
    // `i64` comfortably (no `i128`, which the on-ramp can't translate).
    let widen = |raw: u64| -> i64 {
        if signed {
            lane_sext(raw, src_bytes)
        } else {
            raw as i64
        }
    };
    let mut o = [0u8; 16];
    for i in 0..n {
        let lo = widen(lane_read(&a, 2 * i, src_bytes));
        let hi = widen(lane_read(&a, 2 * i + 1, src_bytes));
        lane_write(&mut o, i, out_bytes, (lo + hi) as u64);
    }
    o
}

fn simd_q15mulr(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..8 {
        let x = lane_sext(lane_read(&a, i, 2), 2);
        let y = lane_sext(lane_read(&b, i, 2), 2);
        let r = (x * y + 0x4000) >> 15;
        let sat = r.clamp(i16::MIN as i64, i16::MAX as i64);
        lane_write(&mut o, i, 2, sat as u16 as u64);
    }
    o
}

fn simd_avgr(shape: VShape, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        let x = lane_read(&a, i, bytes);
        let y = lane_read(&b, i, bytes);
        lane_write(&mut o, i, bytes, (x + y + 1) >> 1);
    }
    o
}

fn simd_dot(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..4 {
        let a0 = lane_sext(lane_read(&a, 2 * i, 2), 2) as i32;
        let a1 = lane_sext(lane_read(&a, 2 * i + 1, 2), 2) as i32;
        let b0 = lane_sext(lane_read(&b, 2 * i, 2), 2) as i32;
        let b1 = lane_sext(lane_read(&b, 2 * i + 1, 2), 2) as i32;
        let r = a0.wrapping_mul(b0).wrapping_add(a1.wrapping_mul(b1));
        lane_write(&mut o, i, 4, r as u32 as u64);
    }
    o
}

fn simd_dot_i8(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for j in 0..8 {
        let a0 = lane_sext(lane_read(&a, 2 * j, 1), 1) as i32;
        let a1 = lane_sext(lane_read(&a, 2 * j + 1, 1), 1) as i32;
        let b0 = lane_sext(lane_read(&b, 2 * j, 1), 1) as i32;
        let b1 = lane_sext(lane_read(&b, 2 * j + 1, 1), 1) as i32;
        let r = a0 * b0 + a1 * b1; // exact in i32; wraps when written at i16 width
        lane_write(&mut o, j, 2, r as u16 as u64);
    }
    o
}

fn simd_all_true(shape: VShape, a: [u8; 16]) -> i32 {
    let bytes = shape.lane_bytes() as usize;
    (0..shape.lanes() as usize).all(|i| lane_read(&a, i, bytes) != 0) as i32
}

fn simd_bitmask(shape: VShape, a: [u8; 16]) -> i32 {
    let bytes = shape.lane_bytes() as usize;
    let top = bytes as u32 * 8 - 1;
    let mut m = 0i32;
    for i in 0..shape.lanes() as usize {
        m |= (((lane_read(&a, i, bytes) >> top) & 1) as i32) << i;
    }
    m
}

fn simd_pminmax(shape: VShape, op: VPMinMaxOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    // wasm pmin/pmax: a one-sided compare-and-select — pmin(a,b)=b<a?b:a, pmax(a,b)=a<b?b:a — which
    // propagates NaN from the second operand and returns the chosen operand's ±0 (no canonicalization).
    let mut o = [0u8; 16];
    match shape {
        VShape::F32x4 => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                let y = f32::from_bits(lane_read(&b, i, 4) as u32);
                let r = match op {
                    VPMinMaxOp::Pmin => {
                        if y < x {
                            y
                        } else {
                            x
                        }
                    }
                    VPMinMaxOp::Pmax => {
                        if x < y {
                            y
                        } else {
                            x
                        }
                    }
                };
                lane_write(&mut o, i, 4, r.to_bits() as u64);
            }
        }
        VShape::F64x2 => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                let y = f64::from_bits(lane_read(&b, i, 8));
                let r = match op {
                    VPMinMaxOp::Pmin => {
                        if y < x {
                            y
                        } else {
                            x
                        }
                    }
                    VPMinMaxOp::Pmax => {
                        if x < y {
                            y
                        } else {
                            x
                        }
                    }
                };
                lane_write(&mut o, i, 8, r.to_bits());
            }
        }
        _ => {} // verifier rejects an integer shape here
    }
    o
}

fn simd_convert(op: VCvtOp, a: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    match op {
        VCvtOp::F32x4ConvertI32x4S => {
            for i in 0..4 {
                let x = lane_read(&a, i, 4) as u32 as i32;
                lane_write(&mut o, i, 4, (x as f32).to_bits() as u64);
            }
        }
        VCvtOp::F32x4ConvertI32x4U => {
            for i in 0..4 {
                let x = lane_read(&a, i, 4) as u32;
                lane_write(&mut o, i, 4, (x as f32).to_bits() as u64);
            }
        }
        VCvtOp::I32x4TruncSatF32x4S => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                lane_write(&mut o, i, 4, (x as i32) as u32 as u64);
            }
        }
        VCvtOp::I32x4TruncSatF32x4U => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                lane_write(&mut o, i, 4, (x as u32) as u64);
            }
        }
        VCvtOp::F32x4DemoteF64x2Zero => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                lane_write(&mut o, i, 4, (x as f32).to_bits() as u64);
            }
            // lanes 2/3 stay zero.
        }
        VCvtOp::F64x2PromoteLowF32x4 => {
            for i in 0..2 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                lane_write(&mut o, i, 8, (x as f64).to_bits());
            }
        }
        VCvtOp::F64x2ConvertLowI32x4S => {
            for i in 0..2 {
                let x = lane_read(&a, i, 4) as u32 as i32;
                lane_write(&mut o, i, 8, (x as f64).to_bits());
            }
        }
        VCvtOp::F64x2ConvertLowI32x4U => {
            for i in 0..2 {
                let x = lane_read(&a, i, 4) as u32;
                lane_write(&mut o, i, 8, (x as f64).to_bits());
            }
        }
        VCvtOp::I32x4TruncSatF64x2SZero => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                lane_write(&mut o, i, 4, (x as i32) as u32 as u64);
            }
            // lanes 2/3 stay zero.
        }
        VCvtOp::I32x4TruncSatF64x2UZero => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                lane_write(&mut o, i, 4, (x as u32) as u64);
            }
            // lanes 2/3 stay zero.
        }
    }
    o
}

fn simd_splat(shape: VShape, bits: u64) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        lane_write(&mut o, i, bytes, bits);
    }
    o
}

fn simd_extract(shape: VShape, lane: u8, signed: bool, v: [u8; 16]) -> Known {
    let bytes = shape.lane_bytes() as usize;
    let lane = (lane as usize).min(shape.lanes() as usize - 1);
    let raw = lane_read(&v, lane, bytes);
    match shape {
        VShape::I8x16 | VShape::I16x8 => {
            let bits = (bytes * 8) as u32;
            let ext = if signed {
                let shift = 32 - bits;
                (((raw as u32) << shift) as i32) >> shift
            } else {
                raw as i32
            };
            Known::I32(ext)
        }
        VShape::I32x4 => Known::I32(raw as i32),
        VShape::I64x2 => Known::I64(raw as i64),
        VShape::F32x4 => Known::F32(raw as u32),
        VShape::F64x2 => Known::F64(raw),
    }
}

fn simd_replace(shape: VShape, lane: u8, mut v: [u8; 16], bits: u64) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let lane = (lane as usize).min(shape.lanes() as usize - 1);
    lane_write(&mut v, lane, bytes, bits);
    v
}

fn simd_vint_bin(shape: VShape, op: VIntBinOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        let x = lane_read(&a, i, bytes);
        let y = lane_read(&b, i, bytes);
        let r = match op {
            VIntBinOp::Add => x.wrapping_add(y),
            VIntBinOp::Sub => x.wrapping_sub(y),
            VIntBinOp::Mul => x.wrapping_mul(y),
            VIntBinOp::MinU => x.min(y),
            VIntBinOp::MaxU => x.max(y),
            VIntBinOp::MinS => lane_sext(x, bytes).min(lane_sext(y, bytes)) as u64,
            VIntBinOp::MaxS => lane_sext(x, bytes).max(lane_sext(y, bytes)) as u64,
        };
        lane_write(&mut o, i, bytes, r);
    }
    o
}

fn simd_vint_cmp(shape: VShape, op: VICmpOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        let (xu, yu) = (lane_read(&a, i, bytes), lane_read(&b, i, bytes));
        let (xs, ys) = (lane_sext(xu, bytes), lane_sext(yu, bytes));
        let t = match op {
            VICmpOp::Eq => xu == yu,
            VICmpOp::Ne => xu != yu,
            VICmpOp::LtS => xs < ys,
            VICmpOp::LtU => xu < yu,
            VICmpOp::GtS => xs > ys,
            VICmpOp::GtU => xu > yu,
            VICmpOp::LeS => xs <= ys,
            VICmpOp::LeU => xu <= yu,
            VICmpOp::GeS => xs >= ys,
            VICmpOp::GeU => xu >= yu,
        };
        lane_write(&mut o, i, bytes, if t { u64::MAX } else { 0 });
    }
    o
}

fn simd_vint_un(shape: VShape, op: VIntUnOp, a: [u8; 16]) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        let x = lane_sext(lane_read(&a, i, bytes), bytes);
        let r = match op {
            VIntUnOp::Abs => x.wrapping_abs(),
            VIntUnOp::Neg => x.wrapping_neg(),
        };
        lane_write(&mut o, i, bytes, r as u64);
    }
    o
}

fn simd_vshift(shape: VShape, op: VShiftOp, a: [u8; 16], amt: u32) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let sh = amt & (bytes as u32 * 8 - 1);
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        let x = lane_read(&a, i, bytes);
        let r = match op {
            VShiftOp::Shl => x << sh,
            VShiftOp::ShrU => x >> sh,
            VShiftOp::ShrS => (lane_sext(x, bytes) >> sh) as u64,
        };
        lane_write(&mut o, i, bytes, r);
    }
    o
}

/// Map a vector float op onto the scalar [`FBinOp`]/[`FUnOp`] so lanes match scalars exactly.
fn vf_bin(op: VFloatBinOp) -> FBinOp {
    match op {
        VFloatBinOp::Add => FBinOp::Add,
        VFloatBinOp::Sub => FBinOp::Sub,
        VFloatBinOp::Mul => FBinOp::Mul,
        VFloatBinOp::Div => FBinOp::Div,
        VFloatBinOp::Min => FBinOp::Min,
        VFloatBinOp::Max => FBinOp::Max,
    }
}
fn vf_un(op: VFloatUnOp) -> FUnOp {
    match op {
        VFloatUnOp::Abs => FUnOp::Abs,
        VFloatUnOp::Neg => FUnOp::Neg,
        VFloatUnOp::Sqrt => FUnOp::Sqrt,
        VFloatUnOp::Ceil => FUnOp::Ceil,
        VFloatUnOp::Floor => FUnOp::Floor,
        VFloatUnOp::Trunc => FUnOp::Trunc,
        VFloatUnOp::Nearest => FUnOp::Nearest,
    }
}

fn simd_vfloat_bin(shape: VShape, op: VFloatBinOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    match shape {
        VShape::F32x4 => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                let y = f32::from_bits(lane_read(&b, i, 4) as u32);
                lane_write(&mut o, i, 4, fbin32(vf_bin(op), x, y).to_bits() as u64);
            }
        }
        VShape::F64x2 => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                let y = f64::from_bits(lane_read(&b, i, 8));
                lane_write(&mut o, i, 8, fbin64(vf_bin(op), x, y).to_bits());
            }
        }
        _ => {}
    }
    o
}

fn simd_vfloat_un(shape: VShape, op: VFloatUnOp, a: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    match shape {
        VShape::F32x4 => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                lane_write(&mut o, i, 4, fun32(vf_un(op), x).to_bits() as u64);
            }
        }
        VShape::F64x2 => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                lane_write(&mut o, i, 8, fun64(vf_un(op), x).to_bits());
            }
        }
        _ => {}
    }
    o
}

fn simd_vfloat_cmp(shape: VShape, op: VFCmpOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let cmp32 = |x: f32, y: f32| match op {
        VFCmpOp::Eq => x == y,
        VFCmpOp::Ne => x != y,
        VFCmpOp::Lt => x < y,
        VFCmpOp::Gt => x > y,
        VFCmpOp::Le => x <= y,
        VFCmpOp::Ge => x >= y,
    };
    let mut o = [0u8; 16];
    match shape {
        VShape::F32x4 => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                let y = f32::from_bits(lane_read(&b, i, 4) as u32);
                lane_write(&mut o, i, 4, if cmp32(x, y) { u64::MAX } else { 0 });
            }
        }
        VShape::F64x2 => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                let y = f64::from_bits(lane_read(&b, i, 8));
                let t = match op {
                    VFCmpOp::Eq => x == y,
                    VFCmpOp::Ne => x != y,
                    VFCmpOp::Lt => x < y,
                    VFCmpOp::Gt => x > y,
                    VFCmpOp::Le => x <= y,
                    VFCmpOp::Ge => x >= y,
                };
                lane_write(&mut o, i, 8, if t { u64::MAX } else { 0 });
            }
        }
        _ => {}
    }
    o
}

// Only compiled with `libm-floats` (its sole caller, the `VFma` fold arm, is `#[cfg]`-gated the same
// way); the in-temen build leaves SIMD FMA unfolded.
#[cfg(feature = "libm-floats")]
fn simd_fma(shape: VShape, neg: bool, a: [u8; 16], b: [u8; 16], c: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    match shape {
        VShape::F32x4 => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                let y = f32::from_bits(lane_read(&b, i, 4) as u32);
                let z = f32::from_bits(lane_read(&c, i, 4) as u32);
                let x = if neg { -x } else { x };
                lane_write(&mut o, i, 4, libm::fmaf(x, y, z).to_bits() as u64);
            }
        }
        VShape::F64x2 => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                let y = f64::from_bits(lane_read(&b, i, 8));
                let z = f64::from_bits(lane_read(&c, i, 8));
                let x = if neg { -x } else { x };
                lane_write(&mut o, i, 8, libm::fma(x, y, z).to_bits());
            }
        }
        _ => {}
    }
    o
}

fn simd_vbit_bin(op: VBitBinOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..16 {
        o[i] = match op {
            VBitBinOp::And => a[i] & b[i],
            VBitBinOp::Or => a[i] | b[i],
            VBitBinOp::Xor => a[i] ^ b[i],
            VBitBinOp::AndNot => a[i] & !b[i],
        };
    }
    o
}

fn simd_vnot(a: [u8; 16]) -> [u8; 16] {
    a.map(|x| !x)
}

fn simd_bitselect(a: [u8; 16], b: [u8; 16], mask: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..16 {
        o[i] = (a[i] & mask[i]) | (b[i] & !mask[i]);
    }
    o
}

fn simd_shuffle(lanes: &[u8; 16], a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..16 {
        let sel = lanes[i] as usize;
        o[i] = if sel < 16 {
            a[sel]
        } else if sel < 32 {
            b[sel - 16]
        } else {
            0
        };
    }
    o
}

fn simd_swizzle(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..16 {
        let sel = b[i] as usize;
        o[i] = if sel < 16 { a[sel] } else { 0 };
    }
    o
}

/// Constant-fold an integer binary op, mirroring the interpreter's `bin32`/`bin64` exactly
/// (wrapping arithmetic; shifts/rotates mod bitwidth). Returns `None` for the trapping cases
/// so the op is preserved and traps at runtime as the source would.
pub fn fold_int_bin(ty: IntTy, op: BinOp, a: Known, b: Known) -> Option<Known> {
    match ty {
        IntTy::I32 => {
            let (a, b) = (a.as_i32()?, b.as_i32()?);
            let r = match op {
                BinOp::Add => a.wrapping_add(b),
                BinOp::Sub => a.wrapping_sub(b),
                BinOp::Mul => a.wrapping_mul(b),
                BinOp::DivS => {
                    if b == 0 || (a == i32::MIN && b == -1) {
                        return None;
                    }
                    a.wrapping_div(b)
                }
                BinOp::DivU => {
                    if b == 0 {
                        return None;
                    }
                    ((a as u32) / (b as u32)) as i32
                }
                BinOp::RemS => {
                    if b == 0 {
                        return None;
                    }
                    a.wrapping_rem(b)
                }
                BinOp::RemU => {
                    if b == 0 {
                        return None;
                    }
                    ((a as u32) % (b as u32)) as i32
                }
                BinOp::And => a & b,
                BinOp::Or => a | b,
                BinOp::Xor => a ^ b,
                BinOp::Shl => a.wrapping_shl(b as u32),
                BinOp::ShrS => a.wrapping_shr(b as u32),
                BinOp::ShrU => ((a as u32).wrapping_shr(b as u32)) as i32,
                BinOp::Rotl => a.rotate_left(b as u32),
                BinOp::Rotr => a.rotate_right(b as u32),
            };
            Some(Known::I32(r))
        }
        IntTy::I64 => {
            let (a, b) = (a.as_i64()?, b.as_i64()?);
            let r = match op {
                BinOp::Add => a.wrapping_add(b),
                BinOp::Sub => a.wrapping_sub(b),
                BinOp::Mul => a.wrapping_mul(b),
                BinOp::DivS => {
                    if b == 0 || (a == i64::MIN && b == -1) {
                        return None;
                    }
                    a.wrapping_div(b)
                }
                BinOp::DivU => {
                    if b == 0 {
                        return None;
                    }
                    ((a as u64) / (b as u64)) as i64
                }
                BinOp::RemS => {
                    if b == 0 {
                        return None;
                    }
                    a.wrapping_rem(b)
                }
                BinOp::RemU => {
                    if b == 0 {
                        return None;
                    }
                    ((a as u64) % (b as u64)) as i64
                }
                BinOp::And => a & b,
                BinOp::Or => a | b,
                BinOp::Xor => a ^ b,
                BinOp::Shl => a.wrapping_shl(b as u32),
                BinOp::ShrS => a.wrapping_shr(b as u32),
                BinOp::ShrU => ((a as u64).wrapping_shr(b as u32)) as i64,
                BinOp::Rotl => a.rotate_left(b as u32),
                BinOp::Rotr => a.rotate_right(b as u32),
            };
            Some(Known::I64(r))
        }
    }
}

/// Constant-fold an integer comparison (result is `i32` 0/1), mirroring `cmp32`/`cmp64`.
pub fn fold_int_cmp(ty: IntTy, op: CmpOp, a: Known, b: Known) -> Option<Known> {
    let r = match ty {
        IntTy::I32 => {
            let (a, b) = (a.as_i32()?, b.as_i32()?);
            match op {
                CmpOp::Eq => a == b,
                CmpOp::Ne => a != b,
                CmpOp::LtS => a < b,
                CmpOp::LtU => (a as u32) < (b as u32),
                CmpOp::LeS => a <= b,
                CmpOp::LeU => (a as u32) <= (b as u32),
                CmpOp::GtS => a > b,
                CmpOp::GtU => (a as u32) > (b as u32),
                CmpOp::GeS => a >= b,
                CmpOp::GeU => (a as u32) >= (b as u32),
            }
        }
        IntTy::I64 => {
            let (a, b) = (a.as_i64()?, b.as_i64()?);
            match op {
                CmpOp::Eq => a == b,
                CmpOp::Ne => a != b,
                CmpOp::LtS => a < b,
                CmpOp::LtU => (a as u64) < (b as u64),
                CmpOp::LeS => a <= b,
                CmpOp::LeU => (a as u64) <= (b as u64),
                CmpOp::GtS => a > b,
                CmpOp::GtU => (a as u64) > (b as u64),
                CmpOp::GeS => a >= b,
                CmpOp::GeU => (a as u64) >= (b as u64),
            }
        }
    };
    Some(Known::I32(r as i32))
}

/// Constant-fold a unary integer op, mirroring `intun32`/`intun64`.
pub fn fold_int_un(ty: IntTy, op: IntUnOp, a: Known) -> Option<Known> {
    match ty {
        IntTy::I32 => {
            let a = a.as_i32()?;
            let r = match op {
                IntUnOp::Clz => (a as u32).leading_zeros() as i32,
                IntUnOp::Ctz => (a as u32).trailing_zeros() as i32,
                IntUnOp::Popcnt => (a as u32).count_ones() as i32,
                IntUnOp::Extend8S => (a as i8) as i32,
                IntUnOp::Extend16S => (a as i16) as i32,
                IntUnOp::Extend32S => a,
            };
            Some(Known::I32(r))
        }
        IntTy::I64 => {
            let a = a.as_i64()?;
            let r = match op {
                IntUnOp::Clz => (a as u64).leading_zeros() as i64,
                IntUnOp::Ctz => (a as u64).trailing_zeros() as i64,
                IntUnOp::Popcnt => (a as u64).count_ones() as i64,
                IntUnOp::Extend8S => (a as i8) as i64,
                IntUnOp::Extend16S => (a as i16) as i64,
                IntUnOp::Extend32S => (a as i32) as i64,
            };
            Some(Known::I64(r))
        }
    }
}

/// Whether known value `i` equals the signed constant `v` (width-agnostic for `0`/`1`/`-1`).
fn known_is(known: &[Option<Known>], i: ValIdx, v: i64) -> bool {
    match get(known, i) {
        Some(Known::I32(x)) => x as i64 == v,
        Some(Known::I64(x)) => x == v,
        _ => false,
    }
}

/// Identities that fold to a *constant* even with one operand unknown (absorbing elements and
/// self-cancellation): `x*0`/`x&0` → 0, `x|-1` → -1, `x-x`/`x^x` → 0, `x%1` → 0. Sound for any `x`
/// (none of these traps on these operands), so they need only one known operand — or `a == b`.
fn fold_absorbing(
    ty: IntTy,
    op: BinOp,
    a: ValIdx,
    b: ValIdx,
    known: &[Option<Known>],
) -> Option<Known> {
    let zero = match ty {
        IntTy::I32 => Known::I32(0),
        IntTy::I64 => Known::I64(0),
    };
    let is = |i, v| known_is(known, i, v);
    match op {
        BinOp::Mul | BinOp::And if is(a, 0) || is(b, 0) => Some(zero),
        BinOp::Or if is(a, -1) || is(b, -1) => Some(match ty {
            IntTy::I32 => Known::I32(-1),
            IntTy::I64 => Known::I64(-1),
        }),
        BinOp::Sub | BinOp::Xor if a == b => Some(zero),
        BinOp::RemS | BinOp::RemU if is(b, 1) => Some(zero),
        _ => None,
    }
}

/// If a single-result instruction is a *copy* of an earlier value — a constant-condition `select`,
/// or an algebraic identity (`x+0`/`x-0`/`x*1`/`x<<0`/`x/1`, `x|0`/`x&-1`/`x^0`, `x&x`/`x|x`) —
/// return the source value its result should forward to. (Identities that fold to a *constant* go
/// through [`fold_absorbing`] instead.)
fn forward_to_operand(inst: &Inst, known: &[Option<Known>]) -> Option<ValIdx> {
    let is = |i, v| known_is(known, i, v);
    match *inst {
        Inst::Select { cond, a, b } => {
            if a == b {
                return Some(a); // equal arms: the result is that value whatever the condition
            }
            let c = get(known, cond)?.as_i32()?;
            Some(if c != 0 { a } else { b })
        }
        Inst::IntBin { op, a, b, .. } => match op {
            BinOp::Add if is(a, 0) => Some(b),
            BinOp::Add if is(b, 0) => Some(a),
            BinOp::Sub if is(b, 0) => Some(a),
            BinOp::Mul if is(a, 1) => Some(b),
            BinOp::Mul if is(b, 1) => Some(a),
            BinOp::Or if is(a, 0) => Some(b),
            BinOp::Or if is(b, 0) || a == b => Some(a),
            BinOp::And if is(a, -1) => Some(b),
            BinOp::And if is(b, -1) || a == b => Some(a),
            BinOp::Xor if is(a, 0) => Some(b),
            BinOp::Xor if is(b, 0) => Some(a),
            BinOp::Shl | BinOp::ShrS | BinOp::ShrU | BinOp::Rotl | BinOp::Rotr if is(b, 0) => {
                Some(a)
            }
            // `x / 1` is deliberately *not* forwarded: division is not removable-if-dead (DCE keeps
            // it conservatively, as a possible trap), so forwarding would leave a dead `div` behind
            // rather than shrinking. `x % 1 → 0` is handled by `fold_absorbing` (an in-place const).
            _ => None,
        },
        _ => None,
    }
}

/// Intra-block copy propagation. Rewrites every use of a value that is a copy of an earlier value
/// (see [`forward_to_operand`]) to that earlier value; the now-unused copy instruction is removed by
/// the following DCE pass. Index-stable (no instruction is removed here). Sound because an operand
/// only references an earlier value in the same block, which dominates the use.
fn copy_propagate_func(
    f: &mut Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) -> bool {
    let mut changed = false;
    for bi in 0..f.blocks.len() {
        let nparams = f.blocks[bi].params.len();
        let mut known: Vec<Option<Known>> = vec![None; nparams];
        // `repl[v]` is the value `v` forwards to (its root); params and non-copies map to themselves.
        let mut repl: Vec<ValIdx> = (0..nparams as u32).collect();
        let mut next = nparams as u32;
        let span = f.blocks[bi].insts;
        for ii in span.range() {
            let mut inst = f.insts[ii];
            // Compose with prior forwarding first, so an operand always names its root.
            map_operands(&mut inst, &mut f.vals, &mut f.cap_calls, &mut |o| {
                let r = repl[o as usize];
                if r != o {
                    changed = true;
                }
                r
            });
            f.insts[ii] = inst;
            let rc = inst.result_count(fn_results, imports, types);
            if rc == 1 {
                let root = match forward_to_operand(&inst, &known) {
                    Some(src) => repl[src as usize],
                    None => next,
                };
                repl.push(root);
                known.push(const_value(&inst));
                next += 1;
            } else {
                for _ in 0..rc {
                    repl.push(next);
                    known.push(None);
                    next += 1;
                }
            }
        }
        let mut term = f.blocks[bi].term;
        map_term_operands(&mut term, &mut f.vals, &f.edges, &mut |o| {
            let r = repl[o as usize];
            if r != o {
                changed = true;
            }
            r
        });
        f.blocks[bi].term = term;
    }
    changed
}

/// Intra-block common-subexpression elimination. Within a block, a **pure** instruction (no trap, no
/// memory access, no side effect — [`temen_ir::Inst::effects`]) whose operation *and* operands exactly
/// match an earlier pure instruction computes the very same value, so its uses are rewritten to that
/// earlier result and the redundant instruction is left dead for the following DCE pass. Operands are
/// canonicalized to their CSE roots first (exactly as [`copy_propagate_func`] does), so equal expressions
/// built from equal subexpressions are caught too. Index-stable (nothing is removed here).
///
/// Only pure ops are eligible: purity means the result is a deterministic function of the operands
/// with no trap or effect, so two matching pure ops are interchangeable. A load/atomic/call (memory
/// may change between them, they may trap or have effects) is never a CSE candidate — the effects
/// table draws that line. Restricted to a single block, so the earlier definition trivially dominates
/// the use and no block-parameter threading is needed (that is the job of the later global GVN).
fn local_cse_func(
    f: &mut Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) -> bool {
    let mut changed = false;
    for bi in 0..f.blocks.len() {
        let nparams = f.blocks[bi].params.len();
        // `repl[v]` is the value `v` forwards to (its CSE root); params and non-redundant ops map to self.
        let mut repl: Vec<ValIdx> = (0..nparams as u32).collect();
        let mut next = nparams as u32;
        // Canonicalized pure instructions seen so far, paired with the value each one defines.
        let mut seen: Vec<(Inst, ValIdx)> = Vec::new();
        let span = f.blocks[bi].insts;
        for ii in span.range() {
            let mut inst = f.insts[ii];
            // Compose with prior forwarding first, so operands name their roots before we compare.
            map_operands(&mut inst, &mut f.vals, &mut f.cap_calls, &mut |o| {
                let r = repl[o as usize];
                if r != o {
                    changed = true;
                }
                r
            });
            f.insts[ii] = inst;
            let rc = inst.result_count(fn_results, imports, types);
            if rc >= 1 && inst.effects().is_pure() {
                let pools = f.pools();
                let base = match seen
                    .iter()
                    .find(|(prev, _)| pure_inst_eq(pools, prev, &inst))
                {
                    Some((_, e)) => *e, // matching earlier pure op — reuse its consecutive results
                    None => {
                        seen.push((inst, next));
                        next
                    }
                };
                for k in 0..rc as u32 {
                    repl.push(base + k);
                }
                next += rc as u32;
            } else {
                for _ in 0..rc {
                    repl.push(next);
                    next += 1;
                }
            }
        }
        let mut term = f.blocks[bi].term;
        map_term_operands(&mut term, &mut f.vals, &f.edges, &mut |o| {
            let r = repl[o as usize];
            if r != o {
                changed = true;
            }
            r
        });
        f.blocks[bi].term = term;
    }
    changed
}

/// The load op that reads back exactly what a store wrote, for **store-to-load forwarding** — only the
/// full-width, same-type ops, where the loaded value equals the stored value bit-for-bit *and* by
/// type. The narrowing stores (`i32.store8`, …) write only the low bytes, and a matching load would
/// zero/sign-extend them, so the loaded value is not the stored value — those are deliberately not
/// forwardable. A cross-type match (store `f32`, load `i32`) is excluded too: same bytes, wrong type.
pub(crate) fn store_forward_load_op(op: StoreOp) -> Option<LoadOp> {
    match op {
        StoreOp::I32 => Some(LoadOp::I32),
        StoreOp::I64 => Some(LoadOp::I64),
        StoreOp::F32 => Some(LoadOp::F32),
        StoreOp::F64 => Some(LoadOp::F64),
        StoreOp::V128 => Some(LoadOp::V128),
        _ => None,
    }
}

/// The number of bytes a store op writes (the low bytes of the value).
pub(crate) fn store_width(op: StoreOp) -> u64 {
    match op {
        StoreOp::I32 | StoreOp::F32 | StoreOp::I64_32 => 4,
        StoreOp::I64 | StoreOp::F64 => 8,
        StoreOp::I32_8 | StoreOp::I64_8 => 1,
        StoreOp::I32_16 | StoreOp::I64_16 => 2,
        StoreOp::V128 => 16,
    }
}

/// The access width in bytes of an availability-key op discriminator ([`LoadOp::index`]).
fn key_width(op_key: u8) -> u64 {
    LoadOp::from_index(op_key)
        .expect("cached op index is valid")
        .info()
        .2 as u64
}

/// Whether two byte ranges `[o1, o1+w1)` and `[o2, o2+w2)` are disjoint. Saturating arithmetic makes a
/// (pathological, giant-offset) overflow read as *not disjoint* — the conservative, sound direction.
pub(crate) fn ranges_disjoint(o1: u64, w1: u64, o2: u64, w2: u64) -> bool {
    o1.saturating_add(w1) <= o2 || o2.saturating_add(w2) <= o1
}

/// Intra-block **redundant-load elimination + store-to-load forwarding** (OPT.md Phase 4). Scanning a
/// block forward, a value is *available* at a memory location keyed by `(address value, offset, load
/// op)` once a load reads it or a matching store writes it. A later `Load` of the same key with no
/// intervening memory clobber is redundant: it is **removed** and its result forwarded to the
/// available value (block-local value indices renumber, exactly as [`dce_func`]).
///
/// The alias model is deliberately minimal: two accesses touch the same location only when they name
/// the **same address SSA value** (same block-local value ⇒ same runtime address), the same offset, and
/// the same op. A **plain store** clobbers only the cells it could actually overwrite — a cell off a
/// *different* base value (may alias) or the *same* base with an **overlapping** byte range — and keeps
/// same-base cells at disjoint offsets; it then records its own written cell. This is sound under
/// temen_mask's **trap-confinement**: two admitted accesses off one base differ by exactly their offset
/// gap (an out-of-range address traps rather than wrapping to alias), so disjoint offset ranges are
/// disjoint bytes. Any *other* memory write or side effect with an unknown reach — an atomic, a
/// `mem.copy`/`fill`, a call (via [`temen_ir::Inst::effects`]) — clobbers the whole map. Recomputed
/// addresses are unified by the CSE pass that runs just before this, so the same-value key matches.
///
/// Sound on both value and traps: a redundant load reads the identical bytes because an earlier access
/// to the same location established the value and nothing wrote memory since; and it cannot trap
/// because the earlier same-address, same-width access already proved the address in-bounds (loads are
/// confined/masked, so bounds is the only fault and `align` is a hint). The pass removes the load
/// itself — general DCE keeps loads (possible traps), so this pass carries the safety argument.
fn mem_forward_func(
    f: &mut Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) -> bool {
    let mut changed = false;
    for bi in 0..f.blocks.len() {
        let nparams = f.blocks[bi].params.len() as u32;
        let span = f.blocks[bi].insts;
        let mut result_start = Vec::with_capacity(span.len());
        let mut total = nparams;
        for inst in &f.insts[span.range()] {
            result_start.push(total);
            total += inst.result_count(fn_results, imports, types) as u32;
        }

        // old block-local value → new value (a removed load's result maps to the forwarded value).
        let mut map: Vec<u32> = vec![0; total as usize];
        for p in 0..nparams {
            map[p as usize] = p;
        }
        // (new address value, offset, load-op index) → available new value.
        let mut avail: BTreeMap<(u32, u64, u8), u32> = BTreeMap::new();
        let mut insts: Vec<Inst> = Vec::with_capacity(span.len());
        let mut next = nparams;
        let mut block_changed = false;

        for (i, ii) in span.range().enumerate() {
            let inst = f.insts[ii];
            match inst {
                Inst::Load {
                    op, addr, offset, ..
                } => {
                    let key = (map[addr as usize], offset, op.index());
                    if let Some(&v) = avail.get(&key) {
                        map[result_start[i] as usize] = v; // redundant → drop, forward
                        block_changed = true;
                    } else {
                        let mut ni = inst;
                        map_operands(&mut ni, &mut f.vals, &mut f.cap_calls, &mut |o| {
                            map[o as usize]
                        });
                        insts.push(ni);
                        map[result_start[i] as usize] = next;
                        avail.insert(key, next);
                        next += 1;
                    }
                }
                Inst::Store {
                    op,
                    addr,
                    value,
                    offset,
                    ..
                } => {
                    let na = map[addr as usize];
                    let nv = map[value as usize];
                    let ws = store_width(op);
                    let mut ni = inst;
                    map_operands(&mut ni, &mut f.vals, &mut f.cap_calls, &mut |o| {
                        map[o as usize]
                    });
                    insts.push(ni);
                    // Keep only cells this store provably does not touch: same base **value** with a
                    // disjoint byte range. Under trap-confinement (temen_mask), two admitted accesses off the
                    // same base address differ by exactly their offset gap (no wrap-aliasing), so disjoint
                    // offset ranges are disjoint bytes. A different base value could alias, so it is dropped.
                    avail.retain(|&(base_c, offset_c, op_c), _| {
                        base_c == na && ranges_disjoint(offset_c, key_width(op_c), offset, ws)
                    });
                    // Record the cell this store wrote (when a same-type load reads it back exactly).
                    if let Some(lop) = store_forward_load_op(op) {
                        avail.insert((na, offset, lop.index()), nv);
                    }
                }
                other => {
                    let e = other.effects();
                    if e.writes_mem || e.side_effect {
                        avail.clear(); // a write / call / atomic / fence could touch any cell
                    }
                    let mut ni = other;
                    map_operands(&mut ni, &mut f.vals, &mut f.cap_calls, &mut |o| {
                        map[o as usize]
                    });
                    insts.push(ni);
                    let rc = other.result_count(fn_results, imports, types) as u32;
                    for r in 0..rc {
                        map[(result_start[i] + r) as usize] = next;
                        next += 1;
                    }
                }
            }
        }

        if block_changed {
            let mut term = f.blocks[bi].term;
            map_term_operands(&mut term, &mut f.vals, &f.edges, &mut |o| map[o as usize]);
            f.blocks[bi].insts = f.push_insts(&insts);
            f.blocks[bi].term = term;
            changed = true;
        }
    }
    changed
}

/// Resolve a conditional terminator to an unconditional `br` when its selector is a known
/// constant, using the interpreter's exact selection rule. Non-constant selectors (and the
/// already-unconditional terminators) are returned unchanged.
pub(crate) fn resolve_term(f: &Func, t: &Terminator, known: &[Option<Known>]) -> Terminator {
    match *t {
        Terminator::BrIf {
            cond,
            then_blk,
            then_args,
            else_blk,
            else_args,
        } => {
            // Coincident targets — same block *and* same args — go the same place whatever the
            // condition, so the branch is unconditional (the `cond` computation becomes dead for DCE).
            if then_blk == else_blk && f.vals(then_args) == f.vals(else_args) {
                return Terminator::Br {
                    target: then_blk,
                    args: then_args,
                };
            }
            match get(known, cond).and_then(Known::as_i32) {
                Some(c) if c != 0 => Terminator::Br {
                    target: then_blk,
                    args: then_args,
                },
                Some(_) => Terminator::Br {
                    target: else_blk,
                    args: else_args,
                },
                None => *t,
            }
        }
        Terminator::BrTable {
            idx,
            targets,
            default,
        } => {
            let def_vals = f.vals(default.1);
            // Every edge coincides with the default ⇒ unconditional (the `idx` computation dies).
            if f.edges(targets)
                .iter()
                .all(|e| e.0 == default.0 && f.vals(e.1) == def_vals)
            {
                return Terminator::Br {
                    target: default.0,
                    args: default.1,
                };
            }
            match get(known, idx).and_then(Known::as_i32) {
                Some(c) => {
                    let edge = f
                        .edges(targets)
                        .get(c as u32 as usize)
                        .copied()
                        .unwrap_or(default);
                    Terminator::Br {
                        target: edge.0,
                        args: edge.1,
                    }
                }
                None => *t,
            }
        }
        other => other,
    }
}

/// The block successors reachable through a terminator (for the reachability walk).
fn term_successors(f: &Func, t: &Terminator) -> Vec<u32> {
    // The canonical successor extraction lives in `cfg` (OPT.md Phase 1b); `prune_unreachable` only
    // walks these to mark reachability, so `cfg::successors`'s deduplication is harmless here.
    cfg::successors(t, &f.edges)
}

/// Rewrite the `BlockIdx` targets of a terminator through an old→new index map. Only the
/// branching terminators carry targets; everything else is left as-is.
fn remap_targets(t: &mut Terminator, edges: &mut [temen_ir::Edge], map: &[u32]) {
    t.for_each_target_mut(edges, &mut |tg| *tg = map[*tg as usize]);
}

/// How hard [`optimize_linked`] works on a program: `temen-link`'s `--opt:` (#2816).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LinkOpt {
    /// What every program gets unless it asks for more, the self-hosted toolchain among them: callees
    /// of at most [`LINKED_MAX_CALLEE`] instructions inlined, then each function canonicalized. More
    /// costs a program like hexer compile time and size for almost nothing (#2147).
    #[default]
    Default,
    /// `--opt:speed`, for a program whose hot loops call small procs (#2816): callees of up to
    /// [`LINKED_SPEED_MAX_CALLEE`] instructions inlined, smallest first, then the same cleanup.
    Speed,
}

/// The passes a linker runs on a **whole program** before it ships it (temen-leng's link, #2147), as
/// hard as `opt` asks. [`LinkOpt::Default`]:
/// 1. inline direct calls to callees of at most [`LINKED_MAX_CALLEE`] instructions
///    ([`interproc::inline_calls_with`]);
/// 2. canonicalize every function ([`optimize_func_with`] with every optional pass off): fold
///    constants, resolve constant branches, prune dead blocks, merge straight-line chains, drop dead
///    block parameters, propagate copies and drop dead values;
/// 3. raise every function into dominance form ([`Module::raise`], #2454), which also numbers its
///    blocks in reverse postorder and drops the ones the entry cannot reach.
///
/// [`LinkOpt::Speed`] repeats step 1 with the limit doubled each time, up to
/// [`LINKED_SPEED_MAX_CALLEE`]. Each round's budget is half the program it starts from, as step 1's
/// is. The rounds put the smallest callees first: one round at the largest limit spends its budget on
/// whatever big callees come first in the program, and on nisaba's regex kernel it then never reaches
/// the hot loop's helpers, running 61% more instructions than the default link. A speed round splices
/// nothing into a caller past [`LINKED_SPEED_MAX_CALLER`] instructions (#2833). Step 2 stays as it is:
/// after the rounds, every optional pass saves 0.1% of the kernel's instructions and takes hexer's link
/// from 18 s to 4–5 minutes.
///
/// Reverse postorder matters to fuel: INVARIANTS #9 charges it per taken back edge, and every engine
/// reads a back edge off the block indices, as a branch to an equal-or-earlier block. In reverse
/// postorder that is a loop's back edge. In a producer's own order it is often an ordinary join
/// placed before the arms that branch to it, as leng places an `if`'s, and every engine then pays a
/// fuel check there for no loop (#2147: 63% of hexer's checks).
///
/// Step 2 folds no float or vector op ([`OptConfig::floats`]), so a host linker and an in-guest one
/// (whose temen-opt is built without `libm-floats`) still produce the same module, which the
/// self-hosted lane's fixed point requires. By default it runs none of the optional passes (SCCP, CSE,
/// memory forwarding, jump threading): on nimony's `hexer` they take four times as long and save 0.1%
/// more instructions.
pub fn optimize_linked(m: &Module, opt: LinkOpt) -> Module {
    let local = block_local(m);
    let mut out = inline_round(&local, LINKED_MAX_CALLEE, usize::MAX);
    if opt == LinkOpt::Speed {
        let mut max_callee = LINKED_MAX_CALLEE;
        while max_callee < LINKED_SPEED_MAX_CALLEE {
            max_callee = (2 * max_callee).min(LINKED_SPEED_MAX_CALLEE);
            out = inline_round(&out, max_callee, LINKED_SPEED_MAX_CALLER);
        }
    }
    let cfg = OptConfig {
        floats: false,
        ..OptConfig::none()
    };
    let fn_results: Vec<usize> = out.funcs.iter().map(|f| f.results.len()).collect();
    let mut changed = vec![false; out.funcs.len()];
    for (f, changed) in out.funcs.iter_mut().zip(&mut changed) {
        let g = optimize_func_with(f, &fn_results, &out.imports, &out.types, &cfg);
        *changed = g != *f;
        *f = g;
    }
    out.debug_info = out
        .debug_info
        .as_ref()
        .and_then(|d| drop_stale_debug(d, &changed));
    out.raise();
    out.fold_immediates();
    out
}

/// The largest callee a default link inlines ([`LinkOpt::Default`]). On nimony's `hexer` (#2147), with
/// the cleanup that follows, a limit of 12 runs 1.2% fewer instructions than 6 and 24 no fewer than
/// 12, but at 12 the program is 18% larger and Cranelift compiles it 19% slower.
pub const LINKED_MAX_CALLEE: usize = 6;

/// The largest callee a speed link inlines ([`LinkOpt::Speed`], #2816): four doublings of
/// [`LINKED_MAX_CALLEE`]. On nisaba's regex kernel the default link runs 1,354 M instructions a
/// search, the rounds to 48 run 1,045 M, and the rounds to 96 run 898 M. Rounds on to 200 or 400 save
/// 0.2% more and make the program 1.8× or 3.4× as large.
pub const LINKED_SPEED_MAX_CALLEE: usize = 96;

/// The largest a speed link lets a caller grow ([`LinkOpt::Speed`], #2833). A splice is rescanned and
/// later rounds inline into the copies earlier ones made, so without a limit a DAG of small callees
/// unfolds into one caller, a copy at every path, as far as each round's budget goes. In unir's store
/// unit two functions grew from 368 and 269 instructions to 494,265 and 88,032: that program took
/// 159 s to link and 35 s to start on Cranelift, and `hexer`'s speed link did not finish in 12
/// minutes. With the limit they link in 5.8 s and 13.6 s. At 65,536 they took 44 s and over 6
/// minutes, because an in-place splice rebuilds its whole block. nisaba's regex and transform
/// kernels, whose largest function is 1,752 instructions, link byte for byte as without it. A
/// function already past the limit, as `hexer`'s `evalImpl` (8,869), takes no more inlining.
pub const LINKED_SPEED_MAX_CALLER: usize = 8_192;

/// One round of [`optimize_linked`]'s inlining: direct callees of at most `max_callee` instructions,
/// until half the program's size — floored at `max_callee` so small self-contained modules are not
/// starved of inlining an eligible callee (#1391) — has been spliced, into callers of at most
/// `max_caller`. At the default's limit the budget only bounds a pathological cycle; at a speed
/// link's it also bounds how much the program grows.
fn inline_round(m: &Module, max_callee: usize, max_caller: usize) -> Module {
    let size: usize = m
        .funcs
        .iter()
        .flat_map(|f| &f.blocks)
        .map(|b| b.insts.len())
        .sum();
    let limits = interproc::InlineLimits {
        max_callee,
        budget: (size / 2).max(max_callee),
        max_caller,
    };
    interproc::inline_calls_with(m, limits)
}

/// `d` without the positional entries of the functions marked in `stale`, whose code changed, so their
/// `(block, inst)` locations and variable locations no longer point at what they described. What is
/// keyed by function index alone (names) or by no position (files, types, blobs, globals) still
/// holds, provided the pass renumbered no function. `None` once nothing is left.
pub(crate) fn drop_stale_debug(
    d: &temen_ir::DebugInfo,
    stale: &[bool],
) -> Option<temen_ir::DebugInfo> {
    let is_stale = |f: u32| stale.get(f as usize).copied().unwrap_or(false);
    let kept = temen_ir::DebugInfo {
        locs: d
            .locs
            .iter()
            .filter(|l| !is_stale(l.func))
            .cloned()
            .collect(),
        vars: d
            .vars
            .iter()
            .filter(|v| !is_stale(v.func))
            .cloned()
            .collect(),
        ..d.clone()
    };
    (!kept.is_vacuous()).then_some(kept)
}

/// Drop blocks unreachable from the entry (block 0) and renumber the survivors, remapping
/// terminator targets. Every successor of a reachable block is itself reachable, so every
/// remapped target has a valid new index.
fn prune_unreachable(f: &mut Func) -> bool {
    let n = f.blocks.len();
    let mut reachable = vec![false; n];
    let mut stack = vec![0usize];
    if n > 0 {
        reachable[0] = true;
    }
    while let Some(b) = stack.pop() {
        for s in term_successors(f, &f.blocks[b].term) {
            let s = s as usize;
            if s < n && !reachable[s] {
                reachable[s] = true;
                stack.push(s);
            }
        }
    }
    if reachable.iter().all(|&r| r) {
        return false;
    }

    // old index → new index (only meaningful for reachable blocks).
    let mut map = vec![0u32; n];
    let mut next = 0u32;
    for (i, &live) in reachable.iter().enumerate() {
        if live {
            map[i] = next;
            next += 1;
        }
    }

    let mut kept = Vec::with_capacity(next as usize);
    for (i, mut b) in core::mem::take(&mut f.blocks).into_iter().enumerate() {
        if reachable[i] {
            remap_targets(&mut b.term, &mut f.edges, &map);
            kept.push(b);
        }
    }
    f.blocks = kept;
    true
}

// ---------------------------------------------------------------------------------------
// Stage 0.x: intra-block dead-value elimination.
// ---------------------------------------------------------------------------------------

/// Whether a dead instruction (no live results) is safe to **remove**. True only for the
/// ops that are *pure* or a pure *read* and *cannot trap* and have *no side effect*, so deleting one
/// changes nothing observable. Everything else — anything that can fault (loads, atomics, trapping
/// float→int, `self.get`), writes memory or state (stores, `gc.roots`), transfers control /
/// spawns / blocks (calls, `cap`/`cont`/`thread`/`memory.wait` ops, fences) — is **kept**. The safe
/// default falls out of the classification: a spurious effect only forgoes a removal, never changes
/// behavior.
///
/// This delegates to the single source of truth, [`temen_ir::Inst::effects`] (see `OPT.md` Phase 1a),
/// so the optimizer and every future pass share one purity oracle rather than each carrying its own
/// whitelist.
pub fn is_removable_if_dead(inst: &Inst) -> bool {
    inst.effects().removable_if_dead()
}

/// Remap **every value operand** of an instruction through `f`, in place — the renumbering
/// primitive the SSA/DCE/inlining passes rely on. Thin adapter over
/// [`temen_ir::Inst::for_each_operand_mut`] (which owns the exhaustive, wildcard-free operand
/// traversal beside `effects()`, #913). `FuncIdx` immediates (`RefFunc`/`ThreadSpawn::func`) are
/// *not* value operands and are left alone.
pub fn map_operands(
    inst: &mut Inst,
    vals: &mut [ValIdx],
    cap_calls: &mut [temen_ir::CapCall],
    f: &mut impl FnMut(ValIdx) -> ValIdx,
) {
    // Adapter over the single source of truth in temen-ir (#913): the exhaustive operand
    // traversal lives beside `Inst::effects`. Remapping is `for_each_operand_mut` with a
    // read-modify-write closure.
    inst.for_each_operand_mut(vals, cap_calls, &mut |v| *v = f(*v));
}

/// Remap every **value** operand of a terminator through `f` (the branch condition / table index,
/// all edge arguments, return / tail-call arguments). Block-index *targets* are untouched — those
/// are remapped separately by [`remap_targets`]. Thin adapter over
/// [`temen_ir::Terminator::for_each_operand_mut`], the sibling of `map_operands` (#913).
pub fn map_term_operands(
    t: &mut Terminator,
    vals: &mut [ValIdx],
    edges: &[temen_ir::Edge],
    f: &mut impl FnMut(ValIdx) -> ValIdx,
) {
    t.for_each_operand_mut(vals, edges, &mut |v| *v = f(*v));
}

/// Visit (read-only) every value operand of an instruction. Thin adapter over
/// [`temen_ir::Inst::for_each_operand`], the reading twin of `map_operands`' traversal (#913).
pub(crate) fn each_operand(
    inst: &Inst,
    vals: &[ValIdx],
    cap_calls: &[temen_ir::CapCall],
    mut visit: impl FnMut(ValIdx),
) {
    inst.for_each_operand(vals, cap_calls, &mut |v| visit(*v));
}

/// Remove dead values from every block: a backward liveness sweep marks every value used by a
/// kept instruction or the terminator, removable instructions whose results are all dead are
/// dropped, and the survivors are renumbered with every operand rewritten through the new map.
fn dce_func(
    f: &mut Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) -> bool {
    let mut changed = false;
    for bi in 0..f.blocks.len() {
        let nparams = f.blocks[bi].params.len() as u32;
        let span = f.blocks[bi].insts;

        // The first result index of each instruction, and the total value count of the block.
        let mut result_start: Vec<u32> = Vec::with_capacity(span.len());
        let mut next = nparams;
        for inst in &f.insts[span.range()] {
            result_start.push(next);
            next += inst.result_count(fn_results, imports, types) as u32;
        }
        let total = next as usize;

        // Liveness: terminator operands are roots; then sweep instructions back to front, keeping
        // any with a live result (or that is not removable) and propagating liveness to its operands.
        let mut live = vec![false; total];
        f.blocks[bi]
            .term
            .for_each_operand(&f.vals, &f.edges, &mut |&v| {
                live[v as usize] = true;
            });
        let mut keep = vec![false; span.len()];
        for i in (0..span.len()).rev() {
            let inst = &f.insts[span.start as usize + i];
            let rc = inst.result_count(fn_results, imports, types) as u32;
            let start = result_start[i];
            let any_live = (0..rc).any(|k| live[(start + k) as usize]);
            if any_live || !is_removable_if_dead(inst) {
                keep[i] = true;
                each_operand(inst, &f.vals, &f.cap_calls, |v| live[v as usize] = true);
            }
        }
        if keep.iter().all(|&k| k) {
            continue;
        }

        // Old → new value index. Params keep their indices; kept results pack down after them;
        // removed results have no new index (they are provably unused, so never looked up).
        let mut map: Vec<Option<u32>> = vec![None; total];
        for p in 0..nparams {
            map[p as usize] = Some(p);
        }
        let mut new_next = nparams;
        for (i, &start) in result_start.iter().enumerate() {
            let rc =
                f.insts[span.start as usize + i].result_count(fn_results, imports, types) as u32;
            if keep[i] {
                for k in 0..rc {
                    map[(start + k) as usize] = Some(new_next);
                    new_next += 1;
                }
            }
        }
        let lookup = |v: ValIdx| map[v as usize].expect("a live operand must have a new index");

        // Emit the survivors with operands (and the terminator) rewritten through the map.
        let mut insts = Vec::with_capacity(new_next as usize);
        for (i, ii) in span.range().enumerate() {
            if keep[i] {
                let mut inst = f.insts[ii];
                map_operands(&mut inst, &mut f.vals, &mut f.cap_calls, &mut |v| lookup(v));
                insts.push(inst);
            }
        }
        let mut term = f.blocks[bi].term;
        map_term_operands(&mut term, &mut f.vals, &f.edges, &mut |v| lookup(v));

        f.blocks[bi].insts = f.push_insts(&insts);
        f.blocks[bi].term = term;
        changed = true;
    }
    changed
}

// ---------------------------------------------------------------------------------------
// CFG cleanup: block merging + dead block-parameter elimination.
// ---------------------------------------------------------------------------------------

/// Total number of SSA values a block defines: its parameters plus every instruction result.
fn val_count(
    f: &Func,
    b: &Block,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) -> u32 {
    let mut n = b.params.len() as u32;
    for inst in f.insts_of(b) {
        n += inst.result_count(fn_results, imports, types) as u32;
    }
    n
}

/// Number of incoming edges to each block (counting multiplicity — a `br_table` listing a block
/// twice counts twice), so a count of exactly 1 means a single, unique predecessor edge.
fn pred_counts(f: &Func) -> Vec<u32> {
    let mut c = vec![0u32; f.blocks.len()];
    for b in &f.blocks {
        for s in term_successors(f, &b.term) {
            c[s as usize] += 1;
        }
    }
    c
}

/// Merge any block reached by exactly one edge — an unconditional `br` from its sole predecessor —
/// into that predecessor, to a fixpoint. The successor's parameters bind to the branch arguments
/// and its body/terminator are appended (operands renumbered). The entry block is never merged
/// away. This collapses the `br`-chains the specializer emits into straight-line code.
fn merge_blocks(
    f: &mut Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) -> bool {
    let mut merged = false;
    loop {
        let preds = pred_counts(f);
        // Find a predecessor `a` whose terminator is an unconditional `br` to a mergeable `b`.
        let mut found = None;
        for (a, blk) in f.blocks.iter().enumerate() {
            if let Terminator::Br { target, .. } = blk.term {
                let b = target as usize;
                if b != a && b != 0 && preds[b] == 1 {
                    found = Some((a, b));
                    break;
                }
            }
        }
        let (a, b) = match found {
            Some(pair) => pair,
            None => return merged,
        };

        // Pull what we need out of both blocks before mutating.
        let args: Vec<ValIdx> = match f.blocks[a].term {
            Terminator::Br { args, .. } => f.vals(args).to_vec(),
            _ => unreachable!("selected block must end in `br`"),
        };
        let base = val_count(f, &f.blocks[a], fn_results, imports, types);
        let nparams_b = f.blocks[b].params.len() as u32;
        let a_span = f.blocks[a].insts;
        let b_span = f.blocks[b].insts;
        let b_term = f.blocks[b].term;

        // Remap a B-local value: a parameter becomes the matching branch argument; an instruction
        // result moves to a fresh index appended after A's existing values.
        let remap = |v: ValIdx| -> ValIdx {
            if v < nparams_b {
                args[v as usize]
            } else {
                base + (v - nparams_b)
            }
        };

        let mut combined: Vec<Inst> = Vec::with_capacity(a_span.len() + b_span.len());
        combined.extend_from_slice(&f.insts[a_span.range()]);
        for ii in b_span.range() {
            let mut inst = f.insts[ii];
            map_operands(&mut inst, &mut f.vals, &mut f.cap_calls, &mut |v| remap(v));
            combined.push(inst);
        }
        let mut term = b_term;
        map_term_operands(&mut term, &mut f.vals, &f.edges, &mut |v| remap(v));
        f.blocks[a].insts = f.push_insts(&combined);
        f.blocks[a].term = term;

        remove_block(f, b);
        merged = true;
    }
}

/// Remove block `b` and renumber the surviving blocks' terminator targets. Nothing references `b`
/// at the call site (its sole predecessor has just absorbed it).
fn remove_block(f: &mut Func, b: usize) {
    let old_len = f.blocks.len();
    f.blocks.remove(b);
    let map: Vec<u32> = (0..old_len)
        .map(|i| if i > b { (i - 1) as u32 } else { i as u32 })
        .collect();
    for blk in f.blocks.iter_mut() {
        remap_targets(&mut blk.term, &mut f.edges, &map);
    }
}

/// Drop every block parameter no path carries to a use, and its argument on every edge — the one
/// pass the "locals as block parameters" frontends need too, so it lives in temen-ir
/// ([`temen_ir::prune_block_params`]); the fixpoint runs its per-function form.
fn drop_dead_params(
    f: &mut Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) -> bool {
    let before: usize = f.blocks.iter().map(|b| b.params.len()).sum();
    if before == f.blocks.first().map_or(0, |b| b.params.len()) {
        return false;
    }
    f.shift_blocks_to_flat(fn_results, imports, types);
    temen_ir::prune_dead_block_params(f, fn_results, imports, types);
    f.shift_blocks_to_local(fn_results, imports, types);
    let after: usize = f.blocks.iter().map(|b| b.params.len()).sum();
    after != before
}

// ---------------------------------------------------------------------------------------
// Jump threading (OPT.md Phase 2): thread an edge through an empty conditional forwarder.
// ---------------------------------------------------------------------------------------

/// The constants a block defines, indexed by block-local value: parameters are unknown, and each
/// single-result instruction contributes its literal value (after folding, every folded op has
/// become a `const`). This is the same seeding as [`fold_func`], minus the folding — it runs after
/// `fold_func` in the fixpoint, so operands are already materialized where they can be.
pub(crate) fn block_consts(
    f: &Func,
    b: &Block,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) -> Vec<Option<Known>> {
    let mut known: Vec<Option<Known>> = vec![None; b.params.len()];
    for inst in f.insts_of(b) {
        let rc = inst.result_count(fn_results, imports, types);
        if rc == 1 {
            known.push(const_value(inst));
        } else {
            for _ in 0..rc {
                known.push(None);
            }
        }
    }
    known
}

/// If out-edge `(target, args)` reaches an **empty conditional forwarder** — a block with no
/// instructions whose terminator is a `br_if`/`br_table` on one of its own parameters — and the
/// value the predecessor passes for that selector parameter is a known constant, resolve the
/// forwarder's branch and return the edge that skips it: the resolved target, with its arguments
/// mapped back through `args` to values valid in the predecessor.
///
/// Sound because the forwarder has **no instructions** (no side effects, no defs): entering it only
/// selects a branch from a parameter, so threading the predecessor straight to the resolved target
/// with the same argument values is observationally identical. Since the forwarder defines nothing,
/// every value its terminator names is a parameter index `j`, which binds to `args[j]` on this edge.
fn thread_edge(
    target: u32,
    args: &[ValIdx],
    f: &Func,
    q_consts: &[Option<Known>],
) -> Option<(u32, Vec<ValIdx>)> {
    let b = &f.blocks[target as usize];
    if !b.insts.is_empty() {
        return None; // only empty forwarders: nothing to clone into the predecessor
    }
    // Resolve the forwarder's branch using the constant the predecessor passes for its selector.
    let (rt, rargs): (u32, &[ValIdx]) = match b.term {
        Terminator::BrIf {
            cond,
            then_blk,
            then_args,
            else_blk,
            else_args,
        } => {
            let sel = cond as usize;
            if sel >= args.len() {
                return None;
            }
            let c = get(q_consts, args[sel]).and_then(Known::as_i32)?;
            if c != 0 {
                (then_blk, f.vals(then_args))
            } else {
                (else_blk, f.vals(else_args))
            }
        }
        Terminator::BrTable {
            idx,
            targets,
            default,
        } => {
            let sel = idx as usize;
            if sel >= args.len() {
                return None;
            }
            let c = get(q_consts, args[sel]).and_then(Known::as_i32)?;
            let entry = f
                .edges(targets)
                .get(c as u32 as usize)
                .copied()
                .unwrap_or(default);
            (entry.0, f.vals(entry.1))
        }
        _ => return None,
    };
    if rt == target {
        return None; // the forwarder branches to itself — leave it for prune/merge
    }
    // The forwarder defines nothing, so each resolved-edge argument is a forwarder-parameter index;
    // map it back through `args` to the value the predecessor passes for that parameter.
    let mut mapped = Vec::with_capacity(rargs.len());
    for &v in rargs {
        if (v as usize) >= args.len() {
            return None;
        }
        mapped.push(args[v as usize]);
    }
    Some((rt, mapped))
}

/// Redirect every out-edge of `term` that threads through an empty conditional forwarder
/// ([`thread_edge`]), keeping the terminator's kind; returns `None` if no edge threaded.
fn redirect_edges(
    f: &mut Func,
    term: Terminator,
    q_consts: &[Option<Known>],
) -> Option<Terminator> {
    match term {
        Terminator::Br { target, args } => {
            let (t, a) = thread_edge(target, f.vals(args), f, q_consts)?;
            let span = f.push_vals(&a);
            Some(Terminator::Br {
                target: t,
                args: span,
            })
        }
        Terminator::BrIf {
            cond,
            then_blk,
            then_args,
            else_blk,
            else_args,
        } => {
            let tr = thread_edge(then_blk, f.vals(then_args), f, q_consts);
            let er = thread_edge(else_blk, f.vals(else_args), f, q_consts);
            if tr.is_none() && er.is_none() {
                return None;
            }
            let (tt, ta) = match tr {
                Some((t, a)) => (t, f.push_vals(&a)),
                None => (then_blk, then_args),
            };
            let (et, ea) = match er {
                Some((t, a)) => (t, f.push_vals(&a)),
                None => (else_blk, else_args),
            };
            Some(Terminator::BrIf {
                cond,
                then_blk: tt,
                then_args: ta,
                else_blk: et,
                else_args: ea,
            })
        }
        Terminator::BrTable {
            idx,
            targets,
            default,
        } => {
            let mut any = false;
            let orig_edges: Vec<temen_ir::Edge> = f.edges(targets).to_vec();
            let mut threaded_targets = Vec::with_capacity(orig_edges.len());
            for e in orig_edges {
                if let Some((t, a)) = thread_edge(e.0, f.vals(e.1), f, q_consts) {
                    any = true;
                    threaded_targets.push((t, f.push_vals(&a)));
                } else {
                    threaded_targets.push(e);
                }
            }
            let new_default =
                if let Some((t, a)) = thread_edge(default.0, f.vals(default.1), f, q_consts) {
                    any = true;
                    (t, f.push_vals(&a))
                } else {
                    default
                };
            if !any {
                return None;
            }
            let new_targets = f.push_edges(&threaded_targets);
            Some(Terminator::BrTable {
                idx,
                targets: new_targets,
                default: new_default,
            })
        }
        _ => None,
    }
}

/// Jump threading: redirect edges that reach an empty conditional forwarder with a constant selector
/// straight to the resolved target — the classic correlated-branch simplification (`if c { … } ;
/// if c { … }`) that SCCP cannot catch, because the forwarder's selector parameter is a *different*
/// constant on each incoming edge (so its meet is not constant). Analysis reads the original blocks;
/// the surrounding fixpoint's prune/merge then cleans up any forwarder left with no predecessors, and
/// re-runs threading so multi-hop chains collapse a hop per iteration.
fn jump_thread(
    f: &mut Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) -> bool {
    let consts: Vec<Vec<Option<Known>>> = f
        .blocks
        .iter()
        .map(|b| block_consts(f, b, fn_results, imports, types))
        .collect();
    let mut updates: Vec<(usize, Terminator)> = Vec::new();
    for (q, q_consts) in consts.iter().enumerate() {
        let term = f.blocks[q].term;
        if let Some(nt) = redirect_edges(f, term, q_consts) {
            updates.push((q, nt));
        }
    }
    if updates.is_empty() {
        return false;
    }
    for (q, nt) in updates {
        f.blocks[q].term = nt;
    }
    true
}

#[cfg(test)]
mod pic_reloc_tests {
    use super::*;
    use temen_ir::{Data, DataFuncref, DataPtr, DataPtrTarget, Export, Memory, ValType};

    #[test]
    fn optimize_linked_preserves_pic_relocations_and_tls() {
        let mut f0 = Func::new(vec![], vec![ValType::I64]);
        let call = f0.call(1, &[]);
        let ret0 = f0.ret(&[0]);
        f0.push_block(0, &[], &[call], ret0);

        let mut f1 = Func::new(vec![], vec![ValType::I64]);
        let ret1 = f1.ret(&[0]);
        f1.push_block(0, &[], &[Inst::ConstI64(42)], ret1);

        let mut m = Module {
            memory: Some(Memory { size_log2: 18 }),
            data: vec![
                Data {
                    offset: 65536,
                    readonly: false,
                    bytes: vec![0u8; 16],
                },
                Data {
                    offset: 65552,
                    readonly: true,
                    bytes: b"hello".to_vec(),
                },
            ],
            data_ptrs: vec![DataPtr {
                at: 65536,
                tls: false,
                target: DataPtrTarget::SelfOff(65552),
            }],
            data_funcrefs: vec![DataFuncref {
                at: 65544,
                name: "ext_cb".into(),
            }],
            tls: vec![Data {
                offset: 0,
                readonly: false,
                bytes: vec![1, 0, 0, 0, 0, 0, 0, 0],
            }],
            funcs: vec![f0, f1],
            exports: vec![Export {
                name: "entry".into(),
                func: 0,
            }],
            ..Module::default()
        };
        let orig_ptrs = m.data_ptrs.clone();
        let orig_funcrefs = m.data_funcrefs.clone();
        let orig_tls = m.tls.clone();
        for opt in [LinkOpt::Default, LinkOpt::Speed] {
            let out = optimize_linked(&m, opt);
            assert_eq!(out.data_ptrs, orig_ptrs, "data_ptrs dropped at {opt:?}");
            assert_eq!(
                out.data_funcrefs, orig_funcrefs,
                "data_funcrefs dropped at {opt:?}"
            );
            assert_eq!(out.tls, orig_tls, "tls dropped at {opt:?}");
        }
        // Also verify direct `optimize_module` preserves all three.
        let out = optimize_module(&m);
        assert_eq!(out.data_ptrs, orig_ptrs);
        assert_eq!(out.data_funcrefs, orig_funcrefs);
        assert_eq!(out.tls, orig_tls);
        m.data_ptrs.clear();
    }

    #[test]
    fn optimize_linked_speed_inlines_eligible_callee_in_small_module_1391() {
        use temen_ir::{BinOp, CmpOp, IntTy};
        // Small module (~28 insts total) calling a 26-inst multi-block callee (<= 96, > 28/2).
        // Previously `budget: size / 2` (14) starved `LinkOpt::Speed` from inlining it at all.
        let mut caller = Func::new(vec![ValType::I64], vec![ValType::I64]);
        let c = caller.call(1, &[0]);
        let ret = caller.ret(&[1]);
        caller.push_block(0, &[ValType::I64], &[c], ret);

        let mut callee = Func::new(vec![ValType::I64], vec![ValType::I64]);
        // Build a 3-block callee with 26 pure instructions (fits LINKED_SPEED_MAX_CALLEE = 96).
        let mut b0_insts = vec![Inst::ConstI64(1)];
        let mut prev = 0u32;
        for _ in 0..24 {
            b0_insts.push(Inst::IntBin {
                ty: IntTy::I64,
                op: BinOp::Add,
                a: prev,
                b: 1,
            });
            prev = b0_insts.len() as u32;
        }
        let cond = Inst::IntCmp {
            ty: IntTy::I64,
            op: CmpOp::Eq,
            a: prev,
            b: 1,
        };
        let cond_v = (b0_insts.len() + 1) as u32;
        b0_insts.push(cond);
        let br = callee.br_if(cond_v, 1, &[prev], 2, &[prev]);
        callee.push_block(0, &[ValType::I64], &b0_insts, br);
        let r1 = callee.ret(&[0]);
        callee.push_block(0, &[ValType::I64], &[], r1);
        let r2 = callee.ret(&[0]);
        callee.push_block(0, &[ValType::I64], &[], r2);

        let m = Module {
            funcs: vec![caller, callee],
            exports: vec![Export {
                name: "entry".into(),
                func: 0,
            }],
            ..Module::default()
        };
        temen_verify::verify_module(&m).expect("input verifies");
        let out = optimize_linked(&m, LinkOpt::Speed);
        temen_verify::verify_module(&out).expect("output verifies");
        let has_call = out.funcs[0].blocks.iter().any(|b| {
            out.funcs[0]
                .insts_of(b)
                .iter()
                .any(|i| matches!(i, Inst::Call { .. }))
        });
        assert!(
            !has_call,
            "LinkOpt::Speed must inline a 26-inst multi-block callee even in a small module"
        );
    }
}
