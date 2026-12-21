//! The optimizer's internal **conventional SSA** form (see `OPT.md` Phase 1c).
//!
//! The wire IR is *block-local* SSA: within a block, values are indexed `0..k` (params first, then
//! one per instruction result), and operands may name only earlier same-block indices — cross-block
//! dataflow flows exclusively through block parameters, which already act as phis (§3). That
//! discipline keeps the verifier a linear pass, but it is hostile to global passes (GVN, LICM, SCCP)
//! that must track a value across block boundaries.
//!
//! So the optimizer converts each function into this **function-global** form: the same CFG and the
//! same instructions, but every operand is a global [`Value`] id, and each id has a single recorded
//! definition site ([`Def`]). Block parameters stay as the phis they already are. Passes run here,
//! then [`from_ssa`] lowers back to block-local indices.
//!
//! **The round-trip is the identity.** [`to_ssa`] is a pure renaming (local→global) and [`from_ssa`]
//! its exact inverse (global→local), so `from_ssa(to_ssa(f)) == f` for every function — the boundary
//! is lossless before any pass touches it. That invariant is the Phase 1c deliverable, pinned by the
//! `ssa_roundtrip` unit tests and the `opt_ssa_roundtrip` fuzz target. (A pass that introduces a
//! *cross-block* use — a value referenced in a block other than its definition's — will need
//! `from_ssa` to thread it through block parameters; that lowering extension lands with the first
//! such pass in Phase 2. Today every value is used only within its defining block, so lowering is a
//! straight renaming.)

use crate::{map_operands, map_term_operands};
use alloc::vec;
use alloc::vec::Vec;
use temen_ir::Func;

/// A function-global SSA value id — the internal form's currency, versus the wire IR's block-local
/// [`temen_ir::ValIdx`].
pub type Value = u32;

/// Where a global [`Value`] is defined.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Def {
    /// A block parameter (a phi): the `param`-th parameter of `block`. Its incoming values are the
    /// matching edge args of each predecessor.
    Param { block: u32, param: u32 },
    /// The `result`-th result of the `inst`-th instruction of `block`.
    Result { block: u32, inst: u32, result: u32 },
}

/// A function in the optimizer's internal SSA form: wraps [`Func`] (carrying all flat pools) plus
/// the optimizer's `values`/`defs` metadata. Produced by [`to_ssa`], lowered by [`from_ssa`].
#[derive(Clone, PartialEq, Debug)]
pub struct SsaFunc {
    pub func: Func,
    /// `values[b]` = the global ids of block `b`'s local slots, in wire order (parameters first, then
    /// each instruction's results). The renaming table `from_ssa` inverts.
    pub values: Vec<Vec<Value>>,
    /// `defs[v]` = the definition site of global value `v`. `defs.len() == num_values`.
    pub defs: Vec<Def>,
    /// Total number of global values.
    pub num_values: u32,
}

/// Build the optimizer's `SsaFunc` metadata (`values` and `defs`) from a function-flat SSA [`Func`].
/// Because [`Func`] is already function-flat SSA (`#3496`), operands are already global [`Value`]
/// ids — no operand rewriting is needed.
pub fn to_ssa(
    f: &Func,
    fn_results: &[usize],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) -> SsaFunc {
    let mut values: Vec<Vec<Value>> = Vec::with_capacity(f.blocks.len());
    let mut defs: Vec<Def> = Vec::new();
    let mut next: Value = 0;
    for (b, blk) in f.blocks.iter().enumerate() {
        let insts = f.insts_of(blk);
        let mut local: Vec<Value> = Vec::with_capacity(blk.params.len() + insts.len());
        for p in 0..blk.params.len() {
            local.push(next);
            defs.push(Def::Param {
                block: b as u32,
                param: p as u32,
            });
            next += 1;
        }
        for (ii, inst) in insts.iter().enumerate() {
            for r in 0..inst.result_count(fn_results, imports, types) {
                local.push(next);
                defs.push(Def::Result {
                    block: b as u32,
                    inst: ii as u32,
                    result: r as u32,
                });
                next += 1;
            }
        }
        values.push(local);
    }

    SsaFunc {
        func: f.clone(),
        values,
        defs,
        num_values: next,
    }
}

/// Compact the optimizer's internal [`SsaFunc`] back to canonical dense function-flat SSA [`Func`].
/// The exact inverse of [`to_ssa`] on an untransformed function, so `from_ssa(to_ssa(f)) == f`.
pub fn from_ssa(s: &SsaFunc) -> Func {
    let mut inv = vec![u32::MAX; s.num_values as usize];
    let mut next_flat: u32 = 0;
    for vals in &s.values {
        for &glob in vals {
            inv[glob as usize] = next_flat;
            next_flat += 1;
        }
    }
    let mut out = s.func.clone();
    out.compact();
    for bi in 0..out.blocks.len() {
        let span = out.blocks[bi].insts;
        for ii in span.range() {
            let mut inst = out.insts[ii];
            map_operands(&mut inst, &mut out.vals, &mut out.cap_calls, &mut |glob| {
                inv[glob as usize]
            });
            out.insts[ii] = inst;
        }
        let mut term = out.blocks[bi].term;
        map_term_operands(&mut term, &mut out.vals, &out.edges, &mut |glob| {
            inv[glob as usize]
        });
        out.blocks[bi].term = term;
    }
    out
}
