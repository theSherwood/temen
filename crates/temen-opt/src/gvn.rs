//! Global value numbering / CSE (see `OPT.md` Phase 2) — the first pass that moves a value **across**
//! block boundaries, and so the first consumer of the internal SSA form's cross-block-use lowering.
//!
//! The trick block-local SSA forces: two blocks never share an operand value-id (a value is used only
//! in its defining block, §3), so plain "same op + same operands" matching is inert across blocks.
//! GVN therefore computes **value-number congruence** — a block parameter is congruent to the value
//! passed to it when *every* predecessor passes a congruent value — iterated to a fixpoint. That makes
//! a recomputation in a join block congruent to the original even though its operands are fresh
//! parameters, which is exactly the redundancy `merge_blocks` + `local_cse` cannot reach (they only
//! collapse single-predecessor chains; GVN handles multi-predecessor joins / diamonds).
//!
//! A value `v` congruent to a value `L` whose definition **dominates** `v` is redundant — `L`'s value
//! reaches `v` on every path — so `v`'s uses are rewritten to `L`. Since `L` is not directly nameable
//! in `v`'s block, GVN makes it available by **threading it through block parameters** (SSA's "read a
//! variable at a block" construction), sound precisely because `L` dominates `v`. New parameters are
//! typed with the verifier's own `func_value_types`, so the threaded IR re-verifies.
//!
//! Only **pure** instructions (Phase 1a effects table) get a shared value number; a load/atomic/call
//! keeps a unique number (it may trap, read changing memory, or have effects). Runs before the
//! per-function cleanup, which DCEs the dead duplicate defs and drops any now-unused parameter.
//! Untrusted-for-escape like the rest: output re-verified.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use temen_ir::Func;
use temen_verify::func_value_types;

use crate::cfg::Cfg;
use crate::ssa::{from_ssa, to_ssa, Def, Value};
use crate::thread::{dominates, Threader};
use crate::{map_operands, map_term_operands};

/// Run global value numbering / CSE on a function. `funcs` and `imports` are only for
/// `func_value_types` (call result types). Semantics-preserving; meant to be followed by the
/// ordinary cleanup, which removes the dead duplicate definitions and any parameter this pass
/// leaves unused.
pub fn gvn(
    f: &Func,
    funcs: &[Func],
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
) -> Func {
    let fn_results: Vec<usize> = funcs.iter().map(|fu| fu.results.len()).collect();
    let mut s = to_ssa(f, &fn_results, imports, types);
    let nblocks = s.func.blocks.len();
    let nvals = s.num_values as usize;
    if nblocks == 0 || nvals == 0 {
        return from_ssa(&s);
    }

    // Per-value types, already flat in global SSA order, from the verifier's own typing.
    let gtype = func_value_types(f, funcs, imports, types);

    let cfg = Cfg::new(f);
    let idom = cfg.dominators();
    let rpo = cfg.rpo();

    // def_block[v] and the per-instruction result values.
    let mut def_block = vec![0u32; nvals];
    for (v, d) in s.defs.iter().enumerate() {
        def_block[v] = match d {
            Def::Param { block, .. } => *block,
            Def::Result { block, .. } => *block,
        };
    }
    let mut inst_results: Vec<Vec<Vec<Value>>> = Vec::with_capacity(nblocks);
    for (b, blk) in s.func.blocks.iter().enumerate() {
        let insts = s.func.insts_of(blk);
        let mut per_inst = Vec::with_capacity(insts.len());
        let mut slot = blk.params.len();
        for inst in insts {
            let rc = inst.result_count(&fn_results, imports, types);
            per_inst.push(s.values[b][slot..slot + rc].to_vec());
            slot += rc;
        }
        inst_results.push(per_inst);
    }

    // Value-number congruence (shared with LICM): congruent values share a number, which is what makes
    // a join recomputation match the original even though its operands are fresh block parameters.
    let vn = crate::vn::value_numbers(&s, &cfg, &fn_results, imports, types);

    // Values produced by a constant instruction — never threaded as CSE representatives (below).
    let mut const_valued = vec![false; nvals];
    for (b, blk) in s.func.blocks.iter().enumerate() {
        let mut slot = blk.params.len();
        for inst in s.func.insts_of(blk) {
            let rc = inst.result_count(&fn_results, imports, types);
            if rc == 1 && crate::const_value(inst).is_some() {
                const_valued[s.values[b][slot] as usize] = true;
            }
            slot += rc;
        }
    }

    // ---- Redundancy: replace a value with a congruent one whose definition dominates it. Processing
    // in RPO, the first value of each VN becomes its leader; a later congruent value it dominates is
    // rewritten to it (threaded across blocks as needed). Leaders are never rewritten, so no chains.
    let mut replaced: BTreeMap<Value, Value> = BTreeMap::new();
    let mut leader: BTreeMap<u32, Value> = BTreeMap::new();
    let mut threader = Threader {
        s: &mut s,
        preds: &cfg.preds,
        gtype,
        avail: BTreeMap::new(),
    };
    // Only *instruction results* are candidates — replacing a redundant computation is the win;
    // rewriting a parameter (which merely carries a value already threaded to it) is pointless churn.
    // Parameters still received value numbers above, which is what makes the join recomputations
    // congruent in the first place.
    for &b in &rpo {
        for results in &inst_results[b as usize] {
            for &v in results {
                // A constant is free to rematerialize, so replacing it with a *threaded* dominating
                // constant is pure overhead (new block params on every edge between) — the same cost model
                // `licm` uses. It also matters for de-relooping: a relooper's dispatch selector is a local
                // constant at each predecessor; threading it into a parameter hides it from `jump_thread`,
                // which needs the local constant to resolve the dispatch `br_table` and recover the
                // (TEMEN-legal) irreducible CFG. Leave constants in place.
                if const_valued[v as usize] {
                    continue;
                }
                let k = vn[v as usize];
                match leader.get(&k) {
                    Some(&l)
                        if l != v
                            && dominates(&idom, def_block[l as usize], def_block[v as usize]) =>
                    {
                        let rep = threader.make_available(
                            l,
                            def_block[l as usize],
                            def_block[v as usize],
                        );
                        replaced.insert(v, rep);
                    }
                    _ => {
                        leader.insert(k, v);
                    }
                }
            }
        }
    }

    // Rewrite every use to its representative (dead duplicate defs are cleaned by the fixpoint).
    let find = |v: Value| -> Value { replaced.get(&v).copied().unwrap_or(v) };
    let func = &mut threader.s.func;
    for bi in 0..func.blocks.len() {
        let span = func.blocks[bi].insts;
        for ii in span.range() {
            let mut inst = func.insts[ii];
            map_operands(&mut inst, &mut func.vals, &mut func.cap_calls, &mut |o| {
                find(o)
            });
            func.insts[ii] = inst;
        }
        let mut term = func.blocks[bi].term;
        map_term_operands(&mut term, &mut func.vals, &func.edges, &mut |o| find(o));
        func.blocks[bi].term = term;
    }

    from_ssa(&s)
}
