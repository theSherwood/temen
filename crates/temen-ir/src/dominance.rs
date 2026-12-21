//! Converting a function between block-local form and dominance form (#2454, #3496, DESIGN.md §3a).
//!
//! SSA values are numbered function-flat in block order (`#3496`). In dominance form, a block
//! directly references any value defined in a dominating ancestor block (`b.parent` dominance
//! certificate) with zero capture tables and zero edge-arg threading. In block-local form, every
//! operand in block `b` is defined in block `b` (all cross-block values are threaded as block
//! parameters and every `b.parent == 0`), which is still used by passes that split a function into
//! independent sub-functions (e.g. `temen-wasm-jit` split compilation).
//!
//! [`Func::localize`] converts to block-local form.
//! [`Func::raise`] converts to dominance form: a param that only forwards one value
//! ([`Func::forwards`]) is substituted directly with that value and dropped along with its edge
//! arguments. Both report where each block and value went ([`Moves`]), so debug info can follow.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use crate::cfg::{successors, Cfg};
use crate::{
    Block, BlockIdx, DebugInfo, Func, FuncIdx, Import, Module, SsaLoc, Terminator, TypeEntry,
    ValIdx, ValType, VarLoc,
};

/// Where each block and each flat SSA value went when a pass renumbered a function.
/// Empty when nothing moved.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Moves {
    /// New index of each old block, or `None` when the pass dropped it.
    block_to: Vec<Option<BlockIdx>>,
    /// New flat [`ValIdx`] of each old flat [`ValIdx`], or `None` when it is gone.
    val_to: Vec<Option<ValIdx>>,
}

impl Moves {
    /// Construct a `Moves` map from old-block → new-block and old-flat-val → new-flat-val tables.
    pub(crate) fn new(block_to: Vec<Option<BlockIdx>>, val_to: Vec<Option<ValIdx>>) -> Moves {
        Moves { block_to, val_to }
    }

    /// Whether the pass moved nothing.
    pub fn is_empty(&self) -> bool {
        self.block_to.is_empty() && self.val_to.is_empty()
    }

    /// Where old flat value `v` went, or `None` when it is gone.
    pub fn val(&self, v: ValIdx) -> Option<ValIdx> {
        match self.val_to.get(v as usize) {
            Some(&nv) => nv,
            None => Some(v),
        }
    }

    /// Where old `(block, value)` went, or `None` when either the block or value is gone.
    pub fn value(&self, b: BlockIdx, v: ValIdx) -> Option<(BlockIdx, ValIdx)> {
        let to_b = match self.block_to.get(b as usize) {
            Some(&nb) => nb?,
            None => b,
        };
        let to_v = self.val(v)?;
        Some((to_b, to_v))
    }

    /// Re-point function `func`'s block- and value-keyed debug info at where the pass moved them,
    /// so a debugger reads the variable it read before.
    pub fn remap_debug(&self, di: &mut DebugInfo, func: FuncIdx) {
        if self.is_empty() {
            return;
        }
        di.locs.retain_mut(|l| {
            if l.func != func {
                return true;
            }
            match self.block_to.get(l.block as usize) {
                Some(&Some(to)) => {
                    l.block = to;
                    true
                }
                Some(&None) => false,
                None => true,
            }
        });
        let remap = |locs: &mut Vec<SsaLoc>| {
            locs.retain_mut(|l| match self.value(l.block, l.value) {
                Some((b, v)) => {
                    l.block = b;
                    l.value = v;
                    true
                }
                None => false,
            });
        };
        for var in di.vars.iter_mut().filter(|v| v.func == func) {
            match &mut var.loc {
                VarLoc::Ssa { value } => match self.val(*value) {
                    Some(nv) => *value = nv,
                    None => var.loc = VarLoc::SsaList(Vec::new()),
                },
                VarLoc::SsaList(locs) => remap(locs),
                VarLoc::WindowVia { base, .. } => remap(base),
                _ => {}
            }
        }
    }
}

/// Cross-block SSA definitions and where each is live across blocks ([`Func::captured`]).
///
/// [`Func::localize`] threads every cross-block definition as a block param through the blocks
/// where it is live; `temen-wasm-jit` keeps each in a wasm local and queries liveness across calls.
#[derive(Clone, Debug, Default)]
pub struct Captured {
    /// Sorted, unique flat [`ValIdx`]es that are referenced outside their defining block.
    /// Each cross-block definition is numbered `0..def.len()` by its index here.
    pub def: Vec<ValIdx>,
    /// Defining block of each entry in `def` (`def_blk.len() == def.len()`).
    pub def_blk: Vec<BlockIdx>,
    /// Where each block's definitions start in `def`, and where the last block's end.
    first: Vec<usize>,
    /// Which definitions are live at each block's entry, `words` bits per block.
    live: Vec<u64>,
    words: usize,
}

impl Captured {
    /// Whether no value is referenced outside its defining block.
    pub fn is_empty(&self) -> bool {
        self.def.is_empty()
    }

    /// The numbers of the cross-block definitions block `b` holds.
    pub fn defined_in(&self, b: usize) -> Range<usize> {
        match self.first.get(b..b + 2) {
            Some(&[lo, hi]) => lo..hi,
            _ => 0..0,
        }
    }

    /// The cross-block definition id of flat value `v`, or `None` when nothing outside its
    /// defining block reads it.
    pub fn id(&self, v: ValIdx) -> Option<usize> {
        self.def.binary_search(&v).ok()
    }

    /// The cross-block definitions live at block `b`'s entry, in increasing number.
    pub fn live_in(&self, b: usize) -> impl Iterator<Item = usize> + '_ {
        let words = self
            .live
            .get(b * self.words..(b + 1) * self.words)
            .unwrap_or(&[]);
        words.iter().enumerate().flat_map(|(w, &bits)| {
            let mut bits = bits;
            core::iter::from_fn(move || {
                (bits != 0).then(|| {
                    let i = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    w * 64 + i
                })
            })
        })
    }
}

impl Func {
    /// Whether any operand in any block references a value defined in a different block.
    pub fn has_cross_block_uses(
        &self,
        fn_results: &[usize],
        imports: &[Import],
        types: &[TypeEntry],
    ) -> bool {
        let (def_blk, _) = self.def_blocks(fn_results, imports, types);
        for (bi, blk) in self.blocks.iter().enumerate() {
            let bi = bi as BlockIdx;
            let mut cross = false;
            let mut check = |&v: &ValIdx| {
                if def_blk.get(v as usize).copied() != Some(bi) {
                    cross = true;
                }
            };
            for inst in self.insts_of(blk) {
                inst.for_each_operand(&self.vals, &self.cap_calls, &mut check);
            }
            blk.term
                .for_each_operand(&self.vals, &self.edges, &mut check);
            if cross {
                return true;
            }
        }
        false
    }

    /// Cross-block value uses and backward liveness fixpoint over the CFG. Assumes a verified
    /// function.
    pub fn captured(
        &self,
        fn_results: &[usize],
        imports: &[Import],
        types: &[TypeEntry],
    ) -> Captured {
        let n = self.blocks.len();
        let (def_blk_all, _) = self.def_blocks(fn_results, imports, types);
        let mut uses: Vec<(usize, ValIdx)> = Vec::new();
        for (bi, blk) in self.blocks.iter().enumerate() {
            let bi_u32 = bi as BlockIdx;
            let mut note = |&v: &ValIdx| {
                if let Some(&db) = def_blk_all.get(v as usize) {
                    if db != bi_u32 {
                        uses.push((bi, v));
                    }
                }
            };
            for inst in self.insts_of(blk) {
                inst.for_each_operand(&self.vals, &self.cap_calls, &mut note);
            }
            blk.term
                .for_each_operand(&self.vals, &self.edges, &mut note);
        }
        if uses.is_empty() {
            return Captured::default();
        }
        let mut def: Vec<ValIdx> = uses.iter().map(|&(_, v)| v).collect();
        def.sort_unstable();
        def.dedup();
        let def_blk: Vec<BlockIdx> = def.iter().map(|&v| def_blk_all[v as usize]).collect();
        let mut first = vec![0usize; n + 1];
        for &db in &def_blk {
            first[db as usize + 1] += 1;
        }
        for b in 0..n {
            first[b + 1] += first[b];
        }
        let words = def.len().div_ceil(64);
        let kill = |b: usize, w: usize| -> u64 {
            let (lo, hi) = (first[b].max(w * 64), first[b + 1].min(w * 64 + 64));
            if lo >= hi {
                0
            } else {
                (u64::MAX >> (64 - (hi - lo))) << (lo - w * 64)
            }
        };
        let mut live = vec![0u64; n * words];
        for &(bi, v) in &uses {
            let k = def.binary_search(&v).expect("used value is in def");
            live[bi * words + k / 64] |= 1 << (k % 64);
        }
        let succs: Vec<Vec<u32>> = self
            .blocks
            .iter()
            .map(|b| successors(&b.term, &self.edges))
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..n).rev() {
                for &s in &succs[b] {
                    for w in 0..words {
                        let flow = live[s as usize * words + w] & !kill(b, w);
                        let cur = &mut live[b * words + w];
                        if flow & !*cur != 0 {
                            *cur |= flow;
                            changed = true;
                        }
                    }
                }
            }
        }
        Captured {
            def,
            def_blk,
            first,
            live,
            words,
        }
    }

    /// Rewrite this function into block-local form (still function-flat `ValIdx` numbering):
    /// every cross-block value use is threaded as a block parameter through every block between
    /// its definition and its uses, and every `parent` becomes `0`.
    /// `types` is the flat per-value type table (`temen_verify::func_value_types`). Assumes a
    /// verified function.
    pub fn localize(
        &mut self,
        types: &[ValType],
        fn_results: &[usize],
        imports: &[Import],
        type_section: &[TypeEntry],
    ) -> Moves {
        for b in &mut self.blocks {
            b.parent = 0;
        }
        let captured = self.captured(fn_results, imports, type_section);
        if captured.is_empty() {
            return Moves::default();
        }
        let n = self.blocks.len();
        let (def_blk_all, old_starts) = self.def_blocks(fn_results, imports, type_section);
        let total_old = *old_starts.last().unwrap_or(&0) as usize;
        let Captured { def, def_blk, .. } = &captured;

        let mut added: Vec<Vec<usize>> = Vec::with_capacity(n);
        let mut local: Vec<BTreeMap<usize, ValIdx>> = Vec::with_capacity(n);
        let mut val_to: Vec<Option<ValIdx>> = vec![None; total_old];
        let mut next: ValIdx = 0;

        for (b, blk) in self.blocks.iter().enumerate() {
            let old_p0 = old_starts[b];
            let np = blk.params.len() as ValIdx;
            for i in 0..np {
                val_to[(old_p0 + i) as usize] = Some(next);
                next += 1;
            }
            let mut here = BTreeMap::new();
            let mut more = Vec::new();
            for k in captured.live_in(b) {
                here.insert(k, next);
                more.push(k);
                next += 1;
            }
            for old_v in (old_p0 + np)..old_starts[b + 1] {
                val_to[old_v as usize] = Some(next);
                next += 1;
            }
            added.push(more);
            local.push(here);
        }

        let in_block = |b: usize, k: usize| -> ValIdx {
            if def_blk[k] as usize == b {
                val_to[def[k] as usize].expect("def is kept")
            } else {
                local[b][&k]
            }
        };

        let mut edge_args: Vec<Vec<Vec<ValIdx>>> = Vec::with_capacity(n);
        for (b, blk) in self.blocks.iter().enumerate() {
            edge_args.push(
                blk.term
                    .edges(&self.vals, &self.edges)
                    .iter()
                    .map(|&(s, _)| added[s as usize].iter().map(|&k| in_block(b, k)).collect())
                    .collect(),
            );
        }

        for b in 0..n {
            let bi_u32 = b as BlockIdx;
            let mut to = |v: &mut ValIdx| {
                let old_v = *v;
                if def_blk_all[old_v as usize] == bi_u32 {
                    *v = val_to[old_v as usize].expect("same-block def is kept");
                } else {
                    let k = def
                        .binary_search(&old_v)
                        .expect("cross-block use is in captured.def");
                    *v = local[b][&k];
                }
            };
            let span = self.blocks[b].insts;
            for i in span.range() {
                self.insts[i].for_each_operand_mut(&mut self.vals, &mut self.cap_calls, &mut to);
            }
            self.blocks[b]
                .term
                .for_each_operand_mut(&mut self.vals, &self.edges, &mut to);
            if edge_args[b].iter().any(|e| !e.is_empty()) {
                let mut extra = edge_args[b].iter();
                let term = &mut self.blocks[b].term;
                let vals = &mut self.vals;
                let edges = &mut self.edges;
                extend_term_edge_args(term, vals, edges, || {
                    extra.next().expect("one argument list per edge").as_slice()
                });
            }
            if !added[b].is_empty() {
                let old_p = self.blocks[b].params;
                let start = self.types.len() as u32;
                self.types.extend_from_within(old_p.range());
                self.types
                    .extend(added[b].iter().map(|&k| types[def[k] as usize]));
                self.blocks[b].params = crate::TypeSpan {
                    start,
                    len: old_p.len + added[b].len() as u32,
                };
            }
        }

        Moves::new((0..n as BlockIdx).map(Some).collect(), val_to)
    }

    /// Rewrite this function into dominance form: renumber reachable blocks in reverse postorder,
    /// drop unreachable blocks, set each block's `parent` to its immediate dominator, and
    /// substitute every forwarding block param ([`Func::forwards`]) directly with the dominating
    /// flat SSA value it forwards (removing the param and its edge arguments).
    /// Assumes a verified function.
    pub fn raise(
        &mut self,
        fn_results: &[usize],
        imports: &[Import],
        types: &[TypeEntry],
    ) -> Moves {
        let n = self.blocks.len();
        if n == 0 {
            return Moves::default();
        }
        let starts = self.block_val_starts(fn_results, imports, types);
        let total_vals = *starts.last().unwrap_or(&0) as usize;
        let cfg = Cfg::new(self);
        let order = cfg.rpo();
        let idom = cfg.dominators();
        let fw = self.forwards_with_starts(&starts);
        let np: Vec<usize> = self.blocks.iter().map(|b| b.params.len()).collect();
        let forwarded = |b: usize, i: usize| (i < np[b]).then(|| fw.source(b, i)).flatten();

        if order.len() == n
            && order.iter().enumerate().all(|(i, &b)| b as usize == i)
            && (0..n).all(|b| (0..np[b]).all(|i| forwarded(b, i).is_none()))
        {
            for (b, d) in self.blocks.iter_mut().zip(&idom) {
                b.parent = d.unwrap_or(0);
            }
            return Moves::default();
        }

        for bi in 0..n {
            self.retain_term_edge_args(bi, |s, k| forwarded(s as usize, k).is_none());
        }

        let mut pos: Vec<Option<BlockIdx>> = vec![None; n];
        for (i, &b) in order.iter().enumerate() {
            pos[b as usize] = Some(i as BlockIdx);
        }

        // Pass 1: assign new flat ValIdx to every kept param and inst result in RPO block order.
        let mut val_to: Vec<Option<ValIdx>> = vec![None; total_vals];
        let mut next: ValIdx = 0;
        for &b in &order {
            let bu = b as usize;
            let v0 = starts[bu];
            for i in 0..np[bu] {
                if forwarded(bu, i).is_none() {
                    val_to[v0 as usize + i] = Some(next);
                    next += 1;
                }
            }
            for old_v in (v0 + np[bu] as ValIdx)..starts[bu + 1] {
                val_to[old_v as usize] = Some(next);
                next += 1;
            }
        }
        // Pass 2: point every forwarded param at its dominating source value's new flat ValIdx.
        for &b in &order {
            let bu = b as usize;
            let v0 = starts[bu];
            for i in 0..np[bu] {
                if let Some(src) = forwarded(bu, i) {
                    val_to[v0 as usize + i] = val_to[src as usize];
                }
            }
        }

        let old: Vec<Block> = core::mem::take(&mut self.blocks);
        let new_index = |b: BlockIdx| pos[b as usize].expect("a reachable block's successor");
        for &b in &order {
            let bu = b as usize;
            let mut blk = old[bu];
            let mut to = |v: &mut ValIdx| {
                *v = val_to[*v as usize].expect("a value still read is kept");
            };
            for i in blk.insts.range() {
                self.insts[i].for_each_operand_mut(&mut self.vals, &mut self.cap_calls, &mut to);
            }
            blk.term
                .for_each_operand_mut(&mut self.vals, &self.edges, &mut to);
            blk.term
                .for_each_target_mut(&mut self.edges, &mut |t| *t = new_index(*t));
            let lo = blk.params.start as usize;
            let mut write = lo;
            for i in 0..np[bu] {
                if forwarded(bu, i).is_none() {
                    self.types[write] = self.types[lo + i];
                    write += 1;
                }
            }
            blk.params.len = (write - lo) as u32;
            blk.parent = idom[bu].map_or(0, new_index);
            self.blocks.push(blk);
        }

        Moves::new(pos, val_to)
    }

    /// Shift a localized function (no cross-block uses) from canonical flat SSA down to 0-based
    /// per-block indices so per-block passes can edit blocks independently without shifting
    /// downstream blocks on every mutation. Inverse of [`Func::shift_blocks_to_flat`].
    pub fn shift_blocks_to_local(
        &mut self,
        fn_results: &[usize],
        imports: &[Import],
        types: &[TypeEntry],
    ) {
        let starts = self.block_val_starts(fn_results, imports, types);
        for (block, base) in self.blocks.iter_mut().zip(starts) {
            if base != 0 {
                for i in block.insts.range() {
                    self.insts[i].for_each_operand_mut(
                        &mut self.vals,
                        &mut self.cap_calls,
                        &mut |v| *v -= base,
                    );
                }
                block
                    .term
                    .for_each_operand_mut(&mut self.vals, &self.edges, &mut |v| *v -= base);
            }
        }
    }

    /// Shift a 0-based per-block localized function up to canonical function-flat SSA (`#3496`).
    /// Used by frontends and block-local optimizers that construct blocks with 0-based local
    /// indices before finalizing a [`Func`].
    pub fn shift_blocks_to_flat(
        &mut self,
        fn_results: &[usize],
        imports: &[Import],
        types: &[TypeEntry],
    ) {
        let starts = self.block_val_starts(fn_results, imports, types);
        for (block, base) in self.blocks.iter_mut().zip(starts) {
            if base != 0 {
                for i in block.insts.range() {
                    self.insts[i].for_each_operand_mut(
                        &mut self.vals,
                        &mut self.cap_calls,
                        &mut |v| *v += base,
                    );
                }
                block
                    .term
                    .for_each_operand_mut(&mut self.vals, &self.edges, &mut |v| *v += base);
            }
        }
    }
}

impl Module {
    /// Shift every function from 0-based per-block local indices to canonical function-flat SSA
    /// (`#3496`), updating `debug_info` `SsaLoc` value indices by each block's flat start offset.
    pub fn shift_blocks_to_flat(&mut self) {
        let fn_results: Vec<usize> = self.funcs.iter().map(|f| f.results.len()).collect();
        for i in 0..self.funcs.len() {
            let starts = self.funcs[i].block_val_starts(&fn_results, &self.imports, &self.types);
            self.funcs[i].shift_blocks_to_flat(&fn_results, &self.imports, &self.types);
            if let Some(di) = &mut self.debug_info {
                let func = i as FuncIdx;
                let shift_locs = |locs: &mut Vec<SsaLoc>| {
                    for l in locs.iter_mut() {
                        if let Some(&base) = starts.get(l.block as usize) {
                            l.value += base;
                        }
                    }
                };
                for var in di.vars.iter_mut().filter(|v| v.func == func) {
                    match &mut var.loc {
                        VarLoc::SsaList(locs) => shift_locs(locs),
                        VarLoc::WindowVia { base, .. } => shift_locs(base),
                        _ => {}
                    }
                }
            }
        }
    }

    /// [`Func::raise`] every function, and re-point the debug info at where each moved its blocks
    /// and values.
    pub fn raise(&mut self) {
        let fn_results: Vec<usize> = self.funcs.iter().map(|f| f.results.len()).collect();
        for i in 0..self.funcs.len() {
            let moves = self.funcs[i].raise(&fn_results, &self.imports, &self.types);
            if let Some(di) = &mut self.debug_info {
                moves.remap_debug(di, i as FuncIdx);
            }
        }
    }
}

/// Append extra argument slices to each edge of `term` (in `Terminator::edges` order), allocating
/// fresh spans in `vals`.
fn extend_term_edge_args<'a>(
    t: &mut Terminator,
    vals: &mut Vec<ValIdx>,
    edges: &mut [crate::Edge],
    mut next_extra: impl FnMut() -> &'a [ValIdx],
) {
    let mut append = |span: &mut crate::ValSpan| {
        let extra = next_extra();
        if extra.is_empty() {
            return;
        }
        let start = vals.len() as u32;
        vals.extend_from_within(span.range());
        vals.extend_from_slice(extra);
        *span = crate::ValSpan {
            start,
            len: span.len + extra.len() as u32,
        };
    };
    match t {
        Terminator::Br { args, .. } => append(args),
        Terminator::BrIf {
            then_args,
            else_args,
            ..
        } => {
            append(then_args);
            append(else_args);
        }
        Terminator::BrTable {
            targets, default, ..
        } => {
            for (_, args) in targets.slice_mut(edges) {
                append(args);
            }
            append(&mut default.1);
        }
        Terminator::Return(_)
        | Terminator::ReturnCall { .. }
        | Terminator::ReturnCallIndirect { .. }
        | Terminator::LongJmp { .. }
        | Terminator::Unreachable => {}
    }
}
