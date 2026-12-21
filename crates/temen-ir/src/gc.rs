//! Link-time reachability, function stubbing, import pruning, and dead block-param pruning (`#3490`).
//!
//! Re-exported at the crate root so callers continue to use `temen_ir::*`.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    BlockIdx, Data, Export, Func, FuncIdx, FuncName, Import, Inst, Module, Moves, Terminator,
    TypeEntry, ValIdx, ValType, CHILD_EXPORT, GLOBAL_SCOPE,
};

/// What [`stub_unreachable_funcs`] did.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StubbedFuncs {
    /// How many function bodies were replaced by a trap (`0` ⇒ the module is unchanged).
    pub stubbed: usize,
}

/// Why [`stub_unreachable_funcs`] declined.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum GcError {
    /// The module still carries unresolved data-image funcref relocations ([`Module::data_funcrefs`]):
    /// a unit, not a linked module, whose data will name functions this pass cannot see yet. Declines,
    /// changing nothing. A [`link`]ed module records the functions its data image names
    /// ([`Module::data_funcref_slots`]), and they are roots.
    DataFuncrefs,
    /// A root, or a call target, was out of range — the verifier's job, not this pass's.
    BadRoot(FuncIdx),
    /// A [`Module::data_funcref_slots`] entry the data image does not lay down — likewise the
    /// verifier's.
    BadDataFuncref,
}

/// The function index each of `m`'s [`Module::data_funcref_slots`] holds in its initial image: the
/// four bytes at the slot as instantiation lays the data segments down, in order, each over the
/// last. `None` for a slot whose bytes the segments do not all cover.
pub fn data_funcref_targets(m: &Module) -> Vec<Option<FuncIdx>> {
    data_funcref_targets_in(&m.data, &m.data_funcref_slots)
}

/// Like [`data_funcref_targets`], operating directly on `(data, slots)` slices so zero-AST
/// streaming verifiers (`#3416`) share the exact same check without materializing `Module`.
pub fn data_funcref_targets_in(data: &[Data], slots: &[u64]) -> Vec<Option<FuncIdx>> {
    let mut bytes = alloc::vec![[0u8; 4]; slots.len()];
    let mut laid = alloc::vec![0u8; slots.len()]; // which of each slot's bytes a segment wrote
    for d in data {
        let end = d.offset.saturating_add(d.bytes.len() as u64);
        // The slots this segment overlaps, `[at, at + 4)` against `[offset, end)`: they start at the
        // first slot ending past `offset` (slots ascend; an unsorted list reads as unlaid).
        let first = slots.partition_point(|&at| at.saturating_add(4) <= d.offset);
        for (k, &at) in slots.iter().enumerate().skip(first) {
            if at >= end {
                break;
            }
            for (b, byte) in bytes[k].iter_mut().enumerate() {
                let x = at.saturating_add(b as u64);
                if x >= d.offset && x < end {
                    *byte = d.bytes[(x - d.offset) as usize];
                    laid[k] |= 1 << b;
                }
            }
        }
    }
    bytes
        .iter()
        .zip(&laid)
        .map(|(b, &l)| (l == 0b1111).then(|| u32::from_le_bytes(*b)))
        .collect()
}

/// The functions `m` hands out as values: every `ref.func` operand, and every index its data image
/// holds ([`Module::data_funcref_slots`]). These are the functions a `call.dyn` can select without a
/// forged index (§3c), so an analysis of indirect calls reads this set, never `ref.func` alone.
pub fn taken_funcs(m: &Module) -> Vec<bool> {
    let mut taken = alloc::vec![false; m.funcs.len()];
    let refs = m
        .funcs
        .iter()
        .flat_map(|f| f.iter_insts())
        .filter_map(|x| match x {
            Inst::RefFunc { func } => Some(*func),
            _ => None,
        });
    for f in refs.chain(data_funcref_targets(m).into_iter().flatten()) {
        if let Some(t) = taken.get_mut(f as usize) {
            *t = true;
        }
    }
    taken
}

/// The functions reachable from `roots`: `out[f]` is whether a direct edge path leads from a root
/// to `f`. The edges are [`Inst::Call`], [`Inst::RefFunc`], [`Inst::ThreadSpawn`] and
/// [`Terminator::ReturnCall`] — the set [`offset_func_indices`] rewrites, and the two must stay in
/// step. An indirect call names no function, so it is no edge: a caller asking what code can run
/// treats one as reaching anything. Link-time dead-code elimination ([`stub_unreachable_funcs`])
/// and the bytecode engine's serve-handler closure (#744) both walk this. `Err(BadRoot)` for a root
/// or target out of range — the verifier's job, not this walk's.
pub fn reachable_funcs(
    m: &Module,
    roots: impl IntoIterator<Item = FuncIdx>,
) -> Result<Vec<bool>, GcError> {
    reachable_in(&m.funcs, roots)
}

/// [`reachable_funcs`] over `funcs` alone: what a caller holding a module's functions without the
/// module asks (the JIT's child compile, [`seams::handler_never_parks`]).
pub fn reachable_in(
    funcs: &[Func],
    roots: impl IntoIterator<Item = FuncIdx>,
) -> Result<Vec<bool>, GcError> {
    fn push(f: FuncIdx, live: &mut [bool], work: &mut Vec<FuncIdx>) -> Result<(), GcError> {
        let seen = live.get_mut(f as usize).ok_or(GcError::BadRoot(f))?;
        if !*seen {
            *seen = true;
            work.push(f);
        }
        Ok(())
    }
    let mut live = alloc::vec![false; funcs.len()];
    let mut work: Vec<FuncIdx> = Vec::new();
    for f in roots {
        push(f, &mut live, &mut work)?;
    }
    while let Some(f) = work.pop() {
        let func = &funcs[f as usize];
        for b in &func.blocks {
            for inst in func.insts_of(b) {
                if let Inst::Call { func, .. }
                | Inst::RefFunc { func }
                | Inst::ThreadSpawn { func, .. } = inst
                {
                    push(*func, &mut live, &mut work)?;
                }
            }
            if let Terminator::ReturnCall { func, .. } = &b.term {
                push(*func, &mut live, &mut work)?;
            }
        }
    }
    Ok(live)
}

/// **Replace the body of every function nothing can reach with a trap** — link-time dead-code
/// elimination (#1407).
///
/// [`link`] merges whole modules: every function of a library unit lands in the linked program
/// whether or not anything reaches it. A program that calls only `printf` still carries the seeded
/// libc's `<string.h>` and the whole series-based libm — weight every launch pays to verify and
/// bytecode-compile. This is the reachability walk that empties them: the cross-unit twin of what
/// chibicc's own `mark_live` does *within* a translation unit.
///
/// # Why it stubs instead of removing
///
/// **Function indices are observable.** `call.indirect` masks an `i32` into the domain's dispatch
/// table, whose slot `i` *is* funcidx `i` ([`DomainTable::new`]'s natural prefix), padded to a power
/// of two. A `funcref` is "just the function index as an `i32`" and deliberately forgeable (§3c), so
/// an index can arrive from arithmetic or a literal, not only from [`Inst::RefFunc`]. Removing
/// functions would renumber the table *and shrink the mask*: an index that selected one function
/// would select another. Safety would survive — the slot's signature re-check and the trapping
/// padding are what make a forged index inert — but **behaviour would not**, and a program whose
/// indirect call silently retargets is exactly the failure this pass must not introduce.
///
/// Keeping every index and emptying the dead bodies preserves the table exactly: a `ref.func`-derived
/// call lands where it always did, and a forged index that happens to select an unreachable function
/// now traps rather than executing code nothing could reach — strictly safer than before. It also
/// means there is no renumbering at all: no index map, nothing for a caller to remap, and no way for
/// an unhandled funcidx-bearing form to cause a silent miscompile.
///
/// The saving is the bodies, which is where the cost was: verify and bytecode-compile walk a
/// one-block trap instead of a function.
///
/// # Roots and edges
///
/// Roots are the module's addressable surface — every [`Module::exports`] entry and every
/// [`ImplExport`] op — the functions its data image names ([`data_funcref_targets`], a static
/// initializer's function pointer: live from the start, like the data), plus `extra_roots`, for a
/// funcidx the caller invokes directly (the entry it is about to hand [`synth_manifest_start`], say).
/// Edges are [`reachable_funcs`]'. A [`Inst::CallImport`] names an import slot, not a function, so
/// it is not an edge; a [`Inst::CallIndirect`] names no function at all, which is the whole reason
/// indices are preserved.
pub fn stub_unreachable_funcs(
    m: &mut Module,
    extra_roots: &[FuncIdx],
) -> Result<StubbedFuncs, GcError> {
    if !m.data_funcrefs.is_empty() {
        return Err(GcError::DataFuncrefs);
    }
    // --- mark ---------------------------------------------------------------------------------
    let data_roots: Vec<FuncIdx> = data_funcref_targets(m)
        .into_iter()
        .collect::<Option<_>>()
        .ok_or(GcError::BadDataFuncref)?;
    let roots = m
        .exports
        .iter()
        .map(|e| e.func)
        .chain(m.impl_exports.iter().flat_map(|e| e.ops.iter().copied()))
        .chain(data_roots)
        .chain(extra_roots.iter().copied());
    let live = reachable_funcs(m, roots)?;
    // --- stub ---------------------------------------------------------------------------------
    let mut stubbed = 0;
    for (i, f) in m.funcs.iter_mut().enumerate() {
        if live[i] {
            continue;
        }
        *f = trap_func(
            core::mem::take(&mut f.params),
            core::mem::take(&mut f.results),
        );
        stubbed += 1;
    }
    if stubbed == 0 {
        return Ok(StubbedFuncs { stubbed: 0 });
    }
    // A stubbed function's debug info describes instructions that no longer exist: a stepper would
    // resolve a stop inside it to a stale line, and a variable to a stale slot. Drop it. Indices do
    // not move, so nothing else is rewritten — the surviving entries are already correct.
    if let Some(di) = &mut m.debug_info {
        di.locs.retain(|l| live[l.func as usize]);
        di.vars
            .retain(|v| v.func == GLOBAL_SCOPE || live[v.func as usize]);
        di.func_names.retain(|nm| live[nm.func as usize]);
    }
    Ok(StubbedFuncs { stubbed })
}

/// **Demote** non-entry-point exports to diagnostic names (#907, the `.dynsym`/`.symtab` split — the
/// `temen-strip` packaging step). Translate exports *every* defined function by its symbol name, so a
/// shipped `.temen` carries thousands of export entries nothing ever resolves; only the ones in `keep`
/// (plus, always, `_start`, the powerbox-entry *marker* ([`is_named_powerbox_entry`]), and
/// `_child`, where the host's child image of the program starts ([`CHILD_EXPORT`])) are semantic.
/// Each export not kept is removed from [`Module::exports`] and its name recorded in
/// [`DebugInfo::func_names`] instead — the strippable, verifier-ignored §6 name waist that
/// backtraces and the wasm-JIT emitter's name section already read — so demotion changes **no**
/// diagnostic output, only what [`Module::resolve_export`] can reach. An existing `func_names` entry
/// (a `-g` source name) is never overwritten. Returns the number of exports demoted.
///
/// Only sound as an explicit **per-artifact** choice: an embedder that calls a function by its
/// export name (a reactor's `tick`, say) names it in `keep`, and a linking artifact must keep
/// everything it publishes.
pub fn demote_exports(module: &mut Module, keep: &[&str]) -> usize {
    // `_start` (the powerbox-entry marker) and `_child` (#2219: the host builds the program's child
    // image from it) are semantics the host resolves — always kept, never demotable to a diagnostic
    // name. (#1094: the `__null_guard` marker is retired; the NULL guard is unconditional now, so
    // no export needs preserving for it — a stale one in an old asset is inert.)
    let semantic = |name: &str| name == "_start" || name == CHILD_EXPORT;
    let kept: Vec<Export> = module
        .exports
        .iter()
        .filter(|e| semantic(&e.name) || keep.contains(&e.name.as_str()))
        .cloned()
        .collect();
    let demoted: Vec<FuncName> = module
        .exports
        .iter()
        .filter(|e| !semantic(&e.name) && !keep.contains(&e.name.as_str()))
        .map(|e| FuncName {
            func: e.func,
            name: e.name.clone(),
        })
        .collect();
    let n = demoted.len();
    if n == 0 {
        return 0;
    }
    module.exports = kept;
    let di = module.debug_info.get_or_insert_with(Default::default);
    let named: alloc::collections::BTreeSet<u32> = di.func_names.iter().map(|f| f.func).collect();
    di.func_names
        .extend(demoted.into_iter().filter(|f| !named.contains(&f.func)));
    n
}

/// What [`keep_entries`] did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KeptEntries {
    /// Exports moved to diagnostic names ([`demote_exports`]).
    pub demoted: usize,
    /// Function bodies emptied, because nothing kept can reach them ([`stub_unreachable_funcs`]).
    pub stubbed: usize,
}

/// A shipped image's **entry points, and only the code they reach** (#2790): [`demote_exports`]
/// keeps the exports named in `keep` (with `_start` and `_child`, always), then
/// [`stub_unreachable_funcs`] empties every function that those, the data image's function pointers
/// and the module's `ref.func`s cannot reach. Function 0 is a root too: a host that names no entry
/// runs it.
///
/// Translate exports every function it defines, so every function is a root and no code is ever
/// dead; demoting first is what lets the reachability walk find the code nothing calls. Indices do
/// not move ([`stub_unreachable_funcs`] says why), so a function pointer keeps selecting the function
/// it did. Only sound per artifact, as [`demote_exports`] is: `keep` names every export a host
/// looks up (a reactor's `tick`, a warm snapshot's `warmup` and `eval_run`).
pub fn keep_entries(m: &mut Module, keep: &[&str]) -> Result<KeptEntries, GcError> {
    let demoted = demote_exports(m, keep);
    let entry: &[FuncIdx] = if m.funcs.is_empty() { &[] } else { &[0] };
    let StubbedFuncs { stubbed } = stub_unreachable_funcs(m, entry)?;
    Ok(KeptEntries { demoted, stubbed })
}

/// A trap-stub function with the given signature: one diverging entry block carrying `params` and
/// empty pools.
pub(crate) fn trap_func(params: Vec<ValType>, results: Vec<ValType>) -> Func {
    let mut f = Func::new(params, results);
    let p = f.params.clone();
    f.push_block(0, &p, &[], Terminator::Unreachable);
    f
}

/// The [`Module::imports`] slot an instruction names, if it names one.
pub(crate) fn import_slot_mut(inst: &mut Inst) -> Option<&mut u32> {
    match inst {
        Inst::CallSym { import, .. }
        | Inst::CallImport { import, .. }
        | Inst::ImportAttach { import, .. } => Some(import),
        _ => None,
    }
}

/// What [`prune_unused_imports`] did.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PrunedImports {
    /// How many manifest slots were dropped (`0` ⇒ the module is unchanged).
    pub pruned: usize,
}

/// **Drop every manifest import nothing reaches, and renumber the rest** (#1629).
pub fn prune_unused_imports(m: &mut Module) -> PrunedImports {
    let n = m.imports.len();
    if n == 0 {
        return PrunedImports { pruned: 0 };
    }
    let mut used = alloc::vec![false; n];
    for f in &m.funcs {
        for inst in f.iter_insts() {
            if let Some(slot) = inst.import_slot() {
                match used.get_mut(slot as usize) {
                    Some(u) => *u = true,
                    None => return PrunedImports { pruned: 0 },
                }
            }
        }
    }
    let pruned = used.iter().filter(|u| !**u).count();
    if pruned == 0 {
        return PrunedImports { pruned: 0 };
    }
    let mut remap = alloc::vec![0u32; n];
    let mut next = 0u32;
    for (i, &u) in used.iter().enumerate() {
        if u {
            remap[i] = next;
            next += 1;
        }
    }
    for f in &mut m.funcs {
        for bi in 0..f.blocks.len() {
            let span = f.blocks[bi].insts;
            for inst in span.slice_mut(&mut f.insts) {
                if let Some(slot) = import_slot_mut(inst) {
                    *slot = remap[*slot as usize];
                }
            }
        }
    }
    let mut i = 0;
    m.imports.retain(|_| {
        let keep = used[i];
        i += 1;
        keep
    });
    PrunedImports { pruned }
}

/// **Drop every block parameter no path carries to a use**, in every function of `m`, with the
/// matching argument on every edge into it (#1831).
pub fn prune_block_params(m: &mut Module) {
    let fn_results: Vec<usize> = m.funcs.iter().map(|f| f.results.len()).collect();
    for i in 0..m.funcs.len() {
        let starts = m.funcs[i].block_val_starts(&fn_results, &m.imports, &m.types);
        let live = live_block_params(&m.funcs[i], &starts);
        if live.iter().all(|l| l.iter().all(|&x| x)) {
            continue;
        }
        let moves = drop_block_params_with_moves(&mut m.funcs[i], &starts, &live);
        if let Some(di) = &mut m.debug_info {
            moves.remap_debug(di, i as FuncIdx);
        }
    }
}

/// [`prune_block_params`] for one function, debug info aside — the form an optimizer's fixpoint
/// runs (temen-opt drops debug info anyway).
pub fn prune_dead_block_params(
    f: &mut Func,
    fn_results: &[usize],
    imports: &[Import],
    types: &[TypeEntry],
) {
    let starts = f.block_val_starts(fn_results, imports, types);
    let live = live_block_params(f, &starts);
    if live.iter().all(|l| l.iter().all(|&x| x)) {
        return;
    }
    drop_block_params_with_moves(f, &starts, &live);
}

/// Which block parameters are live (see [`prune_block_params`]): `live[b][p]` for parameter `p` of
/// block `b`.
fn live_block_params(f: &Func, starts: &[ValIdx]) -> Vec<Vec<bool>> {
    let total_vals = starts.last().copied().unwrap_or(0) as usize;
    let mut param_owner: Vec<Option<(usize, usize)>> = vec![None; total_vals];
    for (b, blk) in f.blocks.iter().enumerate() {
        let v0 = starts[b] as usize;
        for p in 0..blk.params.len() {
            if v0 + p < total_vals {
                param_owner[v0 + p] = Some((b, p));
            }
        }
    }
    let mut live: Vec<Vec<bool>> = f
        .blocks
        .iter()
        .map(|b| vec![false; b.params.len()])
        .collect();
    for blk in &f.blocks {
        let mut mark = |v: &ValIdx| {
            if let Some(Some((ob, op))) = param_owner.get(*v as usize) {
                live[*ob][*op] = true;
            }
        };
        for inst in f.insts_of(blk) {
            inst.for_each_operand(&f.vals, &f.cap_calls, &mut mark);
        }
        match blk.term {
            Terminator::Br { .. } => {}
            Terminator::BrIf { cond, .. } => mark(&cond),
            Terminator::BrTable { idx, .. } => mark(&idx),
            t => t.for_each_operand(&f.vals, &f.edges, &mut mark),
        }
    }
    if let Some(entry) = live.first_mut() {
        entry.fill(true);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for blk in &f.blocks {
            let mut k = 0;
            while let Some((succ, args)) = blk.term.edge(&f.vals, &f.edges, k) {
                k += 1;
                for (j, &a) in args.iter().enumerate() {
                    let flows = live.get(succ as usize).and_then(|s| s.get(j)) == Some(&true);
                    if flows {
                        if let Some(Some((ob, op))) = param_owner.get(a as usize) {
                            if !live[*ob][*op] {
                                live[*ob][*op] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
    }
    live
}

/// Drop the parameters `live` does not mark, their arguments on every edge into them, and compact
/// flat [`ValIdx`]es across the function.
fn drop_block_params_with_moves(f: &mut Func, starts: &[ValIdx], live: &[Vec<bool>]) -> Moves {
    let n = f.blocks.len();
    let total_vals = starts.last().copied().unwrap_or(0) as usize;
    let mut val_to: Vec<Option<ValIdx>> = Vec::with_capacity(total_vals);
    let mut next: ValIdx = 0;
    for (b, (blk, keep)) in f.blocks.iter().zip(live).enumerate() {
        for &k in keep {
            if k {
                val_to.push(Some(next));
                next += 1;
            } else {
                val_to.push(None);
            }
        }
        let n_res = (starts[b + 1] - starts[b]) as usize - blk.params.len();
        for _ in 0..n_res {
            val_to.push(Some(next));
            next += 1;
        }
    }
    for (bi, keep) in live.iter().enumerate() {
        f.retain_term_edge_args(bi, |succ, j| live[succ as usize][j]);
        if !keep.iter().all(|&k| k) {
            f.retain_block_params(bi, |j| keep[j]);
        }
        let mut to = |v: &mut ValIdx| {
            *v = val_to[*v as usize].expect("a dropped parameter is never read");
        };
        let span = f.blocks[bi].insts;
        for i in span.range() {
            f.insts[i].for_each_operand_mut(&mut f.vals, &mut f.cap_calls, &mut to);
        }
        f.blocks[bi]
            .term
            .for_each_operand_mut(&mut f.vals, &f.edges, &mut to);
    }
    Moves::new((0..n as BlockIdx).map(Some).collect(), val_to)
}
