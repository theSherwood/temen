//! Link-time reachability, function stubbing, import pruning, and dead block-param pruning (`#3490`).
//!
//! Re-exported at the crate root so callers continue to use `temen_ir::*`.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    Block, BlockIdx, Data, Export, Func, FuncIdx, FuncName, Inst, Module, Moves, Terminator,
    ValIdx, ValType, CHILD_EXPORT, GLOBAL_SCOPE,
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
        .flat_map(|f| f.blocks.iter().flat_map(|b| &b.insts))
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
        for b in &funcs[f as usize].blocks {
            for inst in &b.insts {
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
        f.blocks = trap_body(&f.params);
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

/// The body of a function nothing reaches: one diverging block with the function's parameters. The
/// signature stays (the table's slot check reads it), so the only way to arrive is a forged index,
/// and arriving traps. What [`stub_unreachable_funcs`] leaves, and what [`link`] copies in place of
/// a function a unit's `live` mask excludes ([`LinkUnitRef::live`]).
pub(crate) fn trap_body(params: &[ValType]) -> Vec<Block> {
    alloc::vec![Block {
        parent: 0,
        captures: vec![],
        params: params.to_vec(),
        insts: Vec::new(),
        term: Terminator::Unreachable,
    }]
}

/// The [`Module::imports`] slot an instruction names, if it names one.
///
/// The **single definition** of "which IR forms carry an index into the import table" — the import
/// twin of the edge set [`offset_func_indices`] and [`reachable_funcs`] share. Every pass that
/// renumbers or counts import references goes through here, so adding an import-bearing form is one
/// edit rather than a hunt (INVARIANTS #15): miss a site and the failure is a silently mis-dispatched
/// capability call, the #1524 shape.
pub(crate) fn import_slot_mut(inst: &mut Inst) -> Option<&mut u32> {
    match inst {
        Inst::CallSym(c) => Some(&mut c.import),
        Inst::CallImport(c) => Some(&mut c.import),
        Inst::ImportAttach { import, .. } => Some(import),
        _ => None,
    }
}

/// What [`prune_unused_imports`] did.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PrunedImports {
    /// How many manifest slots were dropped (`0` ⇒ the module is unchanged).
    pub pruned: usize,
}

/// **Drop every manifest import nothing reaches, and renumber the rest** (#1629) — the import-table
/// twin of [`stub_unreachable_funcs`], and the pass that makes a linked program's manifest describe
/// *the program* rather than the libraries it happened to link against.
///
/// [`link`] publishes every unit's imports in the merged table whether or not anything in the linked
/// program can reach them. [`stub_unreachable_funcs`] then empties the dead *bodies* — but the import
/// rows those bodies were the only users of survive, so a program that links a graphics library it
/// never calls still declares `fb_present`/`fb_poll` in its manifest. That is the opposite of what the
/// powerbox is for: [`Module::imports`] is the answer to "what capabilities does this need", and an
/// embedder reading it cannot tell "wants a framebuffer" from "linked against something that has one".
/// Downstream it is load-bearing, not cosmetic — c_interpret routes a program to its fast release
/// runner only when every declared cap is served, so one unreachable row silently took the fast path
/// away from every lesson (theSherwood/c_interpret#35).
///
/// # Why it renumbers where the function DCE would not
///
/// [`stub_unreachable_funcs`] keeps dead functions precisely because a funcidx is **forgeable**: it
/// can arrive at `call.indirect` from arithmetic, so renumbering would silently retarget a call. An
/// import index is the opposite — it is an **immediate**, never a value. No instruction computes one,
/// there is no indirect dispatch through the manifest, and nothing bakes one into the data image (the
/// data→code case is funcidx-only, [`Module::data_funcrefs`]). So the complete set of references is
/// the one [`import_slot_mut`] names, the remap is exact, and the table can actually shrink. That is
/// also why this needs no `data_funcrefs` gate, unlike the function pass.
///
/// # Order
///
/// Run it **after** [`stub_unreachable_funcs`]: a dead function's body still names its imports until
/// the body is emptied, so pruning first would keep every row the DCE is about to orphan. Run alone
/// on a module that has not been DCE'd and it is very nearly a no-op, which is the honest outcome —
/// every row really is reachable.
///
/// Declines (changing nothing) if any reference is out of range — renumbering around a broken index
/// is the verifier's problem to report, not this pass's to paper over.
pub fn prune_unused_imports(m: &mut Module) -> PrunedImports {
    let n = m.imports.len();
    if n == 0 {
        return PrunedImports { pruned: 0 };
    }
    let mut used = alloc::vec![false; n];
    for f in &mut m.funcs {
        for b in &mut f.blocks {
            for inst in &mut b.insts {
                if let Some(slot) = import_slot_mut(inst) {
                    match used.get_mut(*slot as usize) {
                        Some(u) => *u = true,
                        // Out of range: fail closed, leave the module exactly as it was.
                        None => return PrunedImports { pruned: 0 },
                    }
                }
            }
        }
    }
    let pruned = used.iter().filter(|u| !**u).count();
    if pruned == 0 {
        return PrunedImports { pruned: 0 };
    }
    // Survivors keep their relative order, so a host that binds by position sees the same sequence
    // with the dead rows removed — and one that binds by name (the manifest's own contract) is
    // unaffected either way.
    let mut remap = alloc::vec![0u32; n];
    let mut next = 0u32;
    for (i, &u) in used.iter().enumerate() {
        if u {
            remap[i] = next;
            next += 1;
        }
    }
    for f in &mut m.funcs {
        for b in &mut f.blocks {
            for inst in &mut b.insts {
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
///
/// A parameter is **live** when an instruction or its block's terminator uses it — a branch
/// condition, a table index, a return or tail-call operand — or when an edge passes it into a live
/// parameter of a successor: a backward fixpoint over the CFG, so a value threaded around a loop and
/// never read dies with the loop. The entry block's parameters are the function signature and are
/// never dropped.
///
/// Values are block-local, so a value used far from its definition must be threaded through every
/// block between; that much is the form. But the "locals as block parameters" frontends (temen-leng,
/// chibicc's `codegen_ir`) thread **every** local through **every** block, and most of what they
/// thread is dead where it is threaded — 90% of nimony's 3.8M parameters. Every engine pays for the
/// dead ones: the interpreters copy them on each branch, and Cranelift's register allocator spent two
/// minutes on one lexer that carried 576,689 of them, 14,349 live.
///
/// Semantics-preserving: nothing dropped is read. The output verifies wherever the input did.
/// Instructions don't move, so line locations stay put, and value-keyed debug locations follow
/// their values (a variable dead in a block loses its entry there).
pub fn prune_block_params(m: &mut Module) {
    for (i, f) in m.funcs.iter_mut().enumerate() {
        let live = live_block_params(&mut f.blocks);
        if live.iter().all(|l| l.iter().all(|&x| x)) {
            continue;
        }
        let moves = dropped_params_moves(&f.blocks, &live);
        f.blocks = drop_block_params(core::mem::take(&mut f.blocks), &live);
        if let Some(di) = &mut m.debug_info {
            moves.remap_debug(di, i as FuncIdx);
        }
    }
}

/// [`prune_block_params`] for one function's blocks, debug info aside — the form an optimizer's
/// fixpoint runs (temen-opt drops debug info anyway).
pub fn prune_dead_block_params(mut blocks: Vec<Block>) -> Vec<Block> {
    let live = live_block_params(&mut blocks);
    drop_block_params(blocks, &live)
}

/// Which block parameters are live (see [`prune_block_params`]): `live[b][p]` for parameter `p` of
/// block `b`. Takes the blocks mutably only to read their operands through the one exhaustive
/// visitor ([`Inst::for_each_operand_mut`]); nothing is changed.
fn live_block_params(blocks: &mut [Block]) -> Vec<Vec<bool>> {
    let mut live: Vec<Vec<bool>> = blocks.iter().map(|b| vec![false; b.params.len()]).collect();
    // A param another block captures is read there.
    for blk in blocks.iter() {
        for &(a, v) in &blk.captures {
            if let Some(l) = live.get_mut(a as usize).and_then(|l| l.get_mut(v as usize)) {
                *l = true;
            }
        }
    }
    for (b, blk) in blocks.iter_mut().enumerate() {
        let np = blk.params.len() as ValIdx;
        let mut mark = |v: &mut ValIdx| {
            if *v < np {
                live[b][*v as usize] = true;
            }
        };
        for inst in &mut blk.insts {
            inst.for_each_operand_mut(&mut mark);
        }
        match &mut blk.term {
            Terminator::Br { .. } => {}
            Terminator::BrIf { cond, .. } => mark(cond),
            Terminator::BrTable { idx, .. } => mark(idx),
            t => t.for_each_operand_mut(&mut mark),
        }
    }
    if let Some(entry) = live.first_mut() {
        entry.fill(true);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (b, blk) in blocks.iter().enumerate() {
            let np = blk.params.len() as ValIdx;
            for (succ, args) in blk.term.edges() {
                for (j, &a) in args.iter().enumerate() {
                    let flows = live.get(succ as usize).and_then(|s| s.get(j)) == Some(&true);
                    if a < np && flows && !live[b][a as usize] {
                        live[b][a as usize] = true;
                        changed = true;
                    }
                }
            }
        }
    }
    live
}

/// Drop the parameters `live` does not mark, and their arguments on every edge into them.
fn drop_block_params(blocks: Vec<Block>, live: &[Vec<bool>]) -> Vec<Block> {
    blocks
        .into_iter()
        .zip(live)
        .map(|(mut blk, keep)| {
            // Edge arguments first: one can be a dead parameter of this very block, passed on to a
            // dead one; once they are gone nothing references a dead parameter.
            blk.term.retain_edge_args(|succ, j| live[succ as usize][j]);
            // A capture follows its value down past the dropped params of its block.
            for (a, v) in &mut blk.captures {
                *v = moved_value(&live[*a as usize], *v).expect("a captured parameter is live");
            }
            if keep.iter().all(|&k| k) {
                return blk;
            }
            let mut params = Vec::with_capacity(blk.params.len());
            for (&t, &k) in blk.params.iter().zip(keep) {
                if k {
                    params.push(t);
                }
            }
            blk.params = params;
            let mut to = |v: &mut ValIdx| {
                *v = moved_value(keep, *v).expect("a dropped parameter is never read");
            };
            for inst in &mut blk.insts {
                inst.for_each_operand_mut(&mut to);
            }
            blk.term.for_each_operand_mut(&mut to);
            blk
        })
        .collect()
}

/// Where block-local value `v` went when [`drop_block_params`] dropped the block's dead
/// parameters (`keep`): a kept parameter moves down past the dropped ones before it, an instruction
/// result down by all of them, and a dropped parameter is gone (`None`).
fn moved_value(keep: &[bool], v: ValIdx) -> Option<ValIdx> {
    match keep.get(v as usize) {
        Some(true) => Some(keep[..v as usize].iter().filter(|&&k| k).count() as ValIdx),
        Some(false) => None,
        None => Some(v - keep.iter().filter(|&&k| !k).count() as ValIdx),
    }
}

/// Where [`drop_block_params`] moves each block's values, so debug info can follow them
/// ([`Moves::remap_debug`]): a kept parameter down past the dropped ones before it, a capture and
/// an instruction result down by all of them.
fn dropped_params_moves(blocks: &[Block], live: &[Vec<bool>]) -> Moves {
    Moves::new(
        blocks
            .iter()
            .zip(live)
            .enumerate()
            .map(|(b, (blk, keep))| {
                let inputs = (0..blk.inputs() as ValIdx)
                    .map(|v| moved_value(keep, v))
                    .collect();
                let kept = keep.iter().filter(|&&k| k).count() + blk.captures.len();
                (Some(b as BlockIdx), inputs, kept as ValIdx)
            })
            .collect(),
    )
}
