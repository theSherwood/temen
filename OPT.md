# OPT.md — `temen-opt`, the generic temen-IR AOT optimizer

Tracks building a **powerful, generic IR→IR AOT optimizer** that runs **outside temen (host-side
tooling) and inside temen (guest-side, in-sandbox)** — the successor to the cleanup optimizer that
lived in `temen-peval` (`optimize_module`, DESIGN.md §20c; moved here in Phase 0). Companion to `DESIGN.md`
§20a/§20c. Living doc: update the **Plan** tracker as work lands; fold into
`DESIGN.md` once it closes.

---

## Goal & shape

`temen-peval` already contained a generic, closed-module, semantics-preserving optimizer — constant
folding (bit-exact with the interpreter, floats + all v128 lane ops), branch resolution,
dead-block elimination, dead-value elimination, block merging, dead block-param elimination, and
copy-prop/algebraic identities, iterated to fixpoint. The goal here is to grow that into a real
AOT optimizer — global (cross-block) and interprocedural passes — **without** touching the wire
IR, the verifier, or the escape-TCB.

The value is *not* uniform across backends, and that shapes which passes are worth writing:

| Payoff | Why |
|---|---|
| **Cross-function transforms** | Cranelift optimizes per function; nothing else in the pipeline inlined, devirtualized constant-index `call.dyn`, or dropped dead functions — landed as Phase 3 (devirt + inline + DFE + const_prop). Highest leverage for the JIT path. |
| **Interpreter backends** | The tree-walker and bytecode engine run the IR as-is — every pass pays off directly. The bytecode engine is the *only* execution path in the browser build (§21). |
| **Compile time** | Smaller IR JITs faster (peval corpus: residuals compile 4–13× faster). Guest-side `Jit.compile` is metered, so shrinking IR before compiling is a real in-sandbox win. |
| **Peval residual quality** | The specializer leans on the generic optimizer for cleanup; cases like `stack: chained expr` (73% of interpreter bytes kept) show headroom for GVN / load-forwarding. |
| **Per-function scalar cleanup (JIT path)** | *Low* — Cranelift's mid-end already does GVN/CSE, store-to-load forwarding, const materialization at `opt_level=speed`. Worth having for the interp paths, not a JIT-path win. |

## Posture: untrusted-for-escape, +0 TCB  [SETTLED — inherited from §20a/§20c]

Identical to the LLVM on-ramp and the specializer: the optimizer is a pure `Module → Module`
transform whose output is **re-verified** (`temen_verify::verify_module`) before it runs. An
optimizer bug is a clean verify error or a miscompile caught by the differential oracle — never
an escape. The verifier, the confinement-masking lowering, and the wire format do not change.

## Inside *and* outside temen  [SETTLED — recipe proven by temen-peval]

The guest-side story costs nothing new if the crate follows the rules `temen-peval` already
satisfies:

- `#![forbid(unsafe_code)]`, `no_std + alloc` (test harness gets `std`), dependency-free except
  the optional `libm` feature that travels with the float folds.
- Pure transform: no I/O, no time, no randomness — also required for determinism (differential
  testing, reproducible builds). Flat arrays / `BTreeMap`, no `HashMap`.
- **Bounded work**: every superlinear or growth-producing pass (inliner, unroller) takes an
  explicit budget via `OptConfig` — a guest pays metered fuel to run the optimizer, and code
  growth costs metered `Jit.compile` time.

Host-side AOT flow: `decode → optimize → verify → encode` (already wired in `temen-run` behind the
`optimize` flag). Guest-side: `optimize → encode → §22 Jit.compile → invoke`, exactly the peval
demos' shape.

## The equivalence contract (what a pass may do)  [SETTLED — this is the spec]

The bar is the §3 parity invariant, applied to `optimized` vs `original` on the reference
interpreter: **same results, same trap kind, same final memory window** — for every input. The
consequences are the legality rules every pass must obey:

1. **Trapping ops are effects.** Loads can trap out-of-window; div/rem-by-zero and signed
   `INT_MIN/-1` trap deterministically. So: no deleting a dead load, no hoisting a load out of a
   loop, no reordering two potentially-trapping ops — *unless* an analysis proves the op cannot
   trap (e.g. a range analysis proving in-bounds).
2. **Store-to-load forwarding is sound** (same effective address: the store already proved the
   access in-window), and so is redundant-load elimination across a dominating identical load.
3. **Dead-store elimination is illegal** under "same final memory window." If wanted, it needs an
   opt-in caller contract ("this region is scratch"), the same shape as `SpecConfig`'s
   constant-memory / rename-region promises: a false promise is a miscompile, never an escape.
4. **Threads/fibers (§12 C/C++11 model):** any atomic, fence, `call`, `call.cap`, or fiber/thread
   op is a full clobber for memory-value tracking; non-atomic load caching is sound only between
   clobbers.
5. **Function indices are addressable** (`ref.func`, `call.dyn` over the identity table):
   dead-function elimination may only drop functions that are unexported *and* provably
   unreferenced by any table-addressable path.

All of this is encoded once, in a shared **per-`Inst` effects table** (pure / can-trap /
reads-mem / writes-mem / host-observable / control), living next to the `Inst` enum in `temen-ir`
so new instructions *must* classify. Every pass consults the table; no pass carries its own
opinion about purity. (Landed — Phase 1a: `Inst::effects` in `temen-ir`, `removable_if_dead`
derived from it.)

## Architecture  [SETTLED — decision recorded below]

**Crate:** new `crates/temen-opt`, depending only on `temen-ir` (workspace member, same manifest
shape as peval). The existing `optimize_module` + fold/remap machinery *moves* there;
`temen-peval` depends on `temen-opt` for residual cleanup and stays about specialization.

**The block-local-SSA question.** The wire IR's key discipline — values are block-local,
cross-block dataflow only via block params, no dominance analysis anywhere (§3) — is what keeps
the verifier a linear pass, and is untouchable. But global passes (GVN, LICM, SCCP) need to move
and track values across blocks, which in wire form means threading block params through every
intermediate block per pass. Decision: **the optimizer converts each function into a private,
optimizer-internal conventional SSA form** (function-global value numbering, block params as
phis; flat structs-of-arrays, integer indices, arena-per-function per the DOD rules), runs its
passes there, and lowers back to block-local form in one well-tested boundary pass (out-of-SSA
param threading). The wire format and verifier never see it. Same shape as the JIT (Cranelift
converts to its own form too); one boundary to fuzz instead of per-pass renumbering cleverness.
Since #2454 the wire IR may also carry a block's **captures** (values of dominating blocks); every
module-level pass here first takes the module to block-local form (`temen_opt::block_local`, over
`Func::localize`), so the passes themselves still see only block params. What `optimize_module`
and `optimize_linked` hand back is raised again (`Module::raise`, #2637), so a pipeline through
them keeps the smaller form. peval's `specialize` localizes a function only when it first reads
it, raises only the functions it builds, and carries every other function as it came (#2672).
The round-trip is differentially fuzzed as a **no-op** (convert → lower, no passes) before any
pass uses it.

**Debug info:** `optimize_module` currently drops `debug_info`. v1 keeps that behavior but makes
it explicit (`-O` drops debug info, documented); threading line maps through transforms is a
tracked enhancement, not a blocker.

## Testing, fuzzing, benchmarks (the CLAUDE.md obligations)

- **Differential oracle, every pass:** `optimized(args) == original(args)` on the reference
  interpreter — results, trap kind, *and final memory window* — plus randomized module
  generation stressing each new pass (the `tests/optimize.rs` harness extends).
- **Fuzz from the first pass:** a `fuzz/` target — arbitrary module → verify → optimize → must
  **re-verify** and behave identically. The internal-SSA round-trip gets its own no-op fuzz
  target first.
- **Bench from the first pass:** an optimizer on/off axis in the peval bench and the
  Wasmtime-relative harness (size, compile time, run time per backend), so regressions are one
  commit old. Log flakiness to `ISSUES.md`.

## Plan

- [x] **Phase 0 — carve-out.** Created `crates/temen-opt` (`no_std + alloc`, `forbid(unsafe_code)`,
  optional `libm`); moved `optimize_module` + fold/remap machinery out of `temen-peval`; re-pointed
  `temen-peval` / `temen-run`. Pure refactor, no behavior change; all existing tests green.
- [x] **Phase 1 — infrastructure.**
  - [x] **(a) The per-`Inst` effects/trap table in `temen-ir`** ([`Inst::effects`] → [`Effects`]:
    `can_trap` / `reads_mem` / `writes_mem` / `side_effect`; `is_pure` + `removable_if_dead`
    derived). Exhaustive match, no wildcard, so a new `Inst` variant must be classified to compile.
    The DVE pass's `is_removable_if_dead` now delegates to it — one purity oracle. Behavior-preserving
    (the classification reproduces the old whitelist exactly; harness unchanged) and unit-tested by
    category in `temen-ir`.
  - [x] **(b) CFG utilities** (`temen_opt::cfg`): `Cfg` (pred/succ adjacency), `postorder`/`rpo`,
    iterative Cooper–Harvey–Kennedy `dominators` (correct on irreducible CFGs), Tarjan `sccs`, and
    irreducible-aware `loop_headers` (flags *every* entry of a multi-entry cycle). All traversals are
    iterative (no host-stack recursion) and fuzz-safe (out-of-range targets ignored, not panicked).
    `term_successors` now delegates to `cfg::successors`. Unit-tested incl. an irreducible two-entry
    loop, self-loop, and unreachable block.
  - [x] **(c) The internal conventional-SSA form** (`temen_opt::ssa`): `to_ssa` renames block-local
    operands to a function-global `Value` space (via the exhaustive `map_operands`), tracking each
    value's `Def` site; `from_ssa` is its exact inverse. The round-trip is the **identity**
    (`from_ssa(to_ssa(f)) == f`), pinned by hand-built shapes (params/`br_table`/loops/multi-result
    `call`), an interpreter behavioral check, a 5000-case randomized structural test, and the
    `opt_ssa_roundtrip` cargo-fuzz target (reuses `irgen` → round-trip identity + interp-vs-JIT
    differential on the lowered module). Cross-block-use lowering (param threading) was deferred to the
    first pass that needed it — since landed with GVN (`crate::thread`).
  - [x] (d) `OptConfig` (pass toggles) — landed once something concrete demanded it: the **ablation
    benchmark** (`tests/opt_bench.rs`), which needs to disable one pass at a time to attribute a size/speed
    delta to it. `OptConfig { sccp, reassociate, gvn, licm, local_cse, jump_thread }` (all default
    on) + `optimize_module_with` / `optimize_func_with`; `optimize_module` is the `all()` pipeline
    unchanged. Only the global/analysis passes toggle (six then; every Phase 3/4 pass has since added
    its own — twelve now) — the always-on intra-block canonicalization is the shared substrate and the
    honest "no optimization" baseline. Budgets landed with the first budgeted pass, the Phase 3
    inliner (module-wide instruction budget + `MAX_CALLEE_INSTS`).
- [x] **Phase 2 — global scalar passes.**
  - [x] **SCCP** (`temen_opt::sccp`): sparse conditional constant propagation on the internal SSA
    form — a `Top ⊒ Const ⊒ Bottom` lattice propagated across the CFG (through block-parameter phis
    and loops) together with per-edge executability, so a value is only marked varying on account of
    edges that can actually be taken. The transfer function reuses `try_fold` (interpreter-exact), so
    a trapping/effectful op is never marked constant; the rewrite materializes constants and resolves
    constant branches, then the existing fixpoint prunes/DCEs/merges. Runs first in `optimize_func`.
    Because it only materializes constants, lowering needs no block-param threading. Differential +
    structural tests (`tests/sccp.rs`: multi-pred const param, cross-block branch resolution,
    loop-invariant fold, trapping-div-not-folded) and the `opt_sccp` cargo-fuzz target (gen → verify
    → optimize → **re-verify** + interp differential). The existing optimize/peval harnesses (which
    now run through SCCP) stay green.
  - [x] **Local CSE** (`local_cse` in the `optimize_func` fixpoint): intra-block common-subexpression
    elimination — a *pure* instruction (per the Phase 1a effects table) whose op and operands match an
    earlier one is rewritten to that result and left for DCE. Operands are canonicalized to their CSE
    roots first, so equal expressions from equal subexpressions collapse too. Only pure ops qualify
    (a load/atomic/call may trap, read changing memory, or have effects — never CSE'd); single-block,
    so the earlier def trivially dominates, no param threading. Tests (`tests/cse.rs`): redundant add
    deduped, nested equal subexpressions, and identical loads **not** deduped. Covered by the
    `opt_sccp` fuzz target (now exercises the whole `optimize_module` pipeline).
  - [x] **Global GVN** (`temen_opt::gvn`): value-number **congruence** (a block parameter is congruent
    to the value passed to it when every predecessor agrees), iterated to a fixpoint, so a
    recomputation at a **multi-predecessor join** is recognized as redundant even though its operands
    are fresh parameters — the case `merge_blocks` + `local_cse` cannot reach. A congruent value whose
    definition **dominates** the redundant one is threaded to it by adding block parameters + edge args
    along the intervening edges (the internal SSA form's first cross-block-use lowering); new params
    are typed via the verifier's `func_value_types`, so the threaded IR re-verifies. Only pure ops get
    a shared number (loads/atomics/calls stay unique). **Constants are never threaded** (the same cost
    model `licm` uses): a constant is free to rematerialize, so replacing a congruent one with a
    *threaded* dominating constant only adds block params — pure overhead. This also **enables
    de-relooping**: LLVM's relooper encodes irreducible control flow as a dispatch variable set to a
    local constant at each predecessor of a `br_table` header; if GVN threaded those into params,
    `jump_thread` could no longer see them, but leaving them local lets it resolve the dispatch per edge
    until the header dies — recovering the irreducible CFG that **Temen IR runs natively and wasm can't
    represent** (measured: transpiled-from-wasm `irreducible` kernel 1.17× → 0.40× vs Wasmtime,
    `tests/opt_bench.rs`). Runs before the per-function cleanup. Tests (`tests/gvn.rs`): diamond-join
    redundancy, a derived two-level expression across a diamond, a redundant **constant not threaded**, a
    hand-built dispatch loop **de-relooped** by the pipeline, impure loads at a join **not** deduped, and
    a 600-case randomized branchy-DAG differential (behavior preserved + optimizer demonstrably firing);
    also covered by the `opt_sccp` fuzz target (whole pipeline).
  - [x] **Branch & select simplification** (in `resolve_term` / `forward_to_operand`): a
    `br_if`/`br_table` whose targets all coincide (same block *and* args) becomes an unconditional
    `br` (the selector computation dies for DCE, and the now-single-predecessor target merges); a
    `select` with equal arms folds to a copy. Both are no-renumber and compound with SCCP/GVN, which
    routinely emit such degenerate branches/selects. Tests (`tests/simplify.rs`): coincident
    `br_if`→`br` (+ dead condition removed + block merged), coincident `br_table`→`br`, equal-arm
    `select`→copy.
  - [x] **Instcombine peepholes** (`try_fold` + `reassociate`): integer **self-comparison** folds
    (`x==x`/`x<=x`/`x>=x` → 1, `x!=x`/`x<x`/`x>x` → 0; integer only — floats are `FCmp`); and
    **constant reassociation** `(x OP c1) OP c2 → x OP (c1 OP c2)` for associative+commutative ops
    (Add/Mul/And/Or/Xor), which shrinks constant chains an op at a time and exposes CSE (two paths that
    reassociate to `x+8` then share one op). Tests in `tests/peephole.rs`.
  - [x] **LICM** (`temen_opt::licm`): hoists pure, non-trapping loop-invariant computations to the
    loop preheader. Invariance is computed iteratively through block-param phis (a value defined
    outside the loop is invariant; a loop parameter is invariant when every incoming arg is invariant
    or is the parameter itself — the archetypal `x` passed unchanged around the back edge; a pure op is
    invariant when its operands are). An invariant op is cloned into the preheader (operands rewritten
    to preheader-valid values — a dominating value as is, an invariant header param's entry arg, or a
    loop-body **constant rematerialized** in the preheader) and its result threaded back in
    (`crate::thread`), leaving the original for DCE. A **hoist cost model** keeps the threading honest: a
    bare constant is never hoisted (free to recompute — threading one out is pure overhead), and an
    invariant's constant operands are re-emitted in the preheader (`Threader::emit`) rather than threaded,
    so a worthwhile hoist still fires without dragging a constant around the loop (measured: size-neutral
    on hoist-free loops, smaller output on real-invariant loops — see `tests/opt_bench.rs`). Sound by
    construction (pure+non-trapping speculated above the loop) and conservative on shape (reducible
    single-header loops with a unique preheader only). Reuses the shared `vn` / `thread` modules.
    Tests: invariant op hoisted out of every loop (SCC check) + variant op stays, behavior preserved; a
    bare invariant constant is *not* hoisted, while an invariant op over a loop-body constant still is
    (its constant rematerialized out of the loop); covered by the `opt_sccp` fuzz target (whole pipeline).
  - [x] **Jump threading** (`jump_thread` in the `optimize_func` fixpoint): redirects an edge that
    reaches an **empty conditional forwarder** — a block with no instructions whose `br_if`/`br_table`
    tests one of its own parameters — straight to the resolved target when the predecessor passes a
    constant for that selector parameter. This is the correlated-branch pattern (`if c { … } ; if c
    { … }`) that SCCP structurally cannot catch, because the forwarder's selector parameter meets a
    *different* constant on each incoming edge (so its lattice value is not constant). Sound because
    the forwarder has no instructions (no defs, no effects): entering it only selects a branch, so
    threading past it with the same argument values is observationally identical; the resolved edge's
    args are forwarder-parameter indices, mapped back through the predecessor's edge args to values
    valid there. The fixpoint's prune then drops any forwarder left with no predecessors, and re-runs
    threading so multi-hop chains collapse a hop per iteration. Tests (`tests/jump_thread.rs`):
    correlated branch threaded + forwarder eliminated, behavior preserved; covered by the `opt_sccp`
    fuzz target (whole pipeline, gen → verify → optimize → re-verify + interp differential).
- [x] **Phase 3 — interprocedural.** Budgeted inliner; constant-index `call.dyn` /
  `ref.func` devirtualization through the identity table; dead-function elimination
  (export/table-aware, rule 5 above). All landed (below), plus interprocedural constant
  propagation beyond the plan.
  - [x] **Dead-function elimination** (`temen_opt::interproc::dead_func_elim`): the first module-level
    pass. Call-graph reachability closure from the roots (entry `func 0` + every named export) over
    `call`/`return_call`/`thread.spawn`/`ref.func` edges (the static-funcidx sites
    `temen_ir::offset_func_indices` enumerates); survivors renumbered densely, every funcidx reference +
    export target remapped (names preserved). Because a funcref **equals its funcidx** (identity table)
    and can be a plain `ConstI32`, an indirect dispatch could reach any function, so the pass bails to
    the identity while `call.dyn`/`return_call.dyn`/`cont.new` is present — devirtualization
    (below) removes those first, then DFE applies. `OptConfig.dfe` toggle (default on), runs once after
    the per-function passes; output re-verified; debug info dropped on any removal. Tests in
    `tests/interproc.rs`; covered by the `opt_sccp` fuzz target (whole pipeline).
  - [x] **Budgeted direct-call inliner** (`temen_opt::interproc::inline_calls`): splices a small callee
    into a direct `call` site. A **single-block, straight-line** callee is substituted in place — its
    params bind to the call's args, its instruction results take fresh caller-local indices where the
    call was, and the call's result forwards to the callee's returned values (renumbered through the
    shared `map_operands` map). A **multi-block callee** (internal control flow) is spliced by
    **CFG surgery** (`inline_multi_block_call`): the caller block is split at the call, the callee's
    blocks are appended (targets shifted, each `return` → branch to a fresh **continuation** block that
    receives the return values), and each **captured** pre-call value used after the call is threaded
    through the callee — appended as a pass-through parameter to every callee block and carried along
    every edge (including back edges of loops in the callee) to the continuation. This over-threads;
    the always-on dead-block-parameter cleanup prunes the params that weren't needed. Tail-call callee
    exits are excluded (a separate transform). `InlineLimits` — a module-wide instruction budget and a
    `max_callee` size guard (total, across all callee blocks) — plus the direct-self-recursion skip bound
    growth and guarantee termination; `inline_calls` uses `InlineLimits::OPTIMIZER` (24 / 4096). One
    forward pass finds every site (functions in order, blocks in order including the ones a splice
    appends, each spliced body rescanned in place): the same sites, in the same order, as rescanning
    from the top after each inline, since the budget only falls and a splice only grows its caller.
    The exception is a callee of no instructions, whose splice shrinks its caller by the call; the pass
    does not go back for a site that shrinking makes fit. A multi-block
    splice edits the caller's block list in place and types only the block it splits; cloning and
    retyping the whole caller per splice made it quadratic in a big function (#2147: inlining `hexer`
    under a budget that never binds, 1.8 s → 0.09 s). Debug info survives for every function nothing
    was inlined into.
    `OptConfig.inline` toggle (default on), runs first at module scope so the
    per-function passes fold through the inlined bodies and DFE sweeps the now-uncalled leaf — the
    end-to-end interprocedural story. Tests in `tests/interproc.rs` (single-block leaf inlined +
    DFE-removed, live code across the call site renumbered; a multi-block `abs` callee inlined with a
    captured value threaded through the join; a callee with a **loop** threaded around its back edge;
    full-pipeline devirt→inline→DFE), all re-verified; the peval differential suite + `opt_sccp` fuzz
    target now exercise it on real residuals.
  - [x] **Linked programs** (`temen_opt::optimize_linked`, #2147): what temen-leng's link runs on every
    nim program it ships. It inlines callees of at most `LINKED_MAX_CALLEE` (6) instructions,
    canonicalizes every function (the always-on fixpoint of `optimize_func_with`, every optional pass
    off), then raises every function into dominance form (`Module::raise`, #2454), which also numbers
    its blocks in **reverse postorder** and drops the ones the entry cannot reach.
    - **The cleanup folds no floats** (`OptConfig::floats` off): a host linker and the in-guest one
      (built without `libm-floats`) must produce the same module, which the self-hosted lane's fixed
      point requires, and a float fold can differ between them.
    - **What it buys** (#2147): leng's output carries many single-predecessor blocks, block
      parameters fed constants and dead values. On `hexer` the cleanup removes 14% of the
      instructions and a third of the blocks; `hexer d` runs 20% faster on the bytecode engine and
      3% faster on Cranelift, which compiles it 7% faster. On the host, a card program links up to
      0.05 s slower and comes out 20–27% smaller.
    - **Why not more.** SCCP, CSE, memory forwarding and jump threading take four times as long
      and save 0.1% more instructions. With the cleanup, an inline limit of 12 saves 1.2% more
      instructions but makes `hexer` 18% larger and slower to compile, and 24 saves no more than 12.
    - **A speed link** (`LinkOpt::Speed`, `temen-link --opt:speed`, #2816) is for a program whose
      hot loops call small procs; the program asks for it. It repeats the inlining round with the limit
      doubled each time, up to `LINKED_SPEED_MAX_CALLEE` (96), each round's budget half the program
      it starts from, so the smallest callees go first. One round at 96 spends its budget on the big
      callees early in the program, and on nisaba's regex kernel never reached the hot loop's helpers:
      61% more instructions than the default link. The cleanup is the default's: after the rounds,
      every optional pass saves 0.1% of the kernel's instructions, and takes `hexer`'s link from 18 s
      to 4–5 minutes. On the kernel (a 1 MB search, `-d:danger`) it runs 34% fewer instructions and
      36% less time on Cranelift, from a program 63% larger. The self-hosted toolchain keeps the
      default.
    - **A speed round grows no caller past `LINKED_SPEED_MAX_CALLER` (8,192) instructions** (#2833).
      A splice is rescanned and the later rounds inline into the copies earlier ones made, so a DAG
      of small callees unfolded into one caller, a copy at every path, bounded only by each round's
      budget. Two functions of unir's store unit grew from 368 and 269 instructions to 494,265 and
      88,032, and `hexer`'s speed link stopped finishing:

      | a speed link of | before | limit 65,536 | limit 8,192 | the default link |
      |---|--:|--:|--:|--:|
      | unir's store unit and a 6-line program: link | 158.6 s, 6.24 GB | 43.9 s, 1.93 GB | 5.8 s, 0.25 GB | 1.6 s, 0.13 GB |
      | its start on Cranelift | 35.3 s, 6.48 GB | 20.8 s, 2.27 GB | 2.1 s, 0.16 GB | 1.0 s, 0.11 GB |
      | `hexer`: link | unfinished at 12 min, 12.6 GB | unfinished at 6.7 min | 13.6 s, 0.51 GB | 6.9 s, 0.39 GB |
      | `hexer`: the program | | | 5.51 MB | 2.08 MB |

      65,536 still left many functions near the limit, and an in-place splice rebuilds its whole
      block, so building each is quadratic. nisaba's regex and transform kernels, whose largest
      function is 1,752 instructions, link byte for byte as without the limit, and so does every
      default link: the default round and the optimizer's inliner take no limit (`usize::MAX`).
      A function already past the limit, as `hexer`'s `evalImpl` (8,869), takes no more inlining.
      On `hexer d` the capped speed link runs 10.6% fewer instructions than the default link:
      4,620 M a run against 5,165 M (callgrind over two runs less one, with an eager compile,
      `TEMEN_JIT_LAZY=off`). Its decode, verify and compile take 51.6 G instructions against
      24.5 G.
    Fuel is charged per taken back edge (INVARIANTS #9), which every engine reads off the block
    indices: a branch to an equal-or-earlier block. In reverse postorder that is exactly a loop's back
    edge, while leng's own order puts an `if`'s join before its arms; on `hexer` that was 63% of its
    fuel checks. `raise` remaps the debug positions that name a block or a value. Tests in
    `tests/linked.rs`; the `opt_sccp` fuzz target checks it against the interpreter beside
    `optimize_module`.
  - [x] **Constant-funcref devirtualization** (`temen_opt::interproc::devirtualize`): a
    `call.dyn`/`return_call.dyn` whose `idx` is a compile-time-constant funcref (a
    `ref.func k`, or an in-range `ConstI32 k` — a funcref is a plain `i32`, the identity table) and
    `funcs[k]`'s signature matches `ty` → rewritten **in place** to a direct `call`/`return_call`
    (matching signatures ⇒ matching result arity ⇒ no renumbering). The sig check is load-bearing: a
    mismatched/out-of-range index is left as an indirect call so it still *traps* identically rather
    than silently calling the wrong function. `OptConfig.devirt` toggle (default on), runs before
    inlining so a devirtualized call becomes an inlining candidate — and, with the indirect dispatch
    gone, DFE's gate lifts. Tests in `tests/interproc.rs` (devirt → inline → DFE end-to-end; a
    signature mismatch is left to trap); peval differential + `opt_sccp` fuzz cover the pipeline. This
    completes the Phase 3 trio (**devirt + inliner + DFE**); multi-block-callee inlining (below) has
    since landed too.
  - [x] **Interprocedural constant propagation** (`temen_opt::interproc::const_prop`): a monotone
    interprocedural fixpoint computes, per parameter, the join of the value passed at every call that can
    reach it (lattice `Bottom`/`Const`/`Top`); a parameter that resolves to a single constant is
    materialized in the entry block and its uses rewritten (the signature is unchanged — the parameter is
    left dead, callers keep passing it). The per-function passes then fold through it (branch resolution,
    arithmetic) and DFE reclaims the now-dead code — the win the vs-Wasmtime data pointed at
    (interprocedural transforms are temen-opt's JIT edge, since Cranelift is per-function). Complements
    inlining: it reaches callees **too big to inline**, where inline+SCCP cannot fold the constant
    (ablation `const_prop` case: **+100 B**, an isolated win no other pass reproduces). The fixpoint also
    resolves the **const-funcref-callback cascade**: a constant funcref (a `ref.func` or in-range
    `ConstI32`, both read as their funcidx) propagated into a dispatcher's parameter makes its
    `call.dyn` index constant, so the **re-run of devirt** after this pass turns the indirect call
    into a direct one (then inlines). Runs after devirt, before (a second) devirt + inline. **Soundness**
    rests on seeing every call that can reach a parameter: a direct call feeds its callee; an indirect
    call whose index resolves to a signature-matching constant funcref feeds exactly that target (a
    mismatch/out-of-range index traps and reaches no one). Values we cannot see are seeded `Top` and
    never substituted — the entry, exports, `ref.func`/`thread.spawn` functions, loop-header entries
    (a parameter there is a phi) — and the pass **bails** on any `cont.new` (a funcref run later with
    resume-time args) or if any indirect index is still `Top` at the fixpoint (an unknown funcref could
    reach anything). Note the lattice reads a *block* parameter (a non-entry-block phi) as `Top`, not as
    the function parameter of the same local index. `OptConfig.const_prop` toggle (default on). Tests
    (`tests/interproc.rs`): a constant arg folds a callee branch; differing constants aren't specialized;
    exports left alone; a constant funcref devirtualizes through its dispatcher; a non-uniform funcref
    stays indirect; a runtime arg at a resolved indirect call blocks specialization; an unresolvable
    index bails; a block parameter is not read as a function parameter.
- [ ] **Phase 4 — memory passes.** Redundant-load elimination + store-to-load forwarding over
  the effects table (clobber rules 2/4); opt-in scratch-region contract for DSE; simple range
  analysis so LICM/DCE can touch provably in-bounds loads.
  - [x] **Intra-block redundant-load elimination + store-to-load forwarding** (`mem_forward` in the
    `optimize_func` fixpoint): scanning a block forward, a value is *available* at a location keyed by
    `(address SSA value, offset, load op)` once a load reads it or a full-width matching store writes
    it; a later identical `Load` with no intervening clobber is **removed** and its result forwarded
    (renumbering like `dce_block` — the pass carries its own safety argument since general DCE keeps
    loads as possible traps). Minimal, sound alias model: same location ⇔ same address *value* + offset
    + op; **any** memory write or side effect (store / atomic / `mem.copy`/`fill` / call, via the
    effects table) clobbers the whole availability map, and a plain store re-establishes only the cell
    it wrote. Runs right after `local_cse` so recomputed addresses are already unified. Sound on value
    *and* traps (the earlier same-address, same-width access proved the address in-bounds; `align` is a
    hint). Only full-width same-type store→load pairs forward (`i32/i64/f32/f64`); narrowing/cross-type
    are excluded. A store **clobbers precisely**: it drops cached cells off a *different* base value
    (may alias) or the *same* base with an **overlapping** byte range, and **keeps same-base cells at
    disjoint offsets** — sound under `temen_mask`'s trap-confinement, where two admitted accesses off one
    base differ by exactly their offset gap (an out-of-range address traps, never wraps to alias), so
    disjoint offset ranges are disjoint bytes (the common struct-field pattern). An atomic / `mem.copy`
    / call still clobbers the whole map. **`v128` load/store** participate too (keyed by a distinct
    16-byte discriminator; a `v128.store` forwards to a `v128.load`), with cross-width overlap against
    scalar cells handled by the same byte-range check. `OptConfig.mem` toggle (default on). Tests in
    `tests/memopt.rs` (forwarded store; redundant load across a pure op; the aliasing `a==b` may-alias
    store that must block forwarding; a disjoint-offset store that must *not*; an overlapping-offset
    store that must; `v128` store→load forwarding); the peval differential suite + `opt_sccp` fuzz
    cover the pipeline.
  - [x] **Cross-block redundant-load elimination** (`temen_opt::load_elim`) — the memory analogue of
    GVN. A load whose location a **dominating** access (an earlier load, or a matching store)
    established, with **no memory write on any path between**, is removed and its result forwarded —
    threaded across blocks by `crate::thread::Threader`, exactly as GVN threads a congruent dominating
    value. "Same location" is `(address value-number, offset, op)` — the address by `crate::vn`
    congruence (block-local SSA never shares an operand id). Alias model across blocks is **precise for
    stores**: a between-path store does *not* clobber when it is provably disjoint — the same base
    value-number with a non-overlapping byte range — reusing `mem_forward`'s intra-block reasoning
    (sound under trap-confinement: two admitted accesses off one base differ by their offset gap, an
    out-of-range address traps rather than wrapping to alias). A store off a *different* base
    value-number, or any other write / side effect with unknown reach (atomic / `mem.copy`/`fill` /
    call), still clobbers. The between region must be **acyclic** (loop-carried loads deferred) so the
    source runs once before the load and the partial-block clobber checks (after the source, before the
    load) are valid.
    Sound on value *and* traps (the dominating same-width access proved the address in-bounds). The load
    is removed with a block-local rebuild (general DCE keeps loads as possible traps). Runs per-function
    after GVN (addresses already congruent); `OptConfig.load_elim` toggle (default on). Tests
    (`tests/load_elim.rs`): sequential + diamond-join forwarding, a between-store that must block it
    (checked at `addr==other` where a missed clobber would miscompile), an adversarial loop with a
    per-iteration store that must **not** be eliminated, and the alias-precision boundary — a
    disjoint-offset store in an arm still forwards, an overlapping-offset store blocks it; the whole
    pipeline (18-case randomized
    differential, 46 peval differentials, `opt_sccp` fuzz) exercises it. **Next:** loop-invariant load
    hoisting and an opt-in scratch-region contract for dead-store elimination (DSE needs a
    private-region guarantee to stay sound under shared-memory threads).
  - **No scalar replacement of frame slots** (#2817, closed). LLVM's SROA and mem2reg turn a local
    whose address does not escape into SSA values. temen-opt cannot, because temen IR gives a frame
    slot no privacy to rest on:
    - The window is flat, pointer arithmetic is unrestricted, and the data stack is one region. A
      frame pointer is an ordinary value its caller made: a callee handed `sp + 8` can write `[sp]`,
      and a pointer parameter can equal `sp`.
    - Every nim `var` parameter and every sret passes a data-stack pointer, so in a real program
      something can always reach a frame.
    - LLVM's argument rests on provenance: arithmetic out of an alloca is undefined. temen IR has no
      provenance, which is also why the alias model above lets a different base alias.

    So a frame slot's value stays in memory across any call or any store off another base. The
    frontend knows more: temen-leng knows that a nim local is an object of its own. On nisaba's regex
    kernel, though, a frontend that kept object locals, temporaries and sret results in SSA would save
    about 1% (#2817), so it is not done either.
- [ ] **Phase 5 — close out.** In-sandbox demo (guest runs `temen-opt` on a module and JITs the
  result, peval-demo shape); peval + Wasmtime-relative numbers with the optimizer on;
  fold the settled design into `DESIGN.md` §20 and retire this doc to a tracker stub.
  - [x] **Per-pass ablation harness** (`crates/temen-peval/tests/opt_bench.rs`): leave-one-out
    over the six togglable passes on a corpus of a realistic
    specialization residual + pass-targeted micro-modules, reporting encoded size and both JIT and
    interpreter run time. Every variant is re-verified + interp-differential-tested, so the size test
    is also a correctness/size guard. First findings: the JIT's own optimizer washes out temen-opt's
    scalar passes (native run time flat), so their JIT-path value is size/compile; on the interpreter
    the full pipeline is ~1.3× on an invariant-heavy loop, LICM the dominant run-time pass (~1.17×),
    while LICM/GVN *cost* static size — motivating a hoist cost model. Broaden the corpus (more
    realistic residuals, branch-heavy shapes) and add Wasmtime-relative numbers next.

### Benchmark follow-ups (from `tests/opt_bench.rs`, PR #337)

The first ablation surfaced concrete next steps, tracked here so they aren't lost:

- [x] **LICM hoist cost model (constants).** The clearest actionable finding: on a loop with *nothing
  worth hoisting* (the tight sum loop), LICM still hoisted the loop's constants, adding block-parameter
  threading that grew static size for no run-time gain. A constant is free to recompute, so hoisting one
  only threads a copy around the loop — pure overhead. LICM now (1) **never hoists a bare constant**, and
  (2) when a worthwhile invariant *uses* a loop-body constant, **rematerializes that constant in the
  preheader** instead of threading it in (`Threader::emit`). Result (`opt_size_ablation`): on the
  hoist-free reg-sum loop LICM's size delta is now **+0** (was −10) — it hoists nothing useless; on the
  real-invariant loops the LICM win is preserved *and* output shrinks (heavy-invariant loop 100→94 B,
  licm+cse 77→74 B) because invariant const operands no longer thread. Removing LICM on the heavy loop is
  still ~1.4× (it remains the dominant interp-path run-time pass). A GVN variant of the same cost concern
  is deferred until a corpus case demands it.
- [x] **Broaden the ablation corpus + measure the full pass set.** The harness now leaves out **all
  twelve** togglable passes (was six; `const_prop` joined with its Phase 3 entry) and adds two cases so the Phase-3/4 passes have a shape that
  exercises them: a **memory** case (a redundant same-address load for `mem`, a diamond-join reload
  for `load_elim`) and an **interproc** case (a constant `call.dyn` → `devirt` → `inline` → `dfe`,
  nearly halving the module). The ablation harness re-run; the interprocedural passes turn out to be the
  biggest *size* wins in the corpus. (Still open: more branch/const-prop-heavy shapes to sharpen SCCP.)
- [ ] **Multi-run statistics in the harness.** Single-run numbers show visible variance (one JIT row
  read 2× its neighbors). Report medians + spread over several runs before treating any delta as load-
  bearing.
- [ ] **Track OPT + PEVAL benchmarking in CI.** Today the pass-ablation harness
  (`crates/temen-peval/tests/opt_bench.rs`) and the partial-evaluation bench
  (`scripts/peval_bench_report.py`) are run-on-demand only — their numbers aren't watched over time
  the way the `bench/` vs-Wasmtime harness is (the nightly, non-gating `bench` job). Wire both into
  CI on that same nightly lane so OPT/PEVAL size + speed regressions surface one commit old, per
  `AGENTS.md` ("benchmark as soon as there's anything to run"). This is what replaces the retired
  standalone snapshot reports (`OPT_BENCH.md` / `PEVAL_BENCH.md`, deleted 2026-07-24): committed
  point-in-time numbers go stale silently; a CI lane tracks them like everything else we benchmark.
- [x] **Wasmtime-relative numbers** (Phase 5, DESIGN.md §1a). Wired temen-opt into the `bench/`
  vs-Wasmtime harness behind `--optimize`: the same wasm bytes run on the Temen JIT (transpiled to IR,
  optionally temen-opt'd) and on Wasmtime, both via Cranelift. `compute32 = temen-jit ÷ Wasmtime` best-of-5,
  optimizer on vs off (the `bench/` `--optimize` harness, "Wasmtime-relative"). Headline: **`irreducible` 1.17× → 0.40×**
  (temen-jit 2.5× *faster* than Wasmtime) via de-relooping — temen-opt recovers the irreducible CFG from
  clang's relooped wasm and Temen runs it natively (wasm can't represent it, so Wasmtime pays a
  per-iteration dispatch); the loop kernels also improve (`memsum`/`locals_c` ~1.2× → ~0.96×) from the
  GVN constant cost model tightening loops, and the rest is flat. This is the §1a bar made concrete
  *and* an independent confirmation of the ablation thesis: the JIT re-derives the scalar passes on
  ordinary compute (neutral), and temen-opt's native-speed win is the structural transforms Cranelift
  can't reconstruct (de-reloop, un-thread). The bench falls back to unoptimized IR (with a note) if
  temen-opt output ever fails re-verify, so a kernel is never silently miscompiled.
- [ ] **Note for Phase 3/4 targeting.** Because the JIT backend (`opt_level="speed"`) already does its
  own GVN/CSE/LICM, scalar passes are ~JIT-run-time-neutral; the higher-leverage host-JIT wins are the
  cross-boundary transforms Cranelift *cannot* see — inlining (Phase 3) and memory passes (Phase 4).

### Cost vs. benefit & why normal run paths stay unoptimized (`#1391`)

`bench/src/bin/opt_cost.rs` measures `optimize_linked(Default)`, `optimize_linked(Speed)`, and
`optimize_module` (plus re-verify + JIT/bytecode compile) across the committed `.temen` assets and
four executable workloads separating LLVM `-O2` guests from unoptimized/helper-heavy frontends:

| Asset / Workload | Origin | `raw` JIT compile / run | `linked(def)` | `linked(spd)` | `opt_module` |
|---|---|---|---|---|---|
| `uxn` (9.9k insts) | LLVM `-O2` | `48.2 ms` compile | `20.0 + 39.1 = 59.0 ms` (`1.22×`) | `33.2 + 58.2 = 91.4 ms` (`1.90×`) | `2,016.5 + 37.5 = 2,054 ms` (`42.6×`) |
| `linux_rv64` (29.9k) | LLVM `-O2` | `224.2 ms` compile | `100.8 + 225.8 = 326.6 ms` (`1.46×`) | `370.0 + 525.9 = 895.9 ms` (`4.00×`) | `4,047.1 + 257.0 = 4,304 ms` (`19.2×`) |
| `chibicc` (41.3k) | LLVM `-O2` | `294.0 ms` compile | `115.8 + 291.9 = 407.6 ms` (`1.39×`) | `3,336 + 2,666 = 6,002 ms` (`20.4×`) | `8,009.9 + 331.1 = 8,341 ms` (`28.4×`) |
| `lua_snapshot` (52.8k) | LLVM `-O2` | `354.0 ms` compile | `168.1 + 349.3 = 517.4 ms` (`1.46×`) | `3,667 + 943 = 4,611 ms` (`13.0×`) | `>240 s` (`>678×`, superlinear) |
| `temen-leng` (90.8k) | Nim/leng | `656.4 ms` compile | `358.1 + 629.6 = 987.7 ms` (`1.50×`) | `56.9 s + 7.0 s = 64.0 s` (`97.4×`) | `>240 s` (`>365×`, superlinear) |
| `parse_llvm` (239) | LLVM `-O2` | `454.7 ns` JIT / `13.55 µs` BC | `1.02×` JIT / `1.13×` BC | `1.02×` JIT / `1.11×` BC | `1.01×` JIT / `1.18×` BC |
| `unopt_loop` (20) | Unopt IR | `4.34 ns` JIT / `133.7 ns` BC | `3.70×` JIT / `2.43×` BC (`0 ms`) | `3.71×` JIT / `2.43×` BC (`0 ms`) | `3.69×` JIT / `2.67×` BC (`0 ms`) |
| `jacl_add_small` (22) | Tagged helper | `5.13 ns` JIT / `143.4 ns` BC | `1.15×` JIT / `1.49×` BC | `1.89×` JIT / `1.45×` BC (`0.7 ms`) | `1.80×` JIT / `1.83×` BC (`0 ms`) |
| `jacl_add_full` (33) | 7-blk helper | `6.91 ns` JIT / `216.9 ns` BC | `1.08×` JIT / `1.47×` BC | `2.15×` JIT / `1.72×` BC (`0.6 ms`) | `1.08×` JIT / `1.52×` BC (callee 26 > 24) |

**Decision (`#1391`):**
1. **Normal run paths (`temen_run::run_powerbox_cfg`, `instantiate`, `instantiate_wire`, `browser/`)
   deliberately do NOT run `temen-opt` at load time.** On already-optimized LLVM `-O2` modules,
   Cranelift's own `opt_level=speed` leaves only ~1–2% steady-state JIT headroom while load-time
   `optimize_module` costs 19×–43× (up to >240 s on 53k+ inst VM dispatch functions — minutes to
   hours to amortize), and even `optimize_linked(Default)` adds +22%–50% cold-start latency.
2. **Optimization belongs AOT at link/build time (or after `temen-peval` specialization)** so the
   cost is paid once, never per load:
   - Unoptimized / helper-heavy / dynamic-language frontends (e.g., `temen-leng`, `jacl`-style
     tagged arithmetic) get **1.89×–3.71× JIT** and **1.45×–2.67× bytecode** speedups from AOT
     `optimize_linked(LinkOpt::Speed)` (with `inline_round`'s budget floored at `max_callee` so
     small self-contained modules are not starved of inlining an eligible multi-block callee).
   - Browser/bytecode-only deployments of LLVM `-O2` guests can optionally run AOT
     `optimize_linked(Default)` for `+11%–18%` bytecode speedup at linear link cost.

### Enhancements (tracked, not gating)

- [x] **Multi-block-callee inlining.** Landed (`inline_multi_block_call`). A callee with internal
  control flow is spliced by CFG surgery: split the caller block at the call, append the callee's
  blocks (targets shifted, `return`s → branch to a fresh continuation block that receives the results),
  and thread each value live across the call site through the callee — appended as a pass-through
  block parameter to every callee block and carried along every edge (loops' back edges included) to
  the continuation, with the dead-block-parameter cleanup pruning the over-threaded params. Termination
  is the same instruction budget + total-insts size guard + self-recursion skip as the single-block
  path. (Chose uniform over-threading + cleanup over selective `crate::thread::make_available` — same
  result, simpler code.)
- [ ] Debug-info (line map) preservation through transforms. (`raise` remaps positions, and the
  inliner keeps the positions of every function it did not change; the rest still drop them.)
- [ ] Loop unrolling / peeling under `OptConfig` budgets.
- [x] Interprocedural constant propagation (beyond what inlining exposes). Landed
  (`temen_opt::interproc::const_prop`, Phase 3 above) — reaches callees too big to inline, plus the
  const-funcref-callback cascade through devirt.

## Open questions

- ~~Where exactly the effects table lives: `temen-ir` vs `temen-opt`.~~ **Resolved (Phase 1a):** it
  lives in `temen-ir` next to `Inst`, as `Inst::effects() -> Effects`, so the exhaustive match forces
  every new instruction to be classified before it compiles.
- Whether `temen-run` grows a standalone optimize-only mode (`decode → optimize → verify →
  encode`, no specialization) for AOT pipelines — cheap, probably Phase 0/2 boundary.
- ~~How much of the specializer's CFG-cleanup entanglement moves vs stays.~~ **Resolved
  (Phase 0):** the optimizer + fold/remap machinery moved wholesale; `temen-peval` depends on
  `temen-opt` and re-exports the fold helpers (`crates/temen-peval/src/lib.rs`) — the seam is the
  `temen-opt` public API, as expected.
