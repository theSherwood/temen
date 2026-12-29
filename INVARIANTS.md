# Invariants

The design rules that answer "is this change allowed?" — read this before working on
anything. Each invariant is a constraint the whole tree already obeys; a change that breaks
one is wrong until the invariant itself is deliberately renegotiated with the owner (record
the renegotiation here, dated). Keep this list short: an invariant earns its place by
rejecting real proposals, not by describing the code.

## 1. Small trustworthy core

Every line is potential TCB. Prefer the boring, obvious implementation; no abstraction,
configurability, or cleverness until something concrete demands it. When in doubt, do less.
*Violated by:* any change justified by "we might need it" rather than a failing test, a
measured regression, or a named consumer — but **closing an existing capability's cross-axis gap
is itself a concrete demand (invariant 14), not speculation**. (AGENTS.md prime directive; DESIGN.md §1.)

## 2. Confinement is the access lowering

Memory safety for the host rests on one pass: every guest access is **bounded to `[0, mapped)` or
proven bounded**, and an access that is not admitted **faults** — it is never aliased back into the
window. The verifier secures typing, control flow, and index ranges — **not** memory. The target is
"as secure as Wasmtime"; in-process isolation is not a Spectre boundary.
*Violated by:* any feature that adds emitted-code or window-access surface outside the confinement
regime — new lowerings are suspect by default; prefer reusing an existing guarded seam (as the JIT
serve loop reused `invoke_extra`). (DESIGN.md §1a/§4; the fuzzed hinge.)

**The mechanism is trap-confinement, not masking (restated 2026-09-14).** This invariant said
"masked to `[0, size)`" long after the mechanism stopped being a mask. D63 replaced D38's
`trapnz` + `& (reserved−1)` clamp with a bounds check plus a branchless
`select_spectre_guard(oob, guard_offset, addr+offset)` redirect: on every admitted access the
redirect is a no-op and the address is exactly `mem_base + (addr+offset)`; on a misspeculated
out-of-bounds access it lands on the `PROT_NONE` guard. `temen-mask`'s own header states it
plainly — *"there is **no masking** — an out-of-bounds address is never aliased back into the
window, it faults."* The legacy AND clamp in the wasm-JIT tier was deleted when `#3446` unified
`temen-wasm-jit` onto the 1-level SoftMMU PTE lowering (`crates/temen-wasm-jit/src/softmmu.rs`,
fuzzed via `softmmu_confine`), so every execution tier now enforces trap-confinement with zero
masking/clamping. (The Cranelift JIT's bulk-span path converged in `#2534`: a dynamic-length
`mem.copy`/`mem.fill` is a host helper that bounds both spans through `temen-mask`'s
`span_checked` before it copies, as Wasmtime's `memory.copy` builtin is.) The name `temen-mask`
remains legacy vocabulary for the retired design (`INVARIANTS` #13 — a rename is tracked, not
assumed). Nothing about the security property changed here; every backend now implements
trap-confinement.

**Single-runtime TCB hardening (2026-12-08, `#3187` / `#3191`):** four structural seams now pin the
escape-TCB boundary directly:
- **D74 dominance certificates (`#2454`):** verified in `temen-verify`'s single linear forward pass
  so cross-block captures name only proper dominators without building a dominator tree.
- **Single Cranelift confinement gate:** every guest memory access in `temen-jit`
  (`kernel_engine::emit_confine`) funnels through one branchless `select_spectre_guard` lowering
  (supporting both standardized-VA `BakedImmediate` and `DynamicVmCtx`).
- **Fail-closed machine-code validator (`#2536` / `#2603` / `#2820` / `#2642` / `#3213`):** every
  `JITModule::define_function_bytes` call goes through `validate::define_checked(&CheckedCode)` —
  fail-closed on x86-64 (Linux/macOS SysV and Windows x64) and aarch64 (Linux AAPCS64 and Apple
  Silicon) across fresh compiles, lazy compiles, trampolines, and `CodeDir` replays.
- **Browser foreign-window seam (`#3211`):** wasm32 `target_feature = "atomics"` foreign-window
  minting and indirect function-table dispatch live inside `temen-mem::wasm_foreign` (leaving
  `browser/` with zero function-pointer `transmute`s and zero raw `foreign_mint`/`foreign_release`
  FFI calls).

## 3. Authority moves only down the grant graph

Every capability transfer is mediated by an authority holding both ends: spawn grants,
`child_offer` re-grants, and a parent's grant into its running child (`Instantiator.grant`, op 19,
#2220). No peer discovery, no self-mint transfer channels, no registries,
no ambient names. The one sanctioned residue: a domain offering its *own* export down its
own grant graph. *Violated by:* any path where a domain reaches a capability its ancestors
never granted. (Owner decision 2026-07-23; IMPORTS.md §3.3/§3.6, PROCESS.md §4.)

**Ruling — window-minting authority is the memory budget, and a budget is a ceiling on a subtree
(2026-09-08, #1289 R2; renegotiated 2026-09-30, #1944):** minting or growing an independent
(detached) window is not a separate authority — it **spends `Budget.mem`** (PROCESS.md §5). A
`Budget` is a node of the run's budget tree: per dimension a **ceiling on its whole subtree**, not a
reservation drawn from its parent (the cgroups `memory.max` model, and the model the D66 lanes below
already use). `split` mints a child node whose ceilings are clamped to the holder's and deducts
nothing; `transfer` raises the ceiling of a node under the holder (never a peer's, which would spend
the holder's ceiling a second time), still bounded by the holder's; `read` reports the room left along
the chain. **A use charges every level**: minting a window charges the node that
pays and every ancestor, all or nothing, and succeeds only if every level has room; ending the use
refunds every level. So no subtree ever holds more than any ancestor's ceiling, and every byte a
descendant holds is charged to a grant from above (the invariant). Ceilings may **overcommit**: a
parent may grant ceilings summing to more than its own, and the first to charge wins, bounded by the
parent, so a ceiling is a cap, not a guarantee. A budget reaches a child only through its spawn, never
a peer: the budget named in the spawn pays for the child's window **and becomes the child's
`"budget"`** (#1944 slice 2), so the child's own window counts inside its ceiling and the child's spawns
charge it and every ancestor. A parent that names its own budget without splitting it first shares its
whole ceiling with the child. This replaced Genode-style quota transfer, where a parent's remaining dropped by exactly what
the child's rose and a shortfall cascaded up the ancestry as a transactional request. *Caveat closed
(2026-09-16, #1502; nodes 2026-09-30, #1944):* `Budget` is **durable** — the artifact carries every
node the handles of the whole cut reach (the root's and each detached descendant's, numbered once), with
its ceilings, its charges and its parent, so what a domain charged before
a freeze stays charged after it and a thawed subtree is still capped by every ancestor (a fresh
re-grant would have let it spend that again). The thaw may **lower** a node's ceilings through an
embedder hook (`Host::set_budget_thaw_hook` — a re-hosted domain under a tighter ceiling), never
raise them; no hook ⇒ verbatim. *Refund on child end (2026-09-29, #1864, owner decision):*
`Budget.mem` accounts **live** windows, not lifetime mints — when a detached child ends (joined or
reaped), its window's bytes return to every level charged for it, so a parent can spawn, join and
spawn again within one window's worth. A child frozen with its parent stays charged (the artifact
carries the charge), and its relaunch after the thaw hands the window back when it ends (#1971). A
spawn refused after its admission charges nothing (#1975). The bytecode drivers still return a child's
*lane* at admission — a tracked gap (#1600), not a second rule. *Fuel (2026-09-30, #1944 slice 3):*
fuel is charged up the chain like the window: a domain's vCPUs draw it in chunks from the node that
pays for the domain (the run's root node, or the budget named in a detached spawn), each draw charged
to every level, and a vCPU that ends or freezes refunds the unburned rest of its chunk. So no subtree
burns more than any ancestor's fuel ceiling, and a spawn's per-child fuel `quota` is retired (the
spawn record has no field for one, #2091). The run's own node carries the embedder's fuel limit
(`Limits.fuel`): it bounds every draw, but a guest's `read`, `split` and `transfer` bound fuel by the
budgets below it, since what is left of it differs by engine (each draws on its own schedule). Every
host grants it, the default fuel when it names none: the CLI, the C API, the browser, and the JIT's
compile-once programs, which re-arm their fuel cell for each run (#2113). *Node 0's other dimensions
(owner, 2026-10-06; #2337):* a guest sees node 0's `mem`, `channel`, `spawn` and `maps` as it sees any
level's, so the embedder's grant bounds what its reads report. They stayed hidden while the carve
spawned (#1867): showing them would have bounded every budget's `spawn`, which the carve's
budget-funded spawns refused. *Spawn and channel (2026-09-30, #1944 slice 3):* a node's `spawn`
ceiling counts the live vCPUs of its subtree (the cgroups `pids.max` model). A detached child's first
vCPU is charged with its window at the admission, so a spawn-0 budget funds no child, and handed back
with the window when the child ends. Every other vCPU a domain makes (a thread, a fork twin, a spawned
process) is one `spawn` of the domain's node from when it is made until it ends, refused past a ceiling
as the live cap refuses it (`thread.spawn` traps `ThreadFault`; `fork` and `posix_spawn` return
`-EAGAIN`) (#2001). A fork twin's copy of its parent's window and a spawned process's window are new
windows, charged to `mem` of that node, the twin's with the growth it copies, before the process
exists, and handed back when it ends; an exec moves the charge to its image's window, the image's
declared memory: what that needs past the caller's window is charged first, all or nothing, and what
the caller's held past it goes back (#2106, #2110, #2332). A thaw re-charges what it rebuilds: the
threads it re-creates, a relaunched child's lease, its regions and stores. That is past any ceiling,
since the artifact's use was granted, but never past the process's pools: one they have no room for
is not rebuilt (a thread or a detached child ends with `ThreadFault`; a region or a store refuses the
thaw), and what the thaw charged for it goes back (#2318). *(2026-11-24, #3100: no longer the
whole rule. The artifact is untrusted (owner decision 16), so before its region rebuild a restore
bounds the cut's windows by `mem` — each carried node's ceiling as the hook left it, and the
restoring host's own `mem` — and its §13 regions by the restoring host's `channel`, a sparse holder's
windows counted by the rule the thaw charges by and a flat or dense root's by its span; a cut that
does not fit is refused, not thawed past the ceiling. Still past any ceiling: the root's declared
window, which the embedder chose to run (its growth is bounded), and what a thaw re-creates beside
the windows and regions — rebuilt named-capability stores' `channel` (charged in the restore's grant
step, before that check), pipes' `channel`, page-map runs' `maps`, re-created fibers' `mem`,
threads' `spawn` (#3160). **Closed 2026-12-08 (#3034 / #3096 / #3149 / #3159 / #3160):** in the
unified `temen-runtime` thaw trust boundary, restore now accounts cut-wide `mem` (root growth,
nested windows, `SharedRegion`s, pipe worst-case `cap`, and `FIBER_STACK` per fiber) and `tasks`
(root + live threads + nested domains) directly from the artifact's contents, reconciles
`BudgetTree` root usage + bottom-up subtree monotonicity against `cfg.limits`, bounds window
reservations (`reserved_log2`) against the restoring host's cap, and requires + attenuates
`GrantKind::Jit` before allocating any memory or spawning any carrier. Only the root's declared
window remains past any ceiling.)* The run's own node holds
the embedder's grant (#2113): `Limits` sets its `mem`, `channel`, `spawn` and `maps` ceilings
(`Host::set_grant`), and a run whose embedder names none holds modest defaults, since a default must
not let a guest crash its host (owner, #2268): 4 GiB of `mem` and of `channel`, and no `maps` ceiling
at all, since every run's mappings are already held against the process's own limit. The root is charged to
it as a child is to its budget, on every engine: its window and main vCPU when an activation opens
(`Host::begin_activation`), past any ceiling, since they are what the embedder chose to run, but
never past the process's pools of mappings and of address space (a run the process cannot hold ends
with `ThreadFault` before it starts; every domain's window is held against the address-space pool at
its admission, #2305), and everything it makes after, its growth and its processes' windows included. A pipe's worst-case FIFO is charged to the
`channel` of the node of the domain that minted it, and every ancestor, until its last end closes. A
region a guest mints is charged there too, its bytes, until no domain holds it; a domain lets go of a
region when it closes its handle (`SharedRegion.close`, #2358), and a domain a budget paid for lets go
of the rest when it ends, while a run's root keeps its own for its embedder (#2111).
Host memory a guest grows through a capability (a file's bytes; a pipe's, socket's or captured
stream's queue; a job's output; a process's environment, #2345; a table of names, descriptors,
listings or mappings; a POSIX process's heap records, arguments, working directory and `getenv`
copies, #2373) is
`channel` of
the node of the domain the capability's state was granted to, and every ancestor, plus one `maps` for
each buffer of 128 KiB or more: charged before it is allocated, refused with an errno past a ceiling
(`-ENOSPC` from a filesystem, `-ENOMEM` elsewhere), never an abort, and handed back as it shrinks or
goes (#2306). A fork twin's copy of that state, or a spawned child's, is the guest's own act: it is
charged with the fork, within every limit, and a provider with no room for it refuses the fork
(`-EAGAIN`) or the re-grant, having registered nothing (#2373, #2428). A descriptor a guest causes
holds one of the process's pool over its soft
`RLIMIT_NOFILE` while it is open, and is refused with `-EMFILE` past it. A stack an engine keeps in
host memory (the bytecode engine's register file) is `mem` of its vCPU's domain past the
`FIBER_STACK` the vCPU's own charge pays for, plus its one `maps` from 128 KiB, and growing past a
ceiling is `StackOverflow` (#2336). What a capability keeps per guest with no budget dimension of
its own has a fixed bound and an errno past it: a POSIX process's descriptors and the personality's
process table (#2306, #2345), a spawn's grant list (#2349). A
fiber `cont.new` makes is `FIBER_STACK` (256 KiB) of its domain's `mem` while it lives: charged to
the domain's node and every ancestor, `FiberFault` past a ceiling, and handed back when the fiber
returns or its domain ends. A freeze hands it back as it flattens the fiber, and the thaw re-charges
each fiber it re-creates, as threads (#2112). A fiber the runtime makes to serve a dispatch is
mechanism, charged to nothing. A freeze carries no node's `channel` use: the thaw re-charges each
pipe and region it rebuilds to the thawing root. An exec keeps its domain's node, so a child cannot
exec its way out of its budget.

*No code exceeds its grant (owner, 2026-10-06):* every resource a domain uses is charged to a grant
from above, so no code can use more than it was granted, and the root is a domain like any other,
its grant the embedder's. The gaps are tracked, not exceptions: the pipe ends a spawn refused after
its admission re-granted (#2120), and the wasm-JIT's emitted `thread.spawn` (#2007) and fuel (#1997).

**Ruling — parallelism is a granted resource, bounded at dispatch, ceiling with per-child lanes
(2026-09-21, D66 / #1586):** how many of a domain's subtree may be *running at once* is authority,
and it moves down the graph like every other. Until D66 no runtime represented it per domain —
`max_vcpus` bounded task *count* (parked tasks included), host parallelism was a global worker count,
and on the JIT a §14 detached child was one OS thread, so a parent held whatever the OS allowed. Now a
domain holds a **lane cap**, checked when a worker picks one of its tasks and released on
park/finish: a task preempted at its quantum keeps its lane, as a JIT thread holds its lane from
resume to park (#2237). A parent grants a child a lane ≤ its own cap, with Σ granted lanes ≤ the
parent's cap enforced at grant time, and a running task counts against its own lane and every
enclosing one.
The model is a **ceiling**, not a transfer: the parent's own tasks may fill any lane it holds,
including a child's — so 6 / 2 / 2 is *A up to 6, B ≤ 2 contended with A, C ≤ 2 contended with A, B
and C never contending with each other*. The other budget dimensions are ceilings too (#1944), with
one difference: a lane grant checks Σ granted ≤ the grantor's cap, where a budget node may overcommit
its parent. The ceiling was chosen over a hard partition, accepting that a parent can absorb a child's
lane in exchange for not stranding idle capacity; revisit if a workload needs the guarantee. *Violated by:* a §14 spawn
path that takes a worker without a lane, or a grant that exceeds the grantor's cap. (DESIGN.md §23
"Child-domain scheduling".)

**Simplified single-runtime `BudgetTree` (2026-12-08, `#3187` decision 7 / `#3191`):** the
guest-visible durable `Budget` (`temen_kernel::BudgetTree` / `Limits`) now carries **three
dimensions** — `mem` (guest windows + `SharedRegion`s + `CapPool` host buffers), `fuel`
(IR-anchored fuel), and `tasks` (live `Context`s, cgroups `pids.max`) — plus D66 parallelism
`lanes` (`Σ granted child lanes <= parent.lanes`). Process-wide OS limits (`max_mappings` for
Linux `vm.max_map_count` and `max_fds` for `RLIMIT_NOFILE`) remain enforced as internal host caps
in `temen-mem` and the fd wrapper, outside the guest-visible `Budget` ABI. The legacy
`temen-interp::Host` hook names above (`Host::set_grant`, `Host::begin_activation`,
`Host::set_budget_thaw_hook`) are retired history; all engines now charge through one
`temen-kernel` `BudgetTree` configured via `temen_runtime::RunConfig`.

## 4. Host = mechanism, guest = policy

The host's inter-domain layer is a waiter table, wake plumbing, and lifecycle cleanup —
never scheduling policy. Concretely: FIFO queues, wake-all (the host never picks a winner;
guests race through the admission lock), work-stealing, guest-stated deadlines, no
priorities, no fairness classes, no timeslicing. Scheduling *policy* lives in guest code:
guest-driven fibers (D22), parent-as-scheduler coroutines, worker-domain sharding over the
grant graph. The host holds the waiter table only because it alone can deliver lifecycle
cleanup (death-is-revocation must find parked callers). *Violated by:* any host feature
keyed on caller identity, priority, or ordering beyond FIFO — e.g. per-caller fairness
belongs in guest patterns, not the substrate. (Owner decision 2026-07-24; originally ISSUES.md
I38/I39, now retired — see git history / the issue tracker.)

## 5. Errors are values; traps are for forgery

Fallible operations return negative errnos, probeable on the caller's own error path.
Traps stay reserved for what can never be legitimate: forged handles (a generation never
issued), typing violations on live handles, and escape-adjacent faults. Cancellation is a
value: revocation completes calls with an errno whether the caller was parked mid-call or
calls after — a lifecycle event is never a domain-killing surprise. *Violated by:* any new
trap reachable from a benign race or another party's lifecycle action. (D42; originally
ISSUES.md I41 — retired, resolve via `git log`.)

## 6. One world per domain

A domain's handlers, threads, and fibers share one window, one powerbox, one fuel budget (its
threads draw from the domain's budget node; #1944 slice 3).
A handler trap is terminal for the domain — never resume over half-mutated state. Safety is
serial-by-default with explicit opt-in ladders (multi-consumer serving, threading) whose
cost — the threading discipline — is the guest's stated choice. *Violated by:* partial-state
recovery, transactional handler worlds, or implicit parallelism. (IMPORTS.md §3.6; I37 —
still cited in FORK.md/DURABILITY.md/PROCESS.md; I39 was in the retired ISSUES.md, resolve
via `git log`.)

**One lifetime, too (owner, 2026-07-24):** executors never anchor a domain's lifetime;
ownership does. A domain ends itself (`exit`, or any trap — both domain-wide, on every
engine) or its owner ends it (drop/revocation); spawned vCPUs and fibers are workers inside
the world, never reasons to keep it alive, and nothing implicitly waits for them —
`thread.join` is the explicit wait. Root completion ends the *activation*; in a batch run
the owner leaves with it, so root return/exit/trap tears the domain down, parked daemons
abandoned (non-preemptively: running siblings stop at their next safepoint, so post-teardown
sibling effects are unspecified). Cross-domain waiters parked through a dying domain wake
with an errno (invariant 5 / D37), never hang. *Violated by:* join-all-at-teardown
semantics, an engine where exit/trap leaves siblings parked, or lifetime rules that differ
between batch and reactor — a reactor is the same rule with an owner (the Session) that
stays. (DESIGN.md §12 "Domain lifetime"; jacl timed-wait regression, 2026-07-24.)

**Structured §14 child lifetimes (owner, 2026-12-06, `#3240`):** every non-root §14 child domain
is owned by its spawner; when a domain ends (normal return, `exit`, trap, or `kill`), every §14
child it owns — joinable or `detach`ed — ends with it, before the dying domain releases its D66
lane or wakes its own parent's `join`. `Instantiator.detach` drops the join claim (auto-reaping
while the parent lives), never the parent's lifetime bound. No orphans by default; any future way
for a child to outlive its spawner requires explicit adoption by a consenting ancestor (`#3241`).
*Violated by:* a non-root domain returning or trapping while leaving unjoined or `detach`ed §14
children running under its ancestor's budget.

## 7. Re-execution is recovery

Parks rewind their frames, so a wake — spurious, racing, or post-thaw — simply re-executes
the parked op, which re-drains, re-parks, or re-derives its own waiter state. Calls that
cross a freeze or revocation boundary are **re-issued** (O10): at-least-once delivery,
idempotence is the personality's problem. Recovery never replays captured scheduler state.
*Violated by:* recovery designs that carry waiter/scheduler records in snapshots, or
exactly-once claims. (§3.6 rewound parks; PROCESS.md O10; DURABILITY.md §13.)

## 8. Control plane ≠ data plane

A call into a domain replies with exactly the op's declared results, on every transport and for
the embedder alike: typed scalars and handles, the handles translated into the caller's table,
in a count fixed by the signature. A transport failure is the negative errno in the first result
when that result is an integer, with the rest zero; otherwise it is a trap. Bulk data rides
`SharedRegion` rings the guests own. *Violated by:* a reply that carries a variable-length
payload, a handle that crosses untranslated, or any hot path routed through handlers. (F6;
originally ISSUES.md I39 — retired, resolve via `git log`; the c_shell rings. Renegotiated in
#2738: a reply was one untranslated scalar.)

## 9. The oracle defines op semantics; decline, never diverge

**Pure-IR op semantics** — results, traps, confined linear memory, `setjmp`/`longjmp`, and
IR-anchored fuel — are defined by the stateless **`OpOracle`** (`temen-interp`, ~2.8k lines,
`#![forbid(unsafe_code)]`) together with **`temen-spec`**. The execution backends (**bytecode
interpreter** `temen-bytecode`, **Cranelift JIT** `temen-jit`, and **wasm-JIT** `temen-wasm-jit` —
taxonomy and naming standard in DESIGN.md §3) run only what they can run identically and **decline
the rest** (compile vetoes, routing folds — one shared predicate, one definition). Each fast
backend is differential-tested against `OpOracle`: `temen-bytecode` bit-exact, `temen-jit` and
`temen-wasm-jit` NaN-insensitive. Anything a backend or a step can't handle refuses probeably or
falls back (`Engine::WasmJit` folds unsupported ops to `Engine::Bytecode`) — it never runs wrong
and never hangs where refusal is possible. Differential tests gate every backend feature.
*Violated by:* an IR op or pure-backend behavior without an `OpOracle`/`temen-spec` counterpart, a
second copy of a veto predicate, silent divergence documented as a quirk, or naming that hides
which engine ran (bare "JIT" is ambiguous — say "Cranelift JIT" or "wasm-JIT"). (DESIGN.md
§3/§18.)

**Single-path runtime protocols (amended 2026-12-08, `#3187` / `#3236`):** the legacy 45k-line
tree-walk runtime and the legacy 16k-line `temen-jit` runtime (`os_thread_rt` / `child_exec` /
`instantiator_rt` / `fiber_rt` / `jit_proc` / `native_scope`) are deleted. `OpOracle` carries no
`Host`, no capabilities, no concurrency runtime, and no durability (reaching host/concurrency ops
fails closed with `CapFault`/`FiberFault`/`ThreadFault`). Runtime protocols — threads, fibers,
futexes, §14 children, offers/serve, signals, and durability — now have **one** implementation
path in `temen-kernel` + `temen-runtime` (Invariant 15), shared across `Engine::Bytecode` and
`Engine::Cranelift` rather than declining to a separate tree-walk runtime, and are verified by
**Loom** (`crates/temen-kernel/src/loom_tests.rs`), **deterministic cooperative replay**
(`RunMode::Cooperative`), cross-engine runtime differential tests (`runtime_diff`), and fuzzing.

**Fuel is a checked cross-engine quantity, not an excluded difference.** Fuel is charged at
**IR-anchored safepoints** — one per taken back-edge, per function entry (`call`/`call.dyn`/
`return_call*` and the *top-level* entry), and per `cont.resume` — so `OpOracle`, the
bytecode interpreter, and the Cranelift JIT all charge off the *same* IR structure and a run either
completes on all three or traps `OutOfFuel` at the *identical* safepoint. The differential harnesses
therefore **assert** `OutOfFuel` parity rather than skipping it (`bytecode_diff` bit-exact on the
remaining fuel; `jit_fuzz`/`jit_fuel` on the trap). *Violated by:* a backend that meters fuel on a
different unit (per-op, or a safepoint another backend doesn't charge), a harness that re-excludes
`OutOfFuel` from the equality contract, or a fuel charge added to one engine but not the others.
(INTERP_PERF.md "Fuel unification"; owner-approved 2026-07-25.)

**Observability corollary.** Debugging/tracing is a *view onto* execution, not part of the
semantic contract, and is deliberately tiered by backend (stepping and time travel ride
`Engine::Bytecode` via `temen-runtime::RuntimeDebugSession`; DWARF/gdb want native code) — but
three clauses keep the tiering disciplined:
(a) **facts agree where comparable** — when two backends report the same kind of fact (a
trap backtrace, a source location) they report the *same* fact, differentially pinned
(identical `IrPc`s, the cursor-advance parity); (b) **observation never perturbs
semantics** — debug hooks are inert unless armed, single-step is pinned bit-identical to
run-to-completion, and no guest-visible "am I traced" bit exists; every new debug feature
lands with its own inertness pin; (c) **a tool that can't see something refuses or falls
back — it never reports a fiction** (traced/stepping sessions route onto `Engine::Bytecode` so a
backtrace is always some faithful engine's; checkpointing refuses outside its subset). Genuine
semantic divergences are either provably unwitnessable by the differential (refusal-vs-hang:
diverging *toward refusal* is fail-closed winning, kept as a short enumerated list) or **tracked
debt with a convergence plan** — never quietly normalized.

## 10. Identity is structural

Interface and type identity is the interned shape (D59) — never a nominal name or registry.
The one honest non-structural bit — who terminates a capability — lives in the
non-interposable attest/provenance namespace, so a parent can interpose everything but
cannot hide that it did. *Violated by:* nominal type registries, or trust decisions keyed on
names rather than provenance. (D59; IMPORTS.md §3.1.)

## 11. The top byte belongs to the guest tag

Every pointer-like value — data pointer, funcref, import/cap handle, fiber/thread handle —
lays out as `[tag:8][generation?][index]`: the **top byte (bits 56–63) is reserved for the
guest's pointer-tag** and the VM never stores meaning there, so `generation + index ≤ 56
bits` on every kind. Concretely this caps the window at 2^56 (64 PiB) and holds the fiber
generation to 32 bits. Every backend must **mask** a handle's generation to its field
width on compare (never bare-shift), so a tagged value is inert at the use site. *Violated
by:* a window wider than 2^56, a generation/index field that reaches bit 56, a resolve that
compares an unmasked `h >> shift` generation, or a tag stamped into a value the runtime
sign-tests as `handle | -errno` (invariant 5) — tag only in 64-bit cells, keep the raw
handle untagged at the ABI boundary. (Owner-approved 2026-08-04; DESIGN.md §3c "Uniform
pointer tagging"; the fiber 40→32 trim.)

## 12. Substrate visibility is ancestor-only

A domain can enumerate, address, or affect only its own descendant tree, and every domain
it *can* name arrived through its ancestry: `fork` returns the twin's pid to the parent
alone (the fork factory serving that fork learns the same pid at mint), and reap is
parent-scoped (`-ECHILD` for anyone else). The core manufactures no reachability — no
domain-enumeration surface, no signal-an-arbitrary-id op, no global namespaces. Global
views (a POSIX pid table, cross-tree `kill`) are **personality policy**, assembled from
capabilities passed down the ancestry chain (temen-posix's shared `World` rides the
grant → fork → fork closure chain) — never substrate state. Wakes the core hands a
personality are scoped to the target domain, never run-wide (`interrupt_interruptible_parks`
takes a domain; #863 slice 3 — the three-generation `c_fork` witness pins that a `^C` at the
parent never sweeps the child's park). *Violated by:* a core surface that resolves a pid/TaskId
the caller's ancestry never disclosed, a new run-global sweep reachable from one domain's
signal, or a personality handed more visibility than its grant chain carries. (Owner
decision 2026-08-13; #863; the slice-2 process table deliberately landed in `temen-posix`,
not the core.)

## 13. One canonical form — migrate forward, delete the old path

Every layout, ABI, encoding, and wire format has exactly one live form. A better form does not
land *beside* the old one; it **replaces** it — the same change (or a tracked sequence with an
owner-set deadline) moves every producer, consumer, and committed asset onto it and then
**deletes** the old path. Old on-disk artifacts are recompiled, not accommodated: the host and
every reader assume the current semantics everywhere and never branch on which era produced a
module. A version marker or dual-mode flag is legitimate only as a migration's *own scaffolding* —
it ships with a scheduled removal, never a standing compatibility contract. Fewer forms is the
whole point: one form is a stronger assumption, fewer branches, less TCB; carrying legacy multiplies
incompatible states and erodes what the rest of the tree can assume. *Violated by:* a compat shim,
format-version branch, or `unwrap_or(legacy)` fallback with no convergence plan; a producer left
emitting the old layout after the new one exists; or "old artifacts still use it" offered to justify
keeping a fork. (Owner decision 2026-08-25; sharpens invariant 1 — every retained fork is TCB
surface and an assumption the tree can no longer make.)

**Ruling — a §14 child's placement is a parameter, not a form (2026-09-08, #1289 R3):** whether a
confined child sits in a **nested carve** (a sub-range of the parent's window) or a **detached
window** (its own reservation) is a grant *parameter*, not a second form. The child-side ABI is
byte-identical under both (base 0, its own reservation — DETACHED_JIT.md §4a), and the snapshot codec
has one root-shaped form applied at one more scope — so there is still exactly one child ABI and one
artifact form for the tree to assume. A `SharedRegion` mapped or unmapped is not two forms, and
neither is this. Escape hatch retained: should the host-side carve path (STW broadcast through the
parent's `Mem`) and the detached path ever diverge into two genuinely different mechanisms rather than
one parameterized one, *that* is the #13 violation — closed by a dated deletion of the carve path (the
#1289 Decision-B convergence), never by keeping both.

**Ruling — the nested carve placement is retired; the escape hatch above is invoked (owner,
2026-09-29, #1814, tracked in #1289):** the two placements *had* diverged into two mechanisms. The
tree-walker, the bytecode engine and the wasm-JIT ran a carve child directly over its parent's
backing, so parent and child saw each other's stores live; the Cranelift JIT ran it in its own
window seeded from the carve and copied back at finish. A parent and a carve child that talked
through the carve while both ran completed on the oracle and deadlocked on the Cranelift JIT (#1814)
— a guest-visible divergence on the backend axis, so this was also an **invariant 14 violation**, not
a parked difference. The resolution is the one this ruling reserved: **every §14 child is placed in a
detached window, and the carve path is deleted** — on every engine, with its spawn forms, its
host-side machinery, and the docs that describe it. No live-aliasing fix is built for carves, and no
new feature lands on the carve path. **It is gone (#1867, 2026-10-15):**

- **The carve spawn is gone** (#1867 slice 2): ops 0, 5 and 13 trap `CapFault` on every engine
  (`carve_spawn_refused.rs`), and the carve record went with the record's version word (#2091), so
  #1814's divergence cannot arise. The nested freeze and thaw went with it (slice 3), so no artifact
  carries a carve child, and every window starts at 0 of its own reservation.
- **The one spawn form is the op-17 record** (owner, 2026-09-29, #1863): placed detached, with the
  spawn-time args payload and the pre-mapped region as fields. The carve record is retired, and so
  is op 15's positional form (#2067): every engine traps it `CapFault`, and no producer emits it.
  The record carries no version word: the migration's tag was its scaffolding, and #2091 retired it
  by repacking the record (owner, 2026-10-15), so a layout change moves every producer at once. The
  window is always the child module's declared memory; `size_log2 = 0` asks for exactly that
  (owner, 2026-09-29), so a spawner holding a module it did not build need not know its size — any
  other value must equal it. A query for the size is #1908; growth past it spends the same budget as
  the pages commit (#1909, ruling R2).
- **A child runs a module, never a function of its spawner** (owner, 2026-10-08, #2219): the
  record's `module` is a `Module` handle the spawner holds, and the child starts at that module's
  function 0, its child bootstrap. `module = -1`, which once named the spawner's own program, is a
  forged handle like any other, and the record's word at 4, once the entry, must be 0: each traps
  `CapFault` on every engine (`self_spawn_refused.rs`). "A copy of
  myself" is the host granting the program's child image (`"child"`). Every child binds its manifest
  strictly; one that leaves an import empty on purpose says so with a `VM_EMPTY` grant.
- **Live and bulk sharing is explicit:** a `SharedRegion` pre-mapped into the child (the record's
  `region` and `child_off`), with futex keyed on the region's canonical identity. Argv rides the
  record's spawn-time args payload; results ride the join and the region.
- **What leaned on the carve moved first:** the §2.2 pager (the parent wrote the page through its
  own window — now a byte transfer at supply, #1862); the durable subtree freeze (the `UNWINDING`
  word written into the carve — now the detached child's freeze doorbell; freeze authority has one
  form, #1867). The carve-specific escape-oracle passes and fuzz arms went with the path they tested,
  replaced by detached-window twins (#1867 decision 3). The `Instantiator` no longer names a window
  range (#2433).

## 14. One frontier, consistent across every axis

The set of **accepted** guest-observable capabilities is the *frontier*. New pure-IR ops may be
**spiked on `OpOracle`/`temen-spec`** first, and runtime capabilities on `temen-runtime`'s shared
kernel — the proving ground. The moment a capability is **accepted** — merged as a *supported*
feature, not an experimental flag — holding the frontier consistent is the **highest priority**:
the immediate follow-up is to carry that capability across every axis it can reach —

- **Runtime backend** — `Engine::Bytecode` (`temen-bytecode`), `Engine::Cranelift` (`temen-jit`),
  and `Engine::WasmJit` (`temen-wasm-jit`, leaf accelerator folding unsupported ops to
  `Engine::Bytecode`): `Bytecode` and `Cranelift` share **one** runtime kernel (`temen-kernel` +
  `temen-runtime`), and every backend runs pure-IR ops identically to `OpOracle` (Invariant 9),
  never a limiting workaround.
- **Host target** — native (x86/arm), wasm32, Windows: a guest never behaves differently by platform;
  a capability landing native-first is not done until it reaches the others.
- **Concurrency model** — `RunMode::Cooperative` (deterministic single-carrier multiplex / browser
  `CoopPump`) and `RunMode::Parallel` (multi-carrier OS threads natively and Web Workers in the
  browser) both drive the same `temen-runtime` kernel state machine and carry it identically.
- **Code origin** — the host-translated base module and a §22 guest-JIT unit (`vm_jit_*`,
  runtime-compiled by the guest into the domain's unified dispatch table) both support it.
- **Nesting** — it holds for a confined §14 child, a fork/clone twin, and a spawned thread, not just
  the root.
- **Debugger** — it stays observable under `temen-runtime::RuntimeDebugSession` (`temen-dap`),
  disciplined by Invariant 9's observability corollary (which governs *how* that tiering may differ).
- **Durability** — its live state is capturable + restorable (warm snapshot via `temen-runtime` +
  `temen-snapshot`) and representable in the unified `temen-durable` codec — not a
  `GeometryMismatch` refusal.

Invariant 1 gates *admission* to the frontier (don't spike speculative capabilities — the frontier is
expensive to hold); **this** invariant gates *propagation across* it: once admitted, **no partial
support**. "No consumer yet" never justifies a standing gap — the inconsistency is itself the concrete
demand invariant 1 asks for. A capability's presence on any axis is only ever **closed**, **in flight**
(a tracked issue, worked immediately), or a **recorded exception** below — never parked. A workaround
that sidesteps a gap by capping the guest (pre-sizing a fixed window because emitted code "can't grow
it"; a snapshot that refuses a grown extent) **is** the gap, disguised — not a resting state.
*Violated by:* a capability landed on one axis and left off another it could reach, excused by "no
consumer"; a standing pre-size / over-allocate / refuse workaround with no tracked plan; a "decline"
that hides un-wired support rather than proven impossibility; a spike merged as a supported feature
without either propagation or a recorded exception. (Owner decision 2026-08-27; sharpens invariants
1 + 9 + 13; the #816 warm-coop-grows-but-single-shot-JIT-pre-sizes gap; runtime axes updated
2026-12-08 for the single `temen-runtime` kernel, `#3187` / `#3191`.)

**Ruling — freeze authority is an explicit, attenuating capability (2026-09-08, #1289 R1; closes
O14's conceptual half):** who may snapshot a domain is a capability (invariant 3), not a consequence of
its placement. The platform holds freeze authority over every domain it runs; an ancestor holds it
over a descendant *only by grant*, attenuating down the grant graph like any other authority, and
`attest.freeze_authority` reports the actual holders. Because a snapshot is a read of the window
(PROCESS.md §6), freeze-ability follows window-read authority: a §14 child owns its window, so an
ancestor can freeze it *only if granted*. (A nested carve child, whose window was a sub-range of its
parent's, was freezable by construction until the carve went, #1867.) The converse holds too (owner,
2026-10-01, #1866): reading a detached child's window, as a debugger does, *is* that grant, with no
separate inspect authority; no guest-held inspection surface is built until a consumer needs one
(2026-10-02). Placement is therefore orthogonal to durability, and §6's rule reads:
*confidential = freezable by nobody below the platform; a domain is confidential **or**
ancestor-freezable per grant, not per placement* — a detached child may be platform-durable **and**
ancestor-confidential at once. A detached child freezes as its own root-shaped artifact (the one codec
form, R3); a subtree snapshot is a consistent cut over the parent's artifact and each detached child's,
coordinated by the authority holder. This makes the detached spawn's durable refusal an **un-wired-support** gap
(*in flight* — the run driver cannot yet reach a detached child's `Mem`+`Host` at quiesce, and a thaw
must restore a child's `Attestation`, O14's remaining plumbing), **not** a placement-derived decline
this invariant would forbid; it becomes "refuse unless a freeze-authority holder is registered for this
child" once that lands.

**Amendment — R1's spawn lift is deferred until the capture exists (2026-09-14, #1412):** R1's *end
state* stands and is unchanged: freeze authority is a per-grant capability, placement is orthogonal to
durability, and a durable parent will spawn detached children whose freeze **captures** them. What is
withdrawn is the slice-1 lift of the detached spawn's `!durable` gate, which ran ahead of two things it depends on.
It was applied to the tree-walk oracle alone, leaving the resumable engine and the native thunk refusing
what the oracle admitted — a live invariant-9 divergence that stood six days unwitnessed. And the
safety it moved to the freeze, `detached_live_refused`, ends the run with `Trap::ThreadFault`: a
platform lifecycle action the guest cannot see coming, killing the domain, which invariant 5 forbids in
terms ("a lifecycle event is never a domain-killing surprise"). Refusing the spawn probeably on all
three engines is therefore the resting state until (a) freeze authority is **represented in code** —
`Binding::FreezeAuthority` is that representation (#1440): durable so a thawed parent holds what it
held, and askable through `Host::holds_freeze_authority`. Its first form named a §14 **nested
carve** by the carve's range and went with the carve (#1867). A **detached** child, which owns its
own window and has no sub-range to be named by, is covered by the all-or-nothing form, the one that
remains — and never self-minted: a nested parent read its child's carve, so self-granting there documented a fact,
whereas a detached child's window is *not* parent-readable, so a self-mint would dissolve the very
isolation the spawn asked for. Authority over detached children therefore arrives from above or not at
all — and (b) the per-child-artifact capture lands (#1361), which is what the gate is still waiting on. Then the gate comes out everywhere at once and the rule is
R1's, as written above. Note what this is *not*: it is not a ruling that durable and detached are
incompatible. The gap is un-wired support, tracked and in flight, exactly as R1 classified it.
**It came out on 2026-09-23 (#1361 step 4):** all three engines now admit a durable parent's detached
spawn of an attested-freezable module iff the parent holds freeze authority — asked in the
one shared admission, `Host::admit_detached_spawn` — and the oracle's and the JIT's freezes capture the
child as its own artifact inside the parent's (DURABILITY.md §4).

**Accepted exceptions** — a *genuine impossibility* on some axis, each carrying the owner's dated
approval; adding one always requires owner sign-off:

- ~~**Durability / §13 `Backed` shared regions**~~ *(provisional 2026-08-27; **withdrawn** by the owner's
  R4 ruling, 2026-10-01, #1679):* not an impossibility. A region co-snapshots with its sharing group
  when every holder is in the cut (#2025): the artifact carries its bytes once and the thaw re-aliases
  its pages. A cut that splits a group, or a backing written from outside the VM, is the cut's
  boundary (as for pipes, #1680), on the interpreter and the native JIT alike.

## 15. One path per behaviour

Every behaviour has **one** implementation path. Where a second position is genuinely required — a
second engine, a second concurrency driver, a second host target, a second placement — it is a
**parameter of one shared structure**, never a copy of the code: the shared structure is what gets
maintained, and each position in it is data (a row, a config, a trait impl, a `cfg`), not a fork.
Invariant 13 forbids two *forms* of a datum; this forbids two *routes* through the same behaviour.

The cost model is the point. Every duplicated path multiplies the invariant-14 propagation burden by
one: N copies means every accepted capability must be carried N times, and every divergence between
them is a bug no single test can see. That multiplication — not line count — is what the prime
directive (invariant 1) is actually about.

A suffix is a parameter that escaped into the name space. `compile_and_run_capture_reserved_with_host_durable_mv_interruptible`
is the smell in its pure form: the suffix set *is* the axis set, enumerated as names that nothing can
iterate, rather than as a struct that everything can. (It and its four siblings are now one
`compile_and_run_durable` taking a `DurableRun` — #1690, where each copy carrying a different subset of
the residue had silently dropped the rest.)

**The deliberate second implementation is exempt, and it is exempt by naming its differential.** A
second implementation whose *whole purpose* is to disagree — `temen-spec` restating the semantics
independently of `OpOracle` (`temen-interp`), `OpOracle` vs `temen-bytecode`/`temen-jit`,
`Region::Paged` as an independent reference backing — is not a duplicated path; it is a test
instrument, and the test that consumes it is what makes it legitimate. The rule for admitting one:
**name the differential it feeds.** If no test compares the two, they are not independent
implementations, they are a fork.

*Violated by:* a second run loop, dispatch table, or host-glue family that mirrors an existing one by
hand; a new `*_with_*` entry point where an options struct would do; a test file copied to cover
another backend or axis where a parameterised harness exists; a capability variant added per
parameter combination rather than per parameter. (Owner decision 2026-09-14; sharpens invariants 1 +
13 + 14. Evidence: the six browser driver families and their hand-mirroring bug stream — #1026,
#1339, #1347, #748 — and the 44-entry `run`/`compile_and_run` family; #1414 is the convergence.)

## 16. Runtime-private placement is the guest's

The substrate fixes nothing inside a guest window. Where a runtime-private structure lives inside
one — today the durable shadow arena: the per-context regions a freeze/thaw run spills into, and
the control words every freeze poll reads, in context 0's region header — is **declared by the
module and verified**, never a substrate constant, and never defaulted when the module declares
none. A module without a declaration has no runtime words in its window at all: nothing in it can
poll a freeze, no engine reads or writes its window for one, and the transform refuses to
instrument it (fail closed). A guest already places everything else in its window; a fixed
carve-out is a hole in its address space it cannot see and, by invariant 2, cannot trap on — the
collision is silent by construction, and a window too small to hold the carve-out has the runtime
reading past its end. *Violated by:* a new `*_RESERVE` / `*_BASE` / `*_OFF` constant that claims
window bytes; a runtime that applies a default placement when the declaration is absent; a second
copy of the placement arithmetic (there is one, `temen_ir::durable_abi::ShadowArena`, and every
backend calls it — invariant 15). (Owner decision 2026-09-16, #1503; sharpens 4 — guest = policy —
and 15. It earned its place by rejecting three real proposals in one afternoon: donating heap to
move the guest's data around the reserve, mapping the NULL guard as scratch during freeze, and
widening the session snapshot to make room — each a workaround for the substrate owning a placement
that was the guest's to make. Owner decision 2026-10-21, #2518: the control words, fixed one NULL
guard up until then, joined the arena, so a window too small for that slot — 8 KiB, say — is
durable, and no engine can address a word its window does not hold.) The substrate also fixes the
*protection* of the pages a declared arena lies on: the host reads and writes them outside the
guest's guarded code, so every engine refuses a page op over them, as over the NULL guard (owner
decision 2026-10-15, #2426). The placement stays the guest's; only the protection of what it
declared to the runtime is fixed.

**Update (2026-12, `#3316` / `#3319`):** the in-window durable `ShadowArena` and `temen-durable`
IR→IR shadow-stack transform are **retired**. Canonical host-captured IR frames (`TAG_FRAMES` /
`FrameSnap`) live strictly in host memory and snapshot artifacts — **zero** runtime-private words
now live inside any guest window, on any engine. Invariant #16 remains in force for any future
runtime-private structure: if one ever must live inside a guest window, the guest module must
declare and verify its placement, never a substrate constant.

