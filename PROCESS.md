# Process substrate & OS personalities — processes over domains

> **Status: PROPOSED — design draft v2 (red-team findings folded in), nothing built.** Working tracker for a **process
> abstraction** over the machinery that already exists (§14 nesting, §12 concurrency
> primitives, §13 shared regions, §7 host-extensible capabilities, `DURABILITY.md`
> snapshot/clone). v2 supersedes the earlier POSIX-flavored draft on this branch: the
> design is now split into an **OS-neutral substrate** (few, orthogonal, capability-shaped
> primitives) and **personalities** (POSIX first — it exists to run Bash/BusyBox — with
> other OS-like layers explicitly intended later). Like `WASM.md`/`THREADS.md`, fold
> settled parts into `DESIGN.md` and drop this file when the gaps close.
>
> Proposed decision: **D63** (D62 is currently the last). See bottom of file.
>
> **Single-runtime convergence (2026-12, `#3187` / `#3191`):** the process substrate has landed on
> **one** shared runtime kernel (`temen-kernel` + `temen-runtime`) across `Engine::Bytecode` and
> `Engine::Cranelift` (`RunMode::{Cooperative, Parallel}`), retiring the deleted legacy per-engine
> runtimes (`temen-interp`'s `Host`/`SignalSource` runtime and `temen-jit`'s `instantiator_rt.rs` /
> `child_exec.rs` / `jit_proc.rs` / `native_scope`). Concretely:
> - **Simplified `Budget` (`temen_kernel::BudgetTree`):** 3 guest-visible durable dimensions (`mem`,
>   `fuel`, `tasks`) plus D66 parallelism `lanes`, with `max_mappings` and `RLIMIT_NOFILE` enforced
>   as internal host caps in `temen-mem` and the fd wrapper (INVARIANTS #3).
> - **4 OS-neutral lifecycle hooks (`DomainControl` + `LifecycleHooks`):** replacing the retired
>   21-method `SignalSource` — `set_paused(bool)`, `interrupt_parks()`, async upcall (`arm_upcall` /
>   `take_upcall`), and `end`/`replace_image`/`clone_quiescent`.
> - **Structured §14 child lifetimes (INVARIANTS #6, `#3240`):** every non-root child domain is
>   owned by its spawner and torn down on parent end.
>
> **The carve placement is retired (owner, 2026-09-29 — INVARIANTS.md #13 ruling; #1814, #1289;
> deleted in #1867).** Every §14 child gets a **detached** window (§5). The nested carve — a child in
> a sub-range of its parent's window, and with it the "parent sees the child's memory" superset — is
> gone from every engine: ops 0, 5 and 13 trap `CapFault`. Where this doc
> builds on the nested superset (argv seeding, parent-as-pager, parent↔child futex through carve
> addresses, nested subtree freeze), it is history, and the detached replacement is: the spawn
> record's args payload, a pager that supplies bytes, a pre-mapped `SharedRegion` + canonical-key
> futex, and the detached child's own freeze artifact.

The one-sentence design: **the substrate offers process primitives, not process policy —
exactly as D56 offers concurrency primitives, not a scheduler.** A process is a domain;
every "dial" (memory visibility, interface style, IPC, accounting) is a choice of *which
capability you pass* or *which verb you call*, never a mode flag; POSIX semantics (fds,
fork-returns-twice, signals, errno) live in a guest-library personality that the substrate
never learns about.

---

## 0. Orientation — what already exists (verified against the tree)

- **Domains-as-processes.** §14 `Instantiator` (iface 6). Its live ops on every engine (#2065):
  spawn (17, a spawn record), `join` (1), `poll` (9), `detach` (10), `kill` (12), `child_offer` (14)
  and `grant` (19). Every other op number is retired and traps `CapFault`: the carve spawns (0/5/13,
  #1867), the coroutines (2/3/4/6/7), the positional and named grants (8/11), the positional
  detached spawn (15, #2067) and the demand pager (16), all four folded into op 17's record, and
  `wait` (18, #2066). A child is its own domain: a window of its own, paid from a `Budget`, its own
  powerbox and dispatch table, recursion to any depth.
- **exec exists**: `Module` (iface 8) — host-verified code a guest may instantiate and
  nothing else. **wait exists**: `join` parks only the calling fiber and answers how the child
  ended.
- **Guest-serviced capability**: a child's page faults become calls on its parent's pager export
  (op 17's demand record), so the child parks, the parent services and the child resumes. The
  pump's host-answered calls (`CoopEvent::CapPark`) have the same shape host-side.
- **fork's machinery exists, unexposed**: durable freeze → serialize → restore → thaw
  round-trips on both backends including nested subtrees (snapshot v4,
  `durable_nesting.rs`); `DURABILITY.md` §10: clone "falls out at a quiescent point."
  CoW clone is Phase-4, unlanded.
- **Memory-authority objects exist**: `AddressSpace` (iface 5, attenuable to sub-ranges,
  can mint a child's), `SharedRegion` (§13), demand paging (parent-as-pager).
- **Async exists**: §12 parking-on-blocking — an offloadable host call punts to the offload
  pool and parks the caller; each completion is delivered as it arrives. (The `IoRing` prototype
  was retired by the §12 re-measure, 2026-08-07; iface id 9 stays reserved.)
- **The capability seam is open by construction** (§7/D46): interfaces are data + host
  code, bound by name at instantiation; `self.*` reflection is an always-available,
  **runtime-resolved** intrinsic; acquisition is a granted `Resolver`.

Named gaps (each already a "follow-up" in code comments or docs):

1. **Children are born destitute** — powerbox = `Instantiator` + `AddressSpace` only;
   *"pass-through of the parent's other handles is a follow-up"* (`temen-interp`,
   instantiate op 0). No I/O of any kind.
2. **Guest-serviceable capabilities exist only as the special-cased `Yielder`** — there
   is no general way for one domain to implement a capability interface for another.
3. **No lifecycle ops** — no poll, no parent-initiated kill (§15 names the design), no
   detach.
4. **JIT children run synchronously at `instantiate`** (`instantiator_rt.rs` header;
   park-only-the-calling-fiber is its named follow-up). Spawn cost was a full Cranelift
   recompile per spawn — **now cached** (S1, done): `compile_child` bakes only the *size*
   mask and the window **base is a runtime arg**, so one compiled child is
   position-independent and a per-carve cache reuses it across offsets (my earlier note
   that the JIT "bakes `sub_base` into code" was wrong — corrected). The carve cache went
   with the carve spawn (#1867); a run now compiles each detached child once (temen#2168).
5. **No clone entry point**; no dynamic module loading (bytes → verified `Module`); `fs`
   cap has no directory ops.

---

## 1. Requirements

1. **Process-grade isolation.** Sibling domains mutually invisible (mask-enforced —
   already true); optionally, domains whose memory **no ancestor below the platform
   host** can read.
2. **Self-similarity under nesting.** A domain can *be the OS* for its children —
   pass through, attenuate, or fully virtualize their world — and behavior is identical
   at every depth. Children cannot distinguish a parent-implemented capability from a
   platform one (§14 "host is a role, not a level", taken as a hard requirement).
3. **OS-agnostic.** The substrate encodes no POSIX (no fds, no fork-returns-twice, no
   signal numbers, no errno beyond the D42 convention). Different OS-like layers with
   different semantics must be layerable per-project — and per-*subtree* (a guest may run
   its children under a different personality than its own).
4. **Orthogonal dials, not modes.** Memory-visibility-to-parent, parent↔child interface
   style (sync / coroutine / concurrent), peer IPC style, and resource accounting vary
   independently, without a combinatorial op set.
5. **Attestable protection.** A domain can learn, from an unforgeable source, whether any
   host other than the platform host holds read authority over its memory — so it can
   refuse to handle secrets under a hostile nested host.
6. **Resources attenuate along the grant graph, but accounting is delegable.** A child
   can never exceed what its ancestors granted; yet a child must be able to have a new
   domain created **charged to its parent's budget** (with the parent's consent), not
   carved from its own.

---

## 2. The shape — substrate vs personalities  [PROPOSED]

Two layers above the (unchanged) core VM:

- **Substrate** — OS-neutral primitives: `Domain`, `Endpoint`, window sources, `Budget`,
  plus the existing `Module`, `SharedRegion`, futex, parked completions, durable clone. Exit is
  `(i64, trap kind)`; no channels, no signals, no fds. All of it ordinary §7 capability
  interfaces — **authority-TCB, not escape-TCB** (§2a): a substrate handler bug misuses
  its own authority; it cannot escape.
- **Personalities** — guest libraries + capability recipes. POSIX is the first client
  (fd table, `fork`/`exec`/`wait`, signals-as-doorbell, pipes — enough for Bash/BusyBox).
  Sketched seconds, to keep the substrate honest: an actor personality
  (spawn/link/monitor/mailboxes ≈ `start`+`poll`/`kill`+async endpoints) and a
  deterministic-dataflow personality for durable pipelines. Personalities are recipes:
  `posix_spawn` = "detached window (nested until 2026-09-29) + my budget + `start` + endpoints named
  stdin/stdout/stderr". The substrate never learns a recipe. (The POSIX personality's own `pspawn`
  is served on the process path its `fork` and `execve` share — a caller request, FORK.md §8.7 —
  because its child must be a process its parent reaps with `wait4`, as a fork twin is; like a twin,
  it is not charged to a `Budget`.)

The discipline (prime directive): **design for two personalities, build for one.**
Substrate ops land only as the POSIX personality needs them — but named and placed so the
second personality never forces a re-layering.

### The dials, mapped

| dial | how it's chosen | mechanism |
|---|---|---|
| memory visible to parent? | **which window source you pass** to `create` | `AddressSpace` sub-range (nested carve — visible superset, §14; **retired**, #1867) vs. platform window minter (detached — opaque; the only placement now) — visibility is then a pre-mapped `SharedRegion`, not placement |
| parent↔child interface | **which verb you drive with** | `call` (sync) / `resume` (coroutine) / `start`+`join` (concurrent) |
| peer / cousin IPC | same mechanism as everything else | an `Endpoint` (sync `call.cap` or async via parked completions) granted to both parties |
| who is charged | **which `Budget` you pass** to `create` | budget lineage, not requester identity |
| who implements my world | invisible to the child | every granted cap is host-, ancestor-, or peer-served — indistinguishable (§14) |

No flags. Adding a dial setting never adds an op.

---

## 3. `Domain` — the process object  [PROPOSED]

A domain is created **inert** and assembled, then driven. All ops D42-shaped
(negative-errno `i64`, borrow-only `(ptr,len)` args, fail-closed):

```
create(module, window, budget)      -> domain | -errno     (born suspended, empty powerbox
                                                             + Domain/AddressSpace over itself)
grant(domain, name_ptr, name_len, handle) -> 0 | -errno    (pre-start only; re-grants MY handle
                                                             into its table under `name`;
                                                             child finds it via self.resolve)
start(domain, entry)                -> 0 | -errno           (schedule concurrently; §12 primitives)
call(domain, entry, args…)          -> result | -errno      (synchronous: park caller till return)
resume(domain, val)                 -> status/val           (coroutine step; existing op-3 semantics)
join(domain)                        -> (status, result)     (park calling fiber; existing op 1:
                                                             (0, value) or (trap code, 0), #2066)
poll(domain)                        -> 0 running | 1 returned | 2 trapped   (never parks)
kill(domain)                        -> 0 | -errno           (idempotent; §5 detect-and-kill on the
                                                             child's grant subtree; joiner sees Killed)
detach(domain)                      -> 0 | -errno           (drop claim; auto-reap on completion)
clone(domain)                       -> new domain | -errno  (domain must be parked at a suspension
                                                             point and durable-instrumented; §7 below)
```

Notes:

- **create-suspended + `grant` + seed-then-`start` replaces v1's spawn-time grant list.**
  Simpler (no record format to parse/fuzz — each grant is one call), and it dissolves the
  proc-block seeding-order problem: parent creates, seeds argv/env into the (nested)
  window or a granted region, grants caps, starts.
- The interface-style dial is **per use, not per domain**: the same domain can be
  `call`ed for setup, then `start`ed. Ops 0/2/4 of today's `Instantiator` become recipes
  over one object; **the existing ops stay** (built, tested, CI-gated) as the nested fast
  path until a second consumer motivates unifying — no churn for aesthetics.
- Scheduling honors **D56/D22**: `start` maps onto the existing vCPU primitives (1:1 OS
  thread on the JIT, the deterministic oracle on the interpreter); the substrate adds no
  scheduler and no policy. Fairness across many children = the existing fuel/epoch
  machinery, measured not assumed.
- Exit is `(i64, trap kind)`, un-flattened. POSIX's `$?` 8-bit convention is personality.
- **Teardown is specified, not implied**: a domain's completion (return, trap, kill)
  drops its handle table; drop notifications reach reference-counted resources (an
  endpoint with no remaining servicer fails its parked callers with `-ECONNRESET`-shaped
  errno rather than hanging them). This is the close-on-exit rule that makes pipelines
  terminate.

---

## 4. `Endpoint` — the one communication primitive  [PROPOSED]

A guest-serviceable capability interface: the general form of the `Yielder`, and the
keystone of self-similarity (requirement 2). Whoever holds the **serve end** implements
the interface; whoever holds a **client handle** just sees an ordinary capability.

```
mint(sig)                -> (serve_end, client_template)   (interface signature per §7 —
                                                            declared in the type section,
                                                            verifier-checked at every call.cap)
serve(serve_end, buf)    -> (caller, op, args)             (park until a call arrives)
reply(serve_end, caller, result)  -> 0 | -errno            (resume that caller)
```

- **Client side is invisible**: a client's `call.cap` on an endpoint-backed handle parks
  its fiber until `reply` — indistinguishable from a host-implemented cap. This *is*
  §14's "the parent's own handler / pay-for-what-you-virtualize," made a mintable object
  rather than a special case. A personality is now implementable by **any** guest for its
  children — parent-as-POSIX-kernel, parent-as-pager, sibling-as-service.
- **Async is not a second mechanism**: a client makes the same call; a punting
  (offloadable) dispatch parks the caller — sync vs async is per-call (§12).
- **v1 scope is deliberately microkernel-lesson-sized**: synchronous rendezvous +
  kill-safe cancellation only. Kill of a parked *client* → the servicer's eventual
  `reply` is inert (generation-checked, like every stale handle). Kill of a *servicer* →
  parked clients fail with an errno (see §3 teardown). No reply forwarding, no call
  timeouts, no priority — deferred until a personality demonstrably needs them.
- **Revocation-unparks — the guest-side cancel, pinned (2026-07-22, jacl).** The
  holder-side counterpart of kill-safe cancel: a domain **closing/rebinding a client
  handle completes any of its own fibers parked in a call through that handle** with a
  probeable `CapFault`-style errno. The fiber is never destroyed — it wakes at its call
  site on its own error path and releases what it holds, so the `pthread_cancel`
  killed-while-holding-locks tar pit never enters the design (there is deliberately no
  `fiber.cancel`). It is D37 death-is-revocation turned inward: same wake-with-fault
  path as a provider dying, triggered by the holder hanging up; the servicer's late
  `reply` lands inert via the existing generation check, so the callee side needs
  nothing. Granularity is per-connection (all fibers parked through the handle wake);
  per-call granularity is per-call attenuated handles. This is what makes the
  **racing-fibers liveness pattern** work (a supervisor fiber parks on a
  `memory.wait` timeout and revokes the connection on expiry — O1's resolution) and it
  is the one cancellation primitive the §3.6 fiber slice must build.
  **[BUILT 2026-07-22 — §3.6 slice 1, reference interpreter.]** `Stream.close` is real
  (shared-dispatch, backend-uniform; use-after-close is the D37 `CapFault`); a blocking
  stream read parks the fiber keyed by its handle (`Blocked::CapRead` + the scheduler's
  handle→waiters index); a sibling's close wakes every parked fiber with `-EBADF` via
  `Scheduler::cap_revoke`/`Pending::CapResult`; the park-vs-revoke race is closed by a
  liveness re-check under the scheduler lock. Racing-fibers pinned end to end by
  `temen-interp/tests/revocation_unparks.rs`. Slot-parked (`call.import`) calls, their
  rebind-triggered revocation, and JIT/bytecode-scheduler parity ride the later §3.6
  slices (see IMPORTS.md §3.6 as-built scope).
- **Wire discipline — scalars only; the data plane is explicit (`#2962`).** D42's
  borrow-only `(ptr,len)` args assume the handler is the *host* (validated trampoline into any
  guest window); a **guest** servicer cannot dereference a detached caller's window at all (and
  since `#1867` retired the nested carve, every §14 child is detached). Interposable
  buffer-taking interfaces therefore use **Universal B**: a grouped interface bound by op name
  paired with a companion **`<slot>.msg` `SharedRegion`** minted at grant time by the wirer
  (host or guest), with every servicer copying its input slice out of the region **once**
  before parsing (`exec` migrated in slice 1; `crates/temen-llvm/tests/exec_region.rs`).
  Runtime copy-in/copy-out is **rejected**: it would reintroduce the lift/lower marshalling tax
  §1a defines this VM against.
- **Budget flow: the servicer pays** for servicing fuel (a caller pays only its own call
  overhead). Named consequence: a client can spend its servicer's fuel by calling in a
  loop — a *liveness* exposure inside an existing trust relationship, bounded by the
  caller's own fuel and by personality-level rate limits; never an isolation break.
  (Fuel donation à la seL4 MCS is deliberately not attempted.)
- **Rendezvous order is fixed FIFO.** One pinned, non-configurable policy — required for
  the deterministic oracle to mean anything. ("No policy in the substrate" is precisely:
  no *configurable* policy.)
- **Deadlock is unowned in v1.** Call cycles across the grant graph (A→B→C→A) wedge all
  parties; there are no timeouts (the L4 lesson: timeouts are their own tar pit). The
  escape hatch is `kill` plus a supervisor reading §15 meters (fuel flatline = wedge).
  Timeouts, if ever, are personality policy.
- **Implementation direction — library first (the D56 lesson).** D56 removed the in-VM
  M:N executor as the project's highest-risk unsafe; cross-domain fiber rendezvous is the
  same risk class. So the first build is an endpoint **library** over `SharedRegion` +
  futex (both exist), with runtime support only for handle transfer — falling back to
  runtime rendezvous only where the library measurably can't reach (cross-domain futex
  keys — the O2 spike, promoted to first in the tracker).

### S0 spike results — the library-endpoint path is viable  [DONE]

> **Retired (#1867):** the nested (parent ↔ child through the carve) half below rode the carve path,
> now deleted (INVARIANTS #13, 2026-09-29) — and the Cranelift JIT never supported it (#1814). The
> surviving channel is the region-aliased one: a `SharedRegion` with canonical-key futex.

The go/no-go for "endpoints as a library over shared memory + futex" was: does futex
`wait`/`notify` rendezvous *across domains* on shared backing? Findings, grounded in the
code and pinned by `crates/temen/tests/futex_cross_domain.rs`:

- **Nested (parent ↔ child): confirmed, by construction.** The §12 futex key is the
  *confined absolute* backing address (`Mem::confine_checked` → `window.base() + offset`),
  the scheduler queues waiters under that exact key (`Scheduler::notify` /
  `wait_waiters`), and a nested child shares the parent's backing `Arc`
  (`Mem::nested_view`) and executor. So a parent at `carve_off + a` and its child at `a`
  name the **same** key and rendezvous. Pinned both directions (deterministic
  parent-parks/child-notifies; racy inverse accepting both futex-legal outcomes). This is
  the load-bearing case — a parent implementing a personality for its children — and it
  works with **zero new runtime machinery**.
- **Sibling (region-aliased): value-coherent, but wakeup needs canonical keys.** Two
  siblings aliasing one §13 `SharedRegion` share *bytes* fine (backed-page reads/writes
  route through the shared `back` region — already proven cross-domain by
  `region_grant.rs`), so a ring buffer's **data plane** works sibling↔sibling today. But
  each sibling maps the region at its *own* window offset, so the same region byte has a
  *different* absolute address in each — hence a *different* futex key, and a `notify` on
  one alias won't wake a waiter parked on the other. The `wait`/`notify` **wakeup** is the
  only gap. Fix (scoped to S9, not the spike): when the waited/notified page is `Backed`,
  key on `(backing identity, region offset)` instead of the window-absolute address — the
  exact distinction Linux draws between `FUTEX_PRIVATE` (VA-keyed) and shared futexes
  (page-keyed). A small, localized change in `prepare_wait`/`confine_for_notify` + the
  scheduler key type; **no confinement-hinge contact** (a futex key is a rendezvous
  coordinate, not a bounds check — a wrong key misses a wakeup, it cannot escape).

**Conclusion:** library-first endpoints are viable now for the nested (personality) case;
the sibling case is data-plane-ready and needs only the canonical-key wakeup, folded into
S9. No runtime rendezvous engine is required for either — the D56-shaped outcome the
design hoped for.

### S9 rescope after §3.6 (2026-07-23) — most of Endpoint v1 already exists

The §3.6 unified-execution build (IMPORTS.md §3.6 as-built, slices 1–5b +
separate-module children) constructed, under other names, most of what this
section proposed. Reconciliation, so S9 starts from what is rather than from
the 2026-era sketch:

| S9 proposal | what §3.6 built | status |
|---|---|---|
| `mint(sig) -> (serve_end, client_template)` | `Instantiator.child_offer` (op 14): a client cap over a **running child's** impl-export, shape from the callee's module, structurally interned (D59) | built for the child topology; **guest-side self-mint is the gap** (see below) |
| `serve(serve_end, buf)` — park until a call arrives | `svc.wait` (`call.cap CAP_SELF 10`): parks the domain on its bounded FIFO inbound queue; a caller's enqueue wakes it | built — serve is a *service point*, not a per-endpoint object: one queue per domain, offers multiplexed by `(export, op)` |
| `reply(serve_end, caller, result)` | the handler's **return value** (`cap_reply` wakes the ticket-parked caller; an unclaimed result rides the completion cell) | built — reply is implicit in handler completion; a parked handler is a completed-but-not-replied dispatch (5b), so slow replies don't block the domain |
| client `call.cap` parks its fiber, indistinguishable from a host cap | caller-side parking (slice 3): enqueue + `Blocked::CapReply`, fiber-level since 5a; the slot route (`import.attach` + `call.import`) rides it too | built |
| kill-safe cancel + revocation-unparks | slice 1 + rebind revocation (slice 4); death-is-revocation (D37) covers a dead servicer | built |
| FIFO rendezvous, fixed | the svc queue is FIFO by construction; woken parked handlers resume before new admissions (5b) | built |
| sibling data plane: `SharedRegion` + canonical-key futex | S1b (both backends; per-domain-handle caveat folded into the S1c residue) | built |
| budget: the servicer pays | handlers run on the serving domain's own fuel | built |

**What S9 v1 still is, then — two items, both small next to what's done:**

1. **Guest-side self-mint**: a domain minting a client cap over its *own*
   impl-export to hand to a peer (`export.handle` reifies the *passive* form
   today; the live form is "`export.handle` but `Binding::LiveImpl` at me").
   **The parent-mediated form is BUILT (2026-07-23)**: a live offer re-grants
   into a spawned child (a spawn's named grants — ops 8/11/13 then, op 17's record now — cover
   `Binding::LiveImpl`),
   so sibling-as-service works through the grant graph today — parent mints
   A's live offer, grants it into B, B calls A (pinned in
   `svc_serve_loop.rs`). Self-mint proper (the distrust-parent variant)
   remains the residue.
2. **The serve/reply *split* question**: the proposal's explicit
   `(caller, op, args) … reply(caller, result)` lets one fiber multiplex many
   in-flight calls without fiber-per-handler. §3.6 answered this differently
   — handler-per-dispatch, parked handlers don't block the loop — which is
   simpler and already covers slow replies. **Recommendation: drop explicit
   serve/reply from v1** (YAGNI until a personality demonstrably needs
   zero-fiber multiplexing); revisit only with benchmark evidence.

**Answered 2026-07-23 (owner):**

1. **No self-mint, no peer transfer channel.** A domain must not discover or
   coordinate with arbitrary other domains; every capability transfer stays
   **mediated by an authority in the grant graph** — which is exactly the
   built machinery (spawn grants, `child_offer` + regrant). Self-mint item 1
   above is *dropped*, not deferred. The one residue that survives is
   mediation-consistent: a domain minting an offer over its **own** export to
   grant *down its own grant graph* (a parent serving its children — what
   guest-served exec needs); the granter has authority over the grantee, so
   no new arrow appears.
2. **"Endpoint" is retired as a concept name.** The consumer wants low-level
   substrate primitives, and the substrate's real nouns are what stays: live
   offers, service points (`svc.wait`/`svc.poll`), handler returns. The
   recommendation to drop the explicit `serve`/`reply` split is **confirmed**.

**Serving-substrate review (same day):** a critical walkthrough recorded seven
issues — verdict: the design holds (it is the actor model: domain = actor, svc
queue = mailbox, one world = actor state), but ISSUES.md **I36** (the
`module_serves` fold drops a serving module's whole program to the tree-walk
oracle) is promoted as not-acceptable, and **I37–I40** record the blast-radius,
fairness, serialization-ceiling, and reply-orphan items (two more were already
tracked: fiber-level parks, durability × serving).

### F6 — endpoint RTT budget (model; measured numbers land with S9)

An endpoint is *guest-served*, so a call costs a rendezvous, not a trampoline. The
ordering — and it must be stated so it never silently contradicts §1a's host-call speed
pitch:

| path | crossing cost (model) | notes |
|---|---|---|
| host `call.cap` | 1 trampoline, **0 fiber switches** | the §1a fast path; a host handler runs on the caller's stack |
| guest-served endpoint RTT (nested) | **≥ 2 fiber switches + 1 futex rendezvous** | caller parks → servicer wakes, runs, replies → caller wakes |
| guest-served endpoint RTT (sibling) | as nested, once canonical keys land | + the region-map setup, one-time |
| Linux syscall (reference) | ~0.1–1 µs | the thing personalities are compared against |

Order of magnitude, not a promise: the full nested rendezvous cycle in the S0 test
(parent parks on `wait` → child `notify` → wake → `join`) completes in **well under a
millisecond** (both spike tests report `0.00s` run time) — i.e. endpoint syscalls sit in
the sub-microsecond-to-microsecond regime, fine for **shell-frequency** control calls
(`fork`/`wait`/`open`), and decisively the **wrong** structure for per-byte pipe
throughput (that rides `SharedRegion` bulk data, not per-byte endpoint calls). The
standing mitigation is §14's **pay-for-what-you-virtualize**: a pass-through capability is
a host `call.cap` (top row) — you only pay the endpoint RTT for capabilities a parent
*chooses* to interpose. Real measured figures (endpoint RTT vs `call.cap` vs syscall, all
three engines) are produced with the S9 endpoint implementation and replace this model.

### S1 spike results — JIT children are position-independent  [compile cache DONE]

The JIT re-compiles a §14 child as a top-level guest over its own window; the open worry
(F6/gap-4) was that this bakes the carve into the code, so every spawn recompiles. It
does **not**: `compile_child` bakes only the *size* mask (`& (2^size_log2 − 1)`) and the
window **base is a runtime argument** to `run_guarded`. So one compiled child runs at
**any** carve offset, and a per-carve compile cache reuses it across offsets — not merely
across repeated same-slot spawns. Built and pinned by `crates/temen/tests/jit_instantiate_cache.rs`
(both since deleted with the carve spawn, #1867; a run compiles each detached child once again
since temen#2168, `ChildCodeCache` below):
the same `(module, entry, size)` spawned at two different offsets JIT-compiles **once**
(`temen_jit::child_compiles()` advances by 1), and each spawn still runs correctly confined
to its carve. Scope: **non-durable** children (the shell-applet common case) are cached;
durable/nesting children kept the per-call `compile_child_and_run` path (their baked
per-child nursery made the code un-shareable; deleted with the nested freeze, #1867).
This also *helps* async children: cached code is read-only executable, so the same blob
can back N concurrent OS-thread children.

**Detached children, one compile per run (temen#2168).** A detached spawn (the op-17 record)
recompiled its child's whole module every time, the spawner's own program included.
The child's code now loads its nursery from its vmctx, as it loads its powerbox, cells and
thread domain, so it bakes nothing of one spawn: a run compiles each child once per shape
(`temen_jit::ChildCodeCache`, keyed by the module's digest and every other compile input:
entry, window, `call.cap` thunk, which cells its instances have, table, run
kind), and every spawn instantiates that compile over its own powerbox, window, budget cell
and nursery. Durable and nesting children share it too, and a thawed child finds its code the
same way, by the digest its artifact names. A child holding a `Jit` compiles its own, since the
units it compiles extend its code. An embedder keeps the compiles past the run
with `RunConfig::jit_code`. Pinned by `crates/temen-run/tests/jit_child_code.rs`.

### S1 remaining — async children: the architecture, corrected by integration  [design]

> **Completed by the carve retirement (2026-09-29):** the conclusion below — children keep their own
> guarded window and live channels are `SharedRegion`s, never carve addresses — now holds on every
> engine: the carve placement itself is deleted (INVARIANTS #13 ruling; #1867).

The JIT already has a **1:1 OS-thread executor** (`os_thread_rt.rs`, D56/§12): each
`thread.spawn` is a real OS thread over the shared window with hardware atomics, and the §5
kill-path reaches parked siblings (the kill door wakes them, #2757). So "async children" reuses that, not new
concurrency machinery: `instantiate` spawns the (cached) child on its own OS thread and
returns; `join` parks the calling fiber on the child's completion cell (as `thread.join`
does). This is what makes a pipeline work — child A blocks on a pipe/futex while child B
(another thread) unblocks it — where synchronous-at-`instantiate` deadlocks (the parent is
stuck inside `instantiate(A)` and never reaches `instantiate(B)`). Sequential spawn/wait
(stage 1) works on the synchronous path today, so this precedes stage-2 pipelines, not
stage-1.

**The load-bearing finding (why the obvious design is a confinement bug).** The tempting
shortcut — since S1 proved child code is position-independent — is to run the child
*in-place in the parent's window* (base = `parent_base + carve_off`), so parent and child
share bytes live and the S0 futex rendezvous "just works" on the JIT too. **It does not, and
it is unsafe.** JIT confinement is D38 *check + clamp* (`& (reserved−1)`), and the clamp
confines the **offset** to `[0, child_size)` — but a width-`w` access at the top of the carve
reaches up to `base + child_size + (w−1)`, which the separate-window model catches with a
**trailing guard page**. Densely-packed carves have *no* guard page between them, so an
in-place child could write up to `w−1` bytes past its carve into the **neighbouring carve or
the parent** — a real break of carve isolation (not a host escape — still inside the parent
window — but it destroys sibling mutual-invisibility and the detached/confidential model).
**This is exactly why the JIT runs each child in its own separately-guarded window**, and it
stands: implicit carve-superset sharing is a *nested-synchronous convenience* (seed argv,
read results at `join`), **never** the concurrency channel.

**So the concurrency & communication plane is explicit `SharedRegion` + canonical-key
futex — the same mechanism as siblings (S0), for the same reason.** A JIT child runs in its
own guarded window, so parent↔child *live* rendezvous can't ride implicit carve addresses
(different allocations) any more than two siblings can; both go through a `SharedRegion`
mapped into each, with the futex keyed on the region's canonical `(backing, region_off)` —
not the window-absolute address. The interpreter's `PageProt::Backed { region, region_off }`
already carries that identity; the work is keying the scheduler's futex map (and the JIT's)
on it without colliding with anonymous absolute-address keys — a **cross-backend futex
key-space change** (S9's canonical-key item), which this finding **promotes onto the async
critical path**: it gates JIT concurrent parent↔child, not just sibling pipes.

**Revised async-children plan (own-window + explicit channels):**
1. **Canonical-key futex** (was S9): key `Backed` pages on `(backing, region_off)` on both
   backends — **done** (S1b). Interp keys via `PageProt::Backed`; the JIT canonicalizes through
   a process-global `abs_page → (backing_fd, region_off)` registry (`temen-run` records a §13 `map`'s
   pages, the JIT futex thunks read it) — `jit_futex_region_canonical.rs` pins two aliases of one
   region rendezvousing on the JIT. Unblocks the comm plane for siblings *and* JIT concurrency.
2. **OS-thread children on the JIT**: `instantiate` spawns the cached child in its **own
   guarded window** (safe — keeps the trailing guard) on an `os_thread_rt` thread; `join`
   parks on the completion cell; the child polls the parent's epoch cell (kill-path already
   wired). Copy-in seeds argv at spawn; the child's live channel is a granted `SharedRegion`,
   not the copied carve.
3. **Interp parity check**: the interpreter's parent↔child futex already works via shared
   backing (S0) — but that is the *nested-synchronous* superset, not a portable channel; the
   portable (backend-agnostic) pipe rides the `SharedRegion` path from step 1 on both engines.

The one thing the corrected model does **not** need is any change to the D38 confinement
lowering — the security hinge stays untouched; children keep their own guarded windows.

---

## 5. Window sources & `Budget` — visibility and accounting as arguments  [PROPOSED]

**Visibility = window provenance.** `create`'s `window` argument is a handle to a window
object, and *who holds authority over its backing* is the whole visibility story:

- **Nested** *(retired — INVARIANTS #13 ruling 2026-09-29, deleted in #1867; every child is
  detached)*: a sub-range minted from my `AddressSpace`. I saw the child (§14 superset) — the
  hypervisor relationship: free argv seeding, parent-as-pager, subtree freeze. Geometric
  (power-of-two) attenuation, mask-enforced.
- **Detached**: a window minted by a **platform window-minter capability** — an ordinary
  granted authority (the D46 `Resolver`-shaped acquisition pattern: you can mint detached
  windows only if someone granted you that). No ancestor below the minter holds read
  authority. Numeric quota, host-enforced at mint. **[Consumer-pinned 2026-07-22]:**
  jacl's trust model (a domain that distrusts its spawner and attests
  `window_exposed = false`) requires this built — promoted onto the §3.6 consumer
  critical path (IMPORTS.md §3.6 consumer pinning); `attest` itself is landed.

  *(History: op 15's positional form is retired, #2067. The op-17 record carries each of its
  operands as a field, so what follows describes the record spawn as built.)*

  **[BUILT 2026-07-23 — reference interpreter.]** Decisions taken (each reversible,
  none reshapes what's underneath): the surface is a **new Instantiator op**, not the
  §3 substrate `create(window)` refactor — `instantiate_detached(minter, module,
  grants_ptr, grants_n, entry, size_log2, quota)` (op 15), with `WindowMinter` a new
  capability (`cap_id` 15, `Binding::WindowMinter` → a remaining-byte-quota side
  table; inert under generic dispatch — the minter is spawn *evidence*). The minter is
  **embedder-granted only** (`HostCap::window_minter(quota)` — like `exec`/`fs`,
  nothing ambient). The spawner **keeps kill/join/fuel authority** — detachment severs
  *read*, not lifecycle: the child's guarantee is "my memory is private and `attest`
  proves it", not "I outlive my parent". As built: the child gets a **fresh
  reservation + guard exactly like a root run's** (no D38 contact — the hinge is
  untouched), its own module as self module, data segments materialized into the
  private window, op-11-format named grants, and a `window_exposed = false` /
  `freeze_exposed = false` attestation (tier inherited — in-process is never a Spectre
  boundary; real distrust stays `host_exec`). A quota miss / forged minter / bad
  entry/size refuses probeably (a refused spawn charges nothing); a **durable** domain
  refuses outright (a detached window is outside the subtree snapshot — fail closed;
  multi-window freeze stays O6). **Live offers work detached** — `child_offer` +
  caller parking link through the powerbox Arc, not the window — so private memory and
  live coordination compose. Every engine answers a refusal with its cause's own code,
  from one table (`temen_ir::SpawnRefusal`, #2864): `-EINVAL` for a record the module's
  window cannot hold, `-ENOEXEC` for a module that cannot run as the child, `-EPERM` for a
  durable spawner without freeze authority, `-EBADF` for a budget that is not a `Budget`,
  `-EAGAIN` for lanes the spawner cannot grant, `-ENOMEM` for no room, and `-ENOENT` for an
  import no grant binds. A spawner asks the child's `Module` which import that is: op 2,
  `unbound(grants, n, buf, cap)`, builds and binds a child from the list as the spawn does, then
  discards it, and answers the first import nothing binds (#2874). Op 1, `window()`, answers the
  window a spawn of the module gets, so a spawner can size a budget before it spawns (#1908). A
  refusal after the child's powerbox was built discards it too, which gives back the pipe ends it
  was granted (#2875). Pinned by `temen-interp/tests/detached_windows.rs`: detached
  serve/park/reply round-trip (142), the side-by-side attest report (nested 257 vs
  detached 1), quota exhaustion, forged-budget refusal. **Folded into `Budget.mem` (R2, done):**
  the standalone `WindowMinter` capability and its side table are **retired** — the spawn's budget is a
  `Budget` handle and the mint deducts the window size from `Budget.mem` (`Host::budget_mem_take`),
  so detached VA attenuates down the grant graph and grows by top-up (`transfer`). `cap_id` 15 is
  reserved-not-reused; the embedder grants the authority via `HostCap::detached_budget(mem)`.
  **Pre-mapped region (2026-09-16; the record's `region` and `child_off`):** a spawn naming a region
  aliases a `SharedRegion` of the spawner **whole, read-write, into the child's
  window at `child_off` before it starts** — the child sees plain memory at a fixed offset (no
  `self.resolve`, no `page_size` query, no `map`), and the parent reads the child's output back
  through its own mapping after `join`. It is exactly "grant the region + the child `map`s it at
  `child_off`" done by the host (`Host::premap_admit` / `stage_premap` / `apply_premap`, one path
  through the same `map_region` the `map` op takes): the child holds the region handle (unnamed);
  admission is the `map` op's geometry (region-granularity aligned, above the NULL guard, inside the
  declared window) and refuses `-EINVAL` before the quota take; a wrong-kind handle traps `CapFault`.
  Tree-walk, bytecode, and Cranelift JIT (a real `MAP_SHARED` view) carry it. On the wasm-JIT tier
  two `WebAssembly.Memory`s cannot alias, and the parent and child interleave, so a pre-mapped child
  reads its region interpreted: emitted code addresses the window's own bytes, so a call over a
  window holding a region declines to the interpreter on the flat and the page-checked tier alike
  (#2516). The browser's parallel driver refuses a pre-map. (Until #1414 S4-5b, the op-13
  servicer, which ran a child to completion before its parent resumed, copied the region in before
  an emitted child started and back after it returned, #1527.) This is the bulk data plane for a
  child whose memory the parent cannot address (§13), and the spawn-time args payload's big
  sibling: the payload copies ≤ 16 KiB in once, the pre-map aliases any size both ways for the
  child's lifetime. Pinned by `temen-interp/tests/detached_premap.rs`,
  `temen-run/tests/detached_child_jit.rs` and, on the pump's emitted tier, `coop_tierup_driver.rs`'s
  `coop_tierup_premapped_child_reads_its_region_interpreted`.
- Demand-paged sits between, and honestly: **pager authority is read authority** — a
  domain whose pages are supplied by its parent is visible to it. `attest` (§6) reports
  this.

Trade-offs stated once, honestly: detached subtrees make freeze/clone a **multi-window
snapshot** — new `DURABILITY.md` work (nested subtrees freeze today); nested carves
subdivide parent VA (real in the browser's wasm32 window). Projects choose per child; a
shell would plausibly run coreutils detached and its own helper coroutines nested.
*(Superseded 2026-09-29: there is no per-child choice any more — nested is retired, detached is the
only placement.)*
(Carve *geometry* no longer costs the JIT recompiles — S1's cache is position-independent,
§4 S1 results — so JIT compile-cache pressure is no longer a reason to prefer detached.)

**Accounting = budget lineage.** `Budget` is §15's principle — "every meterable resource
is already a capability with a quota" — promoted to a passable node of the run's **budget tree**
(`temen_kernel::BudgetTree`, `#1944`; simplified in `#3187` decision 7 / INVARIANTS #3): per
dimension a ceiling on the node's whole subtree. The guest-visible dimensions are **`mem`** (guest
windows + `SharedRegion`s + `CapPool` host buffers), **`fuel`**, and **`tasks`** (live `Context`s /
cgroups `pids.max`), plus D66 parallelism **`lanes`**. Process-wide OS limits (`max_mappings` for
Linux `vm.max_map_count` and `max_fds` for `RLIMIT_NOFILE`) are enforced as internal host caps in
`temen-mem` and the fd wrapper rather than guest-visible budget dimensions.

```
split(budget, fuel, mem, spawn)  -> sub_budget | -errno    (a child node: ceilings clamped to this
                                                            node's; deducts nothing)
transfer(dst, fuel, mem, spawn)  -> ok | -errno            (top-up: raise the ceilings of a node
                                                            under this one, clamped to this node's)
read(budget)                     -> room                     (§15 monitoring readout: the room left
                                                            along the chain)
close(budget)                    -> 0                        (give the handle up; the node stays,
                                                            capping what was spawned from it)
```

A domain's consumption charges the node it was created with **and every ancestor**, all or
nothing, and the charge is refunded to every level when the use ends. Requirement 6 then costs
**zero mechanism**: no subtree can exceed any ancestor's ceiling (D19's invariant, kept), and
"child asks parent to create a process charged to the parent" is either (a) the parent split a
node for the child, or (b) the child calls a **spawn endpoint the parent serves**, and the parent
creates the domain against its own node — its consent is that it services the call.

**Window-minting folds into `Budget.mem` (INVARIANTS #3 ruling 2026-09-08, #1289 R2;
renegotiated 2026-09-30, #1944).** Minting or growing a **detached** window is not a separate
authority — it spends `Budget.mem`, so an `Instantiator` holder mints independent VA only against
the ceilings its ancestors granted, never ambient-under-`Instantiator`; the standalone
`WindowMinter` cap is retired. A ceiling is a cap, not a reservation: a parent may grant children
ceilings summing to more than its own (the first to charge wins, bounded by the parent), so a
generous ceiling up front replaces most top-ups, and `transfer` raises a child's ceiling when one is
needed. The Genode-style quota transfer this replaced (the parent's remaining falling by exactly
what the child's rose, a shortfall cascading up the ancestry) is retired with R2's old wording.

**Growing the window spends the same budget (#1909).** A detached window's growth past its declared
size is charged as its pages commit: a `map`, or a `protect` that leaves pages readable or writable,
in the reserved tail charges the domain's own node (the budget that paid for its window) and every
ancestor, all or nothing. Past a ceiling the op is `-ENOMEM` and changes no page. A page given back
(unmapped, or aliased to a region) is refunded at once; a page protected to nothing keeps its
contents, so it stays charged. What the window still holds goes back when the domain ends or an exec
replaces its image. A freeze keeps the charge, and the thaw takes it over. A run's root grows against
the run's own node, the embedder's grant, which also pays for its declared window and main vCPU from
when an activation opens (#2113).

**A flat window holds its whole buffer (#2407).** Some windows are one growable flat buffer: a
cooperative tier-up run's, a detached child's in such a run, an exec'd leaf image's, and a fork twin
of one. Such a window holds every byte below the buffer's length, whatever its pages' state, so its
budget pays for that length past the declared size. Only a `map` granting access grows the buffer:
over every page up to the span's end, a gap included, charged first, all or nothing. Past a ceiling
the `map` is `-ENOMEM` and nothing grows. An `unmap` hands nothing back, since the buffer does not
shrink. A `protect` granting access past the buffer grows nothing: its pages read zero and drop
stores (#1153). So a flat window can refuse a `map` far past its buffer that a sparse window would
take, a probeable refusal (INVARIANTS #9). A capture of a flat window reaches the buffer's end, so a
thaw takes over what the freeze kept charged.

**A process's window spends it too (#2106, #2110).** A fork twin's copy of its parent's window and a
spawned process's fresh window are new windows. Each is charged to the node the process shares with
its parent, the twin's with the growth its copy holds, before the process exists: a level without the
room refuses the `fork` or `posix_spawn` with `-EAGAIN`, and no personality has registered it. The
charge goes back when the process ends; an exec moves it to its image's window, the image's declared
memory, charging what that needs past the caller's window first and handing back what the caller's
held past it (#2332). A root's processes pay from the run's own node. What a capability holds for
the parent is copied for the twin by its provider, charged within every limit too: a provider with no
room for its copy (a POSIX process's tables and directory streams, a seeded store) refuses the fork
with `-EAGAIN`, and every twin the providers before it minted is abandoned, so none stays registered
(#2373, #2428).

### Faults — the security trap is terminal; the memory fault is a capability event

> **The pager's data path is a byte transfer (#1862, 2026-09-29):** the pager is called with the
> fault address in the **child's** coordinates, fills a buffer in its own window, and replies with the
> address of the faulting byte's source there; at the settle — on the pager's vCPU, before the reply
> wakes the child — the runtime copies the page around that address into the child's window and maps
> it. A source the pager's window cannot supply is `-EFAULT`, a fatal fault for the child. The pager
> never addresses the child's memory, so it serves a child in a window it cannot see — the carve
> dependence ("pager ⇒ nested") is gone. The fault → suspend → supply → retry-on-resume shape below
> is unchanged.
>
> **The pager is typed (#744, 2026-10-07):** a record's `pager` must name an impl export of exactly
> `{ page: (i64) -> (i64) }` (`Module::is_pager_export`), the one shape the fault's dispatch serves;
> naming any other export fails the spawn closed. Demand paging runs on every engine: the
> tree-walker, the bytecode engine's drivers that serve their children, the cooperative pump and
> the parallel driver, and the Cranelift JIT (#2164). A fault is a `page(addr)` request into the
> spawner's serve loop. On the interpreters the faulting op re-executes once the page is in place.
> The JIT takes no fault: a paged child's compile tests an access table before each access, and a
> miss requests the page and waits for it before the access runs. Every engine parks the whole
> vCPU for a page, from a guest fiber too: its resumer never sees `FIBER_PARKED`. The bytecode
> engine's debug scheduler serves no child, so it declines a module that could page one, to the
> oracle. A durable run pages on the tree-walker only (DURABILITY.md §4, #2489).
>
> **A paged child is durable (#2438, owner 2026-10-15):** its pager rides its launch record across
> a freeze, and the thaw re-links its faults to it (DURABILITY.md §4). The pager supplies the guest's
> pages only: a durable window's control words and declared shadow arena are the runtime's, and stay
> mapped. A freeze holds a pager at `NORMAL`, serving, until the children it pages have unwound,
> so a child that faults during the freeze is served (leaves first, #2455).

Two different things surface as "SIGSEGV" and the design splits them:

- **Confinement violations (out-of-window)** — the D38/§4/§5 path (guard page or
  explicit check → cold trap → detect-and-kill). **Terminal, always**: making this
  resumable would put feature pressure on the most security-sensitive lowering in the
  tree, for the benefit of a guest probing its confinement. Post-mortem observation is
  covered (trap kind + backtrace to the parent — `jit_trap_backtrace`).
- **In-window memory-management faults (unmapped / protected page)** — a *resumable
  event* on the interpreters: a demand-paged child's fault suspends it with the fault
  address, the pager supplies the page, and **resume retries the access**. (The Cranelift
  JIT checks before the access instead, so it never takes the fault, #2164.) Retry-on-resume
  is the trick:
  precise fault handling with no per-access deoptimization metadata — the tax that
  makes in-band SIGSEGV handlers expensive in a JIT, and which Cranelift won't sell
  cheaply. The pager's side is a plain serve loop, and it never outlives its client
  unobserved: a demand child that finishes — returns, exits, or traps, before or after
  its first fault — releases a pager parked in `svc.wait` with the no-progress `0`
  (the timed form's answer), so the pager reaches its `join` and the child's outcome
  is raised there instead of the run hanging (#1217).

The substrate generalization: **pager authority over a region is a grantable
capability** — to the parent (built today), to a sibling service, or to a designated
fiber of the *same domain* (self-paging: the faulting fiber suspends, the handler fiber
maps/protects via its own `AddressSpace`, the faulted fiber resumes and retries; the
handler fiber must not fault on the region it pages — the discipline POSIX handlers
already need, here enforced by structure). That covers the legitimate SIGSEGV-handler
uses — lazy mapping, GC write barriers over `PageProt`, guard-page stack growth — in
capability style. Not offered: a handler that runs *on the faulting context* and mutates
it (`ucontext` fiddling, `siglongjmp` out of a handler) — the deopt-metadata case stays
out. Core wasm has no pager events at all; this is a place the design is strictly ahead.

---

## 6. `self.attest` — the trust anchor  [PROPOSED — amends one §14 sentence]

Requirement 5 hits the attestation regress: if everything is interposable (§4), a hostile
nested host virtualizes the attestation capability too and lies. No trust bootstraps from
inside pure virtualization. The minimal fix is **one reserved, non-interposable namespace,
always platform-terminated** — and it already exists: `self.*` is a D46 *intrinsic*,
runtime-resolved, never a handle-table entry, so no parent can interpose it by
construction. Add one read-only op:

```
self.attest() -> { isolation_tier,                      (§2: 0 / 1 / 3)
                       window_provenance,                    (which authorities hold
                                                              map/read/pager rights over
                                                              my backing: platform-only,
                                                              or ancestor-held)
                       freeze_authority }                    (who may snapshot me —
                                                              a snapshot IS a read)
```

- **Read-only report, no negotiation.** A domain that dislikes the answer exits before
  touching secrets. Fits D46's `self.*` contract exactly: reflection confers nothing,
  adds no grant-graph edge, and extends the stated "no deniable grants" transparency
  principle from *authority* to *exposure*.
- **Durability and confidentiality are in direct tension — a per-domain choice.**
  Transparent freeze means a domain *cannot observe* being snapshotted, and the artifact
  is a complete read of its window. So "no ancestor can read my memory" is false for any
  domain an ancestor can freeze — which every nested durable child was. Hence
  `freeze_authority` in the report, and the rule (INVARIANTS #14 ruling 2026-09-08,
  #1289 R1): freeze authority is an explicit, attenuating **capability**, not a consequence
  of placement. A domain is **confidential** (freezable by nobody below the platform) **or**
  **ancestor-freezable**, per *grant*, not per placement — pick per domain. A §14 child owns its
  window, so an ancestor freezes it only if granted, and may thus be platform-durable **and**
  ancestor-confidential at once. (A nested carve child's grant was implied by the aliasing — the
  parent read its carve, so it could always freeze it — until the carve went, #1867.)
- **An image-replace keeps the domain's report** (owner, 2026-10-02, #1867). An `execve`
  replaces the image, not the domain: its placement and its ancestors' rights are the
  caller's, so the new image attests what the caller did. A `posix_spawn`ed process is built
  in a fork copy of its caller's powerbox, so it attests what a fork twin does: the caller's
  report.
- **Attest covers computation, not provisioning.** Every capability a domain holds came
  through its (possibly hostile) creator, so "fetch my secret over my secure channel" is
  MITM-able regardless of a clean report — the classic TEE lesson. v1 deliberately claims
  only: *confidentiality of computation over data the domain was created with or
  derives*. Attested secret provisioning (a platform-terminated channel) would grow the
  non-interposable surface and is explicitly out of scope until a real consumer forces
  the argument.
- **Honest limits, recorded**: attest cannot protect you from your creator having chosen
  your initial state or code (nothing can); and per §2, tiers 0/1 are never a Spectre
  boundary — a domain requiring protection from a *distrusted* host must see `tier 3` in
  the report or refuse, which is exactly §14's "a tier-3 child requires the host to grant
  a real process." Timing side channels (scheduling, fuel drip, a granted — hence fakeable
  — clock) remain the host's.
- **The friction, named**: §14 currently says *"There is no 'am I nested?' query by
  default."* Attest is deliberately such a query (provenance reveals nesting). Proposed
  amendment: the default stands — no ambient nesting query, and a virtualized capability
  remains indistinguishable — but a domain may **opt in** to the one platform-vouched
  provenance report, because self-protection from hostile nested hosts is impossible
  without a trust anchor. This is a change to settled §14 text and is called out for
  exactly that reason (change settled things only with a reason — this is the reason).
  The carve-out must stay **tiny**: every op added to the non-interposable namespace
  erodes the self-similarity the rest of the design exists to provide. The growth
  criterion, pinned now so future pressure has a rule to argue against: the namespace
  admits only **facts the platform mechanically enforces** — never services, never
  channels. `attest`, the existing reflection, and per-binding **provenance**
  (`self.provenance(handle)` — platform- vs ancestor-terminated + depth, IMPORTS.md
  §3.1: the honest bit that makes interposition visible without making it
  distinguishable in-type) are the whole list.

---

## 7. clone & fork — parked domains only  [PROPOSED; PARKED until §10 stage 3]

The endpoint model dissolves v1's fork inversion (shells fork *themselves*, but a parent
clones a *child*): **every endpoint call is a park at a durable suspension point**
(`call.cap` is precisely the `temen-durable` transform's suspension unit). So:

- `clone(domain)` requires the target to be **parked and durable-instrumented**; it
  captures the domain (existing freeze machinery), restores into a fresh window (same
  source kind), and re-grants the same pass-through handles (policy hook for anything
  fancier). Both copies resume from the same park.
- **POSIX `fork` is personality sugar**: the libc's `fork()` is a call on a spawn/fork
  endpoint the domain's personality-provider serves; the servicer clones the parked
  caller and replies differently to each copy. Fork-returns-twice is a *reply value*,
  not a substrate concept. Mechanically this needs one endpoint feature beyond §4's v1:
  `clone` of a caller parked on a pending call **duplicates the pending call** and hands
  the servicer a second reply token, so it replies once per copy. The supervisor pattern
  (shell runs under a tiny init domain) falls out of "someone serves your fork endpoint"
  — no special architecture.
- **Cost/coverage, honestly**: v1 clone is a full window copy (CoW rides `DURABILITY.md`
  Phase 4, not blocked on). The caller must be durable-instrumented, and the transform
  today treats `call.dyn` to may-suspend targets as out of scope (R8) — Bash
  dispatches builtins through function-pointer tables, so **R8 closure is on fork's
  critical path**, tracked as its own slice. **Replay-fork** (deterministically re-execute
  from `create` with recorded inputs up to the park) is kept only as a *niche* option for
  short-lived deterministic domains — for a long-lived interactive shell it is O(session)
  with full input recording, so it is **not** a credible R8 escape hatch. Personalities
  that never fork (most) pay nothing.

---

## 8. Alignment with DESIGN.md — the check

Aligned (by section):

- **§7/D46**: every substrate object is an ordinary open-set capability interface —
  signature in the type section, verifier-checked `call.cap`, named binding, fail-closed.
  `Endpoint` adds guest implementations of the same interface shape; the client-side
  contract is unchanged.
- **§2a**: the substrate is **authority-TCB** — handlers can misuse their own authority,
  never escape. No verifier, masking, or confinement change anywhere in this file.
- **§14/D19**: nested mode is untouched; attenuation invariants (child ≤ parent, tier ≤
  parent) hold in both window modes; "host is a role" is promoted from principle to
  mintable mechanism (`Endpoint`). One sentence amended (the nesting query — §6, flagged).
- **§15**: `Budget` is its "quota is both the limit and the readout" made passable;
  monitoring stays reading-the-meters-you-granted.
- **D56/D22**: no scheduler, no policy — D63 is D56's move applied to processes.
  Personalities are "the guest runtime builds any model over the primitives," verbatim.
- **D42**: errno/borrow-only conventions throughout. **D13/Capsicum**: window/budget
  attenuation-by-shape matches `Directory`/`Connector`.

Frictions, named rather than hidden:

| # | friction | disposition |
|---|---|---|
| F1 | `attest` vs §14's "no am-I-nested query by default" | deliberate, narrow amendment (§6); needs sign-off with D63 |
| F2 | non-interposable namespace erodes self-similarity if it grows | hard rule: reflection + attest are the entire list |
| F3 | D19 bundles window+caps+quota in `Instantiator`; substrate factors them | generalization, not contradiction — invariants kept; ops 0–7 remained as the nested recipe until the coroutines and the carve spawns retired (#2069, #1867) |
| F4 | "protection from hostile hosts" overpromises at tier 0/1 (Spectre, §2) | attest reports tier; distrust still means tier 3 — no new claim |
| F5 | prime directive vs. abstraction-before-demand | build only what the POSIX personality needs; the factoring is naming/placement, not speculative code |
| F6 | guest-*served* calls are ≥2 fiber switches — much slower than host cap calls; must not silently contradict §1a's host-call speed pitch | **RTT budget model delivered (§4 S0 results)**: nested rendezvous is sub-ms, endpoint syscalls sit at shell-frequency scale, per-byte pipe throughput rides `SharedRegion` bulk data not endpoint calls; pass-through (don't virtualize what you don't need) keeps un-interposed caps at host-`call.cap` speed. Measured figures land with S9 |
| F7 | endpoints re-enter the risk class D56 removed (cross-domain fiber rendezvous, the project's highest-risk unsafe) | library-first implementation over SharedRegion+futex (§4); runtime rendezvous only where the library measurably can't reach |

---

## 9. POSIX personality (first client)  [sketch]

Guest libc + a capability recipe set; the substrate never learns any of it:

- **fd table**: int fd → handle map in guest memory; `dup2`/redirection are table edits.
- **pipes**: a channel capability *of the personality* — either a host-served
  stream-pair cap (temen-run library, park-on-empty/full via endpoint semantics) or a
  guest ring in a `SharedRegion` + futex (durable-friendly: buffer bytes are window
  bytes, so frozen pipelines round-trip — the host-served variant's buffers are host
  state that D-scope snapshots drop). Resolve via O2 which lands first.
- **spawn/exec**: `create`(Module, window, budget) + `grant`(stdin/stdout/stderr/fs/…) +
  seed argv/env + `start`. PATH is a name→`Module` map the shell holds; dynamic loading
  (bytes → verified `Module`) needs a **`ModuleLoader` capability** (host verify — the
  verifier is a cheap linear pass; natural, fail-closed) — required for `cc x.c && ./a.out`
  workflows, optional for a coreutils shell.
- **wait/`$?`/signals**: `join`/`poll` + exit flattening; `kill` for SIGKILL; a reserved
  doorbell word (guest memory + futex) for cooperative `trap` checks between commands —
  matching how shells actually poll traps. The full delivery ladder is below.
- **fork**: §7. BusyBox `ash`/`hush` (fork-less NOMMU designs) before Bash.

### POSIX process-model coverage — an honest census

What the substrate can recreate, graded. "Faithful" = a program using it cannot tell.

**Faithful:**

| POSIX | realization |
|---|---|
| `posix_spawn` / the `fork`+`exec` pattern | `create`/`grant`/seed/`start` — covers the large majority of real-world fork sites |
| `waitpid` (blocking + `WNOHANG`), exit codes | `join`/`poll` + `$?` flattening |
| `kill(pid, SIGKILL)` | `kill` on a held handle |
| argv / environ / cwd | proc ABI |
| pipes, `dup2`, redirection, here-docs | fd table + pipe cap |
| fd inheritance | explicit grants — i.e. `O_CLOEXEC`-by-default, the modern best practice |
| rlimits (`CPU`/`AS`/`NPROC`) | fuel / memory / spawn budgets |
| zombies & reaping | `join`/`detach` with auto-reap — leak-free by construction |
| `mmap(MAP_SHARED)`, SysV/POSIX shm + semaphores | `SharedRegion` + futex (personality lib) |
| orphan reparenting to init | supervisor personality |
| `ptrace` / `strace` | nested-window visibility (`temen-dap` exists) + endpoint interposition of the cap set — *stronger* than POSIX. Nested-window visibility retired with the carve (#1867); reading a detached child's window is the freeze grant, built when a consumer needs it (#1866) |

**Faithful with caveats:**

| POSIX | caveat |
|---|---|
| `fork` proper | clone-of-parked via the fork endpoint: needs a durable-instrumented build (R8 on the critical path), full window copy until CoW, and clones **all** vCPUs (forkall) where POSIX forks only the calling thread — benign in practice, since POSIX itself restricts post-fork threaded code to async-signal-safe calls |
| shell `trap` (INT/TERM/EXIT) | doorbell word checked at command boundaries — the *same* delivery points Bash itself uses (L0 below); compute-bound code waits on L2 |
| `SIGCHLD` | reap-by-`poll` (L1/L2 below add async delivery when built) |
| `EINTR` / signals while blocked | interruptible parks — wake-with-interrupted-status (L1 below). **BUILT (#799), disposition-gated**: a *deliverable* (caught, unmasked) signal interrupts a blocked capability pipe read/write → `-EINTR`; an ignored/masked one does not. Both a guest `kill` and an **embedder `^C`** (from outside the run) work; other park kinds (`join`/reap) are the follow-on |
| async handlers (`SIGTERM`, `setitimer`) | safepoint-injected delivery (L2 below): poll-granularity latency, bounded once Phase-4 back-edge polls land (`DURABILITY.md` R6) — the JVM/Go/wasmtime-epoch norm |
| catching memory faults | in-window unmapped/protected-page faults are **pager events with retry precision** (§5 faults) — *stronger* than wasm, where every trap is terminal; confinement faults stay terminal by design |
| `getpid`, pid files | personality-local pids; no cross-tree pid meaning |
| job control (`fg`/`bg`/`kill %1`) | personality bookkeeping over held handles; see the SIGSTOP gap below |
| `exec` in place | spawn + transfer the pid label + exit — observable only to a peer inspecting window identity |
| `select`/`poll`/`epoll` | needs one readiness convention across channel caps (futex word / parked completions) — design work, feasible |

**Absent (deliberate, or genuinely hard):**

| POSIX | why |
|---|---|
| `SIGSTOP`/`SIGCONT` (Ctrl-Z) | no stop/continue op yet; the L2 safepoint machinery is the natural carrier (stop = park at the next poll) — open O12 |
| instruction-granularity signal delivery | the one thing never offered: interrupting arbitrary compute between two instructions — the part of POSIX signals POSIX itself fences off behind async-signal-safety |
| handler mutates the faulting context | `ucontext` fiddling / `siglongjmp` out of a fault handler — needs per-access deopt metadata in the JIT; the §5 retry-on-resume pager model covers the legitimate uses instead |
| ambient `kill(pid)` / `pkill` / global `ps` | refused on purpose — you kill what you hold; enumeration is §15's own-subtree-only |
| uids, setuid, permission bits | replaced by capability attenuation; uid-checking programs get stubs |
| CoW-fork efficiency (the Redis-BGSAVE pattern) | until Phase-4 CoW clone |

Bottom line: for the shell / coreutils / build-tool corpus this is on the order of ~90%
of the process model *as actually used*. With the signals ladder below, the true misses
shrink to instruction-granularity delivery and handler-mutates-context — both things
managed runtimes universally dropped — plus ambient authority, refused deliberately.
Calibration: Cygwin ran Bash for decades on strictly worse primitives (fork by
re-exec-and-copy over Win32); everything here is cleaner than that. On signals and
faults the design lands *stronger* than wasm, where traps are terminal and there are no
pager events at all.

### Signals — the delivery ladder

"No preemptive signals" is imprecise. The VM has interruption points that exist for
other reasons — the §5 kill poll, fuel slices, the durable async-STW redirect, every
park — and signal delivery is only a question of which action fires at them:

- **L0 — doorbell (guest convention, ships with the shell).** A word the guest checks at
  its own boundaries. Bash's `trap` is *natively* this model (traps are delivered at
  command boundaries), so shell semantics are exact, not approximated. Zero VM change.
- **L1 — interruptible parks (small runtime slice). BUILT (#799) for blocking pipe parks,
  disposition-gated.** A parked call wakes with an interrupted status instead of its result; the
  libc runs pending handlers and re-issues, or returns `EINTR`. **Built the faithful way:** the
  interrupt is driven from the **L2 safepoint** — when the personality hands the interp a
  *delivery* (`SignalSource::take_deliverable` returns `Some`, i.e. a **caught + unmasked** signal),
  the core also `interrupt_interruptible_parks()`, re-admitting every parked interruptible syscall
  (`Blocked::PipeRead`/`PipeWrite`) with a `-EINTR` (a value, invariant 5). The **disposition gate
  is free and lives entirely in the personality**: an ignored (`SIG_IGN`) or masked signal yields
  `None` and never interrupts. Nothing signal-specific lives in temen — the guest raises via the
  personality's `kill`, and the core only wakes parked syscalls when the personality delivers
  (invariant 4). This retired the `CAP_SELF_RAISE`/`__vm_raise` mechanism spike from #832.
  **Embedder `^C` also built:** when *every* fiber is parked (an idle prompt blocked on `read`) no
  safepoint fires, so the interp hands the personality a **scheduler-wake** closure at run start
  (`SignalSource::set_wake`); `Posix::raise_signal` (a terminal `^C`) invokes it **iff the signal is
  deliverable** (its policy) to interrupt the park from outside — the signal-delivery-as-a-capability
  half of the split (the embedder holds the `Posix`/signal authority). **Still parked:** interrupting
  `join`/reap/endpoint parks (only pipe parks so far); JIT/bytecode parity (interp-first, like L2).
- **L2 — safepoint-injected handlers (rides existing polls). BUILT (#796).** At the per-op
  poll site (right beside the `kill` poll), if a personality's cheap `sig_armed` flag is set
  and no handler is already running, the interp redirects the fiber into the registered guest
  handler `void handler(int)` — pushed like a `call.dyn` on a guest-registered signal
  stack (`sigaltstack`; the interp can't reuse the interrupted frame's stack, whose size is
  baked into the IR) — then resumes at the (un-advanced) poll-site op when the handler returns.
  The seam is a `SignalSource` trait the interp calls (mechanism) and temen-posix implements
  (policy: dispositions/mask/pending) — invariant 4, no reverse crate dependency. The hot path
  pays nothing new (a predicted branch on the flag; no source ⇒ not even that). Latency = poll
  granularity, bounded exactly by `DURABILITY.md` R6. This is the JVM-safepoint / Go-preemption
  / wasmtime-epoch consensus: handlers run only at consistent states, a *saner* contract than
  POSIX's async-signal-safety minefield. **Still parked:** default actions (terminate/stop),
  `SA_RESTART` / block-during-handler, and nested delivery (a single in-handler guard for now).
- **Never — instruction-granularity interruption** of arbitrary compute. The residue is
  the part of POSIX that POSIX itself fences off.

L0 ships with the shell; **L2 async delivery is built (#796)**; **L1 (interruptible parks / `EINTR`)
is built (#799), disposition-gated** — a deliverable signal (the personality's policy) interrupts a
blocked capability pipe read/write, an ignored/masked one does not, and temen holds no signal policy;
the **embedder `^C`** (a `raise_signal` from outside, via a scheduler-wake closure) interrupts a park
even when all fibers are idle. The remaining park kinds (`join`/reap/endpoint) and JIT/bytecode
parity are the follow-ons.

## 10. The validation ladder

Unchanged in substance from v1, restated against the substrate:

- **Stage 0 — no processes**: Bash/ash as a pure interpreter (`sh -c`, builtins). Needs
  only fs directory ops (`FS_STAT`/`FS_READDIR`/`FS_MKDIR` — embedder-tier protocol
  extension) + the existing port model. Proves nothing about this file; unblocks demos.
- **Stage 1 — spawn/wait/exec**: `Domain` create/grant/start/join/poll/kill + BusyBox
  applets as `Module` grants. Prerequisites: JIT async children + compile cache.
- **Stage 2 — pipes/IPC**: **host-served** pipe cap + fd table — **no endpoints
  required** (red-team: the shell must not be hostage to the hardest machinery).
  `ls | grep x > out` byte-identical to native on all three engines.
- **Stage 2.5 — the interposition gate**: the BusyBox suite passes **unmodified** under
  a *guest-implemented* virtualizing-fs personality (a parent serves the child's `fs`
  via endpoints). This is the self-similarity thesis made a CI gate — the keystone
  primitive ships with a real consumer, not just synthetic tests.
- **Stage 3 — fork**: §7 clone (R8 closure). Full Bash: subshells, `$( )`, `&`. The
  capstone — the demo wasm needed a spec fork (WASIX) to approximate.

## 11. Testing

- Every substrate op: interp ↔ bytecode ↔ JIT differential incl. errno paths and trap
  kinds (repo standard).
- **Endpoint semantics fuzz**: generated call/serve/reply/kill interleavings on the
  deterministic oracle (`run_scheduled`/`explore_all`), JIT differentially against it;
  kill-during-park at every point; no hangs, no stale-handle confusion (generation
  checks), teardown always releases parked peers.
- **Grant/teardown soundness**: kill/exit at every lifecycle point; refcounted resources
  observe drops exactly once.
- **Attest cannot be spoofed**: a maximally-virtualizing parent (all caps
  endpoint-served) cannot alter the child's `attest` report — pinned as a test, since it
  is the security claim.
- **Freeze × processes**: durable subtree frozen with domains parked on endpoints
  round-trips (nested mode); detached-subtree freeze explicitly out of v1 scope, tested
  to *fail closed*.
- Stage demos gate CI like the Lua fixtures.

## 12. Plan tracker

| # | Slice | Depends on | Status |
|---|---|---|---|
| S0 | **Spikes first**: cross-domain futex on shared backing (O2) → library-endpoint feasibility; endpoint-RTT budget table (F6) | — | **done** — nested futex confirmed (`futex_cross_domain.rs`); sibling wakeup-key gap characterized + fix scoped to S9; F6 RTT model in §4 |
| S1a | JIT per-carve compile cache | — | **done, then retired with the carve spawn** (#1867; `jit_instantiate_cache.rs` deleted; position-independent, one compile per `(module,entry,size)`) |
| S1b | Canonical-key futex — key `Backed` pages on `(backing, region_off)` | — | **done, both backends.** Interp: `FutexKey::{Anon,Region}` keyed via `PageProt::Backed` (`futex_region_canonical.rs`, negative-checked). **JIT half now landed** (`jit_futex_region_canonical.rs`): the JIT futex thunks (`thread_wait`/`thread_notify`) canonicalize an address through a process-global `abs_page → (backing_fd, region_off)` registry — recorded by the `Host` region hook `temen-run` installs at a §13 `map` (it owns the backing's `os_fd`; the trampoline knows `mem_base`), forgotten on `unmap` + purged at run teardown — so two aliases of one region at different window offsets produce the same `FutexKey` and rendezvous. Not a confinement-lowering change (a futex key is a rendezvous coordinate; a wrong key misses a wakeup, it can't escape). **Caveat for true sibling domains:** the interp's `FutexKey::Region` first field is still the *per-domain handle id* (canonical within a domain / for the JIT's one-window aliasing); cross-**domain** siblings need the backing-interned identity (the JIT already uses `os_fd`) — folded into S1c when concurrent separate-window children exist |
| S1c | OS-thread children on the JIT: `instantiate` spawns the cached child in its **own guarded window** (keeps the trailing guard — in-place would break carve isolation), `join` parks on the completion cell; live channel is a granted `SharedRegion`, not the copied carve | S1b | **done — async OS-thread executor landed.** *(The op-0/5 children below are retired, #1867; a detached child runs as an executor task, D66.)* A non-durable op-0/5 child ran on its **own OS thread** in its own guarded window: `instantiate` compiles once (cached `Arc<ChildCode>`, `Send+Sync`), spawns `run_child_code` on a `std::thread` that arms `mem::install_guard` and publishes `(result, trap)` into a `ChildDone` cell, then returns the join slot immediately. `join` parks on the cell (bounded re-check so the §5 kill-path still unwinds a waiter); `poll` reports the live cell state (0 running / 1 returned / 2 trapped); every child thread is joined at teardown (`Nursery::join_children`, before the window frees, mirroring the vCPU `Domain::join_all`). Blast radius stays narrow: durable + op-8/11/13 children remain synchronous. Confinement lowering (D38) untouched — a wrong spawn/wakeup misses a rendezvous, never escapes. **Deterministic concurrency proof without a live channel:** `jit_poll_observes_a_concurrently_running_child` — the child runs a long bounded loop, the parent's first `poll` right after `instantiate` sees it running (0), spins to done (1), returns `0*10+1=1`; a synchronous impl would return `11`. This distinguishes async from sync using only op-0/5, so the (a) `SharedRegion` live-channel rendezvous is **no longer gating S1c** — deferred to the two-children pipeline slice along with (b) per-child targeted kill (the confinement-codegen kill point). Stress-verified 20/20. **Prior scoping finding** (kept for the deferred pieces): a `SharedRegion` live channel needs deep PAL aliasing (Linux `memfd` / Windows `MapViewOfFile3`) into a separate child window; per-child kill collides with the S1a compile cache unless the §5 kill-path codegen reads the interrupt pointer at runtime (a TCB-sensitive confinement-lowering change). **2026-07-23 update — the live-channel piece landed** (STAGE1.md item 6 JIT-pipeline BUILT block): the aliasing PAL already existed (`MprotectWindow::map_region` maps a region fd into *any* `GuestWindow`, incl. a child's), so the real work was async granted children (ops 8/11/13 on the S1c OS-thread path, powerbox released via the `run_child_code_then` teardown before the window VA frees) + child `atomic.wait`/`notify` compiled against the parent domain's shared futex (a nesting run always stands up the `Domain` now, futex-only if the module has no thread ops). Only per-child targeted kill remains deferred |
| S2 | Grant capabilities into a child's powerbox ("children born destitute" fix). **Today it is op 17's grant list, plus `grant` (op 19) into a running child; ops 8 and 11 below are retired (#2065).** **Done (interp): (a)** `instantiate_granted` (op 8) — single coordinate-free cap (`Stream`/`Exit`/`Clock`) as the child's 3rd entry arg (`instantiate_granted.rs`); **(b)** `instantiate_named` (op 11) — a **multi-cap grant list** (`grants_n` × 16-byte `{name_off,name_len,handle,flags}` records) re-granted **by name**, child discovers via `self.resolve` (`instantiate_named.rs`). stdout/stderr grants share the parent's sink (stdio inheritance); non-copyable caps refused (`CapFault`). **JIT parity (ops 8 & 11):** `instantiate_granted` (op 8, single positional cap) and `instantiate_named` (op 11, multi-cap by name) on the JIT — the child powerbox `Host` was built host-side by `temen_run::grant_child_build` / `grant_named_child_build` (both deleted with the carve spawn, #1867; freed by `grant_child_release`; the JIT keeps the `Host` opaque, the same seam as `ModuleResolver`) via the shared `Host::spawn_granted_child` / `spawn_named_child` (also deleted, #1867), so both backends hand the child identical handles + shared stdout/stderr sinks; op 11's grant records are read from the parent window host-side (out-of-window ⇒ `MemoryFault`, non-UTF-8/non-copyable ⇒ `CapFault`), and the named child finds its caps by `self.resolve` (lowered to the run's `call.cap` thunk with the child host as ctx). Granted children run synchronously, uncached (per-spawn child ctx), non-nesting (`InstEnv::null`). Differential-tested: `instantiate_granted.rs` (`granted_child_writes_stdout_on_both`, `non_copyable_grant_capfaults_on_both`; a detached child since #1867), `jit_instantiate_named.rs` (`named_child_resolves_two_grants_matches_interp`). Remaining: create-suspended/start split + teardown/refcount + recursive nesting of a granted child (rides JIT async children, S1c). **A grant into a running child (#2220):** `Instantiator.grant` (op 19) `grant(child, handle) -> child's handle | -errno` grants `handle` into a detached child that is running or parked, with the spawn grants' policy (`Host::grant_running_child` → `grant_into_child`: an offer adopted one depth deeper, a pipe end aliasing its backing, a coordinate-free cap copied); the parent tells the child the index itself (in data, on a region it wired), and the child gains no op. A handle no spawn could grant is `CapFault`, checked first; a child that has ended (what `poll` reports, or its powerbox let go, `Host::ended`, under its lock) or is a carve (#1867) is `-EINVAL`; a `Jit` table or forkable host proc, fixed at a child's start, is `-EINVAL`; a full table is `-EMFILE`. On every engine — the tree-walker, the cooperative, parallel and debug bytecode drivers (`Op::ChildOffer` with `grant`) and the Cranelift JIT (`GrantChildHooks::grant`) — pinned by `temen-run`'s `grant_running_child.rs`; a freeze captures a granted handle like any other, and the thaw reloads the index the grant answered, on the interpreter and the JIT (`temen`'s `durable_region.rs`); `__vm_grant` in temen-llvm | — | **grant list + names done (interp); ops 8 & 11 JIT parity done; grant into a running child (op 19) done, every engine** |
| S3 | Lifecycle: `poll`/`kill`/`detach` (+ per-child kill cell on JIT) | S1 | **poll + detach + kill done, both backends** (`Instantiator` ops 9/10/12). Interp: `poll` non-destructive 0/1/2 probe, `detach` drops the join claim, `kill` sets a per-§14-child `Arc<AtomicBool>` polled at the per-op `step` — the child + inherited-flag `thread.spawn` descendants trap (`ThreadFault` → `poll` 2), `lifecycle.rs`'s kill test (negative-checked) — and tears down a detached child's domain, which reaps its **parked** members wherever they wait; each reaped or killed vCPU kills its own §14 children, so the whole subtree ends (#2074). **JIT parity** (`lifecycle.rs`): thunks reading the `children` table. With S1c async children an op-0/5 child (retired since, #1867) reported the live state — `poll` **0 (running)** while its thread runs, then 1/2; `detach` is a harmless 0. **`kill` (#2074)** sets the child task's trap cell, which its back-edge poll (`emit_domain_poll`) observes, wakes it and its own vCPUs if parked, and kills its nursery's children the same way; spinning, parked and thread-parked children answer `THREAD_FAULT` to `join` on both engines (`detached_child_jit.rs`). `poll`'s *running* (0) parity is proven by `jit_poll_observes_a_concurrently_running_child`; `kill_detach` matches interp differentially. **A spent or forged handle (#2378)** gets the oracle's answer on every engine, by one rule: the domain's one child table (`temen_ir::handles`, #2043), which its `thread.spawn` vCPUs share with its §14 children, each handle a slot at a generation. On a spent one — a generation its slot issued and has since retired, at a join or a detach — `join`/`poll`/`detach`/`kill` answer `-EBADF` (#2667). On a forged one — negative, past the table, or a generation its slot never issued — they trap `ThreadFault`. Each op acts by what the slot holds: a `thread.spawn` handle joins and polls as a child does, a detach lets it run on with no handle naming it, and a `kill` of it does nothing. `child_offer`/`grant` answer `-EINVAL` for both (`spawn_every_driver.rs`, `lifecycle.rs`). **`join` (op 1) answers how the child ended (#2066)** — `(0, value)` if it returned, else `(trap code, 0)` (`temen_ir::trap_code`), the child reaped either way — and never traps the parent, so a spawner outlives a child that crashed or ran out of its node's fuel (INVARIANTS #5); one rule for every driver (`join_delivery`), pinned on all five bytecode-tier runners (`spawn_every_driver.rs`) and the Cranelift JIT (`detached_child_jit.rs`); `__vm_join(inst, child, &status)` in temen-llvm, beside `__vm_poll`/`__vm_detach`/`__vm_kill` (#1706). It replaced `wait` (op 18, #2053), the blocking probe that answered the code alone while `join` re-raised the trap. **Bytecode (#2068):** ops 9/10/12 run natively on the cooperative, parallel and debug drivers (`Op::ChildCtl`) — `kill` completes the child env's live tasks (one rule on all three since the parallel driver took the pump's rules, #1414 3e), then descends to the envs it spawned — pinned on all four by `spawn_every_driver.rs`. **Reaping (#2359):** a spent handle's records go with it — the tree-walker's side records (the child's powerbox among them) and the JIT nursery's retained powerbox and child nursery — at the `join` or the `detach`; a child detached while it runs, at a later `detach` once it has ended. The JIT lets go only once the child's whole subtree is torn down, since a grandchild's teardown reaches its parent's powerbox. A bytecode driver's finished child domain holds the run's one empty powerbox. `child_records.rs` measures what a child leaves on every engine; a spent slot is reissued at its next generation (#2380, #2043), and the bytecode drivers' task and domain tables never shrink (#2377) |
| S4 | fs dir ops (**done** — landed with the Postgres `initdb` work: `FS_STAT`/`MKDIR`/`RMDIR`/`OPENDIR`/`READDIR`/`CLOSEDIR`); POSIX personality lib: fd table, **host-served** pipe, proc ABI | S2 | fs ops done. **Host-served pipe done** (`Host::grant_pipe() -> (write, read)`): one FIFO (`Host::pipes`), both ends granted as `Stream`-typed handles (a pipe end *is* a stream — read/write/close), so it dispatches through the generic `call.cap` → `Host` path and **JIT parity is free** — differential `pipe.rs` (`write_then_read` byte flow; `empty_read` non-blocking `0`; wrong-direction `-EINVAL`). Index-carrying ⇒ non-copyable; durable when the frozen tree holds every end (#1680), otherwise `NonDurableKind::Pipe`. **Cross-domain grant done:** the FIFO is an `Arc<Mutex<VecDeque>>` (`PipeBacking`), so a pipe end **re-grants into a §14 child** — the child's `Host` aliases the same queue. Both the interp op-8/11 path and the JIT's `temen_run::grant_child_build` (all three retired since, #1867) routed through one shared `Host::regrant_into_child`, as a detached spawn's grants do now (pipe end → alias backing; coordinate-free cap → copy/sink-share), so a parent handing a child its write end and reading the child's bytes back is a cross-backend differential (`pipe_cross_domain.rs`). Remaining: fd table + proc ABI (personality lib, guest-side) |
| S5 | `Budget` split/read; detached window minter behind a granted authority | S2 | **`Budget` done (both backends), a tree of ceilings since #1944** — iface 14, a node of the run's budget tree (`Binding::Budget` → `Host::budgets`, one `Arc`'d tree per run, one lock per tree): per dimension (fuel/mem/spawn/channel/lane/maps) a ceiling on the node's whole subtree and what the subtree has charged. op 0 `split(fuel, mem, spawn[, channel[, lane[, maps]]]) -> sub_handle` mints a child node, each ceiling clamped to the tightest along the holder's chain (`-1` = unbounded on its own, so only its ancestors cap it), deducting nothing; op 1 `read(field) -> room` reports the room left along the chain (the least any level has left, `-1` when every level is unbounded); **op 2 `transfer(dst, fuel, mem, spawn) -> 0 | -errno`** raises the ceilings of `dst`, a node under the holder (anything else is `-EINVAL`: a raised peer would spend the holder's ceiling a second time), clamped to the holder's, never lowering one and deducting nothing; **op 3 `close() -> 0` (#2384)** gives the handle up as a `Stream`'s or a region's is (`-EBADF` after), the node staying in the tree, where charges name it by id: a parent that splits a node per child closes its handle once the child is spawned, or its table fills with them (`budget_close.rs`, `__vm_budget_close`). A use charges the paying node and every ancestor, all or nothing; ending it refunds every level (`budget_mem_take` / `budget_mem_give`). An **ordinary cap** (generic `call.cap` → `Host::cap_dispatch_slots`), so **JIT parity is free** — differential `budget.rs`; temen-llvm guests reach `split`/`read` as `__vm_budget_split`/`__vm_budget_read` (#2053); the tree itself is pinned by `temen-interp`'s `budget_tree_tests` and `spawn_every_driver`'s chain test. Index-carrying ⇒ non-copyable across tables (a child gets a node by `split`, never the handle); **durable** since #1502 — the artifact carries every node the handles reach with its ceilings, charges and parent (v37), and the thaw may only lower a ceiling (`Host::set_budget_thaw_hook`). **The detached-window minter folded into `Budget.mem` (R2, done):** a detached spawn charges `Budget.mem` and the standalone `WindowMinter` cap + `cap_id` 15 retired (reserved-not-reused); embedders grant via `HostCap::detached_budget(mem)`. A spawn's budget is the child's own `"budget"` (#1944 slice 2), so a detached child pays for its own children, on every tier (the Cranelift JIT since #1956, a durable detached child since #2010, holding the freeze authority its spawn needs only when its parent hands it down, #2018). **Fuel is charged up the chain (#1944 slice 3):** a domain's vCPUs draw fuel in chunks from its paying node (`FUEL_CHUNK`, or half the room if less), charged to every level and refunded unburned when a vCPU ends or freezes, on every tier (the Cranelift JIT refills a spent `FuelCell` through the embedder's `BudgetNode`); `Limits.fuel` is the run's own node's room for an activation — it bounds every draw, but `read`/`split`/`transfer` bound fuel by the budgets below it (they see its other dimensions, #2337), since what is left of it differs by engine (their default limits differ, and each draws on its own schedule) — and the spawn record's fuel `quota` word is retired (nonzero ⇒ `CapFault`). **Spawn and channel are charged up the chain too:** a detached child's first vCPU is one `spawn` of the budget that pays for it, charged with its window at the admission and handed back with it at the child's end (a spawn-0 budget funds no child), and a pipe's `PIPE_CAP` is charged to the `channel` of its minter's node chain until its last close, as is a guest-minted region's size until no domain holds it (#2111); an exec keeps the domain's node. **Every vCPU a domain makes is charged too (#2001):** a thread, fork twin or spawned process is one `spawn` of its domain's node while it lives, refused past a ceiling as the live cap refuses it, on every tier (a thaw re-charges re-created threads). **So is every OS mapping a domain causes (#2268):** `maps` counts each window's runs of page state (a run of one protection, or one §13 view — what a window costs where it is real hardware), charged at the page op that adds them, all or nothing (`-ENOMEM`, nothing changed); each domain's own (`MAPS_PER_DOMAIN`: its window's three base runs, code and offload pool), held by a root's activation (with its main vCPU and a bound on its window's runs, past its ceilings but never past the pool below: a run the process cannot hold ends with `ThreadFault` before it starts, on every engine), a process's creation, or a detached child's admission, whose lease also holds a bound on its window's runs from its program (its window holds `maps` only past that bound); an exec's image, whose bound past what the caller's window held its admission charges before it commits (`-ENOMEM`, nothing changed); each live vCPU's thread (`MAPS_PER_VCPU`); and one per region a guest makes or maps a file as. Every engine charges the same counts, so a guest is refused at the same op on each; every charge is also held against a process-wide pool (`vm.max_map_count` less the host's reserve), so no guest, whatever its grant, can take the process past the OS limit (a charge forced past every limit, a use that exists already accounted again, counts in the pool unrefused). A freeze carries no `maps`: each process's mappings are its own, and the thaw re-charges what it rebuilds, within the pool: a thread or detached child it has no room for ends with `ThreadFault`, and a region or store refuses the thaw (#2318) |
| S6 | `self.attest` incl. freeze authority (+ the §14 amendment PR into DESIGN.md) | S5 | **done (interp + JIT root parity)** — `self.attest` (a new `self.*` intrinsic, self-dispatch op 4) reports a domain's platform-vouched provenance packed into an `i32`: `tier (§2 isolation, 0/1/3) | (window_exposed << 8) | (freeze_exposed << 9)`. `Host::attestation` (`Attestation { tier, window_exposed, freeze_exposed }`), embedder-set via `set_attestation`; the §14 spawn path stamps a nested child's report (**window_exposed = true** — the parent reads its carve; **freeze_exposed = durable**; tier inherited). *(The nested child is gone, #1867: a detached child reports `window_exposed` iff a parent pages it, #2095.)* Non-interposable by construction (a `self.*` intrinsic is never a handle-table entry — D46). Wired across all engines (tree-walk / bytecode `Op::CapSelfAttest` / JIT `call.cap` thunk → shared `self_dispatch`) + text/verify/encode/peval/spec. **O5 resolved:** window provenance is a single exposed bit, not an authority set (smaller non-interposable surface). Differential `attest.rs`: root report (tier/exposure packing) matches both backends; a nested §14 child sees `window_exposed` (interp). DESIGN.md §14 "no am-I-nested query" sentence **amended** (the narrow opt-in carve-out). Follow-ups: **O14** — durable freeze must capture/restore a child's attestation (thaw re-attach currently defaults it); JIT plain-child `self.*` (empty powerbox) |
| S7 | BusyBox port; stage-1/2 demo gates (**endpoint-free**) | S3,S4 | **Stage-0 mini-shell done** — a real read-eval loop (chibicc → `temen-posix`, libc by name) runs a script from preloaded stdin with builtins (`echo` incl. `$VAR`, `pwd`, `cd`, `exit`, unknown→`not found`), differential interp/JIT (`c_shell.rs`). Proves the command-interpreter pipeline end to end on the personality. **Grown since:** (1) **argv delivery** — the personality carries a host-side arg vector (`argc`/`argv` ops, the symmetric analogue of `getenv`), so `sh -c "echo $HOME"` works (`c_shell.rs`); a guest crt bridges these to a standard `main(int, char**)` for unmodified programs later (the chibicc `_start` args-buffer parse is the alternative, deferred — it needs a globals-layout shift past `POWERBOX_ARGS_END`); (2) **`stat` + `opendir`/`readdir`/`closedir`** over the memfs (S-`temen-posix` ops 13-16), driven by an `ls` builtin; (3) **I/O redirection (`<`/`>`/`>>`) + `cat`/`wc`** — the full redirection triad rebinds globals `in_fd`/`out_fd` through `open`/`close` (S-`temen-posix` ops 5/6, `O_CREAT`/`O_TRUNC`/`O_APPEND`); `cat`/`wc` read a path arg or the redirected `in_fd` (`wc` reports `lines words bytes`), and multiple redirects on one line (`wc < in > out`) are honored — exercising the full `open`/`read`/`write`/`close` round-trip differentially (`c_shell.rs`); (4) **argv tokenizer + text filters** — the line is split into a real `argv[]` (unlocking multi-arg builtins), on which ride `grep PATTERN [file]`, `head`/`tail -n N`, and `rm` (`unlink`, op 8), all differentially tested; (5) **exit status** — `exec_line` returns a status threaded into `last_status`/`$?` (grep-miss → 1, unknown → 127), with `true`/`false` and `test`/`[ … ]` (string `=`/`!=`, numeric `-eq`/`-ne`/`-lt`/`-gt`, `-f`/`-d`/`-e`/`-z`/`-n` over the memfs); (6) **command lists** — `run_list` splits on `;`/`&&`/`||` and short-circuits on `$?` (bash skip-propagation), differentially tested; (7) **pipelines** — `run_pipeline` splits on `|` and stages each stage's stdout through a memfs temp the next reads as stdin (in-process, no fork yet, but real pipeline *semantics* — `cat f | grep p | wc`); per-stage redirects override the pipe, temps are unlinked at end. This is the **process-driven** feature in miniature; real concurrent `fork`/`exec` remains the Stage-1 epic; (8) **shell variables** — a flat name/value table: `NAME=VALUE` assignment, whole-token `$NAME`/`$?` expansion in any argument position (shell vars shadow the environment), and `export` promoting a var into the personality env via `setenv` (op 12); (9) **`sort`/`uniq`** — line-buffered sort (insertion, ≤64 lines) and adjacent-dup collapse, proving the classic `cat f | sort | uniq` three-stage pipe; (10) **globbing** — `*`/`?` tokens (`fnmatch_` + `glob_expand`) expand against the memfs into sorted `dir/name` matches feeding multi-file builtins (`echo`/`cat`/`rm`), literal on no match; (11) **`if/then/else/fi`** — single-line conditional (`run_if`/`run_top`) whose condition (any command, incl. a pipeline) picks the branch by `$?`, running multi-command bodies that themselves go back through `run_list`; (12) **`grep -v`/`-c`** — invert-match and count-only flags. **Stage 1 started** (`STAGE1.md`; the carve-spawn slices below are retired with their tests, #1867): the `posix_spawn`+`wait` core is proven differentially (`stage1_spawn_wait.rs`) — a parent seeds an `argv` token into a child's carve, `instantiate_module`s a separate host-verified `Module` (op 5), `join`s (op 1) for the child's exit status, and reads the child's output back through the §14 nested-carve superset; the carve is not zeroed so the seed is the delivery channel, confinement holds, interp==JIT. This rides existing substrate (no confinement-path change). **Slice 2 done** (`stage1_stdio_child.rs`): a same-module BusyBox-applet child inherits a granted `stdout` (`instantiate_named`, op 11) and echoes its parent-seeded `argv` to it — a real external `echo` (argv in, bytes out through inherited stdio, status back), interp==JIT. **Slice 3 done** (`stage1_applet_dispatch.rs`): a multi-applet binary (`true`→0, `false`→1, `echo`→writes+3) — spawning a chosen entry yields that applet's own `(stdout, status)`, the guarantee the shell's command dispatch rests on (look up → spawn entry → thread `$?`), interp==JIT; plus the **foreign-program variant** (`stage1_foreign_command.rs`): the general `exec` case where the command is a *separate* verified `Module` spawned via `instantiate_module` (op 5), its output forwarded by the parent-as-pager (no stdio-grant op for module children), interp==JIT. Next slices: a `PATH`→`Module` registry + `spawn` in `temen-posix` so the shell dispatches unknown commands to real children, then OS-thread children for concurrent pipelines. **Stage 1 exec now runs real compiled-C commands** (`STAGE1.md`): an unmodified `int main(int argc, char **argv)` compiled by chibicc (its `_start` parses the §3e args buffer) runs both top-level and — via the new **`Instantiator.instantiate_module_named` (op 13)** — as a **spawned child with inherited stdout** (a shell re-grants its `stdout` by name; the command's `write(1,…)` lands in the shell's sink), differential interp==JIT, carve masking untouched. Op 13 = the union of op 5 (run a foreign `Module`) + op 11 (re-grant caps by name) — capability "Power 1" (forwarding a held cap). **Endpoint gap (Power 2, deferred/S9):** shell-side *interception* of a command's output (`cmd > file`, `cmd | cmd2`) needs a guest-served `Endpoint` (a parent minting a cap backed by its own code), not forwarding — the `Endpoint` primitive (PROCESS.md §4) is unbuilt, so redirection/pipelines of external commands wait on it. BusyBox `ash` port itself: todo |
| S8 | Bash stage-0 port (interpreter-only; autoconf cross-config, `--noediting`) | fs ops | todo |
| S9 | ~~`Endpoint` v1~~ — **CLOSED 2026-07-23** (see §4 "S9 rescope after §3.6" + the answered block): serve/park/reply/cancel/FIFO/data-plane all landed via §3.6; self-mint **dropped by owner decision** (authority-mediated transfer only); the `serve`/`reply` split drop **confirmed**; the "Endpoint" name retired — the substrate keeps live offers + service points. Follow-on work moved to ISSUES.md I36 (native serve loops, promoted) and I37–I40 | §3.6, S1b | closed — superseded by §3.6 as-built + I36 |
| S10 | **Interposition gate** (stage 2.5): guest-implemented virtualizing-fs personality runs the BusyBox suite unmodified | S9 | todo |
| S11 | R8 closure (`call.dyn` durable coverage); `clone` of parked domains (full-copy) + fork endpoint with duplicated reply token | S9, durable | todo |
| S12 | Bash stage-3; suite subset as CI gate | S8,S11 | todo |
| S13 | CoW clone; detached-subtree freeze; `ModuleLoader`; async endpoints over parked completions; signals L1 (interruptible parks) + L2 (safepoint handlers, rides Phase-4 back-edge polls) + stop/continue (O12); pager-authority generalization incl. self-paging | S11 | parked |
| S14 | Second personality (actor-model sketch) — the design-for-two check, build only when wanted | S9,S5 | parked |
| S15 | **§7 late-binding completion — retire the fixed powerbox.** The fixed 8-slot `_start` / `__vm_cap(slot)` convention is an *implicit positional agreement* (a silent slot numbering duplicated across chibicc's `*_SLOT` defines, `include/temen.h`'s `VM_CAP_*`, and every runner's grant order — nothing checks it; a wrong grant order is a runtime CapFault at best). DESIGN.md §7 [SETTLED] already names the replacement: "late binding is the **general form** of the powerbox — a module declares its capability imports by name and the host resolves each to a registered implementation **+ handle**"; the module's **import section is the manifest** (discoverable, fail-closed, signature-checkable), and `self.*` reflection audits the held set at runtime. Stages: **(a) done** — `temen_ir::Resolved::CapBound` (name → `(type_id, op)` **+ granted handle**, patched into a `ConstI32` placeholder like `Resolved::Slot`; grant-before-resolve ordering) + the POSIX personality binds handle-free (`temen_posix::resolve_bound`; real-C differential `c_posix.rs` — plain `open(path, flags)` / `getenv(name)` / `malloc(n)` signatures, no slot anywhere); **(b) done** — a guest **definition** of `write`/`read`/`exit` now **shadows** chibicc's Stream/Exit builtin (gate the interception on `!is_definition` — a real function beats a compiler builtin; a bare `extern write` still gets the builtin, so fixed-powerbox programs are unchanged). So the POSIX libc shim uses the *standard* names — `write(fd, buf, n)` reaches the personality with `fd` preserved (the builtin dropped it), forwarding to a placeholder-handle `call.import` bound by (a). Chose the definition-shadow path over re-emitting the builtins as fd-preserving imports: contained to programs that link the personality libc, no default-runner/`c_frontend.rs` migration. Regression tests: `c_defined_write_shadows_the_builtin` / `c_undefined_write_still_hits_the_builtin` (`c_frontend.rs`); `c_write_then_exit_through_the_personality` (`c_posix.rs`). **(c)** `_start` takes no positional handles — stdout/stdin/exit/memory/… migrate to named imports, `__vm_cap`/`VM_CAP_*`/the reserved-region stash retire (`self.*` remains the reflective enumeration). A staged migration (two frontends + the escape-gated run path + dozens of positional test sites): **(c1) done** — runner-side `temen_run::powerbox_resolver` (name → `(type_id, op)` **+ granted handle**, `CapBound`; `Stream` disambiguated by op; runtime-minted `SharedRegion` handles decline, to compose with a plain-`Cap` resolver), proven against a hand-authored **paramless `_start`** reaching the real `Stream`+`Exit` caps by name on both backends (`powerbox_named.rs`); **(c2) done** — chibicc `emit_start` takes **no params**; its prologue resolves each powerbox cap **by name** (`self.resolve("stdout")`, …) into the reserved stash slot (so the builtins, which still *load* the stash, and `__vm_cap`, which reads it, are **unchanged** — the reserved region is now a private guest cache, not a guest/host slot-index contract). The chosen path is *runtime name resolution*, not load-time `CapBound`: a powerbox cap is used both as a builtin (would-be placeholder) **and** with an explicit handle (`vm_page_size(__vm_cap(3))`), and one name can't be `CapBound` at both sites — self.resolve sidesteps that. `_start` is tagged `export "_start" 0`; the runner's `is_named_powerbox_entry` recognizes it, grants + registers the fixed powerbox by name (F7) and runs func 0 with `&[]`. The **positional path is untouched** (temen-llvm, hand-written IR, `run.rs` still bind 3–8 `i32` params), so the flip is backward-compatible. Migrated the `powerbox()`/`run_c*` harnesses in `c_frontend.rs` (grant+register, run `&[]`) and `c_posix.rs` (personality-only: no powerbox grant; the by-name resolves stash `-errno`, never loaded). Verified: `c_frontend` 90 + `c_posix` 3 + the `temen-run` CLI on a real `.c`. **(c2-followup) done** — a per-program **used-caps scan** (`scan_prog_caps` walks the AST; bit per `VM_CAP_*` index, stdio counted only when unshadowed, `__vm_cap` ⇒ all): `_start` resolves *only* the caps the program reaches, so a **personality-only program resolves none** and depends on no powerbox grant. **(c3)+(c4) done — the by-name unification of the whole embedding API.** The insight: the wasm-style arbitrary-imports entry loads its handle from the *same stash slots* (`i32.load 0/4`) as the fixed powerbox, so **one** paramless `_start` resolving a *name list* serves both — powerbox cap names for the fixed set, the module's own import names for the arbitrary set. Landed: `temen_ir::build_powerbox_start` is now paramless + resolves a name list (`self.resolve`); `synth_powerbox_start` passes `POWERBOX_CAP_NAMES[..n]` (a new `temen-ir` const), `synth_powerbox_start_with_names` / `synth_powerbox_start_for_imports` cover the arbitrary case; `temen-capi` gains `temen_module_synth_powerbox_start_for_imports`; `Instance::grant_caps`'s `Some(binding)` path registers names + runs `&[]` for a paramless entry (positional still supported for a legacy entry). **temen-llvm's own `synth_start`/`synth_start_argv`** now emit the paramless by-name `_start` + `export "_start" 0` too (each name staged in its stash slot — the mapped low region, since temen-llvm's data-SP sits at the window's mapped edge). Verified: the whole in-workspace embedding suite (`powerbox_run`/`imports`/`reactor`/`instantiate`, `abi_tests`) **and** the full off-workspace `temen-llvm` translate suite (313 tests, clang-backed, incl. argv + fs/mmap demos). **c4:** no frontend or synth path emits a positional `_start` any more — the fixed positional powerbox is fully retired; the runner *keeps* positional entry support as a low-level primitive (hand-written IR kernels that take cap handles as args — a valid pattern, `run.rs`), which is *not* dead code, so nothing is removed there. **(d)** resolve-time signature validation (structural compare of the import's declared sig against the registered op's, §7's "type-safety without an IDL") — the last piece | — | **(a)+(b) done** (PR #316), **(c1)+(c2)+(c2-followup)+(c3)+(c4) done** (PR #327/#332); (d) landed as IMPORTS.md phase-1 manifest validation. **Superseded (IMPORTS.md phases 1–4):** executable manifest slots replaced the resolve-time machinery — the S15 (a)/(c1)/(c3) artifacts (`Resolved::CapBound`, `resolve_bound`, `powerbox_resolver`, the `synth_powerbox_start*` family, the stash bootstrap, the runner's positional-entry powerbox) are **deleted** in phase 4; the §2.5 grep-clean gate (`crates/temen/tests/imports_gate.rs`) keeps them gone |

## 13. Risk register / open questions

| # | Risk / question | Where | Status |
|---|---|---|---|
| O1 | Endpoint servicer DoS (never replies): callers park forever. v1 answer: your servicer is in your grant chain — you trusted it; a personality may add timeouts. Is that acceptable for cross-*sibling* endpoints? **Resolved (2026-07-22, jacl):** cross-trust callers use the racing-fibers pattern — a supervisor fiber parks on a `memory.wait` timeout and, on expiry, revokes the connection (**revocation-unparks**, §4): the parked caller wakes with a probeable errno, the late `reply` is generation-inert. Timeouts stay personality policy; the substrate adds only revocation-unparks | §4 | resolved — racing fibers + revocation-unparks |
| O2 | Pipe substrate: host-served (simple, buffers lost on freeze) vs guest ring + futex (durable). **Spike done (§4 S0 results):** nested futex rendezvous works today (pinned by `futex_cross_domain.rs`); sibling aliases are value-coherent but need region-canonical futex keys for wakeup (Linux shared-futex analogue) — no confinement-hinge contact. Integration (O15) promoted this to **S1b** (it also gates JIT concurrent parent↔child) | §9 | resolved — nested confirmed; sibling/JIT fix is S1b |
| O3 | JIT compile-cache: **built** with key `(funcs ptr, n_funcs, entry, size_log2)` — carve base is *absent* (position-independent reuse), so it hits across offsets, not just repeated same-slot spawns. Residual: a robust separate-module identity (a digest would beat the funcs pointer, though the run-lifetime grant contract makes a stale-pointer collision impossible within a run); cache eviction if a long shell session accumulates many distinct applets | §4, §5 | mostly resolved |
| O15 | **In-place shared-window children are unsafe** (§4 S1 finding): D38 clamp confines the *offset*, but a width-`w` access at a carve's top reaches `w−1` bytes past it — caught by the per-window trailing guard page, which densely-packed carves lack. So a concurrent JIT child must keep its **own guarded window**; the live parent↔child channel is a `SharedRegion` + canonical-key futex (S1b), never implicit carve addresses. No D38 change. Decided; the alternative (per-carve guard pages) is rejected as wasteful and layout-invasive | §4 | resolved (own-window + SharedRegion) |
| O4 | Detached windows on the browser/wasm32 host: pool sizing inside one wasm memory | §5 | open |
| O5 | `attest` provenance granularity: report authority *set* or just tier + platform-only bit? Smaller is better (F2) | §6 | **resolved** — a single `window_exposed` bit (+ `freeze_exposed`), not an authority set; keeps the non-interposable surface minimal (S6, `attest.rs`) |
| O6 | Multi-window (detached) subtree freeze: consistent cut across windows — interacts with `DURABILITY.md` R4 | §5, §11 | open |
| O7 | Replay-fork viability: input recording cost for a real shell; where the determinism boundary sits (host caps replayed vs re-run) | §7 | open — cheap spike |
| O8 | Budget resource vector: fuel + mem + spawn + channel + lane + maps now; handle-table slots? endpoint count? Keep the vector short | §5 | open |
| O9 | Durable instrumentation overhead on a shell-sized module (`DURABILITY.md` R7) — fork's tax, measured on Bash | §7 | open |
| O10 | Endpoint × freeze consistent cut: a frozen domain parked on a call whose servicer is *outside* the cut — the pending call is neither host state (D-scope re-supply) nor captured guest state. v1 rule: freeze-boundary calls are **re-issued** on thaw; idempotence is the personality's problem. Validate against reload-not-reissue (R8/R11 machinery) | §4, §11 | open |
| O11 | `clone` captures all vCPUs (forkall) vs POSIX calling-thread-only fork — benign for shells (POSIX post-fork threaded code is async-signal-safe-only anyway); pin the divergence in the personality doc | §7 | open |
| O12 | No stop/continue (SIGSTOP / Ctrl-Z): the L2 safepoint redirect is the natural carrier (stop = park at the next poll instead of running a handler) — fold into the signals ladder rather than mint a bespoke op? | §9 | open |
| O13 | Signals L1/L2 are designed, not built: until they land, parked calls are uninterruptible short of kill and compute-bound code sees no delivery — scope the POSIX personality's claims to L0 meanwhile | §9 | **mostly addressed (#796/#799)** — L2 safepoint delivery built; L1 built disposition-gated for the capability path's blocking pipe parks (a *deliverable* signal → parked read/write returns `-EINTR`; ignored/masked → none). Remaining: `join`/endpoint/completion parks, the embedder-async ^C hook, JIT/bytecode parity |
| O14 | Attest's `freeze_authority` field requires freeze authority to be *explicit* — **representation landed** (#1440): `Binding::FreezeAuthority`, durable across freeze/thaw and askable via `Host::holds_freeze_authority`; its carve-named form, granted at a §14 nested spawn over the instantiator's range, went with the carve (#1867). `attest.freeze_exposed` is now **derived** — `durable && holds_authority` — rather than inferred from placement, with the same observable value for every domain that exists today. A **detached** child has no sub-range to be named by, so freeze authority over detached progeny is the all-or-nothing form (owner decision, 2026-09-17: A decides whether B may freeze *any* of its detached children; per-child granularity deferred). Crucially it is never self-minted — a nested parent already reads its child's carve, so self-granting there documents a fact, while a detached child's window is not readable by its parent, so a self-mint would dissolve the isolation the spawn just asked for; it comes from an embedder grant or an ancestor's re-grant. **The detached-spawn gate is lifted (#1361 step 4, 2026-09-23):** a durable parent holding freeze authority spawns detached children of attested-freezable modules on every engine (the rule sits in the shared `Host::admit_detached_spawn`), and its freeze captures each as its own artifact inside the parent's (DURABILITY.md §4); the module-handle prerequisite was cleared first (#1361, 2026-09-18: an attested-freezable grant is durable, carried by its §4 content digest) | §6 | **conceptual half closed** (INVARIANTS #14 ruling 2026-09-08, #1289 R1: freeze authority is an explicit, attenuating capability, per grant not per placement; `attest` reports `freeze_exposed = durable`, the conservative truth for a nested child whose parent's aliasing implies the grant). **Remaining plumbing (in flight):** a durable **freeze/thaw** must capture + restore a child's `Attestation` (the thaw re-attach path currently defaults it) so a detached child's placement/exposure survives — the prerequisite for the detached-spawn refusal to become "refuse unless a freeze-authority holder is registered" (**#1412, 2026-09-14:** R1's slice-1 spawn lift is deferred until that plumbing and the #1361 capture land — the detached spawn's `!durable` gate is restored on all three engines meanwhile, since R1's compensating freeze refusal was a `ThreadFault` and existed only on the tree-walk path) — a `DURABILITY.md` follow-up |

---

**[PROPOSED DECISION D63 — process primitives, not process policy (the D56 move, applied
to processes).]** The substrate is four capability-shaped objects — `Domain`
(create-suspended / grant / call / resume / start / join / poll / kill / detach / clone),
`Endpoint` (mintable guest-serviceable interfaces — §14's virtualization as mechanism),
window sources (visibility = provenance: nested `AddressSpace` carve vs. platform-minted
detached window), and `Budget` (§15's quota as a passable, splittable object) — riding
existing machinery (`Module`, `SharedRegion`, futex, parked completions, D60 durable clone). Every
process "dial" is an argument or a verb, never a mode flag; OS semantics (POSIX for
Bash/BusyBox first; others by design) are guest-library personalities the substrate never
learns. One deliberate amendment to settled text: `self.*` gains a read-only,
non-interposable `attest` (isolation tier + window provenance) as the sole trust anchor
against hostile nested hosts — amending §14's "no am-I-nested query" with an opt-in
exception, bounded by the hard rule that reflection + attest are the *entire*
non-interposable surface. **No new instructions; no verifier or confinement-lowering
change; all substrate code is authority-TCB (§2a).** Rationale: the factoring maps
one-to-one onto settled decisions (D19 attenuation, D42 ABI, D46 open capabilities, D56
primitives-not-policy, §15 quotas-as-capabilities), so the marginal cost is capability
plumbing; orthogonality-via-arguments avoids the mode-matrix op explosion; and the
staged shell (BusyBox → Bash) remains the differential-testable exit criterion.
