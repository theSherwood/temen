# Durable Domains — Snapshot / Restore / Clone

> **Status (2026-12, `#3316` / `#3319`): canonical host-captured IR frames (`FrameSnap` / `TAG_FRAMES`),
> unified `PageImage`, and one quiesce path across `Engine::Bytecode` and `Engine::Cranelift` —
> `temen-durable` and the in-window `ShadowArena` are retired.** This file is the single source of
> truth for the *design and implementation status* of durable domains. Every verified module (and
> every §22 guest-JIT unit) freezes and thaws natively without IR instrumentation, without any
> runtime-private words in guest memory (`INVARIANTS.md` #16), and with seamless cross-engine
> portability (`Bytecode <-> Cranelift`, `Cooperative <-> Parallel`, plus native un-instrumented
> Cranelift `fork()` / `self.clone_caller` / `self.reap`). Snapshot format v61 removes `ShadowArena`,
> `root_sp`, and `durable_slot`/`sp` and requires canonical `TAG_FRAMES` entries for every live
> thread, fiber, and `ServeHandler`. Historical sections below describing the retired `temen-durable`
> shadow-stack transform and `ShadowArena` record how the protocol evolved before `#3316`. The
> master design is `DESIGN.md` (D-notes, §-sections).
>
> Proposed decision: **D60** (D59 is currently the last). See bottom of file.

**Carve placement is retired** (INVARIANTS.md #13, ruling 2026-09-29; deleted in #1867): every §14
child runs in a detached window, and the nested carve path is gone from every engine. For this
document that means the nested subtree freeze that rode the parent's window image (the `UNWINDING`
broadcast into a child's carve, `FrozenNested` re-attach records, thaw's in-place carve re-attach, the
carve-named `FreezeAuthority`) is deleted; the surviving mechanism is the detached child's own
root-shaped artifact (Section 8), rung to unwind by its freeze doorbell under freeze authority over
the holder's detached progeny (§4, "Detached children"). Carve descriptions below are marked
**Retired** and are history. Every engine traps the carve spawn `CapFault` (#1867 slice 2), and the
nested freeze/thaw is deleted on every engine (#1867 slice 3): snapshot v44 drops Section 2's
nested-child block and the carve-named freeze authority, so an older artifact carrying either is
refused by its version. The tests that pinned it by spawning a carve child are deleted with the spawn
(`durable_nesting.rs`'s nested half, `durable_nesting_jit.rs`); the detached path's twins are
`durable_detached_jit.rs` and temen-interp's `durable_detached_parity.rs`. New work targets the
detached path, and planned work below that would extend the carve path (JIT nesting parity,
separate-module carve children, carve-masking fuzz units, nested freeze declines "to be closed") is
withdrawn — those gaps close by deletion. #1814's divergence (concurrent use of a carve) went with
the spawn.

A "durable" domain can be quiesced, serialized to `(window pages + prots, shadow
control state, handle table)`, and later restored to bytewise-equivalent execution —
possibly on the other backend, possibly on a different host. The artifact must
survive: a recompile, a Cranelift version bump, ASLR, and JIT↔interp migration
(see §1 for the precise meaning of "survive a recompile" — it is narrower than it
sounds).

---

## 0. Orientation — how this lands on the existing VM

Grounding the proposal in what already exists (verified against the tree):

- **IR shape is ideal for the codec.** `temen-ir` is a flat CFG of block-local typed
  SSA with explicit block params and **no phi nodes** (`crates/temen-ir/src/lib.rs`
  `Block { params, insts, term }`). So resume-point liveness is *free*: a
  continuation block's `params` already are the live set, and the verifier
  (`temen-verify`) does no liveness/dominance analysis — it is a single linear forward
  type pass. A function whose blocks capture values of their dominators (#2454) is
  first converted to that block-local form (`Func::localize`), so the transform's
  per-block liveness still holds; only the functions it instruments change.
- **Dispatch primitive exists.** `Terminator::BrTable` (verifier-constrained: valid
  well-typed arm or trapping default, checks in `crates/temen-verify/src/lib.rs`) is
  exactly the rewind dispatch we need. No new instruction.
- **Suspension is explicit IR.** `Suspend`, `ContResume`, `ContNew`, and `CapCall`
  are real instructions; `Func::uses_concurrency()` already scans for them.
- **Memory substrate is close.** `temen-mem` owns the window; page protections
  (`PageProt`) and bulk snapshot-read (`read_into`, `SNAP_CAP`) already exist for the
  escape-oracle. **Restore (write pages back + re-establish prots) does not exist yet
  and is new escape-TCB code** — see §6/§9.
- **Nesting is real.** A child window was a power-of-two sub-range of the parent's via
  `Window::sub()` (`crates/temen-mask/src/lib.rs`), the §4 subtree. *(Retired: every §14 child now
  has a window of its own, and `Window::sub` is deleted, #1867.)*
- **The oracle is production machinery.** `crates/temen/tests/jit_diff.rs` and
  `fuzz/fuzz_targets/diff.rs` already run every program on interp and JIT and assert
  equivalence. The new snapshot property (§7) plugs straight in.
- **Tooling-tier precedent.** `temen-text` is a non-TCB crate depending only on
  `temen-ir`. The transform pass follows the same pattern (+0 TCB).

---

## 1. Goal & non-goals

**Goal.** Capture a running durable domain into a backend-independent,
recompile-survivable artifact and resume it later.

**What "survives a recompile" precisely means** (this needs to be exact — see
Risk R5):
- **Backend recompile / Cranelift bump / ASLR / JIT↔interp:** yes. The suspended
  state is IR-level and references no native address, register, or compiled code.
- **Re-running the *transform* (different block-splitting → different resume-id
  numbering):** **no, not automatically.** The shadow-stack schema is a function of
  the instrumented module's structure. The artifact is therefore *backend-portable*
  but *coupled to a specific instrumented-module identity*. The snapshot format must
  carry the instrumented-module hash; restore requires the same instrumented module.
  (This is asyncify's "can't thaw into a differently-compiled binary.")

**Non-goals.** Snapshotting non-durable domains (they pay nothing — §6). Capturing a
native stack as bytes (dies on relocation/recompile — §2). A built-in scheduler or
M:N runtime (orthogonal; honours D22/D56 — the VM ships *mechanism, not a
scheduler*).

**Clarification — a reactor *moment* is not a counter-example to the first non-goal (2026-09-15,
#1457).** A reactor moment (a `temen_runtime::moment::Moment` — moved from retired `temen_interp::moment::Moment` in `#3236` — whose continuation is `None`) captures an **un-instrumented**
guest — a Doom/bounce/life reactor pays none of §2's transform cost — which reads like the
non-goal above until you see what it does *not* capture: a continuation. A reactor's `tick`
returns to the host every frame, so at a frame boundary there is no guest stack, no shadow stack
and no in-flight call; the window image (`MemLayout` — bytes + page-protection map) plus the
host-side capability state (undrained input queues, `fs` cursors) is the whole of the guest's
state. So the non-goal stands exactly as written: what a non-durable domain cannot do is be
frozen **mid-execution**, because that is what the transform buys. Capturing one *between*
executions costs nothing and always could. The two are the same mechanism at different stop
points — one `Moment` type parameterized by its continuation — which is the convergence #1454
scopes and #1460 lands; a moment is likewise not portable across a process the way a §12
artifact is, because its powerbox is re-granted rather than serialized (that gap is #1455).

**Follow-on — the moment as a §12 artifact (2026-09-15, #1458).** With #1455 landed, that last gap is
closed: a reactor freezes to an ordinary §12 artifact (`OnrampReactor::freeze` /
`JitOnrampReactor::freeze`, both `freeze_layout` over the same `MemLayout` a moment captures) and thaws
into a fresh reactor whose capabilities are re-granted **by name** through the registrar. Two
properties come from *where* it is frozen rather than from any machinery: the control section is empty
(no continuation at a frame boundary, so no `temen-durable` instrumentation), and the image is
post-`_start`, so a thaw deliberately does not re-run the entry — for Doom that is seconds of WAD
parsing skipped, which is most of what a save-state is for. Both tiers freeze, because a save-state the
playable (emitted) tier cannot take is not the feature (INVARIANTS #14); the artifact is tier-local in
practice only because the two reserve different window sizes, and a mismatched image is refused rather
than splatted over a prefix. *(#1414 S4-4: one reactor now serves both tiers, so there is one
`freeze`, and an artifact thaws onto either tier.)* Gated by `browser/tests/reactor_moment.rs`,
`browser/tests/coop_tierup_driver.rs` (the emitted tier), and the page-level
`browser-play-savestate-test.mjs`.

**Follow-on — from rewind to scrub (2026-09-16, #1457 items 3–4).** A moment on its own only goes
*back* to a point someone thought to save. `ReactorTimeline` adds the two things that make that a
scrub: a **tick-indexed input tape** and a **keyframe ladder**, so any recorded tick is reachable —
restore the nearest rung at or before it, re-feed the tape forward. It is written against a
`MomentReactor` trait rather than a concrete reactor, so one ladder serves the engine-backed
interpreter reactor, the shared-window one, and the emitted tier whose `tick` the embedder runs
(INVARIANTS #15).

*The finding worth recording: the tape records the **driver**, not the guest.* #1457's sketch pointed
at `Host::record_caps` — the `CapTape` seam the debug checkpoint ladder rides, which tapes every
`HOST_PROC` crossing so a replay can serve it without a live powerbox — and noted that for a reactor
that tape would carry every `display.present` and the `mem_writes` of every `fs` read, roughly the
whole WAD per keyframe interval. The right conclusion is stronger than "make it selective": a reactor
needs none of it. It replays against its **live** powerbox, and everything those capabilities read
from is already inside the moment (the input queues and `fs` cursors are captured cap state, the
window is the image, and the on-ramp powerbox grants no wall clock and no entropy), so the guest's
crossings **recompute** rather than needing to be served. What is genuinely outside the moment is what
the host injects from the outside world, and that is all the tape holds. The two ladders are therefore
not one mechanism with two tape policies: the debug ladder must tape because it rebuilds the powerbox,
and the reactor ladder must not because it keeps one. That boundary is the claim's edge, too — a
reactor granted a genuinely nondeterministic capability would need its crossings taped, and *then* the
recorded-input predicate #1457 sketched is the right move.

One ordering rule makes the tape and the moment compose: a keyframe is taken **before** the tick's
input reaches the queues, so that input sits in the tape alone and a replay feeds it exactly once.
Taken after, it would sit in both. The reactor fixtures cannot witness that through their frames —
`bounce` and `life` drain their whole queue each tick and fold it idempotently, though the `keyboard`
ABI explicitly allows a guest to take one event per tick, which is how Doom's `DG_GetKey` is pumped —
so it is gated where it *is* visible: a rung, restored and frozen to a §12 artifact, must be
byte-identical to a reactor driven the same way that was never handed that tick's input — and, since
the ladder reached native, directly, by a hand-written guest that takes **one** event per tick
(`crates/temen-interp/tests/native_reactor_timeline.rs`), where a doubled event shifts every later
value.

**Follow-on — one ladder, everywhere (2026-09-16, #1457 items 5–6).** The ladder shipped in
`temen-browser`, and the playground page already had one of its own in JavaScript (#1458, when the
engine offered only take/restore/free and policy was left to the page). Two implementations of one
behaviour, already disagreeing on eviction and on whether the start of a run stays reachable — so this
slice collapsed them instead of adding a third. The reactor moment, `MomentReactor`, `ReactorInput` and
`ReactorTimeline` now live in **`temen_interp::moment`**, the page drives that one through a new
`temen_onramp_timeline_*` FFI, and `web/play.js` keeps only what is genuinely the page's: the frame
loop, the DOM, and a cached picture beside each rung (the presented frame is *output* — no guest reads
it back, so it is deliberately not in a moment, but a scrub landing exactly on a rung runs no frames
and something has to repaint).

Two pieces of design fell out of the move, and both are the parameterization rather than a fork
(INVARIANTS #15):

- **The timeline does not own the reactor, and "who runs the tick" is a type.** A wasm-JIT reactor's
  `tick` is emitted wasm that the embedder compiled and calls — in the browser that is JavaScript, so
  there is no tick for Rust to run at all. `MomentReactor` therefore covers capture/restore/input only,
  and a reactor that *can* step itself additionally implements `SteppableReactor` and gets the
  self-driving `frame`/`seek`. Everyone else uses `begin_tick` / their own tick / `end_tick`. The
  alternative — one trait with a `step` the emitted tier answers with a refusal — would compile for a
  reactor that cannot run it and fail halfway through a tick it had already opened.
- **The ring takes a byte budget as well as a count,** because a rung costs a window image: eight rungs
  is a few KiB for `bounce` and 128 MiB for Doom. Tick 0 is pinned inside both bounds, so the whole run
  stays reachable; the page's old ring evicted oldest-first, which walked the left edge of the scrub
  track forward and left the start of a run visible on the bar and unreachable by it.

Native parity (#14's host-target axis) is what the crate move buys: a native embedder builds a reactor
out of the same `bytecode::Reactor` + `Host` and gets the same ladder, gated by
`native_reactor_timeline.rs` — a hand-granted powerbox, a hand-written guest, no cdylib. What is still
absent natively is a *convenience driver* (`temen-run` has `Session`, which round-trips only a window
prefix and so cannot host a grown-heap reactor at all); that is packaging, not capability, and wants a
consumer before it is built.

**Follow-on — one ladder for the debug checkpoints too (2026-09-16, #1460 first half).** #1454 was filed
because three routes captured "a moment" and each kept its own ladder of them: the tree-walk
`Inspector`'s `SeekCheckpoint`s, the bytecode engine's `DebugRunSnapshot`/`ScheduledSnapshot` behind
the DAP backend, and the reactor keyframes. All three captured the same two things — a window image and
the host's run-mutable substate — and all three implemented the same sorted, stride-gated, deduped,
nearest-at-or-before ladder over them; two of the three were unbounded. That is now **one** type,
`temen_interp::moment::Moment<C>` (the shared halves plus an engine-chosen continuation `C`), and
**one** ladder, `Ladder<C>`, keyed on whatever monotonic coordinate the driver has — an op clock, a
scheduler turn, a frame tick — which the ladder never has to interpret. The engines' snapshot types
are aliases of it (`DebugRunSnapshot = Moment<DebugRunContinuation>` and so on); the tree-walker's
window image moved from raw bytes onto `MemLayout` in the same change, closing the last holdout of
#1456's "one image form".

*Why this landed before #1414, and what it deliberately does not do.* #1460 was gated on the converged
run driver on the reasoning that a ladder per driver is the thing to avoid. The reactor timeline showed
the ladder can be **driver-agnostic** — it owns no run, runs no tick, and is bracketed by whoever does
— so nothing about it needed the drivers to converge first; landing it earlier means the duplicates
stop forming while #1414 waits. What *does* wait is the continuation: a frame vector, a `Vm` plus
fibers, a task set plus child environments, or nothing at all, are one type parameter here rather than
one enum, because collapsing them onto one restore path is the same work as collapsing the engines'
run loops. That is #1460's second half, and it belongs inside #1414.

*Geometry footnote.* The §12 container's reservation checks were bounded by the **host's** pointer
width (`usize::BITS`). The mask domain is a guest address-space quantity, so an ordinary 4 GiB
reservation (`reserved_log2 == 32`) froze fine on a 64-bit host and refused with `WindowGeometry` on
wasm32 — where the browser engine runs. The chain is now `u64` arithmetic throughout; only the
committed extent, which this host is about to allocate, has to fit a `usize`
(`crates/temen-snapshot/tests/prots.rs::a_four_gib_reservation_round_trips`).

---

## 2. Mechanism — IR-level freeze/thaw (the codec)

The native stack is a continuation in the least durable schema possible: *these exact
addresses in this exact build*. So we never serialize it. Instead a **durable** domain
is compiled through one IR→IR pass that lets each fiber flatten itself into
guest-resident, IR-level state and rebuild itself from it. The native stack remains
the runtime suspension mechanism (scheduling, fault-driven yield, hot suspend); the
transform is only the **codec** for `fiber.freeze` / `fiber.thaw`.

**The transform** (output is ordinary verifier-passing IR; no new instructions):

- **State word** (per vCPU, in-window): `NORMAL | UNWINDING | REWINDING`.
- **Shadow stack** (in-window): per frame, a *resume id* (small int enumerating a
  function's resume points) + the values live across that point.
- **Resume points = block heads.** Split each block after a may-suspend call; the
  continuation block's params *are* the live set (block-local SSA → liveness is
  explicit, no analysis).
- **Unwind:** after each may-suspend call, `if UNWINDING → spill continuation block's
  args to the shadow frame, push resume id, return`. Propagates out to the host.
- **Rewind:** function prologue, `if REWINDING → br_table over resume blocks`; each
  arm reloads its params from the shadow frame and re-issues the in-flight call.
  Dispatch is the existing, verified `br_table`.

**Freeze** = host sets `UNWINDING`, drives every fiber (suspend sites are resume
points) until all native stacks are empty. **Thaw** = restore memory, set
`REWINDING`, re-enter; the stack rebuilds itself through verified code.

**Why not host-side frame capture (annotate existing stacks).** Capture is feasible
(FP-walk + call-site stack maps decode frames into the interp `Frame`). Restore is
not: native re-entry stubs that rebuild each frame *are* asyncify's rewind, but
implemented in `temen-jit` with per-arch unsafe, *outside the differential oracle*. The
transform puts the same logic in verified IR, inside the oracle. (Full comparison: §8.
Note: the rejection rests on "per-arch unsafe outside the oracle," **not** on D56 —
see §8 for why the earlier D56 framing was wrong.)

---

## 3. Security

The shadow stack holds **IR-level tokens only** — never a native address. Adversarial
writes to it reduce to guest-harms-guest, already conceded by the §2a threat model:

| Guest tampering | Outcome |
| --- | --- |
| Forge a resume id | `br_table` is verifier-constrained: lands on a valid, well-typed arm in the same function, or the trapping default. Wrong data or trap — **never a control escape.** |
| Corrupt saved values | Garbage in well-typed slots — a wild store could already do this. |
| Forge the state word | Spurious self-unwind / broken self-rewind — self-DoS. |

This is the `call.dyn` story exactly: the guest already keeps control-adjacent
state (function-table indices, the in-window data stack) in its window, and the answer
is **masked, verified dispatch** — not memory integrity.

**Why this is +0 to the security argument.** Per `DESIGN.md` §4/D38, the escape hinge
is the **confinement-masking lowering** (`temen-mask`), not the verifier. The shadow
stack is ordinary guest memory, so its stores/loads go through that same masked path
as any guest access — the existing hinge already covers it. The verifier still secures
typing/control-flow/index-ranges of the instrumented IR. A transform bug is a
*correctness* bug, never a confinement bug.

**The artifact is untrusted input (owner, 2026-11-13, #3034), and restore is the trust
boundary.** The shadow stack itself crosses as opaque window bytes, as above; but an artifact
also carries structured data the host parses and acts on — the thaw residue (frozen fibers and
vCPUs, the root's extent, the child table, detached children and fork twins), the serve state,
the handle table, guest-JIT units — and on the Cranelift JIT some of it picks the offsets of raw
host stores. Every value restore reads is therefore one of:

1. **checked against the module and the cut** — by the decoder (`temen-snapshot`: geometry,
   canonical order, counts no larger than the bytes left, handle bindings, the serve tickets,
   guest-JIT installs) or by the **one thaw pass**, `temen_ir::thaw::validate`, which admits a
   domain's residue whole only if every value in it is one a run of the module could have made
   (each nested artifact through the same pass, against its own module);
2. **handed to an embedder hook that may only narrow it** — named capabilities, budget ceilings,
   module grants;
3. **re-verified** — a guest-JIT unit's IR goes through the verifier again; or
4. **opaque guest bytes** — window pages, pipe buffers, region bytes — which reach the guest
   only through the confinement lowering, like any other guest memory.

An engine thaws only a residue admitted for the code it runs (#3034 slice 2). The interpreters take
it with `Host::take_admitted`, which runs the pass (`temen_ir::thaw::admit`) against their own code
and root context. The JIT takes it with `Host::take_thaw` against the compiled module's own facts
(`temen_ir::thaw::CodeFacts`, built when it compiled), and `CompiledModule::set_durable` admits the
`Thaw` again against those facts (`Thaw::seed`), never against code its caller names: a `Thaw`
validated for one module, or for another root context, does not seed another. An engine that
re-creates less than all of it declines the thaw whole to the tree-walker rather than thawing part of
it. A residue can sit on a powerbox unsealed (a freeze leaves one there, `Host::leave_freeze`, and
a restore's admitted one is held there until an engine takes it), but no engine's thaw reads it
until the pass has returned it for that engine. The serve state is admitted beside the residue, by
the same pass, and a powerbox holds it in its live serve state (`Host::set_thaw`).

**Restore is decode, then grant, then apply (#2941).** `decode` reads every section of the artifact
and of every artifact nested in it, in the one canonical order (§12.1), and runs every check above,
the pass and the cut-wide ones included, without writing the restoring host. (A reply wait's
ticket is not checked against its callee: the wait record does not say which callee it is on.) `grant` asks the restoring embedder:
its registrar for each domain's named capabilities, its budget hook, and last its region backings,
the one answer that acts (a region is charged and may be an OS object; one rebuilt before a refusal
is dropped, which hands its charge back). `apply` then writes what was decoded and granted and
cannot fail. A restore that refuses leaves the host as it found it. What a restore allocates is the module's declared window and the bytes the
artifact carries: a window's head past its declared memory is held as one committed span
(`PageMap::held_to`), which the thaw holds page by page and its budget pays for (#3137). Before
the region rebuild, the cut's windows and §13 regions are checked against the budgets their thaws
hold them under, in host pages: each nested window (its declared size and its growth, counted by the
rule the thaw charges by, or by its span for a flat holder) and the root's growth against each
carried node's attenuated `mem` ceiling and against the restoring host's own `mem` past the root's
declared window — which, like a fresh run's, is charged past any ceiling — and the regions against
its `channel` (`WindowOverBudget`), since the thaw charges a restored window past every ceiling, or
not at all (#3149). What else a thaw re-creates is still charged past every ceiling (#3160). A window's reservation is bounded by the one the restoring host builds (`Restoring`,
`ReservationRefused`), not by the artifact (#3100). The checks at each use that predate the pass (#2945) stay only in front of a raw host store
or an unchecked index, as a backstop that is loud in debug. Open: whether an artifact may set the
attestation and the guest-JIT quotas at all, or only narrow what the restoring host grants (#3096).

**A freeze checks what a guest writes, where it reads it.** A freeze's residue is the engine's own
state except for one kind of value: each context's **shadow-SP word**, in its region's header, which
is guest memory. The transform's push check bounds a context's word only at that context's own unwind
(`sp` below its frames, or a push past its region's end, traps `Unreachable`), so a word can change
after that. Every engine therefore checks each extent where its freeze reads it out of the window, by
one rule (`temen_ir::thaw::extent_fits`, the rule the thaw pass applies to an artifact's extents):

| Word | Read and checked at | The guest gets |
|---|---|---|
| the root's (context 0, a twin's forking context) | its vCPU's end (TW, the settle that records it); the run root after its unwind (JIT); a detached child's root at its settle (JIT) | that domain ends `Unreachable` |
| a spawned vCPU's | its own end (TW settle; JIT vCPU harvest and inline children) | the thread traps `Unreachable`, which ends its domain |
| a fiber's | its flatten by the freeze drive, or its return under the unwind (TW, bytecode); its `Complete` at the exit swap (JIT) | the drive's trap, `Unreachable`, the run's result |

What the freeze records is the value it checked, so no later write can change it.

**Whose a trap in the cut is** (owner decision 25, #2949). A detached child's own trap during the
cut (a guest fault above, or any other trap its code or its own checks raise, in its root, a thread
of its domain, a fiber it runs or its freeze drive) is the child's, for the one shape this is proven
for (`own_trap_fate`): a detached child that is not demand-paged (withheld, #2455) and had no live
§14 child of its own when the trap ended it, whether or not a freeze of it recorded that child. It ends as a trapped child ends (an unwound root's window and
kept lease go back, once), its join answers the trap (or what its root returned, if the root
returned before the trap), it rides its parent's artifact as a completed child, and the parent's
freeze goes on, on every engine. For any other shape (a demand-paged child, a child with a §14 child
of its own, a fork twin still live at the harvest) the tree-walker refuses the freeze instead, the
child or twin unreached, as every trap in the cut did before decision 25 (#3131). A personality's
twin that trapped before the freeze rang it is not in the cut: it retired then, as that
personality's zombie.

A member the engine **could not freeze** is a refusal, which fails the run on every engine, raised where it is refused: on the tree-walker a park its thaw cannot re-derive, or
a live child nothing can reach (`VCpu::freeze_refused`); on the bytecode engine the same parks, and a
fiber table past its arena (it never reuses a slot, #3101); on the JIT a child whose window the host
could not read in a run that froze (`end_refused`, #2286, #2318). An artifact without the member would look whole and not
be (INVARIANTS #9c, #1689). A trap of the root domain's own vCPUs ends the run as any trap of its
does.

Nothing else is checked at a freeze. The residue rides on the powerbox unsealed (`Host::leave_freeze`), and
whatever thaws from it admits it through the pass first: `restore`, the tree-walker's thaw (each
domain it re-creates, a detached child's and a twin's included), the bytecode engine's and the JIT's.
A bug that left a value no run makes would surface there, as `Malformed`, where the round-trip rows
and the durable differential fuzzing look. A run whose root returned or trapped carries no residue,
though a vCPU of it unwound.

A freeze asked for while an installed unit's thread runs is **declined** (`DeclineCause::UnitThread`)
at the countdown and freeze-on-quiesce triggers, and the run goes on: neither engine's thaw can
resolve a thread's entry in a unit (#3108). The JIT, which has no freeze census, declines a durable
run that hosts a unit's threads whole. A unit's fiber rides: its freeze records the funcref the fiber
was made with (the table slot), which the thaw's start resolves through the re-applied table, on
every engine.

A frame-capture design would have had the same boundary, as a parser over attacker-controlled
frames in the host; this one keeps the structured part small and checks it in one place.

---

## 4. Unit of durability

> **Retired (#1867):** this section's nested-subtree freeze describes the carve path, deleted in #1867
> (INVARIANTS #13, 2026-09-29): the carve half of the snapshot-unit bullet, the subtree freeze and its
> codec, separate-module and depth-2 nesting, and the JIT-parity arc. The detached equivalent is
> "Detached children — live capture and re-launch (v29)" and "The gate is lifted" below.

- **Instrumentation unit = the module** (a compile-mode flag). Includes `Jit`-cap
  units (`DESIGN.md` §22): the host runs the pass on submitted IR before
  verification, so guest-driven JIT composes for free.
- **Snapshot unit = the domain, closed over its nesting subtree (§14).** State lives
  in the domain (window, vCPUs/fibers, handle/dispatch tables); a **nested** child's window
  was a power-of-two sub-range of the parent's (`Window::sub`, deleted with the carve, #1867), and a fault-suspended child
  can only be drained-then-unwound if its code is instrumented. A **detached** child (its own
  window, not a sub-range — §14 / DETACHED_JIT.md) is *not* covered by this subtree freeze:
  under the freeze-authority ruling (INVARIANTS #14, #1289 R1) it freezes as its own
  root-shaped artifact and a subtree snapshot is a consistent cut over the parent's and each
  detached child's — in-flight plumbing (the run driver must reach the detached child's
  `Mem`+`Host` at quiesce), which is why a durable detached spawn refused then.

**The cut and its boundary (owner direction, 2026-09-24).** *Everything inside the cut is data;
only the cut's boundary is an interface, and a boundary edge is recorded and re-bound, never
refused.* The cut is the frozen domain tree. What decides whether a piece of state can be frozen is
where it sits, not what kind it is:

- **Inside the cut, it rides as data.** This covers state the tree's own domains own: window
  images, continuations, handle tables, and host-served objects whose every user is in the tree
  (a pipe between two children, a reap of a child, a `SIGSTOP`'d job). A wait parked inside the cut
  whose operation has not taken effect is abandoned and re-issued on thaw, as the futex wait
  already is (`WAIT_FROZEN`). A wait whose operation has *partly* taken effect records its progress
  instead, so the thaw does not repeat it.
- **Across the boundary, it rides as a named edge.** This covers anything with an end outside the
  tree: the embedder's streams, a pipe to the host or to an unfrozen domain, a named host
  capability. The artifact records the edge, and the thawing embedder re-binds it, as `Stream`
  and `Named` already do (§12.5). An edge the thaw does not re-bind reaches the guest as the ordinary
  failure it must already handle (EOF, `EPIPE`, a closed handle), never as a trap.
- **An operation in flight across the boundary** (a capability call, a ticket, `Blocking.work`)
  either completes before the cut or is cancelled and re-issued on thaw (R2/R6). This is the one
  case that needs per-operation semantics.

**One rule per park site (#1898).** The oracle's scheduler parks a vCPU at one of fourteen sites
(its waiter collections, with a reply and a page fault told apart in the one they share), each a
`ParkSite` with one `FreezeRule`: **re-issue** (re-admit the vCPU under the freeze; its op is
abandoned and the thaw re-issues it), **phase** (it stays parked and another vCPU's unwind wakes
it), or **decline** (no rule yet: the census refuses the freeze up front,
`DeclineCause::Parked(site)`, rather than start one that would stall). Every list that walks the
parked vCPUs (teardown, the census, a freeze's re-admission) is a loop over `ParkSite::ALL`, so a
new collection cannot be missed by one of them. Re-issue: `svc.wait`, futex, pipe read and write,
`waitpid`, a job-control stop, a stream read, and a live call's reply. Phase: `thread.join`, a lane,
a demand-paged child's page fault, whose pager the freeze holds to serve it (#1940, #2455,
below), and a servicer's `wait(pid)` or `wait(-1)`, which its twin's unwind ends (#2571). Decline: a
punted completion, which is a host call outside the cut (#1902), and an offer admission, which a
durable caller never reaches (#1681). A fiber
parked at a site follows the same rule: the freeze drive of whichever vCPU finishes first gives an
unwoken fiber park the placeholder and re-issue word its site calls for, and a resumer that then
claims the flattened fiber sees it still parked (#1677). A serve handler, parked or caught mid-run,
rides the same way, with its reply linkage (#1676).

**A reply wait is a re-issue of the wait, not the call (#1901).** A caller parked on a live callee's
reply has already issued its dispatch: it is queued on the callee, in the callee's handler, or
answered. Every one of those rides the cut on the callee (its serve section), so a freeze abandons the
caller's *wait*: it records the ticket for the caller's shadow context on the caller's powerbox (the
serve section's reply waits, codec v35), and the caller unwinds with its re-issue word set. On thaw the
re-issued call finds the record and waits on that ticket instead of enqueueing the call again, and the
callee, rewound, serves or has served it. (A caller in a nested carve declined instead, since the
carve's powerbox rode without the record; the carve is deleted, #1867.) A thaw re-links a `LiveImpl` to a
re-launched detached child as it does to a re-created nested one.

**How the rule stays enforced (proposed 2026-09-29, for owner sign-off; #1898–#1904).** The rule
above was first applied one park at a time, by hand, and that is where the gaps came from. Four rules
make it hold by construction:

1. **One rule per park site, on every engine.** The table above, for the oracle (#1898). The JIT and
   the bytecode engine apply the same rules (#1904, INVARIANTS #15).
2. **Every park inside the cut is a re-issue.** A park whose op took no effect is abandoned and
   re-issued, as the table's re-issue sites already are. A park waiting on an op that *has* taken
   effect is split in two: the request commits and its ticket rides the artifact as cut data, and the
   wait on that ticket is an ordinary re-issuable park (a reply: #1901). An op that has
   partly taken effect completes short where its semantics allow (a pipe write larger than
   `PIPE_BUF` may return a short count) and records its progress otherwise.
3. **A boundary capability declares its freeze behaviour when it is granted.** An effect that has
   left the VM cannot be made exactly-once by the VM alone. So a capability that can have an
   operation in flight across the boundary declares one of: *re-issue* (idempotent, or no effect
   while parked), *resume by request id* (the provider keeps results by id; the thaw re-binds the
   edge and collects them), *drain* (a bounded wait for completion), or *none*. First-party
   providers implement one of the first three. Granting a *none* capability marks the domain
   non-freezable at grant time, so the embedder learns it when it chooses the capability, not when
   a freeze fails (#1902).
4. **Freeze liveness.** A freeze completes in bounded time when every vCPU is running instrumented
   code (the back-edge polls bound the distance to the next poll), parked at a *re-issue* or *phase*
   site, or inside a host call whose capability declared a freeze behaviour. Anything else is
   declined by the census when the trigger fires (#1671), never discovered mid-unwind and never a
   stall. The park × engine matrix pins it: every site on every engine either freezes and thaws to
   the uninterrupted answer or declines cleanly (#1903).

So the only permanent declines are a *none* capability the embedder chose to grant and the
authority gaps #1703 lists as by design; the transform's coverage gaps (#1695) are a finite
engineering list on another axis.

So a freeze fails only while one of these rules is unimplemented. Each `DeclineCause` (#1671) and
each `NonDurableKind` (§12.5) is a gap against this rule, tracked in #1703, not a permanent carve-out.
The exceptions are the by-design ones #1703 lists, such as an un-attested `Module` grant: those
lack the *authority* to rebuild, not a representation.

**Enforcement (one flag check at instantiate/install):** *a durable domain admits
only freezable modules and may only spawn durable children.* STW quiesces the subtree
as a unit.

**Status: enforcement landed** (`crates/temen/tests/durable_nesting.rs`; the detached spawn's half is
`durable_detached_parity.rs`) — the first slice of nested-guest durability. The freezable bit is a **grant-time attestation**:
`Host::grant_durable_module` marks a `Module` grant as instrumented (the host ran
`temen_durable::transform_module` — a compile-mode fact the runtime cannot re-derive from the
IR, so it is attested like verification; plain `grant_module` grants unmarked). A **durable**
domain's §14 ops then enforce the rule fail-closed (`-EINVAL`): a spawn — `instantiate` /
`spawn_coroutine` (module forms 5/6/7) then, the detached spawn (op 17) now that every engine
refuses the carve spawn (#1867) — refuses an **unmarked** grant; a **same-module** child
stays admissible (it runs the parent's own instrumented funcs); and the admitted child
**inherits durability** — its `Host` + vCPU run durable, so its own spawns/fibers reserve
shadow state and its own nested instantiates re-apply the same admission rule (the subtree
property, recursively). Guest-driven `Jit.compile` (§22) is a module installation too, and the
host-side instrumentation hook now **lands (Slice 1)**: a **durable `Jit` grant**
(`temen_run::grant_jit_durable`) installs a validator that runs `temen_durable::transform_module`
on each submitted unit before verify — the "host runs the pass on submitted IR" composition —
so a durable domain **admits** the (instrumented) unit instead of refusing (`temen-interp` still
runs no pass; the embedder-injected validator does, keeping `temen-durable` out of the TCB). A
unit outside the strict transform's scope (a guest-memory suspend point) fails closed. Pinned by
`crates/temen/tests/durable_guest_jit.rs` (admit-vs-refuse gate; end-to-end NORMAL compile+invoke ≡
non-durable). **Persisting the `JitCode`/`JitTable` handles across a snapshot now lands (Slice 2).**
A `Jit` domain's out-of-line unit state — each unit's already-instrumented+verified IR and the
compile quotas — rides a new snapshot **Section 5** (`TAG_JIT`, temen-snapshot format v16;
`Host::capture_durable_jit`), and the handle table's `JitTable { idx }` / `JitCode { domain, unit }`
bindings become durable (`DurableBinding`), re-pinned into the positionally-rebuilt `jit_tables` on
thaw. Restore **re-decodes and re-verifies** each unit (the artifact is untrusted, so its funcs must
clear the verifier again — the deserialization-boundary re-check, and a forged handle index is
bounds-rejected fail-closed), then an interpreter run invokes the reconstructed unit directly. So a
guest that compiled a unit **keeps it across a checkpoint** instead of draining it (`drain_non_durable`
no longer closes JIT handles). Pinned by `temen-snapshot/tests/jit_roundtrip.rs` (byte-identical
re-serialize; JIT-free elision; fail-closed on a corrupt/tampered unit) and
`durable_guest_jit.rs::durable_jit_domain_survives_freeze_and_invokes` (compile → freeze → restore →
invoke ≡ 42). **Native reconstruct-on-thaw now lands (Slice 3).** The **native/wasm** code pointers are
process-local, so they restore to `0`; `temen_run::reconstruct_jit_units` re-compiles each restored
**live-handled** unit into the thaw run's `CompiledModule` (`define_extra` + `set_jit_unit_native`) —
the cold-start twin of `recompact_into`. `jit_cap_run` runs it transparently after compiling the
module and before re-entering the guest (a no-op for a fresh run, which holds no restored units), so a
native `invoke` of a restored unit runs its **own** code, matching the interpreter thaw (the §12.6
cross-backend contract). The **wasm-JIT** twin is lazy (#1301): `Host::jit_unit_wasm_or_emit` re-emits a restored unit from its IR through the installed emitter on its first `invoke` and caches it, so the browser drivers (which read units through it) run a thawed domain's units on the emitted tier from then on; without an emitter the interpreter fallback stands. Pinned by
`durable_guest_jit.rs::durable_jit_domain_reconstructs_and_invokes_native` (freeze → restore →
`jit_cap_run` reconstructs + invokes natively ≡ 42). **B2 `install` table-slot durability now lands
too:** the dispatch table is a per-run transient (§12.4), so a unit's `install` occupancy — `(slot,
unit)` + the `call.dyn` table reservation — is recorded on the domain (on `install`, dropped on
`uninstall`, on both backends' install ops), rides Section 5 (codec v17), and is **re-applied** when
the thaw run builds its table (interp `DomainTable::install` at the recorded slot, at run entry;
native via `reconstruct_jit_units` → `CompiledModule::install_at`, which also carries an installed
unit whose `CompiledCode` handle was released). So a `call.dyn` through an installed slot resolves
after a freeze/thaw. Pinned by `durable_guest_jit.rs::durable_jit_install_slot_survives_freeze_thaw`(`_native`)
(install → freeze → restore → `call.dyn` ≡ 42, both backends) and
`jit_roundtrip.rs::jit_install_occupancy_round_trips` (byte-identical re-serialize). A unit that names
its own functions (DESIGN.md §22 "Unit-own funcrefs") also fills a slot per function, and the
occupancy records only its entry's: the thaw installs its functions again in the first free slots
(the interpreter as it re-applies the unit's install, the native tier as `reconstruct_jit_units`
re-compiles it), which is where they were only when nothing was installed before the unit. Pinned
for that case by `durable_guest_jit.rs::durable_jit_install_own_funcref_survives_freeze_thaw`.

> **Retired (#1867):** this describes the carve path, deleted in #1867 (INVARIANTS #13, 2026-09-29).
> The detached equivalent: a detached child's units ride Section 5 of its own root-shaped artifact
> ("Detached children — live capture and re-launch (v29)" below).

**A §14 child's guest-JIT units ride its `FrozenChildState`, not Section 5 (#1296).** Section 5 is
captured on the **root** host (`capture_durable_jit` once per artifact), so a nested child that holds a
`Jit` cap of its own — `regrant_into_child` mints it a fresh, attenuated table — would restore a
`JitTable` handle pointing at a table nothing captured. So each frozen child carries its own tables
inline in the v19 child block (a presence byte + the same `table_log2`/domains shape Section 5 uses),
and the interp thaw rebuilds them (`restore_durable_jit`) on the re-created child before its handle
resolves; the thaw also re-injects the durable-JIT admission fns from the root so a thawed child can
compile *new* units too. A durable child compiles at all only because the `jit` re-grant now confers
the hosting authority (`jit_hosts_durable` + the install-fence predicate + the taint fn) — the fence's
tainted set is resolved lazily from the child's *own* module (like `JitMem::SelfModule`), since its
table is minted before that module is bound. Pinned by
`jit_roundtrip.rs::a_frozen_childs_jit_tables_round_trip_through_the_codec` (subtree freeze → restore
carries the child's units + install occupancy, byte-identical re-serialize) and
`temen-interp::a_durable_child_inherits_jit_hosting_and_resolves_its_own_taint` (a durable hosting
child compiles + resolves its own taint; a non-hosting one still refuses).

**In-flight guest-JIT continuations freeze via `install` + `call.dyn` (the design's freezable
path).** `Jit.invoke` is a **seam-free atomic leaf** by design (DESIGN.md §22 / CONSOLIDATION.md §11 —
the nested run refuses anything but a plain return, the fuzzed hinge), so it is *never interrupted
mid-flight*: a freeze lands at the parent's poll after the invoke returns (a bounded invoke completes;
an unbounded one is fuel-bounded, not a hang). The **freezable** way to run suspendable guest-JIT code
is `install` + `call.dyn`, which executes the installed unit in the **caller's own durable
frames** — so a continuation suspended *inside* an installed (instrumented) unit rides the caller's
per-context shadow stack (SP-based, so it composes across the `call.dyn` into the unit's own
module frame with no offset collision) and freezes/thaws with it. On thaw the caller's
`PropagatedIndirect` site re-issues the `call.dyn` (R8) and the install slot survived
(install-durability), so it re-selects the unit, which rewinds. Pinned by
`durable_guest_jit.rs::durable_jit_install_call.dyn_freezes_in_flight_continuation` (freeze
UNWINDING mid-`call.dyn` inside an installed Clock-suspending unit → thaw reloads the saved clock,
≡ the uninterrupted run).

**Install fence (the by-signature-taint gap, closed fail-closed).** The `call.dyn` taint is **by
signature** (§6, R8): a program that `call.dyn`s an installed unit whose signature *no program
function taints* would reach it at an **un-instrumented** site — a freeze mid-unit then silently loses
the unit's continuation on thaw (a demonstrated wrong answer, not a trap:
`durable_guest_jit.rs`'s untamed double-`call.dyn` returned 243 vs. the correct 285, R9's
module-wide guest-memory rejection notwithstanding — the vector uses neither memory nor globals). Since
"the unit suspends" is only known at install/compile time (not at the program transform, which is why a
blunt transform-level reject would wrongly kill the tested new→old unit `call.dyn` and durable
non-suspending dispatch), the fence lives at **`Jit.compile`**: a durable domain **rejects a
*suspendable* unit whose entry signature the program does not taint** (`temen_durable::
unit_suspends_untainted`, injected as the `Host` taint gate by `grant_jit_durable` alongside the
program's `tainted_signatures_of`). Can't compile ⇒ can't install ⇒ the un-instrumented-site path is
unreachable. The analysis lives in `temen-durable`; the TCB `Host` only stores the tainted-sig data and
calls the injected predicate (no `temen-durable` dependency in the TCB). A non-suspending unit, or a
suspending unit whose signature the program *does* taint (the seam exists — the in-flight test's case),
is admitted. Pinned by `durable_guest_jit.rs::durable_jit_compile_fences_suspending_untainted_unit`
(all three branches). *Remaining lift (not a soundness gap):* **widening** the taint so such programs are
*admitted* — instrument *every* `call.dyn` as may-suspend once a `Jit` cap is granted — trades an
always-on poll on all durable indirect calls (+ shadow-frame budget pressure) for accepting the
run-time-installable-targets case; deferred until a workload needs it.
The **JIT**'s native §14 nursery failed `instantiate`/`coro_spawn`
closed under a durable run (its child runner re-compiled children with no durable state; the
interpreter was the reference for durable nesting). Both are retired (#2069, #1867); a durable JIT
run's detached children freeze through `durable_detached_jit.rs`'s path. Non-durable
domains are unaffected (`separate_module.rs` unchanged).

> **Retired (#1867):** from its subtree-freeze slice on, this block describes the carve path (the
> `UNWINDING` broadcast into the carve, `FrozenNested`, in-place carve re-attach), deleted in #1867
> (INVARIANTS #13, 2026-09-29). The detached equivalent is the doorbell, harvest and
> `relaunch_detached` path in "Detached children — live capture and re-launch (v29)" below.

**Freeze × live §14 children — fail-closed (same PR).** A freeze that completes while a §14
child is **live-or-unjoined** (an `instantiate`d domain still running / its join pending, or a
**suspended coroutine**) now **refuses** (`ThreadFault`, like the join-deadlock fail-closed)
instead of minting a corrupt artifact: the child is its own domain, and its continuation +
pending join result live host-side only, so a thaw of such an artifact faulted (the parent's
reloaded child handle resolved in an empty table — found by a deterministic probe, pre-existing
on main). `VCpu.nested_slots` distinguishes §14 children from `thread.spawn` vCPUs in the shared
join table (the latter legitimately ride the artifact as `FrozenVCpu` residue and are untouched).
A freeze landing **after** the child is joined mints a valid artifact whose thaw **reloads** the
join result — the child is never re-run (`durable_nesting.rs::freeze_after_nested_child_joined_…`).
*(Aside: the deterministic `arm_freeze_after` trigger deliberately ticks only on
`cont.resume`/`suspend` — call.cap is not counted — so the freeze-after-join test drives a fiber
after the join to place the trigger.)* The **bytecode** engine's durable-capture entry now
**declines** §14 modules (falling back to the tree-walker, which owns the durable nesting rules —
temen-run's bytecode backend already falls back on decline), exactly as it declines `thread.*`: its
own instantiate arm has neither the admission check nor the fail-closed, and would otherwise mint
the same thaw-faulting artifact. **Subtree freeze — first slice landed (stage A+B, interp, in-memory).** The fail-closed is
**lifted for the covered shape**: a freeze over a **live same-module depth-1 child** now freezes
the subtree as a unit. The mechanics exploit the §4 structure directly — the child's window is a
sub-range of the parent's, so its *entire* state (window bytes, durable reserve: shadow regions,
state + SP words, its unwound continuation) already rides the parent's window image. What lands:
**(i)** the subtree STW broadcast — at the parent's freeze-unwind, `UNWINDING` is written into
each live child's carve state word; the child (a scheduler task the run drains before the window
is snapshotted) self-unwinds into its carve's own reserve at its next poll; **(ii)**
[`FrozenNested`] residue — slot + carve geometry + entry, the small host-side re-attach record
(`Host::frozen_nested`/`set_frozen_nested`, the in-memory transport); **(iii)** thaw re-attach —
the carve is `begin_thaw`'d in place (its freeze word cleared, its context-0 thaw word set), the
child domain is re-created around it (nested view, fresh attenuated powerbox with the *same
grants in the same order* so reloaded handle values resolve), re-entered `REWINDING` from the
extent its carve's shadow-SP word holds, and the root's join table is rebuilt at the recorded
slot — the root's re-executed `join` parks until the rewound child completes, exactly as
pre-freeze. Pinned by `durable_nesting.rs::freeze_with_live_nested_child_thaws_and_completes` (a
looping child frozen live; the thaw reproduces the uninterrupted total). **Still fail-closed**
(refusal preserved + pinned): suspended coroutines (host-side native continuations), a completed
child that **trapped** (its trap can't ride yet), nested-in-nested, mixing with unjoined
`thread.spawn` children (the two thaw seedings would contend for the join table), and a nested child
owning fibers (child-local residue). **Completed-result residue (v9).** A freeze landing while a §14 child is
**completed-but-unjoined** (finished before the freeze, its result posted to the scheduler but not
yet joined) no longer refuses: the freeze **takes** that result and records it as
`FrozenNested::completed_result` (no `UNWINDING` broadcast — nothing to unwind), and the thaw posts
it straight into the parent's join table so the re-executed `thread.join` delivers it **without
re-running** the child (reload-not-reissue — no double side effects) — the §14 analog of the
`thread.spawn` follow-up A. Pinned by
`durable_nesting.rs::freeze_with_completed_unjoined_child_rides_and_reloads` (two children: A
joined-first/long loop, B completes unjoined; the armed freeze catches B done-but-unjoined; the
residue carries `completed_result: Some(33)`; the thaw reloads it, in-memory and through the
codec with a byte-identical canonical re-freeze). With this, a depth-1 same-module child survives a
freeze in **any** state — live mid-run, completed-unjoined, or already joined. **Stage C — codec landed
(`FORMAT_VERSION` 7→8; v9 adds the completed-result field, v11 the separate-module digest, per nested record).** The nested artifact is now a real §12 artifact: the `FrozenNested`
re-attach records ride **Section 2**, appended after the fiber + vCPU residue and only when
present (canonical ascending slot; fiber-/vCPU-only artifacts keep the pre-nesting Section-2
byte layout — only the container version differs), and `restore` re-seeds `Host::frozen_nested`.
The child's carve — window bytes, durable reserve, unwound continuation — was already in the
window image, so the encoding is just the re-attach record. Pinned by
`durable_nesting.rs::nested_artifact_serializes_restores_and_thaws_through_the_codec`: freeze the
live child → serialize → restore into a fresh host → **§12.6 canonical re-freeze byte-identical**
→ thaw completes the child's loop and the join delivers the uninterrupted total — the full
`freeze → serialize → restore → thaw ≡ uninterrupted` contract across the nesting boundary.

**Detached children — completed-result residue (v23, #1361 step 2).** The §14 **detached** spawn (op
15 then, the op-17 record since #2067) gives a child its *own* window rather than a carve in the parent's, so a
**live** one at a freeze stays fail-closed: the subtree STW broadcasts `UNWINDING` only into carves
within *this* window image, never reaching a detached child's separate window (the O6 mid-flight
capture — step 3). A **completed-but-unjoined** one, though, needs nothing of that separate window:
only its `thread.join` result crosses, exactly as for a completed nested child. It rides as a
`FrozenDetached { parent_task, slot, completed_result }` in **Section 2**, trailing the nested block
(which is emitted with count 0 when only detached residue is present, so the decoder always reads a
nested count first; since v44, #1867, the nested block is gone and the detached block follows the
vCPU residue directly, present iff non-empty); a domain that froze no detached child is
byte-identical to v22 but for the version field. On thaw the runtime posts the result into the scheduler and rebuilds the parent's join
edge — the parent's re-executed `thread.join` reloads it **without re-spawning** the child (the spawn is a
`call.cap` checkpoint, so the rewind reloads its spilled slot handle rather than re-running the
spawn). The residue type, the freeze-capture (completed → capture, else the existing fail-closed
refusal), the codec, and the thaw-delivery are a verbatim structural mirror of the nested
completed-result path above; the codec round-trip is pinned by
`roundtrip.rs::a_completed_detached_child_rides_the_control_section`. (The detached spawn's `!durable` admission
gate that kept this inert came out with step 4, below.) The module-handle prerequisite was cleared
first: a detached spawn takes a *module handle*, which
`capture_durable_handles` used to refuse outright, so a durable parent that spawned a detached child
could not be frozen at all; an attested-freezable grant is durable as of #1361 (§12.5 above), and no
post-spawn cap-close op is needed. Under a scratch
gate-lift the admission path and the still-running fail-closed refusal both check out; a completed
capture at freeze is the scheduling-fragile "child must finish during a parent park" case Finding 1
flagged, deferred with step 4.
**Detached children — live capture and re-launch (v29, #1361 steps 3–4).** A **live** detached child
is reached by a **doorbell**, not a broadcast: the spawner rings it at its unwind, the child sets its
*own* freeze word at its next op and unwinds like any root, and the run driver **harvests** its unwound
window and powerbox once every vCPU has finished (`CapturedDetached`). The harvest is recursive (a
captured child's own detached children rang from *its* powerbox), and an undrained record anywhere in
the tree is flattened into the root's `unreached_detached()`, which `freeze` refuses as
`FreezeError::DetachedUnreached` rather than emitting part of the tree. Each captured child rides
**Section 8** (`TAG_DETACHED`) as its **own root-shaped artifact** — this same format, frozen from its
own powerbox, so its fibers, vCPUs, nested and detached children ride its own sections — behind the
spawner-held `DetachedLaunch`: the edge (`parent_task`, `slot`), the child's frozen `task` id, its
module digest, its lane, its import names, for a demand-paged child its pager export
(v47, #2438), and whether the spawner still holds its join claim (v51, #2465). A child the spawner
detached (`Instantiator.detach`, op 10) is in the cut as one a join slot names: the spawner rings
and records it from its `unreaped` list at its unwind, the census checks it, and a paged one holds
its pager's domain (#2455). One that already ended leaves nothing, since no one can join it. A
child starts at its module's function 0 and binds its manifest strictly, so the
record carried an entry and a same-module flag only until v43 (#2219). Its
fuel, `spawn` and `channel` bounds are its budget node's (Section 10, #1944 slice 3; the launch record
carried them itself until v38). A thaw
may narrow those bounds, never widen them. Restore rebuilds each child
into a fresh powerbox holding the restoring host's thaw seams (`Host::detached_thaw_host`: its durable
module grants and JIT admission copied, its registrar and budget hook lent), so one restoring host
decides what the whole tree gets back; a child whose module it no longer grants is
`ModuleUnresolved`. The oracle's thaw re-launches each child (`relaunch_detached`) on its own window
under `REWINDING`, seeds its residue through the same `seed_domain` as the run's root (resolving its
residue's `parent_task`s through its frozen id), and re-links the spawner's join slot, doorbell, kill
flag and lane — so the spawner's rewound `thread.join` parks on it exactly as before the cut — and the
stdio the spawner had re-granted it, aliased to the spawner's streams again (#2054). A child the
spawner had detached gets no join slot or lane back: it goes back on `unreaped`, so the spawner's
handle still reaches nothing and a later detach reaps it. A child the thaw does not re-launch (its
grant gone, its imports no longer binding, or no room for it in the process's pools, #2318) is
dropped, and what the freeze kept charged for it goes back with what it kept for the child's own
captured children (`Host::drop_restored`, #2430). One its spawner can join ends with `ThreadFault`,
which the rewound join answers, on both engines. Nesting
depth inside one artifact is bounded (`MAX_DETACHED_DEPTH`, on both sides). A binding in an artifact
is bounded by the window's **reservation**, not its committed image: a detached child's starter caps
span its reservation (as a root's do, so `vm_map` can grow into it), and every host-side use is
contained by the reservation, whose uncommitted tail faults inside the window.

**Fork twins (v49, #1688).** A personality `fork()`'s twin is a domain of its own, a private copy of
its parent's window and a duplicate of its powerbox, reaped by its parent's `waitpid`, so it rides
as a live detached child does, keyed by its pid where a child is keyed by its join slot. A durable
twin of the personality gets a doorbell at the fork. When a freeze's census passes, every twin's
bell rings (`ring_twins`), and a twin forked after that is born rung. The harvest captures each twin
that unwound (`CapturedTwin`) onto its parent domain's powerbox and recurses, so its own twins and
children ride too; any other twin is unreached, and `freeze` refuses (`FreezeError::TwinUnreached`).
A twin that exited is the personality's zombie by then, not the scheduler's (it retires from the
core at its exit, after its exit hooks run), so the personality's state carries it. Each captured
twin rides **Section 12** (`TAG_TWINS`), ascending pid, as its own root-shaped artifact bound to its
parent's program (a durable domain never execs), behind its launch record: its entry function, its
shadow context and its import names. The thaw re-creates each twin (`relaunch_twin`) under the pid
its `fork()` returned, since guests hold pids and the personality's table names them: every pid the
artifact carries is reserved before the thaw mints any id. The thaw's registrar
(`temen_posix::Thaw`) re-binds each personality entry to its process and grants that process's doors
(signal, exit hook, exec remap), which the restore installs as a fork installs them. The census
declines while a twin no freeze can carry lives: a `posix_spawn`ed process, whose uninstrumented
command image has no doorbell. A `fork` or `posix_spawn` under a landed freeze is abandoned
for the thaw to re-issue. The tree-walker carries twins; the bytecode tier carries none and declines
a freeze while one lives (#1904), and a durable Cranelift run never serves `fork`. Pinned by
`temen`'s `durable_fork.rs` and the park matrix's `waitpid` row.

**A servicer's twins too (v50, #2571).** A twin a servicer's `clone_caller` forked (FORK.md §8's
manager topology) rides as a personality's does, with two differences, both from who reaps it.
- **Its exit waits in the core.** The servicer's `wait` reaps it from the scheduler's records, so
  one that exited unreaped rides its parent's Section 12 as its outcome (`FrozenTwin`), and the thaw
  files it again for that `wait`. The freeze rings only live twins, so one that ended before the
  ring is never rung, and its end is its own. One that ended after the ring, otherwise than by
  returning, may have been reaped by the run's own teardown, so it is unreached.
- **Its parent's waits park in the core.** A `wait(pid)` parks in `join_waiters` and a `wait(-1)`
  in `reap_any_waiters`, both phase sites: the twin's unwind wakes the waiter, which abandons its
  wait (`Pending::ReapPid`), so the thaw re-issues it against the re-created twin.

Its launch record says which reaper it has, so the thaw re-files it as the servicer's. The twin holds
its parent's `fork` offer, a re-granted `child_offer`, which rides by its callee's task id (§13.4
4d). Pinned by `durable_fork.rs`'s servicer tests (live, exited and crashed twins, each waited on by
pid and by `wait(-1)`, through two freeze rounds) and the park matrix's `wait(-1)` row.

**A demand-paged child is durable too (#2438).** A child whose spawn record named a pager
(§2.2, #1862) freezes like any detached child, and its pager rides its launch record: the
codec refuses a record naming anything but a `{ page: (i64) -> (i64) }` export of the
spawner's program, as op 17 does, and the thaw re-links the child's faults to that export on
the re-created spawner. Nothing about faults rides the artifact. A page the pager never
supplied is still unmapped in the child's image, so after the thaw it faults again and the
pager supplies it then: the rewound access is the re-issue (INVARIANTS #7). The runtime's own
words are never demand-paged: the pages a durable module's page ops may not touch
(`ShadowArena::fences`, #2426), its declared shadow arena, control words included, stay mapped,
because the runtime reads and writes them at every safepoint, freeze and thaw, and the pager,
which cannot see the child's window, could only supply a stale copy (the cause of #2438's
silent wrong results). The harvest captures only a child whose run ended by unwinding. One the
bell reached after its last poll returned instead, and rides as a completed child, as one that
ended before the bell does (#1688). One that trapped, that a deadlock teardown reaped where it
parked, or that ran to its end while held for its own paged children (#2455, below) keeps a window
but has nothing to resume, and the freeze is refused (`DetachedUnreached`). A durable run pages on the
tree-walker only: the bytecode engine's durable entry declines a module that spawns (§4), so a
routed run of a pager-capable program freezes and thaws there. The Cranelift JIT pages a child
only in a run that is not durable: it refuses a pager record in a durable run, and refuses to thaw
a paged child rather than run it with no pager (#2489).
Pinned by `temen`'s `durable_paged_detached.rs` and `temen-snapshot`'s
`detached_roundtrip.rs`.

**Leaves first (#2455).** A paged child's pages arrive only through its pager's serve loop, so
a child that faults on its way to a safepoint unwinds only once the fault is served. A freeze
therefore never takes a pager down while a child it pages still runs. Wherever it reaches a
domain (the domain's trigger, its doorbell, the admission of its parks, or a paged spawn in a
domain already unwinding), a domain paging live detached children is **held** instead
(`hold_for_paged`). Its phase stays `NORMAL`, so it runs on and serves. Each such child is rung
at once and its parks are brought through the freeze: a fault park takes the freeze's phase and
waits for its page, as a join waits for its child (#1940). The hold waits on those children,
and when the last has ended it releases, and the domain unwinds after them.

A held domain's guest is still running, so it can meet a child that unwound before it. Such a
child is **withheld**: its outcome is kept from the domain until the release, so to `poll`,
`join`, `grant` and `child_offer` it reads as running, which is how the domain's own cut records
it. A `kill` of it ends it as a kill of a running child does. The cut is consistent because a
withheld child unwound before its spawner's cut and nothing crosses back: the spawner's later
calls into it wait on its queue or ride the cut as a running child's. A root that returns while
held has completed the run, and nothing froze. A domain that keeps spawning paged children keeps
its hold only as long as its budget lasts: a withheld child keeps its window's charge.

**The JIT captures them too.** A durable detached child on the JIT runs as a child-executor task over
its own window, with a freeze cell beside its join-table entry (`DurableCell`: its live window base,
its image once it unwinds). A root freeze **rings** each live child — a store of `UNWINDING` into the
child's *own* freeze word, which is all `FreezeController::request_freeze` does for the root — and the
child unwinds at its next poll; its task deposits the image at finish, and the nursery keeps its
powerbox. That includes a child its spawner detached, whose entry the nursery marks claimed: a join
never claims a child the freeze unwound, so a claimed child that unwound is a detached one, and it
rides unjoinable (#2465). Its thaw re-files it claimed. `temen_run::jit_cap_run` turns that harvest into the interpreter's `CapturedDetached`
(`Arc::from_raw` on the kept powerbox), so **one artifact serves both engines**. A thaw prepares each
child through the same `Host::prepare_detached_relaunch` the interpreter uses, builds its powerbox as a
spawn does, and re-files its task **at its recorded join slot** on a window holding its image, freeze
word `NORMAL` and thaw word `REWINDING`. The child records its program on its own powerbox at spawn
(the import-binding hook sets `self_module`), which is how the harvest names it by digest. A child
that completed but was not joined rides as its `join` outcome (`FrozenDetached`), and a thaw
re-creates it at its join slot as a finished child, so the rewound `join` reloads the value or
answers the trap without spawning the child again (#2041). A thawed run frozen again before that
`join` carries the outcome again (#2044): the interpreter's spawner remembers each `(slot, task)` it
was delivered, and the JIT's nursery marks the child, so the next freeze records it as completed as
it did the first time. A thaw can be armed for that next freeze: a context's `REWINDING` is its own
thaw word's, and the thaw leaves an `ARMED` freeze word alone (it clears only the `UNWINDING` the
artifact froze with). A domain keeps one child table on every engine (#2043), so a slot names one
child everywhere, and the codec refuses an artifact where two records claim one.

**A durable child's own children (#2010).** A durable child that spawns gets a durable nursery of its
own, so its children are durable too, and the freeze reaches them through it:
- **The ring.** It reaches a child's whole subtree: the children of a child it finds live or already
  unwound, never those of one that returned, which run on as the oracle's do. All of it is rung
  before the run's teardown begins, so no task is poisoned under a word nobody has rung yet. A spawn
  rings a child it files while the ring is under way, which the ring may have missed.
- **The teardown.** It poisons no durable child whose word was rung. Its futex wait is woken, since
  the wait ends on that word (#1937). Its `join` is left parked: the child it joins was rung too, and
  that child's end re-offers it.
- **The harvest.** It nests each child's children under it, and `jit_cap_run` puts a captured child's
  children on its powerbox, as the oracle's recursive harvest does. A child that rides no artifact
  cannot carry its captured children, so they count as unreached and the freeze is refused.
- **The thaw.** It re-creates a child's children in its nursery before the child itself runs, the
  captured ones re-launched and the completed ones as their outcomes (#2041), so the child's rewound
  `join` finds them. A captured child whose powerbox carries residue the JIT re-creates only for a
  run's root refuses the JIT thaw whole instead of dropping it. That residue is the carve path's:
  nested children and their host state.
- **Its threads.** A durable child's `thread.spawn` vCPUs run as the root's do on a freezable run:
  each reserves a shadow context in the child's window, so a ring unwinds each into its own region. A
  `thread.join` parked when the ring lands returns for re-issue, as an OS thread's does. A root that
  unwinds while its threads run publishes no outcome; its task retires, and the capture is taken
  once the last thread has unwound. It carries the threads' residue (`FrozenVCpu`s, including the
  unjoined ones that finished) and the root's extent beside the image. `jit_cap_run` puts them on the
  child's powerbox where the interpreter's harvest leaves them. A thaw re-spawns them into the
  child's domain, each rewinding from its own extent, before the child's root runs. The JIT numbers a
  child's vCPUs from its root, 0, and the interpreter numbers them run-wide, so the thaw re-parents
  the threads the root spawned.
- **Its fibers (#2031).** A durable child's fiber runtime is armed over its window, as a run's
  root's is, so its fiber switches swap shadow-SPs and its parks record whether their value was
  taken. Its capture flattens the root's parked fibers before the image is taken, as `run_inner`
  does for a run's root, and carries them with the ones its threads flattened and every slot nobody
  flattened (#1684). A thaw seeds them back into its table before its threads and its root.

**The gate is lifted on all three engines (step 4).** A durable parent spawns detached exactly when it
holds freeze authority (#1440) and the module is attested freezable (#1501) — the
authority half inside the one shared admission, `Host::admit_detached_spawn`, which the oracle, the
JIT's budget-take hook and the resumable engine all call. A durable detached child holds that
authority only if its parent hands it down as one of the spawn's named grants (#2018). Nothing mints
it, so a durable tree grows only as deep as each holder lets it. The resumable engine hands its child to its
embedder's driver, so capturing that child is the driver's; the browser's grants neither the authority
nor an attested module, so its durable reactors refuse a detached spawn on the same rule. Pinned by
`temen-interp/src/detached_freeze_tests.rs` (oracle: freeze a live child → harvest → re-launch → the
join delivers the uninterrupted total), `temen-snapshot/tests/detached_roundtrip.rs` (every field
survives, the child's table restores into the child's powerbox, a re-freeze is byte-identical, a
missing grant refuses), `temen/tests/durable_detached_jit.rs` (freeze on the JIT → codec → thaw on the
JIT **and** on the interpreter; freeze on the interpreter → thaw on the JIT; without the doorbell nothing
is captured, without the re-launch the thaw's join traps; a grandchild, a thread or a fiber,
carried in its parent's artifact, every engine freezing and every engine thawing, #2010, #2031; and a
child or a grandchild that completed unjoined, with its value or its trap, #2041), and
`durable_detached_parity.rs` (the
oracle and the resumable engine admit with the authority and refuse without it, alike).

> **Retired (#1867):** this describes the carve path, deleted in #1867 (INVARIANTS #13, 2026-09-29).
> The detached equivalent is `DetachedLaunch`'s module digest, resolved against the restoring host
> (`ModuleUnresolved` otherwise) — "Detached children — live capture and re-launch (v29)" above.

**Separate-module children (v11).** A live child running a *granted separate module* (op 5) survives
too, with the module **host-supplied at restore** (D-scope): its `FrozenNested` record carries only a
32-byte **content digest** of the child module's semantic image (`module_digest`, hashed by the shared
`temen_encode::digest256`, the same function behind the codec's root R5 gate), never the module bytes.
The thaw resolves that digest against the restore host's re-granted modules (`Host::tables_by_digest`)
and runs the *child*'s funcs; a **missing or mismatched** re-grant fails closed — the parent's
re-executed `join` traps rather than mis-run a wrong module in the carve (the per-child R5 identity
gate). The grant handle itself rides too since #1361 — by the same digest (§12.5 above), so the child
record and the parent's handle now name the module by one rule rather than the handle being drained
away and re-granted around the freeze. An **un-attested** grant is still drained
(`drain_non_durable`) before serializing; either way the §12.6 canonical re-freeze sees only durable
handles. Pinned by
`durable_nesting.rs::{freeze_with_live_separate_module_child_thaws_through_the_codec,
thaw_separate_module_child_fails_closed_on_missing_or_mismatched_module}`. This completes depth-1
nesting for **both** module kinds (same- and separate-module) in every child state.

> **Retired (#1867):** this describes the carve path, deleted in #1867 (INVARIANTS #13, 2026-09-29).
> The detached equivalent is the recursive harvest: a captured detached child's own detached children
> ride its own Section 8, bounded by `MAX_DETACHED_DEPTH` ("Detached children — live capture" above).

**Depth-2 (deeper nesting, interp + in-memory).** The subtree freeze now composes to a
`parent→child→grandchild` chain. `FrozenNested` gains a `parent_task` (the task id of the vCPU that
instantiated the child; a root's direct child carries `0`, a grandchild carries its parent-child's
task) — the exact shape by which `thread.spawn`'s `FrozenVCpu::parent_task` already records nested
spawns. Because a §14 child's capability host is **private** (its own attenuated powerbox), a shared
**freeze-residue sink** (`VCpu::freeze_sink`, the root host) is threaded down the subtree at
`instantiate`, so a grandchild's residue coalesces where a thaw reads it instead of being orphaned in
the child's host — the analog of `thread.spawn`'s *shared* host. A mid-freeze `instantiate` also
seeds the child's carve `UNWINDING` (inheriting the parent's durable phase, exactly like
`thread.spawn`'s `child.dstate`), so a child born while its parent unwinds runs its own
`instantiate`/`join` under `UNWINDING` and records *its* live grandchild before draining — the
recursion that makes depth composable. Thaw mirrors the `FrozenVCpu` two-phase re-attach: group the
residue by `parent_task`, re-create parents before children, and rebuild each parent's join table so a
grandchild's reloaded handle resolves in its *parent-child's* table, not the root's (a record's
`carve_off` is parent-relative, so a grandchild's absolute offset into the root image is composed down
the chain). The freeze refusal drops the old `v.nested_child` blocker but keeps every other
fail-closed case. Pinned by `durable_nesting.rs::freeze_with_live_depth2_grandchild_thaws_and_completes`
(a same-module 3-level module: root → child → `0..100=4950` grandchild loop; the armed freeze records
**two** residue records with the right `parent_task` tags; the thaw rewinds both levels and both joins
deliver 4950 up to the root). **Codec (v12).** The subtree now survives the on-disk `temen-snapshot`
artifact, not just the in-memory arc: each `FrozenNested` wire record carries its `parent_task`
(a `uleb` right after `slot`), so the format represents nesting to **arbitrary depth**, and `restore`
re-seeds the residue byte-for-byte — the grandchild's non-zero tag round-trips, not just the live
hand-off. Two subtleties the bump forced: (1) canonical order is `(parent_task, slot)`, **not** `slot`
alone — `slot` is only unique *within* a parent's namespace, so the root's first child and that child's
first grandchild are *both* `slot 0`; the parent tag is the primary key (matching the interp thaw's own
sort), and for a depth-1 artifact (all `parent_task == 0`) this reduces to the old ascending-slot order.
(2) `FORMAT_VERSION` bumps 11→12: the extra `parent_task` `uleb` changes even a depth-1 record's bytes
(the field is `0` there but still emitted), so a v11 nested record mis-parses — a real format revision,
which also retires the v11 `FreezeError::NestedTooDeep` freeze-time refusal. Pinned by
`durable_nesting.rs::{freeze_with_live_depth2_grandchild_thaws_and_completes` (in-memory),
`depth2_nested_artifact_serializes_restores_and_thaws_through_the_codec}` (freeze→serialize→restore→thaw
through the real artifact, plus the §12.6 canonical re-freeze byte-identity). Next: JIT parity for the
whole nesting subsystem (depth-1 and depth-2).

**Task identity across a thaw (#1687, v30).** A `parent_task` names a task by its id in the *frozen*
run, and the thaw hands out its own. The thaw used to assume the two agree, so that a nested child
numbered by its rank among the records got its frozen id back. They differ whenever a spawn order
is not the sorted order: a joined or completed sibling that consumed an id, spawns interleaved across
levels, or an id assigned by an earlier thaw. The grandchild then re-attached to a stranger or to nobody.
Each `FrozenNested` now carries the child's own frozen `task` (a `uleb` after `parent_task`). The
interpreter's thaw enters every task it re-creates (spawned vCPU, nested child, the domain's root)
into one `freeze id → thaw id` map and resolves every `parent_task` through it. A parent the thaw did
not re-create resolves to nothing, so its child is not re-created and the parent's rewound join fails
closed. A re-created task keeps its frozen id when that id is still free, so the canonical re-freeze
stays byte-identical. The JIT's re-attach runs each child as its recorded `task` instead of replaying
a counter. Pinned by `durable_nesting.rs::a_grandchild_reattaches_to_its_recorded_parent_when_a_joined_sibling_shifted_the_ids`
(interpreter and JIT thaw of one artifact).

> **Retired (#1867):** this JIT-parity arc (through "Completed children need no separate residue",
> including the carve-masking security hinge) describes the carve path, deleted in #1867 (INVARIANTS
> #13, 2026-09-29). The detached equivalent is "The JIT captures them too" above: a `DurableCell` per
> child, rung by a store of `UNWINDING` into the child's own freeze word.

**JIT parity (design; the interpreter is the oracle).** All of the above — depth-1, depth-2, and the
codec — is **interpreter-only**. The JIT's durable `instantiate`/`coro_spawn` **fail closed**
(`temen-jit/instantiator_rt.rs`: `if rt.durable { -EINVAL }`; the nursery's `durable` flag is set at the
common bottom of every run entry, `set_durable`), and `FrozenNested` has no JIT analog. Parity re-walks
the interpreter's own arc, each slice **differential** against it — a byte-identical durable reserve is
the all-or-nothing oracle (D-notes, §18):
1. **Run (LANDED, same-module).** Admit a durable **same-module** child: its funcs are the parent's
   own (already-instrumented) funcs, so no separate transform is needed. A *runnable* same-module child
   on the JIT is a pure-compute (non-may-suspend) func — no poll sites, so it runs atomically to
   completion in its carve with no durable control-word setup (a would-be *instrumented* child hits a
   `call.cap` against its empty powerbox → `CapFault`, never reaching an unwind, so it is unreachable
   here, not unsound). Only the `instantiate` guard changed: `durable && mod_mem.is_some()` still fails
   closed (separate-module), everything else runs. The carve-seeding + child powerbox arrive with the
   freeze slice, where an instrumented child actually reads them (see **Freeze model** below). Next is
   the freeze path, gated on the **child powerbox** (below); **separate-module** run (the
   host-supplied-module path, as the interp got in v11) is an independent follow-up.
2. **Freeze.** When the parent unwinds, the child runs under `UNWINDING` too (subtree STW — the JIT
   analog of the interp's mid-freeze `instantiate` seeding the child's carve `UNWINDING`) and flattens
   into its carve; the JIT **exports a `FrozenNested`** residue (slot, carve geometry, entry,
   `parent_task`, `completed_result`) with the same byte layout the interpreter emits — the oracle.
3. **Thaw.** Re-attach the child from its carve under the JIT's re-entrant nested detect-and-kill
   guard, `REWINDING` from the carve's own shadow-SP word, grouped by `parent_task` (parents before
   children), exactly as the interp thaw.
4. **Depth-2+.** Thread the shared freeze-residue sink (the root nursery) down the subtree so a
   grandchild's residue coalesces at the root — the JIT analog of `VCpu::freeze_sink`.

**Security hinge.** A nested durable child's confinement is still the masking lowering (§4): every
access masked to its carve `[base+off, base+off+child_size)`, and the child's durable reserve (control
words + shadow stack) lives *inside* that carve, so the same mask confines it — no escape surface
beyond flat-durable + non-durable nesting, both already masked. Fuzz the child-carve masking as its own
unit. Slice 1 (same-module run) is pinned by `durable_nesting_jit.rs`: a durable same-module
`instantiate`+`join` returns the nested child's total (4950) on **both** backends — the JIT now runs
the durable child instead of failing closed. The freeze slice upgrades this to a byte-identical durable
reserve differential.

**Freeze model (design; the slice-2 crux).** The open worry was the model mismatch: the JIT runs a
child **synchronously** inside `instantiate` (blocking the parent to completion), while the interpreter
runs children as **concurrent peer vCPUs** — so *is there a "live child" to freeze at all?* Resolved:
the durable **unwind is a normal return, not a preemption**. When a freeze flips the child's phase to
`UNWINDING`, the child's next instrumented back-edge poll spills its continuation into its carve's
shadow stack and **returns a placeholder up its own call stack** — exactly as a top-level JIT durable
run does today (`durable_backedge_jit`: a freeze returns a placeholder and the window holds the
continuation). So the child unwinds *within* `compile_child_and_run` and returns; the synchronous model
expresses subtree freeze directly (child unwinds first, then the parent), with no concurrent scheduler
needed.

**Refinement (from the freeze-export investigation): only an *instrumented* child is JIT-freezable, and
the child shape must be chosen to match the interpreter.** The interpreter freezes a depth-1 *pure-
compute* child (e.g. `PARENT_SELF_LOOP`'s func 1, a loop with no `call.cap` → not may-suspend → **no
poll sites**) by *never scheduling it*: the parent, already `UNWINDING`, executes `instantiate` (which
only enqueues the child) then spills at its trailing poll before the child's vCPU ever runs; the child
rides as `FrozenNested { completed_result: None }` and is re-run from entry on thaw (interp map,
`temen-interp` lines ~6243/6278/3844). The **JIT cannot reproduce that**: it runs the child *synchronously
inside* `instantiate`, and a non-instrumented child has nothing to unwind at — it runs to completion
where the interpreter froze it at entry, so the two diverge. JIT freeze-export therefore targets an
**instrumented** child that unwinds at a poll *both* backends hit identically — a loop that is
may-suspend (so its header gets Phase-4 loop-header polls) and, born `UNWINDING`, spills at its **first
loop-header poll** with the loop not yet entered (continuation = loop start, `completed_result: None`).
The differential test must verify the interpreter schedules+runs such an instrumented child to that same
first poll (not freeze-at-entry); if the freeze points can't be made to coincide byte-for-byte, the pin
falls back to a freeze→thaw→result round-trip rather than a byte-identical carve. Concretely:

- **Detect unwound-vs-completed.** After the child run, `instantiate` reads the child carve's state
  word: `NORMAL` ⇒ completed (stash the result for `join`, as slice 1 does); `UNWINDING` ⇒ a **live
  residue** — the carve holds the unwound continuation, so `instantiate` **exports a `FrozenNested`**
  (slot, carve geometry, entry, `parent_task`) and signals "unwound" so the parent's own next poll
  unwinds too — the subtree STW propagates up the synchronous call chain. `instantiate`'s current
  `(result, trap)` contract gains this third arm.
- **Powerbox prerequisite.** A child that can be *live* (mid-computation) is instrumented ⇒ it reached
  a `call.cap` ⇒ it needs a non-empty powerbox (today it gets `empty_cap_thunk` — inert, `CapFault`).
  Mint an **attenuated child powerbox**: its own `Instantiator` (over its carve, so it can nest
  grandchildren) + `AddressSpace`, wired exactly as the coroutine child's `coro_cap_thunk`/`CoroShared`
  already routes a child's single `Yielder` cap — a `cap_thunk` + boxed ctx that routes the child's
  `call.cap`s to a nested nursery. There is a proven in-tree pattern; this is the one real new
  mechanism the freeze slice needs.
- **Carve seeding.** Seed the child carve's ctx-0 control words to the parent's durable phase before
  the run (the `temen-interp` layout from the slice-1 map: state word `@0`, ctx-0 thaw word `@72`, ctx-0
  shadow-SP word `@64` = `shadow_frame_base(0)` = 80). Under a freeze the seeded phase is `UNWINDING`,
  so the child unwinds at its first poll — the JIT analog of the interp's mid-freeze `instantiate`
  seeding the child's carve `UNWINDING`.
- **Thaw.** Re-attach from the carve under the JIT's re-entrant nested guard, `REWINDING` from the
  carve's shadow-SP, grouped by `parent_task` — the `FrozenNested` decode + the interp thaw's two-phase
  re-attach, on the JIT.

**Staged impl (each differential vs. the interpreter):** (1) **child powerbox — LANDED
(Instantiator).** A durable JIT child now gets a one-capability powerbox — an `Instantiator` over its
**own** window (`child_instantiator_thunk`, ctx = the boxed window size) baked as its `InstEnv` (a
child `Nursery` over its funcs), plus the ctx-0 carve control-word seeding it needs as an instrumented
guest. `compile_child` gained the `InstEnv` param (was hard-`null`); `compile_child_and_run` builds the
boxed nursery + seeds. Pinned by `durable_nesting_jit.rs::jit_durable_depth2_grandchild_matches_interp`
(a same-module root→child→grandchild chain returns 4950 on both backends in `NORMAL`). `AddressSpace`
and separate-module children are follow-ups. (2) **freeze export — LANDED.** A freeze-from-start
(window `UNWINDING`) now captures a live §14 child on the JIT: `compile_child_and_run` seeds the
child's carve with the **parent's** phase (read from the parent window's ctx-0 state word) so an
instrumented child is born unwinding; after the run it reads the carve's state word
(`window_is_unwinding`) and reports "unwound"; `instantiate` records a `temen_jit::FrozenNested`
(parent_task, slot, carve geometry, entry) into the run's `Nursery`; the top-level run drains it into
`frozen_nested_out`, returned by a new `_durable_nested` entry (a separate entry, so the many `_durable`
callers are untouched). Pinned by `durable_nesting_jit.rs::jit_freeze_captures_live_nested_child_matching_interp`.
**Model-divergence finding (empirical):** the two backends freeze a *different child body* to produce a
live residue — the interpreter freezes a **pure-compute** child by never scheduling it (frozen at
entry), while the synchronous JIT runs the child inline in `instantiate`, so it needs an **instrumented**
child that unwinds mid-run (a pure child runs to completion). But because both use the identical
`instantiate` call, the `FrozenNested` **record** (the re-attach geometry a thaw consumes) is byte-for-byte
identical — so the differential is on the *record*, not the frozen continuation. A byte-identical
*carve* would require the freeze points to coincide; that (and the true correctness proof) is the
**freeze→thaw→result round-trip** — the thaw slice below. (3) **thaw — LANDED (round-trip closed).**
`compile_child_and_run` gains a thaw mode: it prepares the child's restored carve to **rewind** as
`temen-durable::begin_thaw` does (global state `NORMAL`, ctx-0 thaw word `REWINDING`, SP word + shadow
stack **preserved** — the frozen continuation the rewind replays). Before the parent re-enters, a new
`run_inner` hook (mirroring the multi-vCPU `thaw_reattach_and_run`) re-runs each `frozen_nested_seed`
child over its carve in thaw mode and publishes the result at its join slot (`Nursery::seed_child_result`);
the parent then rewinds, reloads its `instantiate` handle, and its re-executed `join` resolves to the
child's total. The seed rides a new `frozen_nested_seed` input on the `_durable_nested` entry. Pinned by
`durable_nesting_jit.rs::jit_nested_freeze_thaw_round_trips` — freeze→thaw of a §14 child delivers the
uninterrupted 4950 (**freeze→thaw ≡ uninterrupted**, the correctness proof the freeze-export record
differential deferred). (4) **depth-2 freeze — LANDED (shared sink).** A freeze catching a live child
*and* grandchild now coalesces **both** `FrozenNested` records at the **root**. The `Nursery` gains a
`my_task` id (root = 0), a **shared** subtree residue sink (`Arc<Mutex<Vec<FrozenNested>>>`), and a
**shared** task counter (`Arc<AtomicUsize>`), all threaded down at each `instantiate` — so a grandchild
recorded by its parent-child's nursery pushes to the *root's* sink (the JIT analog of the interpreter's
`VCpu::freeze_sink`), and `instantiate` stamps the recorded child's `parent_task` with the recording
nursery's `my_task` (0 for the root's direct child, the child's id for a grandchild). Pinned by
`durable_nesting_jit.rs::jit_depth2_freeze_coalesces_grandchild_at_root` (freeze-from-start of a 3-level
module where both nested levels are instrumented → two records at the root, `parent_task` 0 and 1).
**Depth-2 thaw — LANDED (round-trip closed).** `compile_child_and_run`'s thaw path, after building the
child's window + nursery and **before** the child runs, recursively re-attaches **its own** grandchildren
(residue tagged `parent_task == my_task`) over the *child's* window and publishes each result at its
slot in the child's nursery — so the rewinding child's re-executed `join(grandchild)` resolves without
re-running it (parents-before-children, one level down; the grandchild's `carve_off` is child-window-
relative, so it re-runs over the child's base). The top-level hook re-attaches only the root's direct
children (`parent_task == 0`); a **shared** counter assigns task ids in DFS re-attach order, reproducing
the freeze-time ids so each grandchild's `parent_task` resolves to its re-attached parent-child. Pinned
by `durable_nesting_jit.rs::jit_depth2_freeze_thaw_round_trips` — a 3-level module's freeze→thaw delivers
the uninterrupted 4950 (**depth-2 freeze→thaw ≡ uninterrupted**). This completes same-module §14
freeze/thaw parity on the JIT to depth-2. Powerbox (1) was the gating prerequisite; the synchronous
model needed no redesign.

**Completed children need no separate residue on the JIT.** The interp records a `completed_result` for
a completed-but-unjoined §14 child (delivers its `thread.join` result on thaw *without* re-running, so a
*side-effecting* child's effects aren't doubled). The JIT needs no analog: a nested child there has an
**empty/`Instantiator`-only powerbox** (no host caps), so its only effects are **idempotent window
writes**, and — because a pure-compute child born `UNWINDING` runs to completion but leaves its carve's
seeded `UNWINDING` state word untouched — the freeze already **records it** (via `window_is_unwinding`)
and thaw simply **re-runs** it to the same result. Record-and-re-run subsumes the completed case; pinned
by `jit_pure_child_freeze_thaw_round_trips`. **Separate-module** children (the durable path's guard still
fails closed on `mod_mem = Some`; needs the module resolver wired onto `_durable_nested` + a per-child
module digest for a host-supplied re-grant at thaw) are the remaining §14 gap.

*(The §14 surface itself has since grown — PROCESS.md's S-slices. The grant-carrying instantiate
forms (S2 `instantiate_granted` / `instantiate_named`, Stage-1 `instantiate_module_named`) **failed
closed (`-EINVAL`) under a durable JIT run** — a granted child's separate powerbox host had no freeze
story, the same exclusion as the separate-module child. All three are retired (#1867, #2065); they trap
`CapFault` on every run. And
`self.attest` (S6) stamps a nested child `freeze_exposed = durable`, adding one follow-up here: a
durable freeze/thaw must capture + restore the child's `Attestation` — the thaw re-attach currently
defaults it (PROCESS.md O14).)*

**Ruling (R4, 2026-10-01, #1679): a region is captured with its sharing group.** Cross-tree
sharing (`SharedRegion`, `DESIGN.md` §13) is resolved by co-snapshot, not by forbidding sharing
and not by journaling the shared edge:

- **A region is part of a cut when every domain that holds or maps it is inside the cut.** Its
  bytes are captured once, keyed by the region; each member's window image names it with `Backed`
  page entries instead of carrying the bytes; and the restore re-creates it and re-aliases it into
  every member before any member runs. A region created and shared inside one frozen tree, or one
  debugged run, is then just more state to capture.
- **A cut that would split a group declines**, as a freeze of any region-holding domain does
  today: a holder outside the cut, or a backing with writers outside the VM (a host file aliased by
  the mmap bridge), keeps writing after the capture. The refusal moves from "holds a region" to
  "holds a region the cut cannot close over".
- **The same capture serves every snapshot** (INVARIANTS #13): the §12 artifact, the debugger's
  checkpoint ladder and the undo journal read one definition of a region's state.
- **Not chosen.** Forbidding a durable domain to share outside its subtree refuses sharing up front
  that B refuses only when a cut would split it. Journaling the shared edge, which would let one
  sharer be frozen while its peers run, is a distributed-snapshot protocol plus a write barrier on
  every shared access; nothing needs it yet. Revisit if freezing part of a sharing group becomes a
  requirement; a host-file region's freeze behaviour can then be declared at grant (#1902).

---

## 5. STW & the non-instrumented residue

Two states can't be translated and are **drained**, not decoded:

- **Fault-suspended fiber** (parked at an arbitrary PC, demand-paged coroutine):
  supply the page, let it run to the next poll site, then it unwinds.
- **vCPU inside a host `call.cap`:** let the call return, then unwind.

So freeze = cooperative STW: request unwind, wait for quiescence-at-safepoints (the
Go/JVM shape). The drain protocol is **host-side and identical on both backends** — no
codegen, no native-stack decode. Snapshot latency is bounded by the longest host call
**plus the longest poll-free code path** (until back-edge polls land in phase 4 — see
R6); needs a cancellation story for `Blocking.work` before latency guarantees are
tight.

---

## 6. Performance

**Non-durable modules: zero, structurally.** The pass runs only on request; an
uninstrumented module's bytes, verification, and codegen are byte-identical to today.
No always-on safepoint infra, no global regalloc constraint, no metadata sections.

**Durable modules:**

| Cost | When | Estimate |
| --- | --- | --- |
| Poll (load+cmp+branch on state word) | after may-suspend calls; (later) back-edges | epoch-interruption shape; low single-digit %, worst case 10–30% call/loop-dense |
| Code size | cold-path dispatch + spill/reload blocks | +50–100% in instrumented functions (icache, not host binary) |
| Spill/reload | only on actual unwind | snapshot frequency, not exec frequency |

**Key mitigation — may-suspend analysis:** only calls that transitively reach a
`call.cap` (conservatively: any indirect call) get polls; only functions on such paths
get instrumented. *(Phase-1 status: only **directly** `call.cap`-bearing functions are
instrumented — the transitive analysis arrives with call-chain propagation.)*

**Cost unit is the state-word load, not the branch.** In `NORMAL` state the poll
branch is perfectly predicted; the real cost is the `i32.load` of the state word. That
word lives **in the guest window** (a masked load each poll) deliberately — so the
window snapshot captures it for free (§12.0). A register/host-side state word would be
faster but needs separate capture: that's the main perf lever if `NORMAL`-state
overhead ever shows up on `temen-bench`. **Non-durable modules pay none of this** — the
pass is opt-in and no runtime/TCB crate depends on `temen-durable`.

**Measured (interpreter, back-edge polls).** `cargo run --release --example
durable_overhead -p temen-durable` times a transformed loop vs the same loop
un-transformed (steady-state, large/small-`n` subtraction), plus freeze/thaw. On the
**tree-walking interpreter** the always-on back-edge poll costs **~+25–28 ns/iter**,
which is **+50% on a realistic arithmetic-body loop and ~+75% on a minimal-body loop** —
*higher* than the table's "10–30%" estimate, because (a) it's the worst case (a loop-only
back-edge poll, not a call-gated safepoint) and (b) the interpreter's baseline per-op is
already cheap, so a masked window load is a large *relative* add. (On the JIT, where the
baseline op is ~1 ns and the poll lowers to a register-friendly epoch check, the relative
tax should be smaller — that path is not yet measured here.) Freeze/thaw are dominated by
loop execution: freeze runs to the checkpoint with the countdown armed (heavier than the
inert poll) then unwinds + spills; **thaw rewinds the loop header to the checkpoint**, so
thaw cost grows with freeze depth — i.e. **checkpoint at shallow safepoints / loop
boundaries, not deep inside long-running loops.** The serialized image is the full
reserved window (here 256 KiB); the live loop-carried spill is a small prefix.

**Caveat on "pure compute untouched":** the conservative rule treats *any indirect
call* as may-suspend, and `call.dyn` is the normal lowering for C function
pointers / vtables. So "untouched" holds for **direct-call** compute (sha256/perlin/
xxhash shapes); function-pointer-heavy C still gets instrumented. The 10–30% worst
case may be more common than "compute is free" implies. *Validate by running the pass
over `temen-bench` + demos — the harness makes this ~a day.*

---

## 7. Backend equivalence

Both backends run the **same instrumented IR**; the suspended representation is
IR-level, so the artifact references no native address, recompiled code, or register
layout. Consequences: snapshots are **backend-portable** (freeze under JIT, thaw under
interp), and the existing generative fuzzer **proves** it via one new property:

> for any valid module and any snapshot point:
> run-to-snapshot → serialize → restore → run-to-end  ≡  uninterrupted run

checked on interp, on JIT, and cross-backend (extends `crates/temen/tests/jit_diff.rs`
and `fuzz/fuzz_targets/diff.rs`). Equivalence is continuously tested, not asserted.
The §5 residue is drained identically on both backends, so no backend ever decodes a
native stack.

**Landed — the equivalence surface is now wider than the original two backends.** The
**bytecode engine** runs the same instrumented IR through its own durable-capture entry,
including the fiber freeze driver + thaw seeding, checked **byte-for-byte** against the
tree-walker oracle and the §12 codec (`crates/temen/tests/bytecode_durable.rs`,
`bytecode_durable_fibers.rs`, `bytecode_durable_fibers_freeze.rs`). And the engine's **wasm
port** proves the same single-fiber freeze/thaw *in wasm*: a NORMAL run, an UNWINDING freeze
to a 128 KiB snapshot byte-identical to native, and a REWINDING thaw fed that snapshot back —
via the browser differential corpus and the self-contained `run_durable` probe
(`browser/src/lib.rs`; BROWSER.md — wasm64 `run_durable() == 2001` under Wasmtime). So a
frozen artifact is portable across four execution venues of the same IR.

---

## 8. Alternatives considered

| Path | Capture | Restore | Complexity lands in |
| --- | --- | --- | --- |
| **Freeze/thaw transform (chosen)** | guest unwinds itself | guest rewinds itself | verified IR, both backends, oracle-checked |
| Annotate existing stacks (B-lite) | FP-walk + call-site maps | native re-entry stubs (≈ asyncify, in JIT) | per-arch unsafe, outside oracle |
| CRIU-lite (pin code arena + stacks) | memcpy | memcpy | host-heap pointer aliasing; same-binary only — not durable in any useful sense |

**Correction to the original draft:** an earlier version of this argument said
host-side capture "re-opens the unsafe class D56 evicted." That is inaccurate. **D56**
removed a *built-in M:N green-thread executor*, whose highest-risk unsafe was *fiber
migration across OS threads in the runtime TCB* — not a per-arch stack-unwind unsafe
class. Moreover **D57 deliberately re-adopted** migratable-fiber unsafe ("with eyes
open") as a primitive. So host-side capture is rejected on its *own* merits —
**per-arch unsafe, outside the differential oracle** — not because D56 forbade it.

Why the transform is *small here specifically*: Binaryen's asyncify is hairy because
of wasm's structured control flow + locals model + interprocedural liveness. This IR
is a flat CFG of block-local SSA with explicit block params, so resume-point liveness
is free, splitting is mechanical, and dispatch reuses `br_table`. The pass is the only
transform-specific work; everything else in §9 is needed by *any* snapshot design.

---

## 9. Implementation plan & status

New non-TCB crate (tooling tier, like `temen-text`) for the pass; thin plumbing
elsewhere. Net ~1.5–3k lines.

- **TCB impact:** the **pass itself is +0 TCB** (tooling tier; an embedder running
  pre-instrumented modules links none of it). **But phase 2 adds a small escape-TCB
  surface** — page+prot *restore* lives in `temen-mem`, which is escape-TCB. Honest
  accounting: +0 TCB for the codec, +small escape-TCB for the restore path (covered
  by the oracle).

**Sizing:** ~4–8 weeks to a v1 (call.cap-boundary snapshots, MVP-powerbox handles,
restore-on-either-backend). Variance concentrates almost entirely in **phase 3**
(concurrency/quiesce vs. the D57 migratable-fiber ownership protocol) and in fuzz
findings; the transform itself is the *most* predictable piece. Phase 1's
predictability should not be read as overall low risk.

**Before phase 1:** write the one-page snapshot-format + handle-durability spec so the
fuzz property has a stable target. The format **must** include the instrumented-module
hash (see §1 / R5). Scope v1 handle durability to re-grantable handles only.

### Phase tracker

Legend: `[ ]` not started · `[~]` in progress · `[x]` done

- **[x] Phase 0 — Spec.** Snapshot-format + handle-durability spec **complete in
  §12** (D-scope/D-hash/D-region resolved). Format carries instrumented-module
  digest; v1 = re-grantable handles only.
- **[~] Phase 1 — Transform + interp round-trip. Go/no-go: PASSED.** The
  freeze→serialize→restore→thaw round-trip works on the real interpreter
  (`crates/temen-durable`, `tests/roundtrip.rs`): an in-window shadow stack + state
  word + `br_table` rewind reconstructs a frozen single-vCPU domain bytewise, and the
  thawed run reloads the saved `call.cap` result rather than re-issuing it.
  - **Landed:** the `temen-durable` tooling-tier crate (+0 TCB, depends only on
    `temen-ir`); the IR→IR transform — now covering **arbitrary single-/multi-block CFGs**
    (branches, loops, joins) with **any number of resume points** across **call chains**
    (leaf `call.cap` reload vs. propagated `Call` re-issue, R8); the §12.7 frame layout;
    round-trip + inert-instrumentation + verifier tests (`tests/roundtrip.rs`,
    `chain.rs`, `multipoint.rs`, `multiblock.rs`), plus the interp (`durable_fuzz`) and
    cross-backend interp-vs-JIT (`durable_jit`) generative properties over a generator
    that emits multi-frame, multi-point, multi-block modules.
  - **Phase-1 transform complete.** The structural extensions (call-chain propagation,
    multiple resume points, multi-block CFGs) plus the **minimal live-set** spill
    (block-local liveness; ~28–40% smaller instrumented IR and up to ~57% less JIT
    compile time on spill-heavy guests, `tests/durable_bench.rs`) are **done**. Out of
    scope and rejected/ignored: `call.dyn` (and indirect tail calls) to may-suspend
    targets; direct tail calls into may-suspend callees; guest linear-memory use (R9).
  - **Hazards introduced by the as-built transform: R8–R11 (§11).** R9 is **placement,
    not isolation**: the module-**declared** shadow arena, control words included
    (`Memory::shadow`, #1503 / INVARIANTS.md #16, #2518), is budget-accounted bytes of the domain's own
    window (guest memory around them, wasm `__heap_base`-style: a toolchain points the arena at a
    BSS array). Memory-using guests work via `transform_module_assume_confined`
    on a cooperating-toolchain contract; corruption is self-contained and fails safe.
    Hard isolation against adversarial guests (guard-paged §12.7) is optional
    defense-in-depth.
  - **Snapshot artifact codec + handle durability landed.** The `temen-interp` handle-table
    durability primitives (§12.5) and the `temen-snapshot` §12 container — header w/ R5
    digest, sparse zero-eliding window image, Section-3 handle table — now give a real
    `freeze → bytes → restore → thaw` on the interpreter (`crates/temen-snapshot`), with the
    §12.6 canonical + identity-gated invariants tested.
- **[x] Phase 2 — JIT parity + real memory snapshot.** Same instrumented IR on JIT (the
  `durable_jit` cross-backend property holds); **artifact codec done**; **per-page protection
  capture + re-establish landed on both backends, both directions** (§12.6 / `durable_prot_capture.rs`).
  The page-protection story is complete; a `Backed` (§13 shared-region) page stays out of scope
  (D-region). *(escape-TCB touch — restore.)*
- **[x] Phase 3 — STW + multi-vCPU + fiber freeze/thaw.** Cooperative quiesce, drain
  residue, freeze/thaw choreography against the D57 migratable-fiber ownership protocol.
  **Highest risk** — concurrency seam (loom-check, like the futex glue). **Design in §12.8**;
  **D-fiber-cont RESOLVED (option A).** **Sub-phase 3.1 (one interp fiber) is complete** —
  per-fiber shadow regions + shadow-SP swap, both thaw arms, the freeze driver, and the
  Section-2 residue codec give an end-to-end single-fiber `freeze → serialize → restore → thaw`
  on the interpreter (§12.8, `temen-durable/tests/fiber.rs` + `temen-snapshot/tests/roundtrip.rs`).
  **3.2–3.4 have since landed too:** multi-vCPU + per-context layout on the interp
  (`temen-durable/tests/multivcpu.rs`), JIT parity for fibers and spawned vCPUs
  (`durable_fibers_jit.rs`, `durable_multivcpu_jit.rs`), and the 3.4 closers — nested spawns +
  child-owned fibers, both backends (§12.8 "Slice 3.4", staging A–D all DONE). (Dispatch table
  is a no-op — §12.4.) The *concurrent* STW continued under Phase 4 Slice A below.
- **[~] Phase 4 — Back-edge polls, handle hardening, CoW clone.** Latency +
  durability quality + cheap clone. Off critical path. **Slice A (async STW) landed:** 4A.1–4A.4
  (back-edge polls, JIT parity, async `request_freeze`, the loom quiesce model) and **4A.5
  per-context shadow-SP → genuinely-concurrent multi-vCPU STW freeze** (`FORMAT_VERSION` 4→5→6;
  the shared shadow-SP word + its lock retired), plus follow-ups **A** (a `thread.join` result
  survives a concurrent freeze), **B.1** (a concurrent child flattens its own fibers), the
  **blocked-in-`thread.join` freeze** (`thread.join` is now a may-suspend re-issue safepoint; a vCPU
  parked in a join unwinds and the thaw re-issues the join), and **B.2** (full nested concurrent
  spawns — a concurrent child can `thread.spawn` a grandchild; the per-OS-thread spawning-task source
  attributes the grandchild's `parent_task` correctly and the thaw rebuilds the nested topology).
  the **blocked-in-`thread.wait`** freeze (futex `atomic.wait` is now a may-suspend re-issue safepoint —
  bounded + fail-closed), and **B.1′** (a concurrent child-fiber caught *mid-resume-chain*, verified
  deterministically), the **`atomic.wait` thaw fail-closed lift** (concurrent-thaw rework: frozen waiters
  re-run as real OS threads), **4A.6** (recycled-context async freeze — sparse-residue payoff, through the
  snapshot codec), and **4A.7** (parked-vCPU / `Blocking.work` latency — a durable vCPU fails closed rather
  than enter a new blocking host call once a freeze has landed, narrowing R6), and **handle hardening**
  (`Host::drain_non_durable` closes the live non-durable handles so a domain that held out-of-line authority
  becomes snapshottable — the actionable form of "freeze refuses unless drained"; §12.5). **Remaining:** the
  rest of the non-STW Phase-4 items — CoW clone, full `Blocking.work`
  offload cancellation (R2), and in-flight `Blocking` residue draining (idle handles drain today).
- **[x] Stage 3 — Single-runtime convergence (`#3187` / `#3191` / `#3236`).** All per-engine
  freeze/thaw drivers (`temen-interp` and `temen-jit`'s `os_thread_rt`/`fiber_rt`/`instantiator_rt`/
  `jit_proc`) are deleted; durable freeze/thaw, shadow-slot management (`Domain::try_alloc_durable_slot`),
  `SharedRegion` consistent-cut co-snapshotting (`#2025`), `TAG_JIT` durability, and `Moment` now
  live on **one** path in `temen-runtime` (`src/durable.rs`, `src/moment.rs`) shared across
  `Engine::Bytecode` and `Engine::Cranelift`, and `temen-snapshot` carries zero dependency on
  `temen-interp`.

---

## 10. Clone

Falls out of the same machinery at a quiescent point: window copy (CoW via
`memfd` + `MAP_PRIVATE` for cheap) + dispatch-table rebuild + handle re-grant. No
extra mechanism beyond snapshot/restore.

---

## 11. Risk register / open questions

| # | Risk / question | Where | Status |
| --- | --- | --- | --- |
| R1 | Phase-3 quiesce vs. D57 migratable-fiber single-owner protocol (a fiber may be mid-migration / owned by another OS thread at safepoint request). The crux of the schedule variance. | §5, §9 | open |
| R2 | `Blocking.work` cancellation needed before snapshot-latency guarantees are tight. | §5 | open |
| R3 | escape-TCB growth from the page+prot **restore** path in `temen-mem`. | §6, §9 | open |
| R4 | `SharedRegion` cross-tree sharing: co-snapshot the sharing group, or regions carry a snapshot protocol? | §4 | **decided 2026-10-01: co-snapshot the group; a cut that would split it declines** (§4 ruling, #1679) |
| R5 | Snapshot-format identity: artifact is coupled to the *instrumented-module* hash, not just backend-independent. Must be pinned in the format. | §1, §9 | open |
| R6 | v1 latency bound includes "longest poll-free path" until back-edge polls (phase 4); a tight direct-call compute loop is un-preemptable in v1. | §5, §6 | open |
| R7 | Breadth of instrumentation: "any indirect call = may-suspend" instruments more ordinary C than "compute is free" suggests. Validate on `temen-bench`. | §6 | open |

**Phase-1 implementation hazards** (introduced by the `temen-durable` transform as built;
the transform *fails closed* — out-of-scope shapes return a `TransformError` rather
than miscompiling, so these are latent/extension hazards, not silent-miscompile bugs):

| # | Risk / question | Where | Status |
| --- | --- | --- | --- |
| R8 | **Call-chain propagation landed; deepest-frame assumption resolved.** The transform now instruments any may-suspend function (transitive `call.cap` closure over the direct-call graph) whose single block suspends on one op: a leaf `call.cap` (reload result + flip `NORMAL`) **or** a propagated `Call` (reload pre-call live set + **re-issue the call**, leaving the state `REWINDING` so the callee rewinds). Real multi-frame stacks; only the innermost leaf flips to `NORMAL`. Covered by `tests/chain.rs` (2-/3-level chains, live-value-across-call) and the generator now emits depth-`1..=4` chains, so the interp (`durable_fuzz`) and cross-backend (`durable_jit`) properties exercise it. **Multiple resume points** and **multi-block CFGs** (branches, loops, joins) now land too — each block is split at its suspend ops, branch targets are remapped, and a global `br_table` dispatch routes the thaw (`tests/multipoint.rs`, `tests/multiblock.rs`; the generator emits multi-frame/multi-point/multi-block modules). **`call.dyn` to a may-suspend target now lands (the fork-critical case — bash dispatches builtins through function-pointer tables).** The target is a runtime table index, so the analysis taints **by signature** (§6): a `call.dyn` of type `T` is may-suspend iff some function of type `T` is — the ceiling of static precision (the natural table maps every function into a slot; there is no element/table section to narrow it, and `Jit.install` can add targets at run time). The site instruments as a `PropagatedIndirect` suspend kind — the indirect twin of a propagated `Call`: spill the live set **including the reloaded table index**, and on thaw **re-issue the `call.dyn`**; because the taint rule instruments *every* function of the signature, the reloaded index can only re-select a `REWINDING`-aware callee, which rewinds in turn. This also **flips R8 from fail-open to sound** — a suspend-only-through-`call.dyn` module was previously accepted and silently under-instrumented; it is now instrumented (or, for indirect **tail** calls where there is no poll to unwind at, rejected fail-closed like direct tail calls). Covered by `tests/indirect.rs` (round-trip, live-across-indirect, mixed direct/indirect chain, tail-call rejection); the generator mixes direct and indirect chain links, so `durable_fuzz` (interp) and `durable_jit` (cross-backend, plus a deterministic `indirect_call_freeze_thaw_cross_backend`) exercise it automatically. The by-signature rule's breadth cost is R7 (a fork, an unwind the runtime may decline, reads only address-taken functions and fronts the rest with a barrier instead — FORK.md §9.5). A re-issued call polls after it returns, as the forward call does: after a thaw the program runs on inside it, and a later freeze landing beneath it must unwind the frame again (`tests/refreeze.rs`; the JIT fork's second unwind found it, #1768). A chain deeper than the reserve holds traps cleanly on freeze (R9 overflow guard), rather than overflowing. | §2, §6, §12.7, `temen-durable` | addressed |
| R9 | **Placement, not an isolation boundary — cheap for MVP.** The shadow arena sits wherever the module **declares** it (`Memory::shadow`, #1503 / INVARIANTS.md #16 — before that a fixed `[0, 1<<16)` slice), and the control words in it, in context 0's region header (#2518 — before that a fixed `[guard, guard+32)`), inside the domain's *own* window and part of the same budget-accounted allotment (the wasm shadow-stack / `__heap_base` convention: a toolchain points the arena at a BSS array — the LLVM on-ramp's `--shadow-arena <contexts>` does exactly this, #1534). Because the window is per-domain and runtime-masked, a guest that writes the reserve corrupts only **its own** durability — never another domain or the host — and it **fails safe**: a forged resume id hits the `br_table` default → `Unreachable`; a wild shadow-SP stays masked in-window; the host validates the artifact (module hash) on restore. **Placement is declared and verified (#1503, INVARIANTS.md #16 — see §12.7):** the arena is `Memory::shadow`, and the verifier rejects any data segment overlapping it. **MVP path:** `transform_module_assume_confined` instruments memory-using guests on the cooperating-toolchain contract that the guest's data/heap stay clear of the control words and its declared arena (`tests/guest_memory.rs` shows guest memory round-tripping). Strict `transform_module` still fails closed (`GuestUsesMemory`) for untrusted modules. **Optional defense-in-depth (not MVP):** hard isolation against an *adversarial* guest — guard-paged per-fiber placement (§12.7) or per-access confinement. The shadow stack now **traps on overflow**: the freeze-path `UNWIND` check refuses a push whose top would cross the running context's own region, so a too-deep call chain fails safe (a clean trap) instead of growing into the next context's shadow frames or guest memory (`tests/overflow.rs`, #1683). See **[DECISION D-shadow-overflow]** below for why this lives in the transform rather than a unified backend recursion ceiling. | §12.7, `temen-durable` | mitigated (placement + fail-safe + overflow trap; hard isolation optional) |
| R10 | **No concurrency protection on the in-window control state** (state word, shadow-SP). Fine at single-vCPU; a hazard once fibers/multi-vCPU arrive (relates to R1, but specifically about the control words racing). *Mitigated for slice 3.2.1:* a freeze/thaw run (state ≠ `NORMAL`) is forced **single-worker**, and the runtime swaps both control words per-vCPU per dispatch — so the words are never touched concurrently. A lock-free parallel STW for the shadow-SP is **planned via per-context SP** (4A.5 — each context keeps its SP in its own region, addressed through a runtime-private per-context register, so the shared word and its lock both disappear; `FORMAT_VERSION` 4→5). The state word stays per-context-swapped (only flipped, not accumulated, so it needs no lock). | §3, §12.7 | mitigated (single-worker STW); 4A.5 = lock-free SP |
| R11 | **Equivalence now fuzzed (Phase-1 scope), both single-backend and cross-backend.** The §7/§12.6 property runs over a generator of **in-scope** durable modules: (a) interpreter-only — *inert in `NORMAL`* (instrumented == un-instrumented) and *round-trip* (freeze→serialize→restore→thaw ≡ uninterrupted, reload-not-reissue) — `crates/temen-durable/tests/durable_fuzz.rs` + libFuzzer `fuzz/fuzz_targets/durable.rs`; (b) cross-backend — interp vs Cranelift JIT agree on the NORMAL result, leave a **byte-identical freeze artifact**, and a JIT thaw of the **interpreter-frozen** artifact under a different host clock reproduces the result — `crates/temen/tests/durable_jit.rs` + libFuzzer `fuzz/fuzz_targets/durable_jit.rs`. Both stable drivers run in CI without nightly. Coverage broadens automatically as the transform generalizes (R8). | §7, §12.6 | addressed (Phase-1 scope) |

**[DECISION D-shadow-overflow — RESOLVED: freeze-path guard in the transform, not a unified backend recursion ceiling.]** The shadow stack mirrors the call stack (one frame per suspended activation), so it can only overflow the reserve if the call stack is very deep. We bound it with a check on the freeze-path `UNWIND` (trap if a push would cross the context's own region) rather than forcing both backends to a common call-depth ceiling. Rationale: shadow overflow is a **tooling-tier** concern (`temen-durable`, +0 TCB), and the guard sits on the **cold** freeze path, so it costs nothing on the per-call hot path; unifying the ceiling would mean an **escape-TCB JIT codegen change** (the JIT has no depth counter today — recursion rides the native stack; the interp caps at `MAX_CALL_DEPTH = 256`) with a permanent per-call cost, to fix an edge case. Consequence: a domain recursed deeper than the reserve holds simply **cannot be frozen** (the freeze traps) — a safe, coherent limitation. Cross-backend recursion *determinism* (interp 256 vs JIT native-stack) remains a separate, latent, un-exercised divergence; unifying the ceiling is the deliberate fix to make **on its own merits** if/when it matters (the overflow guard then becomes a redundant cheap backstop).


---

## 12. v1 snapshot format & handle durability (Phase 0 spec)

> **Status: spec'd (Phase 0 complete).** This is the stable target the §7 fuzz
> property is written against. All three open decisions are **RESOLVED** (D-scope,
> D-hash, D-region), flagged inline.

### 12.0 What is and isn't guest state

The transform (§2) keeps the **state word and the shadow stacks in the window**.
So a quiesced durable domain is described almost entirely by its **window image** —
the shadow stacks, spilled live values, and per-vCPU state words are all guest-
resident bytes. At a safepoint every native stack is empty and every register-
resident value has been spilled to a shadow frame (in-window). What remains
*host-side* and must be captured separately is small:

1. the **set** of vCPUs and fibers and their relationships (not their stacks),
2. the §3c **dispatch table** (`DomainTable`, `call.dyn` slots),
3. the **handle table** (`Host::table` — authority, not the resources it names).

**[DECISION D-scope — RESOLVED: guest + authority only.]** A v1 snapshot does *not*
capture host-side resource state — `Host::stdin`/`stdout`/`stderr` buffers,
`clock_ns`, the offload pool, async rings. Restore re-grants the *authority* (the
handle) and the restoring embedder supplies fresh resources behind it. Rationale:
that state is host-environment, not guest, and capturing it would pull arbitrary host
objects into the artifact.

### 12.1 Container

A sectioned binary, LEB128 varints, same conventions as `temen-encode`. Sections are
TLV (`tag: uleb`, `len: uleb`, body), in strictly ascending tag order, each at most once:
an unknown tag (#915), a repeated one or a reordered pair (#2941) is `Malformed`, since
the version gate already pins the format. **Canonical form is required** — sparse
entries ascending by index, no redundant entries, fixed varint widths — so "re-serialize
after restore at the same point is byte-identical" is a plain `==`, which is what the
fuzz property needs.

### 12.2 Section 0 — Header

| Field | Type | Notes |
| --- | --- | --- |
| header | TEMEN wire header (`WIRE.md`), `kind` = snapshot | unified container |
| format version | u16 | bump on incompatible change |
| instrumented-module digest | 32 bytes | digest of the `temen-encode` bytes of the **instrumented** module (R5). Restore refuses on mismatch — this is the durability boundary from §1. |
| window geometry | `reserved_log2: u8`, `mapped: u64` | the mask domain and the **committed extent** (`mapped`, the window-image length). v18 (#1154): `mapped` may exceed `1 << Module::memory.size_log2` — a `vm_map`-grown extent — with the chain `1 << size_log2 ≤ mapped ≤ 1 << reserved_log2` (`mapped` page-aligned); the grown pages ride §12.3 as `Rw` above the declared window. A flat window keeps `mapped == 1 << reserved_log2 == 1 << size_log2`. |
| host page size at capture | u32 | page granularity of §12.3 |
| vCPU count, fiber count | uleb, uleb | sizes §12.4 |

**[DECISION D-hash — RESOLVED: non-cryptographic 256-bit hash, +0 deps.]** Identity =
the encoded instrumented-module bytes; the header stores a 256-bit non-cryptographic
digest of them. This guards *accidental* restore-into-wrong-module mismatch, not an
adversary (a guest can't forge its way past confinement here — §3), so no crypto-hash
dependency is added to the toolchain crate. The digest function is a snapshot-format
detail; pin the exact one in the implementing crate.

### 12.3 Section 1 — Window image (sparse)

Captured at the quiescent point. Sparse over the pages the window **holds**, with zero-page
elision. The header's `mapped` is the image's **head**: the declared window, which is what every
engine's capture reads whole, or the whole image a dense caller hands in (`freeze_with_prots`, a
flat window's buffer). Per entry, in ascending page order:

- `page_index: uleb` (window offset ÷ page)
- `prot: u8` — `Rw=0, Ro=1, Unmapped=2, Backed=3` (mirrors `CapturedProt`, `temen-interp`), with
  `0x80` set when the page's bytes follow (v46)
- with `0x80`: the page's bytes — stored for each page that has contents of its own that are not
  all zero, whatever its protection: an `Unmapped` page protected to nothing keeps its contents
  (#1909), which a guest that protects it readable again reads
- if `prot = Backed` (#2025, v39): `region: uleb` (the region's number in Section 11), `off: uleb`
  (page-aligned byte offset into it), `writable: u8`. No bytes: the page's contents are the
  region's, which Section 11 carries once however many pages alias it.

In the head an unlisted page is a zero `Rw` one. Past it (v46, #2427) each page the window holds
is listed, however far apart, and an unlisted page is one it does not hold. So the capture, the
artifact and the thaw grow with what the guest holds and its budget pays for, never with the span
its highest page names: a guest that maps one page at the top of its reservation costs a freeze one
page, and the thawed window's growth (`PageMap::grown_bytes`) is the page its freeze kept charged.
One window has one encoding: a restore refuses pages out of order or past the reservation, stored
bytes that are all zero, and a listed zero `Rw` head page.

The in-window shadow stacks + state words ride along in this image for free (§12.0).

**[DECISION D-region — RESOLVED: co-snapshot when the group is inside the cut (R4 ruling, §4,
#1679; landed #2025, v39).]** §13 `SharedRegion`-aliased pages name a host backing that may be
shared across the nesting tree. A region rides when every holder of it (handles and mapped pages)
is inside the cut — the root and every captured detached descendant, whose holders are counted
together: the **depth-0** artifact's **Section 11** carries each such region's bytes once
(`count: uleb`, then per region `len: uleb` + bytes, numbered by first appearance: the root's ids
ascending, then each detached child's in `(parent_task, slot)` order, parents first), and every
artifact of the cut names it by that number — its handles as `SharedRegion { region }`, its pages as
`Backed` entries. A detached child's artifact carries no Section 11. The thaw rebuilds each region
once with a fresh backing; each domain adopts the regions it names in number order (so a thawed tree
re-freezes to the same numbers) and maps its `Backed` runs onto them, so a region a parent shares
with its detached child stays shared. A region with a holder outside the cut (including a nested
child, for now) refuses `FreezeError::RegionNotCaptured(HolderOutsideCut)`; a backing that
something outside the VM can write (`SharedBacking::outside_writers`, e.g. a host file) refuses
`OutsideWriters`. The native JIT carries them as the interpreter does: its window page map
(`temen_ir::PageState`) names the region and offset each aliased page maps, so its capture and its
artifact are the interpreter's; a JIT thaw starts the window private and, once the window exists
and before the guest runs, re-aliases each `Backed` run onto the rebuilt region through the same
`SharedRegion.map` path as the spawn's pre-map (`Host::apply_premap`), on a root's window and on a
re-launched child's. A JIT thaw needs an OS-backed region factory (`temen_run::new_shared_region`),
as a live JIT run does to map a region at all. A bytecode reactor's save-state (#2051) carries them
the same way: its window is still live at the frame boundary it freezes on, but an interpreter window
holds only a `Weak` of each region it maps (the host is the one owner), so the holder rule counts it
as it counts a finished run's; `Reactor::restore_window` re-aliases the thawed layout's `Backed`
runs through the host. A reactor *moment* still refuses an aliased window: it carries no region
bytes, so a rewind would show the region as it is at the restore, not as it was. A **debugger
checkpoint** carries them (#2026, `Moment::checkpoint`): the root host's regions, by the same holder
rule over that host alone (`capture_cut_regions`; a child domain's regions are not carried, so a
region a child holds or maps keeps the run on replay-from-0), each backing's bytes paged and shared
across rungs like the window image, plus which backing each region id names and the live region
handles' slots and generations. The seek's fresh host rebuilds them under the same ids and handles
before the window re-aliases its `Backed` pages. The **undo journal** needs no region capture: a
write through an alias is journaled on the region's bytes, in turn order across tasks. It declines
across a region mint or a moved alias (the root's region count, and its window's page-map version
once it has aliased a region), and while a child holds a region.

*Optimization (not v1):* diff against the post-instantiation image (`Module::data`
segments) instead of storing all committed pages. Correctness doesn't need it.

### 12.4 Section 2 — Control state

Native stacks are gone (drained, §5), so per-vCPU register/stack state is empty by
construction. What's stored:

- **Per vCPU:** logical id + role (root vs `thread.spawn` child). Re-entry on thaw is
  `REWINDING` re-entry; the shadow stack (in-window) drives the rebuild.
- **Per fiber** (`ContNew`'d): its handle value `(generation, slot)` so guest-held
  fiber/funcref handles stay valid across restore; its in-window shadow-stack
  location; and `suspended | runnable` status. The pending `Suspend`/`ContResume`
  value is already spilled in-window at the resume point, so it is *not* stored here.
- **Per completed-but-unjoined detached child** (v23; straight after the vCPU residue since v44):
  `(parent_task, slot, join outcome)`, which the spawner's rewound `join` reloads. A live detached
  child rides as its own artifact in Section 8.
- **Dispatch table** (`DomainTable`, `temen-interp:2002`): the table's **identity** part is
  module-derived — `slot i → (module 0, func i)` plus trapping padding — so it is re-created
  bit-identically on thaw from the same module, and only the runtime mutation needs capturing.
  That mutation is B2 `install` of guest-JIT units. **Install-durability (§12.5) now captures it:**
  the occupancy — `(slot, unit)` per installed unit, plus the table reservation `table_log2` — is
  recorded on the domain (`JitTableState.installed`, not the per-run table), rides Section 5 beside
  the units, and is **re-applied** when a run builds its table (`DomainTable::install` at the
  recorded slot, at run entry; the native tier via `temen_run::reconstruct_jit_units` →
  `CompiledModule::install_at`), so a `call.dyn` through an installed slot resolves after a
  freeze/thaw. The identity slots stay a pure function of the module (not stored).

### 12.5 Section 3 — Handle table (durability classification)

> **Retired (#1867, v44):** the `FreezeAuthority` row's carve-named form (a carve's `base`/`size`,
> tag 12) went with the carve path (INVARIANTS #13, 2026-09-29). Freeze authority has one scope, the
> holder's detached progeny, into which the carve form folded.

The table rides whole (v52, #2360): every slot's generation counter, then each **live** slot
(`Slot.entry.is_some()`), sparse:

- `generations`: a count, then each slot's counter (`uleb`) in slot order, up to the last slot ever
  granted (the last one is nonzero; a slot past it reads back as never granted). A slot the guest
  closed, or the embedder drained, keeps its counter, so its handle still answers `-EBADF` after a
  thaw, not `CapFault`, and the next grant into the slot issues the value the uninterrupted run's
  would.
- per live slot, in ascending order: `slot_index: uleb`, `type_id: u32`, durable binding descriptor.
  Its generation is the slot's counter.

**Durable (re-grantable) in v1** — entire state is value-typed:

| `Binding` | Stored | Re-grant path |
| --- | --- | --- |
| `Stream { role, inherited }` (inherited: #2054, v40) | role; `B_STREAM_INHERITED` for a stream the spawner re-granted (§7c) | `grant_stream`. An inherited one is re-pinned on the child's own buffer and left pending until the relaunch (`Host::prepare_detached_relaunch`) aliases it to its spawner's stream of that role, as the spawn's re-grant did; all of a tree's inherited cells of one role are its root's. Restored and not yet re-launched, it still captures as inherited, so a re-freeze is canonical |
| `Exit` / `Clock` / `Memory` / `Yielder` | — | `grant_exit`/`grant_clock`/`grant_memory`/`grant_yielder` |
| `AddressSpace { base, size }` | base, size | `grant_address_space` |
| `Instantiator` | — (it names no window range since v45, #2433: every child gets a window of its own) | `grant_instantiator` |
| `JitTable { idx }` (Slice 2) | idx | domain units ride Section 5 (`capture_durable_jit`), rebuilt positionally |
| `JitCode { domain, unit }` (Slice 2) | domain, unit | resolves against the rebuilt domain's re-verified units |
| `Named { idx }` (#1455) | idx | name + provider state ride Section 7 (`capture_durable_named`); the thaw's **registrar** re-grants by name |
| `Module { digest }` (#1361, v27) | the module's 32-byte §4 content digest | resolved against the **restoring** host's durable module grants, or its program's child image (`module_id_by_digest`); the bytes are D-scope and never ride. Durable only for an attested-freezable grant or the running program's child image (#2245) |
| `FreezeAuthority` (#1440, v26; one scope since v44) | — (all-or-nothing over the holder's detached progeny) | `grant_freeze_authority` — a thawed parent holds the same authority over its thawed children it held at freeze |
| `PipeEnd { pipe, write }` (#1680, v32) | the pipe's artifact number (first appearance in the domain's table, by slot) and which end | Section 9 carries each pipe's bytes; `Host::restore_durable_pipes` rebuilds it with the cut's end counts and a fresh id, and the end re-opens on it. Durable only for a pipe the tree minted with every end inside the cut: an embedder-fed pipe refuses (`NonDurableKind::Pipe`), one with an end outside the cut refuses `FreezeError::PipeCrossesCut` (the boundary, #1680 slice 2) |
| `SharedRegion { region }` (#2025, v39) | the region's number in the depth-0 artifact's Section 11 | the depth-0 restore rebuilds each region once (`Host::rebuild_region`: the embedder's region factory, else a heap backing) with the frozen bytes; each domain adopts the ones it names (`Host::adopt_region`) and its handles and `Backed` pages re-open on them, so a region shared across the tree stays shared. Durable only for a region whose holders are all inside the cut (D-region, §12.3) |
| `RegionPost { region, off, badge }` (#1936, v55) | the region's number in Section 11, as a `SharedRegion` handle's, then the notification's offset and the post's badge | re-opens on the region the domain adopted for that number, as a region handle does. Its notification's bits and sequence are region bytes, which the region carries, and a waiter parked on the sequence word is a futex waiter, whose wait re-issues on the thaw. Durable on the region's terms |
| `Budget { node }` (#1502, v22; `lane` D66, v28; node form #1944, v37) | the node's number in the depth-0 artifact's Section 10, which carries every node a handle of the whole cut reaches (the root's and every detached descendant's, which name the same numbers), parents first: its parent, its six **ceilings** (fuel, mem, spawn, channel, lane, maps — v41; `-1` = unbounded) and what its subtree has **used** (its `channel` use carried as 0, since the thaw re-charges every pipe it rebuilds; #1944 slice 3, v38. Its `maps` use too, since each process's mappings are its own: the thaw re-charges every window, vCPU and region it rebuilds, #2268, v41, within the process's pools, refusing what they have no room for, #2318. A thread hands its `spawn` back as it unwinds, and the thaw that re-creates it charges it again, #2001). A ceiling caps a subtree and is never a stock (INVARIANTS #3) | `Host::restore_durable_budgets` re-mints the nodes into the thawing run's tree with their links and charges, and the handle re-opens on its node. The thaw's **budget hook** (`set_budget_thaw_hook`) may lower a node's ceilings, never raise them; no hook ⇒ verbatim. A node a parent and its detached child share is rebuilt once, so it stays shared |

**Not durable in v1** — carry out-of-line host state or native pointers; their
presence in a live, non-drainable state makes the subtree non-snapshottable, so
**freeze refuses** unless they're closed/drained first (the drain is
`Host::drain_non_durable`, below):

| `NonDurableKind` | Binding | Tracked |
| --- | --- | --- |
| `Blocking` | a `Blocking(u32)` handle (§5 + cancellation R2) | #1678 |
| `Module` | a `Module(u32)` grant the granting host did **not** attest freezable and that is not its program's child image (#1361, #2245, below) | by design |
| `ModuleLoader` | a §14 module loader, which mints `Module` grants | #1682 |
| `HostProc` | a host capability with no name to re-grant it by (by design: its embedder names it or drains it), or one whose provider holds state it does not capture (#1699), as the POSIX personality's does. Named ones ride (#1455, below) | #1894 |
| `Pipe` | an end of a pipe the embedder feeds, which no artifact can carry (one the tree minted rides, Section 9) | #1680 slice 2, #1902 |
| `Offer` | a wired interface offer (IMPORTS.md §3.2) | #1681 |
| `LiveImpl` | a live impl that names no child the cut carries, such as a wire live impl (one over a child rides by the child's task id, v50) | #1681 |

*(The §22 `JitTable`/`JitCode` handles were here until
**Slice 2**: their out-of-line unit state — instrumented+verified IR + quotas — now rides snapshot
Section 5, so they are re-grantable; `drain_non_durable` keeps them. The native/wasm code pointers
still don't ride — an interpreter thaw invokes the restored funcs directly, a native re-compile is
the Slice-3 follow-on.)*

**Freezable module grants — `Module` left the non-durable set (#1361, v27).** A `Module` grant is a
host-side registration, so the grant itself cannot be serialized; what *can* is the §4 **content
digest** of the module it names (`module_digest`), and the restoring host re-grants the module. That
was not a new mechanism: a separate-module nested child re-attached by exactly this digest from v11
(below) until the carve went (#1867), so the handle rode the same rule instead of a second one
(INVARIANTS #15).
Carried as `DurableBinding::Module { digest }` / `B_MODULE`; the restore resolves every carried digest
against this host's durable grants **before** any slot is pinned (`Host::check_modules_for_thaw`) and
fails closed with `RestoreError::ModuleUnresolved` otherwise. **Ordering contract:** the restoring
embedder grants the module *before* `restore`, the same point at which it installs a named-cap
registrar or a budget hook — a handle cannot be pinned to a module the host does not hold. (The old
pattern — drain the handle, restore, re-grant the module afterwards for the child record's sake —
was only ever needed because the handle could not ride; no shipping embedder used it, only
`durable_nesting.rs`.) It is the same seam as `NamedCapRefused` and `BudgetRefused`:
the artifact names what it needs, the restoring host decides what to grant (INVARIANTS #3).

It is **conditional**, like `Named`: durable iff the restoring host has a rule to grant the module
again. For an embedder's grant that is the §4 freezability attestation (`grant_durable_module`). An
un-attested grant stays `NonDurableKind::Module` and still drains — a durable domain may not
instantiate one anyway (§4), so there is no authority a thaw could reconstruct.
Pinned by `roundtrip.rs::{a_freezable_module_handle_survives_freeze_and_thaw_at_a_different_index,
a_thaw_that_was_not_re_granted_the_module_fails_closed, an_unattested_module_grant_still_refuses_the_freeze}`
— the first re-grants the module at a *different* index on the thaw host, so a binding that carried the
index rather than the digest fails it.

**The program's child image rides too (#2245).** The powerbox grants a program that exports `_child`
its child image as `"child"` (`Host::grant_child_image`, #2219). It is not attested, but it is a
pure function of the program, which the artifact already binds, so the restoring powerbox derives
the same image again when it grants the same program. A handle to it rides as `Module { digest }`
and re-pins to that image (`Host::module_rides_freeze`); no other grant of the same bytes satisfies
it, and a thaw whose powerbox derived no such image fails `ModuleUnresolved`. Before this, a domain
holding the grant could not be frozen at all, so with self-spawn retired (#2219) a reactor that spawns
copies of itself could take no save-state. A durable domain still cannot *spawn* the image: an
instrumented image is #2245's other half. Pinned by
`handle_durability.rs::{the_programs_child_image_rides_a_freeze,
a_thaw_without_the_programs_image_fails_closed, only_the_running_programs_image_rides_a_freeze}`
and, end to end through a reactor's freeze and thaw,
`browser/tests/reactor_moment.rs::every_powerbox_capability_re_grants_into_a_child_fresh_and_thawed`.

**Named host capabilities — `HostProc` left the non-durable set (#1455, v21).** A `HostProc` is an
embedder closure: its code address is process-local and its captured state is the provider's, so
neither rides an artifact — which is why *any* live one used to refuse the freeze outright, i.e. every
capability-using guest (a playground reactor holds `display` + `keyboard` + `fs`; that is the whole
class). What **can** ride is the name the grant was registered under
(`Host::register_cap_name`), because the reference powerboxes grant deterministically by name — so the
name is a real reconstruction rule, not a label. A named `HostProc` therefore captures as
`Named { idx }` (the `host_procs` index, exactly as `JitTable` carries a domain index), with the name
and the provider's own serialized state riding **Section 7**, rebuilt positionally so the index
re-resolves. An **unnamed** one is unchanged: no reconstruction rule, so it still refuses
(`NonDurableKind::HostProc`) and still drains.

Two halves make it honest:

- **Provider state** — a `CapState`, which the provider gives wherever a handler is minted: at grant
  (`HostProcGrant::state`), by a fork factory (`ForkedProc::state`), and by the thaw's registrar
  (the `HostProcGrant` in its `NamedCapGrant`, #2625). It says what the *guest can observe* about the capability: an `fs`
  server's per-`open` cursors are read back by the guest's next `read`, so a thaw that forgot them
  resumes a guest whose open file silently rewound. `Captured { capture, restore }` serializes it;
  `Stateless` claims there is nothing (`display` is pure output); `Uncaptured` holds state nothing
  serializes yet, and refuses a freeze like an unnamed capability.
  The POSIX personality is `Captured` since #1894: its memfs, unread stdin, zombies, and every live
  process's fd table (shared descriptions written once across them, #1688), allocator, cwd,
  environment, and signal and stop state ride, the root's entry carrying them all and a fork twin's
  naming its process; the embedder's configuration (commands, sinks, delegates, the terminal) does not,
  and a socket's fd comes back closed, an edge the thaw does not re-bind. A thaw's registrar rebuilds
  it with `Posix::from_state`, returns `named_grant`, and the embedder `install`s its doors.
  *A required answer since #1699, not an opt-in:* when "stateless" was the default, a provider that
  forgot to declare froze with empty state and thawed reset, and a thawed capability came back from
  the registrar with no capture at all, so the next freeze lost its state even when the first had it.
- **The registrar** — `Host::set_named_cap_registrar` is what the thaw consults, and it is the
  **authority seam**. An artifact *names* a capability; it never carries one. The restoring embedder
  returns a handler or refuses, so a restore can only ever grant what that host would have granted a
  fresh run (INVARIANTS #3). No registrar, or a name it does not serve, fails the restore closed with
  `RestoreError::NamedCapRefused(name)` — before any handle is pinned. A forged `Named { idx }` naming
  an absent entry is rejected at the same boundary as a forged JIT index.
  *"What it would have granted a fresh run" includes forkability (#1718):* the registrar returns the
  capability's fork factory beside its handler, and the rebuilt entry keeps it, so a thawed
  capability can be re-granted into a §14 child exactly when a fresh one can. Before, the rebuild
  dropped every factory, and a thawed domain lost the ability to hand a child what it held.

*The **checkpoint ladder** now admits them too (2026-09-15, the #1455 ladder half).*
`Host::checkpoint_safe` required `host_procs.is_empty()`, so debug-tier time travel self-disabled for
every cap-using guest — a debugged C program that does file I/O holds `vm_fs`; a playground reactor
holds `display`/`keyboard`/`fs` — and fell back to replay-from-clock-0 (correct, just O(t)). It now
admits a host capability on the same terms the freeze does: **it carries a registered name**. An
unnamed one is still an opaque closure with no reconstruction rule and still disqualifies the run.

It needed no registrar, and that is the part worth recording. The ladder does not *re-grant* a
capability — the DAP backend rebuilds the whole run under its own freshly granted powerbox and then
restores a continuation into it, so what a checkpoint must reproduce is not the capability but the
*crossings*. Those were already taped: `is_recorded_input` records every `HOST_PROC` call, which is
exactly why replay-from-0 worked for these guests before. Two things were missing:

- `HostReplaySubstate` now carries each capability's **own** declared state
  (`Host::capture_cap_states`/`restore_cap_states` — the identical pair a §12 freeze writes into the
  named-cap section, so the ladder and the artifact cannot drift), for the embedder that drives
  `DebugRun::snapshot`/`restore` against a live host rather than through the tape.
- `Host` counts **consumed** crossings (`cap_consumed`) instead of deriving the checkpoint's tape cursor
  from the raw `cap_replay` position. A checkpoint laid down while the run was *recording* — the first
  `seek`, whose tape is still empty — had a replay position of `0` with N records behind it, so a later
  restore re-served the run's **first** crossing to a guest N crossings in.

*Known gap, unchanged by this and pre-existing:* the DAP rebuild re-grants a *fresh* provider, so a
capability's own host-side store (a `vm_fs` memfs's files) is empty in the rebuilt run; within the tape
that is invisible (crossings are replayed, never re-entered), but a run continued past the tape's
furthest point reads from a fresh store. Closing it means `temen-fs` serializing a `MemFsState` — files,
dirs, and the open table's cursors — through the same capture/restore pair, which is its own slice with
its own gates; a partial capture would be the fiction INVARIANTS #9c forbids.

**Generation/slot pinning.** Restore must reinstate the **same `(slot, generation)`**
so guest-held handle values stay valid — the auto-allocating `grant`/`grant_*`
(`:4858`+) advance generation and pick a slot. v1 adds one host helper,
`grant_at(slot, generation, type_id, binding)`, that pins both. (`Host` is not
escape-TCB; the verifier/mask hinge is untouched — §3.)

**Status: Host primitives landed.** `temen-interp` now implements the §12.5 classification
and pinning on `Host` (`crates/temen-interp/tests/handle_durability.rs`):
`capture_durable_handles() -> Result<Vec<DurableHandle>, NonDurableHandle>` (the
re-grantable set in ascending slot order, or a clean refusal naming the first non-durable
slot — freeze is all-or-nothing), `slot_generations()` (every slot's counter, the closed ones'
included, #2360), `restore_durable_handles(generations, handles)` + the `grant_at` pin, and
`handle_capacity()` for the codec's bounds check. The value-typed descriptors
(`DurableBinding`/`DurableHandle`) are public; `Binding` stays private. The byte-level
**Section 3** serialization is now wired into the `temen-snapshot` container (§12.6 below).

**Handle hardening — `drain_non_durable` landed (Phase-4).** The complement to the capture refusal:
`Host::drain_non_durable() -> Vec<NonDurableHandle>` **closes every live non-durable handle** (the exact
set `capture_durable_handles` refuses on) and returns them in ascending slot order for the embedder to
audit the relinquished authority, leaving the durable handles untouched. Each close frees the slot but
**retains its generation** (D37), so a guest's stale handle value becomes a dead generation — any later
`call.cap` on it answers `-EBADF` (I41), after a thaw too (the counter rides Section 3, #2360), never
authority into the recycled slot. After a drain, `capture`
succeeds, so a subtree that held non-durable authority becomes **snapshottable** — the actionable form of
"freeze refuses unless the non-durable handles are closed/drained first". The freeze is host-driven (STW),
so the embedder calls this at a freeze safepoint (the STW quiesce + §12.8 4A.7 guarantee no vCPU is
mid-host-call; async offload residue drains via `quiesce_pool` first). Pinned by
`temen-interp/tests/handle_durability.rs` (drain makes a clock+blocking+host_fn domain snapshottable; a
drained handle faults at its use site; an all-durable drain is a no-op) and
`temen-snapshot/tests/roundtrip.rs::freeze_succeeds_after_draining_a_non_durable_handle` (the freeze
*refusal* becomes a successful serialize after the drain). *In-flight residue* draining for a busy
`Blocking` (vs. an idle handle) rides the §5 run-end pool quiesce / the deferred `Blocking`
cancellation (R2); the guest-facing first-class `self.close` op (vs. this host primitive) is a possible
ergonomics follow-up.

### 12.5b Section 13 — Child-handle table (v53, #2043)

A domain's `thread.spawn` vCPUs and its §14 children take their handles from one table on every
engine (DESIGN §12), packed as a capability handle is, and the table rides as the capability table
does: every slot's counter, in slot order up to the last slot that ever issued, elided when the
domain never spawned. Each record of a child — a frozen or completed vCPU (Section 2), a captured or
completed detached child (Sections 2 and 8) — names its slot in it. So after a thaw a handle spent
before the cut still answers `-EBADF`, a live one names the child it named, and the next spawn takes
the handle the uninterrupted run takes (#2619). A record no handle names any more — a vCPU or a child
its spawner detached (op 10) — rides unjoinable at slot 0 and thaws with no handle naming it; a vCPU
that finished after its detach does not ride, since nothing can join it. The restore refuses an
artifact whose joinable records name a slot the table never issued, or two records one slot.

### 12.5c Section 14 — End post (v55, #1936)

A detached child's end post (the post its spawner granted it as `end`, kept with its host and out of
its table) rides beside its handles: its region's number in Section 11, the notification's offset and
the badge, elided when the domain has none. The region is one the domain holds, so the cut's holder
rule counts it and the restore adopts it with the domain's other regions; the thawed child's end then
signals its spawner's notification as the uninterrupted run's would. A freeze ends no child, so it
signals nothing.

### 12.6 Round-trip / equivalence contract

The format exists to make this testable (extends §7, `jit_diff.rs` / `fuzz/diff.rs`):

> freeze → serialize → (drop domain) → restore → run-to-end  ≡  uninterrupted run,
> on interp, on JIT, and cross-backend.

Two derived invariants the fuzzer checks directly:
1. **Canonical:** re-serializing a freshly-restored domain at the same safepoint is
   byte-identical to the original artifact (§12.1).
2. **Identity-gated:** restore against a mismatched instrumented-module digest
   refuses cleanly (never partial state) — R5.

**Status: codec landed (single-vCPU Phase-1 shape).** `temen-snapshot` (tooling-tier, +0
TCB; depends on `temen-ir`/`temen-encode`/`temen-interp`, **not** `temen-durable`) implements the
§12 container: `freeze(module, window, host) -> Vec<u8>` and `restore(artifact, module,
&mut host) -> window`. Header carries the 256-bit non-crypto instrumented-module digest
(D-hash); the window image is sparse with zero-page elision (the shadow state rides along)
and carries **per-page protection** (`Rw`/`Ro`/`Unmapped`, §12.3) — `freeze_with_prots` /
`restore_with_prots`, with the flat `freeze`/`restore` treating the window as all-`Rw`
(`tests/prots.rs`); Section 3 is the handle table. `crates/temen-snapshot/tests/roundtrip.rs` drives the real
freeze→serialize→restore→thaw on the interpreter and asserts both invariants above plus the
non-durable freeze refusal. The **cross-backend** property (`crates/temen/tests/durable_jit.rs`
+ the libFuzzer `durable_jit` target) now runs through the codec too: it serializes each
backend's freeze and asserts a **byte-identical artifact** across interp/JIT, checks the
canonical re-serialize invariant, and thaws the **restored** interpreter artifact on the JIT.
**Capture + re-establish** landed for the interpreter: `run_capture_reserved_with_host_layout`
both **starts** from a window layout (restore) and **returns** the post-run one (freeze) — a
`MemLayout`: the head's bytes, each page held past it (#2427), and the page map, read in the codec's
form as `CapturedProt` (`Rw`/`Ro`/`Unmapped`/`Backed`) at the fixed `DURABLE_SNAPSHOT_PAGE`
(= codec `PAGE`) granularity. A fresh run's seed (`MemLayout::image`) is the low bytes the module's
data segments are laid over; any other layout is a thaw's whole window, which the run starts from as
it is, its page map in place of the one the segments made, so what the guest wrote to its data
segments and which of their pages it made writable survive the thaw (#2441, #2307) — on either
engine, frozen on either. `crates/temen/tests/durable_prot_capture.rs` shows a D40 `readonly`
data segment captured as `Ro` and surviving freeze→restore through the codec (where Phase-1's
flat all-`Rw` image would have lost it), **and** that re-establishing the map on a thawed run
makes a write to a restored `Ro` page fault — while the same window without it writes through. A
`Backed` page rides as a region reference and is re-aliased on thaw (D-region, §12.3). **JIT re-establish parity** also landed:
`temen_jit::compile_and_run_capture_reserved_with_host_prots` takes a `WindowProt` map — a thaw's
(`WindowRestore`, as `jit_cap_run` passes one for any layout but a seed) — and applies it to the
thaw's image (`protect_ro` / new `protect_none` via real `mprotect`/`VirtualProtect`) before the run,
so a thawed `Ro`/`Unmapped` page faults on the JIT exactly as on the interpreter
(`durable_prot_capture.rs` asserts both). A thaw's window lays no data segment and protects none
read-only but as its map says (#2441, #2307); a fresh window lays them. **JIT-side capture** also
landed: `Host::capture_window_layout` reads the window's page map (`cap_pages`), which starts with
the read-only pages a fresh window's data segments made (#2268) or a thaw's artifact's, and records
every Memory-cap `map`/`unmap`/`protect` since, plus the NULL guard no page op can change —
mirroring the interpreter's `layout_snapshot`, a `readonly` page the guest made writable unrecorded
in both (#2307) — and reads the pages held past the declared window apart (`Host::cap_held_tail`,
#2427). A fork twin's window is built from the same map (FORK.md §9.5). `durable_prot_capture.rs`
asserts interp and JIT capture the **same** map for a readonly-segment module, and that a runtime
`cap_pages` entry overrides the default. So page protections now round-trip on **both** backends,
both directions. The page-protection story is complete.

The §12.4 **fiber control state** now rides along too (Section 2 — the `FrozenFiber` residue,
slice 3.1.5): a freeze flattens each parked fiber's continuation into the window image and records
its residue (slot/funcref/sp/shadow-SP) in a TLV control section (tag 2, elided when there are no
fibers, so no-fiber artifacts stay byte-identical); `restore` re-seeds the `Host`. Every slot of the
fiber table rides, not only the parked ones (#1684): a **fresh** fiber (`cont.new`, never resumed) is a
record whose extent is its empty frame base, so the resume that thaws it starts it from its entry, and
a **free** slot (its fiber finished) is a record with extent `0` carrying its generation, so a stale
handle stays stale and the next `cont.new` recycles it into the same handle. The thaw re-seeds the
table slot for slot, on all three engines. A single-fiber
domain now round-trips through the real artifact (`crates/temen-snapshot/tests/roundtrip.rs`,
including the §12.6 canonical re-serialize invariant). Remaining Phase-3 control-state work is
**multi-vCPU** (per-context state words) and the **dispatch table** (a module-derived no-op today).

### 12.7 Shadow-frame layout

**Placement is the module's declaration (2026-09-16, #1503; INVARIANTS.md #16).** Where the
per-context shadow regions sit is `Memory::shadow: Option<ShadowArena { base, end, stride }>` —
declared in the module (`memory N shadow BASE END [stride S]` in text; the memory descriptor on the
wire, module format v11, whose arena flag `2` adds a non-default stride) and held by `temen-verify` to
the geometry every backend assumes: clear of the NULL guard of a window large enough to hold one
(#2518), 8-aligned, a power-of-two `stride ≥ DEFAULT_SHADOW_STRIDE` (4 KiB), at least one region
and at most 64, `end ≤ window`, and **no data segment overlaps it** (the R9 "guest bytes never alias the
arena" contract, now static). `temen_ir::durable_abi::ShadowArena` is the one implementation of the
placement arithmetic (`region_base`/`region_fits`/`frame_base`/`thaw_state_off`/`ctx_of_sp`/
`ctx_ceiling`); the transform's overflow guard bounds each push by the running context's own region (#1683), both interpreter tiers carry
the arena on the window (`Mem`), the Cranelift runtime on `CompiledModule`/`SharedFiberTable`, the §14
resolver on `ResolvedModule`, and the snapshot codec derives the empty root extent from the module.
A module that declares none is not freezable: `transform_module*` fails closed (`NoShadowArena`) and a
runtime treats it as `ShadowArena::EMPTY` (zero regions — nothing can be placed). The former
`SHADOW_BASE`/`DURABLE_RESERVE` constants, the three hand-synced `shadow_region_base`/`MAX_SHADOW_CTX`
copies, and the #1094 residue where the base moved but the context ceiling did not, are all gone. A
toolchain guest points the arena at a BSS array (the allocator never manages it); the Forth kernel
declares `[0x74000, 0x80000)` and its data block at `0x8000` needed no move. Note the `+8` root-SP value
quoted in the 4A.5 "Helpers / format" entry below predates the §12.8 stage-1 thaw word and #2518's
control words: the empty root extent is `frame_base(0)` = base+48 (`REGION_HEADER_LEN`).

**The control words are the arena's (2026-10-21, #2518).** The freeze word every poll reads, the
freeze-on-quiesce flag and the two arm countdowns sit in context 0's region header, past its SP, thaw
and re-issue words; every region's header is the same 48 bytes, so frames start at one offset in
each. The transform reads the freeze word's address off the declaration, a constant like the fixed
slot it replaced, so a poll costs what it did. Every engine reaches the words through
`ShadowArena::{freeze_word, quiesce_flag, fiber_countdown, backedge_countdown}`, which answer `None`
for a module that declared no arena: such a module has nothing to instrument, and a durable run of
it reads and writes nothing in its window for a freeze, however small the window. Before, the words
sat at a fixed `[guard, guard+32)` that a window under 16 KiB + 4 does not hold, and a durable JIT run
of an 8 KiB window read and wrote past its end. Now a window is durable if it holds its own arena: an
instrumented module needs one 4 KiB region, so an 8 KiB window, whose NULL guard stays off, is the
floor.

**Its pages keep the runtime's protection (#2426).** The host reads and writes the arena — its
control words and its regions — outside the guest's guarded code: a freeze request rings the freeze
word, and a freeze flattens each parked fiber into its region. So every engine refuses a guest page
op over a page the arena lies on (`ShadowArena::fences`), as it refuses the NULL guard. Before, a guest that made one
read-only or inaccessible crashed the JIT's host at its next freeze.

The transform's spill/reload code and the suspended representation meet here. Two
properties drive the whole design:

- **The shadow stack is in-window**, so the §12.3 window image captures it verbatim.
  The serializer never walks frames — it copies the byte range `[base, shadow_SP)`
  and records the extent. Frame *internals* are re-interpreted only by the same
  instrumented code on thaw, so the frame need only be self-consistent for **rewind**,
  not for a generic external reader.
- **Resume-point liveness is the continuation block's params** (§2), whose types are
  statically known per resume id. So a frame stores *raw value bytes only* — never
  type tags; the resume id selects the layout.

**Stacks per fiber (D39/D41 extended).** A non-durable fiber owns the D41 *pair*:
out-of-band control stack (native, not serialized) + in-window guard-paged data stack
(data-SP). A **durable** fiber owns a *triple* — add an in-window, guard-paged,
quota-charged **shadow stack** (shadow-SP), swapped alongside the others on fiber
switch. The shadow stack is allocated **only under instrumentation**, so non-durable
modules keep the pair and pay nothing (§6).

**Frame format** (grows upward; `shadow_SP` points just past the live top frame):

```
  ┌─ frame base (16-byte aligned) ───────────────────────────┐
  │ live values, packed in continuation-block param order:   │
  │   i32/f32 → 4B   i64/f64 → 8B   v128 → 16B (nat. aligned) │
  │ … pad to keep the resume id in the top word …            │
  │ resume_id : u32        ← always the top 4 bytes of frame  │
  └──────────────────────────────────────────── shadow_SP ───┘
```

`resume_id` lives at a **fixed offset from `shadow_SP` (`−4`)** so rewind can read it
*before* knowing the frame size — which resolves the circularity (frame size depends
on resume id depends on reading the frame). `resume_id = 0` is reserved ("no in-flight
resume"). Frames are 16-byte aligned (v128). Per-resume-id frame size is a transform
compile-time constant; nothing stores it.

**Unwind (freeze), after a may-suspend call, if `UNWINDING`:** push live values, push
`resume_id` on top, `shadow_SP += frame_size(rid)`, `return` (propagates out to host).

**Rewind (thaw), function prologue, if `REWINDING`:**
`rid = load_u32(shadow_SP − 4); br_table rid` → arm reloads its params from the known
offsets, `shadow_SP −= frame_size(rid)`, then:
- if `shadow_SP == base` (this was the deepest frame — the actual safepoint): flip the
  state word to `NORMAL` and continue forward from the resume point;
- else: re-issue the in-flight call (which re-enters the callee, whose own prologue
  sees `REWINDING` and pops the next frame).

**Host calls re-issue when abandoned (#1672).** A host call (`call.cap`, `call.import`,
`call.import.dyn`, `call.sym`) is the deepest frame, and its thaw normally *reloads* its
result: the host performed it before the cut. A call that would **park** while a freeze is
landing (an empty pipe read, a full pipe write, a reap bench) has not taken effect, and parking
would hold the freeze on an event that may never come. So the runtime abandons it: it sets the
context's **re-issue word** (`REISSUE_IN_REGION_OFF`, the spare 4 bytes of the region header
after the thaw word) and returns the op's placeholder results. The call's unwind moves that word
into its frame (a 4-byte slot just below `resume_id`) and clears it. On thaw the arm branches
on the reloaded flag: set, it re-issues the call with its reloaded operands (every host call's
operands are therefore spilled); clear, it reloads the result as before. This generalizes the
`atomic.wait` `WAIT_FROZEN` rule to calls whose result has no spare sentinel value. Only the
interpreter oracle abandons today; the JIT and bytecode engines never set the word, so their
host calls keep reloading. Pinned by `temen-durable/tests/quiesce_parks.rs::
a_pipe_parked_root_is_abandoned_and_its_read_reissued_on_thaw`.

**A freeze sees through a job-control stop (#1672).** A stopped vCPU runs no ops, so it never
reaches a freeze point. But a stop lands asynchronously, and landing at the next freeze point
instead of between two ops is indistinguishable to the guest, provided nothing leaves the domain
meanwhile. So under a landing freeze a stopped vCPU runs on (the freeze re-admits one parked
stopped), and every host call it reaches is abandoned, as above, rather than performed: the ops
on the way touch only the domain's own window, whose vCPUs are all stopped. It unwinds at the
call's poll. A serve op is left to run, since its thaw re-issues it anyway. The stop itself is the
personality's state, which rides the artifact (#1894): a thawed personality that was stopped
publishes its stop to the engine the moment the run installs the stop mirror, so the domain parks at
its first op until `SIGCONT`.
Only the interpreter oracle parks between ops; the JIT and bytecode engines take a stop inside the
personality's syscall path. Pinned by `quiesce_parks.rs::a_stopped_domain_reaches_its_freeze_point_
without_leaving_the_domain` and `::a_vcpu_stopped_before_the_freeze_is_brought_through_it`.

**State word** (`NORMAL | UNWINDING | REWINDING`): per-vCPU, in-window (§2); every
poll/prologue reads it. Freeze sets all to `UNWINDING` and drives each fiber to drain
its native stack into its shadow stack; thaw sets `REWINDING` and re-enters.

**Host-side control state (§12.4) per durable fiber** therefore reduces to: the
shadow-stack region's window offset + `shadow_SP` extent (the bytes themselves are in
the window image). Optional integrity aids (a per-frame `func_id` tag checked on pop)
are *recommended in checked builds* but not normative — correctness needs only
`resume_id` + values.

> **Iteration note.** The exact intra-frame padding and the deepest-frame flip are the
> parts most likely to shift once the Phase 1 transform is real; the
> resume-id-at-`SP−4` rule and the in-window triple-stack placement are the load-
> bearing commitments and should be stable.

### 12.8 Phase-3 design — STW drive + fiber continuations

Phase 1/2 froze a **single vCPU with no live fibers**. Phase 3 adds multi-vCPU and
fibers. Scoping (verified against the tree) found the work concentrates in two places;
the dispatch table is *not* one of them (see §12.4 — it's a module-derived identity
table, re-created on thaw, nothing to capture).

**(a) Stop-the-world is cooperative safepoints, never preemption.** The safepoint is a
**poll site** (the `if state == UNWINDING` after every may-suspend op the transform
already emits). Freeze, Go/JVM-shaped:

1. Host writes `UNWINDING` to the in-window state word(s).
2. Each running vCPU, at its next poll, unwinds one frame into its shadow stack and
   returns to its caller — the native stack peels off frame-by-frame into in-window,
   durable form.
3. Host waits for **quiescence** (every native stack empty), then snapshots.

Two signal carriers already exist: the **state word** is window memory shared by all
the domain's vCPUs (one write is domain-wide; the poll reads it), and the JIT's
**`interrupt`/epoch cell** (`os_thread_rt`, polled at back-edges + function entries,
re-checked every 20 ms by parked threads) is the *promptness* nudge that drives running
OS threads to a safepoint. The §5 residues drain by **running to the next safepoint**:
a vCPU inside a host `call.cap` finishes the call then polls; a fault-suspended fiber
gets its page, runs to its next poll. Both are semantically invisible (a poll site is a
point the program already passes through).

**(b) The crux — making a guest-suspended fiber's continuation durable.** A fiber the
guest `Suspend`ed sits in `RegFiber::Parked(Vec<Frame>)` (interp, `temen-interp:2966`) or
as a **native stack** (`FiberSlot.fiber`, JIT). Neither is durable, and — unlike the §5
residues — it **must not be run forward** (no `ContResume` is coming; advancing it would
execute work the guest never requested). So its parked continuation must become
shadow-stack form *without advancing the computation*. **[DECISION D-fiber-cont —
RESOLVED: option (A).]** Three options were:

- **(A) Fibers always keep their continuation in an in-window shadow stack.** Instrument
  `Suspend`/`ContResume`/`ContNew` so a suspend spills the continuation to the fiber's
  shadow stack; a parked fiber is then *already* durable. Clean, and the only option
  that gives **both backends** durable fibers (preserves the §7 cross-backend property).
  Cost: a real rework of the fiber engine + a per-suspend window-spill on the hot path.
- **(B) Freeze-time conversion by walking the parked frames.** On the interp,
  `RegFiber::Parked(Vec<Frame>)` is structured — the host can translate each `Frame`
  into a shadow frame directly (no guest execution). Cheap, but **interp-only**: the
  JIT's parked continuation is a raw native stack (no stackmaps — §8 rejected that), so
  this *breaks* cross-backend parity for fiber'd domains.
- **(C) Refuse to freeze with any live/parked fiber.** Too restrictive to be useful.

Recommendation: **(A)** — keep the cross-backend invariant the whole feature rests on,
and pay the engine cost. This decision gates the first implementation slice (the two
options are different implementations), so it should be settled before engine code.

**(c) Per-vCPU / per-fiber window layout.** Today the reserve has *one* state word +
*one* shadow stack (`STATE_OFF=0`, `SHADOW_SP_OFF=8`, `SHADOW_BASE=64` — the vCPU-0
layout). Multi-vCPU and ≥1 fiber need the reserve **partitioned per context** (state
word + shadow stack each), with a runtime-maintained "current context" so a poll
reaches the right shadow-SP. §12.7's per-fiber triple-stack already anticipates this.

**(d) Latency caveat (R6 / Phase 4).** Polls land only after may-suspend calls, not at
loop back-edges, so a vCPU in a poll-free compute loop never reaches a safepoint —
freeze hangs until it exits. Bounded-latency STW needs Phase-4 back-edge polls + a
`Blocking.work` cancellation story. A first cut accepts unbounded latency (cooperative
guest).

**Sub-phases.** 3.1 — freeze/thaw **one fiber, single vCPU, interpreter-only** (isolates
"continuation in a shadow stack" from thread coordination). *In progress:* the transform
recognizes `cont.new`/`cont.resume`/`suspend` as may-suspend points and a fiber'd module is
**NORMAL-inert** under instrumentation + verifies (`temen-durable/tests/fiber.rs`); the
**per-fiber shadow-stack layout + shadow-SP swap landed** (slice 3.1.1), the **resumer-side
`cont.resume` thaw arm** re-issues the resume on rewind (slice 3.1.2), and the **fiber-side
`suspend` re-park arm** flips to `NORMAL` and re-executes `suspend` on rewind (slice 3.1.3) —
so **both fiber thaw arms are now wired** (no fiber arm fails closed). The **freeze driver
flattens idle parked fibers** into their shadow regions (slice 3.1.4), and the **end-to-end
single-fiber round-trip works** (slice 3.1.5): freeze exports each flattened fiber's residue
(`temen_interp::FrozenFiber` via the `Host`), and a thaw re-seeds the registry and re-enters the
root under `REWINDING` — the resumer re-issues `cont.resume`, the fiber rewinds and re-parks,
then runs forward to the same result as the uninterrupted run (`temen-durable/tests/fiber.rs`).
**Consumed parks (#1538).** The re-park is right only while the resumer's in-flight `cont.resume`
has yet to observe the park's value (the park happened under `UNWINDING`). A park whose value a
resumer already took under `NORMAL` — and a fiber re-claimed under `UNWINDING`, whose delivery the
freeze unwind drops — is **consumed**: each runtime tracks that per fiber, the residue carries it
(`FrozenFiber::consumed`, format v24), and a thaw claim of such a fiber makes its rewound `suspend`
*return the claim's argument* so the fiber runs on, instead of re-parking with the stale value.
**Returned fibers (#1835).** Re-issuing is right only while the fiber is still there to redeliver.
One that **returned** inside the resume the freeze landed at is done and its slot free, so the
resume's `(status, value)` is spilled with its frame, and its thaw arm reloads them when the status
is *returned* (and, the deepest frame on its thread then, flips the thaw word). So does one whose
handle was **spent** (`-EBADF`, #2667): it ran no fiber, so none is left to rewind and flip the
word. Any other status re-issues. A fiber that unwound for the freeze reports `FIBER_FROZEN` (`-1`, never observed: the
trailing poll unwinds first) rather than *returned*, in every engine, so its resume is re-issued.
The byte-level snapshot **Section-2 codec** lands too: `temen-snapshot` serializes the
`FrozenFiber` residue (slot/funcref/sp/shadow-SP) into a TLV control section (elided when there
are no fibers, so no-fiber artifacts stay byte-identical) and `restore` re-seeds the `Host`, so a
full `freeze → serialize → restore → thaw ≡ uninterrupted` runs through the **real artifact**
(`temen-snapshot/tests/roundtrip.rs`, incl. the §12.6 canonical re-serialize invariant). **3.1 is
complete on the interpreter, and now generatively fuzzed**: `durable_fuzz`'s
`fiber_freeze_thaw_equivalence_over_generated_modules` (+ the `durable_fiber` libFuzzer target)
drive a root+fiber generator — varying suspend counts, values live across each suspend, multi-point
resume/suspend — through the freeze→thaw round-trip (R11).

**3.3 — JIT parity (COMPLETE, single-vCPU).** The JIT already runs the transform's instrumented IR, so the
*thaw arms* (re-issue / re-park) work for free; parity is about porting the *runtime* pieces. Slice
**3.3.1 landed**: the JIT maintains the per-fiber **shadow-SP swap** in `fiber_resume` (which
brackets a fiber's residency — entry swaps in, exit swaps back, so `fiber_suspend` needs no change),
keyed off a `durable` flag + window base armed on the root `FiberRuntime` at entry and a per-`FiberSlot`
saved-SP. Gated by the durable JIT entry (now `compile_and_run_durable`); tested by
`crates/temen/tests/durable_fibers_jit.rs` (each context routes to its own region, cross-checked
against `temen_interp`'s `SHADOW_*`). Slice **3.3.2 landed**: the JIT **freeze driver**
(`fiber_rt::freeze_drive`, hooked into `run_code_raw` after the root unwinds, gated on the
`UNWINDING` state word) flattens every still-`RUNNABLE` (parked) fiber into its shadow region by
resuming it under `UNWINDING` via the ordinary `fiber_resume` path — its post-suspend poll fires
before any guest code runs, so it unwinds with zero forward progress and its `Fiber` completes. It
runs host-side and unguarded — a flattening fiber touches only the committed reserve, so no guard
page can fault. A domain's vCPUs each run a driver as they unwind (B.1), and each walks the whole
shared table, so two can snapshot one parked fiber: the claim arbitrates, the winner records the
fiber, and a driver that loses the claim skips it rather than faulting. Its snapshot was stale, not
forged (#2032). Tested by a **cross-backend freeze comparison** (`jit_freeze_driver_flattens_a_fiber_matching_interp`):
interp and JIT freeze the same instrumented fiber module into a **byte-identical durable reserve**.
Slice **3.3.3 landed**, closing JIT parity: the freeze driver **exports** a `temen_jit::FrozenFiber`
residue per flattened fiber (entry funcref + data-SP retained in the `FiberSlot` at `cont.new`,
flattened shadow-SP read after), and a thaw **re-seeds** those fibers into the run-shared table
before re-entering under `REWINDING` (`fiber_rt::seed_frozen_fibers` builds each via the shared
`make_fiber`, so a thaw `cont.resume` re-enters its entry → rewinds → re-parks). The durable entry
(now `compile_and_run_durable`, #1690) takes a `seed` and returns the residue.
`durable_fibers_jit.rs` proves both cross-backend directions: interp and JIT freeze a fiber'd domain
to a **byte-identical §12 artifact** (window image + Section-2 residue), and an **interpreter-frozen
fiber artifact** restored through the codec **thaws on the JIT** to the uninterrupted result (107).
So a fiber'd durable domain now freezes, serializes, restores, and thaws **on either backend, in
either direction**.

The **active-resume-chain** gap is now **closed (slice 3.2, both backends)**: a fiber that's
*running* (mid-`call.cap` / mid-propagated-call / mid-nested-resume), not idle-parked, at the freeze
instant unwinds *in place* during the root's run — its base-frame return (interp) / `Complete`
(JIT) happens under `UNWINDING`. Previously such a fiber was marked `Done` and dropped from the
residue (so it couldn't thaw); now, when it actually unwound (its shadow region is non-empty —
`shadow_sp > region base`, which cleanly distinguishes a freeze-unwind from a *genuine* return of a
non-instrumented fiber), it is captured as residue (`Frozen` on the interp) and re-seeded on thaw,
where it rewinds at its in-flight (leaf/propagated/resume) point and runs **forward** — the active
analogue of an idle fiber's re-park. Tested both backends incl. **reload-not-reissue** of the
in-flight `call.cap` (`temen-durable/tests/fiber.rs::active_resume_chain_fiber_freezes_and_thaws`,
`durable_fibers_jit.rs::interp_frozen_active_chain_fiber_thaws_on_the_jit`).

**[~] Slice 3.2.1 — first multi-vCPU freeze/thaw (interp; no live fibers).** A domain whose root
has spawned a `thread.spawn` child freezes mid-run and thaws to equal the uninterrupted run
(`temen-snapshot/tests/roundtrip.rs::multivcpu_freeze_serialize_restore_thaw_through_the_codec`,
`temen-durable/tests/multivcpu.rs`). The choreography is **transform-free** — `temen-durable` only gains
*typing* for `thread.spawn`/`thread.join` (they aren't checkpoints; they're copied verbatim and their
results spill/reload like any scalar). Mechanism:

- **Single-worker freeze/thaw.** The shared control words are touched only under `UNWINDING`/
  `REWINDING`, so the runtime forces `workers = 1` exactly when the window's initial state ≠ `NORMAL`
  (ordinary `NORMAL` runs — incl. `NORMAL` durable — keep full parallelism). This serializes the
  control-word access (closing R10 for this slice without a lock) and lets the runtime swap the
  *current context* per dispatch.
- **Per-vCPU control words.** Each vCPU is context = its **task id** (root = 0), owning shadow region
  `shadow_region_base(task)`. On each dispatch the runtime swaps *both* the state word and the active
  shadow-SP into the shared window for the running vCPU, saving them back on park — settling §12.8(c):
  the state word must be per-context too, because a rewinding vCPU flips it to `NORMAL` after reloading
  and must not disturb a sibling still rewinding.
- **Residue.** Each unwinding child records a `FrozenVCpu` (`task, func, args, shadow_sp`); the root's
  extent is its implicit residue (`Host::frozen_root_sp`) since the shared active-SP word ends up
  holding the *last* child's extent at freeze end. The snapshot control section (tag 2) carries both,
  appended after the fiber residue and only when spawned vCPUs exist — so fiber-only/single-vCPU
  artifacts stay byte-identical (the §12.6 re-freeze invariant still holds).
- **Thaw.** `restore` re-seeds the residue; `drive` re-spawns the frozen children under `REWINDING`
  with their extents restored (they rewind from their frozen point, then run forward) and rebuilds the
  root's join table — because the root's rewind *skips* its prologue `thread.spawn` (the `REWINDING`
  prologue jumps straight to the resume ARM).

Scope/limits (follow-ups): no live fibers (the multi-vCPU + fibers context unification — vCPU contexts
use task ids, fibers use slot+1, which would collide); flat (root-spawned) children only (nested spawns
need per-parent join-table residue); shallow stacks (the unwind guard is reserve-relative, so per-region
capping is unenforced); and `context = task id` bounds a durable domain to ~15 *lifetime* spawns (a dense
live-context allocator is the fix). JIT parity is 3.3's multi-vCPU follow-up.

**[~] Slice 3.2.2 — vCPU + fiber context unification (collision fix; interp).** A durable domain may
now have spawned vCPUs **and** live fibers at once. Fibers keep growing **up** from context 1
(`slot+1`, untouched — preserves cross-backend artifact parity, since the JIT mirrors that formula),
and spawned vCPUs grow **down** from `MAX_SHADOW_CTX`; the two pools share the reserve and a capacity
guard (`fibers + vcpus <= MAX_SHADOW_CTX`) refuses cleanly (`FiberFault`/`ThreadFault`) before they
meet — never an overlap. Contexts stay *derived* from slot/task (reproduced deterministically on thaw),
so no snapshot-format change and no new residue fields. The `FiberRegistry` gained a vCPU-context
counter (`reserve_vcpu_context` hands out the next top-down region under the lock; `cont.new`
cross-checks the combined bound; thaw re-seeds the count). Tested: a root that owns a fiber **and**
spawns a vCPU freezes/thaws correctly, in-memory (`temen-durable/tests/multivcpu.rs`) and through the
codec (the control section carries both fiber and vCPU residue; canonical re-freeze stays
byte-identical — `temen-snapshot/tests/roundtrip.rs`). Cross-backend parity unaffected (fibers unchanged;
the JIT has no multi-vCPU durable path yet).

**[~] vCPU-context recycling (interp) — done.** A spawned vCPU's shadow context is now **freed when
the child genuinely finishes** (not a freeze-unwind, which keeps the region for thaw), so a durable
domain is bounded by *peak concurrent* vCPUs rather than ~15 *lifetime* spawns. The registry tracks
occupancy as a `u16` mask (contexts `1..=MAX_SHADOW_CTX`); `reserve` hands out the highest free context
above the fiber pool, the fiber/vCPU collision guard checks the lowest occupied vCPU context, and a
child's `VCpu.vcpu_ctx` is freed in the scheduler's `Done` path. The thaw is made **gap-tolerant**
(derives each re-spawned child's context from its restored shadow-SP to seed the mask; preserves task
ids for the §12.6 canonical re-freeze; rebuilds `threads[]` sparsely) — but note a *recycled-context
child at freeze* is **not reachable yet**: a freeze-from-start drives every vCPU to `UNWINDING` at t=0
(residue stays dense), and a *mid-run* multi-vCPU freeze needs a true stop-the-world (the
`arm_freeze_after` trigger flips only the running vCPU's per-context state word), which is Phase 4. So
the gap-tolerance is exercised only on the dense path today; the cap-lifting is pinned by
`temen-durable/tests/vcpu_recycle.rs` (20 sequential and 8×2 concurrent spawn/join cycles, both of which
would `ThreadFault` at the 16th lifetime spawn without recycling).

**[DESIGN] 4A.6 — recycled-context async freeze (sparse-residue payoff).** The recycling note above flagged
that a *recycled-context child at freeze* "is not reachable yet" — a mid-run multi-vCPU freeze needed a
true STW that didn't exist. The concurrent STW freeze (4A.5) + async `request_freeze` (4A.3) now provide
it, so 4A.6 finally **exercises the gap-tolerant thaw the recycling work built**, on the JIT.

*The scenario.* A long-lived JIT durable domain spawns/joins children over its lifetime, so by mid-run
some vCPU contexts have been **freed and reused** (`free_vcpu_context` on a genuine finish;
`reserve_vcpu_context` reuses the highest-free bit). An async freeze that lands then catches only the
**currently-live** vCPUs. The frozen-vCPU residue records each live child in its **own context** — a
*sparse/gappy* set, since recycled siblings' contexts are free — and those regions are the only non-zero
shadow regions, so the **window image** is sparse (zero-page elision skips the recycled regions). *Payoff:*
artifacts proportional to *peak-concurrent* live state, not lifetime spawns. *(Refined during impl:* the
*record count* was at first **not** smaller than lifetime spawns — every finished child rode as a
`completed_result` record so the thaw's per-parent join table stayed dense, follow-up **A**. Since #1685
each record carries its join slot and only an **unjoined** finished child rides, so the residue is
proportional to live and unjoined children too.)*

*Already built — no `FORMAT_VERSION` bump.* The residue *shape* is unchanged; the gap-tolerant thaw derives
each child's context from its restored shadow-SP (`shadow_context_of_sp`), so it re-attaches any sparse/gappy
set, and follow-up **A** rides a finished-but-unjoined child's result via `completed_result`.

*Landed.* **(i)** `recycled_context_freeze_residue_is_sparse` (`durable_concurrent_jit`): the root spawns
child A and **joins** it (freeing/recycling A's context), then spawns the live child B (which *reuses* the
freed context) and async-freezes — the residue is **B frozen + A completed** (A's context recycled), and the
thaw reproduces every total (A's join result is reloaded; A is never re-run). First JIT coverage of the
recycled-context freeze/thaw path. **(ii)** The occupancy-re-seed gap is closed: `thaw_reattach_and_run` now
re-seeds `vcpu_mask` from the re-attached contexts (wired `seed_vcpu_mask`, dropped its `dead_code` allow), so
a **post-thaw spawn** reuses a recycled gap instead of colliding with a re-attached sibling — verified by
`fiber_rt::thaw_seed_with_gaps_reuses_the_recycled_context` (a gappy seed → reserve takes the freed middle
context). A full *behavioral* post-thaw-spawn collision test is timing-dependent (the re-attached child must
still be live when the new spawn lands), so the allocator unit test covers the gap deterministically instead.

*Codec follow-up — landed.* The recycled artifact now round-trips through the **temen-snapshot §12 codec**:
`recycled_context_artifact_canonical_re_freeze_through_the_codec` (`durable_concurrent_jit`) drives the *same*
real concurrent-freeze residue (B frozen + A completed, A's context recycled) through serialize → restore →
re-serialize and asserts the **§12.6 invariant 1 (canonical re-freeze) is byte-identical** — the recycled vCPU
residue (`completed_result` included) and the sparse window image (recycled regions zero-elided) survive intact.
Since the codec is `temen_interp::Host`-based and the interp can't *produce* a recycled residue (single-worker, so
`completed_result` is always `None`), the test bridges the JIT residue (field-identical mirror types) into a
fresh codec-ready host granting only the durable clock (the harness's signalling host-fn is non-durable, which
the codec rightly refuses). *Interp note:* recycling is done interp-side, but the interp has no async concurrent
STW (single-worker; `arm_freeze_after` flips only the running vCPU's word), so the recycled-context-at-freeze
stays a **JIT** slice; the interp path is unaffected. *Still optional:* fuzzing the spawn/join/freeze interleaving.

**One durable JIT entry, one residue (#1690, #1691).** The JIT's five durable entries
(`…_durable`, `_nested`, `_interruptible`, `_mv`, `_mv_interruptible`) each carried a different subset
of the residue and silently dropped the rest; the embedder's path (`temen_run::jit_cap_run`) carried
fibers only, so a frozen thread or nested child never reached the artifact. They are now one
`compile_and_run_durable(…, DurableRun { init_prots, seed, freeze })` over one `DurableResidue { fibers,
vcpus, nested, root_sp }` — the interpreter's residue, piece for piece — and `jit_durable_enter`/`_leave`
carry all of it through the `Host` both ways. An async freeze controller now always engages the
concurrent path, so a child spawned while `NORMAL` has its own shadow context rather than unwinding into
the root's (#1691). Residue the JIT cannot re-create yet (a separate-module nested child, a nested
child's host state, or a live detached child whose program the thawing host no longer grants — #1692)
is refused whole as `Unsupported` and left on the `Host` for an interpreter thaw, never dropped. Pinned by `durable_multivcpu_jit.rs`
(`the_embedder_jit_path_carries_the_vcpu_residue_both_ways`, `…_refuses_residue_it_cannot_recreate_and_keeps_it`).

**Declined freezes (#1671, owner decision 2026-09-23).** A freeze that cannot complete is **declined at its
trigger, before anything unwinds** — never a domain-killing trap (INVARIANTS #5). The instant a countdown
trigger fires (`durable_tick_countdown` promotes `ARMED` → `UNWINDING`, at a fiber safepoint or a back-edge),
`freeze_census` walks every vCPU of the run (the one executing plus everything the scheduler holds, runnable or
parked) and asks whether the cut can complete. If not, the freeze word goes straight back to `NORMAL` — no poll
has read it, so nothing unwound — the run finishes exactly as if it had never been armed, and the run root's
powerbox records a `FreezeDeclined { cause, task, slot }` for the embedder (`Host::take_freeze_declined`). The
causes (`DeclineCause`) are the shapes the unwind would refuse: a child domain holding a non-durable handle, a live nested child beside a `thread.spawn`
thread, a nested child owning fibers, a live detached child with no doorbell, a parked serve handler, a fiber
parked on a call/ticket/pipe, and a detached window with a §13 region mapped. The **root's** own non-durable
handles are not a cause: the codec answers those as a `FreezeError` value and its embedder can still drain them.
The unwind-time refusals (`nested_refused`, `child_state_refused`, `detached_live_refused`, `freeze_drive`)
stay as the fail-closed backstop for a cause that arises *after* the census — `Blocking.work` entered under a
landed freeze (4A.7, below) is the one named. The owner's standing rule is that freezes should basically never
fail, so a decline is the fallback, not the design point: each `DeclineCause` is a gap against §4's cut rule, filed to be closed
(#1703). On the oracle only for now; freeze-from-start (a window that begins `UNWINDING`) and freeze-on-quiesce
are not census points yet. Pinned by `temen-interp/tests/freeze_declined.rs`, deleted with the carve spawn (#1867) (a nested child beside a thread
declines, and the run's result equals the unarmed run's; with the census disabled it ends `ThreadFault`) and `temen-interp/src/freeze_census_tests.rs` (every other cause, plus "the
root's handles are the codec's").

**[~] 4A.7 — parked-vCPU / `Blocking.work` latency — done (fail-closed cut).** A durable stop-the-world freeze
waits for every vCPU to quiesce *at a safepoint*; a vCPU inside a host `Blocking.work` call has no poll site, so
the freeze would stall for the whole (latency-unbounded) call — the R6 caveat ("latency bounded by the longest
host call"). The cut: once an async freeze has **landed** (the global freeze word reads `UNWINDING`), a durable
vCPU **refuses to enter** a new blocking host call — `cap_dispatch_slots` fails closed with `Trap::ThreadFault`
(mirroring the `thread.wait` deadlock fail-closed) instead of starting an un-checkpointable offload. So snapshot
latency excludes *new* host calls once a freeze is requested (narrowing R6); cancelling an *already in-flight*
call is the full offload-cancellation story, still deferred (R2). The **direct** `Blocking.work` call.cap is gated (it parks a vCPU with
no poll site); the batched `io_ring.submit` variant of this gate left with the ring's §12
retirement (2026-08-07). The refusal lives in the **shared** capability
dispatch that *both* backends funnel a `call.cap` through (the JIT via `temen-run`'s `cap_thunk`), so it is
backend-agnostic. It is gated on `Host::is_durable` (a non-durable guest's byte at window offset 0 is ordinary
data, not a freeze word): durability is now declared on the *Host* for durable runs on **both** backends — the
interpreter already required it, and the JIT's `concurrent_freeze` harness now sets it too (the JIT otherwise
signals durability only to its own runtime via `set_durable_env`; `temen-jit` has no `temen_interp` dependency, so the
gate reads the Host flag the embedder sets). A live `Blocking` handle was already non-durable at serialize (§12.5,
`capture_durable_handles`); this adds the **run-time** refusal so the STW doesn't stall before reaching that gate.
Pinned by `temen-interp/tests/blocking_freeze_refusal.rs` (a freeze-landed direct call *and* a batched offload submit
both fail closed; `NORMAL` runs; a non-durable run never spuriously refuses) — deterministic, covering the JIT's
blocking path via the shared dispatch without racing an async controller against a real OS thread. *(A
deterministic full-run JIT test can't reach the gate: any earlier safepoint poll unwinds the vCPU before it
re-reaches a `Blocking` dispatch, so the gate is hit only via the genuine async race — exercised in isolation by
the unit tests, which drive the exact shared code path the JIT uses.)*

Remaining for 3.2: **nested spawns** + a *spawned* child owning fibers (per-child `freeze_drive`), and
**JIT multi-vCPU parity** (3.3). Then **Phase 4** back-edge polls for bounded-latency (async) freeze —
which also unlocks the mid-run multi-vCPU STW that would make recycled-context freeze/thaw reachable.

##### Slice 3.3 — JIT multi-vCPU durable parity (design)

The interpreter freezes/thaws a domain whose root has `thread.spawn`-ed children; the JIT freezes/thaws
only single-vCPU (fiber) domains today. The gap is **not** a concurrency-model barrier: the interp's
multi-vCPU durable run is itself **single-worker** (it forces `workers = 1` whenever the window state ≠
`NORMAL`), so "multi-vCPU durable" means *a domain with several vCPUs*, frozen/thawed serially — not
vCPUs running concurrently mid-freeze. The JIT just needs the **same serialization**, which it lacks
because it runs `thread.spawn` children as concurrent 1:1 OS threads (`os_thread_rt::run_child`) with no
cooperative dispatch boundary.

**Mechanism (mirror the interp, deferred single-worker):** when the window state ≠ `NORMAL`, the JIT's
`thread_spawn` thunk does **not** start an OS thread. It reserves the child a top-down shadow context (a
`vcpu` occupancy allocator on `SharedFiberTable`, mirroring the interp's `vcpu_mask`) and a completion
cell, *records* the spawn request, and returns the handle — then the child runs **inline after the
spawning vCPU yields** (`Domain::drive_frozen_spawns`, called from `run_inner` once the root has unwound
and its fibers are flattened). This **deferral is load-bearing for byte-identity**: both backends run the
same instrumented IR, so the root unwinds at its first checkpoint *before* it reaches `thread.join`;
running each child only after the root yields reproduces the interp's exact dispatch order (root → root's
fibers → children, in spawn order) and therefore the same side-effect interleaving (e.g. which vCPU reads
the clock first). Running the child *immediately* at the spawn point instead reverses that interleaving
and diverges the frozen window. Each deferred child runs in its own context (point `SHADOW_SP_OFF` at its
region, run the child entry via the existing guarded-range path), captures its flattened extent as a
**`FrozenVCpu`** residue (a JIT mirror of `temen_interp::FrozenVCpu`) when it unwinds under `UNWINDING`, and
publishes its result to its `Done` cell; the last child leaves the active shadow-SP at its own extent,
matching the interp's dispatch-last convention. `NORMAL` durable runs keep concurrent OS threads (matching
the interp's multi-worker `NORMAL`).

The root is not the only vCPU that yields (#1655). `ARMED` is ≠ `NORMAL` too, so an armed run defers
every spawn before any freeze has begun, and a vCPU that joins a deferred child before the trigger
fires is the only thing that can start it. `thread_join` therefore drives the deferred children inline,
in spawn order, when its target has no result yet — the interp's single worker running its queue when
the joiner parks. If the trigger fires inside one of them, the join takes the freeze return rather than
the result the child unwound past. The oracle half of the same shape: a freeze phase is **one-way and
run-global**, so the interp's `dispatch` never restores a vCPU's pre-freeze `ARMED`/`NORMAL` over a
global `UNWINDING` — it did, and a root woken from a join by a child that unwound ran on past the freeze.

**Decomposition:**
- **PR-1 (freeze side) — DONE:** the deferred single-worker path (`defer_spawn` /
  `Domain::drive_frozen_spawns`) + `FrozenVCpu` residue + vCPU-context allocator, exported through
  the durable JIT entry (now `compile_and_run_durable`, #1690). Pinned by `durable_multivcpu_jit`'s
  `jit_freezes_a_spawned_vcpu_matching_interp`: a root+child domain freezes to a **byte-identical durable
  reserve** and a **field-identical `FrozenVCpu` residue** vs the interpreter (the multi-vCPU analog of
  `jit_freeze_driver_flattens_a_fiber_matching_interp`).
- **PR-2 (thaw side) — DONE:** `Domain::thaw_reattach_and_run` re-attaches the frozen children **before**
  the root re-enters under `REWINDING` (the root's rewind skips its prologue `thread.spawn`, reloading
  the recorded handle), rebuilds the join table at each child's handle slot (`task − 1`, padding
  finished/joined gaps), and runs each child inline from its restored extent (rewind → `NORMAL` → run
  forward → publish its result so the root's re-executed `thread.join` resolves); the root's extent +
  `REWINDING` are then restored for its re-entry. The freeze side exports the **root's extent** (`root_sp`,
  separate because the shared active-SP word ends at the last child's). The children run *before* the root
  (rather than the interp's root-parks-on-join dispatch); this is sound because a `REWINDING` vCPU
  **reloads** its recorded side effects, so the serialization order can't change the result (§12.6).
  Pinned by `durable_multivcpu_jit`'s `jit_thaws_its_own_multivcpu_freeze` (JIT freeze → JIT thaw on an
  advanced clock reproduces the uninterrupted result — reloads, not re-issues) and
  `interp_frozen_multivcpu_thaws_on_the_jit` (cross-backend: an interp-frozen domain thaws on the JIT).

Scope mirrors the interp's: flat (root-spawned) children, no nested spawns, no child-owned fibers.

##### Slice 3.4 — finish the multi-vCPU scope (nested spawns + child-owned fibers) (design)

Slices 3.2/3.3 left two asterisks on multi-vCPU durable: **(1) child-owned fibers** (a spawned child
creates/owns `cont.*` fibers) and **(2) nested spawns** (a child itself calls `thread.spawn`). This
slice lifts both, on both backends, keeping the byte-identical cross-backend artifact invariant.

**The structural fact that scopes the work.** The fiber registry / `SharedFiberTable`, the vCPU-context
allocator, and the fiber-slot allocator are all **domain-shared**. A child's `cont.new` fibers land in
the *same* parked set the root's `freeze_drive` walks (`take_parked_for_freeze` is owner-agnostic, keyed
by slot), and a grandchild's context/task-id come from the same domain-global allocators. So a large part
of "child-owned fibers" is *already handled*, and grandchild context/task assignment composes for any
depth. The genuine gaps are narrow:

- **Child-owned fibers — missing:** (interp) a child parked *mid-`cont.resume`* at the freeze instant
  isn't driven into shadow form — the per-vCPU control-word swap in `dispatch` is gated on
  `cur == ROOT_FIBER`, and a spawned vCPU never runs `freeze_drive`; and the freeze block **assigns**
  `host.frozen_fibers = …` (clobbering) where it must **extend**. (JIT) `run_child_inline` runs no
  per-child `freeze_drive`, and the root's drive already ran (before the deferred children), so a fiber a
  child parks is left un-flattened and dropped from the residue. *No snapshot format change* — the fiber
  residue is owner-agnostic; only *who produces* it changes. Thaw is free once freeze emits the residue
  (fibers re-seed densely by slot before any vCPU re-enters).
- **Nested spawns — missing:** `FrozenVCpu` carries no owner, so thaw can't rebuild the join-table
  topology → add a **`parent_task`** field (root's direct children = 0) and bump snapshot
  `FORMAT_VERSION` 3→4 (the one format change in this slice). (JIT) `drive_frozen_spawns` one-shot-drains
  `pending_spawns`, missing a grandchild spawned during a child's inline run → **loop-drain until
  empty**, stamping each grandchild's `parent_task`. Reconcile the join-table model: the interp uses
  **per-vCPU** `threads` (handle = index in the spawning vCPU's table) while the JIT uses one **global**
  `cells` — identical for flat spawns, divergent once nested, so the JIT gains **per-vCPU handle
  namespaces on the durable single-worker path** to keep handle values byte-identical. Thaw groups the
  seed by `parent_task`, processes parents-before-children, and rebuilds each parent's table.

**Staging (interp-oracle-first per stage, cross-backend byte-identity test at each) — ALL DONE:**
- **A — child-owned fibers, interp (DONE):** every vCPU runs its **own** `freeze_drive` (the root's runs
  before the children exist, so it can't flatten a child's fiber); the per-vCPU residue now **extends**
  the shared host list instead of clobbering it. No format bump. (`multivcpu::child_owns_fiber_…`.)
- **B — child-owned fibers, JIT + cross-backend (DONE):** per-child `freeze_drive` in `run_child_inline`
  (the child's runtime is `set_durable_env`-armed so the driver's `Complete` arm records residue),
  drained into the run residue. (`durable_multivcpu_jit::jit_freezes_and_thaws_a_child_owned_fiber_…`.)
- **C — nested spawns, format v4 + interp (DONE):** `FrozenVCpu.parent_task`; `FORMAT_VERSION` 3→4;
  stamp `parent_task` at `thread.spawn`; thaw re-attach rebuilt **parent-first** with per-parent join
  tables (a `BTreeMap<task, VCpu>`, appending each child's handle into its parent's table in spawn
  order). (`multivcpu::nested_spawn_tree_…` + `roundtrip::nested_spawn_tree_…through_the_codec`.)
- **D — nested spawns, JIT + cross-backend (DONE):** the JIT durable path gained **per-vCPU join
  tables** (`Domain::dchildren`, keyed by spawning task, routed by `cur_task`) so a grandchild's guest
  handle is its index in its *parent's* table — byte-identical to the interp. `drive_frozen_spawns`
  **loop-drains** `pending_spawns` (a grandchild deferred during a child's inline run is caught on the
  next BFS batch — matching the interp's runnable order), and a global monotonic `next_task` matches the
  interp's task ids. **Thaw runs children in *descending* task order (children before parents)** so a
  parent's re-executed `thread.join` finds an already-completed child — the JIT can't park-and-resume a
  parent on the single worker (the interp parks it); a `REWINDING` vCPU reloads its effects, so the
  order can't change the result. (`durable_multivcpu_jit::jit_freezes_and_thaws_a_nested_tree_…`.)

The durable path stays strictly single-worker (writers run inline on one OS thread), so no new loom
seam (re-verified). **Out of scope (needs Phase-4 STW):** a *concurrent* mid-run freeze where a grandchild is
mid-compute on its own OS thread (the trigger flips only the running vCPU's word); recycled-context
nested freeze; and a child blocked in a host `Blocking.work` at the freeze instant. This slice targets
the deterministic single-worker paths (freeze-from-start and `arm_freeze_after` at a fiber safepoint).

##### Phase 4 Slice A — back-edge polls + bounded-latency async STW freeze (design)

Closes the R6 latency caveat and the R10 control-word concurrency seam: today a freeze only lands at
*may-suspend* safepoints (`call.cap`/`cont.resume`/`suspend`), so a vCPU in a **poll-free compute loop**
never reaches a safepoint and the freeze hangs; and the freeze run is only safe because it is forced
**single-worker**. This slice adds polls a compute loop can't skip, plus the multi-worker→single-worker
quiesce handshake for a true async stop-the-world.

**Poll mechanism (in the IR transform, not codegen).** `temen-durable`'s `transform_func` emits a
state-word check at every **loop back-edge** (target block id ≤ source — the reducible back-edge
heuristic; irreducible CFGs fall back to all branch terminators) + extends the function-entry prologue
to unwind on `UNWINDING` (not just `REWINDING`). This is the same observe-and-unwind it already emits
after a may-suspend op, at a new site. **IR-level, not per-backend codegen** — so both backends compile
the *same* poll and the byte-identical-artifact invariant (R11) holds automatically, and it stays +0
TCB (vs. putting freeze-relevant control flow into Cranelift lowering). It reads the **per-context state
word** at `STATE_OFF` (already in-window, per-context, snapshot-captured) — *not* the §5 epoch cell
(that traps rather than unwinds and isn't per-context); the epoch cell stays the *promptness* nudge. A
back-edge poll has no in-flight call to reload, so each instrumented back-edge gets a **new resume id**
whose live set is the target block's edge-args (spilled on unwind, reloaded on rewind → jump to the
loop header). Frame format unchanged ⇒ **no `FORMAT_VERSION` bump**. NORMAL-inert: a not-taken,
perfectly-predicted branch whose only cost is the state-word load.

**STW protocol (the R10 loom seam).** A new `request_freeze` controller writes `UNWINDING` to **every**
live per-context state word (vs. `arm_freeze_after`, which flips only the running vCPU's) + sets the
epoch cell so busy JIT OS threads reach their next poll and parked vCPUs re-check. Each worker observes
it at a back-edge, unwinds its native stack into its own in-window shadow region, and parks at base.
The only truly-shared control word is the active shadow-SP (`SHADOW_SP_OFF`); during a multi-worker
quiesce, concurrent workers swapping their context's SP in/out of it need a **lock/atomic** (the new
loom obligation) — strictly **gated to `workers > 1`**, a no-op fast path at `workers == 1` so every
existing deterministic path stays byte-identical. *(4A.5 retires this shared word — and its lock —
by giving each context its **own** shadow-SP word in its own region; see the per-context shadow-SP
design below.)* After all vCPUs quiesce (join barrier), a single
coordinator runs the **existing** freeze-drive/residue/flatten machinery (untouched — it already
assumes single-worker). Residue is **canonically sorted** (ascending context/task) before serialize, so
the quiesce *order* (which races) can't change the artifact (§12.6 canonical invariant preserved).

**Payoff — activates already-shipped future-proofing:** a mid-run async STW after some children have
finished + recycled their contexts produces the first **sparse** residue (exercising the gap-tolerant
thaw / `seed_vcpu_mask`), and freezing a root whose children are **genuinely concurrent OS threads**
mid-compute is the first real concurrent multi-vCPU freeze (vs. the deferred single-worker emulation).

**Staging (interp-oracle-first):** 4A.1 single-vCPU compute-loop freeze via a back-edge poll (interp,
ticked deterministically like `arm_freeze_after`) — *proves the core*; 4A.2 JIT parity (the IR poll
compiles for free → byte-identical artifact); 4A.3 async `request_freeze` (single-vCPU); **4A.4
multi-worker quiesce + active-SP swap sync (LOOM)**; 4A.5 concurrent multi-vCPU STW freeze, JIT — via
**per-context shadow-SP** (`FORMAT_VERSION` 4→5; retires the 4A.4 shared-SP lock; design subsection
below) (LOOM); 4A.6 recycled-context async freeze (sparse-residue payoff); 4A.7 parked-vCPU /
`Blocking.work` latency
(narrows R6/R2 — freeze refuses on an in-flight `Blocking` call; full offload-cancellation deferred).

> **Retired (#1867):** this describes the carve path (a nested child run inside `instantiate`),
> deleted in #1867 (INVARIANTS #13, 2026-09-29). The detached equivalent is `FrozenDetached`'s
> completed-result residue (§4, "Detached children — completed-result residue (v23)").

**A finished, unjoined §14 child on the JIT (#1692).** A durable JIT child runs synchronously inside
`instantiate`, and the JIT used to record it only if it unwound. A child that finished before the cut
but was not yet joined left nothing behind, so the thawed parent's `join` read 0. Records are now
taken when the parent unwinds (`Nursery::freeze_unjoined`), for every unjoined durable child: one that
unwound is re-attached as before, and one that finished carries `completed_result`, which the thaw
seeds into the parent's join slot without re-running the child, as the interpreter does. The field
crosses `temen-run`'s embedder path both ways, so such residue is no longer refused there. A child that
traps under an inherited freeze no longer counts as unwound: it finished, with its trap. Pinned by
`durable_nesting_jit.rs::jit_freeze_carries_a_finished_unjoined_childs_result`.

**A trapped child's outcome rides the artifact (#1674, v31).** A child's `join` outcome is its value
*or its trap*: `join` answers a finished child's trap as `(trap code, 0)` (#2066; it re-raised the
trap in the parent when this landed). `completed_result` on `FrozenNested` and `FrozenDetached` now
carries either, so a child that finished with a trap before the cut rides the freeze like one that
finished cleanly, and the thawed parent's `join` answers the same trap. On the wire the outcome is `0` none | `1` + value | `2` + the trap's code. `Trap::code` is the one
stable numbering, shared with the JIT's trap cell (`TrapKind`, `Exit` as `7 | code << 32`). This retires
the interpreter's `ChildTrapped` decline cause and the JIT's fail-closed `ThreadFault` for the same shape.
(A `thread.spawn` thread has no such state: its trap tears down the whole domain on both engines.) Pinned
by the detached round trip in `temen-snapshot/tests/roundtrip.rs` and `trap_code_tests`; the end-to-end
pins over the carve placement went with it (#1867).

**A request that races the run's end (4A.3, #1748).** `request_freeze` and the run's `retire` exclude
each other through the controller's `base` word (a request holds `STORING` across its store; retire
waits it out), so the store only ever lands in a live window, and a request after the run ended is a
no-op. A request can still land after the root's **last poll** but before retire. The root then returned
or trapped without unwinding, so nothing froze, yet the window's state word reads `UNWINDING`. Retire
detects this: the request landed, and the root's shadow-SP never left its frame base (an unwinding
root spills at least its entry frame). In that case it resets the word to `NORMAL`, so the run reads
as the uninterrupted one it was. It does this only when the root is the last live vCPU: a concurrent
child may have seen the mark and be mid-unwind, and flipping the word under it would resume it on
placeholder values. Pinned by `durable_backedge_jit.rs::a_freeze_request_the_root_never_polled_leaves_the_run_unfrozen`
and `temen-jit`'s `freeze_controller_tests`.

**Status:** 4A.1–4A.5 + follow-ups **A** and **B.1** + the **blocked-in-`thread.join` freeze** + **B.2**
(full nested concurrent spawns) + the **blocked-in-`thread.wait` freeze** (bounded + fail-closed) +
**B.1′** (concurrent child-fiber *mid-resume-chain*, verified) are **landed and merged to main**
(all-platform CI green; the `claude/durable-next-slices-tracker` branch is fully merged — every
durable suite lives in the main tree). The former remaining queue has landed too: the **`atomic.wait`
thaw fail-closed lift** (concurrent-thaw rework — stages 1–3 all LANDED under *"Concurrent thaw"*
below; `durable_concurrent_jit.rs`) and **4A.6 / 4A.7** (`temen-durable/tests/vcpu_recycle.rs`; the
`Blocking` fail-closed, both backends) — details in the *"Phase 4 Slice A.5 — per-context
shadow-SP"* follow-up notes below.

**Out of scope (separate Phase-4 items):** handle hardening (drainable non-durable bindings — **since
landed** as its own slice: `Host::drain_non_durable`, §12.5 / the phase tracker), CoW clone,
full `Blocking.work` offload cancellation (R2), `SharedRegion` consistent-cut (R4).

##### Phase 4 Slice A.5 design — per-context shadow-SP (retires the shared-SP lock)

4A.4 shipped the **shared** active shadow-SP (`SHADOW_SP_OFF`, window offset 8) guarded by a
`workers > 1` lock during the quiesce swap: it keeps one shared word correct under concurrency by
*serializing* access to it. 4A.5 takes the other branch — it **removes the shared word** instead of
serializing it. Each context gets its **own** shadow-SP, so concurrent children never touch a common
location, the hot-path lock disappears, and the race is dissolved by construction rather than guarded.

*Why a shared word existed at all.* The durable transform emits every spill/reload against the fixed
offset `SHADOW_SP_OFF`, and the runtime makes that one word mean "the running context's SP" by
**swapping** it in/out of the window per dispatch (the R10 single-worker mitigation). That swap is
correct only single-threaded — one context dispatched at a time; concurrent OS-thread children would
each want offset 8 to be *theirs* at once. The per-child shadow *regions* already exist
(`shadow_region_base(ctx)` gives each context a disjoint slice of the reserve); **only the SP *word* is
shared.** The fix relocates each context's SP word into its own region so the transform addresses *its*
SP, never a global one.

- **Where the SP lives (the format change).** Move the SP word from the global `SHADOW_SP_OFF` = 8 to a
  **per-context slot** — e.g. the first 8 bytes of each context's region — with that region's frames
  starting after it. The reserve's global `[0, 64)` header keeps `STATE_OFF`/`ARM_*`; offset 8 is
  retired as the active-SP word. This changes the artifact's window image ⇒ **`FORMAT_VERSION` 4 → 5**,
  applied **uniformly** (single-worker, concurrent, both backends) so the new format stays byte-identical
  cross-backend (R11) and concurrent-vs-single-worker — just not to v4 (a one-time bump).

- **How the transform finds it (the TLS question).** The spill/reload must compute "my context's region
  base" from compiled code. That needs a *runtime-private per-context identity*. We **do** have a
  per-vCPU TLS register (`vcpu.tls.get/set`, §12), implemented consistently on both backends — but it is
  **guest-overwritable** (`vcpu.tls.set`), so it cannot back the shadow-SP: a guest could clobber it and
  corrupt/escape its own shadow stack (a TCB regression). So 4A.5 adds a **sibling runtime-private
  register** — the same per-OS-thread thread-local mechanism as `vcpu_tls`, **seeded by the runtime** per
  dispatch / per child, with **no guest write op** — holding the active context's region base (or its
  dense id, from which the base is derived). The transform lowers the SP access as `[ctx_base + SP_SLOT]`
  where `ctx_base` is read from this register. Both backends resolve it identically: JIT via the
  thread-local (a baked thunk, paid only on the *cold* unwind/rewind path); interp via its dispatch
  state. It stays **IR-level, not per-backend codegen**, so the byte-identical-artifact invariant (R11)
  holds automatically and it remains +0 TCB.

- **What it retires.** With per-context SP there is no shared active-SP word, so the 4A.4 `workers > 1`
  swap-lock is **unnecessary on the unwind path** — concurrent children spill into disjoint SPs with zero
  coordination. The quiesce primitive collapses to its **join** role: `request_freeze` flips every
  context's state word; each worker self-unwinds into its own region+SP at its next back-edge poll and
  parks at base; the coordinator waits on the existing **join barrier** (the loom-verified 4A.4 handshake)
  before running the **untouched** single-worker freeze-drive/residue/flatten machinery. The loom
  obligation narrows from "swap-exclusion + join" to just the join handshake.

- **Staging within 4A.5.** *(i)* introduce the runtime-private per-context register + migrate the durable
  SP to per-context storage on **both** backends; bump `FORMAT_VERSION` 4 → 5; keep single-worker
  freeze/thaw + the `durable_jit` cross-backend fuzz green (**pure refactor + format change, no
  concurrency yet** — fully testable single-worker). *(ii)* spawn real concurrent children on the
  async-STW entry, each self-unwinding into its own SP; coordinator joins via the barrier → existing
  freeze-drive. *(iii)* loom the join; two-concurrent-children byte-identical-to-single-worker test under
  a deterministic trigger; `request_freeze` round-trip; cross-backend.

**Progress (stage i).** *Landed:* (a) the `durable.shadow_base` IR op + a runtime-private per-OS-thread
register (`temen-jit`'s `durable_shadow`, the interp's `run_inner`), mirroring `vcpu.tls.get` but with no
guest write op; (b) a **byte-identical bridge** — the durable transform reads the active context's
shadow-SP **word address** from that register at all four SP sites (dispatch / unwind check / unwind
spill / arm) instead of `ConstI64(SHADOW_SP_OFF)`, with the register still resolving to the shared
`SHADOW_SP_OFF` (= 8), so artifacts are unchanged. This proves the transform → register → both-backends
path end-to-end. (c) **Relocation + format bump landed** — each context's shadow-SP word now lives at
`shadow_region_base(ctx) + 0` (frames at `+8`), `durable.shadow_base` returns that region base on all
three engines (tree-walker, bytecode, Cranelift JIT), the legacy global `SHADOW_SP_OFF` is retired, and
`FORMAT_VERSION` is bumped 4 → 5. Cross-backend byte-identity (`durable_jit`) + every durable suite
green. Stage (i) is **done**; stages (ii)–(iii) (real concurrent children + the coordinator wait —
shipped as `run_inner`'s `join_all`, with the loom-verified barrier retained `cfg(loom)`-only) have
**since landed too** — see the stage-(ii) follow-up notes below. The
original site map is retained below for reference:

- **Layout.** Put each context's SP word at **`shadow_region_base(ctx) + 0`** (the region's first 8
  bytes); frames follow at `+ 8`, so `SHADOW_SP_OFF` (global offset 8) is retired. The transform is
  layout-agnostic: `durable.shadow_base` returns `shadow_region_base(active ctx)` and the SP word is at
  `+0`, so no within-region stride constant leaks into `temen-durable`. Empty extent = `region_base + 8`.
- **Register value.** Flip `durable.shadow_base` from `SHADOW_SP_OFF` to `shadow_region_base(active
  ctx)`. *Interp:* resolve in `run_inner` from `(cur == ROOT_FIBER ? vcpu_ctx : cur + 1)` (both in
  scope) — no seed needed. *JIT:* `durable_shadow::seed(region_base)` at each point the active context
  changes — vCPU/child entry (`os_thread_rt`), the dispatch boundary, and both edges of the `fiber_rt`
  resume swap.
- **SP word storage (retarget the existing helpers, +8 init).** Give `durable_get_sp`/`durable_set_sp`
  (interp `Mem`) and `read_shadow_sp`/`write_shadow_sp` (`fiber_rt`) a `region_base` parameter →
  `window[region_base + 0]` (was the fixed offset 8); each call site already knows its context's region
  (`shadow_switch` out/in ctx, the `fiber_rt` resumer/slot, `os_thread_rt` `p.ctx`, the root). Shift
  every SP **init** from `shadow_region_base(ctx)` to `+ 8` (interp `root_shadow_sp` 4644/4707, registry
  `shadow`/`saved_sp` seeds, child `root_shadow_sp` 6004, the `4839` reset; JIT `AtomicU64` 371,
  `root_shadow_sp` 538, `RunSeed::root_sp` (temen-jit lib.rs, #3024; was `thaw_root_sp`), `os_thread_rt` 825), and the **"spilled?" extent
  checks** (e.g. `fiber_rt` `flat_sp > fiber_region_base(slot)` → `+ 8`).
- **Helpers / format.** `init_durable_window` writes the root SP word at `window[SHADOW_BASE] =
  SHADOW_BASE + 8` (offset 8 unused). `temen-snapshot`'s `SHADOW_BASE` residue defaults (root_sp, the
  empty-section path) → `SHADOW_BASE + 8`. Bump `FORMAT_VERSION` 4 → 5. Guard with the `durable_jit`
  cross-backend fuzz (byte-identical interp↔JIT) — the all-or-nothing oracle for this step.

**Stage (ii) — concurrent multi-vCPU STW freeze (JIT). LANDED.** With per-context SP landed, children
unwind *concurrently* into disjoint region words with no shared scratch and no lock. A new entry
(`..._durable_mv_interruptible`) engages the concurrent path; `thread_spawn` reserves a per-context
shadow context for a durable child spawned during NORMAL; `run_child` seeds the durable shadow-base
register and, on a freeze-unwind (UNWINDING + spilled past its frame base), records the child's
`FrozenVCpu` residue. **`join_all` is the coordinator-wait** — the per-context relocation made the 4A.4
barrier's serialization unnecessary, so each child's freeze-unwind simply completes its OS thread and
`join_all` blocks until all have; the concurrent residue is then drained (after the join) so the
snapshot sees a fully-quiesced window. The quiesce barrier is retained as a loom-verified primitive.
Pinned by `crates/temen/tests/durable_concurrent_jit.rs`: a root + two children all freeze mid-loop under
an async `request_freeze` and the thaw reproduces the result (each total in its own guest-memory slot, so
the round-trip is robust to which context froze when). The tests use a **spawn-before-freeze handshake**
(the root signals via a host fn once children are spawned; the controller requests the freeze only then)
— otherwise the async freeze fires before the root's `thread.spawn`s and the children are *deferred* to
the single-worker path. (That handshake also surfaced a real bug, since fixed: a concurrent child never
initialised its region's shadow-SP word, so on a freeze it spilled over the reserve header — `run_child`
now seeds it to the frame base.)

*Follow-up A — `thread.join` result across a concurrent freeze (LANDED).* A concurrent child that
finishes *before* the freeze point delivers its result to the host-side Done cell, which the snapshot
doesn't capture, so the root's later (post-freeze) `thread.join` couldn't resolve on thaw. Now
`run_child` records every completed concurrent child; on a freeze the coordinator turns them into
`completed_result` `FrozenVCpu` residue (`FORMAT_VERSION` 5→6), and the thaw delivers each result into
the spawner's join table **without re-running** the child (its effects are already in the snapshot).
Each record carries its join slot (#1685, `FORMAT_VERSION` 33), so only children still **unjoined** ride,
and the thaw seeds each handle at its slot rather than by push. The single-worker paths (the interpreter,
the JIT's deferred children) record them too: a child that ran to a genuine finish under the freeze —
its own region empty — is completed, not frozen, and is never re-run on thaw. Pinned by
`concurrent_join_result_survives_a_freeze_before_the_join` and `temen/tests/durable_join_slots.rs`.

*Follow-up B.1 — concurrent child owns fibers (LANDED).* `run_child` now arms the child's fiber runtime
durable (`set_durable_env`) and, on a freeze-unwind, runs its own `freeze_drive` over its parked fibers
(the concurrent mirror of `run_child_inline`'s), draining the residue into the domain accumulator
(collected after `join_all`). Pinned by `concurrent_child_owns_fiber_through_freeze_thaw`. **Scope:** this
covers a child whose fiber is **cleanly parked** at the freeze point (the test's signal-after-park
handshake).

*Follow-up B.1′ — concurrent child-fiber caught mid-resume-chain (LANDED).* The harder interleaving — a
freeze that lands while the child's fiber is still **active on the resume chain** (not yet suspended) —
is now verified on the concurrent path. The existing machinery already covered it: when the resumed
fiber unwinds under `UNWINDING`, the fiber runtime's `cont.resume` return path records it as active-chain
residue (the same `rt.frozen` path slice 3.2 uses for the root), the child unwinds at its `cont.resume`
re-issue safepoint, and the thaw re-issues that resume to re-enter the fiber, which rewinds to its
in-flight point and runs forward. No code change was needed — it was a verification gap. Pinned
deterministically by `concurrent_child_owns_active_chain_fiber_through_freeze_thaw`: the **fiber itself**
drives the spawn-before-freeze handshake (it signals from inside the chain, then loops `K`), so the async
freeze reliably lands mid-fiber with the child blocked in `cont.resume`; the thaw reproduces the
uninterrupted `K` (root) and `2K` (child's loop + the fiber's own `K`-loop total it suspends). B.1 now
asserts only its *parked* shape and defers the active shape to this test.

*Follow-up B.2 — nested concurrent spawns (done).* A *concurrent* child that itself `thread.spawn`s a
grandchild attributes the grandchild's `parent_task` via a **per-OS-thread spawning-task source**
(`CONCURRENT_SPAWN_TASK`, seeded to the child's task in `run_child`, read in `thread_spawn`) — *not* the
shared `Domain::cur_task`, which only the single-worker inline/thaw paths maintain and which would race
across concurrent spawners. The earlier `IN_CONCURRENT_CHILD` fail-closed guard is retired. During NORMAL
the nested spawn/join resolves through the flat global thread table (dense global handles); on a freeze
each level self-unwinds into its own per-context region and records a `FrozenVCpu` with the correct
`parent_task`, and the thaw's per-parent rebuild (slice 3.4) reconstructs the topology and runs the tree
in descending-task order so each `thread.join` resolves. Pinned by
`nested_concurrent_spawn_returns_grandchild_value` (NORMAL, returns the grandchild's 42 through both
joins) and `nested_concurrent_tree_freezes_and_thaws` (root → child → grandchild, all real OS threads,
caught mid-flight; the grandchild drives the spawn-before-freeze handshake; the thaw reproduces
`K`/`2K`/`3K`). Deferred nested spawns (slice 3.4) and concurrent *flat* spawns already worked.

**Freezing a vCPU blocked in `thread.join` — done.** `thread.join` is now a may-suspend re-issue
safepoint: `compute_may_suspend` counts it (so a "spawn then join" root is instrumented), the transform
classifies it as `SuspendKind::ThreadJoin`, and the `thread_join` runtime thunk
now returns on observing `UNWINDING` so a vCPU **parked in the join** unwinds at the trailing safepoint
rather than blocking the stop-the-world freeze. Like a host call (#1672) the join's frame carries the
re-issue word (#1685): a join the freeze ended — the thunk returned without a result, or took the
placeholder of a child that itself unwound — is re-issued on thaw against the re-spawned child, which
replays its own side effects on its rewind (§12.6); a join that took a child's **real** result reloads it,
since that child is not re-run. On a re-issue, because the join has no
in-thread callee to flip the state word (the child rewinds as a *separate* vCPU and the thaw driver
resets the word to `REWINDING` afterward), the join is the globally-deepest frozen frame on its own
thread, so — like a leaf — it flips the state to `NORMAL` itself before re-issuing. Pinned by
`concurrent_freeze_while_root_blocked_in_join` (root parks in the join; the child drives the
spawn-before-freeze handshake so the freeze lands while the root is blocked). Both the running-root path
(follow-up A) and the blocked-root path are covered.

**Freezing a vCPU blocked in `thread.wait` — done (bounded + fail-closed).** The futex `atomic.wait` is
now a may-suspend re-issue safepoint, mirroring `thread.join`: `compute_may_suspend` counts `MemoryWait`,
the transform classifies it as `SuspendKind::MemoryWait` (re-issued on thaw — reload `addr`/`expected`/
`timeout`, flip the state word to `NORMAL`, re-execute), and the `thread_wait` thunk returns on observing
`UNWINDING` (the same `window_is_unwinding` trick the join thunk uses) so a vCPU parked in a futex wait
unwinds at the trailing safepoint instead of hanging the stop-the-world freeze. **Before this, a freeze
requested while any vCPU was parked in a wait would deadlock `join_all`** — the parked thread only woke on
notify / timeout / kill. *Thaw* re-checks the value: a wake that landed as a value change (in the
snapshot, or replayed by another re-run vCPU) resolves the re-issued wait immediately with
`WAIT_NOT_EQUAL` — no re-park, no notifier. A re-issue that would still *park* can't be satisfied on the
single-worker thaw (no concurrent notifier), so it **fails closed** with `ThreadFault` (matching the
interp, which surfaces a guest wait/join-deadlock as `Trap::ThreadFault`) via a `Domain.thawing` flag,
rather than deadlocking. Pinned by `concurrent_freeze_while_root_blocked_in_wait_thaws_when_value_changed`
(child changes the value without notifying → thaw resolves `NOT_EQUAL`) and
`…_fails_closed_on_thaw` (value unchanged → thaw traps `ThreadFault`). **Lifting the fail-closed** — a
re-park resolvable only by reordering — needs the concurrent-thaw rework below.

**A wait that completed before the cut keeps its status (#1769).** Re-issuing every frozen wait
was right only for a wait the freeze itself ended. A wait that had already completed (woken by a
notify, not-equal, or timed out) and was frozen before the guest read its status lost that status. Its
re-issue re-checked the value, so a notify that changed nothing re-parked it with its notifier spent:
the thawed run spun out of fuel or deadlocked where the uninterrupted one finished. Now:
- every engine returns `WAIT_FROZEN` (`-1`, `temen_ir::durable_abi`) when a freeze, not the wait's
  own event, ends a wait. That covers the interpreter's freeze re-admit and fiber flatten, the bytecode
  fiber flatten, and the JIT vCPU park and fiber-wait poll. No guest observes it, because the trailing
  poll unwinds first;
- the `MemoryWait` point spills its status with the frame. Its thaw arm delivers any other status as
  it was, and branches to a re-issue block (appended after the trap block, so no index moves) only for
  `WAIT_FROZEN`.

Porting it exposed a bytecode gap. Its `shadow_switch` carried no thaw phase and had no per-fiber
re-arm, so a thawed fiber first claimed after the root's rewind started fresh and orphaned its spilled
frame. It now carries both, as the tree-walker's does. Pinned by
`bytecode_durable_fibers_freeze.rs::a_wait_woken_by_a_notify_that_changed_nothing_keeps_its_wake_across_a_thaw`
(both engines thaw to 100; `OutOfFuel` if the arm always re-issues, or if bytecode lacks the re-arm).

#### Concurrent thaw — design + staging (lifts the `atomic.wait` fail-closed)

*Why the current thaw can't satisfy a re-parking wait.* `thaw_reattach_and_run` runs the frozen vCPUs
**inline on one worker**, each rewound to completion before the next, in descending-task order. That is
correct for everything *except* a wait that must re-park: an inline waiter has no concurrent vCPU to
`notify` it, so it would deadlock — hence the fail-closed. Resolving it needs the waiter and its notifier
to run **concurrently**, re-synchronizing through the real domain futex exactly as on a fresh run.

*The blocker: the shared global state word.* The durable state word lives at a **single global window
offset** (`STATE_OFF = 0`) — the prologue reads it (`REWINDING` ⇒ rewind-dispatch), every poll reads it
(`UNWINDING` ⇒ unwind), and a re-issue writes it (`NORMAL`). The interp runs single-worker and
*multiplexes* each vCPU's `dstate` through that one word (swapped in when the vCPU runs, saved back when
it yields). The JIT could spawn the frozen vCPUs as real OS threads, but they would **race on the one
word**: vCPU A finishing its rewind flips the global word to `NORMAL` while vCPU B is still rewinding (B
then skips its rewind), and a forward vCPU calling a function would have the callee's prologue read
another vCPU's `REWINDING` and spuriously rewind. So concurrent rewind is impossible while the state word
is global. (The shadow-**SP** word was already relocated per-context in 4A.5 stage i — `shadow_switch`
keeps each context's SP in its own region — and concurrent *freeze* works because all contexts unwind on
the *same* global `UNWINDING` simultaneously; only thaw needs *independent* per-context state.)

*The fix: a per-context thaw-state word (region-relative).* Move the state word from `ConstI64(STATE_OFF)`
to a **shadow-base-relative** load in the transform, so each context reads/writes the state word in *its
own* region (mirroring the SP word). Then each vCPU rewinds against its own word with no cross-talk, and
the JIT can run them as concurrent OS threads. This is the only IR change; because the transform is
**shared**, both backends pick it up — the interp's per-vCPU `dstate` then lives directly in its region
word (its multiplex/`shadow_switch` swap of the state word simplifies away), and cross-backend artifact
equality is preserved at freeze time (the per-context word holds the same value the global word did). It
is a **snapshot-format change** (the state byte moves out of offset 0 into the regions) ⇒ `FORMAT_VERSION`
bump + regenerate the cross-backend equality fixtures. The global `UNWINDING` freeze-trigger can stay a
broadcast (the concurrent-freeze coordinator already visits every live context), or fold into the
per-context word set on all contexts at once — TBD in stage 1.

*Staging (each stage independently lands + tests green):*
1. **Per-context thaw-state relocation (LANDED).** The durable state word is split: the **freeze** state
   (`UNWINDING`) stays at the single global `STATE_OFF` — a freeze is genuinely stop-the-world, so one word
   is the natural broadcast every poll reads (the arm trigger / `request_freeze` are unchanged) — while the
   **thaw** state (`REWINDING`/`NORMAL`) moves *per-context*, into each region at `STATE_IN_REGION_OFF` (8,
   just past the in-region shadow-SP word), addressed via `durable.shadow_base` like the SP word. Each frozen
   vCPU now rewinds against its **own** thaw word, so one finishing (flipping its word to `NORMAL`) can't
   disturb a sibling still `REWINDING` — the prerequisite stage 2 needs to run rewinds concurrently. The
   *inline* serial thaw is kept (no concurrency yet); all freeze/thaw + cross-backend equality + fuzz tests
   stay green. Implementation notes:
   - *Transform:* `Bb::freeze_word_addr` (global) for the `UNWINDING` polls; `Bb::thaw_word_addr`
     (`durable.shadow_base` + `STATE_IN_REGION_OFF`) for the prologue's `REWINDING` dispatch and the
     deepest frame's `NORMAL` re-issue. (Stage 1a centralized these behind one switched helper; 1b split it
     and hardcoded per-context — no flag, git is the revert.)
   - *Layout / format:* the shadow frame-base shifts past the in-region thaw word (`REGION_HEADER_LEN` 8→16,
     8-aligned); `FORMAT_VERSION` 6→7 (a v6 artifact mis-thaws). Both backends shift identically, so
     cross-backend equality holds.
   - *Per-vCPU multiplex (interp):* `dstate` maps across the two words — `durable_load_dstate`/`store_dstate`
     route `REWINDING` to the context's region word and the freeze phases to the global word. Fiber switches
     (`shadow_switch`, and the JIT's fiber resume) **carry** the active thaw phase across the switch, so the
     globally-deepest frame's `NORMAL` flip still propagates back up a `cont.resume` chain (a resumer doesn't
     flip its own word; the carry does on the return switch).
   - *Thaw entry clears the global freeze word:* a frozen artifact left `STATE_OFF = UNWINDING`, but a thaw
     is not a freeze; the runtime (interp `drive`; the `begin_thaw` test helper / JIT driver) resets it to
     `NORMAL` so the rewinding code's polls don't re-unwind. The per-context thaw word carries the
     `REWINDING` phase instead.
2. **Concurrent JIT thaw driver (LANDED).** `thaw_reattach_and_run` now **re-spawns each frozen vCPU on
   its own OS thread** (via `run_child`, mirroring stage ii) instead of the inline serial loop: a child
   carries a `DurableChild.thaw_extent = Some(extent)` so `run_child` starts it `REWINDING` from its
   restored extent against its *own* per-context thaw word (stage 1b), concurrent with its siblings and
   the root; the root re-enters, rewinds, and `run_inner`'s `join_all` joins the children at run end. The
   `Domain.thawing` blanket fail-closed is gone — a re-issued `atomic.wait` parks on the real futex and a
   sibling's re-issued `atomic.notify` wakes it (the `concurrent_freeze_..._thaws_via_sibling_notify`
   test: a producer↔consumer pair frozen mid-rendezvous now resolves). Replacing the blanket fail-closed,
   `futex_wait` gained **peer-aware deadlock detection**: an infinite wait whose `peers_live()` (`live > 1`)
   has gone false can never be satisfied (a parked waiter can't notify itself; a wasm wait returns only on
   notify/timeout), so it fails closed with `ThreadFault` (the interp's join-deadlock) as soon as the last
   peer exits, whose exit wakes it to re-check (#2757) — general (helps fresh runs too), not thaw-specific. **Join ordering:**
   `thread_join` resolves a handle in the domain's one child table (#2043), so a concurrent child's
   nested grandchild-join routes correctly whichever vCPU joins. *Known gap:* a
   *mutual* block (two live vCPUs each waiting on the other) isn't caught by the `live`-count heuristic —
   the interp catches it via scheduler quiescence; a future cross-thread quiescence check would close it.
3. **Determinism / equivalence (LANDED).** A concurrent thaw reintroduces real interleaving; §12.6 holds:
   rewind reloads recorded side effects (deterministic, unaffected by order), and only the forward-phase
   re-issued waits/notifies interleave, re-synchronizing to the same value handoff. What landed:
   - *Mutual-block deadlock detection.* The stage-2 `live > 1` heuristic only caught a *lone* waiter (it
     missed a **mutual** block — two live vCPUs each blocked on the other). Replaced with a quiescence
     check: `futex_wait`'s `peers_live` is now `live > parked`, where `Domain.parked` counts vCPUs blocked
     in `atomic.wait` **or** `thread.join` (a `ParkGuard` RAII increments/decrements it at both park
     sites). When every live vCPU is parked (`live == parked`) no notifier can run, so the wait fails
     closed with `ThreadFault` (the interp's join-deadlock) instead of hanging — general (helps fresh runs
     too). Tests: `mutual_wait_block_fails_closed_not_hangs` (cross-wait, no notify ⇒ `ThreadFault`) and
     `mutual_rendezvous_resolves_without_false_deadlock` (cross-notify 2-way barrier ⇒ resolves; the two
     are never parked at once, so the check must not over-fire). `parked` must count **every** site a
     vCPU can block — `atomic.wait`, `thread.join`, **and `join_all`** (run teardown): a vCPU in `join_all`
     has finished its guest code and can never notify, so omitting it let a sibling that unwound (e.g.
     propagating a trap, skipping its own joins) leave a waiter seeing `live > parked` forever (a flaky
     ~1/6 hang until that was fixed).
   - *Interleaving stress (landed).* `concurrent_freeze_thaw_is_deterministic_across_interleavings`
     re-runs the multi-vCPU freeze/thaw 10× across different real OS-thread schedules, asserting the
     uninterrupted oracle each time. It reuses the unchanged `concurrent_freeze` helper (the CI hangs that
     first appeared alongside a 20× version were the mutual-block deadlock bug above, not the loop — each
     iteration's spin-wait `FreezeController` is short-lived, so looping a modest count doesn't starve a
     runner). The helper's controller is left as-is so the per-shape tests keep their proven timing.
   - *Loom model (landed).* `loom_deadlock_detection_resolves_when_last_peer_exits` model-checks the
     quiescence detection: a consumer waits with a modeled live-peer flag; the peer goes non-live + wakes
     under the futex lock; under every interleaving the consumer returns `WAIT_DEADLOCK`, never blocking
     the model. (A loom-only check mirrors the real build's timed re-check, which loom's no-timeout model
     can't poll.)
   - *Remaining follow-up:* a **generated** random multi-vCPU module generator (vs. today's hand-written
     shapes) for deeper fuzz coverage, and the pure join↔join circular-deadlock case (unlikely on a spawn
     DAG; the `live == parked` check catches every *wait*-involved deadlock today).

Original 4A map:

- **Barrier adaptation (loom-verified, but NOT the live path).** The 4A.4 `quiesce_arrive` ran `unwind`
  *under* the `quiesce` lock to serialize the (then-shared) active-SP scratch; with per-context SP that
  serialization is unnecessary, so `unwind` now runs outside the lock and the lock guards only the join.
  The O-A4 loom model is updated to per-context SP words
  (`loom_quiesce_barrier_never_hangs_with_per_context_sp`). **However**, stage (ii) ultimately chose
  `run_inner`'s existing `join_all` as the coordinator-wait (each child's freeze-unwind into its own
  region completes its OS thread; `join_all` blocks until all do), so `arm_quiesce`/`quiesce_arrive`/
  `quiesce_wait_all` are **unused in production** (`cfg(loom)`-only). They are retained as a verified
  primitive for a possible future *park-in-place* quiesce (workers that stop without ending their OS
  thread). The "Concurrent-durable entry + arming" bullet below describes that original barrier-based
  design; the shipped design uses `join_all` instead.
- **Concurrent-durable entry + arming.** A new multi-vCPU+interruptible entry (combining
  `..._durable_mv` and `..._interruptible`) calls `arm_quiesce(runners)` before any worker can observe a
  freeze, engaging `is_concurrent_durable()`. Single-worker paths stay byte-identical (`quiesce == 0`,
  lock untouched). *(2026-10-21, #2543: that flag is gone. Every durable spawn reserves a context of its
  own, controller or not, as the oracle does, and is refused `ThreadFault` when the arena has none
  free.)*
- **Concurrent children get shadow contexts + seeding.** Today `thread_spawn` only reserves a shadow
  context on the *deferred* (single-worker) path (`defer_spawn` → `reserve_vcpu_context`); the concurrent
  `run_child` path reserves none (non-durable children never freeze). For a concurrent **durable** run,
  `thread_spawn` must `reserve_vcpu_context()` for the child and `run_child` must
  `durable_shadow::seed(shadow_region_base(ctx))` before guest code (NORMAL never reads the SP word, so
  this matters only once a freeze fires).
- **Child freeze-unwind → residue → barrier.** On observing `UNWINDING` at a back-edge poll the child
  unwinds into its own region and returns the placeholder; `run_child` detects the freeze-unwind (window
  `UNWINDING` + child spilled past its frame base), records a `FrozenVCpu` (its task/parent/extent) into
  the shared residue (under the existing lock), and calls `quiesce_arrive(|| {})` — the unwind already
  happened in guest code, so the closure is empty (or records the extent). Coordinated so the child's OS
  thread still completes and joins normally for teardown.
- **Coordinator.** The root observes `UNWINDING`, unwinds, then (as coordinator) `quiesce_wait_all()` and
  runs the **existing** single-worker `freeze_drive` + residue flatten + snapshot — untouched, since by
  then every child has quiesced into its own region. Residue is canonically sorted before serialize
  (§12.6), so the quiesce order can't change the artifact.
- **Test.** Two children enter poll-free compute loops; `request_freeze` (or armed back-edge trigger on
  all) → both unwind concurrently; the artifact is **byte-identical** to the single-worker (deferred)
  freeze of the same program, and round-trips. Extend the O-A4 loom model if new shared state appears.

##### Context recycling plan (next sub-slice)

Today neither backend recycles fiber slots or vCPU contexts (they grow monotonically), so a long-lived
durable domain that churns fibers/threads eventually exhausts the `MAX_SHADOW_CTX` (~15) reserve. Lifting
that needs recycling, which is **only safe with generation-carrying handles** — a freed slot/context can
be reused, so a stale or forged handle to the old occupant must be rejected, not silently aliased to the
new one. This is a **cross-backend** change (both registries + the snapshot format), best done in its own
sequenced slice:

1. **Generation-carrying fiber handles (both backends).** Make a fiber handle `(generation, slot)` and
   validate the generation on `cont.resume`/`thread.join`-style use; bump the generation when a slot is
   freed. Carry the generation in the handle namespace (matching the loom-checked `Ownership` protocol).
   *Behavior-preserving until step 3.*
   - **[~] Interp side done.** The interp registry carries a per-slot generation (`RegState::gens`); a
     guest handle is `(generation << FIBER_GEN_SHIFT) | slot` (slot in the low 16 bits, since
     `MAX_FIBERS = 1<<16`); `cont.resume`'s `claim` rejects a generation mismatch. All generations are 0
     until step 3, so a handle is exactly its slot — byte-identical to before and to the JIT. Pinned by
     `temen-durable/tests/fiber.rs::forged_fiber_generation_is_rejected`. Cross-backend parity unaffected.
   - **[~] JIT side done.** `temen-jit`'s `fiber_rt` `cont.new` now emits `(generation << FIBER_GEN_SHIFT)
     | slot` (`generation()` of the fresh slot — 0) and `cont.resume` claims via the new generation-
     checked `Ownership::claim_gen(handle_gen)` instead of `claim` (which read the generation from the
     current word and so couldn't reject a stale handle). Behavior-preserving at generation 0
     (handle == slot); cross-backend parity verified (`durable_jit`/`durable_fibers_jit` byte-identical).
     Loom re-checked: `loom_claim_gen_is_exclusive_across_threads` (single-owner still holds — the
     generation check only *adds* a reject), plus `claim_gen_rejects_a_stale_generation` /
     `claim_gen_matches_claim_at_generation_zero`. `claim` is retained (`#[allow(dead_code)]`) as the
     ungated primitive + ABA characterization.

   With step 1 complete on both backends, **step 3** (recycle-on-finish) can wire `recycle_owned` on the
   live path: a finished slot's generation is already bumped, the handle carries it, and the claim
   rejects stale handles — so reuse is now ABA-safe. *(Resolved in step 3: the JIT freeze driver's
   `runnable_handles()` now encodes the generation and `fiber_region_base` is only ever passed a real
   resolved slot — never a raw handle — so the freeze/thaw path is generation-correct on both backends.
   The wired JIT `cont.resume` → `resolve` + `claim_gen` ABA guard is pinned end-to-end against the
   interpreter oracle by `jit_fibers.rs::{fiber_forged_generation_faults_identically,
   recycled_slot_generation_guard_agrees}`, and the recycled freeze/thaw path by the step-4 fuzz.)*
2. **[x] Snapshot format: carry generations — done, end-to-end (interp).** `FrozenFiber` (both backends)
   gains a `generation`; the freeze records it (interp `registry.generation(slot)`, JIT
   `slot.own.generation()` read before `finish` bumps it), the control section carries it (format **v2**,
   one uleb per fiber), and `seed_frozen` re-seeds at it (interp `gens[slot]`, JIT
   `Ownership::new_owned_at`) — so a thaw of a recycled fiber re-establishes the generation its guest
   handle expects. With the **mid-run freeze trigger** now in place (below), this is exercised end-to-end:
   `temen-snapshot/tests/roundtrip.rs::recycled_fiber_freeze_serialize_restore_thaw_through_the_codec`
   recycles slot 0 (fiber A finishes → generation 1), parks fiber B there, freezes mid-run, and confirms
   B is flattened + re-seeded at generation 1 and the thaw round-trips (also pinned at the codec leg by
   `fiber_residue_generation_round_trips_through_the_codec`). The JIT leg now matches (step 4): both
   backends armed-freeze the recycled fiber to a byte-identical artifact that thaws on either.
3. **[~] Recycle on finish — done, both backends.** A finished fiber's slot returns to a per-registry
   **min-heap** free list (`free`), and `cont.new` reuses the lowest free slot before growing — so the
   table is bounded by *peak concurrent* fibers, not the lifetime total, lifting the `MAX_SHADOW_CTX`
   cap to *concurrent* fibers. The reused slot keeps its bumped generation (interp keeps `gens[slot]`;
   the JIT replaces the slot's `Ownership` via `new_owned_at(gen)`), so a stale handle to the former
   occupant fails `claim`/`claim_gen` — the ABA guard from step 1. The JIT freeze driver's
   `runnable_handles()` now encodes the generation and `resolve` returns the slot index (so
   `fiber_region_base` uses the real slot, not the raw handle). Pinned by
   `recycling_reuses_a_freed_slot_with_a_bumped_generation` (interp) and the cross-backend `fiber_fuzz`
   churn differential. Two shadow-routing tests were updated so their fibers `suspend` (stay
   concurrently live) rather than return — otherwise the second fiber would reuse the first's freed
   region. *(vCPU-context recycling — a joined `thread.spawn` child's top-down context — is the sibling
   slice, now done; see "vCPU-context recycling" under slice 3.2.2 above.)*
4. **[x] Cross-backend parity + fuzz — done.** The recycled freeze/thaw leg is exercised on both
   backends, both hand-written and **fuzzed**:
   - *Pinned:* `temen/tests/durable_fibers_jit.rs::jit_and_interp_freeze_a_recycled_fiber_identically_and_thaw_on_the_jit`
     arms both backends to freeze a recycled (generation 1) parked fiber at the same safepoint,
     confirms a **byte-identical durable reserve + residue**, and **thaws the artifact on the JIT**.
   - *Fuzzed:* a recycling-churn generator (`durgen::gen_recycle_fiber_module` — recycle a slot 1..=3
     times → the real fiber lands at generation 1..=3, parked, frozen mid-run via `arm_freeze_after`)
     drives two properties: `durgen::fuzz_recycle_fiber_one` (interpreter freeze→thaw equals the
     uninterrupted run, residue carries the bumped generation) over 400 seeds in
     `durable_fuzz.rs`, and `durjit::fuzz_recycle_fiber_one_xbackend` (interp/JIT armed-freeze to a
     byte-identical reserve + §12 artifact, then thaw on the JIT) over 64 seeds in `durable_jit.rs`.
     LibFuzzer targets `durable_recycle` / `durable_recycle_jit` do the heavy continuous run.

### Mid-run freeze trigger ("freeze after N safepoints") — DONE (both backends)

The freeze mechanism unwinds at the first poll that observes `UNWINDING`. The before-start harness sets
that word *before* the run, so it can only freeze at the very **first** safepoint — too early to ever
hold a recycled (generation > 0) parked fiber, which needs a prior fiber-finish (a prior safepoint).

A new **`STATE_ARMED`** state value + an **`ARM_COUNTDOWN_OFF`** window word (in the reserve's unused
`[16, 64)` gap) make the freeze land *mid-run*, deterministically: `arm_freeze_after(win, N)` writes
`ARMED` + countdown `N`; the runtime decrements the countdown at each **fiber safepoint**
(`cont.resume`/`suspend`) and, at 0, promotes the word to `UNWINDING` so that op's trailing poll begins
the freeze. `ARMED` is **transparent** to the instrumented IR — every emitted poll/prologue tests only
`UNWINDING`/`REWINDING`, so an armed run reads as `NORMAL` until promotion, and an *unarmed* run never
touches the countdown (byte-identical to before). The interpreter ticks at its per-op dispatch; the JIT
ticks in the `fiber_resume`/`fiber_suspend` thunks (`window_tick_arm`, gated on `FiberRuntime::durable`).
**Both backends count the same set — the fiber ops, routed through runtime thunks** — so an armed freeze
lands at the same safepoint on each (cross-backend parity, which the recycled round-trip test pins).
`call.cap` is deliberately **not** counted: the JIT's call.cap thunk is host-supplied (no cross-backend
choke), a call.cap freeze is already reachable at the first safepoint, and the production async trigger
covers general mid-run freeze. This also models that production path (an async controller flipping
`UNWINDING` from another OS thread, picked up at the next poll — the existing mechanism already handles
that; what was missing was a *deterministic single-threaded* way to test it). Constants are cross-checked
in `layout_abi.rs`; placement is pinned by `temen-durable/tests/freeze_trigger.rs` (arm-after-N freezes
after exactly N fiber safepoints; arming past the last runs to completion; an unarmed run is untouched).
Note this is the **deterministic test trigger**, not the bounded-latency STW story (Phase 4's back-edge
polls + `Blocking.work` cancellation — see the latency caveat); a poll-free compute loop still won't
reach a safepoint.

**Recycling status — DONE (all four steps, both backends).** Steps 1 + 3 give complete **non-durable**
slot recycling (table bounded by peak concurrent fibers, ABA-guarded by generation-carrying handles);
step 2 carries the generation through the snapshot format; the mid-run freeze trigger makes a recycled
*durable* freeze/thaw round-trip reachable; and step 4 exercises it on both backends, hand-written and
fuzzed (byte-identical artifacts). The arc is complete — no recycling follow-ups remain.

### Fiber handles are `i64` (48-bit generation) — DONE (both backends)

The fiber guest handle widened from `i32` to **`i64`**: 16-bit slot (`MAX_FIBERS = 1<<16`) + **48-bit
generation**. The ABA guard's generation field was only 16 bits while the handle was an `i32`, so a
stale handle to a slot recycled exactly a multiple of 2¹⁶ times could falsely re-match (memory-safe and
domain-local — the wrong *own* continuation — but a real violation of the "stale handles fault"
invariant, and 65536 is small for a forever-running durable service). 48 bits moves wraparound to 2⁴⁸
recycles — unreachable in practice (centuries even at 10⁶ finishes/s).

The change is a type-system change anchored at the verifier (`cont.new` yields `i64`; `cont.resume`'s
handle operand is `i64`; the `status` result stays `i32`), mirrored through **three** value-type
copies — `temen-verify`, the `temen-durable` transform's own `result_types` (used to spill/reload the
handle across suspends), and both backends' runtime/codegen — plus the `FIBER_GEN_MASK` /
`FIBER_HANDLE_GEN_MASK` widening (interp + JIT), the `FrozenFiber.generation` field (`u32`→`u64`), and
the C/LLVM on-ramps (`int64_t` handle; chibicc widens the resume handle, mirroring temen-llvm
`operand_i64`). **Snapshot format bumped to v3:** the residue generation alone is wire-compatible
(`uleb`), but a handle held live across a suspend now spills **8** bytes in the shadow stack instead of
4 — the window-image layout changed, so a v2 artifact would mis-thaw and is rejected. Covered by the
existing fiber/recycling suites (all migrated to `i64` handles): `jit_fibers`, `fiber_fuzz`,
`fiber_migrate`, `durable`/`durable_jit` recycle fuzz, the C-frontend fiber demos, and the LLVM on-ramp.

#### 3.1 implementation plan (next-session pickup)

Done: the transform recognizes the fiber ops + NORMAL-inert (PR #27, branch
`claude/durable-phase3-design`, commit `4403d41`). The remaining 3.1 slices, in order,
each a small reviewable commit on the interpreter only:

1. **[DONE] Per-fiber shadow-stack layout + shadow-SP swap — the runtime maintains the
   swap (D-fiber-cont option A), *not* the transform.** Generalizes the durable reserve from
   one shadow stack to one **per fiber/context**: context `i` owns `[SHADOW_BASE +
   i*SHADOW_STRIDE, +SHADOW_STRIDE)` within `[0, DURABLE_RESERVE)` (root = context 0; fiber
   slot `s` = context `s+1`). The *active* shadow-SP stays at the fixed `SHADOW_SP_OFF`, and
   the **interpreter's `cont.*` execution** save/restores it to/from a per-context saved slot
   on every fiber switch (`shadow_switch` in `temen-interp`, called from the `cont.resume`,
   `suspend`, and fiber base-frame `Return` arms); `cont.new` assigns the new fiber's region
   (refusing — clean `FiberFault` — if the reserve is full). A non-running context's saved-SP
   lives host-side (the root's on `VCpu::root_shadow_sp`, a fiber's in the registry's parallel
   `shadow` table); the running context's live SP is the in-window word the instrumented IR
   maintains.

   **Why option A (not "the transform emits the swap").** The switch knowledge lives in the
   runtime's resume chain. Two of the three switch points (`cont.resume`, `suspend`) are
   visible IR ops, but the third — a fiber's **base-frame `Return`** — is a `Return`
   terminator statically indistinguishable from an ordinary intra-fiber call return, so the
   transform *cannot* emit its swap; only the interp (which knows it is a base return) can.
   Emitting the resume/suspend swaps in IR would also force reconstructing the resumer chain
   in guest memory (the interp already has it). Option A handles all three points, keeps the
   transform simple, and costs only that the JIT must replicate the ~3-site swap in its own
   fiber-switch path in 3.3 (guarded by the cross-backend artifact-equality property). Cost
   acknowledged: the layout constants (`SHADOW_SP_OFF`/`SHADOW_BASE`/`DURABLE_RESERVE`) are
   now duplicated across the TCB `temen-interp` and tooling `temen-durable` — cross-checked by
   `temen-durable/tests/layout_abi.rs` so they can't drift.

   Gated on a domain-level `Host::set_durable` flag (propagated to every vCPU by `drive`), so
   a non-durable fiber run never touches the reserve. Tests: existing single-vCPU durable
   tests still pass (root = context 0); `temen/tests/durable_fibers.rs` proves two fibers get
   **distinct** regions (a host-fn probes the active shadow-SP from inside each context) and
   that a non-durable run leaves the reserve untouched. *Touched only `temen-interp` (the swap +
   region tracking) — the transform is unchanged.* The transform's shadow-overflow guard
   bounds each push by the running context's own region `[region_base, +stride)` (#1683;
   it tripped at the arena `end` before, so a context recursed past its region overwrote
   its neighbour's frames). A deeper chain traps the freeze. The stride is the module's (#1872):
   a module whose chains run deeper than the 4 KiB default declares wider regions, so a deep stack
   costs arena space rather than the freeze.

2. **[DONE] `Resume` thaw arm** (`cont.resume`, resumer side). Mirrors `SuspendKind::Propagated`'s
   re-issue, but emits `Inst::ContResume { k, arg }` (operands reloaded from the spilled slots —
   `used[k]/used[arg]` already mark them) and threads its **two** results `(status, value)` into
   the continuation; the fail-closed trap arm now applies to `Yield` only. *Touched only
   `temen-durable`.* Tested structurally (`temen-durable/tests/fiber.rs`): the instrumented module
   verifies, stays NORMAL-inert, and gains one re-issued `cont.resume` per resume point while
   `suspend` gains none (its arm is still a bare `Unreachable`). **A full thaw that re-enters a
   suspended fiber is not yet exercisable** — the re-issued resume reconstructs the fiber via the
   fiber's *own* rewind (the `Yield` re-park), which is slice 3.1.3; the round-trip test lands with
   3.1.3–5 (the fiber re-park + freeze driver + snapshot Section-2 fiber metadata).

3. **[DONE] `Yield` thaw arm — re-park** (the novel bit). On thaw of a `suspend` point the arm
   reloads the fiber's frame, pops, **flips the state word to `NORMAL`**, and **re-executes
   `suspend`** — which parks the fiber back (its current rebuilt frames) and hands `value` to
   the resumer, *not* continue forward; the re-executed suspend's result (the next resume's
   value) threads into the continuation exactly as a leaf's reloaded call.cap result does. The
   deepest-frame "flip to NORMAL" lives here (a parked fiber's `suspend` is the globally-deepest
   frozen frame), **not** in the resumer's `Resume` arm — so the resumer regains control already
   in NORMAL. *Turned out transform-only:* the interp's existing `Suspend` handler re-parks via
   the registry, and the 3.1.1 shadow-SP swap routes the SP, so no `RegFiber` change was needed.
   Tested structurally (`temen-durable/tests/fiber.rs`): both fiber arms now re-issue their op and
   the only `Unreachable` blocks left are the per-function forged-id TRAPs. **End-to-end thaw
   still needs 3.1.4–5** (a parked fiber's continuation isn't captured until the freeze driver
   flattens it into its shadow stack and the snapshot records its metadata).

4. **[DONE] Freeze driver — flatten idle parked fibers.** `VCpu::freeze_drive`, hooked into
   `dispatch` right after the root's run returns `Done` while still `UNWINDING` (the registry is
   still alive there, before `mem.take()`). It loops over `RegFiber::Parked` fibers, marking each
   `Frozen` and running its frames as a standalone unwind: the active shadow-SP is pointed at the
   fiber's region base, `cur = ROOT_FIBER` (so the fiber's base-frame return ends the sub-run, not
   a fiber-finish), and a placeholder resume value is delivered (mimicking `cont.resume`; the
   suspend's result slot is inert — the `Yield` arm redelivers it). Because the transform places
   the poll **immediately** after the `suspend`, that poll fires before any guest code runs → zero
   forward progress; the flattened shadow-SP extent is recorded in the registry's `shadow` table.
   The existing capture entry point then snapshots a window that already includes the flattened
   fibers. *Host-side driver, not escape-TCB; single-vCPU (3.1) — a fiber still on an active resume
   chain at freeze, and multi-vCPU STW, are 3.1.5/3.2 follow-ups.* Tested
   (`temen-durable/tests/fiber.rs`): a parked fiber lands a frame in its **own** region (distinct
   from the root's) and unwinds **at its suspend point** (resume id 1) — a precise zero-forward-progress check.

5. **[DONE (interp round-trip); snapshot codec follow-up] End-to-end test + fiber residue.** The
   freeze driver records each flattened fiber as a `temen_interp::FrozenFiber` (slot, entry funcref,
   data-sp, shadow-SP) and hands it back through the `Host`; `freeze_drive` leaves the active
   shadow-SP at the **root's** region so the captured window is thaw-ready. A thaw re-seeds the
   registry (`drive` recreates each as a `Pending` fiber at its dense slot, with its shadow-SP in
   the `shadow` table) and re-enters the root under `REWINDING`: the resumer re-issues
   `cont.resume`, the seeded fiber re-runs its entry → rewinds → re-parks, then forward execution
   completes. `temen-durable/tests/fiber.rs::single_fiber_freeze_thaw_round_trips` proves `freeze →
   (window + residue) → thaw ≡ uninterrupted` (107), and the `durable_fuzz` fiber property fuzzes
   it over a generated root+fiber space (varying suspend counts, live-across-suspend values,
   multi-point resume/suspend). The byte-level **Section-2 codec** (below) carries the residue
   through the real artifact too.

   **[DONE] Section-2 codec.** `temen-snapshot` now carries the fiber residue: `freeze` writes a TLV
   control section (tag 2) of `(slot, funcref, sp, shadow_sp)` per fiber — ascending slot,
   header `fiber_count`-gated, **elided when there are no fibers** so the no-fiber artifact is
   byte-identical to the pre-fiber format — and `restore` decodes it and re-seeds the `Host`
   (`set_frozen_fibers`). `temen-snapshot/tests/roundtrip.rs::fiber_freeze_serialize_restore_thaw_through_the_codec`
   drives the full round-trip through the **serialized artifact** (107) and the §12.6 canonical
   re-serialize invariant. (Per-fiber `generation` is deferred with the JIT shared-registry
   recycling work; interp slots aren't recycled, so slot alone keys the handle today.)

Then 3.2 (multi-vCPU) and 3.3 (JIT parity) as above. **Slice-1 sub-questions, now settled:**
a fiber handle maps to its region by **dense slot index × stride** (`context i = slot+1`,
base `arena.base + i*arena.stride`); the resume chain depth needs **no explicit recording**
— each fiber's saved-SP is tracked independently (registry `shadow` table + the root's
`root_shadow_sp`), so per-fiber rewind falls out. **Sizing:** the module declares the region
stride (#1872; 4 KiB by default, ~15 contexts in the test arena), and the overflow guard is
per-region (#1683), so a chain deeper than its region traps the freeze rather than corrupting a
neighbour. Regions are uniform: a context cannot borrow a sibling's unused space. **Still open:**
quota accounting.

## 13. Durable serving domains — design map (2026-07-24)

The serving-cluster build order (TODO.md, owner-agreed 2026-07-24) ends at **durable serving
domains**: freeze/thaw a domain parked in `svc.wait`, with in-flight handler parks and parked
callers, so a trapped or evicted server thaws from a snapshot instead of cold-respawning
(pairs with ISSUES.md I37). This map fixes the scope and the build order; it was written
against the as-built serve substrate (native serve loops, multi-consumer + timed `svc.wait`,
the atomic reply settle), so the inventory below is what actually exists.

### 13.1 First target: subtree-freeze-as-unit

Freeze the **server and its callers in one cut** (the §14 spawn subtree). Inside the cut,
tickets, queue entries, and completion cells are *internal data* — both endpoints of every
pending call are captured, so nothing dangles. A caller **outside** the cut parked on an
in-cut servicer gets the O10 rule (PROCESS.md): its freeze-boundary call is **re-issued on
thaw**; idempotence is the personality's problem. The reverse cross-cut (an in-cut caller
parked on an out-of-cut servicer) is the same rule from the other side.

### 13.2 Inventory — what a serving freeze must capture

| state | where it lives today | capturability |
|---|---|---|
| Inbound queue + completion cells + ticket counter | `Host::{svc_queue, svc_results, svc_next_ticket}` — plain data | serialize as-is (new snapshot section; tickets are cut-internal under 13.1) |
| `svc.wait`-parked consumers (incl. timed) | scheduler `svc_waiters` (+ `svc_timers`) — but the frame was **rewound at the park** | **trivially durable: re-execution is the recovery.** Thaw marks them runnable; the re-executed `svc.wait` re-drains or re-parks (a timed wait re-arms — the documented "at least" semantics). No waiter capture needed |
| In-flight handler fibers, running | ordinary fiber state | already covered by the §12.8 fiber flatten |
| In-flight handler fibers, **event-parked** (`RegFiber::ParkedOn`) | frames in the registry; the WAKE is a scheduler waiter entry (`cap_waiters` by handle / `ticket_waiters` by ticket / futex `wait_waiters` + timer) | frames capture like `Parked`; the park **reason** must be recorded per fiber — a `FrozenPark` tag: `Futex{key,deadline} | CapRead{handle} | CapReply{ticket}` — so thaw re-derives the waiter entry. This is the "durable event-parks" residue (IMPORTS.md §3.6 5a), scoped here to serve shapes |
| Parked callers (`Blocked::CapReply`) | vCPU in `ticket_waiters` (or fiber `ParkedOn`) | in-cut: re-park on thaw and re-run the existing park race-check against the restored completion cells (the atomic-settle machinery already handles reply-before-park); cross-cut: O10 re-issue |
| The serve rewind machine (`serve_run`/`handler_parks`/`serve_count`) | per-vCPU fields | `serve_run` is only `Some` while a handler is **running** (flattened as a fiber ⇒ record its `(slot, ticket)` linkage); `handler_parks` re-derives from the `FrozenPark` records; `serve_count` is a plain integer per parked consumer |
| Domain identity (svc keys, live-impl callees) | **`Arc` pointers** (`Arc::as_ptr(host)`, `LiveImplEntry.callee`) | snapshot-hostile — the enabler below |

### 13.3 Enabler: stable domain keys

Every serve-path identity is an `Arc` pointer today. A snapshot needs stable per-domain ids:
mint a `DomainId` at spawn (root = 0, children numbered per run), carry it on the `Host`, key
`svc_waiters`/`svc_timers` by it, and record it in `LiveImplEntry` beside the `Arc` (the Arc
stays the runtime fast path; the id is the durable name and the thaw-time re-link key). This
is a bounded, behavior-neutral refactor and the first implementation slice.

### 13.4 Build order

> **Retired (#1867):** step 4's nested-subtree wiring (4c's `FrozenChildState` in the nested record,
> the nested variant of 4c-bis, and the 4d / nested-holder `LiveImpl` re-link by join slot) rode the
> carve path, deleted in #1867 (INVARIANTS #13, 2026-09-29). A detached child's serve trio rides its
> own root-shaped artifact (§4, v29), and the thaw re-links a restored `LiveImpl` to its re-launched
> detached callee by the callee's task id (v50, #1681; by the spawner's join slot before).

1. **Stable domain keys** (13.3) — behavior-neutral, unblocks everything.
   **BUILT 2026-07-24:** `Host::domain_id` (process-unique, minted at construction from a
   static counter — a snapshot records the ids it saw and a thaw re-links by record, so the
   absolute values never matter). Every serve-path key producer converted: the `svc.wait`
   park key, both live-call `svc_wake` targets (direct + import-bound routes, the callee's id
   read in the same lock scope as the enqueue), and every fiber waiter's domain field (live
   calls, stdin reads, futex waits). The futex canonical-*region* identity keeps its backing
   `Arc` key — that is cross-domain futex plumbing, not a serve key; its durable form arrives
   with the step-2 `FrozenPark::Futex` record. Behavior-neutral: the whole serve corpus
   (incl. the multi-consumer hammer) is green unchanged.
2. **Event-park freeze via sentinel-resume + trailing-poll unwind** *(design refined
   2026-07-24 against the transform's actual poll placement — supersedes the earlier
   `FrozenPark`-record sketch)*: the codec pass already places an unwind poll **after every
   may-suspend op**, and the vCPU-level blocking thunks (`thread_wait`/`thread_join`) already
   freeze by returning a sentinel under `UNWINDING` so that trailing poll unwinds with zero
   forward progress. Event-parked fibers get the same treatment: the freeze driver takes a
   `ParkedOn` fiber, **removes its scheduler waiter entry** (the freeze consumes it), and
   resumes it with an inert placeholder under `UNWINDING` — the parking op's trailing poll
   fires before any guest code consumes the placeholder. On thaw the rewind re-delivers
   execution **into the parking op, which re-issues** (re-parking and re-deriving its own
   waiter entry — the O10 re-issue rule turned inward; no park-reason records to carry, so
   the snapshot format is untouched by this step). Cut-consistency falls out: an in-cut
   servicer's restored queue/cells answer the re-issued call; a cross-cut one gets O10
   verbatim. Re-issue is visible to the *servicer* as a duplicate dispatch when the freeze
   raced a completed-but-unclaimed reply — the same idempotence contract O10 already imposes.
   Lifts the `has_blocked_parks` fail-closed for in-cut parks; timed parks re-arm on
   re-issue ("at least" semantics, as for timed `svc.wait`).
   **Scope correction (2026-07-24, from the spill-plan code):** the trailing-poll route is
   sound only where the point's `SuspendKind` **re-issues** — `MemoryWait`/`ThreadJoin` spill
   `out − nres` and re-execute the op at thaw, but a **`Leaf` call.cap spills its results**
   (reload-not-reissue), so an *unwoken* cap-parked fiber (blocking read / live call) would
   spill the freeze placeholder and thaw would reload it as the call's result — unsound.
   Step 2's implementable set is therefore: **woken-but-unclaimed parks of any kind** (the
   real result is already in the frames; `Leaf` reload is then correct) and **unwoken
   futex parks** (the `MemoryWait` re-issue arm). Unwoken **cap parks stay fail-closed**,
   with two recorded follow-up options: promote park-capable call.caps to a re-issue
   `SuspendKind` (costs re-issue-vs-reload discrimination for *completed* calls — the R8
   tension), or a per-point spill-frame validity marker (`result-valid | re-issue`) the thaw
   arm branches on. The park kind is probed at freeze time from which scheduler map holds
   the fiber's waiter (`wait_waiters` vs `cap_waiters`/`ticket_waiters`) — a probe, not a
   record; the snapshot still carries nothing new.
   **Superseded (#1677):** the marker option landed as the re-issue word (#1672), and an unwoken
   fiber park now follows its `ParkSite` rule like a vCPU's (§4, "One rule per park site").
   **BUILT 2026-07-24** (the corrected scope): `freeze_drive` classifies every `ParkedOn`
   fiber up front — serve-handler parks (`handler_parks`) and unwoken non-futex parks fail
   the freeze closed (`FiberFault`) — then flattens the rest through the same
   sub-run the suspend-parked loop uses (`flatten_fiber_for_freeze`): a *woken* park's
   frames already carry the delivered result (no placeholder; a `Leaf` spill then reloads
   the real value), an *unwoken futex* park has its waiter entry purged
   (`Scheduler::purge_fiber_wait_park`) and an inert `i32 0` status pushed — the
   `MemoryWait` point spills `out − nres`, so the placeholder is never captured and the
   thaw arm re-issues the wait against the restored cell. Round-trip pinned in
   `temen-durable/tests/fiber.rs`: the unwoken-park freeze→thaw re-issues the wait, which
   re-parks and re-derives its waiter entry, and the replayed store+notify complete it
   identically to the uninterrupted run; the woken branch and the cap-park refusal are
   pinned freeze-side. One step-3 note from the woken-branch analysis: re-entering a
   flattened fiber rewinds only while the *claiming* resume still runs under `REWINDING`
   (the phase rides `shadow_switch`'s carry) — a woken park claimed by post-rewind NORMAL
   execution would start fresh and orphan its spilled frame, so step 4's thaw wiring must
   seed per-fiber thaw words (or re-arm them per claim) before woken parks thaw.
3. **Serve-state snapshot section** — `svc_queue`/`svc_results`/counter (+ per-consumer
   `serve_count`, `serve_run` linkage), versioned like the fiber section (elided when empty).
   **BUILT 2026-07-24** (the trio): snapshot v13 adds a `TAG_SERVE` section (after the handle
   table) carrying the inbound queue (FIFO), the completion cells (canonical ascending
   ticket), and the ticket counter — read/written through `Host::{svc_state, set_svc_state}`,
   elided when empty, round-trip + §12.6 re-freeze pinned in `temen-snapshot`. The per-consumer
   fields turned out to need **no capture at a legal freeze point**: a parked consumer's
   `serve_count` is provably 0 (the wait parks only when the queue is drained *and* the count
   was handed back) and its `serve_run` is `None` — and a freeze that lands **mid-handler**
   now fails closed at the serve epilogue (under `UNWINDING` the handler's exit is an unwind
   return whose `(FIBER_RETURNED, 0)` would have settled a *bogus zero* into the caller's
   completion cell — a silent-corruption hole this step closes; pinned in
   `temen-durable/tests/serve.rs`). The `serve_run` reply-linkage record stays step 4, where
   mid-handler freezes become capturable instead of refused.
   **BUILT (#1676):** a handler the freeze catches mid-run unwinds as a fiber does and reports
   `FIBER_FROZEN` (#1835), never `(FIBER_RETURNED, 0)`, so the serve epilogue keeps it the way it
   keeps a parked handler (`handler_parks`) instead of refusing. Each vCPU's freeze drive hands
   its handlers' reply linkage — `fiber slot → ticket` — to the powerbox (`Host::frozen_handlers`,
   the serve section's third part, codec v36); the handler fibers ride as fibers, a parked one's
   park abandoned by its site rule (#1677). On thaw the serve loop adopts the records, claims each
   thawed handler (a fresh claim of its seeded fiber, whose placeholder entry frame only rewinds),
   and the handler finishes and replies to its ticket. The census no longer declines a parked
   handler (`ServeHandlerParked` is gone). Pinned in `temen-durable/tests/serve.rs`: a mid-run
   handler and a futex-parked handler each freeze and thaw to their real replies.
4. **Subtree thaw wiring** — restore hosts, re-link `LiveImplEntry` callees by `DomainId`,
   re-park callers (race-check against restored cells), mark `svc.wait` consumers runnable.
   **Slice 4a BUILT 2026-07-24 (per-fiber thaw re-arm):** `shadow_switch` now forces an
   incoming *fiber* context to `REWINDING` whenever its restored shadow region still holds a
   frame (SP above its frame base ⇔ seeded frozen residue not yet rewound — `create` resets
   the region, `seed_frozen` restores the extent, and a completed rewind pops back to base;
   the predicate self-clears). This closes the step-2 note: a flattened woken event-park
   claimed by **post-rewind NORMAL** execution now rewinds from its spilled frame instead of
   starting fresh and orphaning it. Pinned with a witness-cell discriminator (the rewind
   reloads the *spilled* pre-park read; a fresh start re-reads the mutated cell) plus the
   cooperative-poll loop a thawed park's transient re-park requires (invariant 7). The JIT's
   `fiber_resume` applies the same re-arm (#1973): without it, a fiber flattened while parked
   on a pipe op restarted from its entry when first resumed after the root's rewind.
   **Slice 4b BUILT 2026-07-24 (serve-point freeze + re-issue thaw):** the serve arm delivers
   an inert sentinel on observing `UNWINDING` (no drain, no park — the queue survives
   untouched for the v13 serve section) so its trailing poll unwinds with zero forward
   progress, and the transform classifies `call.cap CAP_SELF svc.poll/svc.wait` as a new
   **re-issue** `SuspendKind::SvcServe` (spill `out − nres`; the sentinel is never captured —
   a `Leaf` reload would have masqueraded it as the served count). The thaw arm flips
   `NORMAL` (the serve frame's own context: a handler frozen mid-run is a fiber context of its
   own, re-armed `REWINDING` when the serve loop switches into it, #1676),
   reloads handle + args, and re-executes: the drain runs against the *restored* queue — an
   empty one re-parks `svc.wait` exactly as an uninterrupted run would ("thaw marks them
   runnable" via re-execution, no waiter capture). Pinned in `temen-durable/tests/serve.rs`
   (in-memory round trip + the op-number cross-crate pin) and
   `temen-snapshot/tests/roundtrip.rs` (the full artifact: freeze at the serve point →
   restore → thaw drains the restored dispatch, completion cell fills). Remaining in step 4:
   multi-domain subtree wiring — restore *hosts* plural, `LiveImplEntry` re-link by
   `DomainId`, caller re-parks with the settle race-check.
   **Step-4 remainder — survey + plan (2026-07-24, from the nested-thaw code):** the §14
   subtree thaw re-creates each child with a **fresh `Host::new()`** (only its instantiator /
   address-space grants re-minted) — a child's serve trio and handle table are not
   represented in the artifact at all. The fail-closed net today: an ancestor *holding* a
   live cap onto a serving child refuses at handle capture (`LiveImpl`/`GuestImpl` are
   non-durable bindings), a **serving child itself** now refuses the subtree freeze (its
   self-unwind checks its own trio — closes the dropped-cap silent-drop residue; this
   slice), and a mid-handler freeze refuses at the serve epilogue (step 3). The build-out:
   * **4c — per-child serve capture:** extend the nested record with the child's serve trio
     (and run the child's own `capture_durable_handles` so a child holding non-durable
     handles refuses exactly like a root); thaw seeds the re-created child's fresh host with
     it. Lifts this slice's serving-child refusal.
     **BUILT 2026-07-24 (capture + codec + verbatim thaw):** the child's self-unwind pushes a
     `FrozenChildState` — serve trio + durable handle table, keyed `(parent_task,
     nested_slot)` (the slot now threaded into the child at instantiation) — into the
     subtree's shared sink; snapshot v14 merges it into the child's nested record (with a
     child-window `binding_in_window` containment gate on decode); the thaw restores it
     **verbatim** onto the re-created child (slots/generations preserved so guest-held handle
     values still resolve; `self_module` re-registered from the grant's own module or the
     root's). A child holding a *non-durable* handle refuses the freeze like a root. The
     handle path is exercised by every existing nested round trip (all children record);
     two pieces remain before the serving-subtree fixture can pin the trio path end-to-end:
     (1) **the parked-in-`svc.wait` child** (below); (2) the op-14 caller flow (a parent's
     `LiveImpl` still refuses capture — 4d).
   * **4c-bis — the parked-in-`svc.wait` child (design corrected 2026-07-24, from a failed
     wake-in-epilogue experiment):** a child blocked in `svc.wait` at freeze does **not**
     self-unwind. The first cut waked its serve key from the parent's freeze-collection loop
     so its rewound park would re-execute `svc.wait`, observe `UNWINDING`, and take the 4b
     sentinel — but that loop runs in `drive`'s **post-execution epilogue**, after the worker
     pool has already quiesced, so the wake pushes the child to `runnable` and *nothing runs
     it* (verified: `svc_wake` returns `woke=true`, the child never executes, the freeze
     records no child state). Wake-in-epilogue is structurally wrong. The right model uses
     §13.2's own note — an `svc.wait` park is **trivially durable: re-execution is the
     recovery**, no continuation to flatten: the child's "continuation" is literally *re-run
     `svc.wait`*. So a parked-in-`svc.wait` child needs **capture-without-unwind** — record
     its `FrozenNested` + `FrozenChildState` directly (detect it: the child vCPU is parked on
     its own domain key in `svc_waiters` at freeze), and on thaw re-create it and **re-run its
     entry** (O10 / re-execution-is-recovery: any pre-`svc.wait` side effects replay, then it
     re-parks on the restored — now seeded — queue). This is the durable-serving flagship
     (freeze a server idle in its accept loop, thaw it still serving) and its own slice; the
     op-14/`LiveImpl` capture (4d) is the other half of the same fixture.
     **Deeper blocker found (2026-07-24):** the slice is bigger than "capture-without-unwind"
     — a server parked *forever* in `svc.wait` never lets the run **quiesce**, so `drive`'s
     freeze-collection epilogue is never reached while any consumer is parked. The freeze
     **trigger** (the `ARMED → UNWINDING` promotion, or an externally-set `UNWINDING`) must
     therefore first **drain the scheduler's park sets** — `svc_waiters` (and the fiber/cap
     waiter maps) back to `runnable` — so those vCPUs re-execute their park op, observe
     `UNWINDING`, and capture/quiesce, *before* the worker loop can finish. That is a
     run/scheduler-lifecycle change (a "freeze unparks everything" step at trigger time),
     not an epilogue probe — the reason 4c-bis is its own slice rather than a rider here.
     **BUILT 2026-07-24 (freeze-on-quiesce, single-domain):** a new arm — `arm_freeze_on_
     quiesce` (window flag `ARM_QUIESCE_OFF`, read once at run setup into
     `Sched::freeze_on_quiesce`) — leaves the run in `NORMAL` so the server runs and parks
     normally; the worker loop, the instant it would block with **only** `svc.wait`-parked
     consumers left (nothing runnable, no futex/svc timers), promotes each parked vCPU's
     phase to `UNWINDING` (via `v.dstate`, which the `dispatch` prologue swaps into the
     window — a direct write is clobbered by that swap) and re-admits it. The re-executed
     `svc.wait` takes the 4b sentinel and unwinds, so the domain freezes with its (empty)
     serve trio in the v13 section instead of the run hanging. One-shot. Pinned in
     `temen-durable/tests/serve.rs` (`an_idle_server_freezes_on_quiesce_and_thaws_still_serving`):
     freeze a root server idle in its accept loop → thaw with a dispatch seeded into the
     restored queue → the re-issued `svc.wait` drains and serves it (handler reply + count),
     the flagship end to end.
     **Nested variant — proven, no new code (2026-07-24):** a two-server subtree (root server
     + an instantiated child server, both idle in `svc.wait`) freezes on quiesce and thaws
     back into the same serving state with **zero additional production code** — the
     freeze-on-quiesce drain already generalizes. It sets each parked vCPU's `dstate` to
     `UNWINDING`, and for a nested child that routes into its **own carve's** state word (the
     child's mem is its carve view), so the child's `svc.wait` re-executes under its carve's
     `UNWINDING` and takes the sentinel exactly as the root does under the global word. The
     drain walks `svc_waiters` in `domain_id` order — root first — so the root freezes first
     and records the still-running child as a re-attach `FrozenNested` (`completed=None`),
     then the child's own 4c self-unwind records its `FrozenChildState`; the two stay
     `(parent_task, slot)`-consistent. Pinned in `temen-durable/tests/serve.rs`
     (`a_nested_two_server_subtree_freezes_on_quiesce_and_thaws_still_serving`): freeze →
     thaw (runtime re-creates the child, seeds its host from the residue, rewinds it to its
     `svc.wait` arm) → re-arm freeze-on-quiesce → the thawed subtree re-parks both servers
     and re-freezes, recording the child's residue a second time (a serving subtree came back
     serving). **Remaining:** 4d `LiveImpl` capture — a parent holding a live cap onto a
     serving child still refuses; the cross-domain *call* path (op-14 offer + parked caller)
     is the last fixture.
     **Every park, and every trigger (#1584, 2026-09-23):** #1619 widened the drain from
     `svc.wait` to every park the scheduler owns (futex, join, lane), but still only on the
     quiesce arm. The *other* triggers this section names — the `ARMED → UNWINDING` promotion
     and an externally-set `UNWINDING` — never got the "freeze unparks everything" step, so a
     vCPU parked when such a freeze arrived was reaped by the deadlock check: the freeze
     returned `Ok` with that vCPU missing from the cut (the thaw then faulted), and a child that
     parked *under* the phase faulted the run outright where the JIT, whose futex park
     observes a freeze on its own, froze it. Now one body (`admit_parks_for_freeze`) serves
     both triggers — freeze-on-quiesce, and **a freeze already in flight** (a vCPU has
     unwound for one, or a parked vCPU carries the phase) — run at the worker loop's idle
     point, ahead of the deadlock predicate. A futex-parked **fiber** now counts as quiesced
     (it is left for its owner's `freeze_drive` to purge, as step 2 specifies), and a durable
     `cont.resume.block` idles instead of spinning, so an idle durable fiber scheduler reaches
     quiescence at all. Pinned in `temen-durable/tests/quiesce_parks.rs` (each shape's full
     freeze→thaw round trip) and `temen/tests/durable_multivcpu_jit.rs` (the parked-child
     cut, byte-identical on both engines).
   * **4d — live-cap re-link: BUILT 2026-07-24.** `Binding::LiveImpl` is now durably
     capturable when it names a §14 child: `child_offer` (op 14) records the callee's **join
     slot** on the `LiveImplEntry` (`wire_live_impl_child`), and `capture_durable_handles`
     emits a structural `DurableBinding::LiveImpl { slot, export }` (snapshot v15 — no
     `DomainId`/`Arc` on the wire). A wire / child-regrant mint (no §14 child behind it) keeps
     the `callee_slot: None` and stays non-durable (freeze still refuses). Restore is
     **two-phase**: `restore_durable_handles` installs a placeholder entry + records a pending
     re-link (the callee host doesn't exist yet); the thaw's nested re-creation collects each
     direct child's host by join slot and `relink_live_impl`s the placeholder to it,
     re-fetching the offer shape from the re-created child's module. Pinned in
     `temen-snapshot/tests/roundtrip.rs`
     (`a_supervisor_holding_a_live_cap_freezes_and_thaws_with_the_cap_relinked`): a supervisor
     mints a cap over a child server's `echo`, parks in `svc.wait` holding it, freezes on
     quiesce (was `ThreadFault` pre-4d), and after thaw calls `echo(7)` through the re-linked
     cap — reaching the re-created child (serving from its own re-parked accept loop) and
     returning 107. Follow-ups: a **nested holder's** pending re-links (a child holding a cap
     onto a grandchild — the thaw patches only the root's pending today) and the
     wire/child-regrant durable name (a sibling-provenance path).
   * **Depth-2 serve-capture prerequisite — FIXED 2026-07-28.** Building the nested-holder
     fixture surfaced a real bug *underneath* the re-link: a live-spawned nested child never
     stamped its own `parent_task` at the op-0 spawn (the `parent_task` destructure comment
     already stated the intent — "a spawned child stamps its own id as the grandchild's parent
     below" — but the line was missing), so a **grandchild** defaulted to `0` (the root). Its
     `FrozenChildState`, keyed by `(parent_task, slot)`, came out `(0, slot)` while its
     `FrozenNested` — which the *recording parent* keys with **its own** id — was `(C1, slot)`;
     on thaw the two failed to match, so the grandchild fell to the fresh-grant path **without
     its serve module** and could not dispatch (`-EINVAL`/`EAGAIN` at the first offer call).
     One line at the spawn (`child.parent_task = <spawning vCPU id>`) fixes it; direct children
     are unchanged (root id is `0`). Pinned by
     `temen-durable/tests/serve.rs::a_three_level_nested_server_subtree_keys_the_grandchild_serve_state_to_its_real_parent`
     (freeze → thaw → re-freeze; the grandchild's serve state is attributed to C1, not the root,
     at every step — the assertion fails without the fix).
   * **Nested-holder re-link — BUILT 2026-07-28.** With the depth-2 keying fixed and the
     serve-chain deadlock resolved (ISSUES.md I49: `ticket_waiters` keyed by `(callee, ticket)` —
     a handler forwarding to another server no longer clobbers the outer caller's waiter), the
     thaw re-link is generalized from **root-only to every holder**, keyed by the
     `(holder task, join slot)` edge (root-direct children key on `(id, slot)`, a grandchild on
     `(its parent-child cid, slot)`). A child C1's durable cap onto a grandchild C2 now re-links
     on thaw. Pinned end to end by
     `temen-durable/tests/serve.rs::a_nested_holder_freezes_and_thaws_with_the_grandchild_cap_relinked`:
     freeze the three-level cap-holding subtree, thaw, seed the root's queue, and the root drives
     `fwd(7) → C1 forwards leaf(7)` through the re-linked grandchild cap → **107** (fails with
     `-11`/`EAGAIN` without the generalization). **Still open:** the wire/child-regrant
     **sibling-provenance** durable name (a live cap with no §14 child behind it).
   * **Re-granted live caps — BUILT (v50, #1681).** A live impl names its callee by the callee's
     **task id**, the id its spawner's join table holds, not by a join slot in the holder's table.
     Task ids are the run's, so one id names the callee from every powerbox the entry reaches: the
     domain that minted it (op 14 records `threads[slot]`), a child it re-grants the offer into
     (`regrant_into_child`, at a spawn or by op 19), and a fork twin's copy. `B_LIVE_IMPL` carries
     the id. The thaw collects every re-launched detached child under its frozen task id, and every
     domain's restored live impls, and re-links them all in one pass once the whole tree is seeded
     (`ThawLinks`): an offer may name a child that a domain far from it re-launches. Each re-linked
     entry takes its callee's new id, so a re-freeze names the current run; one whose callee did not
     ride stays unlinked, and a later freeze refuses it rather than bind it to whatever task takes
     that id next. The per-domain re-link this replaces looked an edge up under `(root id, slot)`, so
     an offer a *thread* minted over its own child could bind to the root's child at that slot.
     Pinned by `temen-snapshot/tests/roundtrip.rs`'s
     `a_regranted_live_cap_rides_the_freeze_and_thaws_relinked` (a manager re-grants its offer to a
     guest, which rides holding it) and `a_live_cap_a_thread_mints_thaws_onto_its_own_child` (which
     deadlocked before). **Still open (#1681):** an embedder wire, the JIT's `mint_child_offer`, a
     self-serve grant (`GRANT_SERVE_LIVE_TAG`) and a wired `Offer` name no §14 child, and stay
     non-durable.
   * **In-cut parked callers (the ticket question, step-5-adjacent):** a caller parked in
     `CapReply` rewound its frame, so thaw re-execution would *re-issue* the call — a
     double dispatch when the original survives in the callee's restored queue. Two options
     recorded: (a) accept **O10 everywhere** — at-least-once even in-cut, idempotence is the
     personality's problem (invariant 7's plain reading; requires dropping the original
     queue entry or tolerating the duplicate), or (b) exactly-once in-cut by making the
     ticket recoverable at thaw (spill-visible tickets — a heavier ABI change). Current
     lean: (a), validated against reload-not-reissue (R8/R11) before widening.
5. **Cross-cut O10 re-issue — RESOLVED-AS-REACHABLE 2026-07-28.** A cross-cut caller is a
   dispatch enqueued from *outside* the freeze cut. The reachable shape — an **embedder /
   external** dispatch queued when the serving domain freezes — is **already built and now
   pinned on both O10 halves**: the flagship
   (`serving_freeze_serialize_restore_thaw_through_the_codec`) captures the in-flight
   dispatch in the v13 serve trio and the thaw's re-issued serve op drains it *exactly once*
   (served-once), and the new guard
   (`a_completed_cross_cut_dispatch_is_not_resurrected_on_refreeze`, `temen-snapshot/tests/
   roundtrip.rs`) pins the other half — a *completed* boundary call is **not resurrected**:
   thaw → serve → re-freeze → restore yields an empty queue (no re-dispatch) and the delivered
   result **reloads** from the completion cell rather than re-issuing (R8/R11 at the serve
   boundary). So there is no re-issue *marker* to add for the reachable case — the serve trio
   codec already carries reload-not-reissue.

   The **in-cut guest caller** (a vCPU/fiber parked in `CapReply` on a live offer *inside* the
   same run) is **not reachable under today's freeze triggers**, so it stays correctly
   fail-closed: enqueuing a live-offer call `svc_wake`s the callee, so the server runs and
   replies *before* the run can quiesce, and freeze-on-quiesce drains only `svc_waiters`,
   never `ticket_waiters` — a `CapReply` fiber park still fails the freeze closed (the
   classification at `freeze_drive`; a cap park's `Leaf` spill would reload the placeholder as
   the call's result, unsound). Admitting it is a *future trigger slice* — a "freeze drains
   cap-parked callers" step parallel to 4c-bis's `svc_waiters` drain — at which point the
   caller's rewound frame re-issues the `call.cap` on thaw under the decided policy (a), the
   same O10 the guard above already fixes as the boundary semantics. Recorded as the entry so
   the invariant-9 divergence is enumerated rather than silently normalized. **Superseded
   (#1901, #1677):** a `CapReply` park, vCPU or fiber, now re-issues its *wait* and the thaw
   re-parks the call on its ticket (§4).

Fail-closed stays the default at every step: anything the current step can't capture keeps
refusing the freeze, exactly as `has_blocked_parks` does today.

---

## Proposed decision record

> **D60 (Proposed). Durability via an IR-level freeze/thaw transform, not native-stack
> capture.** Durable domains compile through an opt-in IR→IR pass that flattens fibers
> into guest-resident, verifier-checked control state; snapshots are
> `(window, shadow state, handles)`, backend-portable and surviving a backend
> recompile / Cranelift bump (but coupled to the instrumented-module identity — R5).
> Rejected: host-side frame capture (per-arch unsafe, outside the differential
> oracle) and CRIU-lite (same-binary only). The confinement-masking lowering stays the
> escape hinge (D38); the codec pass adds +0 TCB, the page+prot restore path adds a
> small escape-TCB surface in `temen-mem`; non-durable modules pay nothing.
