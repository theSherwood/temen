# Temen — Design Notes

*A WebAssembly alternative: secure, simple, flexible, fast, with real virtual memory.*
*Codename: Temen. Status: living document — expect churn.*

## How to read this doc

Each section is tagged with its current status:

- **[SETTLED]** — agreed in discussion; change only with a reason.
- **[OPEN]** — actively debated; alternatives and open questions listed.
- **[PARKED]** — direction agreed, details deferred.

The Decision Log at the end records *why* settled things were settled, so we
don't relitigate by accident.

---

## 1. Goals & non-goals

**Goals.** A compilation target and sandbox VM that is: secure (capabilities
exposed by the host are the only channel out; escape is impossible), simple
(small, cheaply verifiable core), flexible (a sane target for many source
languages), very fast (near-native, minimal hot-path overhead), and equipped
with real virtual memory.

**Non-goals.** We do **not** try to stop a guest from corrupting *itself*. We
only require that escape is impossible and that self-corruption is, where
practical, *detectable* so the host can kill the guest. Perfect intra-domain
memory safety is a nice-to-have (see §3, §10), not a requirement.

### 1a. Goals — restated as an achievable bar  [SETTLED]

The aspirational framing above ("escape is impossible", "near-native", "very
fast") is the *direction*. The **committed, measurable target** is relative to
WebAssembly, because that bar is concrete and reachable by this team:

> **As secure (for the host) as wasm, faster than wasm on the axes that matter,
> with a simpler and more flexible interface.**

This relativization matters because the absolute claim is not certifiable in our
configuration (non-expert + agent; see §18). "As secure as wasm" *is* certifiable
as a target: it means matching **Wasmtime's** posture, not proving a theorem.

**Security: achievable — and Cranelift is the mechanism, not a liability.**
"As secure as wasm for the host" = "as secure as Wasmtime", whose realized TCB is
*validator + Cranelift codegen + memory-confinement lowering*, with Spectre an
explicit non-guarantee in-process (distrust ⇒ separate process — exactly §2). By
choosing Cranelift (§18) we **share Wasmtime's single most security-critical
component** — the codegen where escape bugs actually live. The TCB *delta* we own
is therefore small and bounded: our verifier (tiny, fuzzable) + our CLIF
confinement lowering + our memory/capability plumbing. Caveat: Wasmtime's security is
also years of continuous fuzzing + expert CVE response, so design-equivalence is
not practice-equivalence until the §18 validation plan is executed. The hinge:
**isolate confinement into one tiny, separately-fuzzable lowering pass**
with a crisp invariant (every access proven bounded, or dominated by a bounds check of
the *final effective address* into `[0, reserved)`, trapping out-of-window),
differential-tested against the interpreter and native — see §4, §18.

**Speed: achievable only if we say *where*.** Sharing Cranelift means
**steady-state compute-bound code runs at ≈ Wasmtime speed by construction** — we
cannot out-run the same backend on a tight inner loop, and should not pretend to.
The compute target is therefore **parity with Wasmtime**; the entire speed budget
is spent *around* compute, where wasm is weak:
- **Host-call / I/O-bound:** faster, often substantially — no component-model
  lift/lower marshalling; zero-copy borrow buffers read in place via the page
  table (§7), so a guest region can be handed straight to a device/GPU with no
  copy-out (vs browser wasm's mandatory linear-memory→JS hop); trampolines
  inlinable to ~free; batched async rings (§9, §13).
  *This is the strongest, most defensible win.*
- **64-bit address space:** a clean 64-bit window with **no 32-bit index type**.
  Confinement is **"guard-when-bounded, branchless-check-when-not"**
  (trap-confinement, D63 — supersedes D38's `trapnz`+AND-clamp): where the
  effective address is *provably bounded* (the common indexed-array case —
  `(i & K)*W`), everything elides and we approach wasm32's free guarded access
  (bench: ~1.2–1.4× wasm32). Where the base is an **unbounded value** — notably
  the threaded data-SP in C-frontend locals (`sp + (i & 255)*8`) — the non-elided
  access lowers to `cmp; select_spectre_guard(oob, guard, addr); load`: an
  out-of-bounds address is redirected **branchlessly (cmov) to the window's guard
  page**, so it faults there for the architectural trap *and* a misspeculated OOB
  access lands on the guard for Spectre-v1 (§4). This is the **identical Cranelift
  primitive Wasmtime uses**, so against wasm64 the per-access confinement is at
  **parity** — not the "one op more than our AND" the D38 analysis claimed (the
  40-bit reservation mask was not an x86 immediate, so the AND was a RIP-relative
  *load* per access, and the `trapnz` added a per-access branch; D63's A/B found
  removing the branch is the win, reaching matmul parity/faster). The old
  unbounded-base regression (`matmult +5%`, `cache +6.7%`) that motivated the
  staged **guard-relying base-hoist** (D61) is thus **closed by D63's branch
  removal**, so D61 is deferred-as-moot rather than the active plan; its
  straight-line slice is D67 (accesses near a checked base in one block share
  its check, leaning on the one-page guard). Closing the
  wasm32 gap entirely would need wasm32-style **32-bit window addressing**; we keep
  the clean 64-bit model (D50).
- **Vectorizable array compute:** faster — the LLVM on-ramp consumes **host** LP64
  bitcode, so it targets the *actual* CPU's 128-bit SIMD, which is **richer than
  wasm's portable `simd128`** (D64: compile guest C for `x86-64-v3` at 128-bit
  width). This pulls array kernels to **parity-or-faster than Wasmtime-w64** and
  the embench geomean **ahead** (temen-jit 1.96× vs wt64 2.00× ×native). Residual:
  temen-jit scalarizes vector integer *width-conversions* (`edn`, ~1.4×) — the next
  evidence-driven `v128` widen/narrow op-set slice (D58).
- **Startup / JIT latency:** faster — SSA on the wire (no SSA reconstruction);
  decls-before-bodies ⇒ parallel per-function verify+JIT (§3a).
- **Irregular control flow:** marginally faster — native irreducible CFG avoids
  relooper-introduced blocks/branches (§3).

So "faster than wasm" is **interface + 64-bit-memory + host-native SIMD + startup +
control-flow shape**. *Scalar* compute is **parity by construction** — sharing
Cranelift, we cannot out-run the same backend on a tight scalar inner loop, and the
design has no mechanism to without changing the backend (losing the security
inheritance) or adding an unsafe mask-elided tier — neither is on the table. The
compute win is confined to where the host on-ramp reaches an ISA wasm can't (richer
128-bit SIMD, D64), not the scalar core.

**Interface: the clearest win.** Simpler than WASI + component model + WIT +
lift/lower (ours is scalars + `(ptr,len)` own/borrow buffers + handles, no IDL,
structured data = pure bytes — §7). More flexible than *shipping* wasm: native
irreducible control flow (wasm cannot express it), first-class stack switching as
one primitive, tail calls, multi-return, and an open capability surface vs a fixed
WASI menu (§6).

**Capability differentiators (beyond speed & interface).** The wins above are speed
and interface; the architecture also has things wasm *structurally* lacks, each
already specified in its own section and collected here so the "why not just ship
wasm?" answer lives in one place:
- **Guest-visible, flexible virtual memory** — the guest holds an attenuable
  `AddressSpace` capability (`map`/`unmap`/`protect` within its window, §4/§14),
  not just `memory.grow` on one linear blob: sparse address spaces, lazy/demand
  page supply, and lending sub-ranges out. Large or sparse programs that fight
  wasm's flat linear memory are the target.
- **Nested sandboxes (VM-in-VM) + composition (VM-beside-VM)** — a guest can use an
  `Instantiator` capability to spawn a child domain in a window of its own with an
  **attenuated** subset of its own capabilities (§13/§14); confinement
  composes to any depth at depth-independent per-access cost. wasm has no native
  *runtime* nesting (only interpreter-in-wasm or link-time component composition),
  so multi-tenant hosts and plugin-in-plugin fall out for free.
- **Durable domains (freeze / thaw / restore)** — a running domain can be quiesced,
  serialized to bytes (window pages + per-page prots, shadow control state, handle
  table) and restored to **bytewise-equivalent** execution, possibly on the other
  backend or another host (§21, `DURABILITY.md`). It falls out of decisions already
  settled (total IR, out-of-band control stack, block-local SSA, the masked window)
  rather than new escape-TCB; the architecture makes it cheap where wasm makes it hard.
- **Record/replay & time-travel debugging** — with no ambient authority, guest
  nondeterminism enters through capabilities, so the capability boundary *is* the
  recording boundary: in deterministic mode a run replays exactly, and stepping
  backward follows from replay to any prior point (§19, `DEBUGGING.md`). Under real
  concurrency, race outcomes bypass that boundary and a faithful replay must also
  record the schedule (§19's caveat).
- **Guest-driven JIT** — a guest (an interpreter running inside the sandbox) can
  generate IR at runtime, submit it through the `Jit` capability, and call the
  verified, Cranelift-compiled result (§22). wasm's W^X and immutable modules force
  such a guest to ship its own interpreter or round-trip to the host for a fresh
  module. Here it needed no verifier, IR or escape-TCB change: the verifier is the
  trust hinge for exactly this.
- **Lean by exclusion** — no GC, no JS interop, no UTF-16 / `externref` /
  component-IDL surface. This deliberately narrows the market to systems/native
  languages (C/C++/Rust/Zig/Swift) — managed languages are *not* first-class — in
  exchange for a small verifier and ABI, which is the actual product.

Not a differentiator: the *code-generation* TCB. Sharing Cranelift means a codegen
miscompile is an escape exactly as in Wasmtime (the compute-parity point above), so
the small, auditable surface is the **verifier + interface**, not the backend;
shrinking codegen trust would need output verification (Veriwasm-style), an unbuilt
post-MVP aspiration wasm shares.

**Net:** the design supports the restated goals, contingent on three commitments —
(1) state speed as around-compute + compute-parity; (2) confinement is
guard-when-bounded / bounds-check-when-not, bounding the *final effective address*
and trapping out-of-window (trap-confinement); (3) confinement is one isolated,
fuzzed unit. All three are folded in below (§4, §18) and logged (D36–D38).

---

## 2. Threat model & isolation stance  [SETTLED]

- Guests are **hostile**.
- The host must isolate distrusting guests from each other, and must be able to
  *permit* shared memory + multithreading between *cooperating* modules.
- **Spectre is in scope.**

**Accepted compromise.** In-process isolation (masking, MPK, barriers) is
defense-in-depth, **not** a hard Spectre boundary. The robust boundary between
distrusting parties is a separate process. Residual covert-channel leakage is
*managed*, not eliminated. This was a deliberate, accepted tradeoff — see §9.

Chosen isolation tiers: **0** (same address space), **1** (same process /
hardware protection keys) for *cooperating* modules, and **3** (separate
process) as the *distrust* boundary. Tiers 2 and 4 from the original menu are
available but not the default.

---

## 2a. TCB & escape-freedom contract  [SETTLED]

The security spine. Makes the §3b rule-7 line ("verified ⇒ escape impossible")
precise, names exactly what is trusted, and decomposes the escape-freedom claim
into invariants each with an owner and a validation method — so the security work
has a concrete anchor. **Level (D47): a structured-prose contract** — precise
invariants + trust assumptions + the table below, *not* a formal proof. This is the
"as secure as wasm" bar (Wasmtime has no proof either); a mechanized treatment is a
post-MVP audit item (§18), not attempted now.

### The honest contract
"Verified ⇒ escape impossible" is **false as written** — verification is one link,
and the smallest. The true statement:

> **Verified(module) ∧ Correct(JIT) ∧ Correct(runtime/memory-model) ∧
> Correct(host OS + MMU + CPU) ⟹ escape-free.**

The dominant escape-TCB component is the **JIT** (Cranelift + our single `emit_confine`
trap-confinement gate + our CLIF generation), not the verifier. Stating this is the point: it puts
the risk where it actually lives (§18). Cranelift's verifier checks our CLIF, and the CLIF
Cranelift's passes hand its backend, on every compile (D68). Every `JITModule::define_function_bytes`
call passes through `validate::define_checked(&CheckedCode)` — **fail-closed on x86-64 (SysV +
Win64) and aarch64 (AAPCS64 + AppleAarch64)** (`#2536`/`#2603`/`#2820`/`#2642`/`#3213`). On
the browser target, wasm32 foreign-window minting and indirect function-table dispatch
are encapsulated inside `temen-mem::wasm_foreign` (`#3211`).

### What "escape-free" buys — the load-bearing theorem
Even a guest with **arbitrary write access to its entire window** (conceded — §1
self-corruption is a non-goal) **cannot escape**, because the three escape-bearing
things are out of reach: memory access is trap-confined (I1); return addresses live
on an out-of-band stack it cannot name (I2/I5); indirect control flow is
table-confined to its own verified functions (I2). Its only authority is the
capabilities it was handed (I3). *That* is what verification + the memory model +
the out-of-band stack buy — not "the verifier makes it safe."

### The TCB, in two tiers
- **Escape-TCB** (a bug breaks the sandbox for everyone): verifier; JIT incl.
  trap-confinement lowering; runtime memory-model plumbing (window setup, guard pages,
  mmap/mprotect, signal/fault handlers); handle-table + control-stack management;
  supervisor; and below us the host kernel / MMU / CPU.
- **Authority-TCB** (a bug lets *one capability* misuse/leak *its own* authority,
  but **cannot escape**): the per-capability host handlers. This split is what makes
  host-extensible capabilities (§7) safe to be open-ended — adding a capability adds
  authority-TCB, not escape-TCB, *provided handlers obey the hygiene rules below*.

### Trust boundary & adversary
- **The boundary is verified IR, not the source or frontend** (the eBPF model). A
  malicious/buggy frontend or hand-written adversarial IR is **in scope and
  handled**: if it passes the verifier, escape-freedom holds. The frontend is
  **untrusted for escape** (trusted only for program *correctness*) — so "the
  frontend resolves C UB" (§3b) is a correctness concern; **I4 totality is enforced
  by the verifier + IR semantics regardless of frontend intent.**
- **The adversary controls:** the IR (any verifier-passing module), all window
  memory (arbitrary reads/writes), the timing/sequencing of `call.cap`s, and
  concurrency/data races.
- **The adversary does *not* control:** the generated machine code, the out-of-band
  control stack, or the handle table (all host-owned).

### Invariants × owner × validation (the anchor)
Escape-freedom decomposes into five sub-invariants; their conjunction is the theorem:

| Invariant | Owner | Validated by |
|---|---|---|
| **I1 Memory confinement** — every access ∈ `[base, base+size)`, out-of-window ⇒ `MemoryFault` | trap-confinement lowering (JIT) | the isolated confinement-fuzz unit (`fuzz/mask`) + differential vs interpreter (§18) |
| **I2 Control-flow integrity** — transfers only to verified entries/blocks/out-of-band returns; indirect calls table-confined | verifier + out-of-band stack (runtime) + table dispatch | verifier fuzzing; CFI self-tests |
| **I3 Capability integrity** — authority only via held handles; host-owned table; no opcode mints authority; fail-closed signature check | verifier (sealing-as-typing) + runtime | verifier fuzzing; forged-index tests |
| **I4 IR totality** — no UB; every op = defined value or defined trap | IR semantics (JIT + interpreter) + verifier | differential JIT-vs-interpreter |
| **I5 Stack integrity** — control stack unreachable by confinement; data overflow → guard fault | runtime (placement) + JIT (stack probes) | guard-page + stack-clash tests |

### Checking what the backend emits — the machine-code validator (#2481, #2536)
**Status:** fail-closed on x86-64 (SysV and Win64, #2603 PR 5 / #2536 / #2820) and aarch64
(AAPCS64 and AppleAarch64, #2642), sharing the ISA-independent `validate::common` lattice and
policy core (`INVARIANTS.md` #15). Every
`JITModule::define_function_bytes` call goes through `validate::define_checked`,
which accepts only a `CheckedCode` constructed by `validate::check_compiled` or
`validate::check_bytes` — covering fresh compiles, lazy compiles and lazy entry copies, trampolines,
and `CodeDir` replays (D71). On a fresh compile, a rejection returns `JitError::Rejected(String)`.
On a `CodeDir` replay, every replayed function is validated before any is defined; a rejection is a
cache miss that leaves the module untouched and falls back to a fresh compile (which overwrites the
bad cache entry).

It checks code with a default-deny decoder (#2856) for the allowlist, the machine CFG (jump tables
included), every relocation and every call's callee contract (including per-argument host-call
contracts, #2534), and in guest functions every memory access against its region's extent — the
window, vmctx and its cells, the fn table, rodata, and the function's own frame: a stack access
stays within `[rsp, 0)` or the incoming stack-argument area, an `sret` return-area write within the
result slots the caller granted, and every exit restores `rsp` and the callee-saved registers. It
also checks **I5**: the prologue's software stack-overflow check (`SP − RED_ZONE < limit → trap`) is
present and dominates the body's calls, and no frame descends more than `RED_ZONE` below entry — the
frame-size bound `STACK_GUARD.md` deferred, which the validator can enforce because it reads the
final `sub rsp` / `sub sp` that Cranelift's `CompiledCode` doesn't expose.

Trampolines (`define_verified`: buffer-ABI entry, serve, fiber/thread, and fuel-refill thunks) stay
`Entry::Host` under fail-closed: they are host-called, fixed-shape, non-adversarial wrappers whose
arguments are host pointers (`args`/`results` buffers, `*mut VmCtx`) rather than guest context
registers, and they are never replayed from `CodeDir`; they still pass the default-deny decoder,
allowlist, CFG, and relocation checks. `Correct(JIT)` on x86-64 and aarch64 is now
Correct(our CLIF generation and lowering) ∧ Correct(validator). Cranelift's backend, the instruction
selection, register allocation and encoding where its published escapes were (CVE-2021-32629,
CVE-2023-26489), leaves the escape-TCB for I1, I2 and I5, and so does the code cache.

**The claim.** Accepted ⟹ for every execution that enters the function in a state satisfying its
entry contract:
1. every memory access lies in a region the contract grants, within that region's extent (I1, I5);
2. every control transfer lands on a decoded instruction boundary the check covers, or leaves through
   a checked call, tail call or return whose callee contract holds at the transfer (I2);
3. no instruction outside the allowlist executes;
4. every exit restores the callee-saved registers and `rsp`.

**Trusted:** the validator (decoder, transfer, policy, checker); the runtime, which builds the
window, guards, fn table and vmctx and its cells, points every fn-table slot at an immutable record
of a type id and the code of a function of that type, and enters each function in its contract; the
linker, which patches each relocation with the address of the symbol it names; the host functions,
the fuel refill among them a `PreserveAll` one; the hardware. **Not trusted:** Cranelift, the code
cache, or any metadata stored with code. A hint is a claim the validator checks, never an input it
believes.

**Why it holds.** The validator decodes the bytes itself and recovers the machine CFG from them,
reading a jump table's targets from the table its `jmp` computes. It abstracts the machine state at
each point as:
- a fact per register (`mem_base`, an index `Confined` to `[0, bound) ∪ {guard}` or `Bounded` by a
  plain upper bound, a pointer into the window or the stack at a known offset, a fn-table record whose
  type was checked, a vmctx cell, the demand-paged access table (#2164), a callee's address, the entry
  value of a callee-saved register, the caller's `sret` area, …);
- the flags of the last compare;
- which registers hold a spill slot's value: the identity the transfer tracks within a block (two
  reloads of one spill are one value), carried across edges, so a `cmov` of a reload Cranelift
  rematerializes at a loop header is one value with the `cmp` of the register it reloads (#2788);
- the spill slots, keyed by their offset from the entry `rsp` (an unbounded set, not a fixed cap: an
  unrolled large copy spills hundreds of confined window indices — one chibicc function spills 532,
  #2784 — and a cap would drop the overflow and read each later reload as an unconfined index);
- whether the stack-overflow check has run on every path to this point.

A block's out-state can differ by edge: the edge where a fn-table type check holds carries what it
proves, and an unsigned `cmp idx, K` against a constant carries `idx ∈ [0, K)` (a `Bounded` fact) on
the edge it proves — the taken edge of `jb`/`jbe`, or the **fall-through** of `jae`/`ja`. The first
is how a demand-paged child bounds its access-table index (#2164: `off < declared` gates the
`table[off >> page_shift]` read; the shift keeps the bound, and the read must land in the table's
`pages + 1` bytes); the second is how Cranelift's `br_table`/array bounds check lays out the in-range
code (`cmp idx, len; jae default`, #2784). A compare bounds only the bits it compares: a 32-bit `cmp`
bounds the register only when its upper half is already known zero, since `cmp eax, K; jb` says
nothing of the rest of `rax`. A branch on two known values goes one way on every run, and the edge it
never takes carries no state, so a block only it reaches is dead, as an unreached block is (#2811).
Cranelift keeps the `brif` of a condition its optimizer folds to a constant, as `xor ecx, ecx; test
cl, cl; jne`, and the code behind it can be what the policy rejects, such as a demand-paged check's
table read for an offset past the window. Only the unsigned and equality conditions are decided, as
plain unsigned comparisons of the two values at the compare's width.

Only a check is trusted. An untrusted fixpoint proposes a state for each block. One linear pass then
verifies that the entry contract implies the entry block's state, that every edge's out-state implies
its target's state, and that every instruction obeys the policy under the state before it. An
inductive proposal over-approximates every execution, so a policy that holds under it holds for every
run. A wrong or unconverged proposal fails the check and rejects; it never admits code.

**What tests the claim.** Two directions. *Completeness* (accepts correct code) is the real-program
shadow corpus and the interp↔JIT differential over irgen modules, clean on ~10K functions — and once
the validator fails closed (#2536) a false rejection becomes a compile error irgen's own harness
panics on. *Soundness* (accepted ⟹ cannot escape) is the accept-direction **mutation fuzzer** (#2799):
over real Cranelift output, captured per function, it rewrites each accepted function's machine code
exactly where the acceptance rested on a rule — a guest register in an addressing mode, a shift
folded into the SIB scale, a narrowed or sign-extending spill reload (CVE-2021-32629/-26489), a
deleted or inverted D63 `cmov`, a widened displacement, a dropped stack check, a forged host-call
argument, a jump into the middle of an instruction or a jump-table entry, a skipped callee-saved
restore — and the validator must reject every mutant. A survivor is a soundness hole. Beneath it, a
table of **pins**: fixed byte sequences, one per published escape and per review-found hole (#2603),
each rejected for its named reason, so a refactor cannot quietly reopen one.

Across functions the argument is the same induction, over the steps of an execution. Each function is
checked assuming its callees keep their contracts: the clobber set, callee-saved restoration and
stack effect. An accepted function keeps its own contract, so the assumption holds of every guest
callee; the runtime enters guest code only in its contract, and the host functions are trusted to
keep theirs.

**The rules the transfer must get exactly right**, each a published escape class or a hole a review
found (#2603):
- Only a 64-bit write carries a fact; a narrower one clobbers its destination. The exact exceptions
  are a 32-bit `mov r, imm`, a 32-bit `cmp`/`cmov` pair, a 32-bit reg-reg `mov` (it zero-extends,
  so it keeps a bounded source's bound, clamped to `2^32` — a spilled/moved window index stays
  confined, #2784), and every other 32-bit ALU or shift write of a register, which zero-extends too,
  so it leaves a value below `2^32` even when it wraps: a lowering elides D63 for an index computed in
  32 bits on that bound (#2815), as Cranelift elides the `uextend` after one. An 8- or 16-bit write
  keeps the register's upper bits, so it stays a clobber whatever the operand-size prefixes say. A
  64-bit `shr` or `shl` by a known count keeps a bound, `shl` only while it cannot carry out.
  CVE-2021-32629 was a 32-bit spill reloaded with sign extension into code that relied on the
  zero-extended upper half, so a *narrower* spill or reload restores nothing.
- A `cmov` confines only when it tests the flags of a `cmp` against a known bound, with no flag write
  in between, and its condition takes the compared value only while it is below that bound.
- No constant is read from bytes a relocation patches. D63's bound is a constant-pool operand, since
  the reservation doesn't fit an `imm32`.
- `_setjmp` returns twice (#2801). On the second return, through a `_longjmp`, `rsp` and the
  callee-saved registers come back from the `jmp_buf`, so their facts at the call hold, but each frame
  slot holds its latest write, which can come after the first return. So after the call a slot keeps
  only the fact every write to it in the function implies, and no register stays tied to a slot. The
  fixpoint proposes those per-slot facts along with the states (from above, so a save the JIT repeats
  round a loop keeps its fact), and the checking pass holds every frame write to them: a store, a
  push, a `pop` to memory, a call's write buffer, a callee handed a frame pointer. What survives is
  the JIT's setjmp save area (#2537), which only the stores before the call write, and the prologue's
  callee-saved saves.
- A call runs its callee's contract: it clobbers the registers that contract names and the flags, and
  moves `rsp` by what the callee pops (a `Tail` callee its stack arguments). The callee is known only
  from a relocation, a vmctx cell, or a fn-table entry whose type the code checked; any other is
  rejected. A fn-table dispatch whose checked type id is out of range is the `NO_MATCH` sentinel no
  installed record carries (§3c), so that edge is unreachable and the dispatch always traps; it still
  gets the standard no-pop dispatch contract, so a dead dispatch keeps `rsp` tracked instead of
  decoding as unidentified and poisoning it through a loop (the async-signal handler dispatch in a
  module with no handler-typed function is one — else its re-poll back-edge cascaded a whole
  signal-armed function to a false rejection).
- A host call's arguments are checked against its contract (#2534). A host function takes from the
  code only the context, `vmctx`, and derives from it everything it trusts: the window it confines
  guest offsets to (`VmCtx::window`: base, backed prefix, reservation, page table), the function
  table, the runtime objects it acts on (scheduler, nursery, setjmp table), and the powerbox. So no
  argument is a window value or a runtime object, and what the code alone can supply is checked by
  tag: `Vmctx` must be `vmctx`; a caller-frame buffer (`StackSlot { len, write }`) must be `len`
  bytes of this frame, `[off, off + len) ⊆ [rsp, 0)`, never a guest value, the return address or a
  caller's frame; a `jmp_buf` must be the one the setjmp table's lookup returned in `rax`
  (`Fact::JmpBuf`); the fuel refill's argument must be the fuel cell, and the trap capture's this
  frame's pointer. Every other argument is a guest value the host checks itself (a window offset it
  confines through `Window::span`, a handle it resolves). Each contract carries its calling
  convention (`CallAbi::SysV`: `rdi, rsi, rdx, rcx, r8, r9`; `CallAbi::Win64`: `rcx, rdx, r8, r9`
  plus outgoing stack slots `[rsp + 32 + (i - 4) * 8]` above the mandatory 32-byte home/shadow
  space, which is checked in-frame and clobbered across the call, `#2820`). A wrong register or
  stack slot
  would otherwise move the window the host trusts or hand it a forged pointer. The caller's spill
  slots survive the call: a host callee writes the caller's stack only through a *write*-buffer
  pointer its contract names, so exactly that buffer's slots are dropped; a *read* buffer it only
  reads (GcRoots' marshalling struct) drops nothing; and the context-pointer spills (`mem_base`,
  `vmctx`, the fuel cell) survive either way. This holds for an **identified** callee of any kind: a
  guest callee (a direct call or a `call.dyn`) writes only its own frame, below this `rsp`, and so
  tags no caller buffer, so a frame pointer sitting in an argument register across it — a
  `mem_base` or fuel-cell pointer left there as scratch — is not something it writes through and is
  ignored. Only an **unidentified** callee, whose target and thus whose writes are unknown, forces
  the full data-slot clear, the sound fallback. (#2739: keying that clear on the contract being
  argument-less rather than on identification dropped exactly those context spills across a
  `call.dyn` in a loop, so the reloaded fuel cell read `Unknown`, its refill decoded as an
  unidentified call, and `rsp` fell to unknown — cascading a whole function to a false rejection.)
  Every host call that *does* write a caller-frame pointer must still tag it (the fiber and thread
  status words, the signal record, the `call.cap` buffer), or the validator would miss that write.
  The `call.cap` buffer is one per function, `CAP_BUF_WORDS` (32) words of its frame, handed to the
  thunk as its second argument: the call's arguments in the first 16 words, its result slots in the
  next 16, which the code zeroes before the call, so the two never overlap and the host reads the
  arguments in place. The verifier holds every
  host-dispatched call to `CAP_MAX_ARITY` (16) of each, on every tier. The buffer lives in the
  frame, not the context, because a fiber runs on its creator's context and may run on another vCPU
  at the same time as it.
- A type check proves something only on its equal edge, and only of the record whose type id it
  loaded: every register still holding that record's address. A record never changes, so the proof
  outlives a call in a register the callee keeps. `test r, r` is exactly `cmp r, 0`.
- A relocation is honored only on a call's `rel32` or a `movabs`'s `imm64`, and the bytes it patches
  are never read as a fact. A jump table's targets hold on every execution because they are derived
  in their block alone, from no assumption, behind the clamp the `cmov` rule confines.
- An access is checked at its exact width and direction (read vs write), which the decoder reports;
  where it doesn't know a width, the widest. Every GP register a form writes is reported too, so a
  stale fact (`mem_base`, a confined index) cannot survive a real overwrite — including the second
  destination the BMI VEX forms write in `vvvv` (`mulx`, `blsi`/`blsr`/`blsmsk`) and the lane/mask
  extracts to a GP register (`pextr*`, `movmskps`, `cvt*2si`, `movd`-to-GP).
- The decoder's coverage of what Cranelift can emit is pinned by a **completeness oracle** (#2603
  hole 17): a test synthesizes every form in Cranelift's own x64 assembler DSL
  (`cranelift-assembler-x64-meta`, what the backend's encoder is generated from) and checks the
  decoder either rejects it or agrees with iced-x86 on its length, its memory operand, its GP
  write-set, its implicit rsp change and its control flow, and exactly on each access's direction
  and width. Exactness runs both ways: a write taken for a read escapes the write checks, and a read
  taken for a write makes a constant load look like a store to rodata, which would refuse correct
  code once the validator fails closed (#2813). EVEX has its own read table, since EVEX puts stores
  in opcode slots where VEX has loads. A Cranelift upgrade that adds an encoding the decoder does
  not model fails that test, not a user's compile. The oracle checks the **complement** too: a
  vector-map form Cranelift's encoder emits in no `(map, mandatory-prefix, opcode)` combination must
  decode as rejected, so the decoder's allowlist of emitted opcodes cannot drift wider than the
  encoder (#2856).
- The vector maps (`0F`/`0F38`/`0F3A`, legacy and VEX/EVEX) are **default-deny**: an opcode in no
  `(map, prefix, opcode)` Cranelift emits is rejected by a hand-written allowlist, not classified by
  the permissive vector default, so an unmodeled form (a wide store read as a narrow one, a GP-writer
  read as XMM-only) is never admitted on the decoder's word once the gate fails closed (#2856, hole
  17). Legacy and VEX share the allowlist — the same key is the same operation, and a cross-encoding
  key is `#UD` — while EVEX, which remaps the slots, has its own.
- A form whose address isn't `[base + index·scale + disp]` (fs/gs, `0x67`, `xlat`, `bt* [mem], reg`)
  is rejected, not modeled; so is an EVEX compressed-`disp8` operand, whose scale is a per-form
  property the bytes don't carry (Cranelift's pool/stack operands use `disp0`/`disp32`), a 16-bit
  push or pop and `pushf`/`popf`, which move rsp where the transfer models no change, the
  `fxsave`/`xsave` family (`0F AE` memory forms), which access a span the decoder does not size
  (Cranelift emits only the register-form fences there), and the one-byte segment push/pop and BCD
  opcodes invalid in 64-bit mode. Each is a form Cranelift's lowering never emits, so rejecting it
  costs real code nothing.
- The native frame is confined by the overflow check (I5), not the window mask. The check is
  recognized by the facts it compares — a stack pointer `RED_ZONE` below the current `rsp` against
  `stack_limit` — so both the `mov r,rsp; add r,-RED_ZONE` and `lea r,[rsp−RED_ZONE]` forms qualify;
  its not-below edge marks the state checked, and a body call is rejected unless it is. A
  prologue/trap **safepoint** is exempt — a bounded call the same `RED_ZONE` margin covers, like the
  pre-check register spills (`STACK_GUARD.md`), marked `Contract::safepoint`: the fuel refill rides
  the prologue fuel check *before* the overflow check, and `emit_trap`'s `-g` `trap_capture` call
  rides each trap path. The async-signal delivery calls (`sig_take`, the guest-handler dispatch,
  `sig_return`) are **not** exempt: `emit_signal_check` runs *after* the overflow check (#932), so the
  guard fires before any host call or handler dispatch touches this frame and they are dominated like
  any body call. A frame deeper than `RED_ZONE` below entry is rejected, bounding every stack access
  the frame policy admits.

**Spectre.** Window indices are confined only branchlessly (a `cmov`, a mask, a constant), so the
validator also pins D63's Spectre-v1 hardening (§4).

### Scope
- **In scope:** architectural escape; hostile/malformed/adversarial IR; **Spectre**
  (managed, not eliminated — see below).
- **Non-goals / out of scope:** intra-domain self-corruption (§1); covert/timing
  channels (mitigated, residual leak accepted — §9); **availability / DoS (D48): a
  non-goal — bounded by metering (fuel/quota/preemption) + the kill path, contained
  not prevented** (incl. the §17 GPU coarse-preemption weak spot); hardware fault
  injection (rowhammer/voltage — below our trust line, noted not defended); the
  correctness of our own build toolchain producing the JIT (trusted).

### Microarchitectural posture (one precise statement)
I1–I5 prevent **architectural** escape. They do **not** prevent **microarchitectural**
leakage (Spectre, covert channels); that is *mitigated, not eliminated* —
the confinement clamp (I1's `& (reserved−1)` on the access address is a data
dependency, so it confines Spectre-v1 speculation too — §4), retpoline/eIBRS on
indirect dispatch, IBPB/BHB + VERW + L1D flush on distrust-domain switch, no SMT
across distrusting domains (§9). **The robust distrust boundary is a separate process** (§2). In-process
isolation (tiers 0/1) is defense-in-depth, never a hard Spectre boundary.

### Fail-closed
Verification rejects on any error; every runtime check (bounds / type / generation /
guard) traps to §5 detect-and-kill. The system only ever fails toward
"reject/kill the guest," never toward "let it through."

### Handler hygiene (authority-TCB rules)
A capability handler must: treat borrowed guest buffers as **hostile and volatile**
— validate-on-use, copy if stability is needed, **no TOCTOU** (a concurrent guest
thread may mutate a borrowed buffer mid-call, §12/§13); exercise **only the caller's
authority**; and (fast in-process runtime) stay **secret-less** (§9). These rules
are what keep an authority-TCB bug from becoming an escape.

### Residual risk (honest)
Per the contract, escape-freedom rests on JIT/runtime correctness, which **this team
cannot certify** (§18). The mitigations are the differential interpreter-oracle, the
isolated confinement-fuzz unit, and verifier fuzzing — strong bug-finders, not proofs.
**Closing the gap to "certified" is the separate post-MVP workstream** (expert
review, fuzzing infra, audit), tracked as open-ended in §18.

---

## 3. Execution model & verification  [SETTLED]

- Typed **SSA** over a **CFG of basic blocks**, with **explicit typed block
  parameters** (no phi nodes).
- **Key discipline:** a value crosses a block boundary only as a block
  parameter, or as a **capture**: a block may name a value of a block that
  dominates it (#2454). The producer supplies the dominator tree as a parent per
  block, and the verifier checks that certificate instead of computing
  dominance — verification stays a linear forward type-check pass (check operand
  types; check branch arguments match the destination block's declared
  parameter types; check each edge and capture against the parents). Keeps the
  verifier — which is security-critical TCB — simple.
- **Irreducible control flow is supported natively.** No relooper, no
  structured-control-flow straitjacket. This is a direct target for LLVM-style
  producers and feeds register allocation directly in the JIT.

### Four backends, one runtime kernel, one observable behavior (the parity invariant)  [SETTLED]
The same verified IR is executed by **four backends** — each a distinct *execution strategy* (how
IR becomes execution), each with a distinct job. Production execution rides **one shared runtime
kernel** (`temen-kernel` + `temen-runtime`, `#3187` / `#3191`) across `RunMode::{Cooperative,
Parallel}`, eliminating the deleted legacy per-engine runtimes (`temen-interp`'s 45k-line tree-walk
runtime and `temen-jit`'s 16k-line `os_thread_rt`/`child_exec`/`instantiator_rt`/`fiber_rt`/
`jit_proc`/`native_scope` stack). This is the canonical naming; use these names (see "Naming
standard" below).

1. **`OpOracle`** (`temen_interp::run`; crate `temen-interp`, ~2.8k lines) — walks the SSA IR
   directly. This is the stateless pure-IR reference **oracle**: `#![forbid(unsafe_code)]`, total
   and panic-free *even on unverified input* (safe to drive from a fuzzer, §18). Together with
   `temen-spec`, it defines pure-IR op, trap, linear-memory, `setjmp`/`longjmp`, and IR-anchored
   fuel semantics. It carries no `Host`, no capabilities, no concurrency runtime, and no durability
   (host/concurrency ops fail closed with `CapFault`/`FiberFault`/`ThreadFault`).
2. **bytecode interpreter** (`Engine::Bytecode`; crate `temen-bytecode`) — the IR lowered to a
   flat, operand-resolved bytecode with threaded dispatch (`#![forbid(unsafe_code)]`), driven by
   `temen-runtime`. It is the **portable** production path (native + browser/wasm64) and backs
   `RuntimeDebugSession` (`temen-dap`).
3. **Cranelift JIT** (`Engine::Cranelift`; crate `temen-jit`) — the production native **speed**
   path (§9), driven by the same `temen-runtime` kernel.
4. **wasm-JIT** (`Engine::WasmJit`; crate `temen-wasm-jit`) — emits WebAssembly from the IR so hot
   guest compute runs on a wasm engine's optimizing tiers (§21, `BROWSER.md`). Fail-closed like the
   Cranelift JIT: anything outside its subset (`Error::Unsupported`) stays on `Engine::Bytecode`,
   which drives it. It is a **leaf accelerator, not a peer driver** — it never runs
   concurrency/cap-call/fiber ops itself; those fold to `Engine::Bytecode` underneath it.

> **Invariant:** on every verified pure-IR module, all four backends produce **identical observable
> behavior** — same results, same trap kind, same final memory window, same IR-anchored fuel
> safepoints; and on every runtime protocol (threads, fibers, futexes, §14 children, offers/serve,
> signals, durability), `Engine::Bytecode` and `Engine::Cranelift` share **one** `temen-runtime`
> implementation (INVARIANTS #9/#15).

**Backend ≠ platform.** *Execution strategy* (the four backends above) is orthogonal to
*platform* — where the engine runs: **native** vs **browser** (a wasm host). Each platform runs a
subset of the backends: native runs {`OpOracle`, `bytecode`, `cranelift`}; browser runs
{`bytecode`, `wasm-jit`}. In particular `temen-runtime` + `temen-bytecode` compiled to wasm32/wasm64
and shipped in the browser (§21, `browser/`) is *not* a fifth backend — it is backend 2 on the
browser platform. Do not confuse this *outbound* direction (the VM compiled *to* wasm) with the
inbound `temen-wasm` frontend (wasm bytes → IR, §20), nor with the wasm-JIT (IR → wasm bytes).

**Naming standard.** Because there are now two JITs, **never write bare "JIT"** — it is ambiguous.
Say **"Cranelift JIT"** (backend 3, `temen-jit`; "native JIT" acceptable) or **"wasm-JIT"**
(backend 4, `temen-wasm-jit`). "oracle" names a *role* (`OpOracle` + `temen-spec` for pure IR),
never a specific production runtime. "bytecode in wasm" / "interpreter-in-wasm" names backend 2 on
the browser *platform*, never backend 4. Short ids: `op-oracle` (historical `tree-walk`),
`bytecode`, `cranelift`, `wasm-jit`; platforms `native`, `browser`.

**`OpOracle` is the root pure-IR oracle** against which every fast backend is continuously
differential-tested:
- the **bytecode interpreter is held bit-exact** against it (results, trap kind, remaining fuel,
  *and* float/NaN bits all identical; `crates/temen/tests/bytecode_diff.rs`);
- the **Cranelift JIT is held exact** against it *modulo* cross-backend float-NaN bit patterns,
  which are host-defined and deliberately unpinned (§3b; `crates/temen/tests/jit_diff.rs`);
- the **wasm-JIT is held against `OpOracle`** the same way — NaN-insensitive, since the wasm
  engine's NaN propagation is likewise host-defined — on its supported subset
  (`crates/temen-wasm-jit/tests/differential.rs` and sibling `mixed`/`cross_tier`/`entry_data`/
  `simd` gates, whose `oracle()` helpers run `temen_interp::run`).

Runtime protocols (concurrency, capabilities, offers/serve, signals, durability) are single-path
inside `temen-kernel` + `temen-runtime` and verified by **Loom**
(`crates/temen-kernel/src/loom_tests.rs`), deterministic `RunMode::Cooperative` replay,
cross-engine runtime differential tests (`crates/temen-runtime/tests/runtime_diff.rs`), and
fuzzing. Where a fast backend does not implement an op, that module is excluded from its
differential corpus; every op it *does* support must match exactly. This agreement is what lets the
JITs (the dominant escape-TCB, §2a) and the bytecode path be trusted: all are checked, continuously
and generatively, against a small, auditable, `unsafe`-free oracle.

---

## 3a. Type system, value model & binary encoding  [SETTLED]

Continuation of §3 — the actual IR, its types, and how it serializes. Verification
(security-critical TCB) is the design driver throughout.

### Two-class value model
**Plain data is forgeable because it is confined; capability *indices* are
forgeable too, but inert because authority lives in the per-domain table, not the
index.** The split is defined by what a forged value can do:
- **Plain data** — scalars (`i32`/`i64`/`f32`/`f64`/`v128`) and **pointers**. A
  forged pointer is harmless: every access is bounds-checked + MMU-confined to the window
  (§4) and traps if out-of-window, so the worst case is the guest corrupting its *own*
  memory (allowed). So
  plain data is **freely forgeable and interconvertible** (int↔ptr↔float-bits,
  pointer arithmetic, tagging) — non-negotiable, because C/Rust do exactly this.
  `i8`/`i16` exist only as memory access *widths*, not SSA value types (tiny
  lattice → trivial verifier) — the wasm tradeoff; its compromises (frontend
  truncation burden, no narrow-width atomics) + the recommendation are in §3b
  "Narrow integer types".
- **Capabilities** — **handles** and **function references**, a **typed-index**
  class: `handle<Interface>`, `funcref<Sig>`. **The unforgeability is *positional*,
  not value-level.** A handle/funcref value is a plain **index into a per-domain
  table** (the handle table; the function table), so it may live in a register or
  spill to guest memory like any integer — and **forging the bit-pattern is inert
  (D37):** an out-of-range index traps, and an in-range one can only re-select a
  capability *this domain was already granted*, re-checked against its declared
  type at the call. Authority binds to the **table entry**, not the bearer index
  (§7). You populate the table only by grant, attenuation, or capability-call
  result — there is no opcode that *adds an entry* from plain data — but the
  *index* itself is ordinary forgeable data. The `handle<I>`/`funcref<Sig>` type is
  what the verifier tracks so `call.cap`/`call.dyn` are statically typed; it
  is **not** a claim that the value is unforgeable. (This supersedes earlier
  "sealed class / no forge opcode" language: the security comes from the table
  holding only granted authority, so we do **not** rely on sealing the index.)
  - **C function pointers** lower to exactly this: an integer index into the
    function table, dispatched by `call.dyn` with a runtime type check.
    Forging confines to your own table (cannot reach host code). The standard wasm
    limitations follow — funcptr↔dataptr casts and funcptr arithmetic don't carry
    meaning across the boundary — and are accepted (§3b lowering notes).
  - **Index values are backend-local — a differential-oracle caveat (fiber case now
    resolved).** Because a handle/funcref/§12-fiber index is *positional*, its concrete value
    is whatever the backend's table assigns; the **interpreter and JIT may number the same
    logical entity differently** and still each be self-consistent. The known case was
    **`cont.new` fiber handles**: the interp's table held the root computation as fiber-slot 0
    (first handle 1) while the JIT runs the root off-table (first handle 0), and a *forged*
    handle masked to different slots. That was **safe** (numbering is internal; resolution is
    confined to the domain's own table) but made a fiber-handle *value* non-observable to the
    interp↔JIT differential. The D57 3b-i **run-shared fiber registry** (§23)
    unified the namespace — the interp registry, like the JIT, holds only `cont.new`-created
    fibers, so handles are `0, 1, …` on **both** backends, the fiber fuzzer lets handle values
    flow into compared output, and `jit_fibers::fiber_handle_values_match_across_backends`
    pins the absolute numbering. The 3b-ii **JIT shared table** (`fiber_rt::SharedFiberTable`)
    extended the unification to *multi-vCPU* runs: handles allocate from one domain-wide
    namespace and forged handles mask over the same table shape on both backends
    (`jit_threads::fiber_namespace_is_domain_wide`). With 3c (migratable fibers, D57) the
    last staged divergence closed too: a **foreign vCPU's resume** migrates the fiber on
    *both* backends — pinned by `jit_threads::fiber_suspended_on_root_migrates_to_spawned_vcpu`
    and the randomized-migration differential in `fiber_fuzz`.
- **Pointers** are a CHERI-ready-but-erasable refinement of `i64` (§10): off-CHERI
  a no-op; the type exists for the JIT's confinement and a future CHERI *host* backend.

**Central safety theorem (what the verifier + runtime buy):** escape is impossible
because (a) the memory model confines all plain-data access (bounds check of the final
effective address + guard region, trapping out-of-window, JIT-enforced — §4), (b) **the authority tables
contain only granted capabilities, so a forged index is inert** — it traps or
re-selects one of the domain's own grants, type-re-checked at the call (D37),
(c) control transfers are typed + the control stack is out-of-band (§5). The guest
may mangle plain data arbitrarily — including handle/funcref *indices* — and still
cannot escape: the index space is confined to the domain's own tables, and the
tables are the only thing that maps an index to authority. Note (a) is enforced by
**JIT codegen (the trap-confinement lowering), not the verifier** — the verifier secures
typing, control flow, and table-index ranges; confinement of memory is the
confinement pass (§4, §18). "Verified ⇒ cannot escape" is shorthand for "verified
**and** the trap-confinement lowering is correct."

### Binary encoding
Design goal: **decode and verification fuse into one linear forward pass, no
fixups.** Three choices deliver it:
1. **Block-local value numbering.** Within a block, values index sequentially —
   block parameters `0..k-1`, then the block's captures, then each instruction's
   result takes the next index. Operands reference *strictly earlier* same-block
   indices (no intra-block forward refs, no fixups). A value of block A reaches
   block B as a parameter of B, or as a **capture** B lists in its header: a
   `(block, value)` pair naming a value of a block that dominates B (#2454).
2. **A dominance certificate, checked, not computed.** Each block header names its
   **parent** in a dominator tree the producer supplies; the entry names none and
   every other block an earlier one. The verifier checks two rules, each O(1)
   against the tree's pre-order intervals: every edge `u→v` into a non-entry block
   leaves `v`'s parent or a descendant of it (rule 1, which makes every ancestor a
   dominator), and every capture names a proper ancestor's value (rule 2). No
   dominator algorithm enters the TCB. A producer that captures nothing may name
   the entry as every block's parent: that is the block-local form, and it
   verifies unchanged. (Owner decision, 2026-10-16/24, #2454; the wire records a
   parent and a capture as distances back from the block, so a near one takes one
   byte. The function decodes whole before it verifies, so a branch to a later
   block sees that block's header — there is no separate up-front table.)
3. **Inferred result types + typed opcodes.** `i32.add` vs `f64.mul` are distinct
   opcodes; the verifier computes result types from opcode + operand types and
   stores nothing per instruction. Types appear only where not inferable (block
   params, constants, polymorphic ops).

**Verification per function (one forward pass):** number the certificate's tree;
per block, seed a local type vector with its parameter types and its captures'
(each an ancestor's value, checked by rule 2), walk instructions (check operand
types, append result types), check each terminator's branch args against the
target's declared parameters and its parent against rule 1. Linear, no dominator
computation, no fixups.
**Decode and verify are fused** (one pass, one set of bounds/range/type checks) —
minimizes TCB and the window for decoded-but-unchecked state. Every length and
index is bounds-checked; nothing in the stream is trusted.

**Operand references = block-local indices** (LEB128, usually one byte), not
back-references — clearer, maps directly to the verifier's type vector.

**Module structure:** section-based (magic + version; type section incl. interface/
handle-operation signatures; imports = expected capability handles; window decl;
function bodies; data; exports). **All declarations precede all bodies**, so each
function body is independently verifiable + compilable (lazy/parallel JIT). Each body
follows its length in bytes (wire v17), so a decoder finds every body without decoding
the ones before it, and a large module's bodies decode and verify on threads (#2596).

**Instructions:** typed opcodes; constants inline; loads/stores carry access width
+ address operand (masking is implicit semantics, JIT-inserted); C11 atomics (§12);
control terminators (branch / cond-branch / br_table / return / tail-call / trap /
stack-switch). **Multi-result instructions** allowed (multi-return calls). Capability
invocation: `call.cap (handle, op-index, args…)` → handle type + op-index resolve
the signature from the type section. Stack-switching = control opcodes over a typed
continuation value (§12).

**Size:** larger on the wire than a stack machine — the deliberate cost of being an
SSA target (no producer stackification, no consumer SSA reconstruction, trivial
verifier). Handled by a naturally-compact encoding (LEB128, block-local indices,
inferred types) + standard wire compression (zstd). **No bespoke compression
scheme** (avoid complexity/TCB).

**Text format first.** Define a CLIF/LLVM-IR-flavored text form 1:1 with the binary.
In Phase 1 (§18) chibicc emits text, a tiny assembler produces binary; the text form
is the human/agent debugging interface throughout. Disproportionately valuable for
an agent-driven build.

**Two binary dialects, one container (wire v9; owner-approved 2026-07-30, unblocking
an external consumer on format standardization).** A header flags byte after the
version splits the container: the **runnable module** (`.temen`, flag 0 — the
untrusted-input TCB path, `decode_module`) and the **object / link unit** (`.temeno`,
flag bit 0 — `decode_unit`, the linker's binary input). Only the object dialect
carries the D-LINK scaffolding: the `data.ptr` relocation section, the data-export
section, and the link-form `data.self`/`data.sym`/`data.top` opcodes (and `ref.sym`, another
unit's function as a value in code, #2203).
`decode_module` rejects the object flag **at the header**, so link scaffolding stays
unreachable from the runtime load path — the fused decode+verify pass is unchanged;
reserved flag bits fail closed. Both dialects are one linear pass with no fixups
(the link forms ride inline as instructions, position-independent — the retired
`(func,block,inst)` reloc-table shape stays retired). An object's in-band export
tables replaced the `.syms` sidecar (retired and removed — exports ride in the
artifact in every form); `temen-run --link` is the CLI driver.

---

## 3b. IR specification (Phase 1)  [SETTLED]

The concrete spec the verifier + interpreter are built from. **The IR is total:
every operation produces a defined value or a defined trap — there is no undefined
behavior at the IR level.** Source-language UB (C) is resolved by the frontend into
defined IR; the verifier/JIT never reason about UB. This is load-bearing for
security — UB in a sandbox IR would void the escape guarantee.

### Instruction set (MVP)
- **Constants:** `i32.const i64.const f32.const f64.const`.
- **Integer arithmetic** (i32/i64): `add sub mul` (two's-complement **wrap**),
  `div_s div_u rem_s rem_u` (**trap** on /0; `div_s` traps on INT_MIN/−1 — `rem_s`
  does **not**: only the quotient overflows there, the remainder 0 is representable,
  so it returns 0, wasm-identical — as both backends and `temen-spec` pin),
  `and or xor shl shr_s shr_u rotl rotr` (shift amount mod bitwidth), `clz ctz
  popcnt`.
- **Integer compare** (→ i32 0/1): `eq ne lt_s lt_u le_s le_u gt_s gt_u ge_s ge_u
  eqz`.
- **Immediate operands** (#2585): a binary integer op or a compare may carry its right operand
  as a constant instead of naming a value (`v2 = i32.add v0 5`; `IntBinImm`, `IntCmpImm`), with
  the same semantics as the constant it stands for. An `i32` immediate is held sign-extended, and
  the verifier rejects one that isn't. Producers emit the register form and run
  `fold_immediates` after `raise`: it moves each constant of an op's own block into the op (a
  commutative op swaps its operands, a compare turns around) and deletes the constants nothing
  else reads. Constants were a third of all instructions, three quarters of them read once by an
  integer op.
- **Float arithmetic** (f32/f64, IEEE 754, no traps): `add sub mul div sqrt min max
  abs neg ceil floor trunc nearest copysign fma` (`min`/`max` are wasm-identical:
  NaN-propagating, with `-0 < +0` — *not* IEEE minNum; `nearest` rounds ties to
  even; `fma` is the correctly-rounded fused multiply-add, which the interpreters compute with the
  `libm` crate's function, the one temen-opt folds with, never the C library's (#2519);
  `abs`/`neg`/`copysign` are pure sign-bit ops, defined on NaN too — all pinned by `temen-spec`).
- **Float compare** (→ i32): `eq ne lt le gt ge`.
- **Conversions:** `i64.extend_i32_s/u`, `i32.wrap_i64`, `extend8_s/extend16_s/
  extend32_s` (the narrow sign-extends — *defined here + in `temen-ir`, the interpreter, **and the JIT**
  (`ireduce`→`sextend`); the chibicc frontend still narrows with shifts — see "Narrow integer types" below*);
  `trunc_sat_f→i_s/u` (**saturating default**, deterministic; trapping
  variant available), `convert_i→f_s/u`, `f32.demote/f64.promote`; `reinterpret`
  (i32↔f32, i64↔f64 — bit-level, for NaN-boxing).
- **Pointers:** `ptr.from_int` / `ptr.to_int` (free, no-op off-CHERI — the §10/§3a
  casts), `ptr.add` (offset by integer; lets the JIT/CHERI backend see pointer
  arithmetic).
- **Memory:** `{i32,i64,f32,f64}.load/store`; narrow `load8_s/u load16_s/u load32_s/u`
  + `store8/16/32` (C char/short). Address operand + immediate offset + alignment
  *hint* (unaligned allowed). Trap-confinement is implicit (JIT-inserted).
- **Atomics** (C11, §12): atomic load/store at orderings; RMW `add sub and or xor
  exchange cmpxchg` at orderings; `fence`; `wait`/`notify` (futex). *(**Implemented**
  (Phase-4 concurrency, ahead of the original plan): in the IR, interpreter, and JIT,
  alongside the `cont.*` fiber and `thread.spawn`/`thread.join` primitives — see §12, D56.)*
- **Calls** (produce results): `call <func>`, `call.dyn <funcref>` (typed;
  static check, runtime check only for dynamic dispatch), `call.cap <handle>
  <op-index>` (handle type + op-index → signature; async/sync per the operation).
- **Select:** `select <cond> <a> <b>` (branchless, same-typed).
- **Terminators** (exactly one per block): `br <blk>(args)`, `br_if <cond>
  <then>(args) <else>(args)` (two-target, no implicit fallthrough), `br_table
  <idx>[<blk>(args)…]<default>(args)`, `return(vals)`, `return_call` /
  `return_call.dyn` (tail calls), `trap` / `unreachable`.
- **Deferred to their sections:** SIMD vector ops (§17), stack-switch terminators
  for fibers/continuations (§12 — MVP is single-fiber, so stubbed).

### Narrow integer types — the wasm tradeoff  [SETTLED for the MVP; revisit at the LLVM on-ramp]
`char`/`short`/`_Bool` are carried as **`i32` SSA values** (narrow widths exist only on
*memory* — `load8/16`, `store8/16` — and `IntTy` is `{i32, i64}`). This mirrors wasm. So a
**value-level narrowing cast must be lowered explicitly**: the frontend emits `(x<<k)>>k`
(signed), `& 0xFF/0xFFFF` (unsigned), or `x != 0` (`_Bool`) — `gen_convert`/`narrow_to` in
`codegen_ir.c`. (A *missing* truncation here was a real chibicc bug: a same-IR-width cast was a
no-op, so an rvalue `(char)200` kept `200` — only the store width truncated, which hid it behind
`char c = (char)200`. Now fixed + guarded by `c_matches_gcc_narrowing_casts`.)

**Compromises we accept vs. first-class `i8`/`i16` values:**
1. The **truncation burden lives in each frontend's lowering** — a recurring bug class. Containable
   by centralizing it (done for chibicc); the **LLVM on-ramp (D54) will need the same discipline**
   when collapsing LLVM's native `i8`/`i16` to `i32`.
2. **Narrow-width atomics are not expressible** — `IntTy = {i32, i64}`, so `_Atomic char/short`
   RMW/cmpxchg have no IR form (a guest must widen to a 4-byte atomic — which touches adjacent
   bytes — or the libc omits it; today it offers only 32/64-bit atomics). The one genuine
   *capability* gap (vs. a lowering burden); rare, since most atomics are word-sized.
3. Minor IR verbosity at narrowing points — Cranelift folds the shift pair back to a sign-extend,
   so **zero runtime cost**.

**Why not add `i8`/`i16` value types:** it **widens the escape-TCB** — the JIT (the dominant
escape-TCB component, §2a) would have to lower narrow arithmetic/compares/shifts, against the
"small, separately-fuzzable codegen surface" thesis — and proliferates ops across the whole
pipeline (text/encode/verify/interp/JIT/fuzzer), for **marginal benefit**: C integer-promotes
narrow types to `int`, so narrow *arithmetic* almost never occurs; narrowness matters only at
load/store/cast/atomic *boundaries*, which the current model already covers (except atomics).

**Recommendation (revisit only if a concrete need appears — likely the LLVM on-ramp or a
narrow-atomic workload):** keep the `i32`/`i64` model; prefer the cheaper, TCB-preserving fixes
over adding `i8`/`i16`:
- **Use the already-specified `extend8_s`/`extend16_s` ops** so narrowing is one canonical,
  fuzzable op instead of a shift pair. They exist in `temen-ir`, the interpreter, **and the JIT**
  (lowered as `ireduce`→`sextend`; they ride the 4000-seed interp↔JIT differential, pinned by
  `jit_diff::jit_matches_interp_sign_extend_ops`). The chibicc frontend still emits shifts for
  narrowing casts (a future frontend can emit the op directly). This adds *no* narrow-arithmetic
  surface to the TCB.
- For any `_Atomic char/short`, emit a **CAS loop over the enclosing aligned word** in the guest
  libc (the standard lock-free narrow-atomic trick) — zero VM/TCB change — rather than adding
  `IntTy::I8/I16`.


- Traps: integer /0 and signed-overflow div/rem; out-of-window / unmapped /
  wrong-perm access (hardware fault, §4); `trap`/`unreachable`. All traps deliver to
  the host (§5 detect-and-kill); host decides kill vs signal.
- No traps: wrapping integer arithmetic, shifts (mod bitwidth), IEEE float ops
  (produce inf/NaN), saturating float→int.
- **Memory is little-endian.** IEEE-754 binary32/64, round-to-nearest-even. NaN bit
  patterns are host-defined in the default mode (fast, matches hardware) and
  **canonicalized only in deterministic mode** (§12).

### Verifier validity rules (the TCB contract)
Single fused decode+verify forward pass, O(module size):
1. **Structural:** valid magic/version; sections length-bounded; all indices
   (type/func/block/value/handle-op) in range; nothing in the stream trusted.
2. **Per function:** entry block's params = the function signature's params; every
   block ends in exactly one terminator (terminators only at block end); the entry
   names no parent and every other block an earlier one; each capture names a
   value of a proper ancestor and takes that value's type (rule 2, #2454).
3. **Per instruction:** every operand value-index < current block-local count
   (defined-earlier, no forward refs); operand types match the opcode **exactly**
   (no implicit coercion); result type(s) appended per opcode.
4. **Branches:** target in range; branch-arg count + types = target block's declared
   parameter types, exactly; a non-entry target's parent is the branching block or
   an ancestor of it (rule 1, #2454).
5. **Calls:** arg count/types = callee signature; `call.dyn` funcref type
   matches; `call.cap` op-index in range and arg types = the operation signature.
6. **Capability typing (not sealing):** `handle<I>`/`funcref<Sig>` are tracked as
   *types* so `call.cap`/`call.dyn`/attenuation ops are statically checked, but
   the *value* is an ordinary forgeable table index (D37). The verifier does **not**
   try to prove indices unforgeable — it checks index-carrying opcodes are
   well-typed and that static indices are in range; runtime bounds- + type-checks
   the entry on use. Safety is positional: the table holds only this domain's
   granted authority, so a forged index is inert.
7. **Contract:** verification is *one* conjunct of escape-freedom, not the whole of
   it — the precise statement, the full TCB, the I1–I5 invariants, and the scope are
   in **§2a**. Short form: `Verified ∧ Correct(JIT) ∧ Correct(runtime) ∧
   Correct(host/HW) ⟹ escape-free`; soundness of the JIT/runtime is the separate,
   hard problem (§18).

### Entry & instantiation contract
- A module declares an **entry function** with a fixed signature and the
  **imports** (the capability handle types) it expects as its initial powerbox.
- **Instantiate** = verify (fail closed on any error) → allocate the domain (window
  + handle table) → bind the host-granted initial capabilities into the handle
  table in declared import order → call `entry(handle_0 … handle_n, args_buffer)`.
- Args/env arrive as a buffer (or buffers) through the initial grant.
- **C `main`:** the frontend's entry wrapper initializes the C runtime — `malloc`
  built over the `map` capability (§4), stdio over the console capability — then
  calls `main(argc, argv)`, then invokes the exit capability with the return code.

---

## 3c. Function table & handle table (the index model)  [SETTLED]

Concretizes how `funcref`/`handle` values work, resolving the earlier
sealed-vs-inert ambiguity in favor of **inert typed indices** (D37).

### Unifying model
Two per-domain, **host-owned** tables — the **function table** (code) and the
**handle table** (authority). A `funcref`/`handle` value is a **forgeable integer
index** into one of them; confinement happens **at the use site** (bounds + type
check against the host-owned table), never by sealing the value.

**No guest-visible value needs to be unforgeable.** Every escape vector is closed
at *use* or by *out-of-band storage*:

| Escape vector | Confined by |
|---|---|
| memory access | bounds check of final effective address, trap out-of-window (§4) — use-site |
| indirect call `call.dyn` | function-table bounds + type check — use-site |
| capability call `call.cap` | handle-table bounds + type + liveness, **host-owned table** — use-site |
| direct call / branch | static targets, verifier-checked — no runtime value |
| **return** | out-of-band control stack (§5) — not guest-addressable at all |

So the §3a two-class model is really: **forgeable plain data (everything, indices
included), confined at use, plus the out-of-band control stack as the one thing the
guest cannot name.** The linchpin for both tables is **host-ownership** — the guest
holds indices but can never write a table entry, so a forged index only ever
selects among entries the *host* installed. This formally retires §3a's "no opcode
produces a handle from plain data" language: int↔handle and int↔funcref casts are
*allowed* (C needs them — e.g. a C `int fd` that *is* a handle index); safety is the
use-site checks, not value sealing.

### Function table
**Contents:** exactly the domain's own functions (domain-global indices across all
linked modules, §13/§14, assigned at instantiation/link). There are **no imported
host functions** (§7: all host access is `call.cap`), so `call.dyn` cannot
leave guest code and carries **zero host authority** — pure intra-guest control flow.

**Representation** — flat, power-of-two-padded slots, each the address of an **immutable record**
(the record's two fields are always read together → one cache line; the module's own records are one
contiguous array; per AGENTS.md data-oriented design):
```
struct FnRecord { type_id: u32, code: *const u8 }  // host-owned, guest-unwritable
fn_table: [*const FnRecord; pow2]                   // indexed by function index
```
A §22 `install`/`uninstall` swaps a slot's record with one release store, so a dispatch, which reads
the slot once, always checks and calls one record. A slot of two separately written fields let a
dispatch pair one install's type id with another's code (#2680). A record's type id never changes.
Its code word changes only in a module the Cranelift JIT compiles at first calls (D76), and only
from one address that runs the function to another, so whatever word a call reads runs it.
- `funcref<Sig>` value = a function index (a plain integer).
- `ref.func <funcidx>` → `funcref<Sig_funcidx>` (the index; direct, no check).
- `call <funcidx>(args)` → fully static direct call (verifier checks funcidx + types). Code the
  Cranelift JIT compiles at a function's first call (D76) calls the code the callee's record holds
  instead, read through slot `funcidx`, which names that record for the table's life: the callee
  may not be compiled yet. The target is still the host's, never a guest value.
- `call.dyn <Sig>(fref, args)` — **always runtime-checks** (D38, wasm parity;
  JIT devirtualization is a later optimization, not MVP):
  ```
  i = fref & (len-1)                  // mask, not branch → Spectre-v1 safe table load
  r = fn_table[i]                     // one load: the record this call checks and calls
  trap if r.type_id != Sig.id
  call r.code (args)                  // indirect branch → retpoline / eIBRS (§9)
  ```

**C function pointers** lower with no friction: the pointer *is* the integer index;
storing, comparing, casting to/from `void*`, and building dispatch arrays are
ordinary integer ops in guest memory — **no `table.set/get/grow` needed** (a mutable
array of function pointers is just an array of indices in guest memory). Accepted
casualties (standard wasm): function-pointer *arithmetic*, and casting a *data*
pointer into a callable funcref (a guest-internal JIT) — the latter simply traps at
`call.dyn`, which is correct for a sandbox. **Deferred:** mutable/growable
function tables and `table.*` opcodes — add only if a language demands them.

### Handle table (the powerbox)
**Representation** — flat, pow2-padded, AoS, **host-owned and outside guest-writable
memory** (same trust class as the control stack, §5):
```
struct HandleEntry {
    type_id:    u32,      // interface type
    generation: u32,      // use-after-close detection (D37); index = (generation, slot)
    methods:    *const Vtable, // per-entry dispatch table for this binding (host-owned)
    object:     *mut (),  // host-side capability state — guest NEVER writes this
}
handle_table: [HandleEntry; pow2]   // per domain, shared across its threads
```
**`call.cap <op_index>(h, args)`** — `op_index` is an immediate and the handle's
interface `I` is the static type (so the *signature* is static); the dispatch
**target is per-entry** (D45):
```
j = slot(h) & (len-1)
e = handle_table[j]
trap if e.type_id != I.id            // forged / wrong-type index → inert
trap if e.generation != gen(h)       // closed / revoked → defined trap (D37)
e.methods[op_index](e.object, args)  // dispatch through the binding's vtable
```
Consequences:
- **Dispatch is per-entry, not per-type** (D45). One interface type has many
  implementations — one per handle (the powerbox's `stdout` and a plugin's `stdout`
  are both `handle<Stream>` yet dispatch to different host code), and §14 *requires*
  this: a capability may be **pass-through** or **parent-virtualized**, and the child
  can't tell which. So the general `call.cap` is an **indirect** call through the
  entry's vtable (retpoline / eIBRS, like `call.dyn`, §9). The JIT
  **devirtualizes** it to a direct, inline-able call (§9's "inline-able to ~free")
  when it can prove the binding — e.g. a powerbox import never reassigned — exactly
  the optimization deferred for `call.dyn`. Cross-domain / slow capabilities are
  just a vtable whose entries are trampoline stubs (marshal to supervisor / ring
  submit, §9).
  - **Devirtualization is deferred, and the cost of doing it is the reason (not just
    laziness).** Today `call.cap` lowers to one fixed generic host thunk: marshal args
    into an `i64` slot array, `call.dyn` the thunk, and the **host** does the
    mask + `type_id` + `generation` resolve — the JIT does *no* authority work, so its
    role carries no authority-TCB. Devirtualizing pulls binding-resolution and
    check-elision *into* the escape/authority-TCB codegen, where a miscompile is an
    authority bug (wrong handler / elided liveness check) — the class AGENTS.md says not
    to invite without a concrete demand. It also fights the **compile ⊥ instantiate**
    split (§3a): the binding is set at *instantiation*, after the (parallel/AOT/lazy)
    JIT runs, so devirtualization must either couple codegen to one instantiation
    (losing compile-once-instantiate-many + the startup win), guard-and-deopt (eroding
    the gain), or re-patch at instantiation (complexity). Soundly skipping the
    `generation` re-check is moreover legal only for a **provably-stable, never-revoked**
    handle (powerbox imports), so the general case stays generic regardless. And it
    addresses only *half* the measured cost — the generic `i64`-array arg ABI is separate,
    and an arbitrary **Rust** handler can't be inlined into CLIF, so the realistic ceiling
    is "direct call + register args (~parity)," not free. **Measured (`bench/` hostcall):
    scalar `call.cap` is ~1.24× a wasm import today; the defensible §1a interface win —
    the zero-copy borrow buffer (`hostbuf`, ~1.8× *faster*) — needs none of this.** Revisit
    only if a real workload makes scalar host-call latency a measured bottleneck (D45).
  - **Update — D45 now implemented (opt-in), and it cleared the TCB concern above.** An optional
    `temen_jit::FastCapResolver` lets the embedder hand the JIT a *specialized* host fn for a
    statically-known `(type_id, op)`; the JIT emits a register-to-register direct call to it
    (resolved at compile time, and bound when the code is linked, D70), falling back to the generic
    thunk for any unclaimed op. The
    authority-TCB worry is sidestepped **by construction**: the specialized fns *delegate to the same
    `Host::cap_dispatch_slots`* the generic thunk uses, so the I2 `resolve` (mask + `type_id` +
    `generation`) is unchanged — devirtualization moves only the *boundary* (register args, no
    runtime `(type_id, op)` dispatch), never the authority check. The resolver is gated on arity
    (`n_args`/`n_res`) so an odd-signature `call.cap` can't C-ABI-mismatch the fn. A fast fn is
    `(vmctx, handle, a0…) -> i64` and finds the powerbox and the window through the context, as the
    generic thunk does (#2534). The production
    powerbox (`temen-run`) fast-paths the window-independent hot op (`Clock.now`; `Blocking.work`
    rode the same path until the mock left the product powerbox — CONSOLIDATION §5a).
    **Measured: hostcall ~1.24×→ ≈0.67× (≈1.5× *faster* than a Wasmtime import)** — the register-ABI
    win was larger than the "~parity ceiling" predicted, since it also drops the generic `i64`-array
    marshalling *and* the host-side dispatch. See HANDOFF §10 (Benchmarking "D45") + `jit_diff::fast_cap`.
- A forged handle index is **inert**: it traps (wrong type / dead generation /
  OOB-masked-to-wrong-type) or selects one of *this domain's own* granted type-`I`
  capabilities. The guest never supplies `e.methods`/`e.object` (host memory), so it
  cannot aim a handler at arbitrary code or an arbitrary object — only at
  host-installed grants.

**Attenuation needs no new IR.** `subdir`, `readonly`, `Connector`-narrowing, etc.
are simply **interface operations whose result type is a handle**: the host allocates
a new, more-restricted entry in the *caller's* handle table and returns its index.
Since `call.cap` results can already be handle-typed, attenuation and the initial
powerbox (instantiation fills the first N entries, §3b) reuse the existing mechanism
— zero extra surface.

**Buffer args** (`(ptr,len)` + own/borrow, §7) are validated at the trampoline: the
ptr is a guest window offset, so the trampoline bounds-checks `(ptr,len)`
against the window before the host borrows it in place (§9's "arg bounds-check").

### Verifier delta
- `ref.func f`: `f` in range → result `funcref<Sig_f>`.
- `call.dyn Sig`: operand `funcref`; args match `Sig` params; results = `Sig` results.
- `call.cap op_index`: operand `handle<I>`; `op_index < I.op_count` (static, type
  section); args/results match `I.ops[op_index]` (results may be handle/funcref-typed).
- int↔funcref and int↔handle conversions allowed (plain-data-like) — use-site checks
  carry safety.

### Uniform pointer tagging (`[tag:8][gen?][index]`)  [SETTLED — owner-approved 2026-08-04]

A dynamic-language guest wants a **single tagged-value representation** across every
pointer-like kind it manipulates. Temen makes that uniform by reserving the **top byte
(bits 56–63) of every pointer-like value for the guest's tag** and never using it
itself. Concretely, all four kinds share the layout `[tag:8][generation?][index]` —
tag at a *fixed* offset, index at the bottom, an optional generation between:

| Kind | carried width | generation | index/payload | tag cost |
|---|---|---|---|---|
| **data pointer** | i64 | — | window offset (≤ `reserved_log2` < 56) | none — masking already strips high bits (the `gc.roots` top-byte mask, §21) |
| **funcref** | i64 | — | function-table index | none — no generation; `call.dyn` masks `& (len-1)` |
| **import/cap handle** | **i32** | 21 bits | 10-bit slot (`CAP_LOG2`); bit 31 clear, so a handle is never negative or a grant tag (#2365) | none — the handle lives in the low 32 bits of a 64-bit tagged cell; `call.cap` truncates to `i32`, dropping the top byte |
| **fiber handle** | i64 | **32 bits** (was 40) | 24-bit slot (`MAX_FIBERS=1<<24`) | generation trimmed 40→32 to vacate the top byte |
| **thread / §14 child handle** | **i32** | 21 bits | 10-bit slot of the domain's one child table (`temen_ir::handles`), packed as a cap handle is (#2043) | none — as a cap handle |

Three properties make this coherent rather than four ad-hoc conventions:

1. **Tag at a fixed offset.** The tag is always bits 56–63, so tag-extract is one op
   (`>> 56`) regardless of kind — the *only* field at a fixed position. Generation and
   index widths vary per kind (and *should* — 256 caps need 8 slot bits, fibers 24);
   only the tag is fixed.
2. **Index at the bottom ⇒ auto-stripped at use.** Every use site already masks the low
   bits to recover the reference — `fref & (len-1)`, `slot(h) & (CAP-1)`, the window mask
   on a pointer — so tag and generation above it are ignored at use with **no untag op**.
   (This forces index-at-bottom: generation-at-bottom would let `& (len-1)` mask the
   generation and break dispatch.)
3. **Generation is *masked*, not just shifted.** With a tag now above the generation, a
   resolve that did `gen = h >> shift` would drag the tag into the compare. Every backend
   masks the generation field to its width (`FIBER_GEN_MASK`/`GEN_MASK`) so a top-byte tag
   is inert — pinned by unit tests on both backends and the existing interp↔JIT fiber
   differential (§9 / invariant 9).

**Thread/vCPU handles are not a separate kind** — they share the fiber-handle namespace
(the domain-wide `SharedFiberTable`, §23), so they inherit the fiber layout. **`type_id`s
are excluded** — they are structural comparison tokens (D59), not table references, and
carry no free top byte.

**The errno channel constrains *where* you tag.** The capability ABI returns
`handle | -errno` in a signed `i32` (§5, invariant 5); callers test the sign. So the raw
handle stays **untagged at the ABI boundary** — a guest checks the sign of the `i32`
result, then promotes the good handle into a 64-bit tagged cell where the tag (bits 56–63)
sits clear of the `i32` sign bit (bit 31). Equivalently: the tag never rides on the value
the runtime sign-tests. This is why tagged values are 64-bit cells, not tags stamped into
a 32-bit `int fd` in place (which would shrink the cap generation 24→16 *and* collide with
the sign convention).

**Cost.** Runtime cost is zero — the masks are the same single AND the use sites already
emit, and data pointers/funcrefs/cap handles need no change at all. The only behavioral
change is the fiber-handle generation trim (40→32 bits), lowering fiber ABA resistance
from ~1.1T to ~4.3B recycles of one slot — far beyond any real churn, and a generation
wrap was never an escape anyway (a stale handle re-selects one of this domain's own
current grants, re-checked by `type_id`, D37). The global commitment this bakes in —
`generation + index ≤ 56 bits` on every kind (window ≤ 2^56 = 64 PiB) — is recorded as
**INVARIANTS.md §11**.

---

## 3d. C ABI & frontend lowering (Phase 2)  [SETTLED]

How the chibicc-style frontend lowers C to the IR. Resolves the §18 "C ABI"
checklist item. Two settled decisions — the **out-of-band control stack** (§5) and
**windowed (trap-confined) memory** (§4) — *force* most of the ABI's shape; the rest is
chosen for simplicity (AGENTS.md) and wasm-parity (§1a), since the MVP is a
whole-program single module that links to no external platform ABI.

### The forced two-stack split
A pointer to an address-taken local must be a **window offset** (so access through
it is bounds-checked + confined, §4). The control stack is **out-of-band** (§5), *not* in
the window — so an address-taken local cannot live there, or its `&` would name a
location outside the window (and trap). Hence the SafeStack split:

| Stack | Where | Holds | Guest-addressable |
|---|---|---|---|
| **Control stack** | out-of-band (Cranelift-managed machine stack) | return addrs, callee-saved regs, SSA spills | **No** |
| **Data stack** | in the window, per-thread, guard-paged (§5) | address-taken locals, by-value aggregate copies, `alloca`, varargs buffers, `sret` slots | Yes (confined) |

The frontend manages the data stack through a **data-SP**, an ordinary value it threads
through its own code: temen-llvm passes it as each function's first parameter (§20). The VM
never reads it. A new fiber or vCPU gets its data stack from its creator: `cont.new` and
`thread.spawn` carry two `i64` words of the creator's to the fixed entry `(i64, i64) -> i64`,
and a frontend with a data stack passes the new stack's base as the first. Overflow hits the
guard page → fault → §5 detect-and-kill; frames larger than a guard page emit a stack-probe
(stack-clash mitigation).

**This split *is* the fiber model.** A stackful fiber (§12) owns the **pair** of
stacks — control + data. The runtime owns the control stack and switches it. The
data-SP is an ordinary value in the fiber's frames, so it switches with them; window
base/mask and the table bases are per-domain (shared, constant). The control stack lives in VA unreachable by guest
masking (CFI) but is **charged to the guest's quota** (§15) so a fiber-bomb OOMs
itself, not the host (§12). Nothing in this ABI dangles across a suspend: all
§3d data (aggregates, `alloca`, varargs, `sret`) lives on the data stack, which
travels with the fiber. The stack-switch must be modeled as a **call-clobbering**
control op (§3b/§6) so Cranelift spills live values to the control stack around it.

### Local classification (address-taken vs SSA)
One frontend pass, justified by the split above:
- **SSA-value local** — a scalar never address-taken and non-`volatile` → an SSA
  value (register / out-of-band spill). Heap overruns cannot corrupt it.
- **Data-stack local** — address-taken, any array/struct/union accessed by pointer,
  `volatile`, or address-escaping → a window data-stack slot with explicit
  `ptr.add`/load/store. Cranelift never sees it as a value.

(chibicc allocates all locals to memory first; we run the reverse — promote
non-address-taken scalars to SSA. This is the pass that matters for speed.)

### Data model & type mapping
- **LP64, little-endian** (§3b): `int`=i32; `long`=`long long`=pointer=`size_t`=8 B;
  `ptrdiff_t`=i64.
- `char` = **signed** i8 (pinned; matches x86-64 / chibicc). `_Bool`=i8 (0/1).
  `short`=i16. `i8`/`i16` are access widths only (§3a); arguments take the usual C
  integer promotions to i32.
- `float`=f32, `double`=f64, **`long double`=f64** (no 80-bit; pinned).
- `enum`=i32 unless declared wider. **Function pointers = funcref indices** (§3c),
  stored as integers in memory.

### Struct/union layout
Adopt the **standard C / x86-64-SysV layout rules** — natural alignment, tail
padding to the struct's alignment, little-endian bitfield packing. chibicc already
implements them and the whole-program MVP needs no external-ABI compatibility, so
"standard and well-understood" beats novel. `sizeof(void*)`=8.

### Calling convention (guest↔guest)
IR signatures are typed; Cranelift assigns machine registers. The C-level mapping:
- **Scalars** (int/float/pointer) → direct typed IR params (with C promotions).
- **By-value aggregates → by hidden pointer everywhere (D39).** All by-value
  struct/union args and returns pass via a caller-allocated copy in the data stack;
  returns use an `sret` hidden first pointer the callee writes through. Only scalars
  pass directly. This is the simplest correct rule and ~wasm parity (clang's wasm
  ABI is essentially this); register-classification (unwrapping small structs) is a
  deferred optimization, not MVP.
- **Varargs** → clang-wasm-style: the caller marshals variadic args
  (default-promoted) into a contiguous **data-stack buffer** and passes a pointer as
  the trailing hidden arg; `va_list` = that pointer, `va_arg` = load + bump. No
  register-save area.

### Globals / statics → data segments
- Initialized globals + string literals → module **data section** (§3a), copied to
  fixed window offsets at instantiation. `&global` = a ptr constant.
- BSS → a zeroed window region (size + offset only; the window is zero-filled).
- **Const globals + string literals → a read-only data segment (D40):** mapped RO
  via the memory capability (`protect`, §4) at instantiation; a write faults →
  §5 detect-and-kill. One extra `protect` call buys cheap self-corruption detection.
- **`_Thread_local` deferred** to when threads land (MVP is single-thread); treated
  as an ordinary global until then.

### `malloc`/`free` = guest code over `map`
Not a VM primitive. The frontend's mini-libc implements `malloc`/`free`/`calloc`/
`realloc` as **guest C** managing a window heap region, grown via the **`map`
capability** (§4), guard-page-bracketed (§5). MVP allocator = simple free-list/bump;
the shipped `<stdlib.h>` allocator now **grows the heap into the reserved-window tail via the
`map` capability on demand** (the early "fixed-size window" bump-within-a-pre-mapped-heap
simplification is superseded — see §4 / §3e).

### Phase-2 C subset (the "compilability proof" target)
- **In:** `alloca`/VLAs (data-SP bump); computed `goto` (native — irreducible CFG,
  §3); the full scalar/aggregate/vararg conventions above; **`setjmp`/`longjmp`**
  (the `<setjmp.h>` non-local jump — chibicc lowers `setjmp`/`_setjmp`/`sigsetjmp`
  and `longjmp`/`siglongjmp` to the runtime `setjmp`/`longjmp` ops: a checkpoint of
  the frame's resume point keyed by the `jmp_buf` address, and an unwind-and-re-enter
  on the same buffer. Interp tier — JIT parity and the `sigsetjmp` mask (pending async
  signals) are follow-ups. This is the bash keystone, #795).
- **Deferred:** C++ EH → lower onto the §6/§12 stack-switch primitive;
  `_Thread_local` (with threads).
- **Out:** inline asm; 80-bit `long double`.

---

## 3e. MVP capability set  [SETTLED]

The first concrete interfaces the §3c handle table dispatches and the §3d C runtime
calls (`malloc` over `map`, stdio, `exit`). Resolves the §18 checklist item. Four
interfaces — `Stream`, `Exit`, `Clock`, `Memory` — plus the powerbox layout. (A fifth,
`SharedRegion` (§13), has since landed as a host-granted interface — *aliasing only*; its
`create`/`grant` are a §14 follow-up. A backing can now be a real host **file** as well as a
`memfd`, so an mmap-capable fs cap aliases a granted file into the window zero-copy —
the file-backed-mmap bridge, `MMAP_CAPABILITY.md` §4b.)
**These four are not special:** they are ordinary instances of the general,
host-extensible capability mechanism (§7 "Host-defined capabilities &
discoverability") — a host adds new capabilities the same way the runtime provides
these.

### Shared conventions
- **Invocation:** `call.cap <handle> <op-index> args… → results` (§3c); each
  interface is a fixed numbered method table; op-index + interface type are static,
  so the handler is a compile-time-constant direct call.
- **Args (§7 calling convention):** scalars in registers; **buffers as
  `(ptr: i64, len: i64)`**, **borrow-only** in the MVP (host reads/writes in place;
  own/transfer reserved). The trampoline validates `[ptr, ptr+len) ⊆ [0, size)` —
  violation → `-EFAULT` (recoverable guest bug, not an escape; masking keeps it
  in-window regardless).
- **Error model = negative-errno (D42):** each op returns a signed `i64` — `≥ 0` is
  the success value (e.g. byte count), `< 0` is `-errno`. Syscall-shaped (§7), maps
  1:1 onto the C libc shim. Errors **do not trap**; traps stay reserved for
  escape/fatal (§3b).
- **Sync now, async later:** blocking-capable ops (`Stream.read/write`) are
  **synchronous** in the MVP (single fiber → §12 ordinary blocking). The §12
  submit/complete async form is added later **without changing the interface**.
- **§9 cost-ladder placement:** `Clock` → path 2 (vDSO-style read); `Stream` r/w →
  path 4 (direct confined syscall on a granted fd); `Memory` → path 3 (confined
  kernel syscall); `Exit` → path 6 (supervisor teardown, rare).

### Interfaces

**`Stream`** — byte stream (stdin/stdout/stderr now; files/sockets reuse it via §7
attenuation later) — **D43**:
| op | signature | semantics |
|---|---|---|
| 0 | `read(buf, len) -> i64` | bytes read `≥0` (0 = EOF) or `-errno`; borrow (host writes guest buf); blocking-capable |
| 1 | `write(buf, len) -> i64` | bytes written `≥0` or `-errno`; borrow (host reads guest buf); blocking-capable |
| 2 | `close() -> i64` | optional in MVP (exit reclaims all); included for completeness |

**`Exit`** — lifecycle:
| op | signature | semantics |
|---|---|---|
| 0 | `exit(code: i32)` | terminate the domain with `code`; **noreturn** (no results); frontend emits `unreachable` after |

**`Clock`**:
| op | signature | semantics |
|---|---|---|
| 0 | `now(clock_id: i32) -> i64` | nanoseconds; `clock_id` 0 = monotonic, 1 = realtime (Unix epoch); non-blocking |

**`Memory`** — since the CONSOLIDATION §4 fold this *is* the §14 `AddressSpace` capability
(cap_id 5; the standalone kind at cap_id 3 is retired, the id reserved): the host's
whole-window grant is `AddressSpace { 0, u64::MAX }` ("the window, whatever its size"),
and the same interface attenuates to window sub-ranges via `sub`. Window-relative,
page-aligned offsets:
| op | signature | semantics |
|---|---|---|
| 0 | `map(offset, len, prot: i32) -> i64` | commit pages; `prot` = `READ\|WRITE` (no `EXEC` — guest data is never executed as code, §3c). A range holding a page a §13 region maps → `-EEXIST`, nothing changed: a heap that grows into a mapping fails there rather than replace it (#3173) |
| 1 | `unmap(offset, len) -> i64` | decommit |
| 2 | `protect(offset, len, prot: i32) -> i64` | change perms — backs the D40 read-only const segment |
| 3 | `page_size() -> i64` | host MMU page granularity (the unit `map`/`unmap`/`protect` round to); lets a guest allocator align to the real host page (§4) |

Out-of-range / misaligned → `-EINVAL`. The Phase-3 implementation went **past** the original
fixed-size / eager-mapping simplification: the window is now a *large* reserved VA range
(`DEFAULT_RESERVED_LOG2 = 40`) with **guest-controlled growth** into the reserved tail and
kernel demand paging, so `map`/`unmap` are real (the shipped `<stdlib.h>` `malloc` grows the
guest heap through them) and `protect` backs the RO-data setup.

### Powerbox (instantiation grant)
The entry is a **paramless `_start`** (function 0, `export "_start" 0`) over the
module's **import manifest** (IMPORTS.md): each named import (`write`, `read`,
`exit`, `vm_map`, …) is a slot the host binds to a granted capability at
instantiation, and `call.import <slot>` dispatches through the binding — no
handle is ever a positional entry argument. (The original `entry(h0…h5, args)`
positional grant, and the later handle-stash bootstrap, were retired in
IMPORTS.md phases 3–4.)

**`args_buffer` layout (pure bytes, §7):** at a known window offset
(`POWERBOX_ARGS_BASE`), `{ argc: u32, envc: u32 }` then `argc + envc`
NUL-terminated UTF-8 strings packed in order. The C entry wrapper scans it to
build `argv[]`/`envp[]` on the data stack, calls `main(argc, argv)`, then exits
through its `exit` import (§3d).

**Trap-on-NULL (the guarded layout, #964/#1094):** every module uses the
**guarded** powerbox layout — its low scratch (heap words, format buffer, args
blob) sits one `POWERBOX_NULL_GUARD` (16 KiB, the max host page) higher, and
every tier reserves `[0, POWERBOX_NULL_GUARD)`: the interpreter seeds those
pages `Unmapped` (a guard fault is fatal, never the §14 recoverable kind), the
native JIT `mprotect`s them inaccessible, and the wasm tier emits a one-compare
first-byte guard (measured free). The reservation is **permanent** — page ops
below the guard are refused (the `mmap_min_addr`
analogue), which is what keeps the baked per-tier guard constants sound. The
guard is **unconditional** (#1094 — the one canonical layout): every producer
(temen-llvm, temen-leng, chibicc) shifts its scratch up, and the host seeds
`[0, guard)` for every module, so old artifacts and new coexist under the same
NULL semantics. The `__null_guard` marker export that once gated the layout is
**retired** (#1094), and `temen-llvm-translate --null-guard` is a redundant
no-op. The host seeds args at `temen_ir::module_args_base` (`guard + 128`).
The guard holds for **every window**, not just the root's (#1206): a §14 child's own
window seeds it as a root's does, and a spawned thread shares its domain's, so a child
storing at NULL traps identically on the interpreter and the emitted tier. A window
smaller than the guard skips the seed on every tier (it would unmap the whole window).

**No runtime-private shadow arena in guest memory (`#3316`, `INVARIANTS.md` #16).** The retired
`temen-durable` transform (`#2426` / `#2518`) previously kept a `ShadowArena` inside guest memory
and fenced its pages (`ShadowArena::fences`). Post-`#3316`, durable freeze/thaw captures canonical
host-side IR frames (`FrameSnap` / `TAG_FRAMES`, snapshot `v61`) with **zero** runtime-private words
in the guest window, so only `[0, POWERBOX_NULL_GUARD)` is fenced.

### Deferred
`File`/`Directory`/`openAt`, `Connector`/networking (§7), async submit/complete
forms, the own/transfer buffer bit, multi-fiber/TLS clocks, revocation — none block
the Phase-1 core loop.

---

## 4. Memory model  [SETTLED] (some details PARKED)

- Each domain gets a large **reserved virtual-address window** (2^37 = 128 GiB
  by default). Guest pointers are **offsets into the window**. The embedder may
  choose smaller windows for its process (`temen_ir::set_default_reserved_log2`,
  #2517), before its first window: a phone whose kernel gives a process 39 bits
  of address space does. The process's choice is what every window takes when
  whatever builds it names no reservation, on every engine: an entry point's root
  and every detached child, each raised to its own size.
  A window spends the process's address space whatever it commits, so every
  domain's window is held against a **process-wide pool** of it (half of what
  the host gives a process: 64 TiB on a 47-bit host, 512 default windows; 256 GiB
  on a 39-bit one) at its admission, on every engine alike, as
  its mappings are held against the pool of those (#2268). One the pool cannot
  hold is **refused there, never a host panic** (#2305): a run ends with
  `ThreadFault` before it starts, a detached spawn answers `-ENOMEM` (#2864), a fork or
  spawn `-EAGAIN`. When other mappings fill the address space first, the JIT
  refuses the window's build the same way, and the interpreter falls back to a
  heap-backed window.
- Real **demand-paged virtual memory via the host's MMU**: `map` / `unmap` /
  `protect`, file-backed mappings, guard pages, and COW are **host
  capabilities**, implemented with `mmap` / `mprotect` / `userfaultfd`.
- **Trap-confinement (guard-when-bounded, bounds-check-when-not)** (D36). An
  out-of-window access raises `Trap::MemoryFault` **at the offending access** — it is
  never masked/aliased back into the window:
  - *Bounded case (wasm32-style, the common one):* when the JIT can prove the
    effective address stays within a small reach (e.g. a 32-bit dynamic offset +
    small immediate), emit **no instruction at all** — a large guard region behind
    the window catches any escape, exactly as Wasmtime does. Zero hot-path cost,
    matching wasm32.
  - *Unbounded case (the 64-bit window):* **bounds-check the final effective address,
    then clamp it.** The check (after folding base + dynamic offset + immediate offset
    + `ptr.add`) compares against the reserved domain and traps out-of-line on
    failure; the address feeding the access is additionally ANDed with `reserved−1` —
    architecturally a no-op, since every access that passes the check already
    satisfies `addr+offset < reserved` (the power-of-two reservation is what makes the
    clamp this cheap). **Bounding the final address is load-bearing for security:**
    checking only the offset operand and then adding a large C immediate could land
    past the guard region in a neighbouring window. The check compares the dynamic
    address against a *compile-time constant* (`reserved − offset − width`), so it
    never itself overflows, and its trap block is **cold**, so the fast path stays
    inline. Within the reservation, per-page committedness (`[0, mapped)` plus any
    page the guest `grow`s into the tail) is enforced by the `PROT_NONE` guard region.
  A guard region backs both cases; any out-of-window / unmapped / wrongly-protected
  access faults to the host.
  - *Branchless confinement (D63), matching Wasmtime.* A top-level access lowers to
    `cmp; select_spectre_guard(oob, reserved, addr+offset); load` — no per-access
    branch. An out-of-bounds address is redirected (via cmov) to `reserved`, the
    first byte of the trailing guard page, so the access **itself** faults there
    (`MemoryFault`), keeping D38's clear-fault-at-the-offending-access property. This
    is the *identical primitive* default-config Wasmtime uses for bounds-checked
    heaps (`select_spectre_guard` → `cmp→cmov`); the `reserved` bound is hoisted into
    a register, so per access it is one cmp + one cmov, no branch. The machine-code
    validator (§2a) recognizes exactly this shape in the emitted code
    (`cmp idx, bound; cmovae idx, guard`, the bound usually a constant-pool operand) and
    requires the guard to be the module's own.
  - *Spectre-v1: the guard-select IS the hardening.* `select_spectre_guard` is a
    speculation barrier — a data-dependent cmov, not a predicted branch — so a
    misspeculated out-of-bounds access **also** receives `reserved` and lands on the
    guard; it can never speculatively read a neighbouring window or host memory, the
    same confinement the old AND mask gave. *Measurement corrected the earlier claim
    that our AND beat Wasmtime's cmov:* the 40-bit reservation mask is not an x86
    immediate, so the AND was a RIP-relative **load** per access, and the `trapnz`
    added a per-access **branch** — together ~1.06×/1.34× behind Wasmtime-w64 on
    `matmul`/`matmul_eb` (`confine` harness). Branchless cmov-to-guard reaches
    **0.94×/0.97×** (parity/faster). (A `trapnz`-keeping cmov variant — clamp only,
    branch kept — *regressed* to 1.23×/1.55×, confirming the branch removal is the
    win, not the cmov.) **A §14 child takes the same path**: its window is a
    reservation of its own with its own trailing guard (one window shape, #1867), so an
    out-of-child access faults on the child's guard — no nesting penalty, and no nested
    form of the check. A per-domain unhardened mode (no spectre
    guard) is deliberately NOT offered: one fuzzed configuration, no deployment has justified
    trading the hardening.
- **Confinement is one isolated lowering pass.** The bounds-check/clamp/guard logic is
  a single, separately-fuzzable JIT component ([`temen_mask`] is its shared reference)
  with the invariant *"every memory access is either proven bounded (guard-backed) or
  dominated by a bounds check of the final effective address into `[0, reserved)`
  (faulting otherwise) whose address is clamped by `& (reserved−1)` on the way to the
  access"* — not diffused through general codegen. This is the security hinge (§1a,
  §18): it is the part the verifier does **not** cover, so it is fuzzed and
  differential-tested in isolation against the interpreter and native.

**Guard sizing & the 64-bit framing (clarification).** The window is a *64-bit*
address space (e.g. 2^37 above); there is **no 32-bit index type** as in wasm32,
so the guard region behind the window does **not** need to span 2^32. It only has
to cover the largest *immediate offset + access width* the bounded case will trust
without re-proving the full base bound (pages-to-MiB of reach), because the base
itself is either proven in-window or bounds-checked. "Bounded" here means *proven by the
JIT's upper-bound analysis*, **not** free-by-type; a genuinely unknown 64-bit
address is always bounds-checked (and traps out-of-window). Two strengths of elision
follow, and they differ in what they trust:
- *Conservative (no guard reliance):* the whole access `[addr+offset, +width)` is
  proven `< size`, so no check is needed — the address is already in-window. Sound on
  **every** target — it never depends on a fault.
- *Guard-relying:* only the base is proven in-window; an `offset+width` overrun off
  the top is caught by the guard fault. Sound **only where the guard region exists**
  (see Platform support). This is the wasm32-style win, and it is gated on the guard.

#### Guard-relying base-hoist elision  [PROPOSED — not built; gated on the `trusted_reach ≤ guard_size` invariant below]

*Motivation.* Trap-confinement's one measured regression is load-dense loops over an
**unbounded base** — a pointer or the C-frontend data-SP the JIT can't prove in-window,
so every access in the loop pays the per-access check+clamp (the `matmult +5%`, `cache
+6.7%` tail; §1a). The elision analysis today is purely *conservative* (proves the whole
access `< size` from data alone), so it can never touch these: `base` has upper bound
`⊤`, so `base + (i&K)·W` is `⊤`.

*The transform.* For a loop whose accesses are `base + off_i` with `base` loop-invariant
and `off_i` **provably** `≤ B` (the existing `ub_of` analysis already yields `B` for the
`(i&K)·W` shape), lower **one** check+clamp of `base` in the loop preheader —
`if base > reserved − B − maxwidth { trap }`, then `base ← base & (reserved−1)` — and
**elide** the per-access check+clamp for every access proven within reach `B`.

*Architectural soundness (the easy half).* A passing preheader check gives
`base ≤ reserved − B − maxwidth`; the clamp is then a no-op. Every loop access satisfies
`base + off_i + width ≤ base + B + maxwidth ≤ reserved`, so it lands in `[0, reserved)` —
backed prefix or the `[mapped, reserved)` guard — exactly like a checked access. No new
architectural trust; the interpreter is unchanged (it re-checks every access; the hoist is
a JIT-only codegen optimization the escape oracle already covers by final-memory + trap
equality).

*Spectre-overshoot (the hard half — the reason this is gated).* On the **speculative**
path the preheader branch is bypassed, so `base` is un-checked. The clamp bounds it to
`base & (reserved−1) ∈ [0, reserved)`, but the elided accesses then reach
`base_clamped + off_i ∈ [0, reserved + B)`. `off_i ≤ B` holds even speculatively (it is a
data dependency — `(i&K)·W`), but the sum can **overshoot `reserved` by up to `B`**. For
the misspeculated access to stay confined (never read a neighbouring window or host
memory), the inaccessible guard behind the window must cover `[reserved, reserved + B)`.
This yields the binding contract:

> **Invariant (proposed): `trusted_reach ≤ guard_size`.** The JIT may elide a guard-relying
> access only if its proven reach `B + width ≤ guard_size`, where `guard_size` is the
> inaccessible span the allocator commits **beyond `reserved`**. A wrong bound here is a
> *speculative* confinement escape — so the two numbers are one coupled unit, owned by the
> confinement pass (§18 security hinge), fuzzed together, never set independently.

*The concrete blocker.* `crates/temen-jit/src/mem.rs` today reserves `round_up(reserved) +
**one** guard page` (4 KiB). That single page is exactly right for the *checked* path (the
clamp forces `< reserved`; `offset+width` can only nick the first guard page) but caps
`trusted_reach` at `4 KiB − width`. So the transform is safe **today only** for sub-page
reaches.

*Two scopes (the decision to lock before any escape-TCB code):*
- **Scope A — 4 KiB cap, zero allocator change.** Trust reaches `≤ 4 KiB − width` against
  the existing one-page guard. Captures the C stack-locals pattern (`sp + (i&255)·8` =
  2040 B, the §1a-named case; `locals_c`). Misses the arrays (`dot` 16 KiB; `matmult`
  ~3.2 KiB borderline). No change to the allocation or the escape-TCB memory model.
- **Scope B — enlarged guard, captures arrays.** Grow the trailing guard in `mem.rs` to a
  configurable `guard_size` (pages→MiB) and cap `trusted_reach` to match under the
  invariant above. Captures `dot`/`matmult`/`cache`. Changes the escape-TCB allocation and
  adds the cross-cutting invariant — the higher-risk half.

*Verification plan (both scopes).* (1) The existing interp↔JIT **escape oracle** already
catches an architectural mis-elision (final-memory + trap divergence). (2) A **new
speculative-overshoot fuzz probe** is required for Scope B: assert the allocator's
`guard_size` ≥ every reach the elision analysis will trust, as a property test over random
`(reserved, mapped, B, width)` — the `trusted_reach ≤ guard_size` invariant made
executable, sitting beside the `temen_mask` unit. (3) Bench: `dot`/`matmul`/`cache` recover
toward mask-mode numbers; `mem_oob`-style probes prove the guard actually faults the elided
overruns. **No escape-TCB code lands until this invariant is signed off** (the escape hinge,
no expert reviewer — §18).

*Reconciling "virtual memory" with "fast":* don't emulate an MMU — borrow the
host's. The guest gets genuine paging semantics with zero software translation,
and the bounded window makes escape impossible without per-access checks.

### Platform support  [Linux + macOS + Windows green]

Confinement itself is portable arithmetic (the trap-confinement pass, §16/D51); only the
**non-TCB PAL** — VA reserve/commit/protect/release + guard-fault→trap recovery —
differs per OS. `crates/temen-jit/src/mem.rs` is a portable window model over a small
PAL seam, cfg-selected per target. The full test suite — confinement,
detect-and-kill, the Memory cap, the interp↔JIT escape oracles, and (on unix) the
C frontend — runs green on `ubuntu-latest` (x86-64 / 4 KiB), `macos-latest`
(ARM64 / 16 KiB), and `windows-latest` (x86-64 / 4 KiB) in CI.
- **unix (Linux + macOS):** `mmap(PROT_NONE, MAP_NORESERVE)` + `mprotect` + a
  SIGSEGV/SIGBUS handler via the `cc`-built `trap_shim.c` (`sigsetjmp`/
  `siglongjmp`).
- **Windows:** pure-Rust `windows-sys` — `VirtualAlloc(MEM_RESERVE/COMMIT)` +
  `VirtualProtect(PAGE_NOACCESS)` + an `AddVectoredExceptionHandler` guard with
  `RtlCaptureContext` as the longjmp-equivalent recovery (no C shim, so it stays
  cross-`check`-able from Linux). Two gotchas the bring-up surfaced: the x86-64
  `CONTEXT` must be **16-byte aligned** (it holds XMM state stored with aligned
  moves; windows-sys types it `#[repr(C)]` only, so it needs a `repr(align(16))`
  wrapper), and the cap-buffer borrow needs a guest-window view on non-unix too
  (a portable `WindowMem`, else stdio is silent). Guest-driven Memory-cap growth
  (`map`/`unmap`/`protect` via `VirtualProtect`) and zero-overhead `SharedRegion` aliasing
  (`MapViewOfFile3` over placeholder reservations) now work on Windows too — so all three
  platforms are green with no outstanding per-OS follow-up for the MVP memory model.

The guarantee is identical across targets: same confinement, same detect-and-kill,
same elision. (Guard-relying elision is sound only where the guard region exists —
it does on all three.)

**Page size — host-page default (the "pin page size" resolution).** Page
granularity is the **host MMU page**, queried at runtime, *not* a hardcoded 4 KiB:
x86-64 is 4 KiB, Apple Silicon is a fixed 16 KiB (no 4 KiB granule exists
natively), other arm64 vary. All backends agree by querying the same value — the
JIT/`temen-run` via `sysconf`, the `#![forbid(unsafe_code)]` interpreter via the safe
`page_size` crate — so protection, zeroing, and the page map line up page-for-page
on any host, and the interp↔JIT differential is page-size-agnostic. Two
host-specific subtleties the parity work surfaced: (1) `map` and `unmap` zero their
range, and *how* is per-OS — on Linux whole pages are dropped with `MADV_DONTNEED`,
exact for private anonymous memory, so a commit stays unbacked until touched (the
§1a lazy page supply, #2267) and an unmap releases memory; Darwin (where it is only
advisory) and Windows write zeros; (2) the chibicc frontend emits portable IR and can't know the
host page, so it pins its compile-time layout constants (RO-data isolation,
heap-growth granularity) to the **largest common host page (16 KiB)** — a multiple
of 4 KiB, harmless on 4 KiB hosts, correct on 16 KiB. The guest can also **query**
the page it is being given at runtime — `Memory` capability op 3 `page_size() ->
i64` (the `__vm_page_size` frontend builtin) — so a guest allocator can align to the
*actual* host page and adapt instead of assuming a fixed size; the shipped
`<stdlib.h>` `malloc` caches it for its growth granularity. Pinning a *deterministic*
guest-visible page (decoupled from the host page) for reproducible cross-host
execution is a later refinement.

### Target dependence (the explicit catalog)

temen aims to be **target-uniform**: a module that verifies runs identically on every supported
backend/target. The few genuinely target-dependent items are enumerated here so they stay few and
visible; anything not listed is intended to be byte-for-byte uniform (the interp↔JIT escape oracle
and differential enforce that for the confinement + codegen surface).

- **Supported targets for native stack-switching** (`temen_fiber::supported()`): x86-64 unix,
  aarch64 unix (incl. Apple Silicon), x86-64 Windows. The reference JIT derives `cfg(fiber_rt)`
  from this set.
- **Features gated to that set** — present on **all three** supported targets; on others the **JIT
  bails `Unsupported`** (uniformly) while the **interpreter still runs them**, so this is a clean
  supported-set gate, *not* a behavior difference *between* supported targets: §12 fibers
  (`cont.*`), threads (`thread.spawn`/`join`), futex (`*.atomic.wait`/`atomic.notify`); §GC
  `gc.roots` (it walks the fiber runtime's native stacks); §14 nesting (`Instantiator`).
- **Op-level JIT bails, uniform across all targets** (interpreter covers them): `i8x16.mul` (no
  single-instruction ISA lowering); a `v128` result inside a many-result signature (see below).
- **Function results are target-uniform via a return-area (sret).** Cranelift's `Tail` calling
  convention returns values in registers with a *per-ABI budget* (x86-64 admits more than aarch64).
  To stop a valid module being accepted on one supported target and rejected on another, the JIT
  spills results beyond `MAX_REG_RESULTS` (= 4) to a **caller-provided memory return-area pointer**
  — the technique wasm engines use for multi-value — which is identical codegen on every target, so
  the result *count* is not target-dependent. (The 8-byte return-area slots can't carry a `v128`, so
  a `v128` in a `>4`-result signature is the one `Unsupported` bail above; frontends that return many
  values idiomatically use a guest-memory buffer anyway, e.g. `gc.roots`.)
- **PAL + page size** (see "Platform support" above): VA reserve/commit/protect/release and
  guard-fault recovery differ per OS (a non-TCB seam); page granularity is the host MMU page,
  queried at runtime. The *guarantee* is identical across targets.
- **Arch/OS-specific code, all behind one seam** (`crates/temen-fiber/`): the register/stack switch
  (`switch_{x86_64_sysv,aarch64,x86_64_windows}.rs`) and guard-paged stack allocation
  (`stack_{unix,windows}.rs`). They differ in saved-register frame layout and, on Windows, TEB
  `StackBase`/`StackLimit`/`DeallocationStack` swaps per switch, but expose one uniform
  `Fiber`/`Yielder` API.

Every window starts at 0 of its own reservation. A §14 child gets a window of its own,
not a sub-region of its parent's (one window shape, #1867), so the code inside a child
cannot tell its window from a root's, and pays the same per-access cost.

**[PARKED]** 64-bit host is assumed; `mmap` churn from chatty `map`/`unmap` is
mitigated by batching and/or a software page-table layer. Exact window size
policy and the demand-paging/userfaultfd plumbing are deferred.

---

## 5. Safety partition & detect-and-kill  [SETTLED]

**Incorruptible by guest writes:**
- SSA locals / virtual registers — not addressable.
- Return addresses and saved registers — live on a **host-managed control
  stack, outside guest-addressable memory** (VA outside `[base, base+size)`, so
  guest masking can never produce an address for it — §4). This gives control-flow
  integrity: even with arbitrary heap corruption, the guest cannot forge a return
  address or jump into host code. No ROP into the host. **The control stack is
  *per-fiber*** (§12), not per-thread: each fiber owns a control+data stack pair,
  and a vCPU executes on the current fiber's pair.

**Corruptible but bounded:**
- Heap and the **per-fiber** data stack live in the window, **bracketed by guard
  pages**, so overruns fault rather than silently corrupting neighbors.

**Detection → kill mechanisms:**
- Page faults (the primary trap), stack-guard hits, trapping arithmetic /
  divide-by-zero, an explicit `trap` / `assert` op (for language-level checks
  and sanitizers), and resource metering (fuel / instruction counting + timer
  preemption).
- **Trap lowering (JIT).** The confinement bounds check (§4) lowers to a native
  Cranelift conditional trap (`trapnz`), not an explicit branch to a return-based
  trap block: one inline instruction, and Cranelift out-of-lines the `ud2`/`udf` to
  a shared sink. This avoids the per-access CFG fragmentation + register spilling a
  cold trap block per access caused in check-dense unrolled loops (matmul: VCODE
  1333→613 lines, spills 708→310 `movq`, ≈10% faster). The `ud2`/`udf` raises SIGILL
  (unix) / `STATUS_ILLEGAL_INSTRUCTION` (windows); the guard handler (`trap_shim.c` /
  the windows VEH) recognises an illegal instruction inside an armed guarded call as
  a memory fault and unwinds to `run_guarded` exactly like a guard-page fault —
  reporting `MemoryFault` through the same path, so the observable trap is unchanged.
  (Arithmetic/alignment/`assert` traps stay on the explicit return-based path.)
- Optional **hardened/instrumented tier** (shadow memory, software bounds via
  pointer provenance) that can be swapped for the fast tier once a module is
  trusted.

---

## 6. Flexibility primitives  [SETTLED]

- First-class **tail calls**.
- **Multiple return values.**
- **Stack switching / delimited continuations** as a single primitive — async,
  generators, green threads, and exceptions all build on it.
- Indirect calls via **typed function references** (static type checks where
  possible).

---

## 7. Host interface / ABI  [SETTLED] (revocation PARKED)

We resolved this by separating the security core from the surface and the
schema, and keeping each minimal.

### No ambient authority  [SETTLED]
The committed core. Authority is **never** obtained by naming a global (no
`open(path)`, no `connect(addr)`); it is obtained **only by possessing a
capability**, delegated from an initial grant. This is the one property worth
keeping from ocap, it is cheap (a design rule, not machinery), it kills
confused-deputy attacks, and it makes the §9 egress analysis tractable (a
domain's egress = the transitive closure of its granted capabilities).

### Capability-oriented descriptor surface  [SETTLED]
- Handles are per-domain, **table-indexed, non-integer-castable** references.
  Authority binds to the domain's own table, so a stolen bit-pattern is inert (§9).
- **No global syscall namespace and no ambient host functions.** Every
  operation is reached *through a held handle*: "operation N in the method-table
  of handle type T," invocable only if you possess a handle of type T.
- The host hands the guest an **initial set of handles at instantiation** — that
  set *is* the entire authority grant (the "powerbox"); everything else is
  derived by delegation and attenuation.
- Mechanically this is a syscall-style numbered-op interface — what compiler
  backends already emit — so C/Rust/non-OO toolchains target it with no
  impedance mismatch.

### Host-defined capabilities & discoverability  [SETTLED] (late binding + `self.*` reflection SETTLED; runtime `Resolver` = host-layer)
The set of capabilities is **open and host-extensible by construction** — the VM,
verifier, and TCB enumerate *no* fixed list. The §3e MVP four are ordinary
instances of this mechanism. A capability interface is just **data + host code**:

- **Interface signature** — an ordered list of op signatures (params/results in IR
  types; a result may be `handle<…>`/`funcref<…>` for attenuation). It lives in the
  **guest module's own type section** (§3a), so the verifier statically type-checks
  every `call.cap` with zero host knowledge — self-contained and verifiable.
  The verifier checks a call only against the signature it *declares*, so a call can declare a
  shape the op doesn't have. Every engine answers it one way (#2361):
  - An op an engine serves itself (the Instantiator's, `Jit.install`/`uninstall`, the self ops
    it runs) is held to its contract (`temen_ir::served_contract`): any other shape traps
    `CapFault` before the op runs.
  - A call the host serves defines each result it declares: the host's results in order, then
    zero.
- **Implementation** — a method table (vtable, §3c) of handler pointers registered
  **host-side**, entirely outside the guest/verifier/TCB.

**A host adds a capability** by (1) publishing the interface signature out-of-band
(a header-like artifact the toolchain agrees on — *tooling*, never spec/TCB, per
"structured data = pure bytes" below) and (2) implementing + registering the
handlers under a **name**. No VM or verifier change. "Expose a custom capability"
and "expose stdio" are the same act.

**Binding happens once, at instantiation** (§3b): a module's `imports` declare the
interfaces it expects = the structural signature (from the type section) + a
**name/tag** for matching. The host's instantiation policy resolves each named
import to a registered implementation (host decides what to grant), allocates a
`HandleEntry` (§3c) with that interface's `type_id` + vtable + host `object`, and
binds it into the powerbox in declared order. Instantiation **validates the
implementation's signature against the import's declared signature** (structural
compare, fail-closed) — type-safety across the boundary **without an IDL**.

**Discoverability — reflection is ambient, acquisition is a capability.** The
**static-binding** baseline stands: the powerbox is fixed at instantiation; the guest
holds exactly what it imported and was granted; each handle is statically typed
`handle<I>`, so its interface and ops are already known; a missing required import
**fails closed** — nothing to discover. Two refinements extend this without weakening
no-ambient-authority, organized by one line — **knowing what you hold is free; obtaining
something new is a capability**:

- **Late binding (instantiation-time) is the general form of the powerbox.** A module
  declares its capability imports by **name** and the host's instantiation policy resolves
  each to a registered implementation + handle ("Binding happens once," above) — so the
  frontend no longer hardcodes a fixed grant set. A C frontend emits `extern` capability
  references; a wasm frontend emits named imports; both resolve against the same
  `name → (type_id, op)` table. The grant set is still **statically bounded per instance**
  (fixed once instantiation completes), so the §9 egress closure is unaffected — only the
  *binding* moved from compile-time to instantiation-time. The **same named-import mechanism
  generalizes to cross-unit linking** — a name may bind to another function (a direct `call`) or a
  table slot (`call.dyn`), not only a capability — which is how in-window dynamic linking
  (`vm_dlopen`) works; see §22.

- **Reflection = an always-available intrinsic** (`self.*`), read-only over the domain's
  **own** handle table: it returns the count and, per live entry, the `type_id` + op-schema
  of the capabilities **this domain has actually been granted**. This is *not* ambient
  authority and does **not** void §9: reflecting the held set confers nothing (the guest
  could already invoke every one of those handles), adds no edge to the grant graph, and
  reveals exactly the leaves of the egress closure — never anything the host did not grant.
  It reads **live generation state** (revoked handles drop out) and is a per-domain view, so
  a §14 child reflects only its *attenuated* grants — discovery attenuates for free,
  like `AddressSpace.sub`. It earns its keep precisely under **late binding**, where the
  guest may no longer statically know its full set. *Consequence (accepted):* there are **no
  deniable grants** — a guest can always audit its exact authority. We treat that as a
  transparency feature (a domain can always prove its own least-authority footprint), not a
  leak. The boundary is sharp: enumerating **your own** granted set is fine; there is still
  **no "list everything the host could offer" call** — *that* would be ambient authority.

  *Naming the two `self.*` families* (CONSOLIDATION §7): the op space today holds
  **reflection** (`count`/`get`/`resolve`/`label`/`attest`/`provenance`/`type_id`/`covers` —
  the read-only, authority-neutral intrinsic this section defines) and the **domain-runtime
  verbs** (`svc.*`, `clone_caller`, `fuel.remaining`, `parallelism` — operations *on the current
  domain's runtime*, not reads of its grant table). The verbs live under `self.*` only because it
  was the op space needing no wire change when they landed, not because they are reflection.
  Keep the families distinct in prose and docs; an actual op-space split is deliberately
  deferred to a wire rev that happens anyway (same policy as `call.sym`'s vestigial handle
  operand).

- **Acquisition = a granted `Resolver` capability** (host-layer, outside the TCB). When a
  guest must *obtain* a not-yet-held capability at runtime (plugin host, service mesh), the
  ocap-correct answer is unchanged: a granted registry interface, e.g.
  `lookup(name) -> handle<…>`, that mints handles through the host table (the same
  handle-minting `AddressSpace.sub`/`Instantiator.instantiate`/`Jit.compile` already do).
  You can only discover-to-acquire via a `Resolver` you were granted, you get back only what
  that registry is scoped to offer, and it is just another node in the grant graph — so the
  egress closure still bounds it. (Distinct from the filesystem `Directory` capability
  below.) Not built now.

### Calling convention  [SETTLED]
The whole platform-level ABI is three things:
- **Scalars** (in registers / stack).
- **Buffers** as `(ptr, len)` with an explicit **own/borrow** bit. Borrow = the
  host reads the buffer in place for the call's duration via the page table (§4),
  no copy; own = ownership transfers. *(This also closes the old data-lifetime
  open item: buffers + own/borrow + handles is the entire data model.)*
- **Handles** as table indices.

### Structured data = pure bytes  [SETTLED]
The platform does **not** define an interface-type system or canonical ABI. A
struct is a buffer plus a layout the *interface* agrees on, not one the platform
dictates. No WIT, no lift/lower, no platform IDL — this keeps the TCB tiny and
serves "simple." Rationale: for guest↔host and intra-domain the host can read
guest memory / modules share an address space, so marshalling is unnecessary;
only the cross-domain (separate-address-space) case needs serialization, and
**the cost of marshalling should scale with distrust** (intra-domain zero-copy;
cross-domain validate-then-read).

**Cross-domain channels: DEFERRED.** A higher host layer will provide channels
for cross-domain structured transfer (likely a self-describing, position-
independent, zero-copy format read in place after validation). Not designed at
the VM layer now. A recommended schema/IDL, if any, ships as *tooling*, never as
spec/TCB.

### File & network capability shapes  [SETTLED]
Fine-grained scoping falls straight out of no-ambient-authority + attenuation,
with no interface types:
- **Files at directory granularity.** A `Directory` capability; the only file op
  is `openAt(dir, relpath, mode) -> File | Directory`, host-enforced to never
  traverse outside the subtree (no `..` escape — Capsicum/`openat` semantics).
  Attenuation: `subdir(dir, rel) -> Directory`, `readonly(dir) -> Directory`.
- **Network at host granularity.** A `Connector` capability scoped to a
  destination set; `connect(c) -> Stream`. Attenuation narrows to a tighter
  host/port/CIDR. The host opens the socket; with no ambient network namespace
  the guest reaches only what its connectors permit. DNS is its own capability
  or folded into `connect` with a host-side scope check.

### Still open
- **Revocation** (PARKED): baseline proposal is host-mediated table invalidation
  (host owns the table; revoked entry traps on next use) + generation counters
  for cheap use-after-revoke detection; transitive/membrane revocation only if a
  concrete need appears. Acceptable v1 fallback: capabilities live until close.
- **Cross-domain channel design** (DEFERRED, above).

---

## 8. Isolation & core concepts  [SETTLED]

### Guest concepts are orthogonal to host primitives  [SETTLED]
Three guest-visible concepts, two host primitives, and the mapping between them
is **host policy the guest cannot observe**:

- **Module** — a unit of code + exports. *Not* an execution or isolation entity.
  Multiple modules freely share a domain (this is intra-domain VM-beside-VM, §13).
- **Domain** — the isolation unit: one window (§4) + one handle table. The
  trust / address-space boundary.
- **Thread** — the execution unit: a stack + scheduling entity, running inside a
  domain over its shared memory.
- Host primitives: **OS process** and **OS thread** (plus cores, MMU).

**Mapping (policy, invisible to the guest):**
- A domain maps to **exactly one process**; many cooperating domains may share a
  process (tiers 0/1). A domain never spans processes (threads must share an
  address space).
- A thread maps to a real OS thread, or is **green-multiplexed** via the
  stack-switching primitive (§6). The guest sees "thread," never "OS thread."

This decoupling is what makes nesting (§14) transparent and zero-overhead: a
parent sub-allocates from its own envelope and expresses isolation *intent* via
capability; the host decides the realization.

### Domains, tiers, sharing
- Threads + shared memory are **intra-domain** (cooperating, native speed).
  Distrust is **cross-domain**.
- Tiers: **0** (same address space, check+clamp + MMU — cooperating only), **1** (same
  process, MPK/PKU — fast architectural path + defense-in-depth, *not* a
  Spectre guarantee), **3** (separate process — robust distrust boundary).
- Explicit **memory consistency model**: the C/C++11 model (§12) — specified, not
  implementation-defined, so the JIT maps deterministically.
  Cross-domain atomics over shared memory (§13) are hardware-coherent — the same
  model applies unchanged across the boundary.
- **Per-fiber** out-of-band control stack + per-fiber guard-paged data stack (a
  fiber owns the *pair*, §12); a vCPU/OS-thread runs on the current fiber's pair.
- Per-domain handle namespace, shared across the domain's threads.
- **Cross-domain sharing is explicit** via shared regions (§13). Cross-domain
  pointers are **not portable** (window-relative), so shared data uses
  region-relative offsets or the ABI.

---

## 9. Spectre hardening, scheduling, split host & exfil stance  [SETTLED]

**Hardening contract for generated code & transitions:**
- Bounds-check-then-clamp confinement — the clamp AND executes on the speculative
  path, confining misspeculated accesses to the window+guard (already in §4).
- Retpolines / eIBRS for indirect-branch control.
- IBPB + BHB flush on domain switch.
- VERW (MDS) and L1D flush (L1TF) on transitions.
- CET shadow stacks.
- `lfence` / `CSDB` placed surgically at host/guest trampolines, not sprinkled.

**Scheduling discipline:**
- Gang-schedule a domain's threads onto a core / core-set (they trust each other).
- **Never co-schedule distrusting domains on SMT siblings** — disable SMT or use
  core scheduling. (Address-space separation alone does not stop MDS/L1TF across
  siblings.)
- Domain transitions are costly (flushes aren't free) → **batch host calls via
  shared-memory command rings** to amortize the tax.

**Post-compromise / exfil model (the accepted compromise).** If a guest does
succeed in reading another domain's secret, impact is bounded by:
1. **Egress** — every capability is a potential exfil channel. Minimize the
   grant set, and reason about colluding *coalitions* of modules, not single
   modules (the effective egress is the union of the coalition's capabilities).
2. **Covert channels** — timing/cache/contention/DVFS/disk/locks. Low-bandwidth,
   hard to fully close; throttle via resource partitioning, quotas, and timing
   normalization; accept a residual leak.
3. **Authority-bearing-ness** — stolen handles are inert (authority binds to the
   domain table, not a bearer token), so **never pattern local authority as
   knowledge of a secret string**.

Protect the **host's own integrity secrets** (canaries, ASLR base, CFI cookies,
sealing keys) hardest — keep them, and the code that mints new authority, *out of
every guest's address space* in the privileged supervisor (see the split host
below). Bandwidth realism: cross-process Spectre is slow and noisy, so it favors
small high-value secrets (keys, tokens), not bulk data — which is what to defend
first.

### Split host & crossing-cost ladder  [SETTLED]

There is no single "host boundary." There are two, with very different costs, and
the cheap one carries almost all traffic.

- **Fast in-process runtime (guest ↔ trusted runtime).** Host code in the guest's
  own address space, reached only via the capability trampoline. It is
  **secret-less** and exercises **only the caller's own authority** — an extension
  of the guest's privileges, not an escalation point. *That* is what makes it safe
  to be fast: a Spectre hit or confused deputy against it yields nothing the guest
  didn't already have. It is Spectre-hardened code (retpoline/eIBRS, masked arg
  handling). Cost: a stack switch + register save/restore + arg bounds-check + a
  table lookup — wasm-import-call territory, **inline-able to ~free** when the JIT
  knows the target. **No microarchitectural flush** (control returns to the *same*
  guest; no distrust-domain switch).
- **Privileged supervisor (guest ↔ privileged / cross-domain).** Out-of-process;
  holds integrity secrets; mints *new* authority; mediates cross-domain. Paid via
  IPC + (where crossing distrust) the flush tax. Kept **rare** — mostly setup —
  and amortized with async rings.

**Crossing-cost ladder (cheapest → most expensive):**
1. **Inlined / in-process compute capability** (GC, codec, math, buffer ops,
   intra-domain call) — trampoline only, often inlined. ~ns, no syscall, no flush.
2. **vDSO-style read** of host-maintained shared state (time, config, counters) —
   a plain load from a host-updated page. ~free.
3. **Map within the window** — trampoline + one *kernel* syscall (mmap/madvise),
   confined to the window. Kernel crossing, no supervisor IPC, no flush.
4. **I/O on an already-granted resource** — if the supervisor set the process up
   with the right fds + a seccomp filter, the in-process runtime issues the
   syscall *directly*. Native syscall speed; the *kernel* enforces confinement and
   existing OS mitigations cover the kernel boundary.
5. **Async ring submission** when brokering is unavoidable — io_uring-shaped
   submit/complete in shared memory; cross per-batch, not per-call.
6. **Supervisor IPC / cross-distrust-domain call** — the expensive one (context
   switch + Spectre flush). Reserved for acquiring new authority and cross-domain
   mediation.

**The flush tax applies only to switching between mutually-distrusting domains** —
and because domains are gang-scheduled, it is paid **once per scheduling quantum**,
amortized over everything the domain does, *not* per host call. Earlier framing
that lumped "host calls" with this tax was wrong: ordinary guest↔host is path 1–4.

**Direct-vs-brokered syscall knob (security/perf dial).** Letting the guest
process issue confined syscalls directly (path 4) is fast but exposes the kernel's
syscall attack surface — exactly what gVisor removes by interception, at a speed
cost. Default to direct + seccomp; broker through the supervisor (gVisor-style)
only for deployments that distrust kernel robustness.

---

## 10. CHERI & hardware spatial safety  [SETTLED — host-hardening only]

**Decision: CHERI is never imposed on the guest value model.** Guest pointers
stay forgeable 64-bit offsets confined by masking + MMU (§4). If CHERI hardware is
present, it is used only for **host-side TCB hardening** (the runtime, supervisor,
and boundary protecting their own integrity) — the guest never sees it.

**How CHERI works (for reference).** A pointer becomes a 128-bit unforgeable
*capability* — address + compressed bounds + permissions — plus a 1-bit
out-of-band **tag** marking "valid capability." Tags are set only by capability
instructions deriving monotonically (narrow bounds / drop perms, never widen) from
an existing valid capability; any integer-domain write clears the tag. Result:
hardware spatial safety + provenance, pointers unforgeable in silicon. (Cambridge/
SRI; ARM **Morello** is the research prototype.)

**Why host-hardening only, not the guest model.**
- A CHERI capability is **128-bit + tagged**, so it **breaks NaN-boxing**
  (pointers don't fit a 64-bit NaN payload; FP/integer ops clear the tag) and
  constrains aggressive pointer tagging (only low-bit address tags with
  capability-aware ops + masking survive; "pointer is a 64-bit int with free bits"
  does not). That taxes exactly the dynamic-language runtimes (JS, LuaJIT, …) we
  want as guests — porting JS engines to CHERI required reworking value
  representation.
- CHERI's main benefit is **intra-guest spatial safety**, which is an explicit
  **non-goal** (§1: self-corruption is allowed, only ideally detectable). So the
  compatibility cost buys a property we don't require.
- Not mainstream; 128-bit pointers add cache/memory pressure.

**Consequences for the IR.** The `ptr` type stays a CHERI-*ready but erasable*
refinement of i64 (§3a): off-CHERI it is a no-op; a future CHERI backend
can use capabilities for *host* code without touching guest semantics. Considered
and rejected for now: a per-guest opt-in CHERI pointer mode (a C/Rust guest electing
hardware bounds checking) — it means two pointer models in the IR + JIT;
over-engineering until something demands it.

**MTE** (ARM memory tagging) remains a more deployable, lower-cost option for
*optional, probabilistic* intra-guest detection in the §5 hardened tier — without
the value-model disruption. Left open as a hardened-tier ingredient, not a
requirement.

---

## 11. Open questions / parked items (consolidated)

- **Deliberately left alone** (the CONSOLIDATION sweep's survivors, on purpose): `Exit`/`Clock`
  as capabilities (authority-shaped — a sandboxer can withhold or interpose them, which a
  syscall never offers); the `Jit.invoke` (Model A) vs `install` (Model B2) split (both shipped
  and pinned; invoke = signature-checked entry without table slots, and the split carries the
  unit concurrency contract — installed units join the caller's concurrency model, invoked
  units stay seam-free leaves); `SharedRegion` vs the detached-window mint (distinct authorities:
  shareable backing vs detached VA — the latter folded into `Budget.mem` per #1289 R2, not a
  separate `WindowMinter` cap, since minting VA *is* spending the memory budget). The yardstick that
  governed the sweep: a distinct authority earns a distinct kind; a distinct *mechanism* for
  the same authority does not.
- **Revocation** (§7 PARKED): host-mediated invalidation + generation counters
  vs. capabilities-live-until-close for v1.
- **Cross-domain channels** (§7 DEFERRED): host-layer feature; zero-copy
  self-describing format; designed later, above the VM layer.
- **Runtime acquisition `Resolver`** (§7, host-layer — not built): optional
  `lookup(name) -> handle` registry; host-layer, outside the TCB; not ambient
  authority. (Late binding at instantiation and the always-available `self.*`
  *reflection* intrinsic are now SETTLED in §7 — only runtime *acquisition* of a
  not-yet-held capability remains a deferred host-layer feature.)
- **MTE** (§10): optional probabilistic intra-guest detection in the §5 hardened
  tier (CHERI settled — host-hardening only, never the guest value model).
- **Type system / value model / binary encoding** — now settled in **§3a**.
- **Window-size & paging policy** (§4 PARKED): default size, userfaultfd plumbing,
  mmap-churn mitigation.
- **Supervisor architecture** (§9): split-host model settled; remaining detail is
  exactly which capabilities are fast-path vs supervisor-brokered.
- **Substrate / backends** (§16): commodity-OS vs seL4; whether to adopt seL4's
  capability-derivation-tree revocation (would close the §7 revocation item).
- **SIMD wider widths** (§17/D58): fixed-128 baseline now SETTLED; `v256`/`v512`
  IR types deferred — **blocked by the backend** (Cranelift has no YMM/ZMM register
  class; owning that codegen contradicts D36/D49), not by the design (which holds:
  the differential survives width-agnostic lane semantics). **Revisit when Cranelift
  adds upstream wide vectors**, not on per-kernel demand. Width-hungry work is better
  served by a host SIMD capability (§7/§13) or the GPU broker. Scalable vectors
  (SVE/RVV) rejected. (GPU settled — WebGPU via sandboxed broker.)

---

## 12. Concurrency model  [SETTLED]

**Mechanism, not policy.** The VM provides primitives; each guest runtime builds
its own threading model (1:1, M:N, async/await, goroutines, actors) on top.

### Fibers & vCPUs (the two primitives)
- **Fiber** — a first-class suspendable stack (an application of §6 stack
  switching). Because of the two-stack split (§3d), a fiber owns a **stack pair**:
  an in-window guard-paged **data stack** + an **out-of-band control stack**
  (return addresses/spills, unreachable by guest masking — §5). Create = the runtime
  allocates the control stack, and the creator supplies the data stack (§3d: the
  frontend passes its base as the entry's first argument); switch = save/restore
  callee-saved + swap the native SP (the control stack and its spills follow
  automatically, the data-SP among them) (~ns, no syscall, no flush). **Free and uncapped, but quota-metered:** the data
  stack is guest memory; the control stack is out-of-band yet its pages are
  **charged against the guest's memory quota** (§15). So a fiber-bomb OOMs *itself*
  (sandbox-safe) — it cannot exhaust *host* memory via out-of-band stacks. (#2112:
  each live fiber is a fixed `FIBER_STACK`, 256 KiB, of its domain's `Budget.mem` on
  every engine; INVARIANTS #3.) The unit of *concurrency*. (`setjmp`/`longjmp` and
  C++ EH lower onto this switch — §3d.)
- **vCPU** — a capability to run on a physical core, granted with a quota from the
  domain's core-set (§9). Each is an OS thread the host scheduler runs. **Capped**
  — real cores, so resource metering + Spectre core-isolation apply. The unit of
  *parallelism*.
- The runtime multiplexes M fibers onto N vCPUs by any policy it likes; the VM
  imposes none. 1:1 is just one fiber per vCPU.
- **Stackful vs stackless is not a fork.** Provide stackful fibers; stackless
  async (Rust/JS/C# state machines) is free codegen on top — needs no VM feature
  and allocates a fiber only when it actually blocks. Stackful fibers serve both.
- *Rejected:* a built-in M:N scheduler — policy lock-in, the double-scheduler
  pathology (guest runtime over VM runtime), trusted complexity. The reason wasm
  ships none. *(We briefly built one anyway — a green-thread M:N executor in the
  JIT — then removed it to honour this line; see **D56**. The lesson is logged so
  it isn't re-attempted.)*
- **Implemented (the concrete primitives):** `cont.new`/`cont.resume`/`cont.resume.block`/`suspend`
  (fibers), `thread.spawn`/`thread.join` (Carrier-backed threads), and the `wait`/`notify` futex +
  C11 atomics — executed through **one** shared runtime kernel (`temen-kernel` + `temen-runtime`,
  `#3187` / `#3191`) across `Engine::Bytecode` and `Engine::Cranelift` (x86-64/aarch64 unix,
  x86-64 Windows) in both `RunMode::Cooperative` and `RunMode::Parallel`. **No scheduling policy in
  the VM** (D56; INVARIANTS #4): the guest builds any M:N model over these primitives. Concurrency
  protocols (`WaitIndex`, `Domain`, `ServeQueue`, pause/upcall/interrupt ordering, fiber migration)
  are exhaustively Loom-checked (`crates/temen-kernel/src/loom_tests.rs`), deterministically
  replayed under `RunMode::Cooperative`, and differential-tested across engines
  (`crates/temen-runtime/tests/runtime_diff.rs`).
- **A spent handle is a value (#2667, INVARIANTS #5).** `thread.join` yields
  `(status, value)`, the shape of `Instantiator.join`: `(0, its result)`, or `(-EBADF, 0)`
  for a handle already joined. A `cont.resume` of a fiber that already returned yields
  `(-EBADF, 0)`, and the §14 child ops answer `-EBADF` for a child already joined or
  detached. Only a handle that names no slot, or carries a generation its slot never issued,
  is forged and traps. A joined thread's own trap stays its domain's (INVARIANTS #6); a
  child domain's is a value (#2066).
- **One child table per domain (#2043).** A domain's `thread.spawn` vCPUs and its §14
  children take their handles from one table its vCPUs share (`temen_ir::handles`), packed
  as a capability handle is (§3c): a positive `i32`, a 21-bit generation above a 10-bit
  slot, so the first spawn's handle is `pack(0, 1)` = 1024 and a domain holds 1,024 unjoined
  children at once. A join or a detach retires the handle, and its slot is reissued at the
  next generation. Every child op names a handle by the table and acts by what the slot
  holds: `thread.join` and `Instantiator.join` both join a thread or a child, and deliver as
  the joined one ends. The joiner that takes a child retires its handle, so the second of two
  racing joiners reads it spent: a benign race, which INVARIANTS #5 keeps from trapping. A
  freeze carries every slot's counter (snapshot v53), so a spent handle stays spent across a
  thaw, and the next spawn takes the handle the uninterrupted run would have (#2619).
- **Blocking fiber resume (`cont.resume.block`, I48, landed 2026-08-07).** A fiber
  park (§3.6 slice-5a) unwinds `FIBER_PARKED (3)` to the resumer, which polls; a
  guest whose *only* pending work is one parked fiber would busy-spin that poll.
  `cont.resume.block` is `cont.resume` with one **advisory** difference: on a still-
  parked fiber the runtime *may* idle the resuming vCPU on the fiber's own already-
  registered waiter (futex/timer/completion/revoke — every fiber-wake `svc_wake`s the
  domain, so the idle resumer re-admits for free) instead of returning `FIBER_PARKED`.
  Advisory means returning `FIBER_PARKED` stays conforming, so the guest still loops
  and every backend that can't (or needn't) idle stays correct. The idle now lands on
  **all three production/reference tiers**: the tree-walk oracle parks into `svc_waiters`;
  the cooperative bytecode driver (which also backs the wasm-jit's `InterpDriven` fold)
  parks the resumer's task as `BlockedOnFiber` and burns zero fuel while idle; and the
  Cranelift JIT parks the resumer's **OS thread** on the fiber's futex wait cell, or on the
  run's ring when the fiber's park has none (`fiber_resume_block`), and re-resumes, woken by whatever can end the fiber's park — a
  `notify` that claims its cell, a host key's or an outside answer's ring, a kill, a freeze,
  teardown — and bounded only by the fiber's own deadline, with no timer thread and no
  re-poll on a timer (#2757). The deterministic explorer keeps the `FIBER_PARKED`
  downgrade (the guest loop absorbs it — determinism untouched), as does the JIT
  **OS-thread-parallel** driver variant (its idle is a small remaining follow-up); the bytecode
  parallel driver idles as the cooperative one does, on the pump's rules (#1414 3e). A
  **durable** run idles like any other and takes the downgrade only while its freeze is
  unwinding, where the resumer must reach its trailing poll rather than re-park (#1584). The
  oracle used to downgrade durable runs unconditionally — the other two tiers never did — and
  that made an idle durable fiber scheduler spin: a spinning run never quiesces, so
  freeze-on-quiesce could not fire, and the run burned its fuel instead of freezing. It never "blocks the domain"
  (§12 below) — the guest issues it only when it has nothing else to run (mechanism,
  not policy), and other vCPUs keep running; teardown/exit/trap free an idle resumer
  (the `svc_waiters` sweep on the oracle; the run's wake on the JIT, #2757). *The one guest-facing blocking primitive on the scheduler park/idle core — kept
  advisory precisely to stay off the §18 determinism surface.*
- **Per-vCPU TLS register (`vcpu.tls.get`/`vcpu.tls.set`).** One ambient i64 of
  per-vCPU state, **read at the execution point** — so a fiber that migrated to
  another vCPU reads the *current* vCPU's word, the value only the runtime knows
  (the `thread.spawn` handle is the parent's view, not "which vCPU am I on now").
  Seeded at vCPU creation to a **dense id** within its domain (root = 0, threads
  sequential in spawn order; a §14 child's root is 0 again), so a bare `get`
  doubles as a `vcpu.id`; the guest may overwrite it with a pointer to
  its per-CPU block for full `__thread`-style TLS. The natural primitive for a
  guest M:N runtime / GC's per-CPU state (mark stacks, allocator magazines). Not a
  cross-vCPU channel (each vCPU touches only its own word — no new visible op for
  the DPOR oracle); program *output* must not depend on *which* vCPU runs you,
  only on per-CPU state being self-consistent (the GC.md §3.2 framing).

### Domain lifetime & teardown (owner, 2026-07-24)

**Executors never anchor a domain's lifetime; ownership does.** A domain ends exactly two
ways: it ends itself (`exit(n)`, or any trap — both **domain-wide**, on every engine), or
its owner ends it (drops the Instance/Session, revokes it — authority down the grant
graph). Spawned vCPUs and fibers are workers *inside* the domain, never lifetime anchors;
nothing implicitly waits for them (`thread.join` is the explicit wait). The **activation**
(one entry into the domain: a batch `_start` run, one reactor `call_export`, one inbound
dispatch) ends when its root completes; the batch run is the degenerate case where the
owner's interest ends with the one activation, so root return/exit/trap tears the domain
down and parked daemons are simply abandoned. A reactor is the *same rule* with an owner
that stays: end-of-activation quiesces, the Session keeps the domain, and "everything
parked, nothing running" is a live domain's resting state, not termination. (Matches the C
on-ramp — returning from `main` *is* `exit`, all threads die unjoined — and jacl's
runtime, whose daemon pools are domain-internal.)

Teardown mechanics, uniform across interpreter, explorer, and JIT (differentially
tested): no mid-op interruption — a running sibling stops only at a safepoint (an op boundary: a
park, or the #1157 cooperative preemption quantum), so post-teardown sibling effects are unspecified
and diff harnesses compare only the root outcome + effects that happened-before it; parked siblings are woken/dropped by the scheduler, never left to
a timeout (`MAX_WAIT` is an anti-wedge backstop, not semantics); in-flight host I/O
quiesces before window read-back; cross-domain callers parked through the dying domain
complete with a probeable errno (D37 death-is-revocation — the §3.6 machinery), never
hang, and the mirror: a server parked in `svc.wait` whose **client** child domain ends
(its §2.2 pager, the providers of the live offers it held) is released with the
no-progress `0` — the timed form's answer — so it can return and be joined instead of
waiting forever for a request that can never come (#1217); a nested child's exit/trap ends
the *child* domain only, surfacing to its owner as
an outcome (supervision: `join` or `poll` reads how it ended, then respawn, per I37; #2066).
What an owner keeps for a child goes when its claim ends — a `join` or a `detach` — once the
child has ended (#2359), so an owner that respawns children for its whole life does not grow
with them. Before this rule
the engines had divergent incidental residues (interpreter: join-all + a 10 s wait clamp;
JIT: trap flag no parked waiter ever observed) — the jacl timed-wait regression report
(2026-07-24) is the consumer that forced the decision.

### Host-call ABI: async-first
- Blocking-capable host calls are **submit/complete** (io_uring-shaped). The
  synchronous blocking *surface* the source language sees is built by the runtime:
  submit, park the fiber, run another, resume on completion.
- **Blocks the fiber, never the domain.** A single-fiber guest (e.g. C) with
  nothing else to run simply sleeps its vCPU → degenerates to ordinary blocking,
  paying nothing for the machinery.
- Non-blocking capabilities (compute, map-within-window) stay plain synchronous
  calls (§9 cost-ladder paths 1–3).
- *Rejected:* sync-first (cripples M:N — one blocking call freezes every fiber on
  the vCPU); both-as-peers ABI (doubles surface/TCB; async-first's penalty on the
  pure-sync case is negligible).

**Parking-on-blocking (landed 2026-08-07; the arc that retired the `IoRing`).** The submit/complete
ring shipped first as the `IoRing` capability; the §5b re-measure (CONSOLIDATION, owner-endorsed)
found batching measurably **negative** in-process (Clock SQEs priced the SQE/CQE ABI alone at
~10 µs/op vs ~0.8 µs/op direct — the saved crossing swamped by SQE build/parse) and overlap not yet
subsumed (a blocking dispatch held the one `Mutex<Host>`, serializing even the threaded tier at
`max_active` 1). The parking plan then landed in three slices and the ring was retired on the
numbers:

1. *Registration declares blockingness* (`ProcHandler::Offloadable`, the `HostProcEntry`
   per-entry-powers pattern): the handler decides per call — `Done` inline (the fast case pays
   nothing) or `Offload` a self-contained scalar job (the io_uring try-nonblocking model). Scalars
   only, **no window access** (the pool never touches the window), single-`i64` replies (the
   pool's own bound: a call into the host, not into a domain, so not INVARIANTS #8's reply
   shape). The test-only `Blocking` cap is the exerciser.
2. *Dispatch gains a third outcome* behind an out-param face (`cap_dispatch_slots_pending` →
   `Pending(completion_id)`, job handed to the offload pool, result posted to `Completions`);
   a call site that cannot park keeps the sync face and runs punts inline — decline-never-diverge
   (invariant 9). Under a W1 tape punts are forced inline so the tape records real results.
3. *Eval loops release the lock before waiting*: the interp tiers drop the host lock then
   `Completions::wait` (single-fiber degenerate wait); the tree-walk scheduler parks the **vCPU**
   (`Blocked::CapPending`, freeing its M:N worker; completions re-queue via `Pending::CapResult`,
   each as it arrives, #2477); `cap_thunk_locked`
   (the JIT threaded tier) releases the domain lock before its completion wait. Root-context
   parks are whole-vCPU and guest-invisible; a punt **inside a fiber** parks the *fiber* — see
   fiber-park promotion below.

**A parked caller holds nothing its run needs (#2047, 2026-10-14).** A blocking call may wait on
the world, or on what another vCPU, thread or child of the run does, so its caller parks as the
oracle's vCPU does, on every engine: the cooperative pump and the parallel driver park the *task*
(`BlockedHostCap`, the state a host-completed call already used) and run the others, and each
round's drain wakes it (`drain_task_completions`); the debug scheduler parks the thread and takes
its answer at the next pick, recording where, so a replay takes it there (#2538); the JIT's
vCPU, under either thunk, waits outside the run with its D66 lane given back and the §5 kill
re-checked (`temen_jit::wait_outside`) — the generic `cap_thunk` takes the pending face at root
context too. A cooperative scheduler with nothing to run fires its next timer **before** it blocks
on an outstanding call, so a call waiting on the world never holds back a timed waiter. Pinned on
every engine in `temen-run/tests/cap_park.rs`.

**A child's call parks the child alone (#2424, 2026-10-16).** A provider that gives an offloadable
procedure a fork factory (`HostProcGrant::fork`, minting an offloadable `ForkedProc`)
lets a spawn re-grant it to a §14 child and a fork twin carry it, as a synchronous one's. Each
domain's calls stay in its own `Completions`, ids unique in the process (#2495), and each answer is
delivered as it arrives (#2477), so no outstanding call holds back another's answer, in its domain or another. The
oracle keys its waiters by `(domain, id)` and drains domain by domain; the wake hook is the store's
(`Completions::set_notify`), installed at each park and holding the scheduler weakly. The pump and the
parallel driver park a child's task or fiber as the root's, their drains cover every domain, and the
idle pump waits on all the stores at once (`Completions::wait_any`). The debug scheduler takes the
first answer to come, lowest index first among those in: with two threads waiting, which runs on
first is the world's order, where lowest index first held a thread behind a call that might never
answer, or wait on that thread. On the JIT a detached child is a task: one
parked on an answer is not counted blocked (`ParkOn::Outside`, as an OS vCPU in `wait_outside` is
not), and the answer re-offers it (`outside_waker`). Nor is a `cont.resume.block` of a fiber parked
on one, on a task or an OS vCPU: a JIT root blocking on such a fiber read as deadlocked once the
answer took longer than two 20 ms re-checks. A domain that has punted still forks: the offload
pool's jobs never touch the window and answer into their own domain's store.

**A call its embedder answers (#2495, 2026-10-20).** An offloadable procedure's call may be answered
by the embedder instead of a pool thread (`OffloadOutcome::Host`): its submit hook gets the call's
`Completer`, which answers it from any thread, at any time, into the domain's store with the wake a
pool answer rings. So the caller parks and wakes as on a pool call, on every engine and in every
domain, and a call that waits on the world (a bell rung by outside input) holds no host thread while
it waits — the pool keeps genuinely blocking host work. A completer dropped unanswered answers
`CAP_REVOKED`, so a call its host can no longer answer never hangs; one whose domain is gone answers
nothing. Where its caller cannot park the call declines with `CapFault`: before the embedder sees it
on the sync face and in a durable run, else withdrawn (`Completions::withdraw`, so its completer
answers nothing) — a reply that is not one `i64`, a tier-up region, a `Jit.invoke` unit, the
explorer. A driver its embedder pumps (`CoopRun`, the debug scheduler) hands control back
while such a call waits, the earliest in any domain, so a single-threaded embedder (the browser)
answers between pumps; a driver nothing pumps (the tree-walker, the native pump, the parallel
driver, the JIT) waits on the store as on the pool, and its embedder answers from a thread of its
own. Ids are unique in the process, so one embedder serving several domains keys its requests by
id. Under a recording host (W1) the bytecode drivers tape the delivered value where they deliver it
(`Completions::take_record`); the tree-walker and the JIT tape none, so they offer no parking face
there and the call declines. The completer is the one way to answer: `deliver_cap` is gone, and the
browser's `temen_coop_deliver_cap` and the DAP's `provideCap` answer through the request's
completer. A declared cap's request (`CapRequest`, #2579) carries the op the call dispatched with: a
flat `call.sym` import binds at op 0, with the guest's own op in its first argument, and a call
through a handle the guest resolved by name keeps its own. The cap is forkable: a §14 child or fork
twin it is re-granted to files its calls in the same requests, and they stay `OpParks::OnHost`.

**An answer from inside a host procedure (#2522, 2026-10-21).** A host procedure may answer another
call: a read that takes an event answers whoever waits on that input. The wake runs on the thread
that answers, here under the domain's host lock. The tree-walker's wake drains its scheduler, under
the scheduler lock, which a park holds while it takes a host of the run (`park_gate`): drained under
the host lock, it deadlocked against a park. Its dispatch now holds the host as a `HostCall`, and a
drain its run's wake asks for meanwhile runs once the thread holds no host of that run
(`Scheduler::drain_when_free`). Another run's drain, a nested sub-run's, runs at once. The other
engines' wakes take no lock that is taken before a host's (the bytecode drivers ring a bell, the JIT
re-offers its tasks), so they run at once. An answer given inside its own call's submit hook no
longer posts without ringing: that special case is gone. Pinned on every engine in
`temen-run/tests/cap_park.rs`.

**A host procedure that runs unlocked (#2645, 2026-10-27).** A synchronous host procedure runs under
the domain's host, so where a domain's tasks share it under a lock (the tree-walker, the parallel
driver and executor 2, the JIT's `cap_thunk_locked`) a handler that waits holds back every other
task's host call until it returns. An unlocked procedure (`ProcHandler::Unlocked`,
granted like any other through `HostProcGrant`) keeps no state in the host and gets no region minter: the dispatch
still resolves the handle and the op under the lock, then hands the call back
(`UnlockedCall`, through `cap_dispatch_slots_deferring`'s `unlocked` face, beside the parking face),
and the engine runs it once it has let go of the host. The call keeps the caller's window. An
interpreter's window is one its vCPUs already share without the host (its page map has a lock of its
own), so the call uses it as it is; the JIT's pages are hardware-protected and every protection
change holds the host lock, so each window copy takes that lock (`LockedWindow`) and a handler that
waits holds it only to copy. A driver that holds its host alone (the pump, the debug
scheduler, the JIT's `cap_thunk`) runs the call in place, and so does every engine under a W1 tape,
which records the call where it runs. The record wrapper now runs only while a tape is active, so an
untaped host-procedure call no longer copies its window writes for a tape no one keeps. The browser
grants its JS capabilities unlocked. Pinned in `temen-run/tests/cap_park.rs` (a call that waits
holds no other thread's host call; window copies match a locked call's, on every engine) and the
coop-embedder Chromium suite (a thread's JS call that waits sees another thread's writes go on).

**A debug run takes an answer as it comes (#2538, 2026-10-21).** The debug scheduler took a parked
call's answer only when nothing could run and no timer was left, so a thread that kept a timer going
(a poll) or kept running (a spin) held another thread's answer back for good, where every other
engine delivers it as it arrives (#2477). Now a thread whose answer has come takes it at the next
pick. With nothing to run and no answer in, the run waits in real time for one until the next timer
is due, as the native pump does (#1979), and then the timer fires; the clock still jumps to the
deadline, so a run with no outside input keeps its schedule. When an answer comes is the world's
doing, so the run records where each was taken, by its logical time (`clock + turn`, which every
pick moves on; `Takes`), and a run that goes over its time again (`tick`, as an undo re-executes)
takes each answer there and nowhere else. A `drive` decides afresh from where it starts. A run that
owes its embedder an answer, told of the call as it was made (#1414 D4), still stops `Idle` only once
no timer is left, since the answer may wait on that timer. The cooperative pump had the spinning half of the bug: it drains answers between quanta, but
armed its quantum only for two runnable tasks or a deadline, so a lone spinner ran on past an
answer; it now arms it while a task waits on a call. Pinned in `temen-run/tests/cap_park.rs` (a
polling root, paced and spinning, on every engine) and `temen-interp/tests/undo_journal.rs` (the
replay).

**An idle pump lets a wait's time pass (#1979, 2026-10-15).** The cooperative pump's clock is
logical, for determinism (#2224): it moves with the work done, one ns per op, and when nothing can
run, to the earliest deadline. On the native `drive` that time now passes first, in real time, as
the other engines' waits take theirs (`wait_out`). The answer to an outstanding punted call or a ring
of the embedder's bell ends the wait early, and the clock moves by the time that passed, so the
schedule is the clock's as before. A run with no outside input keeps its
schedule exactly, and only now takes as long as it asked to wait. Without it a 10 ms wait ended
after ~80 µs, and while a root waited on the world its threads' timed waits fired back to back. The
debug scheduler keeps the jump, so a replay stays exact, and waits in real time only for an answer
(#2538). A `CoopRun` hands the time to its embedder instead, as wasm has no clock to wait on
(#2557, #2439, below). Pinned in `temen-interp/tests/timed_waits.rs`.

**A `CoopRun`'s timers run on its embedder's clock while an answer is owed (#2557, 2026-10-21).** A
`CoopRun` hands control back when nothing can run until its embedder acts (#1414 D4). With an answer
owed, it did so before any timer fired, since its clock jumps (#2439) and must not run ahead of the
answer. So its timers stopped until the answer came, and an answer that waited on one of them never
came. Now `Idle` carries the time to the run's next timer, and the embedder, which has a clock,
waits for whichever comes first, its own event or that time. It then lets the time that passed pass
(`CoopRun::pass_time`): the clock moves by it, as by a quantum's ops, and the waits it reaches time
out. The clock still never runs ahead of the embedder's. The browser's driver pumps on while the
page answers (`COOP_RUN_IDLE`, `temen_coop_idle_timer`, `temen_coop_pass_time`); before, it awaited
each answer before it pumped again, and the whole run stood still meanwhile. Executor 2's `Idle`
reports its next deadline too, though its timers fire on their own. Pinned in
`temen-interp/tests/host_completed_cap.rs` (both executors), `browser/tests/coop_tierup_driver.rs`
(the page's exports) and `browser/browser-coop-embedder-test.mjs` (the JS driver).

**A `CoopRun` never jumps its clock (#2439, 2026-10-21).** With no answer owed, an idle pump its
embedder drives still jumped its clock to the next deadline, so in the browser a 10 ms wait ended
after microseconds and a program pacing itself with `nanosleep` spun. Now it hands back `Idle` with
the time to that timer whenever one is all that can wake the run, as it does while an answer is
owed. The embedder lets the time pass, so the pump keeps the embedder's time as the native driver
keeps the wall's (#1979). An embedder with no time to wait in, one synchronous call that must
return the run's next stop, lets each timer's time pass at once (`CoopRun::run_clockless`): the
playground's Postgres and bash sessions, a reactor's frame, a nimony build. Executor 2 waits its
timers out on its own threads. Pinned in `temen-interp/tests/timed_waits.rs` (both executors, a
root and a detached child), `browser/tests/coop_tierup_driver.rs` and
`browser/browser-coop-embedder-test.mjs`.

**One bell for an idle pump (#2480, 2026-10-20).** With nothing to run, the pump waited either on the
answers to its outstanding calls or on the embedder's bell, never both, so a feed, a signal or a
kill went unseen until a call answered — and a call may wait on the world. Now every store a parked
caller waits on rings the embedder's bell (a bell of the wait's own when none is armed), and the
pump waits on that one bell, past the round's `bell_gen` snapshot (`Completions::wait_any`): each wake
source ends the one wait, and the next round sees which. A call counts only while its answer would
wake a task — a task's own, or that of a fiber a task resumes blocking — as the parallel driver
already counted, so a fiber no one resumes holds no wait and no deadlock verdict; the tree-walker
drops a domain's fiber waiters when the domain ends, as its teardown does a dying one's. Pinned in
`bytecode_pump_kill.rs` and `cap_park.rs`.

**Executor 2's parks wait on what ends them (#2757, 2026-11-11).** A task parked on a pipe, on stdin,
in a stopped process, on a fiber or handler parked on the host, or on a punted call in a run nobody
watched slept 50 µs at a time and settled the run again (`THREADS_POLL`), because the store that
could end its park rang nothing. Now nothing polls. A park registers what can end it, looks once
more, then sleeps on a token of its own (`Signal`), so a wake that lands first is kept and a waker
takes no lock of the run's. A pipe's shared backing carries the wakers its parked ops registered
(`PipeWakers`): the next write, read of a full pipe or last close takes and fires them, from any
domain or engine, so a stream costs one atomic load per write. Everything else rings the run's bell
— its processes' personality doors, wired on every run to the embedder's armed bell or the run's own,
and a punted call's answer — and the opener's or the embedder's watch settles on each ring, as does a
watcher the run starts itself when nobody watches it. The wake scan wakes every sleeping thread whose
task can now run, which sees a continue that landed outside the lock. A pipe park yields and looks
for its store for 20 µs before it sleeps, the JIT's live-call watch: a stream's next write usually
lands in that time, and on a lone core the yield lets the writer fill the pipe first. Pinned in
`temen-interp/tests/threads_idle.rs` (an idle run's threads stay asleep) and `pipe_wakers_tests`.

**A round costs what the run runs, not what it has run (#2229, 2026-11-11).** A task's index is its
handle, and a finished task keeps its slot, where a joiner or a reaper reads its result. The pump's
and executor 2's rules walked that whole table about a dozen times a round, so a run that spawns a
task per unit of work was quadratic: a loop that spawns and joins a thread took 372 µs an iteration
at 16,000 iterations on the pump. The rules walk a live list now (`Tasks`), in index order, so the
pump's round-robin pick and every scan meet tasks in the order they did. A task that has ended stays
in the list until a round's rules have seen it, since several look for one (a domain's last, a twin
to hook, a lease to refund), then leaves it with its frames (`Tasks::prune`). The tasks that ended in
a trap are listed apart for the teardown. The loop now costs the same at every n: ~1.3 µs an
iteration on the pump, ~57 µs on executor 2, which starts a thread per task. The debug scheduler
keeps its full scans: it never prunes, so its inspection still reads where an ended thread stopped.
Pinned in `tasks_tests`.

**A thread parked on a futex costs nothing until its word is notified (#2868, 2026-11-11).** A task
waiting for good was still live, so every round walked it about a dozen times, the kill check took
its domain's host lock for it, and every `notify` re-keyed it through its window. Beside 1,000
threads parked on a word nothing notifies, a pingpong hand-off cost 64 µs on the pump and 200 µs on
executor 2, against 0.5 and about 9 µs beside none. A futex wait now waits aside from the live list
(`Waits`): filed under the key its park took, in arrival order, and under its deadline when it has one.
A `notify` takes its waiters from the front of its word's queue, so it costs what it wakes (until
#3086, the queue was in task order: lowest task index first, which the oracle's arrival order
contradicts where a program forces the order); a deadline is the deadline index's; a kill, a domain's end and a freeze reach the
waiters through the members the rules ask for (`Tasks::members`). Each puts the task back in the
live list. The same hand-off now costs 0.59 µs on the pump and about 10 µs on executor 2, the cost
of a hand-off beside none. The kill check asks a domain's host once per run of its tasks in the
live list, not once per task. The debug scheduler files its waits too, and files them again under the keys their sites have once a restore
or an undo has rebuilt the windows. Pinned in `tasks_tests` and by `temen-bench --threads
pingpong_idle`.

**A fiber's futex wait is an entry of the same index (#3078 phase 2 slice 1, 2026-11-17).** A
fiber's `memory.wait` counted in on its key and never out, and its wake and its deadline were scans
of every domain's fiber registry. It is now a `Waiter::Fiber { domain, slot }` beside the task
waiters, in one arrival order per word (the oracle's, INVARIANTS #4). It counts out as it leaves,
however that is: a notify, its deadline (the logical clock's, or its real one at a `cont.resume`
poll), its domain's end, a freeze's flatten, its serve handler's release, or a re-check that fired
at its park (never filed). A word a fiber has waited on and left is back on executor 2's no-wake
fast path. Pinned in `fiber_wait_order`, `fiber_wait_counts_out`, and the `wait_index_loom` model.

Pinned constraints (tests in `temen/tests/host_park.rs`, `temen-run/tests/fast_cap.rs`): a parkable
registration is **never** `fast_cap_resolver`-claimed; **sync ops never pay for parkable ops'
existence** — no completion id, no table touch unless a handler already returned `Offload`
(`Completions::minted() == 0` pins); overlap pinned by rendezvous, never timing.

*The retirement measurement (interp tier, pool K=4):* with parking landed, the threaded lane
matched/beat the ring's own overlap (~5.1–5.5 ms/batch vs ring ~5.2–5.8 ms at n=8, block=2 ms,
both `max_active` 4, vs 18.5 ms serialized before) while batching stayed 13–14× negative — both
of the ring's jobs subsumed or disproven, so the `IoRing` was deleted (SQE/CQE format,
`RingState`, `submit`/`submit_async`/`reap`, the `async_notify`/`AsyncCounter`/`AsyncHostHooks`
seams, the `__vm_io_*` builtins; iface id 9 stays reserved; `ioring` left the powerbox — six caps
now). The retirement's recorded loss — `submit_async`/`reap` was the only *single-vCPU*
compute/host overlap — was closed by **fiber-park promotion** (below), never by a second
host-call ABI. Completion sources stay pluggable behind the park (offload pool now; host
io_uring for real file/net caps; a JS event on the browser tier). Batching belongs to the
*transport* — a future §9-rung-6 broker coalesces parked completions invisibly; the guest ABI
stays sync.

**Fiber-park promotion (landed 2026-08-07; the FIBER_PARK arc — slices F1–F4 in git history).**
A punted host call **inside a fiber** parks the FIBER, not the vCPU: the `call.cap` unwinds
`FIBER_PARKED (3)` to its resumer — the §3.6 slice-5a contract `memory.atomic.wait` already
follows, extended to `Pending` — the pool completion wakes the fiber, and the next resume
delivers the scalar. One vCPU, two fibers: submit, park, run the other, resume on completion —
the async-first paragraph above, delivered. Identical on all three engines (invariant 9;
`fiber_punt_diff.rs` TreeWalk ≡ Bytecode bit-exact, `fiber_punt_jit.rs` adds the Cranelift JIT
— ISSUES.md I73, opened and closed on the arc):

- *Oracle (F1):* the park predicate's fiber arm rides `fiber_park!` filing a `Waiter::Fiber` in
  `completion_waiters`; the recheck is `completion_drain` itself (insert-then-drain), so an
  answer that raced the park is delivered, and an animated offer handler's
  punt rides the CALLS-4b promotion branch by construction (its wake key IS `OfferPark`'s
  resume key). Gates: exactly-one-`i64` reply (the wake pushes a punted job's one reg),
  non-durable, `SchedRef::Real`.
- *Bytecode (F2):* the punt surfaces as `Outcome::CapPending` (the `MemoryWait` channel) so
  each driver states its posture; the cooperative `drive` parks `FiberState::CapParked` with
  ONE drain per domain (`drain_cap_parked`, each answer as it arrives) at both wake sites, and
  driver idle with unwoken cap parks **blocks on
  the stores** once no timer is left (pending pool work is never a deadlock; #2047 put the timers
  first). GC root scans cover cap-parked frames.
- *Cranelift JIT (F3):* per-fiber completion cells live on `Completions` itself (one lock with
  the store, drain at registration + every pool-side `complete`; resumption is poll-driven, and a
  §14 child's task is re-offered by the store's wake hook, #2424), and the thunks (`cap_thunk`, `cap_thunk_locked`) route a fiber's punt through
  the pending face and park via the `fiber_rt` event-park seam the futex thunk already used.
  Root context takes the pending face too since #2047 — "sync ops never pay" holds, as nothing is
  minted until a handler punts.

*Measured (F4, `fiber_overlap_bench.rs`, n=8 × block=2 ms, K=4):* fiber lane ~4.8–5.3 ms/batch
on all three engines (JIT net of its per-run compile floor) vs ~19 ms serialized root — the
ring's own overlap range, restored on one vCPU. **Inline-by-design postures (enumerated, not
debt):** the debug drivers' fibers (sanctioned whole-vCPU tiering; checkpointing excludes cap-parked fibers
and pool-parked threads like futex-parked ones), the §22 invoke leaves
(seam-free atomic), durable runs everywhere (a punted completion has no freeze
rule yet, #1902), and zero/multi-result punts (the degenerate wait). Residue: the
animated-offer punt is exercised only by construction (`wire_offer_proc` seals the provider
`Host`; pin it when a public wiring can grant a provider an offloadable cap). I48 (a blocking
`cont.resume`) stays deferred — this arc built the wake machinery it would idle on, the
primitive still wants a second consumer.

### Unified event-parking
- All blocking = **park a fiber until an event**. Events: `notify` (futex), I/O
  completion, timer, cross-domain/child signal. One composable wait primitive
  ("wait for any of these") — the convergent OS answer (timerfd/signalfd/eventfd →
  epoll → io_uring).
- **`wait`/`notify`** is a futex over the window: `wait(addr, expected, timeout)`
  parks the fiber if `*addr == expected`; `notify(addr, n)` wakes parked fibers.
  Intra-domain mostly userspace; a host futex is needed only when a vCPU has no
  runnable fiber and must actually sleep. Cross-domain notify signals the other
  domain (slow path).
- **`notify`'s count is a promise, and it is differentially pinned.** `notify(addr, n)`
  wakes **at most `n`** waiters on that key — **oldest first**, in arrival order (owner ruling
  2026-09-22) — and returns exactly how many it woke; the rest stay parked. FIFO because LIFO
  starves: under steady notify traffic a waiter that parked early sits behind every later arrival
  forever, and a guest work queue whose oldest waiter never runs is a hard failure to attribute. A guest lock or semaphore handing out one unit of
  work per wake depends on that, so "woke more than it claimed" is a bug, not slack: it
  is a thundering herd on one engine and the intended `n` on the other. One key therefore
  holds **one** arrival-ordered waiter queue, whatever each waiter is parked as — a
  1:1 vCPU's OS thread and an event-parked fiber queue the same kind of cell, and the
  wake is latched in that cell rather than inferred from shared state, so a waiter reports
  woken iff a `notify` claimed it. Two representations behind one key is how the JIT once
  woke three OS waiters while reporting one (#1615, invariant #15). The JIT also wakes only
  the threads it claims: each OS waiter sleeps on its own cell, where one condvar for the run
  once woke them all to re-check (#2757).

### Memory model
- **C/C++11 model** (relaxed / acquire / release / acq_rel / seq_cst; RMWs; thread
  fences), lowered by the JIT to the host ISA. Adopt wholesale — it is what LLVM
  emits, real runtimes need relaxed, wasm precedent.
- **Sandbox invariant:** a data race corrupts only the guest's own data, never
  escapes (atomics are masked window accesses like any other). Security is
  invariant across model choice; the choice is guest-semantics + perf only.
- *Rejected as default:* SC-only (full barriers everywhere → slow, worse target);
  TSO/stronger (penalizes ARM/RISC-V). DRF-or-trap race detection is an optional
  §5 hardened tier, not the default (TSan-class cost).
- **Wire encoding of ordering (2026-08-20, wire rev):** the model stays
  C11-compatible, but the *wire* carries an ordering immediate **only where a
  producer actually produces one** — i.e. on `atomic.fence` (temen-llvm maps LLVM
  fence orderings faithfully). The four atomic *ops* (`atomic.load` / `.store` /
  `.rmw` / `.cmpxchg`) dropped their `order` field: every producer hardcoded
  `seqcst` there (temen-wasm is seq-cst by wasm spec; temen-llvm discards weak
  orderings at each atomic-op site), so the field carried zero information. This is
  a **representation** change, not a semantics change: execution was uniformly
  seq-cst before and after, and SC executions ⊆ the C11-allowed weak executions (a
  sound strengthening). Whether an op *eventually* executes weaker than seq-cst is
  gated on **backend capability** (Cranelift atomics are seq-cst-only upstream;
  wasm atomics are seq-cst by spec) plus the §18 concurrent-oracle story —
  independent of what the wire carries; re-introducing a per-op ordering immediate
  is a future wire rev to be spent only when a backend can honor it.

### Keeping cores busy under blocking
Three mechanisms; OS-thread cost is **bounded by host-capped constants, never by
fiber count or I/O concurrency**:
1. **Async ring (fiber-parking)** — any op with an async form. Concurrent I/O
   across any number of fibers = **0 blocked OS threads**; one vCPU reaps
   completions. The primary path.
2. **Bounded blocking-offload pool** (K threads; Tokio `spawn_blocking` / Go
   behavior) — for synchronous-only calls (DNS, some FS ops, third-party blocking,
   synchronous host capabilities). Hand off, park the fiber, a pool thread blocks
   and posts the completion. Cost = K threads regardless of blocked-fiber count;
   the (K+1)th call queues.
3. **vCPU overcommit (M>P)** — for page faults only (mid-instruction, can't be
   offloaded; block the running thread). Split **core quota** (caps simultaneous
   *execution* — fairness + Spectre) from **OS-thread count** (may exceed it); a
   blocked thread isn't executing, so another runs on the freed core within quota.
   Bounded by a small multiple of the quota.
- Total OS threads ≤ core-quota + offload-pool-size + fault-overcommit-factor.
- **Lever:** supervisor-brokered blocking → 0 guest-side blocked threads (the
  supervisor's pool absorbs it; batchable round-trip). Direct path-4 syscalls use
  the guest's own offload pool instead.
- *Rejected:* full scheduler activations (kernel upcall on block) — the
  KSE / Windows-UMS complexity graveyard.

### Preemption & scheduling
- Host preempts **vCPUs** via the fuel/epoch timer (§5) — **undisableable**, so
  cross-domain fairness and killing a runaway guest always work.
- The **cooperative single-thread driver** (the bytecode oracle / browser tier) multiplexes a
  domain's vCPUs onto one OS thread and preempts them at an **op-count quantum** — the deterministic
  analog of the host's fuel/epoch timer. Armed **only while ≥2 vCPUs are runnable** (a single-runnable
  run stays run-to-completion, zero overhead), so a vCPU that never reaches a park point (a yield-free
  shared-memory spin — a spinlock, `while (!flag) {}`) still yields to its siblings. This makes the
  cooperative tier a faithful model of **preemptive 1:1 threads** (D56), not run-to-completion; the
  quantum is op-count, not wall-clock, so the schedule stays reproducible (the differential oracle).
  (#1157) It is armed too while a vCPU waits with a deadline (#2224) or on a call's answer (#2538):
  the deadline's clock moves, and the answer is drained, between quanta, so a lone spinner must yield
  for the waiter to wake.
- **Fiber** preemption is guest policy via fuel-inserted yield points (Go-style
  async preemption); the VM supplies mechanism, not policy.
- Nested (§14): a child's vCPUs are real OS threads the host scheduler runs within
  the parent's quota — *not* pumped by the parent (that would add overhead and
  break zero-overhead nesting).

### Honest caveats
- **Pool/overcommit sizing is a tuning knob:** too small → blocking calls queue
  (latency); too big → memory + context-switch waste. Pathological all-unique,
  no-async-form blocking serializes past the cap — bounded, not escaped.
- Completion reaping is work at high I/O rates → batch-reap from the ring.
- **Page faults block the vCPU** (can't yield mid-instruction); fast for local
  demand paging, slow for parent-virtualized faults (§14) → prefault/pin hot memory.
- **Reentrancy** (a host capability calling back into the guest) runs on the
  calling fiber so fiber-local state stays consistent; a lock held across a
  callback can self-deadlock (guest's problem, sandbox-safe).

### Optional: deterministic mode
Opt-in host policy: single vCPU + SC + capability-mediated inputs → replay /
record-debugging / consensus. Caveat: true determinism is incompatible with
multicore + relaxed atomics and requires scrubbing every nondeterminism source,
so it is effectively single-threaded — a real mode with real constraints, not a
free toggle.

---

## 12a. Cross-domain calls — the unified offer model  [SETTLED — built; was CALLS.md]

Settled with the owner 2026-07-30 (+ the 2026-07-31 addendum), built across CALLS.md
increments 1–7 (the increment log lives in git history with the tracker; code comments citing
"CALLS.md §n" refer to it). One amendment stands: `OFFER_TRANSPORT.md` (owner, 2026-08-04) —
the animated transport for library instances is kept on purpose; see below.

### The semantics (backend-neutral)

> A `call.cap` through an offer **runs that op's handler over the provider's world** and
> returns its results to the calling fiber. If the handler blocks, the caller waits.

- **Every call is synchronous from the guest's perspective** — `call.cap` in, results out. No
  futures, promises, or completion tokens in the guest ABI; "sync vs async" is a *transport*
  distinction, never a semantic one.
- **Every cross-domain call mints a handler fiber in the callee's world.** Who runs that fiber
  is a scheduling decision.
- **Blocking is per-fiber, never per-domain.** A blocked call parks the calling fiber; the
  calling vCPU runs siblings; the domain's cap surface stays live.
- **Cycles are legal.** Each inbound call is a fresh handler fiber; parks compose
  (`A[f1] → B[f2] → A[f3] → B[f4]`); no lock crosses a domain boundary.

### The provider taxonomy (two axes, declared by the provider)

**Axis 1 — does the provider have a `main`?** A **library provider** (no main) is passive
state — window + powerbox, handlers run only when called, admissible at any time; a call
borrows the caller's thread (the animated crossing). A **process provider** (has a main) is a
live domain; calls are admitted at its serve points (`svc.wait`/`svc.poll`). A **pure offer**
is the degenerate library provider with no window — purity by construction. **Axis 2 —
concurrency policy:** `single` (default; run-to-park atomicity, admissions serialized against
each other — never against the domain's own threads) or `threaded` (opt-in; concurrent handler
fibers, the provider synchronizes with guest atomics/futexes — the same defined-race regime as
a multi-vCPU domain; the runtime never pays a serialization cost the guest didn't order).

Naming (the house rule, func = pure / proc = effectful): `offer_func` (pure guest function),
`offer_proc` (stateful guest provider, library or process), `host_proc` (effectful native
closure — the only cap kind with caller-window access, the only kind owing `fork_ctx`).

### Admission and the per-call transport decision

Admission = letting one inbound call mint a handler fiber. The gate protects `single`'s
run-to-park atomicity, per provider **domain**; it is not a whole-domain lock — `main`, spawned
threads, and parked handlers keep running. A handler that parks closes its atomicity window and
the gate reopens. `threaded` has no gate at all (only the quiesce bit). One decision tree per
call, replacing "sync vs async" entirely:

1. **Quiesce bit closed** → contended path: enqueue + park (bounded; `-EAGAIN` at the rim).
2. **`threaded` provider** → mint a concurrent handler fiber, animate inline.
3. **`single` library provider, try-enter won** → inline animation on the caller's thread.
4. **`single` process provider parked at `svc.wait`** → **direct handoff**: the caller takes
   the serve op's gate and starts the handler on its own thread (the Doors / L4
   direct-process-switch shape). Handoff-served dispatches count in the callee's serve
   accounting; handoff-on ≡ handoff-off on observable results (differentially pinned). A provider
   whose code can fork its caller or reap a twin (`clone_caller`, `reap`) takes arm 5 instead: both
   need the caller parked on the dispatch (#2854).
5. **Otherwise** (mid-handler, between serve points) → enqueue + park. On the JIT a caller whose
   park would block its thread watches the callee's bell for up to 20 µs first, having given back
   what it holds, and giving its core up between looks (#2823): a reply often comes in a few
   microseconds, sooner than a park and its cross-core wake. A park that frees its thread for other
   work (a fiber's, a pool task's) does not watch.
6. **Handler parks mid-animation** → promotion: the reified handler fiber is filed with a
   waiter; the caller parks (interp) or thread-blocks (JIT).

**Topology never gates** — grant-graph reachability at grant time is the only "who" check;
admission state is the entire call-time condition (a call-time gate keyed on caller identity is
the shape INVARIANTS.md 4 forbids). **Quiesce rides the admission word**: freeze/teardown close
one bit; no new crossing starts, in-flight handlers drain or park, a caller parked at the gate
re-issues on thaw (O10 at-least-once).

### Transports per backend

Interp: inline animation (the caller's thread switches worlds and runs the handler fiber — the
§14 coroutine-drive shape); promotion is free by construction since interp fibers are reified
data. JIT (#2742): a serve op's handlers run against the serving vCPU's **window**, one at a
time under its gate, and only while the serve op is inside a serve op. The gate records its
holder: the serve op whenever it is not parked, or the thread of control running a handler. A
handler gives the gate back around each live call it makes and each event park (a futex wait, a
host-call park, an outside wait) and takes it back after, as on the oracle, where a handler's park
frees its serving vCPU; a whole-vCPU park and a quantum's end keep it. The vCPU's `vcpu.tls` word
goes with the gate (#2842): a handler that gives the gate back gives its word to the window, and
takes the window's back with the gate. A handler's call into its own domain stays in flight
until the handler is back, and the serve op does not leave its serve op meanwhile, since it
answers that call, and on the oracle the answer wakes the handler at once, to be resumed first. A
handler the serve op starts runs on a fiber of its own; one that parks joins the run's pool, which
resumes it when its wait ends, on a worker, or on the serve op's thread when the serve op finds it
woken. Under the direct handoff (arm 4) the caller's call takes no ticket, and its handler runs on
the caller's own stack when it can never park (`temen_ir::seams::handler_never_parks`: nothing its
call closure reaches can park) and the stack has room for it: it runs to completion or traps, and
never gives its gate back. Every other handoff runs its handler on a fiber of its own, so a chain
of crossings needs no depth bound. A domain retires until its handlers have ended, wherever they run.
**A serving vCPU's end revokes the handlers it parked** (owner, 2026-11-09), however it ended: a
return, a trap or a kill. Nothing can resume them, so each one's call answers `CAP_REVOKED` then
(D37), on every engine, while the rest of the domain, threads that outlive the root included,
runs on. The tree-walker and the bytecode engine answer from the vCPU's own end. The JIT answers
from the vCPU's window (`ServeSite::revoke`, at a §14 root's end and as a thread's context goes
back to the pool), and unwinds the handlers' fibers once the domain has no vCPU left, on its end
or, for a domain whose root returned, `DOMAIN_DONE`; a handler that joins the pool only after its
domain has ended unwinds on arrival (#2845). A run with
no pool (no §14 child, so no live offer reaches it), and a domain a freeze can land in (a handler
fiber cannot ride the snapshot yet, #2804), keep each handler on the serve op's own stack. Bytecode: declines
to the tree-walker. Observable results and provider state are identical across
backends (§18 oracle); scheduling interleavings are quarantined in the deterministic explorer.
The two transports — animated (library) and serve-loop (process/live callee) — are **kept on
purpose** (`OFFER_TRANSPORT.md`): collapsing library instances onto the serve loop would
pessimize the common synchronous cross-domain call against the §1a yardstick.

**A serve loop runs every handler as a fiber of its own** (#2742; owner, 2026-11-04), on every
engine: a handler that parks parks alone, and the loop goes on serving, so a call that needs the
handler's own domain to serve something meanwhile completes. The bytecode engine pays about
140 ns a dispatch for it over the nested call it replaced (`serving_bench`'s serial live-call
round trip, +15%). On the JIT a handler that ends without parking, the common call, runs on a
fiber its window keeps for the next dispatch and never meets the pool; one that parks is
promoted into the pool then. Weighed and set aside (#2771): run a handler inline and promote it to a fiber
only when it parks. That wins most of the cost back, but it is a second way to run a handler, and
the JIT cannot do the same, since its frames cannot leave the stack they run on. The JIT's one
inline case is a direct handoff of a handler that can never park (owner, 2026-11-10): it needs no
promotion, its caller waits on it anyway, and a fiber per handoff cost 45–95% of the round trip.
A handler that can park and runs on the caller's stack (weighed and set aside the same day) would
park as its caller, where its wake reaches no serve loop: the oracle resumes a woken handler
before its serve loop's `svc.wait` returns, and that order would be lost. The lock-held
nested sub-interpreter, its acyclicity/deadlock argument, and provider-pays fuel all left the
TCB; the caller's powerbox lock is held only at the two `cap`-slot translation edges.

### Fuel across the crossing

**Caller-pays, uniformly**: fuel follows the fiber across the crossing — the counter keeps
draining. The provider owns *what* runs; the caller owns *how much* (it made the calls).
Provider-pays was a drain-DoS against the provider and broke the amplification bound (total
computation a domain causes ≤ its budget, D19-attenuating down the grant graph).
`fuel.remaining` (self-namespace op 12) is the authority-neutral readout — deterministic by
prior work (fuel is a checked cross-engine quantity), bit-identical on every backend; call
metering is read-before minus read-after. Deferred, named-consumer-gated: a per-call fuel cap
(caller-side D19 attenuation) and an admission fuel floor (gate-side refusal when the caller
can't fund a handler).

### Held domains — a domain at rest takes calls as a library provider does  [BUILT on every executor, #2695 step 2]

A domain its embedder holds (`HeldDomain`) outlives its entry: once the entry returns, it
**rests**. Its threads keep running, and it ends only when it ends itself (any member's exit or
trap) or its embedder ends it. At rest it is what axis 1 calls a library provider, a domain with
no running main, so each call into it, from its embedder or from a domain of its run, runs as an
**activation**:

- **A fiber in the callee**, at the op's handler, called with exactly the op's arguments. Its
  control stack is the runtime's; any data stack lives in the guest's memory, the guest's to
  manage.
- **On the caller's thread**, which funds it (caller-pays, as above). It costs the callee no
  thread: no vCPU of its own, no charge against the callee's vCPU ceiling. A thread it spawns is
  the callee's, drawing on the callee's own fuel.
- **Admitted by the callee's policy**: `Single`, run-to-park, serializes the domain's activations
  against each other, never against its own threads. The tree-walker builds that as a lane of
  width 1 over the activations (D66's mechanism: held across a quantum's end, given back at a
  park); the bytecode engine, as a gate checked before an activation steps, with the same rules;
  the Cranelift JIT, as its serve windows' gate, which an activation gives back at every park, a
  join's included (a serve handler's join keeps it: it blocks the serving vCPU).
- **With the thread-local word the domain's main thread left** (`vcpu.tls`). Under `Single` the
  calls run one at a time, as that thread would run them. The caller's word would name the
  caller's memory.
- **No entry charge.** Fuel burns at its safepoints from the caller's budget, as a thread's does.

A call that arrives while the entry still runs waits on the queue and runs once the domain rests,
funded by its caller. A thread of the domain parked in `svc.wait` takes calls first: serving them
there is the guest's choice. A handler's trap ends the domain (INVARIANTS #6). Every call it had
not answered, and every later one, answers `CAP_REVOKED`, the embedder's included (rule (i)).
While the domain is held, its run has no stall verdict, since the embedder can always call in.

The executor is the embedder's choice (`Executor`):

- **The tree-walker.** The domain's threads run on its own workers, between calls too.
- **The bytecode engine's pump** has no thread of its own, so a domain it holds runs only on a
  thread its embedder lends it. A call runs the domain until the call is answered; a pump runs it
  until nothing in it can run. One lent thread runs it at a time.
- **Executor 2** runs each of the domain's threads on an OS thread of its own (D56), between calls
  too. A call runs on its caller's thread, which carries the activation until it answers: the
  embedder's thread for the embedder's call, the calling task's thread for a call from inside the
  run. The activation has no thread of its own.
- **The Cranelift JIT** (`temen_run::hold`, where its host glue is) runs each of the domain's
  threads on an OS thread of its own, between calls too; its root rests on the thread its entry ran
  on. A call runs on its caller's thread, as on executor 2, and one that parks is its caller's to
  carry: the caller resumes it each time it is runnable again, and no worker of the run's pool runs
  it. An activation is a vCPU context of the domain on a fuel cell its call funds: the embedder's
  loan, or a draw on the inside caller's budget. So a held run's code always charges fuel, whatever
  its own budget. A call whose fiber stack the OS refuses answers `-EAGAIN`.

On both bytecode executors an activation is a task of the domain on its caller's fuel, which
charges no vCPU. A module the bytecode engine declines is held by the tree-walker (INVARIANTS #9),
and so is one asked for on the JIT that can serve its offers in a serve loop (`svc.poll`,
`svc.wait`): its calls do not reach a thread parked in `svc.wait` there yet (#2895).

### Invariants this holds

Confinement untouched (every transport runs verified code over masked windows; the mem/host
switch is the §14 nested-view shape). Fail-closed (a tier without an arm answers probeable
errno; full queues refuse at the enqueuer). interp == JIT on observable results for every
shape; *transport choice — inline, handoff, or parked — may never change observable results*.
Run-to-park atomicity preserved by default (`single`); no handler's assumptions break without
its provider opting into `threaded`.

---

## 13. Shared memory  [SETTLED]

One mechanism for every sharing relationship: host↔guest, guest↔guest
(same-process tiers 0/1), guest↔guest (cross-process tier 3), and parent↔child
(§14).

- A **`SharedRegion`** is a host-backed memory object (anonymous, `shm`/`memfd`,
  or file-backed). Operations: create, **map into a window** at some offset,
  unmap, **grant** the capability to another domain so it can map the same
  object, and **close** the handle, which gives up the domain's hold: the object
  goes when no domain holds it (#2358). A window that still maps it refuses the
  close (`-EBUSY`): a mapping is no hold of its own, so it must not outlive the
  object. Granting `SharedRegion` *is* how two domains come to share memory.
- The same physical pages appear in each window, possibly at **different
  offsets**. Loads/stores are ordinary masked window accesses → **zero
  overhead**. No new access path, no per-access dispatch.
- Because offsets differ per window, shared pointers are **region-relative**, not
  window-relative. Same-offset mapping is an optimization when both ends are
  controlled (e.g. nesting).
- Cross-domain atomics work because it is literally the same hardware-coherent
  memory; the §8 consistency model applies unchanged.
- **Security.** Sharing is a capability — you touch only regions granted and
  mapped; the rest of each window stays private. Shared memory between
  *distrusting* domains is a deliberate, scoped hole; treat the shared region as
  hostile input on the receiving side (validate before trusting; cost scales with
  distrust, per §7).
- **Impact on composition (§14):** this is the **data plane**. Capability calls
  are the control plane (low-rate, pays the §9 transition tax); shared-region
  ring buffers are the bulk data path between adjacent or nested domains, with no
  per-message crossing. Generalizes the §9 command rings from host↔guest to
  guest↔guest.
- **Notifications (#1936).** A notification is a `u64` of bits at an 8-aligned
  offset of a region and a `u32` sequence word 8 bytes on. Its waiter maps the
  region: it reads the sequence, swaps the bits out, and when they were 0 waits on
  the sequence word with `atomic.wait`. A **post** is a signal-only handle to it,
  minted from a region handle (op 6 `post(off, badge)`): op 7 `signal` ORs the
  badge into the bits, bumps the sequence and wakes the word's waiters; op 5
  closes it; every other op is `-EINVAL`, so a poster cannot map, read or write
  the region, nor clear or forge the waiter's bits. A post is granted, held and
  frozen as a region handle is. The host leaves the word to wake as a dispatch
  transient (`RegionWake`), and each engine wakes its futex waiters on it by the
  key it gives a region word. A spawn names a child's **end post** as a grant
  called `end`: the child never holds it, and the child's end signals it, however
  it ends (§14). It is the end's last act (#2800): its spawner's `poll` and
  `join` already see the end, so a waiter that takes its bits and polls never
  reads the child as running.

---

## 14. Composition & nesting (VM-beside-VM, VM-in-VM)  [SETTLED]

**Unifying principle: nesting cost is paid at *setup*, not at *runtime*.** Both
memory access and capability dispatch resolve to a single direct operation
regardless of nesting depth, because the indirection is flattened at
instantiation. The hierarchy lives in the *grant graph*, not the *call path*.

### "Host" is a role, not a level
A child's host is whoever registered the handlers for the capabilities the child
holds. When a parent instantiates a child, each child capability resolves at
grant time to either:
- a **pass-through** to the implementation the parent itself holds — dispatches
  in one hop straight to the ultimate handler, **zero added cost at any depth**; or
- the **parent's own handler** — the parent is *virtualizing* that capability,
  costing one extra crossing **only for the intercepted ops** (pay-for-what-you-
  virtualize).

The child cannot tell whether a capability is real or parent-emulated — the
interface is identical. There is no "am I nested?" query by default — a
virtualized capability stays indistinguishable from the real one. A domain may,
however, **opt in** to one platform-vouched provenance report via
`self.attest` (§6 of `PROCESS.md`): a `self.*` intrinsic is a D46
runtime-resolved primitive, never a handle, so no nested host can interpose or
forge it — the one report a hostile parent cannot fake. This is the deliberate,
narrow exception to "no nesting query": self-protection from a hostile nested
host is impossible without a non-interposable trust anchor, and the anchor
admits only facts the platform mechanically enforces (isolation tier, whether an
ancestor can read/snapshot this domain) — never services, never channels. The
default above still stands for every handle-gated capability.

### VM-beside-VM (composition / linking)
- **Intra-domain:** modules share the address space → direct calls + shared
  handles, like dynamic linking. Bulk data via shared regions (§13).
- **Cross-domain:** control plane = capability calls; data plane = shared regions
  (§13). Cross-domain structured transfer = deferred channels (§7).

### VM-in-VM (nesting), transparent & zero-overhead

- A child's **window is its own**: a fresh, zero-based reservation of its module's declared size
  that a `Budget` pays for (op 17; PROCESS.md §5). The child sees `[0, size)` and **cannot learn
  it is nested**: it is confined as a root is, at depth-independent per-access cost.
- The parent sees none of the child's memory. Data flows through the module's own segments, the
  spawn's named grants and args payload, a pre-mapped `SharedRegion` (§13) and the join. (Until
  #1867 a child could instead sit in a power-of-two sub-window of its parent's window, which the
  parent saw as a superset. The two placements had diverged into two mechanisms — a live alias on
  the interpreters and the wasm-JIT, a private copy on the Cranelift JIT, #1814 — so the sub-window
  was deleted: INVARIANTS.md #13's 2026-09-29 ruling.)
- **Lending memory to inner VMs** (the explicit ask): share a region into the child (§13). For
  *lazy* page supply the parent registers as the child's **pager** (userfaultfd-style): it supplies
  each page's bytes at first touch, and the parent is trapped only on faults it chose to
  virtualize. On the Cranelift JIT a paged child's code tests a per-page access table before each
  access, and calls into its pager on a miss (#2164): the paged child pays that check, and nothing
  else does.
- **Instantiation primitive:** an **`Instantiator`** capability lets a holder spawn a child domain
  with (a) a window paid from a `Budget` it holds, (b) an attenuated subset of its own
  capabilities, and (c) a resource/core quota from that budget. A parent can only sub-allocate
  what it holds (attenuation), so **a child's isolation tier can never exceed the parent's** — a
  tier-3 child requires the *host* to grant a real process; a guest cannot manufacture isolation it
  lacks.
- **A child's end reaches a parent waiting on something else (#1936).** A spawn's grant named
  `end` must be a post (§13): it is kept with the child's host, out of its table and its name
  directory, and signalled once when the child's domain ends, however it ends: return, trap, kill
  or fuel. Every engine signals it where it marks the domain ended (`Host::release_memory`), and
  wakes its waiters before the child leaves the run's live count, so a waiter is never read as
  deadlocked. A freeze does not end a child, and a spawn that fails does not signal (its result
  says so). An exec is the same domain, so it keeps the end post and its grant list may not name
  one. One waiter can hear every child's end and every other post through one notification, with
  no poll.

### New primitives introduced here
- **`SharedRegion`** (§13): create / map / unmap / grant.
- **`AddressSpace`** (memory-management) capability, attenuable to a window
  sub-range: `map` / `unmap` / `protect` within scope; can mint a sub-range
  capability.
- **`Instantiator`**: spawn a child domain in a window of its own (attenuated caps, a budget's
  quota). `join` answers how the child ended — `(0, value)` if it returned, else `(trap code, 0)` —
  and never traps the parent (#2066): a child's trap ends its own domain only.

### Honest bounds on "zero overhead"
- Each child's window is its own reservation, so nesting depth costs address space per child
  rather than subdividing one window (the sub-window placement's window-size vs. nesting-depth
  tradeoff went with it, #1867).
- "Zero slowdown" = zero *marginal, steady-state* cost for pass-through caps and
  already-mapped memory at any depth. You pay one crossing per *interposed*
  capability op and per *virtualized* fault — the best achievable, and the same
  shape as hardware nested virtualization (cheap steady state, cost on exits).

### wasm-JIT tier coverage  [SETTLED — built]
VM-in-VM runs correctly on **every** tier. On the wasm-JIT tier (`temen-wasm-jit`; `BROWSER.md`
"wasm-JIT tier") a §14 unit is a region tier-up like any other program: the interpreter drives the
spawn (op 17), `join`, `thread.*` and futex ops (`VcpuStop::InstantiateDetached` and its siblings),
and a function that reaches none of them, by any call edge, tiers up onto emitted wasm
(`bounce_serviceable` keeps every op a bounce cannot serve out of an emitted function's callee
closure). A function that spawns, joins or waits therefore interprets; #2443 serves those ops from
emitted code through the region emit's bounce on executor 2, whose bounces may block. Fibers are
**never** emitted: a wasm frame cannot unwind for a stack switch. The emitted-function bitmap is a
sound "safe to call `f{i}` directly" signal, and no emitted-code or window-access surface is added
(INVARIANTS.md #2 untouched).

Until #1414 B6-4b the tier had a second emit family for nesting parents, `compile_nested`, which
lowered those ops to host-bounce imports (`env.instantiate_rec`, `env.join`, `env.thread_*`) so a
spawning entry ran emitted. Only the browser's per-Worker driver used it, under an option no shipped
card passed, and it went with that driver (B6-4a).

**Cross-tier ABI.** A non-emittable function runs as a cross-tier interpreter leaf over the shared
window via `env.call_interp`, which marshals each arg/result through the `env` cell's scratch slots at
a **running offset** computed from the callee's signature: scalars take one 8-byte slot (`i32` widened,
`f32`/`f64` written narrow, `i64` as-is), a `v128` takes **two** (16 raw little-endian bytes — the
two-slot encoding, #749). Every servicer computes the same layout from the signature; only `ref`/`cap`
values stay unmarshallable. The §22 slot-trampoline transport (`emit_slot_trampoline` →
`CoopRun::bounce`) still carries scalars only — its `&[i64]` decode and JS-crossing entry argv were
not widened.

**Window-remapping ops fall to the interpreter (decision: fail-closed + scope-out).** The wasm tier's
confinement is a mask plus **one live bound** — an emitted access is admitted in `[0, live_mapped)`
and cannot honor per-page state beyond that shape (no `PROT_NONE` sub-region in a wasm linear memory,
and V8 exposes no way to protect a sub-range of a `WebAssembly.Memory`). `AddressSpace`
`unmap`/`protect` and `SharedRegion` `map`/`unmap` can make a previously-accessible page trap, split
the read/write sets, or re-back a page's bytes mid-run — states a single monotone bound cannot carry —
so an emitted access would sail through a page the interpreter (which enforces `Mem`'s full
page-protection + backing map, §4/§13) traps on or backs with different bytes. A module that reaches
any such op therefore emits **nothing** and runs wholly on the interpreter — correct by construction
(the interpreter is the oracle, INVARIANTS.md #9) with **zero** added confinement-TCB — and the
**paged** entry below is the shipped escalation that carries `unmap`/`protect`. The mask-only gate is
module-wide (the hazard is every *other* emitted access, not the op's own function) and covers only
those shrinking/aliasing ops: `page_size`/`sub`/`len` are pure queries, and `AddressSpace.map` — a
guest **grow** — only adds committed pages within the reservation the mask already permits, so
neither is gated. The grow rides the **size/grow** axis (#717), now closed end-to-end: emitted
accesses confine against the live `mapped` read from the module's exported `mapped` global
(self-initialized to the emit-time `1 << size_log2`) rather than a baked constant, and every tier-up
event carries the window's **scalar committed extent** (`Mem::scalar_extent` — `Some(H)` iff the
admitted set is exactly `[0, H)`) which the driver writes to that global before each emitted call
(every pump host, native or in the browser, and the browser Worker's TIERUP handler alike — and the §22
`Jit.invoke` codegen seam identically: `CoopEvent::JitInvoke` carries the same snapshot, the host
writes the unit instance's global before `f0`). A window state the scalar cannot represent — a
sparse grow, a non-RW mapping, pages committed past a fixed backing — **declines** emitted execution
for that call and interprets it instead (tier-up falls through at the dispatch; an invoke uses the
interpreted delivery), so emitted code never runs over a state it would mis-admit. A bounce *inside*
an emitted call that leaves such a state gets `"mapped"` = 0, which admits nothing (#1919): the
call's next access faults rather than run over it, and the driver declines the run to the
interpreter — which is why a cooperative run whose module can change its page state is emitted
paged, carrying that state exactly instead; the map-containing function itself is
never emitted either (a remapping `call.cap` is not in-subset). `tierup_grow_window.rs` and
`jit_grow_window.rs` are the differential proofs, both directions plus the decline arms, with the
unsynced divergences pinned as negative tests. The **page-state** axis is carried by the paged entry.
What keeps an emitted access inside its window is the bounds check itself, not the `& MASK` clamp:
the clamp is to the 2^37 reservation, and on the browser's wasm32 the module's memory is the
embedder's whole linear memory. So the check is exactly `temen_mask::Window::checked` for **any**
value a host writes to `"mapped"` (`mapped < offset + width` traps; nothing wraps), and a host never
writes more than the window's backing holds — a wrong but backed live size is then a trap-parity
divergence, never an escape. The escalation past emit-nothing — a per-access **software page-check** in emitted code — has
**landed** as the paged entry (#750, `compile_module_tierup_paged`), which the browser's cooperative
tier-up selects whenever the module carries a `readonly` data segment or reaches a page op
(`map`/`unmap`/`protect`, `module_uses_addr_space_page_ops`; #1009 — every real card write-protects its rodata, so this is the
shipped default for them, not an opt-in), and which a root run whole as a leaf selects too when its
image has read-only data or page ops (`image_pages`; #2302, #1414 S4-3: the leaf's page ops bounce, and
the driver re-points `"pagestate"`/`"mapped"` after each bounce, so a root on-ramp guest and a detached
child run emitted instead of declining, invariant 14's runtime-backend × nesting cells): every
confined access in a paged module also consults a host-maintained byte-per-page state table
(`Unmapped`/`Rw`/`Ro`; base in the exported `"pagestate"` global, refreshed per emitted call from
`Mem::map_info` — page state is frozen while emitted code runs, since page ops are `call.cap`s
that never emit and never hide in a cross-tier leaf), first and last touched page, trapping through
the existing fault seam exactly where `check_prot` would. The driver writes the table's coverage to
`"mapped"`, so the bound check traps everything above it — the two checks compose. Paged-mode
limits, fail-closed: `SharedRegion` aliasing still gates the whole module (a `Backed` page's bytes
live outside the window), bulk-memory spans walk every page they touch (#1081, the `paged_walk`
fuzz target), and the page check is never
elided (an in-window proof says nothing about dynamic page state). Every **unflagged** entry emits
byte-identical code — the fail-closed default pays zero TCB — and the page check runs after the
bounds check, strictly inside `[0, mapped)`, so a wrong table is a trap-parity divergence, never an
escape.
`page_check.rs` is the differential + boundary proof (unmapped load, Ro load/store split, page-edge
straddle, unsynced-table divergence pin). The cost is ~1.5–3×+ on the random-access tail, paid only
by the modules the flip selects.

**Nested units (#1151).** A paged child on executor 2 runs its root task on its granted module's
region emit, with the page-state table in the child memory's header (#1414 ED-2); `browser-test`'s
`instpaged` item pins it in real Chromium. The page ops themselves are `call.cap`s, which no emit
takes: they run interpreted, and the table is rebuilt from the task's page map when it moves. (Until
#1414 B6-4b a second, nested emit, `compile_nested_paged`, outlined them into `env.call_interp`
wrappers serviced on the child's own vCPU; it went with the per-Worker driver.) (Read-only D40 const segments are host-applied at instantiation, not a guest op; on the wasm
tier they remain a defense-in-depth-only gap — a write to "const" data succeeds instead of faulting,
losing §5 self-corruption detection, but the guest still cannot escape.)

**Process trees: leaf processes (#1896).** A cooperative run that drives a process tree (the
browser's nimony build, `temen_nim_open`) keeps the tree itself on the interpreter — fork, exec,
wait, pipes — and runs each **leaf process** whole on emitted wasm. An image a process `execve`s is
offered to the host's emitter (`TierUpConfig::leaf`, a `LeafOffer`) unless it can **park**, i.e.
block until another process or thread acts, other than in a stream call or on its children
(`image_parks`, the engine's one predicate): the personality answers for its own ops
(`SignalSource::import_parks`, an `OpParks` — file, directory, environment and identity ops and
adopting a pipe's ends never park, `wait4` and `pspawn` park only on children, `read`/`write` only
when the process holds one of the personality's pipes, a socket or a terminal; on a core pipe end
they redirect to its stream call), a stream read parks on a core pipe end or a blocking stdin and a
stream write on a core pipe end, the address-space ops and the pipe mint never park, and a §12
concurrency op, a rebindable import, or any other import or cap call, a dynamic one included, may.
The leaf's window is flat and growable, built as every exec builds its image (`Mem::exec_window`: a
fresh window of its declared memory), and it tiers up at its entry (`CoopEvent::TierUp` naming its
program); its delivery ends the process as a return from the entry would. An image that can change
its page state — an address-space `map`/`unmap`/`protect`, inline or through an import, which the
image alone does not show — is emitted page-checked (`compile_jit_page_checked`), because a whole
run cannot decline when a hole or a protection takes its window past one bound. **Parking.** An
image that can park in a stream call or on its children (`LeafOffer::parks`) is emitted only by a
host that can **suspend** its emitted frames there — the browser's driver, with JSPI
(`WebAssembly.Suspending` on the leaf's `env.call_interp`, `WebAssembly.promising` on its entry). A
call that parks in a bounce out of it hands its task the rest of the call (the bounce's interpreted
continuation, its op rewound), and the task parks as an interpreted one would (`CoopRun::bounce`
answers `None`); the host holds the frames and runs on. Once the park clears the pump runs the rest
of the call and surfaces `CoopEvent::Resume` with its results, and the host resumes the frames with
them. A `wait4` parks this way. A spawn (`pspawn`) parks for no one: its bounce hands the pump the
request with the rest of the call (`Handoff::Spawn`), and the pump starts the process as it starts
one an interpreted caller asked for (`spawn_task`), then runs the call on. So a program that spawns
and waits, such as nimsem, runs whole on the emitted tier. A host without JSPI is not offered such
an image, which runs interpreted. (A durable form — instrument the image at its stream calls and
pause it by unwind and rewind, #1768's mechanism — was measured and set aside: nim reaches `write`
from nearly every function, so hexer instrumented grew about 6×, 339K to 2.0M instructions, past
what the tier emits.) **Scheduling:** a leaf runs as one slice between parks — nothing else in the
tree runs meanwhile, a schedule the interpreter could also have chosen. A leaf that instead
busy-waits on another process's effect through ops that do not park (polling for a file, say) never
sees it and spins where the interpreter would complete: tracked debt on #2280.

**The root as a leaf; parks on the embedder (#1954).** The run's own image is offered the same way,
at its entry (`root_leaf`, module 0), under the same predicate, on both executors: the pump's
`CoopRun::start` and executor 2's `CoopRun::new_parallel` ask it whenever they hold the image (#1414
5c). It isn't offered when the run is durable, or when emitted code can't address the root window
flat. A third kind of suspendable park
joins stream calls and children: a **declared host-completed cap** (`Host::grant_declared_host_caps`,
answered by the embedder — a browser game's `fb_present`), `OpParks::OnHost`. In a bounce out of a
leaf whose host suspends its frames, such a call parks its task in `BlockedHostCap` with the rest of
the call, the pump surfaces `CoopEvent::CapPark` once nothing else can run, and the next pump after
the call's `Completer` answers writes the answer into that continuation; the pump runs it and
`Resume` hands the frames its results.
Anywhere nothing holds the frames (a tier-up region, a `Jit.invoke` unit) the call declines with
`CapFault`: no one could ever complete it there.

**Children tier up in their own program (#2248).** A task tiers up the direct calls of the program
it runs that the program's emit makes eligible: the run's own (`TierUpConfig::root`), or a granted
module's. The first time a child of the run runs a granted module, the module is offered to the
host's emitter (`TierUpConfig::modules`, a `ModuleOffer`), and its answer serves every child, thread
and fork twin that runs the module for the rest of the run (`ProgramEmits`). The `CoopEvent::TierUp`
names the program. The browser emits a granted module as it emits the run's own, bouncing over the
live window (`compile_module_tierup_live`), with two differences. It emits against the module's
declared window, because every window a child of the module runs in is at least that. And it
dispatches through a table of the module's own functions, because the driver's shared table mirrors
only the run's own dispatch table (#2273): a `call.dyn` site emits only when the whole module does.
A fork twin of the root runs the run's own program over a table of its own, forked from the root's,
so it and its threads tier up only while its powerbox holds no `Jit`, without which neither table
can change (`child_runs_emit`).
The parallel driver's tier (`ThreadTier`, #1414 B6-3a) takes the module emitter too (#1414 ED-2).
There a detached child's window is a memory of its own, which the child's root task runs its
module's emit over: the call names the memory, and the host keeps the call's context (env cell and
page-state table) in the memory's header, past the guest's reach. The header holds one context, so
the child's threads interpret.

**A task the run starts tiers up at its entry (#1414 ED-1).** A thread, or a detached child, whose
entry its program's emit makes eligible runs the entry emitted, as a call to it would: the task's
first resume surfaces the entry (`Vm::jit_entry`), and the results end the task, as a leaf image's
do. It is as safe as the call: region eligibility already keeps every op a bounce cannot serve out of
an emitted function's whole callee closure. The root's entry keeps its own rule, the root leaf, whose
slicing and suspension a region lacks; a durable run's tasks enter interpreted, since a thaw replays
their entries. Since #1414 5c a leaf starts the same way: the root leaf, and an image a process
execs or spawns, arm their task's `Vm` to run the entry whole (`Vm::tier_up_leaf`), which carries
the leaf's `parks`. Nothing else of the task tiers up, and over a window the emitted code cannot
bound it interprets. So both executors start every emitted task alike: the pump surfaces the
entry as `CoopEvent::TierUp`, and executor 2's thread runs it, holding the frames on its stack while a
call in them waits (`BounceTask::park`).

---

## 15. Resource monitoring & metering  [SETTLED]

**Principle: monitoring is reading the meters on capabilities you granted.** Not a
bolted-on API — it falls out of the grant graph. Every meterable resource is
already a capability with a quota (cores → vCPU quota §12; memory → window
sub-range + `AddressSpace`/`SharedRegion` §4/13/14; CPU-time → fuel/epoch §5; I/O →
granted fds/`Connector`s §7; GPU → device capability §17). The party that minted a
child's grants is exactly the party positioned to observe their use.

### Properties (all fall out of the capability model)
- **Authority-bounded.** A parent observes only what it granted — its child's
  usage against the quotas it set, never a sibling's or anything above its own
  grant. "Who may monitor whom" *is* the nesting tree; no extra access control.
- **Recursive for free.** A child that is itself a parent sub-allocates from its
  own quota, so each level sees its own children at full resolution and everything
  deeper as the aggregate it granted. The grant graph viewed as a monitoring tree.
- **Monitoring and control share the object.** The quota is both the limit and the
  readout, so a parent can also act: tighten a quota, revoke a `SharedRegion`,
  cut a fuel budget, or kill the child (the §5 detect-and-kill path, available to
  a parent over its own children via the lifecycle capability).
- **The root is the embedder's child (#2113).** The embedder grants a run the
  ceilings of the run's own budget node (`temen_run::Limits`: fuel, `mem`,
  `channel`, `spawn`, `maps`; when it names none, modest defaults, since a default must
  not let a guest crash its host: 4 GiB of `mem` and of `channel`, and the process's own
  pool of mappings), and the root is charged
  to that node as a child is to its budget: its window and main vCPU, then all it
  makes. No code can use more than the grant above it (INVARIANTS #3).
- **What a capability holds for its guest is metered too (#2306).** Host memory a
  guest grows through a capability (a file's bytes; a pipe's, socket's or captured
  stream's queue; a job's output; a process's environment, which a fork twin
  shares until either writes (#2345); a table of names, descriptors, listings or
  mappings) is `channel` of the node of the domain the capability's state was
  granted to, and each buffer of 128 KiB or more is one `maps` too, the mapping
  the allocator gives it (`temen_interp::HostCharge`, `HostBuffer`). A child
  re-granted the capability spends its grantor's. A POSIX process's heap records,
  descriptor slots, arguments, working directory and `getenv` copies count too
  (#2373). What a
  fork twin or a spawned child copies of it is charged with the fork, within every
  limit, so a guest cannot fork past its grant (#2428). It is charged before it is
  allocated, refused past a ceiling with the errno a full device gives
  (`-ENOSPC` from a filesystem, `-ENOMEM` elsewhere), never an abort, and handed
  back as it shrinks or goes. File descriptors are the process's to share, as its
  mappings and address space are: each one a guest causes holds a slot of a pool
  over the soft `RLIMIT_NOFILE`, less a host reserve, while it is open, and one
  past it is `-EMFILE`. A stack an engine keeps in host memory (the bytecode
  engine's register file) is `mem` past the `FIBER_STACK` its vCPU's charge pays
  for (#2336). The `cap_abi` fuzz target holds the whole surface to this: random
  capability calls against a default powerbox under small budgets, where a host
  panic, an abort or an outsized allocation is a find (#2353).

### Per-resource readouts (all read off structures the parent already owns)
vCPU/core-time + scheduling stats vs quota; resident/mapped memory vs window +
**fault counts** (double as a §5 self-corruption signal); fuel/epoch consumed +
rate (runaway signal); I/O volume/rates on granted fds/`Connector`s; GPU
submission/time vs device quota; capability-table occupancy.

### Push vs pull
- **Pull:** parent reads meters on demand — cheap, no guest involvement.
- **Push:** parent registers thresholds and gets an event on crossing (e.g.
  ">80% memory quota" or "fuel-rate spike"). Rides §12 event-parking (a monitoring
  fiber parks on the threshold event). Primary interface — polling a deep tree is
  wasteful.

### New primitive
- **`Monitor`/`Meter` capability** — attenuable to a subtree; confers *read* access
  to a child's meters + optional threshold-event registration. **Split from
  `Instantiator`** (which confers control), so observation can be delegated (e.g.
  to a metrics-collector guest) without delegating the ability to re-quota or kill.

### Honest caveat
Resource accounting is observable, so it is also a **covert channel** (§9). A child
modulating CPU/memory/fault behavior can signal a colluding sibling that observes
contention; exposing one child's high-resolution meters to *another* widens it. A
parent monitoring its own children is fine (already more privileged); cross-child
high-resolution visibility is a distrust-scaled, deliberate decision.

---

## 16. Substrate options  [OPEN]

The isolation layer should be an **abstraction with multiple backends**, because
our model is capability-based and no-ambient-authority and so maps onto more than
one substrate:

- **Commodity OS backend** (Linux/Windows/macOS): domains → processes; window →
  reserved `mmap` region; confinement → masking + guard pages; cross-domain →
  shm/`memfd` + IPC; granted I/O → seccomp + fd capabilities. Broadest deployment.
- **seL4 backend** (high-assurance / embedded / hypervisor): our concepts map
  almost 1:1 onto seL4 primitives — domain ≈ CSpace+VSpace+TCBs, handle table ≈
  CSpace capabilities, cross-domain ≈ endpoints (fast IPC), window ≈ a VSpace
  built from untyped/frames, `Instantiator` ≈ Retype + cap grant into a child
  CSpace. Bonus: seL4's **capability derivation tree gives us revocation** (the
  §7 parked item) at the OS layer.

**What seL4 does *not* give us:** the VM itself. seL4 isolates *native* code in
address spaces; our verifier, JIT, SSA target, and masking codegen are a userspace
layer we build *on* it, the same on any backend. And seL4's proofs cover the
*kernel*, not our compiler — our biggest TCB risk (verifier+JIT) persists
regardless. Spectre also stays our problem (the functional proofs don't cover
microarchitecture), though seL4's **time-protection** research is an ally, not a
hindrance.

**Framing:** seL4 is the substrate for the *hardware-isolation half* (tier 3,
cross-domain, supervisor, capability bookkeeping); the *software-isolation half*
(tiers 0/1, the verified-bytecode VM) sits above any kernel and needs no seL4.
Frameworks like the seL4 Core Platform / Microkit, CAmkES, or Genode would host
our components.

### Platform abstraction & portability  [SETTLED — Linux/macOS/Windows at parity (Phase 3.5 done); seL4 backend still future]

The escape-critical core is **already portable**: trap-confinement (§4) is pure
arithmetic (`temen-mask` is `no_std`, dependency-free), so the security hinge carries no
OS-specific code. Portability concentrates in two **non-TCB** layers, isolated behind a thin
**Platform Abstraction Layer** (PAL) in the runtime/JIT — never in the audited crates:

- **Virtual-memory management** — reserve a large window, commit the backed prefix, guard
  the tail: `mmap(PROT_NONE)`/`mprotect` (Linux/macOS) ↔ `VirtualAlloc`
  (`MEM_RESERVE`→`MEM_COMMIT`) + `PAGE_NOACCESS` (Windows).
- **Trap-catching safety net (§5 detect-and-kill)** — an out-of-window fault → a clean
  `MemoryFault`: POSIX `SIGSEGV`/`SIGBUS` + `sigsetjmp`/`siglongjmp` (Linux/macOS) ↔ Windows
  **VEH/SEH** on `EXCEPTION_ACCESS_VIOLATION`. **macOS caveat:** Mach exceptions
  (`EXC_BAD_ACCESS`) can intercept ahead of BSD signals (the Wasmtime macOS wrinkle).
- **Futex layer (§12 `wait`/`notify`)** — Linux `futex` ↔ macOS `os_sync`/`__ulock` ↔
  Windows `WaitOnAddress`.

**Lever:** we share Cranelift (D36), and **Wasmtime has already solved cross-platform trap
handling + VA management on all three OSes** — same backend, same problem — so the PAL
borrows a proven design rather than inventing one in §18's riskiest area.

**Tier portability is not uniform:** tier-1 **MPK/PKU is Linux/x86-only**; on macOS and
Windows tier 1 degrades to tier 0 (masking + MMU) or tier 3 (separate process). Tiers 0 and
3 are portable. State this so the isolation story is not over-promised off Linux.

**Staging:** Linux + macOS first (the unix path; the `compile_error!` in `temen-jit`
gates genuinely-unsupported targets, not a permanent stance), Windows VEH/SEH next — **now
done**. Window/mask/interp logic is platform-independent; only the PAL is per-OS. Windows
landed as its own milestone — **Phase 3.5 (§18)** — and Linux/Windows/macOS are now kept at
parity by a gating three-OS CI matrix.

---

---

## 17. Acceleration  [SIMD SETTLED (fixed-128), GPU SETTLED]

### SIMD  [SETTLED — fixed-128 baseline; wider widths deferred]
**Decision: a first-class fixed-width `v128` value type with real hardware
codegen (Cranelift → SSE2/NEON), not scalar expansion.** 128-bit is the
guaranteed floor — SSE2 is on every x86-64 and NEON on every aarch64, so a
`v128` op always lowers to one real vector instruction. **Wasm-parity is *not* a
design goal**; wasm v128 was only the lens that surfaced the gap. The op set is
designed for real hardware SIMD on its own terms (build/inspect, integer/float
lane arith, bitwise, shuffle/swizzle), grown **evidence-driven** — an op is added
only when a real kernel emits it (same program-first discipline as the chibicc
and wasm-transpiler op sets). The wasm bridge (§17→`temen-wasm`) maps wasm v128 →
IR v128 and cleanly rejects what it can't map (`Unsupported`), its existing stance.

- **Escape-TCB delta is small and isolated.** Vector arithmetic/lane/shuffle ops
  are register-to-register and add **zero** escape surface — the verifier just
  gains total lane-typing rules. The *only* confinement change is the wider masked
  access: a `v128.load`/`store` masks the **final effective address** so
  `[addr, addr+16)` stays in-window (the same I1 invariant as scalar, 16 bytes
  wide), so `temen-mask` + `fuzz/mask` gain 16-byte-width coverage (D38).
- **Float lanes are NaN-insensitive in the differential.** Per-lane NaN bits
  aren't pinned across backends, so the interp↔JIT v128 differential is
  NaN-insensitive per lane and vector-float modules stay excluded from the
  byte-exact window oracle — the same caveat as scalar floats today.
- **Wider widths (256/512) are feature-detected, deferred — and the blocker is the
  backend, not the design.** MVP ships `v128` plus a **feature-detection hook** (host
  reports supported vector width) so guests/frontends can dispatch; the wider-width IR
  *types* (`v256`/`v512`) are deferred. The design skeleton is already right and the
  verification story holds: a wider type would add only total lane-typing (zero new
  escape surface), the masked load/store just widens to 32/64 B on `temen-mask`'s
  width-parametric guard, and **the differential survives because lane semantics are
  width-agnostic** — the interpreter (exact per-lane) and the JIT (1× wide *or* split
  into 2×/4× `v128`) agree bit-for-bit on integer lanes, and the feature-detect query is
  per-*machine* not per-*backend* so interp and JIT on one host take the same path (only
  the existing float-NaN caveat carries over). **What's actually missing is in Cranelift:
  its x64 backend has no YMM/ZMM register class** (`RegClass::Float` is XMM/128-bit; the
  `has_avx512f`/`use_avx2` predicates only pick better *128-bit* encodings). Emitting a
  native `vpaddd ymm` needs a new register class + lowering rules *in the shared backend*
  — i.e. owning codegen, which **D36/D49 deliberately don't**. So the "native" lowering
  arm is empty until Cranelift grows wide vectors upstream; the "split-to-`v128`" arm
  gives nothing a hand-written `v128` loop didn't. **ROI of guest-emitted wide SIMD is
  therefore low for this project**: (1) we can't capture the throughput without forking
  the backend off the "as fast/secure as wasm" line; (2) it's effectively **x86-only** —
  ARM has no NEON-256 (its wide path is *scalable* SVE, rejected below), so it cuts
  against portability; (3) AVX-512 presence is fragmented (fused off on Intel hybrid
  client; AVX10 mid-consolidation), and many vector kernels are memory-bandwidth-bound
  where width buys ~0. **The higher-ROI homes for width-hungry work are elsewhere:**
  *(a)* a **host-provided vectorized capability** (`dot`/`gemm`/`memcpy`/crypto/codec the
  host implements with its own tuned AVX-512, invoked via `call.cap` + a zero-copy
  `(ptr,len)` borrow, §7/§13) — guest stays portable + sandboxed, host owns the
  fast/unsafe SIMD, zero backend cost to us, the project's exact grain; *(b)* the **GPU
  broker** (below) for genuinely throughput-bound dense numerics. **Revisit trigger:
  Cranelift adding upstream wide-vector support** (then it slots in nearly for free) — not
  merely "a kernel wants it," since that wouldn't lift the backend blocker. **Scalable
  vectors (SVE/RVV) are rejected** (runtime-variable width makes the one security-critical
  unit — the masked-access bounds proof — runtime-variable too; no Cranelift support;
  fragmented HW benefit).
- **An opt-in *host-dependent* (non-deterministic) SIMD mode is an accepted future
  direction.** The default stays **fixed-128, deterministic** (the replay / freeze-thaw /
  byte-exact-oracle contract). But a guest/embedder that prioritizes raw throughput over
  those guarantees may opt into legalizing to the **host-native vector width** (256/512),
  accepting that results and snapshots become **host-dependent** (no cross-host replay, no
  durable freeze-thaw across machines, excluded from the scalar-128 oracle differential) —
  the same bargain a native binary already makes. This is a **product-sanctioned tradeoff**,
  so the determinism objection is *not* the blocker for this mode. The actual blocker is the
  same backend gap above: until **Cranelift grows an upstream wide-vector register class**,
  the host-native arm has nothing to lower to (splitting to `v128` buys nothing). So the mode
  is *designed-in but not buildable yet*; when Cranelift lands wide vectors it slots in as a
  non-default flag (e.g. a `SimdWidth::HostNative` legalization policy in the on-ramp +
  `temen-jit`), leaving the deterministic default untouched. Until then, width-hungry work uses
  the host-provided vectorized capability *(a)* or the GPU broker *(b)* above.

### GPU = WebGPU via a sandboxed broker  [SETTLED]
The VM does *not* execute GPU code, and the guest never touches the driver. GPU
access is a **WebGPU-shaped capability** (`GpuDevice` / `Surface` / queues +
typed buffers/textures/pipelines/bind-groups). Chosen because it is the one GPU
API already designed for hostile guests, and it is fast/safe enough for the
browser — good enough here.

- **Driver = TCB we don't own.** Unlike CPU code (our verifier+JIT, mature
  silicon isolation), the GPU path runs through a vendor's proprietary driver and
  GPU silicon we can't audit. Strategy is therefore *contain + constrain input*,
  not verify.
- **Sandboxed GPU broker** — the driver runs in its own domain (tier 3). The guest
  calls the validated capability; the broker services it. A driver bug lands in a
  sandboxed process, contained by that sandbox + the IOMMU — not the kernel, not
  other guests.
- **Validated API, not raw command buffers** — every call host-validated and
  bounds-checked; no operation can express raw DMA. *Built (#2665):* one protocol for every
  host, `crates/temen-gpu`. A guest submits command streams over objects it names by id; each
  stream is decoded totally and checked against the live ids before any of it runs, and WebGPU
  validates the rest. Being plain data, the same streams can cross to the broker below.
- **Host-recompiled shaders** — guest WGSL/SPIR-V is validated, every
  array/buffer/texture access clamped in-bounds, UB stripped, then re-emitted for
  the driver (Tint/Naga-style). This is the GPU analog of our verifier+JIT.
- **HW defense-in-depth** — per-context GPU page tables, IOMMU-fenced DMA,
  mandatory zeroing of new allocations.
- **Async** — submit/fence; the fiber parks on a completion fence (§12). Zero-copy
  with the window (§13) via staging buffers is the IOMMU-sensitive hot path.
- **Rendering-vs-compute lever** — a higher-level draw-list/canvas API (no
  guest shaders) shrinks guest leverage over the driver; expose the most
  conservative API that meets the need. (Driver stays in the TCB either way;
  containment is what bounds it.)
- **Residual risks (accepted):** safety rests on the validator/translator being
  correct, the broker sandbox holding, and the IOMMU being present/correct — then
  a driver bug is *contained, not catastrophic*. Side channels (pixel-timing,
  contention) → §9-style covert-channel posture. **DoS is the honest weak spot**
  (coarse GPU preemption) → meter + timeout + context-kill.

---

## 19. Debugging & observability  [BUILT — `RuntimeDebugSession` + `StepObserver` + `CapTape` + `CheckpointLadder` + `temen-dap` live-attach + JIT DWARF]

> **Work-breakdown & detailed designs:** `DEBUGGING.md` (workstreams W1–W8, sequencing,
> open decisions). This section stays the canonical *rationale*; that doc is the *plan*.

Good debugging is a **first-class ergonomics goal**, not an afterthought. The architecture
yields three debugging pillars cheaply, plus one that is real work — pursue all three cheap
ones as pillars and stage the expensive one.

**Status (updated 2026-12, `#3316` / `#3336`–`#3344`).** All four pillars have shipped on the
single `temen-runtime` architecture:
- **One debug driver (`RuntimeDebugSession`) sharing `driver.rs` via zero-cost observers:**
  `temen-runtime::RuntimeDebugSession` drives `Engine::Bytecode` directly through `driver.rs`'s
  cooperative stepper (`step_carrier_once_with_observer`, `drain_coop_queues`) parameterized by
  zero-cost generic `StepObserver` / `CoopQueueObserver` traits (`NoopObserver` compiles to zero
  overhead on production runs; `DebugObserver` provides breakpoints, conditions, watchpoints,
  single-step, multithread/fiber selection, and `fork`/pipe inspection).
- **Time-travel & deterministic replay (`CheckpointLadder<T>` + `CapTape`):** reverse debugging
  (`seek`, `step_back`, single-seek `step_back_source_line`) runs over unified 4 KiB page-deduped
  `PageImage` checkpoints (`CheckpointLadder<T>`, `#3338`) with dirty-aware
  `restore_bytecode_mem_tracked` (`#3337`, retiring the separate `UndoJournal`) and `CapTape`
  park-to-wake replay (`#2558`).
- **Live-attach DAP over frozen Cranelift/Bytecode artifacts (`#3344`):** `temen-dap` consumes the
  frontend-neutral IR `DebugInfo` side-table (`debug.loc` / `debug.var` / structured `TypeDef`,
  produced by chibicc, `temen-wasm`, `temen-llvm`, and `temen-text::parse_module_debug`), supports
  both `launch` and `attach` (`RuntimeDebugSession::from_artifact_bytes`), and exports live
  canonical `v61` artifacts via `temen/freezeArtifact` — enabling freeze on native Cranelift →
  time-travel debug/inspect/mutate in DAP → resume on Cranelift.
- **Cranelift DWARF + always-on trap backtraces:** `temen-jit` emits DWARF `.debug_frame`/`.debug_line`/
  variable-location DIEs for gdb/lldb plus always-on symbolized trap-time and fiber-rooted backtraces.

1. **Record/replay & time-travel — shipped in deterministic mode.** With no ambient authority (§7),
   guest nondeterminism enters through capabilities; logging `call.cap` inputs/outputs (`CapTape`,
   including park-to-wake async cap completions `#2558`) and running under `RunMode::Cooperative`
   (§12) yields a fully **replayable** trace — the capability boundary *is* the recording boundary.
   Time-travel (`seek(t)`, `step_back`, `reverseContinue`) restores the nearest 4 KiB page-deduped
   `CheckpointLadder<T>` rung via dirty-aware `restore_bytecode_mem_tracked` and replays the short
   tail deterministically. **Caveat (inherited from §12):** "all nondeterminism via capabilities"
   holds *only in single-vCPU/deterministic mode*. Under parallel concurrency (threads, relaxed
   atomics, work-stealing fibers — §12/§23) shared-memory **race outcomes** bypass the capability
   boundary, so production parallel domains freeze at any point (`FrameSnap` v61) and attach into
   deterministic `RuntimeDebugSession` for interactive debugging.
2. **Trustworthy backtraces even after corruption — shipped.**
   The out-of-band control stack (D5/§5) holds return addresses the guest cannot forge or smash, so
   a corrupted in-window data stack cannot destroy the trace — the inverse of native debugging, where
   a smashed stack destroys the backtrace. `temen-jit` emits DWARF CFI and always-on symbolized
   trap/fiber backtraces; with migratable fibers (D57/§23) the walk is **per-fiber**, not
   per-thread (each fiber owns its control+data pair).
3. **Bytecode interpreter as the unified debug engine — shipped.**
   `temen-runtime::RuntimeDebugSession` shares `driver.rs`'s cooperative execution path via
   `StepObserver` / `CoopQueueObserver` with breakpoints, conditions, watchpoints, backtraces,
   multithreaded/fiber inspection, `CheckpointLadder<T>` reverse execution, and `from_artifact_bytes`
   / `freeze_artifact` live-attach for `temen-dap` (native + browser wasm32) and programmatic
   embedders.
4. **Source-level debugging — shipped across all frontends and engines.** Source-location +
   variable-location + structured type metadata flows **frontend → IR `DebugInfo` narrow waist
   (§3a) → `RuntimeDebugSession`/`temen-dap` and Cranelift → DWARF**, so both VS Code / browser
   DAP and gdb/lldb set source breakpoints and inspect typed variables.

**Debugger = a host-side capability** (`RuntimeDebugSession`, shaped like the §15 `Monitor`): it
*observes* a guest from outside, so it never widens the guest's authority and fits the ocap model.
Debug info is **tooling, untrusted for escape** (§2a) — strippable, and the verifier never trusts
it.

**Memory-access instrumentation hooks (built, all backends — see `HOOKS.md`).** A distinct
observability seam from the four pillars above, for embedders rather than interactive debuggers:
an instance can opt into a **hook around every guest memory op** (loads, stores, v128, atomics,
`mem.copy`/`move`/`fill`) — observe the effective address + width (or bulk span) *before* the
access, and optionally **veto** it (a backend-identical trap). The two motivating consumers are
**memory-safety validation** and an **educational platform** that estimates cache misses / page
faults from the access trace to score student programs. The hard constraint is **zero cost for
programs that don't opt in**, met *structurally*: hooks are an **IR-to-IR instrumentation pass**
(`temen-opt`) that inserts a `call.cap` before each memory op and re-verifies (fail-closed, §2a) —
the engines are untouched, so an un-hooked module is byte-identical, and a hooked module runs on
all three backends with an event stream **identical by the §3 parity invariant** (the JIT
included, with no change to the §4 masking lowering). Like the `Inspector`, a hook is a host-side
*observe* capability that never widens guest authority (it rides the §7 `HostFn` interface). It is
delivered by module rewrite, so it observes the **post-SSA-promotion** IR (same trade as pillar 4)
and, under multi-vCPU (§12), the shared-`Host` handler sees every vCPU's accesses but in a
schedule-dependent order. Surfaced as `Instance::with_mem_hooks` (`temen-run`) and
`temen_instance_with_mem_hooks` (the C ABI, `temen-capi`); full design, phasing, and measured
hooked-run overhead in **`HOOKS.md`**.

**Tension to record (it entangles the §3d perf pass — now concrete, not hypothetical):** SSA
promotion (the implemented headline perf win, §3d) gives a promoted local **no memory
address**, so it is not inspectable as a variable. A debug build therefore either **disables
promotion** (locals stay in-window, addressable) or emits **Cranelift value-location lists**
so the debugger finds the register/stack slot — the classic `-O0`-vs-optimized-debug trade,
here tangled with our headline optimization.

---

## 20. Frontends & language on-ramps  [LLVM on-ramp BUILT (D54) + wasm bridge built; breadth ongoing]

chibicc is the **MVP frontend** (§3d); the goal is to be a target for **many** languages.
The enabling principle should be explicit:

- **The IR is the stable target/ABI; frontends are plugins; every frontend is
  untrusted-for-escape (§2a) and re-checked by the verifier.** Adding a language therefore
  costs **no TCB** — the eBPF lesson, generalized.

Two distinct on-ramps (different bets; the design records both, **priority deferred**):

- **LLVM → our IR (breadth):** buys *every LLVM language* (C, C++, Rust, Swift, Zig…) from
  one component. The team-tractable form is a **PNaCl-style LLVM-bitcode→IR translator** (the
  cited NaCl/PNaCl "SSA as a sandbox target" lineage), not a from-scratch TableGen backend.
  Caveat: LLVM bitcode is not a stable format — pin a frozen subset, as PNaCl did.
- **wasm → our IR (compat):** the whole wasm ecosystem, cheaply — but inherits wasm's
  structured/relooped CFG and 32-bit-flavored memory, so it does not showcase our §1a edges.

**Thesis worth stating: we are a strictly better LLVM target than wasm.** Native irreducible
control flow (D2, no relooper), the 64-bit address space, multi-value returns, and
first-class tail calls (D6) are exactly what LLVM emits and what wasm forces a frontend to
contort — a real §1a differentiator.

**Hard parts to name (not hide):** C++ exceptions / unwinding (the §18 unwind-table open
item), `setjmp`/`longjmp` and EH lowered onto §6 stack-switching, intrinsic coverage, and the
non-negotiable **two-stack constraint** (§3d) — any frontend must place address-taken objects
on the in-window data stack, scalars in SSA, control out-of-band, exactly as `codegen_ir.c`
does. Generalizing that discipline to LLVM is the work.

### 20a. The LLVM on-ramp, built (`crates/temen-llvm`)  [D54 exit criterion MET]

An AOT **LLVM-bitcode → TEMEN-IR translator**. Untrusted-for-escape (§2a): its output is
re-verified, so a translation bug is a clean error, never an escape — adding it cost **zero
escape-TCB**. It links libLLVM at **build/dev time only** (via `llvm-ir`/`llvm-sys`, LLVM 18
pinned), so it is **excluded from the workspace** and built as a Linux-dev-only CI lane — the
cross-OS runtime never links libLLVM (off the runtime path). **Legalization is out-of-process**:
`clang -O2 -emit-llvm` runs `mem2reg`/SROA, so scalars arrive in SSA registers (the §3d two-stack
split falls out of LLVM's own promotion — address-taken `alloca`s that survive → data-stack slots;
the rest → SSA) and the on-ramp only walks the legalized bitcode read-only.

- **Core.** The headline is the **SSA → block-argument conversion** (the §1a win over wasm):
  LLVM dominance-SSA + φ-nodes → Temen's dominance form — φ-results become block params whose
  args branches supply, and every other value a block reads is captured from the block that defines
  it (#2454); loops/joins/irreducible/critical edges need no edge splitting. Plus: narrow ints
  collapse to `i32` with re-emitted truncation / sign-extension at the hazards (§3b — incl. signed
  `icmp` on a narrow operand); pointers are `i64`;
  the **data-SP is the function's first param**, constant through the function (a call passes
  `sp+frame_size`). A block that uses the SP captures it rather than taking it as a param.
- **Scalar+memory+call+aggregate coverage.** Integer/float arithmetic, `icmp`/`fcmp`, casts;
  `switch`→`br_table`; globals low in the window as `data` segments (read-only ones **page-isolated**
  from writable, D40); direct/indirect calls; struct GEP + by-value structs (`sret`/`byval` and
  register coercion) + **multi-value returns** (a small struct → multi-result, §3a); memory
  intrinsics (constant-length inline, variable-length via **synthesized runtime `memset`/`memcpy`
  loop helpers** — the first hand-built multi-block CFGs); funnel-shift rotates, `ptr↔int`, `freeze`,
  constexpr-GEP, `llvm.load.relative`; **2-lane 32-bit vectors** (`<2 x float>`/`<2 x i32>`)
  scalarized to a packed `i64`.
- **libc & the powerbox (Lane C).** A program that does I/O gets a synthesized `_start` powerbox
  entry; libc binds via **§7 named imports** the host resolves at load — `write`/`read`→`Stream`,
  `exit`→`Exit`, the `malloc` family→a merged-in dlmalloc that grows the heap into the reserved
  window tail through a synthesized `sbrk`, `vm_map`-committing pages on demand via the `Memory` cap
  (the §1a sparse-address win); the stdio output family (`puts`/`putc`/`fwrite`…) and constant-string `printf` lower to
  `Stream.write`. **All libc *logic* runs in the guest** as synthesized/translated IR; only the
  irreducible boundary primitives (`write`/`read`/`exit`/`vm_map`) are host capabilities.
- **Proof (the D54 "matches native clang" exit criterion).** All **eight** chibicc corpus
  libraries — SHA-256, xxHash, stb_perlin, tiny-regex-c, jsmn, heapgrow, miniz/tinfl, clay — run
  **byte-identical to a native `clang` build**, on **both** the interpreter and the JIT (the §18
  differential). Every translation test is interp == JIT == native/hand-computed.
- **Pending (general-C breadth, beyond the corpus; tracked in `LLVM.md`).** Wider/other SIMD
  (`<2 x double>`, `<8 x i16>`), `llvm.bitreverse`, transcendental libm (a guest `libm`),
  `envp`/`getenv`, and the deferred-hard items (C++ EH, `setjmp`/`longjmp`, byte-exact float
  `printf` — needs a bignum formatter). *(Done since: varargs `printf`/`fprintf` with `%s`/flags/
  precision, `realloc`, overlapping `memmove`, `bswap`, and `argc`/`argv` — the §3e args buffer at
  the fixed offset `POWERBOX_ARGS_BASE`, D44.)*

---

### 20c. The partial-evaluation on-ramp (`crates/temen-peval`)  [BUILT — first Futamura projection, host-side + guest-side (in-sandbox)]

A guest that wants to run JS/Python/Lisp/a DSL ships an **interpreter** (compiled to our IR
via the C or LLVM on-ramp) and pays interpreter overhead forever, or hand-writes a per-language
JIT on the §22 `Jit` capability. `temen-peval` adds a third option — the **first Futamura
projection**: partial-evaluate the interpreter against a fixed program and get the *compiled*
program out. `spec(interp, program)(input) ≡ interp(program, input)`, with the dispatch loop,
opcode decode, and program-walking folded away. **Write only the interpreter, get the compiler
for free** (weval's value proposition for SpiderMonkey, applied here).

- **Posture — untrusted-for-escape, identical to the LLVM on-ramp (§20a).** The engine is a
  pure host-side `Module → Module` transform (depends only on `temen-ir`). Its output is
  re-verified (`temen_verify::verify_module`) before it runs, so a specializer bug is a clean
  verify error, **never an escape**. The correctness spec is the differential oracle: the
  residual must equal the interpreter on **both** backends (interp and JIT) for every input.
- **Why Temen is a good substrate.** SSA-on-the-wire (§3, §3a) skips weval's hardest first step
  (SSA reconstruction from a stack machine); total/deterministic semantics (§3b — div/`INT_MIN`
  trap, shifts mod width, wrapping) make folding sound with no UB to reason around.
- **Engine — online polyvariant symbolic execution** (weval's shape). Each SSA value is
  abstractly a constant or a residual value; pure integer ops with constant operands fold
  (matching the interpreter's arithmetic exactly), the rest is emitted into the residual. The
  **context** threaded through the CFG is `(call stack, constant valuation of the live
  abstract-memory cells)` — each frame `(block, constant valuation of its live SSA values)`, one
  frame for a single function and deeper when calls are CFG-inlined; one residual block per
  context, memoized — so a constant PC drives loop unrolling and repeated contexts reconnect
  (bounded by a block budget).
  - **Constant memory** is a *caller contract*, not a runtime-enforced invariant: a load from a
    caller-declared-constant address folds to those bytes (a readonly data segment by default,
    or an arbitrary region / explicit overlay via `SpecConfig`). A false promise is a miscompile,
    never an escape (cf. weval's `assume_const_memory`).
  - **Value-stack renaming (Stage 2):** a caller-designated private window range (the
    interpreter's operand stack/locals) is modeled as abstract memory — its constant-address
    full-width stores/loads are lifted into SSA and elided, so the in-memory stack vanishes from
    the residual. `rename_is_private` additionally lets a pointer-addressed heap coexist with it.
  - **Cross-function `call` is inlined at the call site.** A static-control-flow callee is traced
    straight-line into the caller's block (static recursion unrolls); a callee whose control flow
    stays dynamic has its **CFG inlined as residual blocks** — the context's call stack carries the
    caller's live values through the callee (dead ones cleaned by the optimizer) and each `return`
    becomes a branch to the continuation. Loops and `unreachable` in the callee work; one residual
    function still comes out. A constant-index `call.dyn`/`ref.func` resolves through the
    identity table and inlines too. (Indirect-dynamic/host calls are not inlined.)
  - **Outlining (residual-call mode, opt-in).** Instead of inlining, each `(callee, arg pattern)`
    can be specialized to its own residual function (memoized/shared) and called — a multi-function
    residual that bounds code growth and specializes **dynamic-depth recursion** (a finite
    self-recursive residual where inlining would diverge). Requires no rename region (no abstract
    cells to thread across the call).
  - **CFG cleanup** (shared with the generic optimizer): constant folding, branch resolution,
    dead-block / dead-value elimination, block merging, dead block-param elimination — so
    residuals come out as tight straight-line/looped code, not `br`-chains.
- **AOT, by construction.** Nothing is runtime-coupled: `specialize → verify → encode_module`
  produces a shippable artifact; load it with `decode_module` and run or `temen_jit::compile_and_run`
  it with zero specialization cost at run time (the host-side/offline architecture).
- **Guest-side, in-sandbox — built.** The engine also runs *inside* the sandbox: `temen-peval`
  compiles to temen-IR through the Rust→temen-IR on-ramp (`no_std` + `alloc`, `default-features = false`
  to drop `libm`), so an ordinary guest can `specialize → encode_module → §22 Jit.compile → invoke`
  a residual without leaving its domain — the first Futamura projection performed in-sandbox by an
  untrusted program, the residual re-verified before it runs (zero new escape-TCB; the trust hinge is
  verification, not the producer). Demonstrated end-to-end by `crates/temen-llvm/tests/peval_jit.rs`
  (a guest specializes + JITs a module) and `peval_futamura.rs` (a guest specializes a `br_table`
  interpreter against its program — dispatch + decode fold away — and JITs the result); the
  `specialize` closure's in-sandbox translate+run is regression-pinned by `peval_in_sandbox.rs`. The
  residual IR and the JIT back half are shared with the host-side path.
- **Measured ROI** (register-machine bytecode, runtime-controlled loop, release): removing
  dispatch by specialization is **~5–6×** on either backend (apples-to-apples, same backend); the
  end-to-end software-interpreted → compiled-native path is **~470×**. Lean-ISA dispatch-overhead
  fraction, not a universal constant — a heavier decode shows more.
- **Coverage today:** integer/long, **scalar-float**, **and common v128 (SIMD)** ops — arithmetic,
  compares, fused multiply-add, float↔int conversions and reinterpret/demote/promote casts; plus the
  common SIMD lane ops (splat, extract/replace, lane int+float arithmetic/compares/shifts, bitwise,
  shuffle, swizzle) — all constant-**folded** bit-for-bit the interpreter (NaN payloads + the wasm
  min/max/nearest rules preserved, float lanes reusing the scalar folds; a trapping `trunc` folds
  only in range and is otherwise kept so it still traps); static + dynamic branches; any-width
  constant-memory reads; renamed stack/locals (word **and** narrow `i8`/`i16` cells, with a dynamic
  heap alongside); cross-function `call` inlining — direct **and** constant-index
  `call.dyn`/`return_call.dyn`/`ref.func` (resolved through the identity module-0 table) —
  with static + dynamic control flow, recursion, and loops; and opt-in **outlining** (specialize a
  callee to a shared residual function, for dynamic-depth recursion / bounded size); **and the
  guest-side, in-sandbox engine** (above). **Remaining enhancement (not a gap):** the **exotic SIMD
  ops** (saturating add/sub, widen/narrow, lane convert, dot, pairwise, pmin/pmax, avgr, popcnt,
  any/all-true, bitmask, q15) still pass through unfolded.

---


Consolidates what §9/§12/§14 imply but never state in one place: **how synchronous the
host/guest (and guest/guest-as-host) boundary is.**

- **One call shape, and it is synchronous.** `call.cap` produces a result (§3b); the MVP caps
  return a synchronous negative-errno `i64` (D42). There is no separate "async instruction."
  **So host↔guest can be entirely synchronous — that is the default.**
- **"Async" is a construction *on top*, not a second mechanism.** The §12 async-first ABI
  applies only to *blocking-capable* ops: such an op returns a **completion handle**
  synchronously and the runtime parks the fiber (§12 event-parking). Non-blocking caps
  (compute/codec/GC/`map`/vDSO-read) are plain synchronous calls (§9 paths 1–3); a single-
  fiber C guest with nothing else to run simply blocks its vCPU, paying nothing.
- **Synchronous in both directions.** Reentrancy (§12): a host handler may call back into
  guest code on the *same fiber* (a `qsort` comparator, a GC callback) — synchronous
  host→guest as well as guest→host.
- **Nesting (§14):** a child capability resolves at grant time to a **pass-through** (one hop
  to the ultimate handler, zero added cost at any depth) or the **parent's own handler**
  (parent virtualizing). A virtualized op runs **synchronously on the child's calling
  fiber** — child `call.cap` → trampoline → parent handler → return — composing to any depth.

**The governing principle:**

> **Synchrony is interface-guaranteed; cost is host policy the guest cannot observe.**

`call.cap` is always synchronous in *shape*, and the child "cannot tell whether a capability
is real or parent-emulated" (§14). Only the *realized cost* differs, gated by **isolation
tier**, not by the interface:

- **Same process (tiers 0/1 — cooperating / nested child):** trampoline + table lookup,
  **inline-able to ~free, no flush** (§9 path 1). Virtualized hops add one trampoline each;
  pass-through hops add nothing → the zero-overhead-nesting steady state.
- **Across distrust (tier 3 — separate process):** the interface stays synchronous in
  *shape*, but is realized as IPC + (crossing distrust) the Spectre flush tax (§9 path 6).
  Keep it cheap by **batching via async shared-memory rings** (§13 / §9 path 5) — which is
  *why* the ABI is async-first: to amortize the **distrust** boundary, not because the cheap
  one needs it.

**Honest caveat:** a synchronous blocking chain across nesting levels (child blocks →
parent-as-host blocks on *its* host → …) blocks the vCPU per level (§12 overcommit), and
parent-virtualized faults are the slow path (§14). Bounded, but it is where synchronous
nesting bites.

---

## 21. Durable domains, snapshots & embedding  [DURABILITY built (canonical v61 `FrameSnap` across Bytecode & Cranelift); browser built]

> **Detailed designs & status:** `DURABILITY.md` (durable domains — canonical `FrameSnap` capture,
> `PageImage` + `WpTracker` dirty-page deltas, `FORMAT_VERSION = 61` wire container) and
> `BROWSER.md` (the interpreter-as-wasm build). This section is the canonical *rationale*; those
> docs are the *plans*.

Three capabilities the architecture makes cheap and wasm makes hard: **freeze a running domain to
bytes, restore it elsewhere, and run the whole VM inside a browser.** Each falls out of decisions
already settled — total IR (D34), out-of-band control stack (D5), flat block-local SSA (D1), and
the trap-confined linear window (D38/D63) — without guest-memory shadow state or IR
instrumentation.

### Durable domains (freeze / thaw / restore)  [D60 — superseded by `#3316` canonical `FrameSnap`]
Any verified domain (and any §22 guest-JIT unit or Stage 4 PIC shared library) can be quiesced,
serialized to `(sparse 4 KiB window pages + prots, canonical IR frames, budgets, regions/pipes,
handle table, detached children/twins)`, and later restored to **bytewise-equivalent** execution —
on either `Engine::Bytecode` or `Engine::Cranelift`, under `RunMode::Cooperative` or
`RunMode::Parallel`, or attached directly into `RuntimeDebugSession` / `temen-dap` (`#3344`),
surviving recompiles, Cranelift upgrades, and ASLR:

- **Uninstrumented canonical host-captured IR frames (`FrameSnap` / `TAG_FRAMES`, `#3316`):**
  The earlier IR→IR shadow-stack transform (`temen-durable`, `ShadowArena`, `Memory::shadow`,
  `Inst::DurableShadowBase`, `durgen`) was **retired in `#3335`**. Guest IR is never rewritten and
  zero runtime-private words live in guest linear memory (`INVARIANTS.md` #16). On `Engine::Bytecode`,
  `ExecState::capture_frames` directly snapshots each live frame's canonical `(unit_id, func, block,
  inst, sparse typed SSA values)`. On `Engine::Cranelift`, cold out-of-line `TRAP_FREEZE` capture
  blocks at safepoints/call boundaries spill live SSA values into a host-side capture buffer and
  unwind cleanly with zero fast-path codegen tax — also powering native uninstrumented `fork()` and
  `self.clone_caller` / `self.reap`. On thaw, `Engine::Cranelift` resumes frozen frames via
  `ExecState` over live `KernelMemory` and immediately re-enters native Cranelift on both scalar
  and `v128` calls (`Step::TierUp`) plus lazy loop-header OSR (`#3346`).
- **Unified 4 KiB `PageImage`, write-protect dirty pages, and delta chains (`#3314`, `#3337`, `#3338`):**
  `temen-runtime::moment::PageImage` deduplicates 4 KiB pages across `moment.rs`, `debug.rs`, and
  `temen-snapshot`, backed by dirty-page bitsets in `BytecodeMem` and native OS write-protect
  (`WpTracker` / `WpHandle`) in `KernelMemory`. `temen-snapshot` supports bounded-chain incremental
  delta artifacts (`TAG_DELTA_BASE = 12`, `DeltaArchive`, max depth 1024) on top of canonical v61.
- **`temen-snapshot` — the canonical `FORMAT_VERSION = 61` artifact codec:**
  Unified TEMEN wire header (`WIRE.md`, `kind` = snapshot) + 13 strictly ascending TLV tags
  (`TAG_HEADER = 0` .. `TAG_DELTA_BASE = 12`). Artifacts are **untrusted input**: `restore_cut_from_artifact`
  enforces canonical order, module-digest binding, cut-wide multi-dimension `BudgetTree` accounting,
  `FrameSnap` structural & type verification (continuously fuzzed by the structure-aware `FrameSnap`
  fuzzer `#3342`), fail-closed Stage 4 PIC library/program digest matching (`HANDLE_COMPILED_LIBRARY`
  / `HANDLE_LINKED_PROGRAM`, `#3345`), and `validate_durable_cut` before allocating memory or
  spawning carriers. All five runtime drivers (`run_entry` Coop/Parallel, `CoopPump`, `ParallelRun`,
  `RuntimeDebugSession`) share **one** `quiesce_and_capture_with_frames` / `restore_cut_from_artifact`
  path, and `CoopPump`/`ParallelRun` decline un-preemptible browser wasm-JIT tier-up while freeze is
  authorized or active (`#3343`).

### Browser embedding (the bytecode runtime as a wasm guest)  [built]
`temen-runtime` + **`temen-bytecode`** (`Engine::Bytecode`, `#![forbid(unsafe_code)]`, driving
`CoopPump` and parallel Web Workers) compiles **to wasm** so a Temen guest runs **client-side** —
ship one `.wasm`, no native dependency. The payoff is portability/embeddability, **not** added
isolation (inside wasm you are double-sandboxing: the host's wasm sandbox over Temen's own bounds
checks). `browser/` compiles both wasm32 (with `temen-mem::wasm_foreign` encapsulating foreign
`WebAssembly.Memory` window minting/dispatch, `#3211`) and wasm64 targets, hosting `Engine::WasmJit`
for hot compute. Don't confuse this *outbound* direction (the VM compiled *to* wasm) with the
*inbound* `temen-wasm` frontend (wasm bytes → IR, §20) — a guest could even be `temen-wasm`-transpiled
and then run by this interpreter-in-wasm. See `BROWSER.md`.

### Conservative GC support (`gc.roots`)  [RETIRED — `#3170`, Stage 0 of `#3187`]
`gc.roots` (conservative out-of-band control-stack root enumeration) was **retired in `#3170`**
(removing the stack-scanner ASan debt `#3142` and the `wasm-JIT` veto). Temen implements **no GC
and no object model**; guest collectors use explicit shadow-stack / in-window root lists over
ordinary linear memory and existing concurrency primitives. See `GC.md` for historical context.

---

## 22. Guest-driven JIT (the `Jit` capability)  [SETTLED — built on `temen-runtime`, `#3155`]

**The problem.** Can *guest* code (an interpreter running inside the sandbox) generate Temen IR at
runtime, hand it to the VM to verify and Cranelift-compile, and call into the resulting native code?
This is the "JIT-inside-the-sandbox" problem wasm handles poorly (W^X + immutable modules force a
guest to ship its own interpreter forever, or round-trip to the host for a fresh module). Temen does it
cleanly, because the submit-a-blob boundary already exists and **the verifier is designed to be the
trust hinge for exactly this**. **Built and merged on `temen-runtime` across `Engine::Bytecode` and
`Engine::Cranelift`** (Stage 0 `#3155` / Stage 3b-0: `Jit.invoke` unified into the domain's
dispatch table, `#2680` atomic dispatch records, `TAG_JIT` durability;
`crates/temen/tests/jit_cap.rs`, `jit_incremental.rs`, `jit_reentry.rs`, `jit_compaction.rs`).

**Shape (everything crosses `call.cap`, D55).** The guest builds a serialized IR blob (the binary
`temen-encode` format) in its own window, `call.cap`s a granted **`Jit`** capability with a `(ptr, len)`,
and the host reads the blob, runs `decode_module` → `verify_module` **plus the memory-match
precondition** (below), and — only if all pass — Cranelift-compiles it into a long-lived `JITModule`,
returning a `CompiledCode` handle. Adding the capability needed **no verifier/IR/escape-TCB change** —
an interface signature + a host handler (D45/D46).

**Isolation model — same domain, not a nested guest.** The compiled code joins the *submitter's* domain:
same window, same handle table, same authority (§8 — a module is a unit of code, not an isolation unit).
So the trust boundary is **verification, not isolation**: the blob is exactly as powerful as its
submitter, no more (it cannot reach beyond the window or the granted handles) and no less. For running
*untrusted* code with *less* authority, the right tool is the §13/§14 `Instantiator` (a child VM with its
own window and attenuated handles), not `Jit`. **`Jit` adds speed to a guest; it never adds a protection
domain.**

**Door held open — one inert code-handle kind (CONSOLIDATION §6, deferred).** `Module` and
`JitCode` are both "code as a capability that no op of its own runs, named by another capability's
verbs" (a `Module`'s two ops only describe it: its window and an unbound import, #1908, #2874); the
unit-vs-domain difference is a property of the *verb* (`invoke`/`install` run in the
caller's world; `instantiate` spawns a child), not of the handle — even the §22 preconditions are
verb-time checks. Unifying would delete a cap kind and unlock **compile-then-sandbox** (JIT a
plugin, then instantiate it as a confined child), which today has no bridge. Unlike the landed
consolidations this *adds* an ability, so it waits per INVARIANTS.md 1 — **gate: a named consumer**
for compile-then-sandbox.

### Capability surface (iface 11)

`call.cap 11 <op> …` on a granted `Jit` domain handle (negative-errno `i64` ABI, D42):

| op | signature | meaning |
| --- | --- | --- |
| 0 `compile` | `(ptr, len) -> code \| -errno` | borrow blob, decode+verify+precondition gate, compile into the domain, mint a `CompiledCode` handle. Fail-closed. |
| 1 `invoke` | `(code, args…) -> results` | run the unit's entry over the live window (raw i64-slot ABI); a trap is **terminal for the domain** (§5). |
| 2 `release` | `(code) -> 0 \| -errno` | revoke the handle (generation bump). Code/slots not freed (see reclaim). |
| 3 `install` | `(code) -> slot \| -errno` | write the unit into the `call.dyn` table's next reserved slot; returns a funcref index (`-ENOSPC` if full). |
| 4 `uninstall` | `(slot) -> 0 \| -errno` | clear an installed slot (reusable; stale calls trap). |
| 5 `compile_linked` | `(ir, ir_len, symtab, symtab_len) -> code \| -errno` | like `compile`, but the unit may carry **unresolved §7 imports** and data symbols bound by name against the guest-provided symbol table before verify, and a **link unit** may carry globals of its own, placed where the table says — the dynamic-linking entry (below). Fail-closed. |
| 6 `unit_info` | `(ir, ir_len, buf, cap) -> len \| -errno` | what a loader needs to place a link unit's data: the room it needs and its exported globals. Written only if it fits `cap`; the length is returned either way. |

C surface (`frontend/chibicc`, `<temen.h>`): `__vm_jit_compile/compile_linked/unit_info/invoke2/install/uninstall/release`,
the 8th of the fixed chibicc powerbox; the in-guest dynamic-linking loader `vm_dlopen`/`vm_dlsym`/`vm_dlclose`
(`<vm_dl.h>`) sits on top (below). Demos in `crates/temen-run/demos/jit/` (`jit_demo.c` self-JITs a
bytecode interpreter; `jit_threads.c` concurrently compiles from worker threads; `jit_repl.c` is the
auto-compacting REPL driven by `JitSession`; `jit_link.c`/`jit_dlopen.c`/`jit_hotreload.c` link by name).

### The one structural obstacle — the baked function-table mask

Dropping the module at end-of-run is *policy*; the real obstacle to incremental compilation is that the
**function-table mask is baked as a compile-time `iconst` at every `call.dyn` site** (the
Spectre-safe `slot = band(idx, fn_table_mask)` + `type_id` check, invariant I2 — the touchiest
escape-TCB lowering). Add a function that crosses a power-of-two boundary and every already-compiled
site holds the stale mask. Two models design *around* it, not through it:

- **Model A (shipped, the default) — sidestep the mask.** A submitted unit is reached through the host
  `call.cap` thunk, never installed in the shared table, so the mask never moves; incremental
  define/finalize on a live module is a pure Cranelift capability (`cranelift-jit 0.132`). Cross-unit
  hot calls a REPL would pay per-iteration are absorbed by the guest **re-emitting** the callee's IR
  into the new blob (it owns the IR) — a verified *direct* call at native speed, guest policy, invisible
  to the TCB.
- **Model B2 (shipped, `install`) — neutralize the mask by pre-sizing.** Reserve a fixed power-of-two
  table up front (`table_reserve_log2` / `grant_jit_with_table`, identical on both backends), so the mask
  is constant from `t=0`; only *population* is dynamic (empty slots are `PADDING_TYPE_ID` and trap until
  filled). An installed unit *is* a funcref — old code `call.dyn`s it at native speed, with no
  boundary crossing. (B1, a *growable* table that moves base+mask, is rejected — it would edit the
  Spectre-safe dispatch for nothing B2 lacks.)

All four cross-call directions — old→old, old→new (`install`), new→old, new→new — are covered and
differentially pinned. The reference interpreter matches the JIT's code-pointer dispatch with
**module-aware frames** (`Frame.module`: 0 = the program, ≥1 = an installed unit) dispatching through a
shared, live `DomainTable`.

**Type identity = an append-only intern, not a linking subsystem.** Cross-unit `call.dyn` is sound
because a single `CompiledModule` owns the domain's entire id space: the map `FuncType → type_id` is an
**injection, append-only (an id never remaps), and total over participants** (every signature is interned
before code referencing it is lowered). Given that, id-equality coincides *exactly* with the interpreter's
structural equality. The registry is consulted only inside a synchronous `call.cap` and is **never read at
runtime** — a ~10-line auditable function, zero runtime-readable state. Interning is *cleaner* than a
frozen parent-anchored universe: a later `install` can satisfy a site whose signature arrived in a later
unit, matching structural semantics by construction.

### Security argument

The escape contract (§2a) `Verified ∧ Correct(JIT) ∧ Correct(runtime) ⟹ escape-free` extends to
guest-submitted code: it passes the *same* `decode`+`verify` gate before a single instruction reaches
Cranelift, so a malicious/garbage blob is rejected fail-closed. **The one new authority-TCB precondition
that keeps "no escape-TCB change" true:** trap-confinement (I1) bounds accesses to `[0, reserved)` for the
*declared* memory; a blob declaring a *larger* memory, compiled against its own size, would get the JIT to
bound against a larger region — an escape, without touching the confinement lowering. The fix lives in the
authority-TCB `Jit` handler: **reject any submitted module whose declared memory ≠ the parent window**
(the host then compiles the blob with the parent's base/reserved, so I1 confines it exactly as the main
module). A **link unit**'s declaration is only what it needs, as the static linker reads it when it
merges units into one window (`temen_ir::link`), so it must *fit* the parent window and then takes it
(`temen_ir::load_unit`, before verify): the compiled code is bounded by the parent window all the same.
A runnable module still carries **no data**: its data offsets are fixed window addresses, which a unit
joining a running window would write over. A link unit's data is **placed by the guest** (#2167,
INVARIANTS 16): the guest names a room in its own window in the symbol table, the host relocates the
unit to it by the static linker's own per-unit step (one relocation path, INVARIANTS 15) and writes the
unit's initial image there through the window's checked accessor — the same check every capability
buffer passes — so the bytes land only where the guest could already write, after every other check has
passed (`-EFAULT`, nothing installed, if the room is not writable). That confers no authority. What only
a whole-program link can lay out is refused: thread-locals, function indices in data, `data.top`. A per-domain **compile
quota** (`-ENOMEM`) bounds a looping guest. Net: **Model A adds no escape-TCB surface (authority-TCB
only); B2 leaves the indirect-call lowering byte-identical and only adds dynamic table population** on
top of the intern.

**Concurrency in a submitted unit (renegotiated 2026-07-30).** The original MVP also rejected *all* §12
ops in a submitted unit ("a JIT'd blob stays single-threaded"). That is now split: a submitted unit may
host **fibers** (`cont.new`/`cont.resume`/`suspend`) — they switch stacks *within* the domain on the
caller's thread, so a unit that runs its own scheduler to completion never parks across the synchronous
`call.cap` it runs inside — while **threads** (`thread.spawn`/`join`) and the **futex** (`wait`/`notify`)
stay rejected (a spawned vCPU would outlive the `call.cap` and collide with the serialized `Mutex<Host>`
path). Fibers add **no escape-TCB surface**: the runtime is the same domain-shared fiber table the parent
already uses, reached through the existing `invoke_extra` seam; the fault confinement (I1), the memory-match
precondition, and the data-segment rejection are unchanged. Mechanics: the parent stands up its fiber
runtime even when it uses no fibers itself (`grant_jit_fibers` → `CompiledModule::enable_fiber_hosting`,
which builds the table/runtime/`cont.*` thunk env post-compile so a submitted unit's `cont.*` resolve
`CURRENT_RT`); the shared `jit_blob_validator` admits `cont.*` and rejects only threads/futex on both
backends; a unit names a fiber entry by table slot (`cont.new <slot>`, new→old like `call.dyn`), and
the reference interpreter resolves it through the module-0 dispatch table in lockstep with the JIT's shared
`fn_table`. Pinned by `jit_cap::submitted_unit_hosts_a_fiber_agrees` (differential) +
`submitted_unit_threads_compile_split_by_tier`. On the **wasm-JIT tier** the same fiber allowance holds
by a different mechanism — fibers stay on the interpreter and the emitted region tiers up around them
(§14 "wasm-JIT tier coverage").

**Threads in a submitted unit (renegotiated 2026-08-04, owner-directed — CONSOLIDATION.md §11).** The
compile-time threads/futex veto above is lifted: the hazard it guarded — a spawned vCPU outliving the
synchronous `call.cap` — is *invoke*-shaped, and is enforced where it is real: `invoke` of a unit that
spawns/parks still fails at runtime (the nested run is seam-free — anything but a plain return is an
inert `CapFault`). The supported path is **`install` + `call.dyn`**: installed code executes in
the calling vCPU's own frames, where `thread.spawn` is an ordinary **module-aware** spawn — the func
index resolves in the spawning frame's module and the spawned vCPU's root frame starts there
(every driver constructs the child from `source.get(module)`, as for a confined `Instantiate`). `wait`/`notify`/atomics are window-global and
module-agnostic. Pinned by `bytecode_parallel_jit.rs::installed_unit_spawns_its_own_module`
(cooperative ≡ parallel, 8 dispatches each spawning the unit's own worker) and, on the tree-walker
oracle, by the `jit_cap.rs` native differentials below (its `run_inner` spawn started the child in
module 0 — fixed to the spawning frame's module). All tiers now claim this support:

- **Native Cranelift.** `define_extra` admits a `thread.*`/futex unit once the domain hosts threads
  (`Jit::enable_thread_hosting`, the twin of `enable_fiber_hosting`, driven by a thread-hosting grant
  — `grant_jit_threads` / `Host::set_jit_hosts_threads`); `jit_cap_run` forces the serialized
  locked-`Host` path (a hosted unit's spawned vCPUs are concurrent `call.cap`ers). A unit's
  `thread.spawn N` dispatches its entry through the shared `fn_table`, so the unit's own functions are
  auto-installed there (the `ref_slots` remap now covers `ThreadSpawn`) — else it would launch the
  *parent's* slot `N`. The invoke seam is enforced at dispatch (`jit_native_op` op-1 /
  `jit_invoke_locked` refuse a threaded unit with `CapFault`). Pinned by
  `jit_cap::installed_unit_spawns_its_own_func_native_agrees`,
  `installed_unit_futex_wait_native_agrees`, and `invoked_threaded_unit_capfaults_native_agrees`.
- **wasm tier.** `env.thread_spawn`/`join`/`mem_wait`/`mem_notify` host-bounce imports in the
  nested-caps emit; the JS drivers service them (the PR #587/#590 bounce pattern). Pinned by the
  browser harness's `instthreads` item and `nested_vm.rs::threaded_unit_matches_oracle`.

**The `Instantiator` in a submitted unit (#1578, #2219).** Same split as threads, same reason.
*Installed*, a unit's spawn is an ordinary spawn: it names a `Module` the domain holds, and the child
starts at that module's function 0, as from the program's own frames (a module with an install table
stands up the nursery an installed unit spawns through on Cranelift). `-1` names no module from a
unit's frame either: it once named the spawning frame's program, the unit's own (#1726, #2143), and
went with every other self-spawn (#2219). *Invoked*, the whole
`Instantiator` is unavailable: a child would outlive the synchronous call over code nothing keeps (an
invoked unit is never installed), and its handle would name the transient invoke vCPU's child, which
nobody can join — so every `Instantiator` op `CapFault`s inside a `Jit.invoke` (the tree-walker when
the op runs; the nested bytecode drive by name; the native tier before it trampolines, through the same
`invoke_refuses` gate as threads — coarser by the one case of an op on a path that never runs). Pinned
by `crates/temen/tests/unit_instantiator.rs` (the oracle, the four bytecode drivers and Cranelift; both
routes, and an installed unit's `-1`) and the frontier matrix's code-origin column, which drives both
routes.

**Unit-own funcrefs (2026-07-30; every engine 2026-10-13, #2314).** A unit can also name its **own**
functions — not just a parent (module-0) one. A unit's `ref.func N` used to lower to the bare index `N`,
which resolves against the *parent* `fn_table`; so a unit whose own body is a fiber entry (jacl's scheduler
running an interpreted program as the root job), or a closure over its own function (a jacl REPL line
defining a proc), named module 0's function `N`. Now a submitted unit that names its own functions —
`ref.func`, or a `thread.spawn` entry (`Func::names_own_funcs`, the one test every engine applies) — is
**auto-installed** once: each of its functions fills a padding slot, the first free ones in order, and
`ref.func N` yields `slot[N]`, a real shared slot that resolves to the unit's own function through the
ordinary masked dispatch. Every install and invoke of the unit reuses those slots, and each `install` fills
one more slot with the unit's entry, as the same module. Cranelift auto-installs when it compiles the unit
(`define_extra` lowers `ref.func N` to `iconst(slot[N])`); the interpreters at the unit's first install or
invoke (the bytecode engine lowers its `Op::RefFunc` to the slot as it compiles the unit; the tree-walker
keeps each installed module's slots beside it, and the invoked unit's in `invoked_ref_slots`). So the slots
a guest sees agree whenever nothing is installed between the compile and the first use. Before #2314 only
Cranelift did this for an installed unit — the tree-walker remapped only an invoked unit and the bytecode
engine none — so an installed unit's closure over its own function called the program's. Only Cranelift
needs the slots for a `thread.spawn`: its spawn dispatches through `fn_table` (the `ref_slots` remap covers
`ThreadSpawn` too), while the interpreters spawn in the spawning frame's module. Every engine fills them
anyway, so the slot numbers agree. No escape-TCB change (invariant I2): only *which constant* `ref.func` emits,
plus the existing Model-B2 slot fill. Too few free slots fails closed: Cranelift's compile returns
`-EINVAL`, an interpreter's install `-ENOSPC`, and its invoke `CapFault`s. The install occupancy
(DURABILITY.md §12.5) records only the entry's slot, so a run that re-applies it fills the unit's
functions again into the first free slots — where they were only if nothing was installed before the unit.
Pinned by `unit_own_funcrefs.rs` (the oracle, the four bytecode drivers and Cranelift: installed,
escaping, repeated, invoked, spawning and full-table cases), `jit_cap::submitted_unit_fibers_over_its_own_func_agrees`,
`installed_unit_spawns_its_own_func_native_agrees` and
`durable_guest_jit::durable_jit_install_own_funcref_survives_freeze_thaw`.

**Powerbox hosts fibers (2026-07-30).** The CLI powerbox (`grant_powerbox_prefix`) is the maximal grant,
so its `Jit` cap now opts into fiber hosting (`set_jit_hosts_fibers(true)`), and `powerbox_compile_run`
calls `enable_fiber_hosting` on the top-level module after compile (idempotent when the top-level already
uses `cont.*`). A submitted unit can therefore run its own cooperative scheduler *even when the top-level
program uses no fibers of its own* — the concrete consumer is jacl's in-guest `[interpret …]` of concurrent
source (spawn/await): the bridge codegens a scheduler-entry unit (arity-2, body run on a `cont.*` root fiber)
whose funcref is a unit-own install (above), and the powerbox stands up the fiber runtime it resolves against.
Threads/futex in the unit stay rejected; the grant only adds in-domain stack switches, no escape-TCB surface.

### Code reclaim — whole-module compaction

`cranelift-jit`'s `JITModule` has **no per-function free**: every incremental `define_extra` consumes the
256 MiB code arena and nothing is returned, so a long REPL that JITs each prompt would leak code until
`-ENOMEM`. `uninstall` frees a *table slot* but not the *code* behind a stale definition. The reclaim is
therefore **whole-module recompaction**: at a quiescent point, rebuild the *live* unit set into a fresh
`CompiledModule` and drop the old one — RAII frees its entire arena. This is amortized-periodic
O(live-set) recompile, stated honestly, not "incremental forever". The primitives add **no escape-TCB
codegen** (compaction only replays `compile`/`define_extra`/`install` into a fresh module): `install_at`
reinstalls a unit at its *exact* old slot (so a held funcref keeps resolving across the swap, including
around `uninstall` gaps); `extra_byte_count()` is the **byte-accurate** occupancy a watermark watches
(it restarts near zero in the fresh module — the visible reclaim); `is_running()` is the quiescence guard
(the guest is suspended *inside* the module during a `call.cap`, so it can never self-trigger compaction).
The embedder driver `recompact_jit` enumerates live units — installed (`installed_slots`) **or** held
through a live handle (`Host::jit_live_units`) — re-defines each, remaps the `Host` unit→native record
(handles name `(domain, unit)`, not a code address, so they keep working), and reproduces occupied slots.
**`JitSession`** is the auto-compacting REPL driver: it owns the long-lived module + a carried window,
re-enters the entry once per prompt (prior prompt's low bytes seed the next so guest state persists), and
auto-compacts once `extra_byte_count()` crosses a byte watermark — at the quiescent point *after* a prompt.
A 30-prompt session that JITs+invokes+releases a fresh unit every prompt is byte-identical with/without
compaction while occupancy stays bounded (`jit_compaction.rs`, and the C-level `jit_repl.c`).

### Concurrency — threaded install + threaded compile, full platform parity

A guest may be multi-threaded while its JIT'd units stay single-threaded. **Threaded `install`** works on
both backends with no aarch64 gap: the interp shares an atomic `DomainTable` (each slot a packed `u64` —
one `Acquire` load to dispatch, one `Release` store to install, no lock), the JIT swaps a slot's immutable
`FnRecord` with one release store, and a dispatch reads the slot once and the record through it, so a
racy reader calls the old function or the new one, each under its own type check (#2680). Install
*visibility* rides the **guest's own** acquire/release on its ready flag, so a worker observes a completed
install even on weakly-ordered targets — no dispatch-side acquire needed: the record's reads depend on the
slot's address, which orders them after its initialization on every target. **Threaded `compile`**
works via `temen_run::cap_thunk_locked`, which serializes `call.cap` through a per-domain `Mutex<Host>` so
concurrent `Jit.compile`s are sound (`define_extra`'s `&mut` is exclusive) **while execution stays fully
parallel** — the W^X spike proved `ArenaMemoryProvider::finalize` only re-protects *non-finalized*
segments (executing code, always on a finalized segment, is never touched → no stop-the-world), and i-cache
coherence is cranelift's `clear_cache` + `pipeline_flush_mt`; cranelift *appends* to fresh addresses, so no
cross-modifying-code `isb` is needed. The re-entrant "a running unit compiles more" case is handled by
releasing the lock around `Jit.invoke`. The locked thunk engages **only for concurrent modules**
(`Func::uses_concurrency`); single-threaded runs keep the unlocked fast path at zero lock cost, and the
guest `call.cap 11` iface is unchanged. `JitSession` owns the boxed `Mutex<Host>` and re-bakes the locked
thunk on every recompaction, so a multi-threaded guest auto-compacts soundly between prompts. Pinned by
`jit_cap::threaded_{install,compile}_*` + `cross_thread_execute_fresh_code_agrees` + the
`threaded_session_compacts_transparently` capstone, on every `fiber_rt` target incl. aarch64 macOS.

**Deferred (gated on a measured need):** a coarse-lock→sharded-module optimization if parallel-compile
*throughput* is ever shown to matter — a pure internal swap, since the guest iface is unchanged.

### In-window dynamic linking (`vm_dlopen`)  [SETTLED — built, differentially tested]

Loading separately-authored/compiled code units and resolving cross-unit references **by name** —
the foundation for plugins, dynamic class loading in GC'd-language runtimes, a stateful REPL, and
shared runtime libraries. (Absorbed from the former `DYNLINK.md` when the track completed.)

**The model — linking is a source-to-source rewrite, above the TCB.** A unit carries *named
placeholders* (`call.import "f"` with a self-describing op signature, the §7 import generalized from
capabilities to any symbol). The loader resolves each name against a **symbol table** and rewrites the
placeholder into a concrete instruction; by the time the verifier and both backends see the module it
is an ordinary **closed** module — indistinguishable from any frontend's output, and **re-verified**
like it. There is no runtime "linker" and no new IR execution semantics; a mis-link (wrong signature,
missing symbol) is caught by re-verification, never trusted. Two flavors, both built:

- **Static** (`temen_ir::link`, like `ld`) — merge separate units into **one module** before
  compilation: function symbols → a **direct `call`**, data symbols → **constant addresses** in one
  shared, 16-byte-aligned data window. `LinkUnit { module, exports, data_exports, relocations }`;
  per-unit data is relocated by the unit's data base, `FuncIdx` sites are reindexed by its function
  base, and a `DataReloc`/`RelocKind` patches an address constant by *adding* a base to its addend (so
  `&g + 4` works) — no new IR instruction, just a constant edit. Duplicate / cross-namespace symbol
  collisions, bad exports, and unresolved/non-const relocations all fail closed.
- **Dynamic** (`Resolved::Slot` + `compile_linked`, like `dlopen`) — a **separately-compiled** unit
  reaches a function it does not share an index space with through the **shared `call.dyn` table**
  at a runtime-assigned slot. Both directions work: plugin→host and old/loaded→newly-installed.

**The lowering primitive** is `temen_ir::resolve_imports_with`: each `CallSym` (the v8 symbolic-call
spelling; a bound `call.sym` also executes directly as flat import dispatch) rewrites **1:1** (no
value renumbering) to `Cap(ResolvedCap)`→`call.cap` (the §7 case), `Func(FuncIdx)`→a direct `call`
(static), or `Slot(u32)`→`call.dyn <slot>` (dynamic; the symbol's handle operand must be a
`ConstI32` placeholder, patched to the slot and reused as the index). Unresolved/ill-typed → fail-closed.

**Serializable imports (codec v2).** So a unit can be shipped as a `.so` with *undefined references*,
the binary form (`temen-encode`) now round-trips the §7 **import section** (name + op signature) and the
`call.import` opcode. v1 was always import-free (imports resolved before encoding); decode stays
untrusted-input TCB and re-verification still gates everything.

**Host-assisted resolve (op 5, every engine).** The design question — does the rewrite run guest-side
or host-side — is **settled host-assisted**: `compile_linked` takes a guest-provided **symbol-table
buffer** and links *before* verify (`temen_interp::jit_blob_validator`: decode → `temen_ir::load_unit`, which
binds the imports with `resolve_imports_with` and places a link unit's data → verify → the §22
precondition gate). Simpler than a guest-side rewriter (none to load/trust) and equally safe. The symbol
table is a small LEB128 wire form (`temen_encode::{encode,decode}_symbol_table`: `count`, then per entry
`name` + `kind` — `0`=`Slot(uleb)`, `1`=`Cap(uleb type_id, uleb op)`, `2`=a data symbol's window address,
`3`=the unit's own data placement, unnamed and at most once); its decoder is fail-closed and fuzzed (a new
untrusted-input surface). The `JitValidator` seam carries the symtab bytes; the closed `compile` op (0) is
just the empty-table case. The gate lives in `temen-interp`, beside the seam, and every engine and embedder
installs that one function — temen-run's grants and the browser alike (#2183); a durable domain's gate is
the same one with the durable transform passed in (`temen_interp::jit_validate`). The validator hands back
the unit's data image with its functions, and the host writes it in `Host::jit_compile_linked`, which
every engine's `Jit` dispatch reaches.

**Security argument.** Resolution is rewrite-**then**-verify, so a missing name, a wrong import
signature, or a non-const slot handle fails verification — nothing reaches Cranelift. The symbol
table's *values* are **guest-chosen by design and confer no authority**: a resolved `Slot` lowers to a
`call.dyn`, which is masked + `type_id`-checked at the call exactly like any index the guest
already controls in its own code — binding to a **wrong-typed** slot **traps `IndirectCallType`**, never
a type-confused dispatch; binding to a forged slot is no worse than a forged index the §3c table check
already handles. So host-assisted linking adds **no escape-TCB surface** on top of §22 — it is the
existing intern + dynamic table population, driven by a guest-controlled name map.

**The guest loader (`<vm_dl.h>`).** `vm_dlopen(name, ir, len)` = ask `unit_info` how much room the
unit's data needs and `malloc` it → build the symbol table from the registry (units' slots, data
symbols' addresses, the room) → `compile_linked` (host re-verifies, places and writes the data) →
`install` → record the unit and its exported globals; `vm_dlsym` = the registry lookup (a funcref
**slot**), `vm_dlsym_data` a data symbol's address, `vm_dl_export` publishes a global of the program's own;
`vm_dlclose` = `uninstall` + free the room + drop the unit and its globals. Re-opening a name is
**hot reload**: the new version installs at a *new* slot, with its own room, and the registry repoints,
so units already linked keep their old binding (they baked the old slot and the old globals' addresses)
while new resolves see the new one — each version keeps its own state. **Why this
beats POSIX `dlopen`:** the "shared object" is serialized Temen IR, **re-verified** on load (a malicious
one can't escape — worst case it corrupts its own window, a §1 non-goal); `dlsym` returns an
**unforgeable funcref slot** (§3c-checked), not a raw pointer; and loading is **capability-gated** (you
need the `Jit` handle, and the bytes arrive through the powerbox — no ambient "load any file").

Tests/demos: `dynlink.rs` (IR-level static link, interp==JIT), `dynlink_runtime.rs` (runtime by-name),
`dynlink_resolve.rs` (host-assisted resolve + the `Cap` kind), `dynlink_repl.rs` (the symbol-table REPL
spec), `dynlink_cap.rs` (the `compile_linked` op + type-confusion trap; a link unit's globals, its refusals,
`unit_info` and freeze/thaw — differential), `temen-ir` `load_unit_tests`, `temen-encode`
`symbol_table_tests` (decoder fuzz), `c_frontend.rs::c_guest_dlopen_units_carry_their_own_globals`
(`<vm_dl.h>` over chibicc link units, hot reload included, on the tree-walker, Cranelift and bytecode),
`coop_tierup_driver.rs::coop_link_unit_globals_match_the_oracle` (the wasm-JIT), and the guest-C
`jit_link.c`/`jit_dlopen.c`/`jit_hotreload.c`. **Open follow-ups:** function pointers and thread-locals
in a loaded unit's data, and read-only protection of its constants (refused or unprotected today); and a
GOT/late-binding variant so *old* code can call *not-yet-loaded* code by name without recompiling the
caller.

---

## 23. Scheduling & migratable fibers (D56/D57)  [SETTLED — unified in `temen-kernel` + `temen-runtime`, `#3187` / `#3191`]

How the VM exposes concurrency, why, and how **stackful work-stealing over migratable
fibers** was designed, staged, and verified. (Absorbed from the former `SCHEDULING.md`
when the track completed; the build history lives in the git log.)

> **Single-runtime convergence (2026-12, `#3187` / `#3191`):** the separate legacy per-engine
> concurrency runtimes described in the historical sections below — `temen-jit`'s `os_thread_rt.rs`,
> `child_exec.rs`, `instantiator_rt.rs`, `fiber_rt.rs`, `jit_proc.rs`, `native_scope`, and
> `temen-interp`'s 45k-line tree-walk runtime — are **deleted**. All guest fibers, threads, §14
> child domains, D66 lane caps, and cross-domain parks now execute through **one** kernel
> (`temen-kernel` `Domain`/`Context`/`Carrier`/`WaitIndex`/`BudgetTree` + `temen-runtime`) shared
> across `Engine::Bytecode` and `Engine::Cranelift` in both `RunMode::Cooperative` and
> `RunMode::Parallel`. Historical implementation notes below are retained for design rationale.

### The model: two primitives, nothing more

| Primitive | What it is | Why only the VM can provide it |
|---|---|---|
| **vCPU** (`thread.spawn`/`join`) | one real OS thread, 1:1 (D56) | parallelism across physical cores — not expressible in portable guest code |
| **fiber** (`cont.new`/`resume`/`suspend`) | a *stackful* coroutine that owns a native call stack | switching the native execution stack needs the `temen-fiber` asm stack-switch — the guest's instruction set can't save/restore SP + callee-saved regs and redirect execution mid-function |

Plus the coordination glue that is *also* primitive-minimal: the `wait`/`notify` **futex**
and **C11 atomics** over the shared window. Everything richer — mutexes, channels, M:N
schedulers, work-stealing, async runtimes — is **guest-built** from those (D22/D56:
*primitives, not policy; no scheduler in the VM*). **Scope (D66, below):** that rule is about a
domain's *own* threads. Where a §14 **child domain** runs — which worker, when — is platform
placement, the same kind of decision as its `Attestation.tier`, and the platform schedules child
domains M:N over a bounded worker pool. A guest never observes a sibling domain's placement, so
D22's double-scheduler objection does not arise between domains.

**"Stackless tasks" are NOT a third primitive.** A stackless task is a function rewritten
as a state machine (a struct of locals + a resume fn with a `switch` on a state field —
exactly how Rust `async`/C++ coroutines lower). It needs **zero** VM support: suspend is
`return`, resume is calling it again. The primitive surface stays at two; stackless is a
guest *pattern*. It is also strictly *less expressive* (function-coloring: it can suspend
only at points in its own transformed body, never across an arbitrary or unmodified call
frame) — fibers are the only way to cooperatively suspend **unmodified real code**, and
they underpin the §14 fault-driven yield (suspending at an arbitrary hardware-fault PC is
inherently stackful).

### Migratable fibers (D57) — what the VM owes, and what it doesn't

The instinct is "build a Chase-Lev work-stealing deque." **The VM builds no deque.** The
work-stealing run-queue is guest code (a deque of fiber handles in guest memory). The VM
owes only the two things migration needs that the guest cannot provide itself:

1. a **shared fiber-handle namespace** — any vCPU can *name* any fiber (one slot table per
   domain on both backends; handles are `0, 1, …` domain-wide, identical across backends);
2. the **single-owner arbiter** — when two workers race to `cont.resume` the same handle,
   exactly one wins and the loser gets a clean `FiberFault`.

So the entire VM-side surface is one shared slot table, each slot carrying an **`Ownership`
word** — no deque, no policy, no scheduler.

**The ownership protocol** (`temen-jit/src/fiber_registry.rs`, loom-model-checked): one
`AtomicU64` per slot packing `(generation, state)` with states `OWNED` (fresh, or pinned
fault-suspended) / `RUNNABLE` (voluntarily suspended — the pool) / `RUNNING` (never
claimable) / `FREE` (returned; generation bumped, so a stale handle's claim fails — the ABA
guard for eventual slot recycling). The live resume path claims via `claim()`
(`OWNED|RUNNABLE → RUNNING`, acquire CAS; loom proves exactly-one-winner from both start
states plus published-context visibility); a voluntary suspend publishes via
`suspend_to_pool` (release), a return `finish`es. The acquire/release pair is the
happens-before edge that makes resuming a native stack *another thread* saved sound.

**As built, per backend:**
- **Interpreter** (the oracle): a fiber is pure data (`Vec<Frame>`), so migration is a safe
  hand-off through the run-shared `FiberRegistry` (one mutex'd table per domain; the mutex
  is the arbiter — observably identical to the CAS). Each vCPU's root computation runs
  off-table (this unified the handle namespace with the JIT, closing the recorded §3a
  divergence). Fiber ops are *visible* ops to the deterministic explorer, recording a
  `MemAccess::Fiber` conflict so DPOR explores both orders of racing fiber ops; the
  spin-detection fingerprint covers chain/frames/parked-root rather than the shared table.
- **JIT**: the domain-shared `fiber_rt::SharedFiberTable` (slots are `Arc`'d; the boxed
  fiber stays address-stable across table growth; the finished fiber's stack is unmapped at
  `finish`). The cross-thread resume calls the **unchanged** `temen-fiber` switch — none of
  the three ABIs carries thread-bound state (SysV/AAPCS64 save only callee-saved registers,
  no TLS/x18; MS-x64 swaps the TEB `StackBase`/`StackLimit`/`DeallocationStack` per switch).
  Per-thread state (`CURRENT_RT` for yielder pairing; the §5 guard recovery) is re-read
  after **every** switch-in, never carried across a suspension. Fixed-mmap stacks are fine:
  migration moves the executing thread, not the stack (Go copies stacks only for growth).

**What stays per-thread:** the resume chain (a worker's current native/eval call stack) and
the JIT `yielders` stack — migration only ever moves a *suspended* fiber (on no chain). A
fiber anywhere in a resume chain is `RUNNING`, so a re-entrant resume loses the claim and
faults (this replaced the per-thread `chain` checks on both backends). **Bound (§15):**
`MAX_FIBERS` is per-run/domain (the shared table's slot count) on both backends, and each live fiber
is `FIBER_STACK` of its domain's `mem` (#2112).
**Compatibility:** a guest that never resumes a foreign fiber sees identical behavior;
migration is opt-in by the guest's scheduler choosing where to resume a handle.

**Staged remainders** (recorded here; tracked in HANDOFF): *slot recycling* +
generation-carrying handles must land on both backends together and need the interp
explorer to record a fiber-return DPOR access first (a `Return` that frees a slot conflicts
with `cont.new` once slots recycle — `finish` already maintains the generation under the
hood); *pinned fault-suspended fibers* (`pin`: `RUNNING → OWNED`, excluded from migration
because `sigjmp_buf`/VEH recovery state is thread-affine) is designed and kept in the
protocol but nothing produces such fibers on the `cont.*` surface yet.

### The honest tension with D56, and the verification story

D56 removed a VM-owned M:N executor specifically because it reintroduced the project's
highest-risk unsafe — fiber migration across OS threads — in the runtime TCB. D57
re-accepts **exactly that risk**, but as a *primitive* (single-owner
resume-from-any-thread; the guest owns all stealing policy), resolving D56's policy
objections while accepting its TCB-risk one with eyes open: **no expert review is available
for the asm/signal seam** (a stated project constraint), and the composition (verified
protocol + real asm switch + per-thread signal recovery) cannot be model-checked. Safety
therefore rests on an **empirical net**, every layer of which is built and green:

1. **Randomized-migration differential** — `fiber_fuzz::generated_migration_schedules_agree_on_interp_and_jit`:
   generated programs whose fibers suspend/resume across sequences of spawned vCPUs,
   deterministic by construction; the safe-Rust interpreter is the oracle; cross-executor
   saved-stack resumes are *counted and asserted*, not assumed.
2. **ASan with real fiber-switch annotations** — `temen-fiber` brackets every switch with
   `__sanitizer_start/finish_switch_fiber` behind the `asan` cargo feature (chained
   `temen/asan → temen-jit/asan → temen-fiber/asan`), re-capturing came-from stack bounds at each
   switch-in so even migrated resumes are tracked; the whole fiber suite runs clean under
   `-Zsanitizer=address`. (The feature link-requires the sanitizer runtime by design.)
3. **Runtime single-owner assert** at the resume seam (`FiberSlot::running_on`): a
   double-claim aborts loudly instead of running one native stack on two threads.
4. **Guard-paged stacks** + per-thread detect-and-kill recovery: a wild/torn switch faults
   cleanly on whichever thread runs the fiber.
5. **Concurrent-steal stress** — `jit_threads::concurrent_fiber_steal_stress`: racing
   workers claim saved stacks under contention, every second resume a guaranteed
   cross-thread migration, schedule-invariant sum.

**Honest residual:** fuzzing *detects*, it does not *prove*; a sufficiently rare
cross-thread race could escape the net. Accepted knowingly as the price of the capability.

### The evidence: three guest schedulers (demos)

1. `demos/mn_sched` — **sharded stackful M:N** (thread-per-core, tasks pinned by choice;
   glommio/seastar shape).
2. `demos/work_stealing` — **work-stealing over stackless tasks** (state-machine structs,
   injector + per-worker deques; tokio shape). No VM change needed — the pre-D57 proof.
3. `demos/steal_fibers` — **work-stealing over stackful fibers** (the D57 capstone): idle
   workers steal *suspended fibers* and resume them on their own OS threads; the task
   yields from inside a nested call frame (inexpressible stackless) with live locals
   carried across every migration, so its return-sum is a stack-integrity check. Both
   invariant totals identical on interp and JIT
   (`c_frontend::c_guest_steal_fibers_demo`, `run::demo_steal_fibers_runs`).

All three are *entirely guest code* over the two primitives — the D56/D57 thesis, proven
three ways.

### Child-domain scheduling (D66) — amends D22/D56/D57 in scope  [ADOPTED 2026-09-21, staged]

**The gap D57 left.** D57's answer to "who builds M:N?" is *the guest, over fibers*. A fiber lives in
its vCPU's window (its shadow arena is in-window), so that answer is unavailable for the one shape
that owns a **separate window**: a §14 detached child (PROCESS.md §5). Such a child must be
vCPU-shaped, and on the JIT a vCPU is one OS thread — so a parent with N detached children held N
host threads, bounded only by the OS (#1586, #1587; the §15 ceiling itself was bypassed on every §14
path until #1590). That is INVARIANTS #3 in the direction the owner named: *a parent must not consume
resources beyond what it was given*, and "granted 2 threads" was not a quantity the runtime could even
represent per domain — `max_vcpus` bounded task *count* (parked tasks included), and host parallelism
was `MAX_WORKERS`, global.

**The decision (owner rulings, 2026-09-21).**

1. **Child domains are scheduled by the platform, M:N, migrating** — the interpreter's scheduler
   shape (one run queue; a parked task is data in a waiter map and its worker moves on), ideally the
   interpreter's scheduler itself made generic over the task type (INVARIANTS #15: one scheduler, two
   task kinds). Naive global queue first; per-worker queues with affinity-preferring stealing when the
   benchmark harness shows contention or locality cost — a queue refinement, not a redesign.
2. **Threads within a domain stay 1:1.** `thread.spawn` is the guest's "give me a core" primitive and
   D22's double-scheduler objection is real *for those*. D56 is unchanged for them.
3. **Parallelism is a granted resource, bounded at dispatch.** A domain holds a **lane cap**: how
   many tasks of its subtree may be *running* at once. Checked when a worker picks a task, released
   on park/finish; a task preempted at its quantum keeps its lane (#2237). Distinct from the
   task-count bound (the budget's `spawn`), which stays.
4. **Ceiling with per-child lanes.** A grants B a lane of 2: B's subtree runs ≤ 2 at once; A's own
   tasks may fill any lane A holds. Σ of a parent's granted lanes ≤ its own cap, enforced at grant
   time; a task counts against its own lane and every enclosing one (the nested-`cpu.max` shape).
   6 / 2 / 2 therefore reads: A up to 6; B ≤ 2 of those, contended with A only; C ≤ 2, contended with
   A only; B and C never contend with each other. The parent *can* absorb a child's lane — that is
   the ruling's chosen trade against stranded idle capacity; a hard partition (`split`-style transfer,
   as `mem`/`fuel` do) was considered and declined for now.

**Why this is an amendment in scope, not a reversal.** D56 removed the M:N executor for three
reasons. Its TCB-risk objection was **re-accepted and paid by D57** for exactly the operation this
needs — a native stack resumed on another OS thread under the loom-verified single-owner claim; a
child-domain resume is that switch plus an env swap of `Send` data, and nothing a child *owns* is
thread-affine (the per-thread state is the worker's: the trap shim's TLS and the guard bracket, both
established afresh per resume, as they already are for a migrated fiber). Its policy-lock-in and
double-scheduler objections were about a guest's own threads, which stay 1:1.

**Why migrating rather than thread-affine.** Both need the same switchable stack and the same env
swap per resume; the only difference is whether a parked task may resume on a different worker.
Affine needs per-worker queues *plus* a placement heuristic (without one, a recursive subtree lands
on its ancestor's worker while the others idle), is a third scheduler shape in the tree, cannot share
the interpreter's scheduler, and starves a task pinned behind a long-running sibling until that
sibling's fuel poll. Naive migrating is one queue — strictly less mechanism — and is the shape the
oracle already explores exhaustively (`run_scheduled` / `explore_all`), so every JIT schedule is one
the interpreter can reproduce. The one axis affine wins, cache locality, is what affinity-preferring
stealing exists to recover.

**Rules that make it sound** (each a confinement or host-kill hazard if broken):

| # | rule | why |
|---|---|---|
| R1 | **Every resume is its own guard bracket** over *that child's* fault range (`run_guarded_range(child.fault_range())`); the range is never carried across a park | the range is how a SIGSEGV is classified — in-range ⇒ kill the guest, out-of-range ⇒ host bug, abort. A stale sibling range misclassifies **both ways**: a legitimate guest fault aborts the host; a real host bug is "recovered" and the guest continues on corrupted host state |
| R2 | **The #1466 machine-code rule extends to every task-level TLS accessor** (`#[inline(never)]`), and the C TLS in `trap_capture.c` is pinned against LTO, as are `trap_shim.c`'s guard-chain accessors (non-inlined; #3167) | LLVM hoists the thread-pointer above a stack switch at `opt-level ≥ 1`; a post-switch read is silently served from the *suspending* thread's block |
| R3 | **A dead domain is never resumed**: dispatch checks kill/teardown before switching in; a parent's death sweeps its subtree (the interpreter's `drain_members`, "death is revocation") | a resumed dead child runs with a released powerbox |
| R4 | **Trap attribution is by task identity**, beside the per-fiber handle (`g_current_fiber`) | a fault must name the child, not the worker that happened to run it; the trap-propagation guard reads the named cell |
| R5 | `mem_base` is passed at a task's *first* entry only; the switch carries it thereafter | a wrong base at entry runs the child against another window — a #2 break. The interp↔JIT window-image differential in every nesting test is the net |

**What it structurally replaces on the JIT** (`instantiator_rt.rs` / `os_thread_rt.rs`):
`futex_wait`'s OS condvar park with its re-check loop over four conditions (kill cell, freeze
word, teardown, `peers_live`) becomes a scheduler park whose four conditions are **wake sources**
(kill ⇒ wake all; freeze ⇒ wake all with `dstate = UNWINDING`; teardown ⇒ subtree sweep; deadline ⇒
timer), and `peers_live` becomes the interpreter's `run_deadlocked` predicate. `join` becomes a park on
the child's completion. `Nursery::child_threads` + `join_children` disappear: teardown is "drive the
scheduler until every child task has finished" (the interpreter's `worker_loop`). `Domain::cur_task`,
whose doc reads "the inline vCPU currently executing on the **single** worker", becomes per-worker;
`Domain::trap_capture`, a handoff from a *dying* thread, is published at the trapping task's
park/finish. `run_detached_child_then` — today one synchronous call — becomes a **task struct** owning
its `GuestWindow` (needs `unsafe impl Send`: an mmap reservation has no thread affinity), fiber stack,
`gc_ctx`, result/trap buffers and `teardown` closure; teardown still runs while the window is alive.
Unchanged, checked: the §5 interrupt cell (a baked address polled through a pointer), `Env` (per
domain, set once; a child uses its *parent's* futex table), the `child_code` cache (`Send + Sync`),
`temen-fiber`'s switch and stack arena.

**What it buys, all at once.** Concurrency is conserved (#1586). Pool-starvation deadlock is
impossible by construction — a park never holds a worker — so the only deadlocks left are the guest's
own, which `run_deadlocked` turns into a `ThreadFault` rather than a hang. #1361's freeze harvest
("run the driver until every vCPU finished, then claim `Outcome.mem`") becomes **one** implementation
across all three engines instead of two-plus-a-different-shape, and the detached-spawn gate lift becomes a
single change. #1584 closes by construction: every park is scheduler-owned, so the 4c-bis `dstate`
poke reaches all of them and no child can veto its parent's freeze by parking. And child-domain
scheduling becomes **deterministic under the interpreter's seeded policy** — the win D56 recorded
losing when the executor was removed, recovered for the layer where it does not fight the guest.

**Cost, honestly.**

| piece | size |
|---|---|
| scheduler for JIT child tasks — the interpreter's, generic over task type | large; the #15 route |
| `futex_wait` / `join` → scheduler parks with four wake sources + the deadlock predicate | large |
| the child as a long-lived task struct | medium |
| resume trampoline (fiber-resume entry edge + task identity + lane accounting) | small–medium |
| dead-domain sweep at dispatch | small |
| tests: stale-range misclassification impossible by construction; wrong-`mem_base` injection the differential must catch; the deadlock predicate under loom; the migration fuzz over scheduled children | medium |

The existing empirical net carries over unchanged: the randomized-migration interp↔JIT differential
(`fiber_fuzz`), the single-owner runtime assert at the resume seam, ASan with fiber-switch
annotations, `jit_threads` concurrent-steal stress. Slices and order: **#1600**.

**Landed so far.** *Lanes on the interpreter* (#1600 slice 4, the oracle half): `Budget.lane` as the
fifth budget field (a ceiling `split` bounds by the holder's cap and never draws down; codec v28);
`Host::lane_cap` / `parent_domain` / `granted_lanes` with the one detached-spawn admission every engine
calls (`Host::admit_detached_spawn` — lane reserved and `mem` taken, or neither); a per-vCPU lane
chain; dispatch-time gating on **both** interpreter drivers (`dispatch` and the exploration driver —
`lane_enter`/`lane_leave`, held exactly while on a worker), with lane-blocked tasks swept at teardown
and left out of the deadlock predicate's external-wake list on purpose (a lane of `0` faults rather
than hangs); the reap credit on `join`/`detach`. The bytecode engine and the JIT call the same
admission and return the lane at once — single-spawn parity (a lane wider than the cap refuses) —
until their children become scheduler tasks (slices 2–3), which is when their enforcement and lasting
Σ accounting arrive. Also: the §15 ceiling on every §14 path (#1590) and the OS-thread spawn failure
as a value with the budget un-spent (#1587).

*The child-domain executor on the JIT* (#1600 slices 2 and 5, `temen-jit/src/child_exec.rs`): every
non-durable §14 child — the **detached** children of op 17 (and, until #1867, the **carve** children
of ops 0/5/8/11/13, with the copy-in/`copy_back` below) — is a task — a platform-owned `FiberSlot` (in no guest table, spends no fiber quota)
carrying the child's own window, trap cell and fiber execution context — on a pool of workers spawned
as work waits with none free, never more than the host's driver has (#1991: `Host::workers`, by
default the cores, as the interpreter's pool; a task that wakes one sibling leaves it to its own
worker, which runs it next, and finds a worker only for a second); any worker may resume it
under the same single-owner claim guest fibers use (the D57
migration unsafe, no new one), each resume its own guard bracket over the *task's* fault range (R1),
the per-thread state seeded and reset at both edges of every residency (R2: `CURRENT_RT`, `vcpu.tls`,
the current-task word — all `#[inline(never)]` readers). A futex `wait` inside the child takes the
existing "inside a fiber ⇒ park the fiber" arm unchanged (INVARIANTS #15: no second park mechanism);
**one** wake route reaches the parked tasks (`Domain::wake_child_tasks`), and each task it reaches
re-checks its own predicate in the loop it already has: a vCPU exit, a child's end, the §5 kill path
and teardown re-offer every parked task, a `notify` only those whose futex wait it claimed (#1991:
the rest would re-check and park again, and with many tasks that was most of a busy run's work), and
a worker fires passed deadlines before each task it takes, at a quantum's end and when it wakes
idle: the pool runs no cadence (#2722), and the kill door and a freeze wake it like any other store
that can end a park (#2757). No per-task waker, no second
deadline store, no second
runnable queue: the executor's whole state is a task map, a FIFO and the per-domain lane counts. Every
resume is gated on the task's lane chain with `temen_ir::lanes` — the oracle's arithmetic — held
exactly while on a worker and released the moment it parks, so a child of a cap-1 parent never overlaps
a sibling and a parked one never wedges a runnable one (the two pins, `child_exec_jit.rs`). **The pool
preempts** (#1991), as the interpreter's does at its quantum: every task counts its fuel, metered or
not (an unmetered chain hands it a quantum, 2¹⁶ safepoints, at a time). At each refill the task at
the head of the queue gets a worker: a free one, a new one, or, once the pool is full, this one — the
running task parks as runnable (`ParkOn::Yield`, which takes the whole task from whichever of its
fibers the quantum ended in) and goes to the back of the queue, keeping its lanes as a preempted vCPU
of the interpreter does (#2237). So the pool's cap stays invisible: a task that never parks still
gives way, and nothing waits on it longer than a quantum. Run
teardown poisons a task parked forever (its cell reads `DOMAIN_DONE`; it unwinds through its trailing
guard — the interpreter's sweep, D37) instead of hanging the join. The child enters through a
**limit-taking** variant of its one trampoline (`build_trampoline(.., with_limit)`, one flag not a
second family), so its prologue checks guard the fiber stack. The task stack is the fiber arena's
256 KiB slot (a `StackOverflow` trap, no longer a 2 MiB OS stack).

*Broad lanes* (owner ruling 2026-09-21): a lane bounds **all** concurrency in a subtree, not only its
child domains. The interpreter always read it that way — its `dispatch` gates `thread.spawn` siblings
like any other task — while the JIT gated nothing on that path, so the same program under the same cap
ran four siblings at once on one engine and one at a time on the other. The JIT's 1:1 vCPUs now take a
lane before guest code and give it back after; the *mapping* stays 1:1 (D56 unchanged), what the lane
bounds is how many may be **running** — the thread exists, it queues. The counts live on the `Domain`
because a child-subtree task and a `thread.spawn` vCPU of the parent draw on the same root lane: two
maps would enforce the cap twice and hand out double what was granted. The load-bearing half is that
**every park gives the lane back** (`thread.wait`, `thread.join`, the §14 child join, the fiber-idle
wait), since under a cap of 1 a waiter that kept its lane would prevent the very peer that would
satisfy it from running; each release sits outside the lock that park takes, because blocking for a
lane while holding it would stop the thread that would release it. A vCPU queued for a lane is
deliberately **not** counted in `Domain::parked`: it is runnable, and counting it would let a peer's
infinite wait see quiescence and call a queue a deadlock. A lane of `0` is unsatisfiable rather than
slow, and answers `ThreadFault` on both engines (INVARIANTS #5 — never a hang). Cross-engine pins in
`temen-run/tests/vcpu_lanes_jit.rs`.

*One filing for every child* (slice 5, INVARIANTS #15): `spawn_child_on_thread`, the carve child's
spawn and `spawn_detached_child` — three near-copies of reserve-§15 / spawn-thread /
file-join-slot / release-on-failure — collapsed into one `file_task`, parameterised by what actually
differed: how the window is seeded, whether a `copy_back` wrote it back at finish (the carve child,
gone with #1867), and the lane chain.
`run_child_code`, `run_child_code_then` and `run_detached_child_then` are gone with the OS threads
they drove, and so is `Nursery::child_threads` — run teardown is the executor's quiescence alone.
The hook family carries the parent's `(domain, lane cap)`, read once when the family is built, which
a child's lane chain starts from. What was three
propagation sites for every future scheduling change (invariant 14's burden) is one.

*A child task's own fibers and threads* (#1469): a task carries a fiber runtime of its own — its own
`SharedFiberTable` and call trampoline — so a child's `cont.*` handles number from 0 and never reach
another domain's fibers, as in the oracle's per-domain registry. A task whose child uses
`thread.spawn`/`join` also gets a `Domain` of its own for what the oracle keeps per domain — the handle
table, its vCPUs' window, table and fiber registry, the lane chain — while the futex, the park count,
the lanes and the run-wide live count stay the run's (the child's domain names the run's as its
*hub*): the oracle runs every vCPU of a run under one scheduler, so one live cap, one futex, one
deadlock predicate. Child code is shared across spawns, so the thread thunks find the task's domain
through a thread-local seeded for each residency and on each of its vCPU threads, never a baked
address. A `thread.join` or `cont.resume.block` at a task's root parks the *task* on its one event
park rather than block a worker; from a guest fiber inside the task it still fails closed
(`ThreadFault`). An `Instantiator` join there parks the task through the fiber's resumers instead
(#2322, below), a route these two could take too. A root that returns while its vCPUs run publishes
its outcome at once — the oracle's rule: a child domain ends on a member's trap or with the run, not
at its root's return — and the task *retires*, keeping its window and powerbox until its last vCPU
ends; run teardown poisons a retiring task as it poisons a parked one. A durable task's vCPUs run
under its freeze word (#2010): each reserves a shadow context in the child's window, so a freeze
unwinds each into its own region, as the run's root's vCPUs unwind. Its fiber runtime is armed over
that window too, and its capture flattens its fibers as a run's root's are (#2031). A root that
unwound for a freeze has no outcome to publish, so its task retires without one, and the capture is
taken once its last vCPU has unwound too (DURABILITY.md §4). Pins:
`temen-run/tests/jit_child_fibers.rs`, `jit_child_threads.rs`, and the Forth `sandbox` on all three
tiers (`forth_sandbox.rs`).

*A detached child that spawns* (#1956, #2010): a detached child whose code names the
`Instantiator`, or can install a unit that would, compiles against a `Nursery` of its own, so it
spawns and joins children of its own as a run does. That nursery is the run's with the domain swapped.
The child's powerbox is the host its `Instantiator` resolves against and the parent its hooks charge,
through the family the embedder's `GrantChildHooks::as_parent` builds over it (a child powerbox is
always the shared form). The executor, the futex domain and the kill cell stay the run's. A
grandchild's task is gated on every lane up to the root's, as the oracle gates a vCPU on its whole
chain. The child joins from a task, so its `join` parks the task, as `thread.join` does
there; a vCPU blocked in `join` gives back its own domain's lanes, not the run's. A join from a guest
fiber parks the task too (#2322). A join blocks its whole vCPU on every engine — the oracle parks the
vCPU, the bytecode drivers the task — and counts it blocked for the deadlock verdict, so the fiber's
event park is not reported to its resumer as `FIBER_PARKED`: each resumer's `cont.resume` parks its
own context with it in turn, up to the task's platform slot, and switches back in when the task is
resumed. No resumer runs on, and the task holds no lane while it waits. *(2026-12-04, `#3191` Stage 3b-7 owner decision: on the new
unified `temen-runtime` kernel, `thread.join` and `Instantiator.join` inside a `GuestFiber` instead
park the **fiber** (`FIBER_PARKED (3)`) via `WaitIndex`, matching `atomic.wait` and every other
blocking `call.cap`, so M:N guest schedulers and single-vCPU hosts never starve or deadlock sibling
fibers while waiting on a thread/child; callers with no other work idle cleanly via
`cont.resume.block`. The blocking-vCPU behavior above retires with `temen-interp` in Cut B.)* An
outcome already in is returned at once, from any stack. *(2026-12-06, `#3240` owner ruling:
strict structured lifetimes — a domain's end (return, `exit`, trap, or `kill`) recursively tears
down every §14 child it owns, joinable or `detach`ed, before releasing its D66 lane and waking
its parent's `join`; grandchildren do not outlive their parent by default. Explicit parent
adoption is deferred to `#3241`.)* A durable child's children are durable, and a freeze
reaches them through its child list (DURABILITY.md §4). A carve spawn is refused
from any domain (`CapFault`, #1867). Pins:
`temen-run/tests/detached_child_jit.rs`, `child_exec_jit.rs` (the chain),
`temen/tests/instantiate_record.rs` on every backend, `temen/tests/fiber_join_child.rs` (a fiber's
join, on every engine), and `temen/tests/durable_detached_jit.rs` (durable).

## 24. Security & correctness audit — record  [CLOSED — all findings fixed]

Audit date **2026-06-10** (register formerly `AUDIT.md`; deleted when every finding
closed). Scope: the escape-TCB (verifier, masking unit, memory substrate, decoder) and the
unsafe-heavy backends (JIT lowering + mask elision + cap ABI, the §14 nesting runtime, the
fiber/thread runtime + the §5 kill-path). Method: four parallel deep-dive reviews + a
direct review of the capability/authority model.

**Verdict: the escape-TCB is sound.** No memory-safety escape, no unsound optimization
(mask elision is provably upper-bound-sound), no arbitrary-code path. All findings
clustered in **availability (host-survivability)** and on-paper-UB/robustness hardening,
not confinement — and all eight are fixed:

| # | Sev | Finding (all ✅ fixed) |
|---|-----|------|
| 1 | MED–HIGH | guest could abort the host by exhausting the 256-slot handle table (`grant` panicked across the `extern "C"` thunk) → fallible `try_grant`, guest-minting sites return `-EMFILE`; pinned by `address_space::minting_past_table_capacity_returns_emfile_not_panic` |
| 2 | MED (on-paper UB) | racy non-atomic Rust writes to the shared `trap_out` cell → `AtomicI64` + `store_trap`/`load_trap` (Relaxed); JIT code keeps its aligned hardware-atomic store |
| 3 | MED (defensive) | JIT nesting validated child size vs clamped size could diverge → one clamped value for both |
| 4 | LOW | call.cap result buffer partially uninitialized on host arity mismatch → zero-filled |
| 5 | LOW | `Mapped` atomic width dispatch treated any non-4 width as 8 → `debug_assert!(width == 4 \|\| 8)` |
| 6 | LOW | `Paged::read_into` debug-overflow on huge `off` → early out-of-range guard (inert, per the `Region` contract) |
| 7 | LOW | decoder `Vec::with_capacity(ndata)` ~40× allocation amplification → incremental growth |
| 8 | LOW | futex `HashMap` entries never pruned → removed at `waiters == 0` |

**Checked and found sound (no action):** the verifier (fail-closed, `forbid(unsafe_code)`,
every bound checked); `temen-mask` `confine` (in-window for all inputs incl. `u64::MAX`;
`Window::sub` — since deleted, #1867 — can't wrap past its sub-range); the `temen-mem` unsafe
contracts; JIT mask elision (`ub_of`/`in_window` upper-bound-sound, saturating, width-accounted); the call.cap
ABI (buffers sized from the compile-time verified sig); trap propagation (re-checked after
every call/thunk); `call.dyn` (Spectre-safe masked dispatch + type-id check); the
`temen-fiber` switches (register/alignment-complete on all three ABIs; body panic → abort);
the decoder (every count bounded, LEB128 overflow-guarded); the §5 kill-path (epoch-cell
lifetime via `join_all`; parked vCPUs re-check); capability forgery resistance (generation
+ type_id checked under a Spectre-safe masked index; `create_region` capped).

## Prior art / touchstones

- **eBPF** — verified bytecode in a hostile host; helper calls as the only
  escape. Our philosophy, generalized beyond its deliberate restrictions.
- **Cranelift CLIF** — the block-parameter SSA target shape (§3).
- **NaCl / PNaCl** — LLVM-bitcode-as-portable-sandbox-target; closest prior
  attempt at "SSA as a sandbox target."
- **CHERI / Morello** — hardware capabilities for spatial safety (§10).
- **WebAssembly + proposals** — capability imports, the guard-page trick,
  memory64, typed continuations, the component model (interface types).
- **Chrome site isolation; Swivel / "Spectre is here to stay"** — the basis for
  the §2 accepted compromise (process boundary for distrust).
- **Firecracker / KVM microVMs** — near-native nested isolation; the EPT/NPT
  "cheap steady state, cost on exits" cost model we mirror in §14.
- **Capsicum / CloudABI** — direct ancestor of the §7 `Directory`/`Connector`
  capability shapes (openat-from-preopens, no ambient authority).
- **seL4 / capability microkernels** — candidate isolation substrate (§16); the
  formally-verified TCB bar our verifier+JIT is measured against.
- **Singularity (MSIL SIPs) / KeyKOS–EROS–Coyotos** — "language safety *is*
  isolation," and pure capability OSes.
- **vDSO / io_uring; L4 fast IPC; gVisor** — the crossing-cost playbook in §9
  (gVisor as the cautionary slow-path opposite).

---

## 18. Build plan & MVP estimate  [PLANNING]

**Implementation context:** Claude Code implements; a non-expert guides. No deep
JIT/systems expertise on the team. **Host (escape-TCB: verifier, runtime, JIT glue)
= Rust** (Cranelift-native; best-in-class fuzzing via `cargo-fuzz` + `arbitrary`;
memory-safe TCB; compiler-as-safety-net for the agent — D49). **Frontend = a
chibicc-style C compiler in C** (untrusted-for-escape per §2a, so its language
carries no sandbox-safety cost) emitting our IR. Codegen lowers to **Cranelift**
(don't write our own backend). Compile-time tax accepted, mitigated by `cargo check`
+ cached Cranelift builds.

**Why a single speed multiplier misleads.** Agent speedup here is wildly
non-uniform. *Fast* (volume / known patterns): chibicc frontend, IR + encoding,
interpreter, Cranelift glue, capability plumbing, tests. *Slow & risky* (novel,
correctness-critical, systems-fiddly, debug-heavy): verifier soundness,
masking/window/mmap/guard-page/signal plumbing, atomics/concurrency, and deep-bug
debugging. The slow part dominates schedule + risk — and is exactly where the
team has **no expert safety net**.

**Phases (wide error bars):**
- **Phase 1 — Core loop** — IR + encoding + verifier + interpreter; run
  hand-written IR. *~2–6 weeks.*
- **Phase 2 — Compilability proof** — chibicc→IR frontend; real C runs on the
  interpreter. The "it works" milestone; mostly agent-fast. *~1–3 months total.*
- **Phase 3 — Solid MVP** — Cranelift JIT + windowed memory model (masking, mmap,
  guard pages) + capability runtime; real C running fast in a confined window.
  *~6–15 months, median ~9–12, fat tail.* This is where the systems plumbing and
  deep debugging concentrate.
- **Phase 3.5 — Cross-platform parity** — port the runtime to **Windows** and lock
  parity across **Linux / Windows / macOS** from here on. The escape-critical core
  is already portable (confinement is pure arithmetic), so only the non-TCB
  **Platform Abstraction Layer** differs (§16/D51): VA management
  (`VirtualAlloc`/`VirtualProtect`), the detect-and-kill safety net (Windows
  **VEH/SEH**; macOS **Mach exceptions**, which can intercept ahead of BSD
  signals), and later the futex layer (`WaitOnAddress`, once §12 concurrency
  lands). **Phase 3.5 is now done:** the JIT once `compile_error!`d off unix with
  Linux-only CI; today it runs on Linux, macOS, and Windows (Windows VEH/SEH was the
  real work) under a **three-OS gating CI matrix** that keeps every *later* phase green
  on all three. Tier-1 MPK stays Linux-only and degrades to tier 0/3 elsewhere —
  parity is of the *portable* tiers, stated honestly. *~1–2 months, gated on a
  solid Phase-3 MVP.*
- **Phase 4 — Deferred (post-MVP), developed against the parity matrix** — full
  concurrency, nesting, shared memory, isolation tiers, Spectre hardening,
  split-host supervisor, monitoring, GPU, revocation. *(**§17 SIMD has landed**:
  fixed-128 `v128` (D58) end-to-end across IR/text/encode/verify/interp/JIT/wasm with
  native Cranelift SSE2/NEON codegen; the only escape-TCB delta is the 16-byte masked
  load/store on `temen-mask`'s width-parametric guard; v128 ops ride the 4000-seed
  interp↔JIT differential, a real clang `-msimd128` saxpy transpiles to verified SIMD
  IR, and the `bench` SIMD kernel is at ~1.0× Wasmtime (compute parity). Wider
  widths `v256`/`v512` deferred (D58). **Concurrency
  primitives have landed early**: fibers `cont.*`, 1:1 `thread.spawn`/`join`, the
  `wait`/`notify` futex + C11 atomics, in IR/interp/JIT across the parity matrix
  (interp everywhere; JIT on x86-64 unix, aarch64 unix, x86-64 Windows) — **no VM
  scheduler**, M:N is guest-built (D56/§12). **§14 nesting** has also landed on both
  backends (detached windows, the attenuable `AddressSpace`, the `Instantiator` incl.
  recursion + co-fibers + fault-driven yield, separate-module "plugin" children, and
  cross-domain `SharedRegion` `create`/`grant`), as has the **§5 fuel/epoch kill-path**
  (the lowering polls a host-owned interrupt cell, so a watchdog stops a runaway guest
  with `OutOfFuel` — across the root vCPU, sibling vCPUs incl. parked ones, and nested
  children; the interpreter has its per-step fuel counter). Still deferred here: guest
  M:N runtimes as worked examples, the async submit/complete ring (§9/§12), fiber/vCPU
  quota *metering* (the kill path exists; quotas don't), and honoring *weak* memory
  orderings.)*

**The hard ceiling (call it out, don't bury it):** in this configuration
**"appears to work" is reachable; "is actually secure" is not.** The verifier +
masking layer are the entire escape-prevention claim, and a non-expert + a
fluent-but-not-sound agent cannot certify the TCB is trustworthy. Closing that gap
is a **separate post-MVP workstream** needing capability the team lacks: expert
review, serious fuzzing/differential-testing infra, eventually an audit. Treat it
as open-ended, not a byproduct of the build.

**De-risking moves that fit this setup:**
- **Oracle-backed differential + single-path runtime verification:** stateless `OpOracle`
  (`temen-interp`, ~2.8k lines, `#![forbid(unsafe_code)]`) together with `temen-spec` is the
  pure-IR reference; differential-test the Cranelift JIT (`jit_diff`), bytecode interpreter
  (`bytecode_diff`, bit-exact), and wasm-JIT (`temen-wasm-jit/tests/differential.rs`) against it
  on a large random corpus — catches codegen/compile bugs without expert eyes (§3 parity
  invariant). Runtime protocols live on **one** path in `temen-kernel` + `temen-runtime` and are
  verified by Loom (`temen-kernel/src/loom_tests.rs`), deterministic cooperative replay, and
  cross-engine `runtime_diff` tests (INVARIANTS #9/#15).
- **Fuzz the verifier from day one** (invariant: verified ⇒ cannot escape) — the
  one security validation that doesn't need a continuous expert in the loop.
- **Fuzz the trap-confinement lowering as its own unit** (D38) — it is the part
  the verifier does *not* cover and the true escape hinge. Invariant: *every
  generated memory access is dominated by a bounds check of the final effective address
  into `[0, reserved)` (trapping out-of-window), or proven bounded behind a guard.*
  Differential-test confined addresses against the interpreter's checked addresses;
  add a self-test that asserts no access instruction reaches a raw, unbounded address.
- **Lean on Cranelift** (removes the hardest codegen risk) — and note it *is* the
  security story: sharing Wasmtime's backend is how we are simultaneously
  "as secure as wasm" and "compute-parity with wasm" (§1a, D36).
- **The design doc itself** substitutes for the missing systems-architecture
  experience — keep the agent anchored to it.
- Most-likely tar pits → memory-model/confinement plumbing and anything
  concurrent; worth buying a few hours of expert review there even without a hire.

**Pre-MVP specification checklist** (design → spec transition):
- ✅ Instruction set, trap/UB semantics, FP/endianness, verifier rules, entry &
  instantiation contract — **§3b**.
- ✅ **C ABI (Phase 2 blocker):** two-stack split, address-taken/SSA local split,
  LP64 type mapping, struct layout, by-pointer aggregates, varargs, data segments,
  const RO data, `malloc`/`free` over `map`, Phase-2 C subset — **§3d**. Remaining:
  toolchain/linking (MVP = whole-program single module) is trivial under §3d.
- ✅ **Concrete window params (Phase 3):** resolved — a *large* reserved window
  (`2^37`) with guest-controlled growth + kernel demand paging, host-page default
  (page size queried at runtime, not pinned), final-effective-address masking,
  guard-page detect-and-kill, and real `map`/`unmap`/`protect`/`page_size` — **§4 / §3e**.
- ✅ **Minimal MVP capability set:** `Stream` (stdio), `Exit`, `Clock`, `Memory`
  (`map`/`unmap`/`protect`); negative-errno model; powerbox + args-buffer — **§3e**.
- ✅ **TCB / threat-model writeup:** the honest conjunction contract, escape-TCB vs
  authority-TCB, the I1–I5 invariants × owner × validation table, scope (DoS a
  non-goal), microarch posture, handler hygiene — **§2a**.



| # | Decision | Status | Why |
|---|----------|--------|-----|
| D1 | Block-local typed SSA, no phi, explicit block params — **amended 2026-10-24 (#2454, owner):** a block may also capture a value of a block that dominates it, certified by a producer-supplied parent per block | Settled | Linear verifier, no dominator computation (it checks the certificate); a value no longer rides every block between its definition and its use; great producer/consumer target |
| D2 | Native irreducible control flow | Settled | No relooper; direct LLVM target |
| D3 | Reserved VA window + host MMU for virtual memory | Settled | Real paging, zero software translation, bounded → escape-proof |
| D4 | ~~Mask (not branch) for confinement~~ **Superseded by trap-confinement (D38): bounds-check for the architectural trap + `& (reserved−1)` clamp on the access address for Spectre-v1** | Superseded | Wrap-confinement's silent aliasing was bad UX and diverged from wasm semantics; the clamp keeps the mask's Spectre-v1 robustness (a data dependency on the speculative path) while the check gives a clean `MemoryFault` at the offending access. Measured: clamp ≈ old-mask perf; the check-only variant's memory-bound win (edn −9%/picojpeg −8%) is spent on hardening — see §4 |
| D5 | Control stack out of guest memory | Settled | Control-flow integrity; no ROP into host |
| D6 | Tail calls, multi-return, stack switching | Settled | Broad language coverage |
| D7 | Domain = unit; threads/shared-mem intra-domain; distrust cross-domain | Settled | Matches OS reality; pairs with Spectre scheduling |
| D8 | Tiers 0/1 (cooperating) + 3 (distrust); in-process is defense-in-depth | Settled | Accepted Spectre compromise |
| D9 | No ambient authority; capability-oriented descriptor surface (ops keyed to held handles) | Settled | Security core; cheap; kills confused deputies; makes egress analysis tractable |
| D10 | CHERI provenance | **Open** | Interested; deployment + cost concerns; MTE alternative |
| D11 | Calling convention = scalars + buffers(own/borrow) + handles | Settled | Syscall-shaped; tiny TCB; closes data-lifetime question |
| D12 | Structured data = pure bytes; no platform IDL/canonical ABI | Settled | Component-model complexity not needed (host reads guest mem; shared address space); marshalling cost scales with distrust |
| D13 | File = `Directory`/`openAt` (no `..`); network = scoped `Connector` | Settled | Directory- and host-granular scoping via capability shape + attenuation |
| D14 | Cross-domain channels deferred to a host layer | Deferred | Not needed at VM layer; design later |
| D15 | Revocation model | **Parked** | Host-mediated + generation counters vs. live-until-close |
| D16 | Module ⊥ domain ⊥ thread; mapping to OS process/thread is invisible host policy | Settled | Enables transparent, zero-overhead nesting; domain↔one process |
| D17 | Shared memory = `SharedRegion` mapped into multiple windows; region-relative offsets | Settled | One mechanism for all sharing; zero-overhead masked access; data plane for composition |
| D18 | Nesting cost paid at setup not runtime; pass-through caps + child-window memory are depth-independent | Settled | Transparent + zero steady-state overhead; cost only where parent interposes |
| D19 | Child window = power-of-two sub-region of parent; `Instantiator` grants sub-window + attenuated caps + quota | **Superseded** (INVARIANTS #13 ruling 2026-09-29; deleted in #1867): every child gets a detached window of its own, and the `Instantiator` names no range (#2433). Attenuation (caps, quota, tier ≤ parent's) is unchanged | Child can't tell it's nested; tier can't exceed parent's |
| D20 | Split host: secret-less in-process fast runtime + out-of-process privileged supervisor | Settled | Fast where it's safe to be fast; flush tax only at distrust boundaries, amortized per quantum |
| D21 | Direct confined syscalls by default; broker (gVisor-style) only when distrusting the kernel | Settled | Native syscall speed for granted resources; surface-reduction is an opt-in dial |
| D22 | Mechanism-only concurrency: free uncapped fibers + capped vCPU capabilities; runtime builds the model | Settled | Sane target for every threading model; no built-in scheduler / no double-scheduling |
| D23 | Async-first host-call ABI; sync surface built by runtime fiber-parking; blocks fiber not domain | Settled | M:N without head-of-line blocking; C degenerates to ordinary blocking for free |
| D24 | Unified event-parking (futex/completion/timer/signal → one wait); C11 memory model | Settled | Composable waits (the epoll/io_uring convergence); LLVM-native atomics |
| D25 | Blocking: async ring + bounded offload pool + M>P overcommit (faults); no scheduler activations | Settled | OS-thread cost bounded by host-capped constants, not concurrency; avoids activation graveyard |
| D26 | Host preempts vCPUs (undisableable); fiber preemption is guest policy via yield points | Settled | Fairness/killing always work; no VM-imposed fiber scheduler |
| D27 | Optional deterministic mode (single vCPU + SC + cap-mediated inputs) | Settled (opt-in) | Replay/consensus; effectively single-threaded by nature |
| D28 | GPU = WebGPU-shaped capability via a sandboxed driver broker; host-recompiled shaders | Settled | Only GPU API designed for hostile guests; contain-don't-verify the unownable driver TCB |
| D29 | CHERI used only for host-side TCB hardening, never the guest value model; guest pointers stay forgeable 64-bit offsets | Settled | CHERI breaks NaN-boxing/tagging (taxes dynamic-lang guests) for intra-guest safety we treat as a non-goal |
| D30 | Resource monitoring = reading meters on granted capabilities; `Monitor` cap split from `Instantiator`; push thresholds via §12 | Settled | Monitoring tree = grant tree; recursive, authority-bounded; observation delegable without control |
| D31 | Two-class value model: plain data forgeable (confined) + capabilities as **inert typed table indices** (superseded "sealed" framing, see D37) | Settled | The verifier's escape-impossibility theorem; C-compatible pointers; authority binds to the table, not the index |
| D32 | Encoding: block-local indices + inferred typed-opcode results, and per block header a parent and its captures (wire v14, #2454; the function decodes whole before it verifies, so the up-front block-signature table this row once named is gone) | Settled | Cheapest possible verifier (no dominator computation, no fixups); minimal TCB |
| D33 | Section-based module (decls before bodies); LEB128 + zstd, no bespoke compression; text format 1:1 with binary, text-first for the build | Settled | Independent/parallel function verify+JIT; agent-friendly debugging |
| D34 | IR is total — no UB; every op gives a defined value or a defined trap (source UB resolved by the frontend) | Settled | UB in a sandbox IR would void the escape guarantee |
| D35 | Phase-1 IR spec pinned: instruction set, trap/wrap/saturate semantics, little-endian + IEEE FP, complete verifier rules, entry/instantiation contract | Settled | The concrete spec the verifier+interpreter are built from (§3b) |
| D36 | Goal = relative to wasm: as secure as wasm (host), faster on interface/64-bit/startup with **compute pegged at Wasmtime parity** (shared Cranelift), simpler+more flexible interface | Settled | Absolute "escape impossible" not certifiable by this team; relative bar is reachable and measurable (§1a) |
| D37 | Capabilities are **inert typed table indices**, not a sealed value class; a forged index traps or re-selects an own grant (authority binds to the table entry) | Settled | Removes §3a/§7 contradiction; lets handle/funcref live in registers/memory and lets C function pointers lower to function-table indices |
| D38 | Confinement = **guard-when-bounded, check-and-clamp-when-not** (trap-confinement): bounds-check the **final effective address** against `[0, reserved)` with a cold `MemoryFault` trap, and clamp the address feeding the access with `& (reserved−1)` (architecturally a no-op past the check; on the speculative path it confines Spectre-v1 exactly as the old mask did). One isolated separately-fuzzable lowering pass; ONE configuration — no unhardened check-only tier | Settled; **the per-access shape is revised by D63** (branchless `select_spectre_guard` for every window; the bulk-span check keeps this row's `trapnz` + AND) | Matches wasm32 hot path (zero instructions when elided); final-address checking closes the large-immediate escape; trap-at-the-access matches wasm UX and keeps the §18 escape oracle; isolation makes it fuzzable as the security hinge. (The original "1-op AND beats Wasmtime's cmp→cmov" claim was refuted by measurement — the 40-bit mask is a RIP-relative load, not an immediate — and is corrected in D63.) |
| D39 | C ABI: forced **two-stack split** (out-of-band control stack + in-window guard-paged data stack); address-taken→data stack, scalar non-address-taken→SSA; LP64/little-endian; **by-value aggregates by hidden pointer** (sret); clang-wasm-style vararg buffer | Settled | Window+trap-confinement (§4) and out-of-band control stack (§5) force the split; by-pointer is simplest-correct and ~wasm parity; whole-program MVP needs no external-ABI match (§3d) |
| D40 | Const globals + string literals in a **read-only data segment** (`protect` at instantiation) | Settled | One extra protect call → writes to const data fault → §5 detect-and-kill; cheap self-corruption detection |
| D41 | A fiber owns a **stack pair** (in-window data stack + out-of-band control stack); stacks are **per-fiber**; the control stack is unreachable by guest masking (CFI) but **charged to the guest's memory quota** (so a fiber-bomb self-OOMs, not the host) | Settled | Reconciles the §3d two-stack split with §12 fibers; keeps both CFI (§5) and "fibers metered/sandbox-safe" (§12/§15); switch swaps both SPs, ~ns |
| D42 | MVP cap ops use a **negative-errno `i64`** result (`≥0` success value, `<0` `-errno`); errors never trap; buffer args are borrow-only `(ptr,len)` validated at the trampoline (`-EFAULT` on overflow) | Settled | Syscall-shaped (§7), 1:1 with the C libc shim; keeps traps reserved for escape/fatal (§3b) |
| D43 | MVP capability set = `Stream` (stdio via 3 handles), `Exit`, `Clock`, `Memory`; stdio reuses one `Stream` interface (not a bespoke Console) so files/sockets compose later | Settled | First concrete handle-table interfaces (§3c) + C-runtime targets (§3d); orthogonal, one interface to verify (§3e) |
| D44 | Powerbox = `entry(stdin, stdout, stderr, exit, clock, memory, args_buffer)`; args buffer = `{argc,envc}` + packed NUL-terminated strings | Settled | Concrete instantiation grant + C `main` wrapper contract (§3b/§3d/§3e) |
| D45 | `call.cap` dispatch is **per-entry** (vtable in the `HandleEntry`), not per-type — generally an indirect call (retpoline/eIBRS), devirtualized to direct/inline when the binding is statically known. **Devirtualization is deferred — cost recorded in §3c** (authority-TCB in codegen, fights compile⊥instantiate, sound only for stable handles, only half the measured cost; scalar `call.cap` ~1.24× wasm but the zero-copy buffer win needs none of it) | Settled (devirt deferred) | Corrects §3c over-claim; one interface type has many implementations per handle, and §14 virtualization (pass-through vs parent-emulated) needs per-handle dispatch; forgery checks unchanged. Deferral is a recorded trade, not an oversight — don't relitigate without a measured workload |
| D46 | Capability set is **open/host-extensible** (interface signature in the module type section + host-registered vtable, bound by named import at instantiation, signature-validated fail-closed); **binding may be late** (names resolved at instantiation; the general form of the powerbox), **reflection over the domain's *own* granted set is an always-available `self.*` intrinsic** (read-only; authority-neutral), and runtime *acquisition* of a not-yet-held cap is a granted `Resolver` registry deferred to a host layer | Settled | The §3e four are just instances; late binding keeps the per-instance grant set statically bounded; `self.*` confers nothing (reflection ≠ amplification) so the §9 egress-closure analysis stays intact; only acquisition (`Resolver`) widens the grant graph, and it stays a gated host-layer cap outside the TCB |
| D47 | Escape-freedom is the **conjunction** `Verified ∧ Correct(JIT) ∧ Correct(runtime) ∧ Correct(host/HW)`, not "verified ⇒ safe"; TCB split into **escape-TCB vs authority-TCB**; decomposed into invariants **I1–I5** (owner + validation each); written as a **structured-prose contract**, not a proof | Settled | Puts risk where it lives (JIT dominates, not the verifier); makes host-extensible caps safe (authority-TCB ≠ escape-TCB); anchors the security work; matches the "as secure as wasm" bar (§2a) |
| D48 | **Availability / DoS is a non-goal** — bounded by metering (fuel/quota/preemption) + the kill path, contained not prevented (incl. §17 GPU); hardware fault injection below the trust line; trust boundary is **verified IR**, frontend untrusted for escape (eBPF model) | Settled | Honest scope; avoids claims the metering/preemption story (and GPU) can't back; verifier makes the frontend untrusted for escape (§2a) |
| D49 | Host (escape-TCB) in **Rust**; frontend in **C**; backend **Cranelift** | Settled | Backend is Rust-native (coupled to D36); Rust gives memory-safe TCB + best fuzzing (`arbitrary`) + compiler safety net for an expert-less agent build; frontend's language is safety-irrelevant (§2a), so C/chibicc is free; compile-time tax accepted |
| D50 | **Accept the mask cost on unbounded-base accesses; do not pursue 32-bit window addressing.** Mask elision (§4 guard-when-bounded) covers *provably-bounded* addresses; for an unbounded base (the threaded data-SP in C locals) we keep the single AND mask (`locals_c` ~2.26× wasm32, still < wasm64) rather than lower window addresses as 32-bit | Settled | The 64-bit address space is a core goal (D36/§1a); the only sound way to elide an unbounded-base access is the wasm32 trick (32-bit address arithmetic, address `< 2^32` by construction so it matches the interp and elides) — masking the i64 data-SP alone is un-elidable or diverges from the interp (an escape). That trick caps the elided window at 4 GiB and reworks the frontend's pointer model for one benchmark; not worth trading the clean 64-bit model. Revisit only if a real workload makes the data-SP mask a measured bottleneck |
| D51 | **Portability via a thin non-TCB Platform Abstraction Layer** (VA reserve/commit/protect, guard-fault→trap, futex); confinement stays platform-independent; **Linux/macOS first, Windows (VEH/SEH) next**; tier-1 MPK is Linux-only and degrades elsewhere. Scheduled as **Phase 3.5** (§18): port Windows, then hold Linux/Windows/macOS parity via a gating three-OS CI matrix | Open (staged) | The escape hinge is portable arithmetic; only the safety-net/syscalls differ per-OS; Wasmtime already proves the cross-platform path, so lean on it (D36/§18) |
| D52 | **Capability-boundary record/replay** as the primary debugging differentiator: in deterministic mode (§12) nondeterminism enters via capabilities (§7), so logging `call.cap` I/O + seeding that mode gives replayable, time-travel debugging; trustworthy backtraces come free from the out-of-band control stack (§5). **Caveat:** under multicore + relaxed atomics (§12/§23) race outcomes bypass the cap boundary, so faithful replay must also record schedule/memory-order choices (the interp's DPOR `explore_all` already reifies these) | Proposed (premises built; surfaces unbuilt) | Debugging ergonomics are a first-class goal; the ocap boundary is the cheap recording boundary *in single-vCPU mode*; the control stack survives heap corruption |
| D53 | **Debug surfaces = three cheap pillars + staged DWARF:** reference-interpreter stepping/watchpoints, record/replay, and §5 backtraces now; source-level DWARF (frontend→IR debug side-table→Cranelift→DAP/gdb/lldb) staged. Debug info is untrusted tooling (§2a); debug builds **disable §3d promotion or emit value-locations** so locals stay inspectable; debugger is a host-side `Inspector` capability (like §15 `Monitor`). **Status:** premises built (control stack, deterministic interp, SSA promotion); no stepping API, call.cap log, or §3a debug side-table yet — the side-table is step zero for DWARF | Proposed (premises built; surfaces unbuilt) | The cheap pillars fall out of the architecture; DWARF is the real work; promotion-vs-inspectability is a real trade; debugger-as-capability never widens authority |
| D54 | **Frontends are untrusted IR plugins (verifier re-checks all); multi-language via two on-ramps — LLVM-bitcode→IR translator (breadth, PNaCl-style, pinned subset, `crates/temen-llvm`) and wasm→IR bridge (compat, `temen-wasm`).** Our IR is a *better LLVM target than wasm* (irreducible CFG, 64-bit, multivalue, tail calls) | **Settled + built** (§20a): LLVM on-ramp passes the **exit criterion** — all 8 chibicc corpus libraries run byte-identical to native `clang` on both backends; general-C breadth (varargs `printf`, wider SIMD, libm) ongoing | IR-as-stable-ABI makes language breadth a no-TCB-cost effort (§2a); a bitcode translator beats a TableGen backend for an expert-scarce team (D49); the §1a edges are real LLVM-target advantages |
| D55 | **One synchronous `call.cap` shape; async is a runtime construction over blocking-capable ops.** Synchrony is **interface-guaranteed**; **cost is tier-policy** the guest cannot observe: same-process nesting (tiers 0/1) is synchronous and ~free to any depth; cross-process (tier 3) keeps the shape but pays IPC and batches via §13 rings | Settled (clarification) | Unifies §9/§12/§14; the IR has only a synchronous call; "async-first" amortizes the *distrust* boundary, not the common case; matches zero-overhead nesting (§14) |
| D56 | **Concurrency primitives only, no scheduler in the VM (honouring D22).** The VM exposes `cont.*` (fibers), `thread.spawn`/`thread.join` (a vCPU = **one real OS thread**, 1:1), and the `wait`/`notify` futex + C11 atomics — implemented in IR/interp/JIT. The guest runtime builds any M:N model over them. **A built-in M:N green-thread executor was implemented and then removed**: it gave deterministic seeded/exhaustive *JIT* scheduling but reintroduced exactly D22's costs (policy lock-in, the double-scheduler pathology, and the project's highest-risk unsafe — fiber migration across OS threads — in the runtime TCB). Verification keeps what mattered without it: the **interpreter** is the deterministic oracle (`run_scheduled`/`explore_all` exhaust interleavings at instruction granularity — a sound model of preemptive 1:1 threads), the real-thread JIT is differential-tested against it, and the futex glue is loom-checked | Settled (course-correction) | Removes the §12/D22 contradiction the executor introduced; shrinks the TCB; keeps the VM **less** opinionated than wasm on threading (threads are a 1:1 primitive, not a baked scheduler); the deterministic-exploration win lived in the interp oracle all along, not in owning the scheduler |
| D58 | **SIMD = first-class fixed-128 `v128` with real hardware codegen (Cranelift→SSE2/NEON), not scalar expansion; wasm-parity is not a goal.** 128-bit is the guaranteed floor (SSE2/NEON universal), so a `v128` op = one real vector instruction. Op set designed for real hardware SIMD on its own terms and grown **evidence-driven** (an op is added only when a real kernel emits it). Escape-TCB delta is small/isolated: vector arith/lane/shuffle ops add **zero** escape surface (verifier gains total lane-typing only); the lone confinement change is the 16-byte masked `v128.load`/`store` on the final effective address (`temen-mask`+`fuzz/mask` gain 16-byte width, D38). Float lanes are NaN-insensitive in the interp↔JIT differential (NaN bits unpinned across backends → vector-float modules excluded from the byte-exact window oracle, as scalar floats are today). **Wider widths (`v256`/`v512`) feature-detected and DEFERRED — blocked by the backend, not the design.** The design skeleton is right (wider type = total lane-typing only; mask widens to 32/64 B on the width-parametric guard; the differential survives because lane semantics are width-agnostic — interp's exact lanes == JIT's 1×-wide-or-split, and the feature-detect query is per-machine not per-backend). What's missing is in **Cranelift: no YMM/ZMM register class** (`RegClass::Float` = XMM/128-bit; the `avx2`/`avx512` predicates only pick better 128-bit encodings), so a native `vpaddd ymm` needs a new register class + lowering *in the shared backend* = owning codegen, which D36/D49 refuse. The "native" arm is thus empty until Cranelift adds wide vectors upstream; the "split-to-`v128`" arm equals a hand-written `v128` loop. **ROI of guest-emitted wide SIMD is low**: can't capture throughput without forking the backend; **x86-only** (ARM's wide path is scalable SVE, rejected — no NEON-256); AVX-512 fragmented; many kernels memory-bound. **Higher-ROI homes:** a host-provided vectorized capability (host owns tuned AVX-512 behind `call.cap` + zero-copy borrow, §7/§13 — portable guest, zero backend cost) and the GPU broker. **Revisit trigger = Cranelift gaining upstream wide-vector support**, not "a kernel wants it." **Scalable vectors (SVE/RVV) rejected** (runtime-variable width makes the masked-access bounds proof runtime-variable; no backend support; fragmented benefit). | Settled (fixed-128); wider widths deferred | Real hardware SIMD is the goal; wasm was just the lens. Fixed-128 is the portable floor that always lowers to a real instruction with no scalar fallback. Wider widths are deferred not on evidence-discipline grounds but on a hard backend blocker (no Cranelift YMM/ZMM regclass) — owning that codegen contradicts the "as fast/secure as wasm via shared Cranelift" thesis (D36/D49); and width-hungry workloads are better served by a host SIMD capability or the GPU broker. Vector ops are value-only so the security story barely moves — only the masked access widens |
| D57 | **Two concurrency primitives are the floor; "stackless tasks" add none.** vCPU (`thread.spawn`, 1:1) gives parallelism; fiber (`cont.*`) gives suspension of *native* execution. A **stackless task** (a guest-compiled state machine — struct + resume fn + a `switch` on a state field) is a *guest pattern* needing **zero** primitives: its suspend point is the state-machine transition, built from ordinary loads/stores/branches. So guest-built M:N comes in two flavors **today, with no VM change**: *sharded* M:N over **thread-affine** fibers (tasks pinned to their worker), and **work-stealing** M:N over **stackless** tasks (freely movable — moving a struct is a pointer hand-off, safe by construction; over `thread.spawn`+futex+atomics). Stackless is strictly *less expressive* (function-coloring: it can only suspend at points in a transformed body, not across arbitrary/unmodified frames), so fibers stay — they're the only way to cooperatively suspend **unmodified real code** and they underpin the §14 fault-driven yield (suspend at an arbitrary hardware-fault PC is inherently stackful). **Stackful migration over *migratable* fibers is ADOPTED and landed (slices 3a–3c):** it re-accepts D56's deliberately-removed cross-thread-fiber-migration unsafe, but as a **primitive** (the VM enforces a single-owner *resume-from-any-thread* — the loom-verified `Ownership` claim; the guest owns any stealing policy) rather than a VM scheduler — resolving D56's policy-lock-in / double-scheduler objections while accepting its TCB-risk one *with eyes open*: no expert reviewer is available for the asm/signal seam, so safety rests on the **empirical net** (§23 "verification story" — the randomized-migration interp↔JIT differential, ASan with real fiber-switch annotations in `temen-fiber`, a runtime single-owner assert at the resume seam, guard-paged stacks, concurrent-steal stress). Both backends migrate: the interp's run-shared registry (pure-data hand-off, the oracle) and the JIT's domain-shared table over the *unchanged* `temen-fiber` switch (no thread-bound state in any of the three ABIs; MS-x64 swaps the TEB stack fields per switch). Fault-suspended fibers stay pinned (`pin`, staged); slot recycling is staged behind generation-carrying handles on both backends. | Adopted (extends D56; 3a–3c landed) | Pins the primitive count at two and the "no VM scheduler" rule; records the migratable-fiber path honestly as a re-acceptance of a known high-risk unsafe, not a free win — to be earned, not assumed. Full design + verification story + demo evidence in **§23** |
| D59 | **Guest-driven JIT = the `Jit` capability (§22): a guest submits verified IR and gets native code in its *own* domain.** Verification, not isolation, is the trust boundary — a JIT'd unit is exactly as powerful as its submitter (same window/handles), with one new authority-TCB precondition (declared memory ≡ parent window, which a link unit's must fit; a runnable unit carries no data and a link unit's is placed in a room the guest names, #2167; concurrency ops gated) keeping "no escape-TCB change" true. Model A (call.cap trampoline, default) sidesteps the baked function-table mask; Model B2 (`install` into a pre-reserved table) neutralizes it by pre-sizing — both ship, all four cross-call directions differentially pinned. Type identity is an append-only intern (id-equality ≡ structural equality), never read at runtime. Code reclaim is whole-module recompaction (no per-function free in cranelift-jit), driven by `recompact_jit`/`JitSession` on a byte watermark. Threaded `install` + threaded `compile` work with full platform parity (atomic `DomainTable` slots and the JIT's slots of immutable `FnRecord`s; `cap_thunk_locked` serializes compiles while execution stays parallel; no aarch64 `isb` needed). | Settled (built, differentially tested) | The "JIT inside the sandbox" wasm handles poorly; the submit-a-blob boundary + verifier-as-hinge already existed, so it was authority-TCB-mostly. Model A's worst case is perf/ergonomics (announced by a benchmark), B2's is a host-writes-into-live-table primitive — both earned their place; the sharded-module throughput optimization stays deferred until measured. Full design + security argument + reclaim/concurrency in §22 |
| D60 | **Durable domains via canonical host-captured IR frames (`FrameSnap` / `TAG_FRAMES`) + a backend-independent snapshot codec (§21; superseded original `temen-durable` IR transform in `#3316`/`#3335`).** Any verified domain (plus §22 guest-JIT units and Stage 4 PIC libraries) is quiesced through one shared path (`quiesce_and_capture_with_frames`) and serialized to `(4 KiB sparse PageImage + prots, canonical TAG_FRAMES FrameSnap per live context, budgets, regions/pipes, durable handles, detached children/twins)` in `FORMAT_VERSION = 61` (with optional `TAG_DELTA_BASE = 12` incremental delta chains via `WpTracker` / dirty-page bitsets, `#3314`). Zero guest IR instrumentation and zero runtime-private words in guest memory (`INVARIANTS.md` #16); Cranelift captures via cold `TRAP_FREEZE` blocks and resumes via `ExecState` with scalar/`v128` `Step::TierUp` + lazy loop OSR (`#3346`). Untrusted artifacts are structurally verified fail-closed on thaw (`restore_cut_from_artifact`, fuzzed in `#3342`). | Settled (built — Bytecode ↔ Cranelift, Coop ↔ Parallel, DAP live-attach `#3344`, PIC `#3345`, browser wasm-JIT guard `#3343`, snapshot v61) | Retires `temen-durable`/`ShadowArena` while achieving zero guest IR bloat, zero guest-memory control words, native uninstrumented `fork()`/`clone_caller`, and seamless cross-engine freeze/thaw + live-attach debugging. Full design + wire spec in `DURABILITY.md` |
| D61 | **Guard-relying base-hoist elision to claw back trap-confinement's load-dense-loop cost (§4).** Hoist one check+clamp of a loop-invariant unbounded base into the preheader, then elide the per-access check+clamp for accesses of proven reach `B`. Architecturally sound with the existing guard; the risk is the **speculative overshoot** `base_clamped + off_i ∈ [0, reserved + B)`, which binds the JIT elision analysis to the allocator by the invariant **`trusted_reach ≤ guard_size`** (a wrong bound = *speculative* escape). Blocker found: `mem.rs` reserves only **one** trailing guard page, capping safe reach at 4 KiB (Scope A, zero allocator change — captures the C stack-locals case) unless the guard is enlarged (Scope B — captures `dot`/`matmult`/`cache`, changes escape-TCB allocation). | **Proposed — design only; no escape-TCB code until the invariant is signed off.** Its straight-line Scope A slice is built as D67 (#2147): one-page reach, no allocator change, the guard and the reach one definition. The loop-hoisting form remains design only. | The one measured trap-confinement regression is load-dense loops over an unbounded base (§1a `matmult +5%`, `cache +6.7%`); this is the staged wasm32-style guard-relying win (§4), deferred not on value but because its speculative-overshoot correctness turns on a coupled security-hinge invariant with no expert reviewer (§18). Verification: escape oracle (architectural) + a new `trusted_reach ≤ guard_size` fuzz probe (speculative) |
| D62 | **Bulk-memory IR ops (`mem.copy`/`mem.move`/`mem.fill`) confined once per span, not per byte (§4).** New no-result ops lower `llvm.memcpy`/`memmove`/`memset` to a *single* whole-span range check (`[ptr, ptr+len) ⊆ [0, reserved)`, computed overflow-free via the `len > reserved` sub-check that guards the `reserved − len` subtraction, gated by `len != 0`), then one `memmove`/`memset`. **In the Cranelift JIT the op is a host helper** (`temen.mem_copy`/`temen.mem_fill`, #2534): it takes the context, the window offsets and the length, bounds each span against the context's window through temen-mask's `span_checked` (the span-OOB reference the interpreters use), checks a demand-paged child's pages, probes, then copies or fills. The code hands it no pointer, and the machine-code validator refuses a call to the C runtime's `memcpy`/`memmove`/`memset`/`memcmp`, so no code computes one. (Before #2534 the code did the range check, a base Spectre clamp and the platform libcall itself.) Replaces temen-llvm's old lowering — a per-8-byte-chunk *masked* load/store unroll (≤ 4 KiB) or a byte-at-a-time `__temen_memcpy`/`memset`/`memmove` helper (larger/variable) — which paid one confinement check per chunk/byte. The tree-walk interpreter (the differential oracle) mirrors it with a scalar checked span copy/fill (overlap-safe snapshot); the **bytecode interpreter** takes a fast path — the same whole-span confinement + prot scan, then a single bulk `Region::copy_within`/`fill` (`memmove`/`memset` on the backing) instead of the scalar loop, under the same single-threaded-cooperative contract as its `read_word`/`write_word` — leaving the tree-walker as the independent scalar reference. **The wasm on-ramp also lowers `memory.copy`→`MemMove`/`memory.fill`→`MemFill`** (previously a per-chunk masked unroll ≤ 64 KiB / a scalar byte loop), so wasm-sourced bulk ops now take the same fast path as the LLVM on-ramp. **`table.copy` also lowers to `MemMove`** (`count*4` bytes — the table is window memory, so it is a guest span like `memory.copy`); only `memory.init`/`table.init` keep their const-store unroll, because their source is compile-time **host data** (data-segment bytes / element indices), not a guest span a `memmove` could copy. **A per-span guard-read probe (ISSUES.md I21) closes the `mapped` vs `reserved` gap:** the range check bounds against `reserved`, but the interpreter faults on any byte past the *backed* `mapped` extent — so before the copy the helper reads each span's first and last byte, which faults through the guard up front, honoring guest `grow`, and independent of libc's `dst == src` short-circuit, making the JIT byte-identical to the interpreters on faulting bulk ops too (no partial write, no lost trap). | **Settled (built — temen-ir/verify/interp/bytecode/encode/text/peval/jit/llvm/wasm; bytecode interp + wasm on-ramp on the fast path, tree-walker the scalar oracle; `temen-mem` `Region::fill`/`copy_within` bulk primitives; `memcpy` helper retained only for realloc/snprintf/`__vm_fmt`; JIT host helper with the I21 probe, #2534)** | Isolated as the dominant array-copy gap to Wasmtime-w64 (`confine` harness: the faithful `matmul_eb` kernel's memcpy was the whole difference from parity `matmul`); the bulk primitive is the `memory.copy`-class lowering Wasmtime uses — same confinement guarantee (whole span proven in-bounds before any access), checked once. Same "as secure as wasm" posture as Wasmtime's `memory.copy` builtin (§1a): the host bounds both spans before it touches a byte, and the copy runs in the host — so no per-byte clamp. Measured: `matmul_eb` temen÷wt64 **1.264→1.202** (control `matmul` flat), all 19 embench kernels `verify=1`. Verification: a JIT↔both-interpreters differential (`temen-jit/tests/bulk_mem.rs` — fill/copy, overlapping move, zero-length-wild-pointer no-op, OOB + oversized-length fault) + the span-OOB-formula fuzz probe in `fuzz/mask` (JIT formula vs a `u128` oracle) |
| D64 | **On-ramp SIMD target: compile guest C for a rich-128-bit profile (`-march=x86-64-v3 -mprefer-vector-width=128` on x86; NEON on ARM), not the `x86-64` baseline.** The LLVM on-ramp consumes **host** LP64 bitcode, so — unlike wasm, which is capped at the portable `simd128` op set for portability — temen-jit can target the *actual* CPU's richer 128-bit SIMD. The `x86-64` baseline (SSE2) is **poorer** than `simd128` (no `i32x4.mul`/`pmulld`, no wide widening muls), which under-vectorized guest code and made temen-jit look behind on array kernels; `x86-64-v3` (AVX2 — universal on x86 since ~2013) gives LLVM the ops `simd128` has, and `-mprefer-vector-width=128` keeps LLVM at 128-bit so **Cranelift never has to split a 256/512-bit vector** (it has no YMM/ZMM register class — D58). This is the axis where the host on-ramp *should* beat wasm (§1a's 64-bit/host-native advantage); the two frontend flags realize it. **+0 escape-TCB:** richer auto-vectorization only emits more **value-only** `v128` ops (verifier re-checks; D58); the confinement path is untouched. Cranelift still feature-detects the running CPU, so `x86-64-v3` bitcode **runs and verifies on any x64 host** (a rarer non-AVX2 host lowers the 128-bit ops via baseline encodings — correct, just slower). Also landed alongside: **fuse `sext(narrow load)` → a signed load** (`movsx (mem)` instead of `movzx`+register `movsx`) in temen-llvm's §3b load discipline — a correct scalar-signed-`short`/`char` win, +0 escape-TCB. | Settled (built — `bench/confine` temen lane + `embench` temen build on the target; signed-load fusion in temen-llvm) | The `confine` "parity/faster" reads (D63) were partly an artifact of the harness building the **wasm lanes without `-msimd128`** — comparing temen-jit-vectorized against Wasmtime-*scalar*. With SIMD on both sides the honest gap appeared (matmul 1.42×, edn 1.37×). Root-caused via A/B: the temen lane was under-targeting (SSE2), not a backend-codegen deficit — retargeting to `x86-64-v3` (128-wide) flips the vectorizable kernels to **parity-or-faster** (matmul 1.42→**0.91×**, matmul_eb 1.15→**1.04×**, fir 0.56→0.38×) and pulls the **embench geomean ahead of Wasmtime-w64 for the first time: temen-jit 1.96× vs wt64 2.00×** (was 2.12× vs 2.04×), all 19 kernels still `verify=1`. **Residual — `edn` stays ~1.43× at every frontend target** (not vectorization-availability): its codegen is **534 lane insert/extract ops (`vpinsr`/`vpextr`) vs 40 real `vpmulld`** — temen-jit lowers vector **integer width-conversions** (`<8×i16>`→`<8×i32>`→i64, edn's short→int→long DSP) by exploding to scalar lanes + repacking (`vec_explode`/`vec_implode`) instead of native SIMD widen/narrow (`vpmovsxwd`/`vpackssdw`). **Native widen/narrow landed (D65a) — but it revised this diagnosis.** Wiring the on-ramp's full-128 `sext`/`zext`→`swiden`/`uwiden` and 256→128 wrapping `trunc`→byte-`shuffle` cut edn's lane insert/extract ops **93% (563→39)** yet moved wall-clock only **~1.8% (temen÷wt64 1.478→1.452, clean same-machine A/B)** — so the scalarized width-conversions were **not** edn's dominant cost. **Per-kernel profiling (D65b) then root-caused the residual:** edn's gap is concentrated in the **dot-product MAC kernels** (`fir` 14.3×, `fir_no_red_ld` 8.0×, `mac` 8.0× temen÷native — ~75% of temen's edn time; the scalar/recursive kernels `latsynth`/`iir1`/`jpegdct` are 2–4×, i.e. fine). Their `long sum += (short)a*(short)b` vectorizes at **VF=2** (a `<2×i64>` accumulator — forced by the 128-bit cap on the `i64` accumulate), and temen **scalarizes the whole 2-lane sub-128 chain**: per-element `movswq` widening loads + `vpinsr` lane packs + shuffles (fir: 18 scalar-widen + 14 `vpinsr` + 14 shuffle + 48 `movq`) where native uses 4 `vpmovsxwq` + 2 `vpmuldq`. **The widening multiply is *not* the lever** (A/B-validated: replacing the `vpmullq` `mul <2×i64>` with a cheap `add` moved `fir` only ~6%, 5275→4938 ns — so `VExtMul` recognition was not built). The real cost is the pervasive **2-lane widening-load/pack scalarization**; closing it needs native sub-128 2-lane widen loads (`<2×i16>`→`<2×i64>` via one `pmovsxwq`), the fiddly packed-representation case D65a deliberately skipped, for an uncertain partial win — deferred. Native widen/narrow is kept as the **correct** lowering (matches wasm's `i32x4.extend_*`, +0 escape-TCB, smaller codegen) with a modest win, not the parity-closer this row implied. Caveat: baking a target into bitcode trades that artifact's portability (AVX2-compiled bitcode assumes AVX2) — wasm's portability/perf tradeoff, inverted in our favor for a JIT-per-host system (compile for the deployment baseline, or per-host). |
| D63 | **Branchless per-access confinement (`select_spectre_guard`), superseding D38's `trapnz` + AND clamp — uniform for every window.** A non-elided access lowers to `cmp; select_spectre_guard(oob, guard_offset, addr+offset); load` — an out-of-bounds address is redirected (branchlessly, via cmov) to `guard_offset = round_up(win_reserved, page)`, the offset of the window's trailing guard page, so the access itself faults there (`MemoryFault`). Same architectural fault and same clear-fault-at-the-offending-access property as D38; same Spectre-v1 confinement (`select_spectre_guard` is a speculation barrier — a misspeculated OOB access also lands on the guard), via the **identical Cranelift primitive Wasmtime uses**. A §14 child's window is a reservation of its own with its own guard (one window shape, #1867 — the carve's sub-window, which redirected to the *parent's* guard past a `sub_base` term, is deleted), so the redirect has no nested form. In-process nesting is defense-in-depth, not a promised Spectre boundary (§2a). | Settled (supersedes D38's per-access shape; D38's escape-oracle contract unchanged) | The A/B (`confine` harness) refuted D38's "1-op AND beats Wasmtime's cmp→cmov" claim: the 40-bit reservation mask is not an x86 immediate, so the AND was a **RIP-relative load per access**, and the `trapnz` added a per-access **branch** — together ~1.06×/1.34× behind Wasmtime-w64 on `matmul`/`matmul_eb`. Branchless cmov-to-guard hoists the guard offset into a register and removes the branch, reaching **0.94×/0.97×** (parity/faster), with **every window on the same fast path** (no nesting penalty). A `trapnz`-keeping cmov variant (clamp only) regressed (1.23×/1.55×) — the branch removal, not the cmov, is the win. **Guard target = `round_up(win_reserved, page)`, not `reserved`**: a sub-page window commits its prefix page-granularly, so only the page-aligned offset is `PROT_NONE` (caught by the escape oracle). Verification: OOB→`MemoryFault` + the escape oracle's detached-child placement (out-of-child faults, root untouched, #2159) + `fuzz/mask` (the OOB predicate is unchanged) + escape oracle (§18) |
| D65 | **The `rustbench` call-heavy gap to Wasmtime-w64 (`parse`/`bfs`, ~1.22× temen÷wt64) is diffuse — no single lever — after two hypotheses were measured and *rejected*.** On the six real-program `rustbench` workloads, temen-jit is **at parity-or-faster than wt64 on four** (hashmap 0.94×, vm 0.93×, sort 0.82×, base64 0.86×) and trails only on the two most **call/recursion-dense** (`parse` 14 call sites, `bfs` 13; the gap tracks call count). Two cheap env-gated A/Bs (throwaway, reverted) tested the obvious causes: **(1) the threaded-context ABI** — temen's natural CLIF ABI threads `(mem_base, fn_table_base, trap_out, stack_limit)` as explicit args through every call (vs Wasmtime's single pinned `vmctx` register), so a vmctx consolidation was the candidate fix. *Rejected*: doubling the threaded context to 8 args (`TEMEN_JIT_EXTRA_CTX`, verified in CLIF — 10-arg sigs, extras spilling to stack) produced **no systematic slowdown** on the call-heavy workloads (parse/bfs flat-to-faster, sign inconsistent = register-allocation noise), so arg marshalling is not the cost and a vmctx rewrite of the JIT ABI would not pay off. **(2) the per-entry checks** — temen emits `emit_epoch_check` (kill-poll) + `emit_stack_check` (`get_stack_pointer`+cmp+branch software stack guard) at every function entry, which wasm gets free via guard pages. *Minor*: skipping them (`TEMEN_JIT_SKIP_ENTRY_CHECKS`, measurement-only, drops a safety guard) recovered only **~6% on `parse`** (deepest recursion), ~3% on `vm`, and **~0% on `bfs`** — against a ±2% noise floor, a small diffuse cost, not the ~22% gap. | Settled (investigated; both fixes rejected on measurement — do not re-run without a new hypothesis) | The value is the **two negative results**: they cheaply pre-empted a risky JIT-ABI rewrite (vmctx) and a guard-disabling change, each of which measurement showed would deliver little. The residual gap is a handful of small per-call overheads (entry checks, call/ret, sp-threading) with no single dominant term — so per the prime directive (don't optimize the trusted core without a concrete measured win) the perf dig stops here. temen-jit is already "as fast as wasm" on real programs where it counts (4/6 workloads ahead). Method: `bench/rustbench` temen-jit ×native A/B under the two env flags; correctness cross-check stayed green throughout (the ABI perturbation was sound). |
| D66 | **§14 child domains are platform-scheduled, M:N, migrating, over a bounded worker pool; threads *within* a domain stay 1:1; parallelism is a granted resource bounded at dispatch, ceiling with per-child lanes (§23 "Child-domain scheduling").** Amends D22/D56/D57 in *scope*, not direction: the no-scheduler rule is about a domain's own `thread.spawn` units (where the double-scheduler objection is real); where a *domain* runs is placement, like `Attestation.tier`, and no guest observes a sibling's. D57's guest-built M:N cannot reach a detached child (a fiber is in-window; a detached child owns its window), so on the JIT N detached children were N OS threads bounded by the OS (#1586/#1587) — a #3 break in the direction "a parent consumes what it was never granted". The migration unsafe is the one D57 already paid: same switch, same happens-before, plus an env swap of `Send` data; nothing a child owns is thread-affine. Migrating over affine because naive migrating is *one queue* (the oracle's shape, reproducible by `explore_all`) while affine is per-worker queues plus placement, a third scheduler shape, and cannot share the interpreter's scheduler. Sound under five rules (§23 R1–R5): every resume its own guard bracket over the child's fault range (a stale range misclassifies faults both ways); #1466 extended to task-level TLS; a dead domain never resumed; trap attribution by task identity; `mem_base` at first entry only. Buys, at once: conserved concurrency, no pool-starvation deadlock (a park never holds a worker), #1361's harvest as one implementation on all three engines, #1584 closed by construction, deterministic child-domain scheduling under the interp's seeded policy. Owner rulings 2026-09-21: C over B; dispatch-time parallelism over spawn-time count; ceiling with lanes over transfer (stranded capacity declined; a parent may absorb a child's lane). | Adopted (amends D22/D56/D57 in scope; staged) | The resource fix, the freeze fix (#1361) and the parked-child fix (#1584) were one decision; making them three would have built the JIT's harvest as a different shape and left "granted N threads" unrepresentable. Cost recorded in §23; slices in #1600 |
| D67 | **Accesses near a checked base share its bounds check, within one CLIF block (D61 Scope A, straight-line; #2147).** A non-elided access tests its own address against `reserved` alone (`a ≥ reserved` → `select_spectre_guard` to the guard, D63) and becomes its block's **check point** for its *root*, the value its address adds constants to. A later access through the same root at a constant `d ≥ 0` past the check point, with `d + offset + width ≤ trailing_guard`, takes the checked base plus a constant and tests nothing. **Exact:** if the check point's `a < reserved`, the later address is `a + d` with no wrap, and whatever of the access lies past `reserved` faults on the guard page at that access, where `checked_reserved` faults it; if `a ≥ reserved`, the check point faulted first. **Speculative overshoot ≤ the guard:** a misspeculated check point's base is the guard's, so `trusted_reach ≤ guard_size` (D61) holds by construction, since the JIT's reach and the allocator's guard are one definition (`mem::trailing_guard`). **Stores share too:** a store that straddles `reserved` writes nothing before it faults only on hardware that never tears a faulting store (x86-64 guarantees it, Arm and RISC-V don't), the reliance D63 already has at `mapped` and at protected pages (#2162). A loads-only variant, stores keeping D63's exact check, was measured and rejected: a store's address is then a different value from a load's at the same address, which defeats Cranelift's store-to-load forwarding (`hexer d`: 5.34 G JIT instructions, against 5.08 G with no sharing at all). Applies only to windows with a page-aligned reservation whose guard starts at `reserved`; unaligned reservations and spans past the guard keep D63's exact check. Within one CLIF block only: a base computed before a call's trap check or a resume entry need not dominate the code after it. (D74 extends the sharing to the blocks a check point's block dominates.) | Built (#2147) | The `confine` C kernels (temen-jit, median of 3 rounds): `edn` −30%, `fir` −12%, `bytes` −5%, `matmul`/`matmul_eb` unchanged. On nimony's `hexer d` (Cranelift), 33% of loads and stores share a check (static); clamp instructions −19% (0.53→0.43 G), all instructions −2.7%, execution −1.5%. Verification: an escape-oracle sweep in which each access in turn crosses the window's end and bases wrap below zero (it crashes or fails if negative distances share, or if the reach exceeds the guard), plus the §18 differential suites and the self-hosted lane. |
| D68 | **Cranelift's verifier runs on every compile at two points: on the CLIF temen lowers, before Cranelift's passes, and on the CLIF those passes hand the backend. After each pass too, with debug assertions and under the fuzzers (#2449).** The verifier checks that CLIF is well formed (types, SSA dominance, arity, signatures), not confinement. The first point keeps Cranelift's passes from running on malformed CLIF, which they can turn into well-formed wrong code; the second keeps a pass that breaks the CLIF from reaching the backend. The checks between passes add only which pass broke it, a diagnosis the debug and fuzz builds keep. Wasmtime turns its verifier off by default (`Config::cranelift_debug_verifier`); temen keeps two points in release because its CLIF generation is escape-TCB. | Settled (owner, #2449) | On unir's store unit (2,192 functions, 4-vCPU VM), the verifier after every pass took 1.49 s of a 5.2 s one-thread compile, 0.27–0.32 s a run; the two points take 0.58 s. On four threads Cranelift's part drops from 1.42 to 1.15 s and the full compile from 1.86 to 1.56 s. Neither point sees the machine code the backend emits, where Cranelift's published escapes were (CVE-2021-32629, CVE-2023-26489): #2481. |
| D69 | **Each instance of shared code stands up the runtimes its code runs on (temen#2389).** `SharedCode::instance` makes, for the instance and charged to its run's budget node, each runtime the compile made: the thread domain, the fiber table and the root vCPU's fiber runtime, the §14 nursery its `Instantiator` sites spawn through, and the `setjmp` table. The `SetJmp`/`LongJmp` sites now load the table from the `vmctx` (`VmCtx::setjmp`) instead of baking its address, so no compile names a per-instance object. A root that spawns, runs fibers or threads, or uses `setjmp` is shared like any other: a fork twin, an `execve` and a run handed a kept `JitCodeCache` instantiate one compile. Only a module a §22 hosting entry stood a runtime up on after its compile (`hosted`) or defined a unit into stays unshared. temen-run keys a program over the locked powerbox apart from a raw one's, since the code bakes the thunk for the powerbox's shape, and forks only a program over the raw powerbox. | Settled (#2389) | A thread domain, a fiber table, a nursery and a `setjmp` table are allocations; a nursery's executor starts its workers on the first spawn. The kept instance in `SharedCode` stands its own up, and never runs. |
| D70 | **Compiled code calls the host by symbol, never by address (temen#2452).** Each host function the code calls (temen-jit's thunks, libc `_setjmp`/`_longjmp`, the stack-limit and trap-capture helpers, and the compile's own: the embedder's `call.cap` thunk, its signal-delivery thunks, a demand-paged child's page-miss thunk (#2164), and the D45 fast-path targets its resolver claims) the code names by a symbol (`HostFn`), through a relocation. Linking the code binds each symbol to the function's address in the process (`new_jit_module`): temen-jit's from a fixed table, the compile's from its `Imports`, a fast-path target by asking the resolver again. Cranelift's libcalls (`memcpy`, `fma`, …) are bound the same way, to the C runtime's functions from a fixed table (`libcalls`), so no name is looked up in the process's dynamic symbol table, which a statically linked host doesn't have (#2514). With the per-instance addresses in the `vmctx` (#1768, D69), the code a compile emits names no address in its process, so it links into any other: what an on-disk code cache stores. The symbols are not C identifiers, so no lookup in the process's own symbol table binds one. A submitted unit that uses `setjmp` is refused by a module with no `setjmp` table, where its sites used to call address 0. | Settled (#2452) | None at run time: Cranelift lowers a call to an imported symbol to the `movabs` and indirect `call` a baked address lowered to (a literal load and `blr` on AArch64). Linking patches one 8-byte address per call site. |
| D71 | **A compile's code can be kept on disk, and a later process defines it instead of compiling (temen#2452).** A `CodeDir` keeps, per compile, each guest function's code as Cranelift emitted it with its relocations by name: a function of the module by index, a host function by its D70 symbol, a Cranelift libcall by name. A compile handed one (`CompiledModule::compile_kept`, `ChildCodeCache::kept_in`, temen-run's `JitCodeCache::kept_in`) looks for its key first: the module's content digest and every other input its code depends on (entry, kill-path and fuel checks, the D45 fast path, window and table geometry; for a §14 child, which cells it has and whether it is demand-paged, but not its `call.cap` or page-miss thunk, which only the link binds). A hit is defined through the same `define_function_bytes` and relocation step as fresh code, and its trampolines compile as ever. The code is input to the escape-TCB, so it is kept only where its owner alone can write: the directory and each file read must be this user's and writable by no one else, read without following a symlink, and each file carries its key, a stamp of this build of temen (the executable, by device, inode, size and modification time), the CPU (ISA and flags) and the host page size, and a checksum; any mismatch is a miss, and the compile that follows replaces the file. Before any function is defined, every relocation must name something the compile's link binds. An image that extends its own code (a root driving a `Jit`, a §14 child holding one) shares no compile, but starts from the code kept for it like any other; the units it adds are not kept. Not kept: a module with debug info, a signal-armed compile, a §22 unit. | Settled (#2452) | Unix only (`CodeDir::open` refuses elsewhere). A temen linked into a shared library would stamp the host executable's build, not its own, so it must not keep code. Identity is the module digest the in-memory caches already trust (`digest256`, not cryptographic), now across processes. One file per image and compile shape, so a new build overwrites rather than accumulates; what else the directory holds is its owner's to clear. |
| D72 | **The embedder chooses its process's default window reservation, and the address-space pool is half the address space the host really gives the process (temen#2517).** A window whose builder names no reservation (an entry point's root, and every detached child, on every engine) reserves `temen_ir::default_reserved_log2()`, raised to the window's own size (`window_reserved_log2`). That is `DEFAULT_RESERVED_LOG2` (128 GiB) unless the embedder lowered it with `set_default_reserved_log2` before anything read it; the first read fixes it, so every window and every charge to the pool sees one value. The pool (`temen_interp::reserved_pool`) is half the host's address space: on Linux and Android its size is read from where the kernel put the initial stack (`AT_RANDOM`, `temen_mem::user_address_bits`), and other hosts are taken to give 47 bits. The browser and the wasm-JIT keep the constant, since their windows share it with the mask the wasm-JIT emits. | Settled (#2517) | Many Android arm64 kernels give a process 39 bits (512 GiB). The fixed 64 TiB pool admitted 512 default windows where three fit, so the fourth split the engines: the interpreter falls back to a heap-backed window, and the JIT cannot. The host owns its address-space budget (§4), so the embedder owns the setting, and the setting is process-wide because the address space is. Rejected: a default that follows the host (`min(37, va_bits − 10)`), because a guest's room to grow would then differ by device (invariant 14's host axis). |
| D73 | **The window base stays an argument of every guest function. Keeping it in Cranelift's pinned register, or reloading it from the vmctx after each call, was measured and rejected (#2147).** Both variants took `mem_base` out of the signature and read the base at function entry and again after every call, so no copy of it lived across a call: the pinned-register variant from r15 (two entry trampolines set it, and guest code only read it), the vmctx variant from a field the trampolines wrote. Re-reading pays where the base would otherwise be spilled around calls and reloaded after them, and costs where the register allocator would have kept it in a callee-saved register for free; the pinned register also takes one register from every function. Instructions per run against the argument (callgrind), pinned / vmctx: nimony's `hexer d` −4.2% / −3.4%; rustbench `parse` −1.5% / −0.2%, `vm` +5.8% / +1.6%, `bfs` +4.2% / +5.8%; `hashmap`, `sort` and `base64` unchanged. Both come to about +0.5% in geometric mean. A reserved but unused r15 alone costs `vm` +4.2%. | Rejected (#2147; measured, not to be re-run without a new hypothesis) | Keeping the call-heavy gain without the loss needs the register allocator to rematerialize the base after a call instead of spilling it, which regalloc2 does not do. The vmctx variant would also make the vmctx pointer confinement-critical: a corrupted one would be a wrong window, not a wrong powerbox (#2652). The Oct 21 pinned-register probe that regressed memsum (#2535) read the register at every access, which gave each access its own base value and defeated store-to-load forwarding; these variants read it once per call-free region. Measured with `crates/temen-run/examples/hexer_d_bench.rs` and rustbench's temen-jit lane. |
| D74 | **D67's shared bounds checks reach the blocks a check point's block dominates (#2147).** `CheckedBases` is per function: it keys roots and constants by CLIF value, so a forwarded param or a capture is the same root in every block, and each IR block starts from the check points its dominance-certificate parent ended with. A check point also outlives a call. Exact for D67's reason: one IR block's CLIF blocks form a chain, each dominating the next, and every path into a dominated block leaves the dominator through its terminator, so the check point's own access ran, unfaulted, on every path to a later access; under misspeculation the base is still the `select_spectre_guard`'s. A `_setjmp` ends every check point, and a function that calls `setjmp` takes none across blocks: a base live across a `_setjmp` could come back from a spill slot the longjmp path reused (#2537, #2652). D67's block-local form allowed that within a block. | Built (#2147) | nimony's `hexer d` (callgrind): −1.95% instructions per run, −2.6% compile; execution unchanged within ±1% (two interleaved comparisons, 120 and 200 runs a side). rustbench, instructions per iteration: `bfs` −8.4%, `vm` −0.5%, the other four unchanged; time (×native, medians of 4 interleaved rounds): `bfs` −7.3%, `vm` −5%. Verification: the escape-oracle sweep gains a module whose entry check point serves one arm across a call and the join, and whose other arm's check must not reach the join (a reuse there fails Cranelift's verifier); the §18 differential suites; the shadow validator finds on `jit_diff` exactly what it finds on main. |
| D75 | **Each vCPU runs on a context of its own, charging a fuel cell of its own. A domain's end is one word every context points at, and each context stops on a copy of it (#2488).** A domain's vCPUs shared one context, so every fuel check of every thread stored to one cell's cache line: four metered threads with 16 private stores per loop turn did 0.29× the work of one thread. A spawned vCPU now enters on a context of its own (`VmCtx::vcpu`), whose cell draws chunks from the domain's chain, as #2459 gave each process one and invariant 3 describes. An ended vCPU hands back its chunk, and its context waits for the run's next spawn. The end stays one word, written once (#2499), owned by the root context. The check after a guest call reads the context's stop word at offset 0, a copy of the end written only after it: by a raise, by a poll that read the end, and by the check after a host call, which reads the end itself because the host may have seen another vCPU end the domain. A function's early exits share one chain of blocks (`raise` → `stop` → `unwind`) instead of each carrying its own return. Fibers keep their creator's context and charge its cell wherever they run. | Built (#2488) | `thread_scaling`, four threads, metered ÷ unmetered: no stores per turn 1.42× → 1.32×, 16 stores 13.6× → 1.18×, 64 stores 10.9× → 1.02×. nimony's `hexer d` (callgrind, single-threaded): −1.98% instructions per run, +0.18% compile. Rejected: a pinned register for the cell (#2488's option B), since a reserved, unused r15 costs rustbench `vm` +4.2% (D73); every check reading the end through a pointer (option A1), +0.71% per run and +2.6% compile on `hexer d`. Verification: unit tests that a spawned vCPU charges a cell of its own, and that a parked vCPU and the resumer of a migrated fiber stop when another vCPU ends the domain (both fail if the check after a host call reads only the stop word); the §18 differential and teardown suites. |
| D76 | **A large module's functions compile at their first call and ahead of it, and a linked copy of the whole module then replaces them (#2594).** A Cranelift JIT compile of a module of 64 functions or more compiles lazily, unless it has source-level debug info or a code dir keeps its code (D71; `TEMEN_JIT_LAZY=on`/`off` overrides, for tests and measuring). Each function's record word (§3c) starts at its **lazy entry**, a byte copy of its signature's template, compiled before the run: the entry checks the stack, asks the module's compile service for its function by the entry's own address (`resolve`, a host call), and tail-calls it through its slot. Lazily compiled code calls its direct callees through their words, since a callee may not be compiled yet; every word holds code that runs its function, so no call checks it. The service's workers, one per core, compile what a guest waits on first, then what compiled functions call directly, the largest nearest first (its size halved for each call from where the guest last waited), then the whole module again with direct calls: the **linked copy**, smallest functions first, on one worker fewer so a guest that runs meanwhile keeps a core. The linked copy is defined and finalized at once and published into every word, after which calls run the code an eager compile makes, byte for byte; a frame already running keeps its code until it returns. A guest thread never runs Cranelift: `resolve` blocks it, the wait ends early when the domain ends or the host interrupts, and a compile that fails ends the run with its error. | Built (#2594) | Cold JIT start (`print(1+1)` and its likes, the committed images), 4 cores: QuickJS 378 → 194 ms, Lua 136 → 107, MicroPython 109 → 70; 1 core: 1400 → 451, 501 → 235, 354 → 108. Runs of about a second, 4 cores: −11%, −6%, −3%; 1 core: QuickJS +8%, the linked copy then sharing the guest's only core. The two cases #2594 named: JACL's `bench_scaled` runs, which compile afresh each run, are 29–65% faster per run, and its `print 0` compile tax falls from 215 to 34 ms (32 of 1,025 functions compiled); Postgres `--single` to `SELECT 1+1` falls from 3.8 to 1.75 s (about 2,900 of 15,079 functions), still behind the bytecode engine's 0.47 s. Costs: a second compile of what the start compiled and a second copy of its code, a template per signature before the run (153 for QuickJS, 26 ms of CPU), and the module's IR kept for its life. A compile whose code a code dir keeps compiles whole, as before: a linked copy is published only once a run has gone on long enough, which a short process never does, so nothing would be kept, and a replay starts several times faster than a lazy compile (QuickJS, stripped of its debug info: 33 ms against 192). A module D71 doesn't keep (any debug info) starts lazily, code dir or not. Rejected: a zero check at each direct call, branching to the host until the callee is compiled (+19% start, +25% on a call loop); a PLT stub per function (+42% on a call loop); compiling on the guest's own thread (a fiber's small stack, the guest's signal state). Verification: `TEMEN_JIT_LAZY=on` over the temen-jit and temen suites (1539 tests), `tests/lazy.rs` (threads racing to first calls, a fiber's wait, shared instances, the linked copy, all against the interpreter), and the eager compile's CLIF and machine code identical to main's for every function of three images. |
