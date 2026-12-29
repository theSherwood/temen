# Runtime compatibility matrix

**Generated — do not edit by hand.** Regenerate with `cargo run -p temen-parity`. The manifest and portable `wasm32`-clean probe definitions live in `crates/temen-parity/src/compat.rs` and `crates/temen-parity/src/probes.rs`; `crates/temen-parity/tests/compat_conformance.rs` pins every audited native cell bidirectionally (unexpected failures break CI, and passing runs with a stale 🚧 gap break CI).

This matrix replaces the pre-consolidation `FRONTIER.md` and `RUN_MODES.md` split with one canonical view over `temen-runtime` (`INVARIANTS.md` #14, #15). Pure-ISA op lowering lives in [`OPS_PARITY.md`](OPS_PARITY.md).

**356 of 356 cells audited** (268 ✅ Full · 61 🔶 Conditional · 27 ⛔ Declines · 0 🚧 Not-yet · 0 ❔ Unaudited — enforced across Linux x86-64, macOS aarch64, Windows x86-64, and wasm32 Node/Chromium). Every 🚧 cell cites its open issue.

## Legend

- ✅ **Full** — verified identical to the reference `Bytecode (Coop)` executor
- 🔶 **Conditional** — holds where the noted target/grant condition holds
- ⛔ **Declines** — deliberately unsupported by design (leaf fold, cut boundary, or capability isolation)
- 🚧 **Not yet** — a real gap citing its open GitHub issue
- ❔ **Unaudited** — no automated conformance runner enforces this column yet

## Axes (`INVARIANTS.md` #14)

- **Coop** — Engine::Bytecode on RunMode::Cooperative — the canonical reference executor *(conformance-tested)*
- **Parallel** — Engine::Bytecode on RunMode::Parallel (OS threads natively, Web Workers in browser) *(conformance-tested)*
- **Cranelift** — Engine::Cranelift native JIT on RunMode::Parallel *(conformance-tested)*
- **Browser** — wasm32 browser build (CoopPump + DomainSession in Node & Chromium) *(conformance-tested)*
- **wasm-JIT** — temen-wasm-jit emitted leaf tier (compute/mem/SIMD emitted; cap/concurrency ops fold to Bytecode) *(conformance-tested)*
- **Held** — embedder-held stepping via CoopPump (Cooperative and Parallel) *(conformance-tested)*
- **Freeze/Thaw** — canonical FrameSnap freeze + thaw across Coop, Parallel, Cranelift, cross-engine Bytecode↔Cranelift, Held, Debugger, DomainSession, and Browser *(conformance-tested)*
- **Debugger** — RuntimeDebugSession forward + reverse stepping and live-attach from frozen artifacts *(conformance-tested)*
- **Session** — DomainSession persistent multi-call re-entry (one-shot call_func and held begin_pump) *(conformance-tested)*
- **Nesting** — re-grantable into a §14 child domain via Instantiator op 0 *(conformance-tested)*
- **Code Origin** — identical answers from a §22 guest-JIT unit (install + invoke) and base module *(conformance-tested)*
- **Targets** — CI parity across Linux x86-64, macOS aarch64, Windows x86-64, and wasm32 (Node + Chromium) *(conformance-tested)*

## 1. Capabilities (exhaustive over `temen_ir::cap_id` + powerbox kinds)

| capability | Coop | Parallel | Cranelift | Browser | wasm-JIT | Held | Freeze/Thaw | Debugger | Session | Nesting | Code Origin | Targets |
|----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| `Stream` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `PipeEnd` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | 🔶 | ✅ | ✅ | ✅ | ✅ | ✅ |
| `Exit` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `Clock` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `AddressSpace` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | ✅ |
| `SharedRegion` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | 🔶 | ✅ | ✅ | ✅ | ✅ | ✅ |
| `Post` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | 🔶 | ✅ | ✅ | ✅ | ✅ | ✅ |
| `Instantiator` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | ✅ |
| `Budget` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | ✅ |
| `Code` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | 🔶 | ✅ | ✅ | 🔶 | ✅ | ✅ |
| `ModuleLoader` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | 🔶 | ✅ | ✅ | ⛔ | ✅ | ✅ |
| `Jit` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `FreezeAuthority` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `Attester` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | ⛔ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `WebGPU` | 🔶 | 🔶 | 🔶 | 🔶 | ⛔ | 🔶 | ⛔ | 🔶 | 🔶 | 🔶 | 🔶 | 🔶 |
| `HostIface` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | 🔶 | ✅ | ✅ | 🔶 | ✅ | ✅ |
| `Offer` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | 🔶 | ✅ | ✅ | ✅ | ✅ | ✅ |
| `LiveImpl` | ✅ | ✅ | ✅ | ✅ | ⛔ | ✅ | 🔶 | ✅ | ✅ | ✅ | ✅ | ✅ |

### Capability notes

**`PipeEnd`**
- *Freeze/Thaw* 🔶 — cut-internal pipes ride the snapshot (#1680); external-endpoint pipes are the cut boundary

**`AddressSpace`**
- *Nesting* ⛔ — each child gets its own AddressSpace over its own window

**`SharedRegion`**
- *Freeze/Thaw* 🔶 — cut-local regions ride the snapshot with aliases; external/file-backed regions are the cut boundary

**`Post`**
- *Freeze/Thaw* 🔶 — posts targeting a cut-local SharedRegion ride with it; external targets are the cut boundary

**`Instantiator`**
- *Nesting* ⛔ — each child gets its own Instantiator over its own window

**`Budget`**
- *Nesting* ⛔ — not re-grantable by name: a child receives its own sub-budget node (#1944)

**`Code`**
- *Freeze/Thaw* 🔶 — durable for attested-freezable Modules, JitUnits (TAG_JIT), and Stage 4 PIC CompiledLibrary/LinkedProgram (#3345); un-attested guest Code refuses snapshot
- *Nesting* 🔶 — standalone Module/CompiledLibrary/LinkedProgram re-grants into children; domain-local JitUnit handles stay bound to their Jit table

**`ModuleLoader`**
- *Freeze/Thaw* 🔶 — re-granted through restoring host initial_grants; loader-minted modules re-resolve by digest or re-verify under a thawed ModuleLoader (#1682)
- *Nesting* ⛔ — not re-grantable into children: minting authority must be granted explicitly

**`Attester`**
- *Freeze/Thaw* ⛔ — Attester authority is never serialized into untrusted snapshot bytes (#3263)

**`WebGPU`**
- *Coop* 🔶 — promoted behind temen-run's opt-in webgpu feature when a hardware or software (lavapipe) adapter is available (#2839, #2330)
- *Parallel* 🔶 — promoted behind temen-run's opt-in webgpu feature when an adapter is available (#2839, #2330)
- *Cranelift* 🔶 — promoted behind temen-run's opt-in webgpu feature when an adapter is available (#2839, #2330)
- *Held* 🔶 — CoopPump / ParallelRun over temen-run --features webgpu when an adapter is available (#2839)
- *Freeze/Thaw* ⛔ — live GPU device/buffer handles are external host state and non-durable
- *Debugger* 🔶 — RuntimeDebugSession over temen-run --features webgpu when an adapter is available (#2839)
- *Session* 🔶 — DomainSession persistent GPU objects over temen-run --features webgpu when an adapter is available (#2839)
- *Nesting* 🔶 — re-grantable into §14 children via Instantiator op 0 over temen-run --features webgpu (#2839)
- *Code Origin* 🔶 — identical from §22 guest-JIT units over temen-run --features webgpu (#2839)

**`HostIface`**
- *Freeze/Thaw* 🔶 — durable when the host re-supplies the matching named grant on thaw
- *Nesting* 🔶 — only a forkable HostIface (carrying a fork factory) crosses into a child

**`Offer`**
- *Freeze/Thaw* 🔶 — durable for cut-internal exclusive passive LiveOffer (including mid-call parked callees, #3374/#3375) and named cut-external PureOffer/passive LiveOffer re-supplied on thaw (#3373)

**`LiveImpl`**
- *Freeze/Thaw* 🔶 — durable for cut-internal LiveOffer (including mid-call RPCs, FIFO ServeQueue requests, and cut-internal svc_notify, #3374) and named cut-external LiveOffer re-supplied on thaw (#3373)

## 2. Runtime mechanics (portable probes across execution axes)

| a guest that… | Coop | Parallel | Cranelift | Browser | wasm-JIT | Held | Freeze/Thaw | Debugger | Session | Targets |
|----|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|:----:|
| spawns threads | ✅ | ✅ | 🔶 | ✅ | 🔶 | 🔶 | 🔶 | ✅ | 🔶 | 🔶 |
| runs fibers | ✅ | ✅ | 🔶 | ✅ | 🔶 | 🔶 | 🔶 | ✅ | 🔶 | 🔶 |
| spawns a child domain (§14) | ✅ | ✅ | 🔶 | ✅ | 🔶 | 🔶 | 🔶 | ✅ | 🔶 | 🔶 |
| forks itself (clone_caller) | ✅ | ✅ | 🔶 | ✅ | 🔶 | 🔶 | 🔶 | ✅ | 🔶 | 🔶 |
| execs another image (exec_module) | ✅ | ✅ | ✅ | ✅ | 🔶 | ✅ | 🔶 | ✅ | ⛔ | ✅ |
| makes a call the embedder answers | ✅ | ✅ | ✅ | ✅ | 🔶 | ✅ | ✅ | ✅ | ✅ | ✅ |
| makes a call a pool thread answers | ✅ | ✅ | ✅ | ⛔ | ⛔ | ✅ | 🔶 | ✅ | ✅ | 🔶 |
| reads input that arrives later | ✅ | ✅ | ✅ | ✅ | 🔶 | ✅ | ✅ | ✅ | ✅ | ✅ |
| is stopped and continued (job control) | ✅ | ✅ | ✅ | ✅ | 🔶 | ✅ | ✅ | ✅ | ✅ | ✅ |
| grows its window | ✅ | ✅ | ✅ | ✅ | 🔶 | ✅ | ✅ | ✅ | ✅ | ✅ |
| maps a shared region (§13) | ✅ | ✅ | 🔶 | ✅ | 🔶 | 🔶 | 🔶 | ✅ | 🔶 | 🔶 |
| compiles code at runtime (§22) | ✅ | ✅ | ✅ | ✅ | 🔶 | ✅ | ✅ | ✅ | ✅ | ✅ |
| links a Stage 4 PIC library | ✅ | ✅ | ✅ | ✅ | 🔶 | ✅ | ✅ | ✅ | ✅ | ✅ |
| serves calls on its offer | ✅ | ✅ | ✅ | ✅ | 🔶 | ✅ | ✅ | ✅ | ✅ | ✅ |

### Mechanic notes

**spawns threads**
- *Cranelift* 🔶 — Cranelift JIT: Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere
- *Held* 🔶 — Held (CoopPump · Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere
- *Freeze/Thaw* 🔶 — Freeze/Thaw (Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere; Freeze/Thaw (Cross-Engine Bytecode↔Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere
- *Session* 🔶 — DomainSession (call_func · Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere; DomainSession (begin_pump · Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere

**runs fibers**
- *Cranelift* 🔶 — Cranelift JIT: Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere
- *Held* 🔶 — Held (CoopPump · Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere
- *Freeze/Thaw* 🔶 — Freeze/Thaw (Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere; Freeze/Thaw (Cross-Engine Bytecode↔Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere
- *Session* 🔶 — DomainSession (call_func · Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere; DomainSession (begin_pump · Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere

**spawns a child domain (§14)**
- *Cranelift* 🔶 — Cranelift JIT: Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere
- *Held* 🔶 — Held (CoopPump · Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere
- *Freeze/Thaw* 🔶 — Freeze/Thaw (Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere; Freeze/Thaw (Cross-Engine Bytecode↔Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere
- *Session* 🔶 — DomainSession (call_func · Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere; DomainSession (begin_pump · Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere

**forks itself (clone_caller)**
- *Cranelift* 🔶 — Cranelift JIT: Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere
- *Held* 🔶 — Held (CoopPump · Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere
- *Freeze/Thaw* 🔶 — Freeze/Thaw (Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere; Freeze/Thaw (Cross-Engine Bytecode↔Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere
- *Session* 🔶 — DomainSession (call_func · Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere; DomainSession (begin_pump · Cranelift): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere

**execs another image (exec_module)**
- *Freeze/Thaw* 🔶 — Freeze/Thaw (DomainSession): exec_module replaces the session image during frame 0 so frame 1 cannot re-enter the pre-exec entry signature
- *Session* ⛔ — DomainSession (call_func · Coop): exec_module replaces the session image during frame 0 so frame 1 cannot re-enter the pre-exec entry signature; DomainSession (begin_pump · Coop): exec_module replaces the session image during frame 0 so frame 1 cannot re-enter the pre-exec entry signature; DomainSession (call_func · Parallel): exec_module replaces the session image during frame 0 so frame 1 cannot re-enter the pre-exec entry signature; DomainSession (begin_pump · Parallel): exec_module replaces the session image during frame 0 so frame 1 cannot re-enter the pre-exec entry signature; DomainSession (call_func · Cranelift): exec_module replaces the session image during frame 0 so frame 1 cannot re-enter the pre-exec entry signature; DomainSession (begin_pump · Cranelift): exec_module replaces the session image during frame 0 so frame 1 cannot re-enter the pre-exec entry signature

**makes a call a pool thread answers**
- *Freeze/Thaw* 🔶 — Freeze/Thaw (Browser + wasm-JIT): single-threaded wasm32 has no OS thread pool; browser async host work uses HostAnswered (DeclaredCapHub) or Web Workers

**maps a shared region (§13)**
- *Cranelift* 🔶 — Cranelift JIT: Full for OS shared-memory objects (new_runtime_shared_region); software-only regions answer -EINVAL on Cranelift
- *Held* 🔶 — Held (CoopPump · Cranelift): Full for OS shared-memory objects (new_runtime_shared_region); software-only regions answer -EINVAL on Cranelift
- *Freeze/Thaw* 🔶 — Freeze/Thaw (Cranelift): Full for OS shared-memory objects (new_runtime_shared_region); software-only regions answer -EINVAL on Cranelift; Freeze/Thaw (Cross-Engine Bytecode↔Cranelift): Full for OS shared-memory objects (new_runtime_shared_region); software-only regions answer -EINVAL on Cranelift
- *Session* 🔶 — DomainSession (call_func · Cranelift): Full for OS shared-memory objects (new_runtime_shared_region); software-only regions answer -EINVAL on Cranelift; DomainSession (begin_pump · Cranelift): Full for OS shared-memory objects (new_runtime_shared_region); software-only regions answer -EINVAL on Cranelift

## 3. Mode compositions

Explicit orthogonal mode combinations, with `passed / total` probe counts derived mechanically from the same conformance runners (no hand-maintained `config_exception` prose).

| composition | status | probes | notes |
|----|:----:|:----:|-------|
| Freeze → Thaw · Bytecode Coop | ✅ | 14/14 |  |
| Freeze → Thaw · Bytecode Parallel | ✅ | 14/14 |  |
| Freeze → Thaw · Cranelift | 🔶 | 14/14 | spawns threads, runs fibers, spawns a child domain (§14), forks itself (clone_caller): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere; maps a shared region (§13): Full for OS shared-memory objects (new_runtime_shared_region); software-only regions answer -EINVAL on Cranelift |
| Freeze → Thaw · Cross-Engine (Bytecode ↔ Cranelift) | 🔶 | 14/14 | spawns threads, runs fibers, spawns a child domain (§14), forks itself (clone_caller): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere; maps a shared region (§13): Full for OS shared-memory objects (new_runtime_shared_region); software-only regions answer -EINVAL on Cranelift |
| Freeze → Thaw · Held (CoopPump) | ✅ | 14/14 |  |
| Freeze → Thaw · Debugger (RuntimeDebugSession) | ✅ | 14/14 |  |
| Freeze → Thaw · DomainSession | 🔶 | 13/14 | execs another image (exec_module): exec_module replaces the session image during frame 0 so frame 1 cannot re-enter the pre-exec entry signature |
| Freeze → Thaw · Browser + wasm-JIT | 🔶 | 13/14 | makes a call a pool thread answers: single-threaded wasm32 has no OS thread pool; browser async host work uses HostAnswered (DeclaredCapHub) or Web Workers |
| Debugger (Forward + Reverse) · Bytecode Coop | ✅ | 14/14 |  |
| Debugger (Live-Attach) · Frozen Cranelift → Bytecode | ✅ | 1/1 | Cranelift freezes mid-run → RuntimeDebugSession::from_artifact_bytes attaches, steps backward, and resumes (#3344) |
| Held (CoopPump) · Bytecode Coop & Parallel | ✅ | 28/28 |  |
| Held · Cranelift | 🔶 | 14/14 | spawns threads, runs fibers, spawns a child domain (§14), forks itself (clone_caller): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere; maps a shared region (§13): Full for OS shared-memory objects (new_runtime_shared_region); software-only regions answer -EINVAL on Cranelift |
| Held (CoopPump) · Browser & wasm-JIT | 🔶 | 26/28 | makes a call a pool thread answers: single-threaded wasm32 has no OS thread pool; browser async host work uses HostAnswered (DeclaredCapHub) or Web Workers; runs identically with wasm-JIT armed; non-leaf cap/concurrency ops fold to Engine::Bytecode (DESIGN §3) (11 mechanics); grows its window, maps a shared region (§13): memory/data plane runs natively emitted through SoftMMU PTEs (#3446); only AddressSpace/SharedRegion cap syscalls outline-bounce to Engine::Bytecode |
| DomainSession · One-shot & Held | 🔶 | 26/28 | execs another image (exec_module): exec_module replaces the session image during frame 0 so frame 1 cannot re-enter the pre-exec entry signature |
| DomainSession · Bytecode Parallel & Cranelift | 🔶 | 52/56 | execs another image (exec_module): exec_module replaces the session image during frame 0 so frame 1 cannot re-enter the pre-exec entry signature; spawns threads, runs fibers, spawns a child domain (§14), forks itself (clone_caller): Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines elsewhere; maps a shared region (§13): Full for OS shared-memory objects (new_runtime_shared_region); software-only regions answer -EINVAL on Cranelift |
| Warm Snapshot · Browser & wasm-JIT | 🔶 | 12/14 | execs another image (exec_module): exec_module replaces the session image during frame 0 so frame 1 cannot re-enter the pre-exec entry signature; makes a call a pool thread answers: single-threaded wasm32 has no OS thread pool; browser async host work uses HostAnswered (DeclaredCapHub) or Web Workers |

## Conformance runners

### Native (`crates/temen-parity/tests/compat_conformance.rs` · Linux / macOS / Windows)

- **Coop (Bytecode)**
- **Parallel (Bytecode)**
- **Cranelift JIT**
- **Held (CoopPump · Coop)**
- **Held (CoopPump · Parallel)**
- **Held (CoopPump · Cranelift)**
- **Freeze/Thaw (Bytecode Coop)**
- **Freeze/Thaw (Bytecode Parallel)**
- **Freeze/Thaw (Cranelift)**
- **Freeze/Thaw (Cross-Engine Bytecode↔Cranelift)**
- **Freeze/Thaw (Held CoopPump)**
- **Freeze/Thaw (Debugger Live-Attach)**
- **Freeze/Thaw (DomainSession)**
- **Debugger (RuntimeDebugSession)**
- **DomainSession (call_func · Coop)**
- **DomainSession (begin_pump · Coop)**
- **DomainSession (call_func · Parallel)**
- **DomainSession (begin_pump · Parallel)**
- **DomainSession (call_func · Cranelift)**
- **DomainSession (begin_pump · Cranelift)**

### Browser (`browser/src/compat_runner.rs` · wasm32 Node / Chromium / wasmi)

- **Browser (wasm32 CoopPump)**
- **Browser + wasm-JIT (TierUpConfig)**
- **Freeze/Thaw (Browser + wasm-JIT)**
- **Warm Snapshot (Browser DomainSession)**

