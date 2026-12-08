# Architecture — crate map

Where everything lives, what each crate does, and — the column that matters most —
whether it is part of the **escape-TCB**: the code that must be correct for the
"verified ⇒ cannot escape" claim to hold (`DESIGN.md` §2a). Everything not marked
escape-TCB is either untrusted input that gets re-verified (the frontends), held to
the parity invariant by differential testing (the backends), or ordinary host
tooling.

Section references (§) point into [`DESIGN.md`](DESIGN.md); D-numbers are its
Decision Log. Per-subsystem docs (`WASM.md`, `LLVM.md`, `BROWSER.md`, …) are linked
from the rows that have them.

| Crate | Role | TCB? |
|---|---|---|
| `temen-ir` | Core IR: block-local typed SSA over a CFG (§3a/§3b) | escape-TCB |
| `temen-mask` | Confinement bounds — the isolated, separately-fuzzed unit (§4, I1) | escape-TCB |
| `temen-mem` | Shared guest-memory substrate (§12/§13) — owns guest-memory `unsafe` behind a safe API (audited in isolation, like `temen-mask`), including `wasm_foreign` (the wasm32 foreign-window minting & indirect-table seam encapsulated out of `browser/`, `#3211`) | escape-TCB |
| `temen-encode` | Binary encode + **decode** (untrusted-input-facing) (§3a) | escape-TCB |
| `temen-verify` | The verifier — single linear pass, fail-closed, checking D74 dominance certificates (§2a I2/I3/I4; §3b) | escape-TCB |
| `temen-fiber` | Native stack-switch primitive for fibers / green threads (§3d/§6/§12); the lone home for that `unsafe`, tiny and auditable (x86-64 + aarch64 unix, x86-64 Windows) | escape-TCB |
| `temen-interp` | Stateless pure-IR **OpOracle** (~2.8k lines, `#![forbid(unsafe_code)]`) — the differential op/trap/fuel oracle for `temen-bytecode`, `temen-jit`, `temen-wasm-jit`, and `temen-opt` (§3/§18, `#3236`). Carries no `Host`, concurrency, or durability | — (op oracle) |
| `temen-bytecode` | **Bytecode interpreter** (`Engine::Bytecode`, backend 2, `#![forbid(unsafe_code)]`) — flat operand-resolved bytecode compiler & stepper; the portable execution path (native + browser/wasm64) driven by `temen-runtime` | — |
| `temen-jit` | **Cranelift JIT** (`Engine::Cranelift`, backend 3, native speed path) — CLIF lowering through a single `emit_confine` spectre-guard gate (§4), fail-closed x86-64 SysV `CheckedCode` machine-code validator (`#2536`/`#2603`/`#3213`; Windows `#2820` & aarch64 `#2642` tracked), and signal/guard-page plumbing (§9). Driven by `temen-runtime`; by convention bare "JIT" means *this* one | escape-TCB† |
| `temen-wasm-jit` | **wasm-JIT** (`Engine::WasmJit`, backend 4) — emits WebAssembly from the IR so hot compute runs on a wasm engine (§21, `BROWSER.md`); a leaf accelerator under `Engine::Bytecode`, fail-closed to it. Held against `OpOracle` (`tests/differential.rs`) | escape-TCB† |
| `temen-kernel` | **Runtime kernel primitives** (`#![forbid(unsafe_code)]`, Layer 2) — `Domain`, `Context`, `Carrier`, `WaitIndex`, 3-dimension `BudgetTree` + D66 `lanes`, `ServeQueue`, and `DomainControl` (`#3187`). Concurrency protocols exhaustively Loom-checked (`src/loom_tests.rs`) | — |
| `temen-runtime` | **Single runtime kernel** (Layer 2) — drives `Engine::{Bytecode, Cranelift, WasmJit}` across `RunMode::{Cooperative, Parallel}` (`CoopPump`, OS threads / Web Workers), `Powerbox`, §14 children, offers/serve, unified `temen-durable` freeze/thaw, `Moment`, and `RuntimeDebugSession` (`#3187`) | — |
| `temen-text` | Text format ⇄ IR (dev/debug; 1:1 with binary) (§3a) | — |
| `temen-wasm` | **Core-wasm → IR transpiler** — a second frontend (untrusted, re-verified); stack→SSA reconstruction (`WASM.md`) | — |
| `temen-llvm` | **LLVM-bitcode → IR translator** — the AOT LLVM on-ramp (untrusted, re-verified); dominance-SSA → block-args (§20a, D54; `LLVM.md`; workspace-excluded) | — |
| `temen-leng` | **Leng-NIF → IR translator** — the nimony/Nim on-ramp, the fourth frontend (untrusted, re-verified) (`NIM.md` Phase 2) | — |
| `temen-peval` | **Partial evaluator** — semantics-preserving IR→IR optimizer + the first Futamura projection (§20c) | — |
| `temen-durable` | IR→IR **freeze/thaw** transform for durable domains (tooling-tier, +0 TCB; §21, D60; `DURABILITY.md`) | — |
| `temen-snapshot` | Durable-domain **snapshot artifact codec** (depends only on `temen-ir`/`temen-encode`; window image + handle table + identity gate; §21; `DURABILITY.md`) | — |
| `temen-dap` | **Debug Adapter Protocol** server over `temen-runtime::RuntimeDebugSession` (breakpoints/stepping/locals; §19; `DEBUGGING.md`) | — |
| `temen-spec` | The **executable ISA spec** (`SPEC.md`): one machine-readable op table (typing + reference semantics) — the `spec_*` conformance/fuzz oracle the backends and `temen-verify` are checked against (§18) | — (spec oracle) |
| `temen-parity` | The **op × backend parity matrix** (`OPS_PARITY.md`): an exhaustive, wildcard-free classifier over every `Inst`/`Terminator` × the four backends, pinned by a conformance test so a backend that contradicts the manifest fails CI (INVARIANTS #9/#14) | — (parity oracle) |
| `temen-opt` | Generic closed-module **IR→IR optimizer** (SSA construct/destruct, SCCP, memory-access hooks; `OPT.md`, §20a) — the pass library `temen-peval` builds on | — |
| `temen-exec` | Deterministic **`exec` capability** backend + the wasm-safe exec-cap wire protocol (`EXEC.md`) | — (host cap) |
| `temen-fs` | In-memory **`fs` capability** backend + the fs-cap wire protocol | — (host cap) |
| `temen-posix` | A **POSIX personality** delivered as a §7 host capability over `temen-runtime` / `DomainControl` (libc-as-a-capability; `POSIX.md`) | — (host shim) |
| `temen-capi` | The **C ABI** over the `temen-run` embedding surface (`temen.h`; `POWERBOX.md` Phase 5) | — |
| `temen-webgpu` | Headless **WebGPU compute** capability — host holds a real GPU via `wgpu` (`LLVM.md`; workspace-excluded) | — |
| `temen` | Umbrella: pipeline (`assemble`/`load`/`run`) + differential/integration tests | — |
| `temen-run` | Embedding runtime + **`temen-run` CLI**: instantiate with the powerbox, run on `temen-runtime` (`Engine::Cranelift` / `Engine::Bytecode`) | — |
| `browser/` | The **browser platform**: `temen-runtime` + `Engine::Bytecode` compiled to wasm32/wasm64 to run Temen guests client-side, hosting `Engine::WasmJit` for hot compute (`BROWSER.md`). Not a separate backend — `Engine::Bytecode` on a wasm host — with foreign-window minting encapsulated in `temen-mem::wasm_foreign` (`#3211`) | escape-TCB‡ |
| `fuzz/` | cargo-fuzz targets (nightly); mirror the stable smoke fuzz (workspace-excluded) | — |

†`temen-jit` is escape-TCB but, by design (§1), shares Wasmtime's codegen — so unlike
the other TCB crates it *does* take a dependency (Cranelift). The dependency-free rule
covers only the small audit-critical crates (`temen-ir`/`temen-mask`/`temen-encode`/`temen-verify`).

‡`browser/` is escape-TCB **by what it does, not by what it contains**: it holds no lowering and no
verifier, but it is the wasm cdylib boundary where JS-supplied pointers and linear-memory window
slices enter `temen-mem` (`#1191` reproduced through this seam). Stage 3a (`#3211`) moved wasm32
foreign-window minting and indirect function-table dispatch into `temen-mem::wasm_foreign` (zero
function-pointer `transmute`s and zero raw `foreign_mint`/`foreign_release` calls remain in
`browser/`, and `Region::shared` call sites fell from 20 to 2), while `browser/src/` still carries
~380 `unsafe` FFI/cdylib-ABI sites outside the main workspace. Treat the row as a statement of
*where the boundary is* and what remains to audit.

The escape-TCB crates are deliberately **dependency-free** (small, fast to compile,
auditable). The host is Rust; the frontend (`frontend/chibicc`) is C; codegen lowers to
Cranelift (`DESIGN.md` D49 / D36).
