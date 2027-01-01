# `nim_fibers` — Ergonomic Temen Stackful Fibers for Nim (Nimony)

Prototype two-layer fiber library over `temen-leng`'s §12 fiber primitives (`__vm_fiber_new`,
`__vm_fiber_resume`, `__vm_fiber_resume_block`, `__vm_fiber_suspend`, `__vm_fiber_notify`,
`__vm_fiber_ready_pop`).

## Layers

1. **Layer 1 — [`temen_fibers.nim`](temen_fibers.nim) (pure Nim, zero plugin overhead):**
   - Low-level `{.importc: "__vm_fiber_*".}` bindings matching C/LLVM `<temen.h>`.
   - `Task[T]`: owns the guest data stack and ARC-cleaned environment, drives parked fibers via
     `cont.resume.block`, and forwards Nimony `ErrorCode` exceptions across the fiber boundary.
   - `Generator[T]` + `yieldItem[T]` + `for x in gen:`: stackful generators that can yield from
     any nested, uncolored helper proc.
   - `yieldRaw` / `yieldPoint`: preserves `localErr` across cooperative switches.

2. **Layer 2 — [`deps/spawn_fiber.nim`](deps/spawn_fiber.nim) (optional Nimony template plugin):**
   - Rewrites `spawn fn(a, b, ...)` into a typed `Task[T]` with automatic argument/result
     marshalling, `freeEnv` ARC teardown, and `ErrorCode` forwarding.
   - Passes `move(env.f_i)` into `fn` and rejects `(haddr ...)` arguments so `var`/`out`
     caller-stack borrows are rejected at compile time (the same safety rule Nimony enforces
     for `delay(call)`).

## Running

```bash
cargo build --release -p temen-run --example temen_link --bin temen-run
# Put temen-link (symlink to temen_link) and nimony/bin on PATH, then:
nimony t --novalidate --passL:--edge:caps --isMain -o:/tmp/demo.temen crates/temen-run/demos/nim_fibers/demo.nim
target/release/temen-run /tmp/demo.temen --engine bytecode
target/release/temen-run /tmp/demo.temen --engine jit
```

Gated end-to-end on both engines by `crates/temen-leng/tests/nim_e2e.rs`
(`nim_fibers_demo_and_spawn_plugin_run_on_every_engine`).
