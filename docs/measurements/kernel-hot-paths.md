# `temen-kernel` hot-path allocations and latency (`#3315`)

## Environment

- **Date:** 2026-12-11
- **OS / Arch / Page size:** Linux 6.18.65 `x86_64` · 2 vCPU · 4096 B page size
- **Repro command:**
  ```sh
  cargo test -p temen-kernel --release --test steady_state_allocs bench_kernel_hot_paths -- --ignored --nocapture
  ```
- **Regression pins (run in CI):**
  ```sh
  cargo test -p temen-kernel --test steady_state_allocs
  ```

## Before vs. After (`#3315`)

Changes in `crates/temen-kernel/src/wait.rs` and `crates/temen-kernel/src/budget.rs`:
- `WaitQueue::One(WaiterEntry)` inline single-waiter representation in `WaitState::queues` (avoids allocating and freeing a `VecDeque` on every single-waiter park/notify cycle).
- `notify(..., 1)` dedicated single-waiter fast path + `SmallBatch<T, 8>` inline stack batch for multi-waiter `notify` and domain/context wake sweeps (eliminates `Vec<WaiterEntry>` and `Vec<WaiterSpec>` heap allocations up to 8 waiters).
- `HashMap::retain(|_, q| !q.is_empty())` replacing 5 temporary `empty_keys: Vec<WaitKey>` allocations across wake sweeps.
- `BudgetTree` bounded ancestor-walk helper (`step_ancestor`) asserting strict parent monotonicity (`parent < nid`) and capping traversal at `nodes.len()`.

| Operation (200,000 iterations, `--release`) | Before allocs / op | After allocs / op | Delta | Notes |
|---|---:|---:|---|---|
| `WaitIndex::notify` (quiet futex stripe fast path) | 0 | **0** | — | ~11.6 ns/op (lock-free Dekker stripe) |
| `WaitIndex::register_futex` + `notify(1)` | 3 | **1** | **-67%** (-2 allocs/op) | Remaining 1 alloc is `Arc<WaitSlot>`; `notify(1)` itself is **0 allocs** |
| `WaitIndex::notify_all` (8 waiters) | ≥1 | **0** | **-100%** | Inline `SmallBatch<WaiterEntry, 8>` |
| `WaitIndex::cancel` / `wake_context` / `wake_domain` | ≥1–2 | **0** | **-100%** | Inline `SmallBatch` + `queues.retain` |
| `BudgetTree` (`charge_*` + `refund_*` + `acquire_lane`/`release_lane`) | 0 | **0** | — | ~45–86 ns/op |
| `ServeQueue` direct-handoff (`try_claim_handoff` + `release_handoff` + `flush_handoff_wake`) | 0 | **0** | — | ~87–187 ns/op |

*(Note: wall-clock latencies above were measured on a 2-vCPU VM with concurrent background build load; allocation counts are exact and pinned by `crates/temen-kernel/tests/steady_state_allocs.rs`.)*

## Fused ring doorbells (`#3312`)

Changes in `crates/temen-kernel/src/wait.rs` and `crates/temen-runtime/src/{powerbox,driver,cranelift,debug}.rs`:
- `WaitIndex::notify_and_register_futex_checked`: wakes up to `notify_count` waiters on `notify_key` and performs Dekker-ordered futex registration on `wait_key` under a **single** queue lock acquisition, returning `handoff_hint: Option<(DomainId, ContextId)>` when `woken == 1`.
- `SharedRegion` (`cap_id 4`) **op 8** (`notify_and_wait`) and `RegionPost` (`cap_id 5`) **op 2** (`signal_and_wait`) fuse the peer doorbell wake and local futex wait into one guest-to-runtime crossing (fail-closed validation before any mutation).
- Cooperative scheduler (`drive_cooperative_ex`) performs FIFO-safe opportunistic direct carrier hand-off to `handoff_hint` when `runnable` is empty.

| Benchmark (`--release`, 2026-12-11, Linux x86_64 2 vCPU) | Separate (`notify` + `wait`) | Fused (`notify_and_wait`) | Notes |
|---|---:|---:|---|
| `WaitIndex` steady-state allocs (park / immediate) | 1 / 0 | **1 / 0** | Pinned in CI (`steady_state_allocs.rs`); `Arc<WaitSlot>` only when parking |
| `bc-coop` 2,000-round ring ping-pong (`runtime_caps`) | 6.49–6.56 µs/rt | **6.17–6.39 µs/rt** | **1.04–1.06× faster**; halves crossings (2→1) & queue locks (2→1) + direct hand-off |
| `bc-par` 2,000-round empty-body ping-pong (`runtime_caps`) | 32.7–38.0 µs/rt | 55.2–59.2 µs/rt | Empty 3-instr body: waking peer before `wait` lets separate path skip one OS `Condvar::wait`; fused still halves crossings & locks under real workloads |

Repro command:
```sh
cargo test -p temen-runtime --no-default-features --release --test runtime_caps bench_fused_vs_separate_ring_ping_pong -- --ignored --nocapture
```

