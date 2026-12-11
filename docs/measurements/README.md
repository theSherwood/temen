# Per-mechanism measurement ledger

Short, reproducible micro-measurement cards for core substrate crossings and kernel hot paths
(`#3315`, complementing `bench/` compute suites).

## Procedure

1. Record every entry with: date, commit/PR, CPU/OS/page-size, exact reproduction command, and
   before/after latency + heap-allocation counts.
2. Whenever a change touches `temen-kernel` synchronization (`wait.rs`, `serve.rs`, `budget.rs`),
   `temen-mem` mappings, or `temen-runtime` crossings, re-run the affected measurement and update
   its card in the same PR.
3. Never claim a speedup or zero-allocation property without a measured entry or a counting-allocator
   regression pin.

## Entries

| Mechanism | Card |
|---|---|
| `temen-kernel` hot paths (`WaitIndex`, `BudgetTree`, `ServeQueue` handoff) | [kernel-hot-paths.md](kernel-hot-paths.md) |
