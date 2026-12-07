//! Differential interp↔JIT tests for §12 **threads** (`thread.spawn`/`thread.join`).
//!
//! The JIT runs each spawned vCPU as a **real 1:1 OS thread** (`os_thread_rt`), all sharing the one
//! `Arc<Region>` window (hardware atomics + the condvar futex). For programs whose result is
//! interleaving-invariant (the ones below), the interp↔JIT differential oracle applies directly: the
//! JIT must produce exactly what the reference interpreter (M:N executor) does.
//!
//! The JIT thread/fiber runtime exists on x86-64 unix, aarch64 unix, and x86-64 Windows today
//! (`temen_fiber::supported()`); elsewhere the JIT bails `Unsupported`, so these tests are gated to it.
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

use temen_kernel::{ContextExit, Limits};
use temen_runtime::{compile_bytecode, compile_cranelift, run, RunConfig, RunMode};
use temen_text::parse_module;
use temen_verify::verify_module;

/// A 4-thread × 100 atomic-increment counter (→ 400), shared by the differential and parallel tests.
const ATOMIC4: &str = "memory 16\n\
    func () -> (i64) {\n\
    block 0 () {\n\
    \x20 v0 = i64.const 0\n\
    \x20 br 1(v0)\n\
    }\n\
    block 1 (v1: i64) {\n\
    \x20 v2 = i64.const 4\n\
    \x20 v3 = i64.lt_u v1 v2\n\
    \x20 br_if v3 2(v1) 3()\n\
    }\n\
    block 2 (v4: i64) {\n\
    \x20 v5 = i64.const 100\n\
    \x20 v6 = thread.spawn 1 v5 v5\n\
    \x20 v7 = i64.const 4\n\
    \x20 v8 = i64.mul v4 v7\n\
    \x20 v9 = i64.const 16400\n\
    \x20 v10 = i64.add v9 v8\n\
    \x20 i32.store v10 v6\n\
    \x20 v11 = i64.const 1\n\
    \x20 v12 = i64.add v4 v11\n\
    \x20 br 1(v12)\n\
    }\n\
    block 3 () {\n\
    \x20 v13 = i64.const 0\n\
    \x20 br 4(v13)\n\
    }\n\
    block 4 (v14: i64) {\n\
    \x20 v15 = i64.const 4\n\
    \x20 v16 = i64.lt_u v14 v15\n\
    \x20 br_if v16 5(v14) 6()\n\
    }\n\
    block 5 (v17: i64) {\n\
    \x20 v18 = i64.const 4\n\
    \x20 v19 = i64.mul v17 v18\n\
    \x20 v20 = i64.const 16400\n\
    \x20 v21 = i64.add v20 v19\n\
    \x20 v22 = i32.load v21\n\
    \x20 v23_st, v23 = thread.join v22\n\
    \x20 v24 = i64.const 1\n\
    \x20 v25 = i64.add v17 v24\n\
    \x20 br 4(v25)\n\
    }\n\
    block 6 () {\n\
    \x20 v26 = i64.const 16384\n\
    \x20 v27 = i64.atomic.load v26\n\
    \x20 return v27\n\
      }\n\
    }\n\
    func (i64, i64) -> (i64) {\n\
    block 0 (vsp: i64, v0: i64) {\n\
    \x20 br 1(v0)\n\
    }\n\
    block 1 (v1: i64) {\n\
    \x20 v2 = i64.const 0\n\
    \x20 v3 = i64.eq v1 v2\n\
    \x20 br_if v3 3() 2(v1)\n\
    }\n\
    block 2 (v4: i64) {\n\
    \x20 v5 = i64.const 16384\n\
    \x20 v6 = i64.const 1\n\
    \x20 v7 = i64.atomic.rmw.add v5 v6\n\
    \x20 v8 = i64.const -1\n\
    \x20 v9 = i64.add v4 v8\n\
    \x20 br 1(v9)\n\
    }\n\
    block 3 () {\n\
    \x20 v10 = i64.const 0\n\
    \x20 return v10\n\
      }\n\
    }\n";

fn run_engine(eng: temen_runtime::Engine, mode: RunMode) -> ContextExit {
    let cfg = RunConfig {
        mode,
        limits: Limits {
            fuel: 100_000_000,
            ..Limits::default()
        },
        ..RunConfig::default()
    };
    run(eng, 0, &[], cfg).exit
}

fn assert_jit_matches_bytecode(src: &str) -> ContextExit {
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e:?}\n{src}"));
    verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}\n{src}"));
    let bc = compile_bytecode(&m).expect("compile bytecode");
    let coop = run_engine(bc.clone(), RunMode::Cooperative);
    let par = run_engine(bc, RunMode::Parallel);
    assert_eq!(coop, par, "coop vs parallel bytecode disagree\n{src}");
    let jit = compile_cranelift(&m).expect("compile cranelift");
    let cl = run_engine(jit, RunMode::Parallel);
    assert_eq!(coop, cl, "bytecode vs cranelift disagree\n{src}");
    coop
}

/// Spawn three worker threads that each just return their argument; the root joins all three and sums
/// the results (10 + 20 + 30 = 60). No shared memory — exercises spawn/join + result delivery.
#[test]
fn thread_spawn_join_sums_results() {
    let src = "func () -> (i64) {\n\
        block 0 () {\n\
        \x20 v0 = i64.const 0\n\
        \x20 v1 = i64.const 10\n\
        \x20 v2 = thread.spawn 1 v0 v1\n\
        \x20 v3 = i64.const 20\n\
        \x20 v4 = thread.spawn 1 v0 v3\n\
        \x20 v5 = i64.const 30\n\
        \x20 v6 = thread.spawn 1 v0 v5\n\
        \x20 v7_st, v7 = thread.join v2\n\
        \x20 v8_st, v8 = thread.join v4\n\
        \x20 v9_st, v9 = thread.join v6\n\
        \x20 v10 = i64.add v7 v8\n\
        \x20 v11 = i64.add v10 v9\n\
        \x20 return v11\n\
          }\n\
        }\n\
        func (i64, i64) -> (i64) {\n\
        block 0 (v0: i64, v1: i64) {\n\
        \x20 return v1\n\
          }\n\
        }\n";
    assert_eq!(
        assert_jit_matches_bytecode(src),
        ContextExit::Returned(vec![60])
    );
}

/// Four worker threads each `atomic.rmw.add` a shared counter 100×; the total is exactly 400 on every
/// interleaving (a non-atomic RMW would lose updates). Layout (above the #1094 NULL guard): `mem[16384]`
/// i64 counter, `mem[16400+4i]` i32 handle of worker `i`.
#[test]
fn thread_atomic_counter() {
    assert_eq!(
        assert_jit_matches_bytecode(ATOMIC4),
        ContextExit::Returned(vec![400])
    );
}

/// **Real multi-core execution.** The same counter with four vCPUs on real OS threads contending on
/// the shared counter via hardware atomics. The total is exactly 400 every run.
#[test]
fn thread_parallel_atomic_counter() {
    let m = parse_module(ATOMIC4).expect("parse");
    verify_module(&m).expect("verify");
    let jit = compile_cranelift(&m).expect("compile cranelift");
    for _ in 0..40 {
        assert_eq!(
            run_engine(jit.clone(), RunMode::Parallel),
            ContextExit::Returned(vec![400]),
            "parallel total wrong"
        );
    }
}

/// Futex handoff: the producer writes a payload to `mem[16392]`, spawns a consumer that `atomic.wait`s on
/// the flag at `mem[16384]` (above the #1094 NULL guard), then sets the flag (release) and notifies; the consumer returns the payload
/// it reads. On every interleaving the result is the written payload — exercising `atomic.wait` /
/// `atomic.notify` end to end.
const FUTEX: &str = "memory 16\n\
    func () -> (i64) {\n\
    block 0 () {\n\
    \x20 v0 = i64.const 16392\n\
    \x20 v1 = i64.const 987654\n\
    \x20 i64.atomic.store v0 v1\n\
    \x20 v2 = i64.const 0\n\
    \x20 v3 = thread.spawn 1 v2 v2\n\
    \x20 v4 = i64.const 16384\n\
    \x20 v5 = i32.const 1\n\
    \x20 i32.atomic.store v4 v5\n\
    \x20 v6 = i64.const 16384\n\
    \x20 v7 = i32.const 1\n\
    \x20 v8 = atomic.notify v6 v7\n\
    \x20 v9_st, v9 = thread.join v3\n\
    \x20 return v9\n\
      }\n\
    }\n\
    func (i64, i64) -> (i64) {\n\
    block 0 (vsp: i64, v0: i64) {\n\
    \x20 v1 = i64.const 16384\n\
    \x20 v2 = i32.const 0\n\
    \x20 v3 = i64.const 1000000000\n\
    \x20 v4 = i32.atomic.wait v1 v2 v3\n\
    \x20 v5 = i64.const 16392\n\
    \x20 v6 = i64.atomic.load v5\n\
    \x20 return v6\n\
      }\n\
    }\n";

#[test]
fn thread_futex_handoff() {
    assert_eq!(
        assert_jit_matches_bytecode(FUTEX),
        ContextExit::Returned(vec![987654])
    );
}

/// The futex handoff with real parallel vCPUs: the consumer genuinely parks on `atomic.wait` (on its
/// own OS thread, possibly before the producer sets the flag) and is woken by the producer's
/// `atomic.notify` — the real block→notify path. The result is the payload (987654) every run.
#[test]
fn thread_parallel_futex_handoff() {
    let m = parse_module(FUTEX).expect("parse");
    verify_module(&m).expect("verify");
    let jit = compile_cranelift(&m).expect("compile cranelift");
    for _ in 0..40 {
        assert_eq!(
            run_engine(jit.clone(), RunMode::Parallel),
            ContextExit::Returned(vec![987654]),
            "parallel futex payload wrong"
        );
    }
}

/// **Fibers + threads in one module** (the closed gap): a worker thread internally drives a generator
/// fiber. `main` spawns the worker with arg 5; the worker `cont.new`s a generator (func 2), resumes it
/// (it `suspend`s 42), and returns 42 + 5 = 47; `main` joins → 47.
#[test]
fn thread_with_fiber_inside() {
    let src = "func () -> (i64) {\n\
        block 0 () {\n\
        \x20 v0 = i64.const 0\n\
        \x20 v1 = i64.const 5\n\
        \x20 v2 = thread.spawn 1 v0 v1\n\
        \x20 v3_st, v3 = thread.join v2\n\
        \x20 return v3\n\
          }\n\
        }\n\
        func (i64, i64) -> (i64) {\n\
        block 0 (vsp: i64, varg: i64) {\n\
        \x20 v0 = ref.func 2\n\
        \x20 v1 = i64.const 0\n\
        \x20 v2 = cont.new v0 v1\n\
        \x20 v3 = i64.const 0\n\
        \x20 v4, v5 = cont.resume v2 v3\n\
        \x20 v6 = i64.add v5 varg\n\
        \x20 return v6\n\
          }\n\
        }\n\
        func (i64, i64) -> (i64) {\n\
        block 0 (vsp: i64, varg: i64) {\n\
        \x20 v0 = i64.const 42\n\
        \x20 v1 = suspend v0\n\
        \x20 v2 = i64.const 0\n\
        \x20 return v2\n\
          }\n\
        }\n";
    assert_eq!(
        assert_jit_matches_bytecode(src),
        ContextExit::Returned(vec![47])
    );
}

/// Fibers + threads on the **parallel** pool: four worker threads each drive their own generator fiber
/// (each returns `iters + 42` where the fiber yields 42) and `main` sums the joins.
#[test]
fn thread_parallel_with_fibers() {
    let src = "memory 16\n\
        func () -> (i64) {\n\
        block 0 () {\n\
        \x20 v0 = i64.const 0\n\
        \x20 br 1(v0)\n\
        }\n\
        block 1 (v1: i64) {\n\
        \x20 v2 = i64.const 4\n\
        \x20 v3 = i64.lt_u v1 v2\n\
        \x20 br_if v3 2(v1) 3()\n\
        }\n\
        block 2 (v4: i64) {\n\
        \x20 v5 = i64.const 10\n\
        \x20 v6 = i64.mul v4 v5\n\
        \x20 v7 = thread.spawn 1 v4 v6\n\
        \x20 v8 = i64.const 4\n\
        \x20 v9 = i64.mul v4 v8\n\
        \x20 v10 = i64.const 16400\n\
        \x20 v11 = i64.add v10 v9\n\
        \x20 i32.store v11 v7\n\
        \x20 v12 = i64.const 1\n\
        \x20 v13 = i64.add v4 v12\n\
        \x20 br 1(v13)\n\
        }\n\
        block 3 () {\n\
        \x20 v14 = i64.const 0\n\
        \x20 br 4(v14, v14)\n\
        }\n\
        block 4 (v15: i64, v16: i64) {\n\
        \x20 v17 = i64.const 4\n\
        \x20 v18 = i64.lt_u v15 v17\n\
        \x20 br_if v18 5(v15, v16) 6(v16)\n\
        }\n\
        block 5 (v19: i64, v20: i64) {\n\
        \x20 v21 = i64.const 4\n\
        \x20 v22 = i64.mul v19 v21\n\
        \x20 v23 = i64.const 16400\n\
        \x20 v24 = i64.add v23 v22\n\
        \x20 v25 = i32.load v24\n\
        \x20 v26_st, v26 = thread.join v25\n\
        \x20 v27 = i64.add v20 v26\n\
        \x20 v28 = i64.const 1\n\
        \x20 v29 = i64.add v19 v28\n\
        \x20 br 4(v29, v27)\n\
        }\n\
        block 6 (v30: i64) {\n\
        \x20 return v30\n\
          }\n\
        }\n\
        func (i64, i64) -> (i64) {\n\
        block 0 (vsp: i64, varg: i64) {\n\
        \x20 v0 = ref.func 2\n\
        \x20 v1 = i64.const 0\n\
        \x20 v2 = cont.new v0 v1\n\
        \x20 v3 = i64.const 0\n\
        \x20 v4, v5 = cont.resume v2 v3\n\
        \x20 v6 = i64.add v5 varg\n\
        \x20 return v6\n\
          }\n\
        }\n\
        func (i64, i64) -> (i64) {\n\
        block 0 (vsp: i64, varg: i64) {\n\
        \x20 v0 = i64.const 42\n\
        \x20 v1 = suspend v0\n\
        \x20 v2 = i64.const 0\n\
        \x20 return v2\n\
          }\n\
        }\n";
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    let jit = compile_cranelift(&m).expect("compile cranelift");
    // Σ over i in 0..4 of (i*10 + 42) = (0+10+20+30) + 4*42 = 60 + 168 = 228.
    for _ in 0..40 {
        assert_eq!(
            run_engine(jit.clone(), RunMode::Parallel),
            ContextExit::Returned(vec![228]),
            "parallel fiber+thread sum wrong"
        );
    }
    assert_eq!(
        assert_jit_matches_bytecode(src),
        ContextExit::Returned(vec![228])
    );
}

/// Joining the same handle twice finds it spent the second time → status `-EBADF` (#2667), on both
/// backends.
#[test]
fn thread_double_join_is_spent() {
    let src = "func () -> (i64) {\n\
        block 0 () {\n\
        \x20 v0 = i64.const 0\n\
        \x20 v1 = i64.const 7\n\
        \x20 v2 = thread.spawn 1 v0 v1\n\
        \x20 v3_st, v3 = thread.join v2\n\
        \x20 v4_st, v4 = thread.join v2\n\
        \x20 return v4_st\n\
          }\n\
        }\n\
        func (i64, i64) -> (i64) {\n\
        block 0 (v0: i64, v1: i64) {\n\
        \x20 return v1\n\
          }\n\
        }\n";
    assert_eq!(
        assert_jit_matches_bytecode(src),
        ContextExit::Returned(vec![temen_ir::errno::EBADF])
    );
}

/// **The fiber handle namespace is domain-wide on both backends (D57 3b-ii).**
#[test]
fn fiber_namespace_is_domain_wide() {
    let src = "func () -> (i64) {\n\
        block 0 () {\n\
        \x20 v0 = ref.func 2\n\
        \x20 v1 = i64.const 0\n\
        \x20 v2 = cont.new v0 v1\n\
        \x20 v3 = thread.spawn 1 v1 v1\n\
        \x20 v4_st, v4 = thread.join v3\n\
        \x20 v5 = i64.const 7\n\
        \x20 v6, v7 = cont.resume v2 v5\n\
        \x20 v8 = i64.const 100\n\
        \x20 v9 = i64.mul v4 v8\n\
        \x20 v10 = i64.add v9 v7\n\
        \x20 v11 = i64.add v10 v2\n\
        \x20 return v11\n\
          }\n\
        }\n\
        func (i64, i64) -> (i64) {\n\
        block 0 (vsp: i64, varg: i64) {\n\
        \x20 v0 = ref.func 2\n\
        \x20 v1 = cont.new v0 vsp\n\
        \x20 v2 = i64.const 1\n\
        \x20 v3, v4 = cont.resume v1 v2\n\
        \x20 v5 = i64.const 42\n\
        \x20 v6 = i64.sub v4 v5\n\
        \x20 v7 = i64.add v1 v6\n\
        \x20 return v7\n\
          }\n\
        }\n\
        func (i64, i64) -> (i64) {\n\
        block 0 (vsp: i64, varg: i64) {\n\
        \x20 v0 = i64.const 41\n\
        \x20 v1 = i64.add varg v0\n\
        \x20 return v1\n\
          }\n\
        }\n";
    assert_eq!(
        assert_jit_matches_bytecode(src),
        ContextExit::Returned(vec![148])
    );
}

/// **Stackful fiber migration, differentially (D57 3c — the headline).**
#[test]
fn fiber_suspended_on_root_migrates_to_spawned_vcpu() {
    let src = "func () -> (i64) {\n\
        block 0 () {\n\
        \x20 v0 = ref.func 2\n\
        \x20 v1 = i64.const 4096\n\
        \x20 v2 = cont.new v0 v1\n\
        \x20 v3 = i64.const 5\n\
        \x20 v4, v5 = cont.resume v2 v3\n\
        \x20 v6 = thread.spawn 1 v2 v2\n\
        \x20 v7_st, v7 = thread.join v6\n\
        \x20 return v7\n\
          }\n\
        }\n\
        func (i64, i64) -> (i64) {\n\
        block 0 (vsp: i64, varg: i64) {\n\
        \x20 v0 = i64.const 7\n\
        \x20 v1, v2 = cont.resume varg v0\n\
        \x20 return v2\n\
          }\n\
        }\n\
        func (i64, i64) -> (i64) {\n\
        block 0 (vsp: i64, varg: i64) {\n\
        \x20 v0 = suspend varg\n\
        \x20 v1 = i64.const 10\n\
        \x20 v2 = i64.mul v0 v1\n\
        \x20 v3 = i64.add v2 varg\n\
        \x20 return v3\n\
          }\n\
        }\n";
    assert_eq!(
        assert_jit_matches_bytecode(src),
        ContextExit::Returned(vec![75])
    );
}

/// **Concurrent steal stress (the D57 3c empirical net, layer 5).**
#[test]
fn concurrent_fiber_steal_stress() {
    let worker = |idx_addr: u64| -> String {
        format!(
            "func (i64, i64) -> (i64) {{\n\
             block 0 (v0: i64, v1: i64) {{\n\
             \x20 br 1()\n\
             }}\n\
             block 1 () {{\n\
             \x20 v2 = i64.const {idx_addr}\n\
             \x20 v3 = i32.const 1\n\
             \x20 v4 = i32.atomic.rmw.add v2 v3\n\
             \x20 v5 = i32.const 16\n\
             \x20 v6 = i32.lt_u v4 v5\n\
             \x20 br_if v6 2(v4) 3()\n\
             }}\n\
             block 2 (v7: i32) {{\n\
             \x20 v8 = i64.extend_i32_u v7\n\
             \x20 v9 = i64.const 8\n\
             \x20 v10 = i64.mul v8 v9\n\
             \x20 v11 = i64.const 16896\n\
             \x20 v12 = i64.add v11 v10\n\
             \x20 v13 = i64.load v12\n\
             \x20 v14 = i64.const 0\n\
             \x20 v15, v16 = cont.resume v13 v14\n\
             \x20 v17 = i64.const 16512\n\
             \x20 v18 = i64.atomic.rmw.add v17 v16\n\
             \x20 br 1()\n\
             }}\n\
             block 3 () {{\n\
             \x20 v19 = i64.const 0\n\
             \x20 return v19\n\
               }}\n\
             }}\n"
        )
    };
    let mut root = String::from(
        "memory 16\n\
         func () -> (i64) {\n\
         block 0 () {\n\
         \x20 v0 = i64.const 0\n\
         \x20 br 1(v0)\n\
         }\n\
         block 1 (v1: i64) {\n\
         \x20 v2 = i64.const 16\n\
         \x20 v3 = i64.lt_u v1 v2\n\
         \x20 br_if v3 2(v1) 3()\n\
         }\n\
         block 2 (v4: i64) {\n\
         \x20 v5 = ref.func 3\n\
         \x20 v6 = cont.new v5 v4\n\
         \x20 v7 = i64.const 8\n\
         \x20 v8 = i64.mul v4 v7\n\
         \x20 v9 = i64.const 16896\n\
         \x20 v10 = i64.add v9 v8\n\
         \x20 i64.store v10 v6\n\
         \x20 v11 = i64.const 1\n\
         \x20 v12 = i64.add v4 v11\n\
         \x20 br 1(v12)\n\
         }\n\
         block 3 () {\n",
    );
    let mut v = 13;
    for r in 1..=2u32 {
        for w in 0..4 {
            root.push_str(&format!(
                "\x20 v{a} = i64.const 0\n\
                 \x20 v{b} = thread.spawn {r} v{a} v{a}\n\
                 \x20 v{c} = i64.const {addr}\n\
                 \x20 i32.store v{c} v{b}\n",
                a = v,
                b = v + 1,
                c = v + 2,
                addr = 16640 + (r as u64 - 1) * 16 + w * 4,
            ));
            v += 3;
        }
        for w in 0..4 {
            root.push_str(&format!(
                "\x20 v{a} = i64.const {addr}\n\
                 \x20 v{b} = i32.load v{a}\n\
                 \x20 v{c}_st, v{c} = thread.join v{b}\n",
                a = v,
                b = v + 1,
                c = v + 2,
                addr = 16640 + (r as u64 - 1) * 16 + w * 4,
            ));
            v += 3;
        }
    }
    root.push_str(&format!(
        "\x20 v{a} = i64.const 16512\n\
         \x20 v{b} = i64.atomic.load v{a}\n\
         \x20 return v{b}\n\
         \x20 }}\n\
         }}\n",
        a = v,
        b = v + 1,
    ));
    root.push_str(&worker(16400));
    root.push_str(&worker(16404));
    root.push_str(
        "func (i64, i64) -> (i64) {\n\
         block 0 (v0: i64, v1: i64) {\n\
         \x20 v2 = i64.const 3\n\
         \x20 v3 = i64.mul v0 v2\n\
         \x20 v4 = i64.const 1\n\
         \x20 v5 = i64.add v3 v4\n\
         \x20 v6 = suspend v5\n\
         \x20 v7 = i64.const 7\n\
         \x20 v8 = i64.mul v0 v7\n\
         \x20 v9 = i64.const 2\n\
         \x20 v10 = i64.add v8 v9\n\
         \x20 return v10\n\
           }\n\
         }\n",
    );
    let m = parse_module(&root).unwrap_or_else(|e| panic!("parse: {e:?}\n{root}"));
    verify_module(&m).expect("verify");
    let jit = compile_cranelift(&m).expect("compile cranelift");
    // Σ over id in 0..16 of (3·id+1) + (7·id+2) = 10·(0+…+15) + 3·16 = 1200 + 48 = 1248.
    let reps = if cfg!(windows) { 10 } else { 30 };
    for _ in 0..reps {
        assert_eq!(
            run_engine(jit.clone(), RunMode::Parallel),
            ContextExit::Returned(vec![1248]),
            "steal-stress sum wrong"
        );
    }
    assert_eq!(
        assert_jit_matches_bytecode(&root),
        ContextExit::Returned(vec![1248])
    );
}
