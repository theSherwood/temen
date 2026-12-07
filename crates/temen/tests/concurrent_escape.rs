//! **Concurrent escape-oracle** (`DESIGN.md` §4/§18, extended to §12 threads).
//!
//! Byte-compares the final guest window across Parallel Bytecode (software bounds-checked
//! confinement) and Cranelift JIT (native hardware atomics + `mem_base` confinement). A **spawned
//! thread** that accesses an **out-of-window** address must **detect-and-kill** (fault) *identically
//! on both engines* — confinement holds off the root vCPU — while in-window shared accesses from
//! threads stay confined and leave byte-identical windows.
//!
//! Determinism (so the window byte-compare is sound despite nondeterministic scheduling): every
//! shared access is a **commutative** `atomic.rmw.add` (interleaving-invariant final value) or a
//! **disjoint** per-thread plain write; thread handles are kept in SSA values, never the window, so
//! the compared bytes are a pure function of the program, not the schedule or the engine's handle
//! numbering.
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

use temen_kernel::{ContextExit, Trap};
use temen_runtime::{compile_bytecode, compile_cranelift, run, Engine, RunConfig, RunMode};

const WIN: u64 = 65536;
const NULL_GUARD: u64 = temen_ir::POWERBOX_NULL_GUARD;

fn run_capture(eng: Engine, init: &[u8], reserved_log2: Option<u8>) -> (ContextExit, Vec<u8>) {
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        reserved_size_log2: reserved_log2,
        init_mem: Some(init.to_vec()),
        ..RunConfig::default()
    };
    let out = run(eng, 0, &[], cfg);
    let mem = out
        .memory
        .as_ref()
        .expect("window memory")
        .read_vec(NULL_GUARD, WIN - NULL_GUARD)
        .expect("read guarded window");
    (out.exit, mem)
}

/// Run a threaded module on both Parallel Bytecode and Cranelift with `init` seeding the 64 KiB
/// window, join all vCPUs, and return both `[NULL_GUARD, WIN)` final-window snapshots — asserting
/// both ran to completion and agree on the entry result.
fn both_windows_threaded(src: &str, init: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let m = temen::text::parse_module(src).expect("parse");
    temen::verify::verify_module(&m).expect("verify");
    let (bc, bmem) = run_capture(compile_bytecode(&m).expect("bytecode"), init, Some(16));
    let (jo, jmem) = run_capture(compile_cranelift(&m).expect("cranelift"), init, Some(16));
    assert!(
        matches!(bc, ContextExit::Returned(_)),
        "bytecode trapped (concurrent escape?): {bc:?}"
    );
    assert!(
        matches!(jo, ContextExit::Returned(_)),
        "jit did not return (concurrent escape?): {jo:?}"
    );
    assert_eq!(bc, jo, "bytecode and JIT entry results diverge");
    (bmem, jmem)
}

/// Four worker threads each `atomic.rmw.add 1` a shared counter **100×** at an **in-window** address
/// (offset 16392, above the #1094 NULL guard). Confinement must route every one of those 400 atomic
/// accesses *from the spawned threads* to offset 16392 identically on both engines.
#[test]
fn concurrent_atomic_shared_counter_agrees() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = i64.const 100
  v2 = thread.spawn 1 v0 v1
  v3 = thread.spawn 1 v0 v1
  v4 = thread.spawn 1 v0 v1
  v5 = thread.spawn 1 v0 v1
  v6_st, v6 = thread.join v2
  v7_st, v7 = thread.join v3
  v8_st, v8 = thread.join v4
  v9_st, v9 = thread.join v5
  v10 = i64.const 16392
  v11 = i64.atomic.load v10
  return v11
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, v0: i64) {
  br 1(v0)
}
block 1 (v1: i64) {
  v2 = i64.const 0
  v3 = i64.eq v1 v2
  br_if v3 3() 2(v1)
}
block 2 (v4: i64) {
  v5 = i64.const 16392
  v6 = i64.const 1
  v7 = i64.atomic.rmw.add v5 v6
  v8 = i64.const -1
  v9 = i64.add v4 v8
  br 1(v9)
}
block 3 () {
  v10 = i64.const 0
  return v10
  }
}
";
    let init = vec![0u8; WIN as usize];
    let (bmem, jmem) = both_windows_threaded(src, &init);
    assert_eq!(
        bmem, jmem,
        "concurrent escape-oracle: bytecode/JIT windows diverge (thread-context confinement?)"
    );
    // The counter (i64, little-endian 400) at offset 16392 (= index 8 past NULL_GUARD).
    let off = (16392 - NULL_GUARD) as usize;
    let counter = u64::from_le_bytes(bmem[off..off + 8].try_into().unwrap());
    assert_eq!(counter, 400, "shared atomic counter wrong/escaped");
    assert_eq!(
        bmem.iter().filter(|&&b| b != 0).count(),
        2, // 400 = 0x0190 → two non-zero bytes at offsets 16392 and 16393
        "a concurrent access landed outside the shared counter slot"
    );
}

/// Four threads each write a fixed marker (`0xAA`) with a plain (non-atomic) store to its **own**
/// in-window address handed in as `arg`; the four addresses are **disjoint**, so there is no race
/// and the final window is deterministic.
#[test]
fn concurrent_disjoint_plain_stores_confine() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = i64.const 16384
  v2 = thread.spawn 1 v0 v1
  v3 = i64.const 16392
  v4 = thread.spawn 1 v0 v3
  v5 = i64.const 16400
  v6 = thread.spawn 1 v0 v5
  v7 = i64.const 16408
  v8 = thread.spawn 1 v0 v7
  v9_st, v9 = thread.join v2
  v10_st, v10 = thread.join v4
  v11_st, v11 = thread.join v6
  v12_st, v12 = thread.join v8
  v13 = i64.const 0
  return v13
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, v0: i64) {
  v1 = i32.const 170
  i32.store8 v0 v1
  v2 = i64.const 0
  return v2
  }
}
";
    let init = vec![0u8; WIN as usize];
    let (bmem, jmem) = both_windows_threaded(src, &init);
    assert_eq!(
        bmem, jmem,
        "concurrent escape-oracle: bytecode/JIT windows diverge on disjoint plain stores"
    );
    for slot in [16384u64, 16392, 16400, 16408] {
        let idx = (slot - NULL_GUARD) as usize;
        assert_eq!(
            bmem[idx], 0xAA,
            "a thread's plain store did not land at slot {slot}"
        );
    }
    assert_eq!(
        bmem.iter().filter(|&&b| b != 0).count(),
        4,
        "a plain store from a thread escaped its slot"
    );
}

/// Trap-confinement from a thread (§4/§5 detect-and-kill): four workers each `atomic.rmw.add` a
/// counter at an **out-of-window** address (`65544`, just past the 64 KiB window). Under
/// trap-confinement that access **faults** on the worker's first iteration; the trap propagates
/// through `join` and the whole run traps `MemoryFault` on both engines.
#[test]
fn concurrent_out_of_window_atomic_faults_from_thread() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = i64.const 100
  v2 = thread.spawn 1 v0 v1
  v3 = thread.spawn 1 v0 v1
  v4 = thread.spawn 1 v0 v1
  v5 = thread.spawn 1 v0 v1
  v6_st, v6 = thread.join v2
  v7_st, v7 = thread.join v3
  v8_st, v8 = thread.join v4
  v9_st, v9 = thread.join v5
  v10 = i64.const 0
  return v10
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, v0: i64) {
  br 1(v0)
}
block 1 (v1: i64) {
  v2 = i64.const 0
  v3 = i64.eq v1 v2
  br_if v3 3() 2(v1)
}
block 2 (v4: i64) {
  v5 = i64.const 65544
  v6 = i64.const 1
  v7 = i64.atomic.rmw.add v5 v6
  v8 = i64.const -1
  v9 = i64.add v4 v8
  br 1(v9)
}
block 3 () {
  v10 = i64.const 0
  return v10
  }
}
";
    let m = temen::text::parse_module(src).expect("parse");
    temen::verify::verify_module(&m).expect("verify");
    let init = vec![0u8; WIN as usize];
    let (bc, _) = run_capture(compile_bytecode(&m).expect("bytecode"), &init, Some(16));
    let (jo, _) = run_capture(compile_cranelift(&m).expect("cranelift"), &init, Some(16));
    assert_eq!(
        bc,
        ContextExit::Trapped(Trap::MemoryFault),
        "bytecode did not fault on the thread's out-of-window atomic"
    );
    assert_eq!(
        jo,
        ContextExit::Trapped(Trap::MemoryFault),
        "jit did not detect-and-kill the thread's out-of-window atomic"
    );
}

/// **Concurrent tail-fault oracle** (§4 decoupled `reserved`/`mapped`, §5 detect-and-kill, from a
/// thread). A spawned worker accesses an address past the backed window (`1<<20`, well past the
/// 64 KiB `mapped` and past any host page). Under trap-confinement the guest-visible bound is
/// `mapped` in **both** reservation configs (`reserved == mapped` and `reserved = 2^24`).
#[cfg(unix)]
#[test]
fn concurrent_tail_access_detect_and_kills_from_thread() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = thread.spawn 1 v0 v0
  v2_st, v2 = thread.join v1
  v3 = i64.const 0
  return v3
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  v1 = i64.const 1048576
  v2 = i32.const 123
  i32.store8 v1 v2
  v3 = i64.const 0
  return v3
  }
}
";
    let m = temen::text::parse_module(src).expect("parse");
    temen::verify::verify_module(&m).expect("verify");
    let init = vec![0u8; WIN as usize];

    for reserved_log2 in [Some(16u8), Some(24u8)] {
        let (bc, _) = run_capture(
            compile_bytecode(&m).expect("bytecode"),
            &init,
            reserved_log2,
        );
        let (jo, _) = run_capture(
            compile_cranelift(&m).expect("cranelift"),
            &init,
            reserved_log2,
        );
        assert_eq!(
            bc,
            ContextExit::Trapped(Trap::MemoryFault),
            "bytecode did not fault on the thread's out-of-mapped access (reserved_log2={reserved_log2:?})"
        );
        assert_eq!(
            jo,
            ContextExit::Trapped(Trap::MemoryFault),
            "jit did not detect-and-kill the thread's access (reserved_log2={reserved_log2:?})"
        );
    }
}
