//! Differential + confinement tests for the bulk-memory ops `mem.copy`/`mem.move`/`mem.fill` (D62).
//!
//! The three engines — tree-walker (`temen_interp::run`), bytecode engine
//! (`temen_runtime::run_module`), and the JIT (`temen_jit::compile_and_run`, which lowers
//! these to the platform `memcpy`/`memmove`/`memset` libcall behind a single span range-check) — must
//! agree on every case: the same returned value, and the same `MemoryFault` when a span escapes the
//! window `[0, reserved)`. That equivalence is the whole point of the op (§18 escape oracle).
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

use temen_jit::{compile_and_run, JitOutcome};
use temen_kernel::ContextExit;
use temen_runtime::{compile_bytecode, compile_cranelift, run, RunConfig};
use temen_text::parse_module;

/// Run `func 0` (no args) across Bytecode runtime, Cranelift runtime, and standalone
/// `temen_jit::compile_and_run`; return `Ok(ret0)` if they agree on a returned value, `Err(())` if
/// they agree it traps. Panics if any engine disagrees.
fn run_all(src: &str) -> Result<i64, ()> {
    let m = parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");

    let bc = match run(
        compile_bytecode(&m).expect("bytecode compile"),
        0,
        &[],
        RunConfig::default(),
    )
    .exit
    {
        ContextExit::Returned(v) => Ok(v[0]),
        ContextExit::Trapped(_) => Err(()),
        other => panic!("unexpected bytecode outcome: {other:?}"),
    };
    let rt_jit = match run(
        compile_cranelift(&m).expect("cranelift compile"),
        0,
        &[],
        RunConfig::default(),
    )
    .exit
    {
        ContextExit::Returned(v) => Ok(v[0]),
        ContextExit::Trapped(_) => Err(()),
        other => panic!("unexpected cranelift runtime outcome: {other:?}"),
    };
    let jit = match compile_and_run(&m, 0, &[]).expect("jit compile/run") {
        JitOutcome::Returned(v) => Ok(v[0]),
        JitOutcome::Trapped(_) => Err(()),
        other => panic!("unexpected jit outcome: {other:?}"),
    };
    assert_eq!(bc, rt_jit, "bytecode vs cranelift runtime disagree");
    assert_eq!(bc, jit, "bytecode vs standalone jit disagree");
    bc
}

/// `mem.fill` then `mem.copy`: fill `[16384,16400)` with 0xAB, copy it to `[16484,16500)`, read back
/// an i64. (Regions sit above the #1094 NULL guard, which unmaps `[0, 16384)`.)
#[test]
fn fill_then_copy() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 16384
  v1 = i32.const 171
  v2 = i64.const 16
  mem.fill v0 v1 v2
  v3 = i64.const 16484
  v4 = i64.const 16384
  v5 = i64.const 16
  mem.copy v3 v4 v5
  v6 = i64.const 16484
  v7 = i64.load v6
  return v7
  }
}
";
    // 0xABABABABABABABAB reinterpreted as i64.
    assert_eq!(run_all(src), Ok(0xABAB_ABAB_ABAB_ABABu64 as i64));
}

/// `mem.move` with **overlapping** spans (dst = src+8, forward overlap): must be overlap-safe (read
/// the whole source before writing). Fill `[16384,16408)` with 0x01, then move `[16384,16400)` to
/// `[16392,16408)`. (Regions sit above the #1094 NULL guard, which unmaps `[0, 16384)`.)
#[test]
fn overlapping_move() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 16384
  v1 = i32.const 1
  v2 = i64.const 24
  mem.fill v0 v1 v2
  v3 = i64.const 16392
  v4 = i64.const 16384
  v5 = i64.const 16
  mem.move v3 v4 v5
  v6 = i64.const 16400
  v7 = i64.load v6
  return v7
  }
}
";
    // Every byte in [0,24) was 0x01, so after the move [16,24) is still 0x0101010101010101.
    assert_eq!(run_all(src), Ok(0x0101_0101_0101_0101));
}

/// A zero-length copy of a **wild** (out-of-window) pointer is a no-op, never a fault — matching C
/// `memcpy(_,_,0)` and the JIT's `len != 0`-guarded check.
#[test]
fn zero_length_wild_pointer_is_noop() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 999999999
  v1 = i64.const 888888888
  v2 = i64.const 0
  mem.copy v0 v1 v2
  v3 = i64.const 42
  return v3
  }
}
";
    assert_eq!(run_all(src), Ok(42));
}

/// A `mem.copy` whose destination span runs past the window `[0, 1<<16)` must fault `MemoryFault` —
/// on every engine (checked via `run_all` agreeing on the trap).
#[test]
fn copy_past_window_faults() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 65528
  v1 = i64.const 0
  v2 = i64.const 32
  mem.copy v0 v1 v2
  v3 = i64.const 0
  return v3
  }
}
";
    assert_eq!(run_all(src), Err(()));
}

/// A `mem.fill` whose length exceeds the whole reservation must fault (guards the `len > reserved`
/// sub-check that stops the `reserved - len` subtraction from wrapping).
#[test]
fn fill_oversized_length_faults() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = i32.const 0
  v2 = i64.const 4294967296
  mem.fill v0 v1 v2
  v3 = i64.const 0
  return v3
  }
}
";
    assert_eq!(run_all(src), Err(()));
}

// --- ISSUES.md I21 regressions: bulk spans overrunning `mapped` inside the reservation ---
//
// `memory 16` backs `mapped = 64 KiB` while the JIT reserves a far larger window, so a span past
// 64 KiB lands in the `(mapped, reserved]` guard hole. Before the `probe_span` fix the JIT (1) lost
// the trap on a `dst == src` self-copy (libc short-circuits it) and (2) partial-wrote before the
// libcall faulted — both interp↔JIT divergences `run_all` panics on. Each case must now agree on a
// fault across all three engines.

/// I21(1): a `dst == src` self-copy whose span overruns `mapped` must fault (not silently return).
/// The pre-fix JIT returned here while both interpreters trapped.
#[test]
fn self_copy_overrunning_mapped_faults() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = i64.const 65537
  mem.copy v0 v0 v1
  v2 = i64.const 0
  return v2
  }
}
";
    assert_eq!(run_all(src), Err(()));
}

/// I21: same, for `mem.move` (also libc-short-circuited on `dst == src`).
#[test]
fn self_move_overrunning_mapped_faults() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = i64.const 65537
  mem.move v0 v0 v1
  v2 = i64.const 0
  return v2
  }
}
";
    assert_eq!(run_all(src), Err(()));
}

/// I21: a copy whose `src` span starts in-window but overruns `mapped` faults (distinct-pointer
/// case — guards the read side of the span probe).
#[test]
fn copy_src_overrunning_mapped_faults() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = i64.const 63000
  v2 = i64.const 4096
  mem.copy v0 v1 v2
  v3 = i64.const 0
  return v3
  }
}
";
    assert_eq!(run_all(src), Err(()));
}

/// I21: a `mem.fill` overrunning `mapped` (but within the reservation) faults up-front. The pre-fix
/// JIT faulted only after partial-writing the in-`mapped` prefix.
#[test]
fn fill_overrunning_mapped_faults() {
    let src = "\
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 63000
  v1 = i32.const 65
  v2 = i64.const 4096
  mem.fill v0 v1 v2
  v3 = i64.const 0
  return v3
  }
}
";
    assert_eq!(run_all(src), Err(()));
}

/// #2177: the JIT copies a constant length up to 64 bytes with loads and stores; such a copy faults
/// where the libcall would: a span that starts in the #1094 NULL guard `[0, 16384)` and ends past it
/// (either span), or a source that runs past `mapped`.
#[test]
fn short_copies_into_a_guard_fault() {
    for (dst, src) in [(16376, 20480), (20480, 16376), (16384, 65528)] {
        let text = format!(
            "memory 16\nfunc () -> (i64) {{\nblock 0 () {{\n  v0 = i64.const {dst}\n  v1 = i64.const {src}\n  v2 = i64.const 16\n  mem.copy v0 v1 v2\n  v3 = i64.const 0\n  return v3\n  }}\n}}\n"
        );
        assert_eq!(run_all(&text), Err(()), "dst={dst} src={src}");
    }
}
