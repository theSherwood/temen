//! **#1623 — an infinite `atomic.wait` with no possible notifier is an error, not a hang.**
//!
//! INVARIANTS #5: an error is a value, never a hang. `futex_wait` already knows the answer — it
//! breaks `WAIT_DEADLOCK` when `peers_live()` is false, and `thread_wait` turns that into a
//! `ThreadFault` "matching the interpreter, never a guest-visible wait status". But both the check
//! and the bounded re-check used to sit inside an `epoch_addr != 0 || unwind_base != 0` guard, so on
//! an ordinary non-durable run with no kill path armed the wait fell through to an **untimed**
//! `cv.wait` that re-evaluated nothing. The detector did not exist unless something else armed the
//! run, and the JIT does not clamp an infinite wait the way the interpreter does.
//!
//! These runs arm nothing on purpose. That is the shape that hung.

use std::time::{Duration, Instant};

use temen_kernel::{ContextExit, Trap};
use temen_runtime::{compile_bytecode, compile_cranelift, run, RunConfig, RunMode};

fn module(text: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(text).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// Run `m` on an **unarmed** Cranelift JIT domain on `temen-runtime`.
fn jit_unarmed(m: &temen_ir::Module) -> (ContextExit, Duration) {
    let eng = compile_cranelift(m).expect("compile");
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        ..RunConfig::default()
    };
    let t0 = Instant::now();
    let out = run(eng, 0, &[], cfg);
    (out.exit, t0.elapsed())
}

/// Run `m` on the bytecode engine (cooperative and parallel) and return `(trap, elapsed)`.
fn bytecode_trap(m: &temen_ir::Module, mode: RunMode) -> (Trap, Duration) {
    let eng = compile_bytecode(m).expect("compile");
    let cfg = RunConfig {
        mode,
        ..RunConfig::default()
    };
    let t0 = Instant::now();
    let out = run(eng, 0, &[], cfg);
    let dt = t0.elapsed();
    match out.exit {
        ContextExit::Trapped(t) => (t, dt),
        other => panic!("an unsatisfiable wait must trap, got {other:?} in {dt:?}"),
    }
}

/// Well under any 10 s backstop, well over CI jitter: proof the verdict came from the deadlock
/// predicate and not from a timeout clamp.
const PROMPT: Duration = Duration::from_secs(4);

/// The lone waiter: an infinite wait on a word nothing will ever store or notify, with no sibling
/// that could notify it. `live == parked == 1`, so no notify can ever arrive.
const LONE_INFINITE_WAIT: &str = r#"memory 16
func () -> (i64) {
block 0 () {
  vaddr = i64.const 16392
  vexp = i32.const 0
  vinf = i64.const -1
  vst = i32.atomic.wait vaddr vexp vinf
  vst64 = i64.extend_i32_u vst
  return vst64
  }
}
"#;

/// **The hang, closed.** An unarmed JIT run must end promptly rather than block forever.
#[test]
fn a_lone_infinite_wait_ends_instead_of_hanging_an_unarmed_jit_run() {
    let m = module(LONE_INFINITE_WAIT);
    let (exit, dt) = jit_unarmed(&m);
    assert!(
        !matches!(exit, ContextExit::Returned(_)),
        "an unsatisfiable wait must not come back as an ordinary result: {exit:?}"
    );
    assert!(
        dt < PROMPT,
        "deadlock verdict must be prompt, not a backstop timeout: took {dt:?}"
    );
}

/// **The bytecode engine agrees, and promptly (#1624).**
#[test]
fn the_oracle_faults_on_a_lone_infinite_wait_without_waiting_out_the_backstop() {
    let m = module(LONE_INFINITE_WAIT);
    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let (trap, dt) = bytecode_trap(&m, mode);
        assert_eq!(
            trap,
            Trap::ThreadFault,
            "{mode:?}: an unsatisfiable wait is an error, not a timeout ({dt:?})"
        );
        assert!(
            dt < PROMPT,
            "{mode:?}: the verdict must come from the predicate, not a backstop: took {dt:?}"
        );
    }
}

/// **A mutual deadlock resolves for both vCPUs.** The root spawns a sibling; each parks in an
/// infinite wait on a word only the *other* would ever store. Both are blocked, so `live == parked`
/// and neither can be satisfied — the "mutual" half of the predicate's own comment, which the
/// lone-waiter case above does not reach.
const MUTUAL_DEADLOCK: &str = r#"memory 16
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
  vaddr = i64.const 16392
  vexp = i32.const 0
  vinf = i64.const -1
  vst = i32.atomic.wait vaddr vexp vinf
  vr_st, vr = thread.join vt
  vst64 = i64.extend_i32_u vst
  return vst64
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vaddr = i64.const 16400
  vexp = i32.const 0
  vinf = i64.const -1
  vst = i32.atomic.wait vaddr vexp vinf
  vst64 = i64.extend_i32_u vst
  return vst64
  }
}
"#;

#[test]
fn a_mutual_deadlock_ends_instead_of_hanging_an_unarmed_jit_run() {
    let m = module(MUTUAL_DEADLOCK);
    let (exit, dt) = jit_unarmed(&m);
    assert!(
        !matches!(exit, ContextExit::Returned(_)),
        "two vCPUs each blocked on the other must not come back as a result: {exit:?}"
    );
    assert!(
        dt < PROMPT,
        "mutual deadlock verdict must be prompt: took {dt:?}"
    );
}
