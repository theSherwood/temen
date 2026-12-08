//! DESIGN §12 / D37 domain teardown on Bytecode and the Cranelift JIT — **running** vCPUs, not
//! just parked ones.
//!
//! The owner decision (2026-07-24): the root's completion — a clean return included — and a trap
//! from any vCPU end the whole domain; sibling vCPUs "RUNNING or PARKED" unwind. Each case pairs
//! a root that finishes with a sibling that never would — a `thread.spawn` thread or a §14 child
//! — and checks Cooperative Bytecode, Parallel Bytecode, and Cranelift all finish cleanly before
//! `DEADLINE`.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use std::sync::mpsc;
use std::time::Duration;
use temen_ir::{handles, SpawnRec, DEFAULT_RESERVED_LOG2};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// A sibling's body from the end of its entry block: count forever, one back-edge per iteration, no
/// calls.
const SPIN: &str = r#"  br 1(v0)
}
block 1 (vk: i64) {
  v1 = i64.const 1
  vk2 = i64.add vk v1
  br 1(vk2)
  }
}
"#;

/// A sibling that never ends without a back-edge: funcs 2 and 3 tail-call each other forever. It
/// polls at the entry of each (the functions that tail-call), where nothing else would stop it.
const TAIL_LOOP: &str = r#"  r = call 2 (v0)
  return r
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  return_call 3(v0)
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 1
  v2 = i64.add v0 v1
  return_call 2(v2)
  }
}
"#;

/// Where a spawned sibling says it is running.
const UP: u64 = 20480;

/// The root spawns a `thread.spawn` sibling, waits until it is running, then runs `tail`. The
/// sibling says it is up, then runs `body`.
fn thread_guest(body: &str, tail: &str) -> String {
    format!(
        "memory 17\nfunc (i64, i64, i64) -> (i64) {{\nblock 0 (v0: i64, vb: i64, vm: i64) {{\n  vh = thread.spawn 1 v0 v0\n  br 1()\n  }}\nblock 1 () {{\n  vu = i64.const {UP}\n  vup = i32.atomic.load vu\n  br_if vup 2() 1()\n  }}\nblock 2 () {{\n{tail}\n  }}\n}}\nfunc (i64, i64) -> (i64) {{\nblock 0 (v0: i64, v9: i64) {{\n  vu = i64.const {UP}\n  vone = i32.const 1\n  i32.atomic.store vu vone\n{body}"
    )
}

/// The root spawns a §14 child that spins (its func 1's child image, #2219), detached and paid from
/// its `Budget` (a spawn record at 17408), then runs `tail`.
fn child_guest(tail: &str) -> String {
    format!(
        "memory 19\nfunc (i64, i64, i64) -> (i64) {{\nblock 0 (v0: i64, vb: i64, vm: i64) {{\n  vi = i32.wrap_i64 v0\n  vbb = i32.wrap_i64 vb\n  vab = i64.const 17420\n  i32.store vab vbb\n  vmm = i32.wrap_i64 vm\n  vam = i64.const 17416\n  i32.store vam vmm\n  vp = i64.const 17408\n  vc = call.cap 6 17 (i64) -> (i32) vi (vp)\n{tail}\n  }}\n}}\nfunc (i64) -> (i64) {{\nblock 0 (v0: i64) {{\n{SPIN}{}",
        rec::segment(17408, &SpawnRec::default())
    )
}

const RETURN_5: &str = "  v5 = i64.const 5\n  return v5";
const TRAP: &str = "  unreachable";

fn module(src: &str) -> temen_ir::Module {
    let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e:?}\n{src}"));
    verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    m
}

/// `run`'s answer, or `None` if it is still going after `DEADLINE` — a hang.
fn by_deadline<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> Option<T> {
    const DEADLINE: Duration = Duration::from_secs(20);
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(DEADLINE).ok()
}

fn run_on(src: &str, cranelift: bool, mode: RunMode) -> Option<ContextExit> {
    let m = module(src);
    let child = temen_ir::child_image_at(&m, 1).expect("child image");
    by_deadline(move || {
        let (root_eng, child_eng) = if cranelift {
            (
                compile_cranelift(&m).expect("compile root cranelift"),
                compile_cranelift(&child).expect("compile child cranelift"),
            )
        } else {
            (
                compile_bytecode(&m).expect("compile root bytecode"),
                compile_bytecode(&child).expect("compile child bytecode"),
            )
        };
        let args: [i64; 3] = std::array::from_fn(|i| handles::pack(i as u32, 1) as i32 as i64);
        let cfg = RunConfig {
            mode,
            limits: Limits {
                fuel: 1u64 << 50,
                ..Limits::default()
            },
            reserved_size_log2: Some(DEFAULT_RESERVED_LOG2),
            initial_grants: vec![
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::BudgetLimits(Limits {
                        mem: 1 << 20,
                        ..Limits::default()
                    }),
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::Module(child_eng),
                },
            ],
            ..RunConfig::default()
        };
        run(root_eng, 0, &args, cfg).exit
    })
}

fn assert_all_engines(src: &str, want: ContextExit, what: &str) {
    assert_eq!(
        run_on(src, false, RunMode::Cooperative),
        Some(want.clone()),
        "bytecode coop hung/diverged on {what}"
    );
    assert_eq!(
        run_on(src, false, RunMode::Parallel),
        Some(want.clone()),
        "bytecode parallel hung/diverged on {what}"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(
            run_on(src, true, RunMode::Parallel),
            Some(want),
            "cranelift hung/diverged on {what}"
        );
    }
}

#[test]
fn a_root_return_ends_a_running_thread() {
    assert_all_engines(
        &thread_guest(SPIN, RETURN_5),
        ContextExit::Returned(vec![5]),
        "running thread",
    );
}

#[test]
fn a_root_trap_ends_a_running_thread() {
    assert_all_engines(
        &thread_guest(SPIN, TRAP),
        ContextExit::Trapped(Trap::Unreachable),
        "running thread",
    );
}

/// The thread tail-calls around a two-function cycle instead of looping.
#[test]
fn a_root_return_ends_a_thread_in_a_tail_call_cycle() {
    assert_all_engines(
        &thread_guest(TAIL_LOOP, RETURN_5),
        ContextExit::Returned(vec![5]),
        "tail-calling thread",
    );
}

#[test]
fn a_root_return_ends_a_running_nested_child() {
    assert_all_engines(
        &child_guest(RETURN_5),
        ContextExit::Returned(vec![5]),
        "running child",
    );
}

#[test]
fn a_root_trap_ends_a_running_nested_child() {
    assert_all_engines(
        &child_guest(TRAP),
        ContextExit::Trapped(Trap::Unreachable),
        "running child",
    );
}
