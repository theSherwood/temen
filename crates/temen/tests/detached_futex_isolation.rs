//! #1731 — a detached child's futex ops act on **its own** window, on every engine.
//!
//! Every detached window starts at base 0, so a raw guest address is not a rendezvous identity across
//! windows (#1283). The canonical key is backing identity plus address. Two shapes:
//! - one detached child's `notify` at address A must not wake a sibling parked at A in its own window;
//! - a detached child's `wait` at A must compare against A in its own window, not the root's.
#![cfg(unix)]

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, Module, SpawnRec};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// `WAIT_TIMED_OUT`, as `i32.atomic.wait` returns it.
const TIMED_OUT: i64 = 2;

/// A child (64 KiB, entry `(i64) -> (i64)`): `i32.atomic.wait` at 32768 for 0 with a 1 ms timeout,
/// and return the status. Its own window holds 0 there, so the wait parks and times out.
const WAITER: &str = "memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  va = i64.const 32768
  vexp = i32.const 0
  vto = i64.const 1000000
  vst = i32.atomic.wait va vexp vto
  vr = i64.extend_i32_u vst
  return vr
  }
}
";

/// A child (64 KiB): `atomic.notify` at 32768 a thousand times, and return the total woken. The loop
/// spans any interleaving with a sibling's park.
const NOTIFIER: &str = "memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vi = i64.const 0
  vs = i64.const 0
  br 1(vi, vs)
}
block 1 (vi: i64, vs: i64) {
  vn = i64.const 1000
  vlt = i64.lt_s vi vn
  br_if vlt 2(vi, vs) 3(vs)
}
block 2 (vi: i64, vs: i64) {
  va = i64.const 32768
  vc = i32.const 1
  vw = atomic.notify va vc
  vw64 = i64.extend_i32_u vw
  vs2 = i64.add vs vw64
  vone = i64.const 1
  vi2 = i64.add vi vone
  br 1(vi2, vs2)
}
block 3 (vs: i64) {
  return vs
  }
}
";

/// The root (256 KiB, args `(instantiator, WAITER, NOTIFIER, budget)`): spawn `WAITER` then
/// `NOTIFIER` detached, through the [`spawn_rec`]s at 17408 and 17536, join both, and return
/// `waiter status * 10000 + notifier woken`.
const SIBLINGS: &str = "memory 18
func (i32, i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vwait: i32, vnote: i32, vbud: i32) {
  rwm = i64.const 17416
  i32.store rwm vwait
  rwb = i64.const 17420
  i32.store rwb vbud
  rw = i64.const 17408
  hw = call.cap 6 17 (i64) -> (i32) vinst (rw)
  rnm = i64.const 17544
  i32.store rnm vnote
  rnb = i64.const 17548
  i32.store rnb vbud
  rn = i64.const 17536
  hn = call.cap 6 17 (i64) -> (i32) vinst (rn)
  jw_st, jw = call.cap 6 1 (i32) -> (i64, i64) vinst (hw)
  jn_st, jn = call.cap 6 1 (i32) -> (i64, i64) vinst (hn)
  vk = i64.const 10000
  vhi = i64.mul jw vk
  vr = i64.add vhi jn
  return vr
  }
}
";

/// The root: store 7 at 32768 in its own window, spawn `WAITER` detached through the [`spawn_rec`] at
/// 17408, and return its status.
const ROOT_HOLDS_SEVEN: &str = "memory 18
func (i32, i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vwait: i32, vnote: i32, vbud: i32) {
  va = i64.const 32768
  vseven = i32.const 7
  i32.store va vseven
  rwm = i64.const 17416
  i32.store rwm vwait
  rwb = i64.const 17420
  i32.store rwb vbud
  rw = i64.const 17408
  hw = call.cap 6 17 (i64) -> (i32) vinst (rw)
  jw_st, jw = call.cap 6 1 (i32) -> (i64, i64) vinst (hw)
  return jw
  }
}
";

/// A spawn record at `at` for a 64 KiB child, as a `data` line. The root stores the module and the
/// budget in it before the spawn.
fn spawn_rec(at: u64) -> String {
    let spawn = SpawnRec {
        size_log2: 16,
        ..SpawnRec::default()
    };
    rec::segment(at, &spawn)
}

fn parse(src: &str) -> Module {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    m
}

fn run_on(root_src: &str, cranelift: bool, mode: RunMode) -> ContextExit {
    let root = parse(root_src);
    let waiter = parse(WAITER);
    let notifier = parse(NOTIFIER);
    let (r_eng, w_eng, n_eng) = if cranelift {
        (
            compile_cranelift(&root).expect("compile root cranelift"),
            compile_cranelift(&waiter).expect("compile waiter cranelift"),
            compile_cranelift(&notifier).expect("compile notifier cranelift"),
        )
    } else {
        (
            compile_bytecode(&root).expect("compile root bytecode"),
            compile_bytecode(&waiter).expect("compile waiter bytecode"),
            compile_bytecode(&notifier).expect("compile notifier bytecode"),
        )
    };
    let args: [i64; 4] = std::array::from_fn(|i| handles::pack(i as u32, 1) as i32 as i64);
    let cfg = RunConfig {
        mode,
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "waiter".into(),
                kind: GrantKind::Module(w_eng),
            },
            InitialGrant {
                name: "notifier".into(),
                kind: GrantKind::Module(n_eng),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: 1 << 20,
                    ..Limits::default()
                }),
            },
        ],
        ..RunConfig::default()
    };
    run(r_eng, 0, &args, cfg).exit
}

fn on_every_driver(root_src: &str, want: i64, what: &str) {
    let expected = ContextExit::Returned(vec![want]);
    assert_eq!(
        run_on(root_src, false, RunMode::Cooperative),
        expected,
        "{what} on Bytecode Cooperative"
    );
    assert_eq!(
        run_on(root_src, false, RunMode::Parallel),
        expected,
        "{what} on Bytecode Parallel"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(
            run_on(root_src, true, RunMode::Parallel),
            expected,
            "{what} on Cranelift"
        );
    }
}

/// Both siblings use address 32768, each in its own window: the waiter times out and the notifier
/// woke no one.
#[test]
fn a_detached_siblings_notify_does_not_wake_the_other() {
    on_every_driver(
        &format!("{SIBLINGS}{}{}", spawn_rec(17408), spawn_rec(17536)),
        TIMED_OUT * 10000,
        "waiter status * 10000 + notifier woken",
    );
}

/// The root holds 7 at 32768; the child's wait for 0 at 32768 reads its own window's 0, parks and
/// times out, rather than seeing the root's 7 and returning not-equal.
#[test]
fn a_detached_childs_wait_compares_its_own_window() {
    on_every_driver(
        &format!("{ROOT_HOLDS_SEVEN}{}", spawn_rec(17408)),
        TIMED_OUT,
        "the child's wait status",
    );
}
