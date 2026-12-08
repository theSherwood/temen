//! PROCESS.md S3 — the §14 child lifecycle ops `poll` (9), `detach` (10) and `kill` (12), on the
//! interpreter and the JIT. Each guest spawns its child detached, through a spawn record paid from a
//! `Budget`; a JIT child runs as a task on the run's child executor (D66), concurrently with its
//! parent.
//!
//! - `poll(child) -> 0 running | 1 returned | 2 trapped` is a **WNOHANG** probe (I43): `0` is a valid
//!   answer at any time on any backend, and how many `0`s a caller sees before the child finishes is
//!   scheduling, not semantics — the interpreter's M:N scheduler defers a fresh child, while the JIT
//!   runs it on its own thread. The portable idiom loops `poll`, yielding between probes, until it is
//!   non-zero; the **terminal** value it reaches is the same on both engines.
//! - `detach(child) -> 0` drops the parent's join claim without waiting: the child keeps running
//!   until it ends, or the run does (a child domain ends with the run, DESIGN §23).
//! - `kill(child)` ends a running child at its next poll, and `poll` then reports it trapped (`2`);
//!   `kill` and `detach` of a finished child are harmless successes returning `0`.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{cap_id, handles, Module, SpawnRec};
use temen_kernel::{ContextExit, Limits, MemSpaceId, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
    RuntimeSharedRegion, StdPowerbox, STD_HANDLE_STDOUT,
};
use temen_text::parse_module;
use temen_verify::verify_module;

#[derive(Clone, Copy, Debug)]
enum Lane {
    CoopBytecode,
    ParallelBytecode,
    Cranelift,
}

fn lanes() -> Vec<Lane> {
    let mut out = vec![Lane::CoopBytecode, Lane::ParallelBytecode];
    if temen_jit::fiber_supported() {
        out.push(Lane::Cranelift);
    }
    out
}

fn parse_with_rec(src: &str) -> Module {
    let src = format!("{src}{}", rec::segment(20480, &SpawnRec::default()));
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");
    m
}

/// `run` on its own thread with a deadline, so a run that never ends (a child the run waits for)
/// fails the test instead of hanging the binary.
fn bounded<T: Send + 'static>(run_fn: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(run_fn());
    });
    rx.recv_timeout(std::time::Duration::from_secs(60))
        .unwrap_or_else(|e| panic!("the run did not finish: {e}"))
}

fn run_lane(src: &str, lane: Lane) -> Result<Vec<i64>, Trap> {
    let m = parse_with_rec(src);
    let child_mod = temen_ir::child_image_at(&m, 1).expect("child image");
    let (eng, child_eng, mode) = match lane {
        Lane::CoopBytecode => (
            compile_bytecode(&m).expect("compile bytecode"),
            compile_bytecode(&child_mod).expect("compile child bytecode"),
            RunMode::Cooperative,
        ),
        Lane::ParallelBytecode => (
            compile_bytecode(&m).expect("compile bytecode"),
            compile_bytecode(&child_mod).expect("compile child bytecode"),
            RunMode::Parallel,
        ),
        Lane::Cranelift => (
            compile_cranelift(&m).expect("compile cranelift"),
            compile_cranelift(&child_mod).expect("compile child cranelift"),
            RunMode::Parallel,
        ),
    };
    let std_pb = StdPowerbox::new(Vec::new());
    let region = RuntimeSharedRegion::try_new_embedder(64 << 10, 1, MemSpaceId(1), false)
        .expect("shared region");
    let cfg = RunConfig {
        mode,
        limits: Limits {
            fuel: 50_000_000,
            ..Limits::default()
        },
        caps: std_pb,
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
                name: "region".into(),
                kind: GrantKind::SharedRegion(region),
            },
            InitialGrant {
                name: "out".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDOUT,
                },
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
            },
        ],
        ..RunConfig::default()
    };
    let args = [
        i64::from(handles::pack(0, 1)),
        i64::from(handles::pack(1, 1)),
        i64::from(handles::pack(4, 1)),
    ];
    bounded(move || match run(eng, 0, &args, cfg).exit {
        ContextExit::Returned(v) => Ok(v),
        ContextExit::Trapped(t) => Err(t),
        other => panic!("{lane:?}: unexpected exit {other:?}"),
    })
}

fn pin_all(src: &str, want: Result<Vec<i64>, Trap>, msg: &str) {
    for lane in lanes() {
        assert_eq!(run_lane(src, lane), want, "{lane:?}: {msg}");
    }
}

/// The portable poll idiom: spawn the child, `poll` it in a loop — yielding the worker with a short
/// `atomic.wait` on an anonymous byte between probes, so a single-worker pool schedules the child
/// rather than spinning — until `poll != 0`, then `end` the child (`vchc` is its handle) and return
/// the terminal poll status. `child` is func 1's body.
fn poll_loop(end: &str, child: &str) -> String {
    format!(
        "memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, vb: i32, vmod: i32) {{
  vrb = i64.const 20492
  i32.store vrb vb
  vrm = i64.const 20488
  i32.store vrm vmod
  vrp = i64.const 20480
  vch = call.cap 6 17 (i64) -> (i32) v0 (vrp)
  br 1(v0, vch)
}}
block 1 (v0a: i32, vcha: i32) {{
  vp = call.cap 6 9 (i32) -> (i32) v0a (vcha)
  vz32 = i32.const 0
  vne = i32.ne vp vz32
  br_if vne 3(v0a, vcha, vp) 2(v0a, vcha)
}}
block 2 (v0b: i32, vchb: i32) {{
  vyield = i64.const 24576
  vexp = i32.const 0
  vto = i64.const 100000
  vy = i32.atomic.wait vyield vexp vto
  br 1(v0b, vchb)
}}
block 3 (v0c: i32, vchc: i32, vpf: i32) {{
  {end}
  vpf64 = i64.extend_i32_u vpf
  return vpf64
  }}
}}
func (i64) -> (i64) {{
block 0 (vci: i64) {{
{child}
  }}
}}
"
    )
}

/// A child that returns cleanly: the parent `join`s it once `poll` is non-zero. The terminal status
/// is `1` (returned) on every backend.
#[test]
fn poll_terminal_status_converges_returning_child() {
    let src = poll_loop(
        "vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0c (vchc)",
        "  v7 = i64.const 7\n  return v7",
    );
    pin_all(&src, Ok(vec![1]), "returned");
}

/// A child that **traps** (the crash-handling shape — a bad command must not kill the shell): it
/// divides by zero; the parent `detach`es it once `poll` is non-zero. The terminal status is `2`
/// (trapped) on every backend.
#[test]
fn poll_terminal_status_converges_trapping_child() {
    let src = poll_loop(
        "vd = call.cap 6 10 (i32) -> (i32) v0c (vchc)",
        "  va = i64.const 1\n  vb = i64.const 0\n  vd = i64.div_s va vb\n  return vd",
    );
    pin_all(&src, Ok(vec![2]), "trapped");
}

/// `poll` of a child that never finishes is `0` (running), and `detach` lets the parent return
/// without waiting for it: the child is still spinning when the run ends, and ends with it.
const POLL_RUNNING_THEN_DETACH: &str = "memory 17
func (i32, i32, i32) -> (i64) {
block 0 (v0: i32, vb: i32, vmod: i32) {
  vrb = i64.const 20492
  i32.store vrb vb
  vrm = i64.const 20488
  i32.store vrm vmod
  vrp = i64.const 20480
  vch = call.cap 6 17 (i64) -> (i32) v0 (vrp)
  vp = call.cap 6 9 (i32) -> (i32) v0 (vch)
  vd = call.cap 6 10 (i32) -> (i32) v0 (vch)
  vp64 = i64.extend_i32_u vp
  return vp64
  }
}
func (i64) -> (i64) {
block 0 (vci: i64) {
  br 1()
}
block 1 () {
  br 1()
  }
}
";

#[test]
fn poll_running_is_zero_and_detach_does_not_block() {
    pin_all(
        POLL_RUNNING_THEN_DETACH,
        Ok(vec![0]),
        "running, detached, the run ended",
    );
}

/// `kill` ends a running child: race-free and discriminating, not a fuel-exhaustion false positive.
const KILL_RUNNING: &str = "memory 17
data 16384 \"region\"
func (i32, i32, i32) -> (i64) {
block 0 (v0: i32, vb: i32, vmod: i32) {
  rn = i64.const 16384
  rl = i64.const 6
  vrg = self.resolve rn rl
  vgo = i64.const 65536
  vro = i64.const 0
  vlen = i64.const 65536
  vprot = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrg (vgo, vro, vlen, vprot)
  vrr = i64.const 20528
  i32.store vrr vrg
  vro2 = i64.const 20536
  i64.store vro2 vgo
  vrb = i64.const 20492
  i32.store vrb vb
  vrm = i64.const 20488
  i32.store vrm vmod
  vrp = i64.const 20480
  vch = call.cap 6 17 (i64) -> (i32) v0 (vrp)
  vk = call.cap 6 12 (i32) -> (i32) v0 (vch)
  vone = i32.const 1
  i32.store8 vgo vone
  br 1(v0, vch)
}
block 1 (v0a: i32, vcha: i32) {
  vp = call.cap 6 9 (i32) -> (i32) v0a (vcha)
  vz32 = i32.const 0
  vne = i32.ne vp vz32
  br_if vne 3(v0a, vcha, vp) 2(v0a, vcha)
}
block 2 (v0b: i32, vchb: i32) {
  vyield = i64.const 24576
  vexp = i32.const 0
  vto = i64.const 100000
  vy = i32.atomic.wait vyield vexp vto
  br 1(v0b, vchb)
}
block 3 (v0c: i32, vchc: i32, vpf: i32) {
  vd = call.cap 6 10 (i32) -> (i32) v0c (vchc)
  vpf64 = i64.extend_i32_u vpf
  return vpf64
  }
}
func (i64) -> (i64) {
block 0 (vci: i64) {
  br 1()
}
block 1 () {
  vgo = i64.const 65536
  vb = i32.load8_u vgo
  vone = i32.const 1
  veq = i32.eq vb vone
  br_if veq 2() 1()
}
block 2 () {
  v7 = i64.const 7
  return v7
  }
}
";

#[test]
fn kill_ends_a_running_child_before_it_can_return() {
    pin_all(KILL_RUNNING, Ok(vec![2]), "killed, never returned");
}

/// `instantiate` a child (returns 7), then `kill` and `detach` it; return `kill_status*10 +
/// detach_status` = `0` (both are harmless successes on a finished child).
const KILL_DETACH: &str = "memory 17
func (i32, i32, i32) -> (i64) {
block 0 (v0: i32, vb: i32, vmod: i32) {
  vrb = i64.const 20492
  i32.store vrb vb
  vrm = i64.const 20488
  i32.store vrm vmod
  vrp = i64.const 20480
  vch = call.cap 6 17 (i64) -> (i32) v0 (vrp)
  vk = call.cap 6 12 (i32) -> (i32) v0 (vch)
  vd = call.cap 6 10 (i32) -> (i32) v0 (vch)
  vten = i32.const 10
  vkm = i32.mul vk vten
  vsum = i32.add vkm vd
  vr = i64.extend_i32_u vsum
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vci: i64) {
  v7 = i64.const 7
  return v7
  }
}
";

#[test]
fn kill_detach_match_interp() {
    pin_all(KILL_DETACH, Ok(vec![0]), "kill+detach both 0");
}

/// **Concurrency proof** (S1c): the child runs a long bounded loop before returning `7`, so when the
/// parent — running *concurrently on its own thread* — `poll`s it immediately after `instantiate`, the
/// child is still running (`poll` = 0). The parent records that first poll, then spins `poll` to
/// completion (`1`) and returns `first*10 + final`.
const POLL_RUNNING: &str = "memory 17
func (i32, i32, i32) -> (i64) {
block 0 (v0: i32, vb: i32, vmod: i32) {
  vrb = i64.const 20492
  i32.store vrb vb
  vrm = i64.const 20488
  i32.store vrm vmod
  vrp = i64.const 20480
  vch = call.cap 6 17 (i64) -> (i32) v0 (vrp)
  vfirst = call.cap 6 9 (i32) -> (i32) v0 (vch)
  br 1(v0, vch, vfirst)
}
block 1 (bv0: i32, bvch: i32, bfirst: i32) {
  vp = call.cap 6 9 (i32) -> (i32) bv0 (bvch)
  vzero = i32.const 0
  vrun = i32.eq vp vzero
  br_if vrun 1(bv0, bvch, bfirst) 2(bfirst, vp)
}
block 2 (bf: i32, vfin: i32) {
  vten = i32.const 10
  vfm = i32.mul bf vten
  vsum = i32.add vfm vfin
  vr = i64.extend_i32_u vsum
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vci: i64) {
  vz = i64.const 0
  br 1(vz)
}
block 1 (i: i64) {
  vlim = i64.const 20000000
  vlt = i64.lt_u i vlim
  vinc = i64.const 1
  vnext = i64.add i vinc
  br_if vlt 1(vnext) 2()
}
block 2 () {
  v7 = i64.const 7
  return v7
  }
}
";

#[test]
fn jit_poll_observes_a_concurrently_running_child() {
    assert_eq!(
        run_lane(POLL_RUNNING, Lane::ParallelBytecode),
        Ok(vec![1]),
        "parallel bytecode: first poll observes child running (0) then returns (1)"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(
            run_lane(POLL_RUNNING, Lane::Cranelift),
            Ok(vec![1]),
            "cranelift: first poll observes child running (0) then returns (1)"
        );
    }
}

// ---- #2378: a spent or forged child handle gets the oracle's answer on every backend ------------

/// A root that spawns three children (func 1, each returning 7: slots 0, 1 and 2 at generation 1),
/// resolves its `"out"` stream as `vout`, then runs `ops`, which leaves its answer in `vr`.
fn three_children(ops: &str) -> String {
    format!(
        "memory 17
data 24000 \"out\"
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vb: i32, vmod: i32) {{
  vrb = i64.const 20492
  i32.store vrb vb
  vrm = i64.const 20488
  i32.store vrm vmod
  vrp = i64.const 20480
  vh0 = call.cap 6 17 (i64) -> (i32) vinst (vrp)
  vh1 = call.cap 6 17 (i64) -> (i32) vinst (vrp)
  vh2 = call.cap 6 17 (i64) -> (i32) vinst (vrp)
  vop = i64.const 24000
  vol = i64.const 3
  vout = self.resolve vop vol
{ops}
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (vci: i64) {{
  vseven = i64.const 7
  return vseven
  }}
}}
"
    )
}

/// Every child op resolves a handle by the domain's child table (`temen_ir::handles`, #2043): child
/// 0 spent by a join or a detach, a negative handle, and one past the table (slot 3 never issued).
/// On a spent handle `join`, `poll`, `detach` and `kill` answer `-EBADF` (#2667); on a forged one
/// they trap `ThreadFault`; `child_offer` and `grant` answer `-EINVAL` for both.
#[test]
fn a_spent_or_forged_handle_gets_the_oracles_answer_on_the_jit() {
    let child0 = format!("  vbad = i32.const {}\n", handles::pack(0, 1));
    let past = format!("  vbad = i32.const {}\n", handles::pack(3, 1));
    let spend = [
        (
            "joined",
            "  vs0, vv0 = call.cap 6 1 (i32) -> (i64, i64) vinst (vh0)\n".to_string() + &child0,
        ),
        (
            "detached",
            "  vd0 = call.cap 6 10 (i32) -> (i32) vinst (vh0)\n".to_string() + &child0,
        ),
        ("negative", "  vbad = i32.const -1\n".to_string()),
        ("past the table", past),
    ];
    let fault = Err(Trap::ThreadFault);
    let ebadf = Ok(vec![temen_ir::errno::EBADF]);
    let einval = Ok(vec![temen_ir::errno::EINVAL]);
    let ops = [
        ("join", "  vr, vv = call.cap 6 1 (i32) -> (i64, i64) vinst (vbad)\n", true),
        ("poll", "  vo = call.cap 6 9 (i32) -> (i32) vinst (vbad)\n  vr = i64.extend_i32_s vo\n", true),
        ("detach", "  vo = call.cap 6 10 (i32) -> (i32) vinst (vbad)\n  vr = i64.extend_i32_s vo\n", true),
        ("kill", "  vo = call.cap 6 12 (i32) -> (i32) vinst (vbad)\n  vr = i64.extend_i32_s vo\n", true),
        (
            "child_offer",
            "  vx = i64.const 0\n  vo = call.cap 6 14 (i32, i64) -> (i32) vinst (vbad, vx)\n  vr = i64.extend_i32_s vo\n",
            false,
        ),
        (
            "grant",
            "  vgh = i64.extend_i32_s vout\n  vo = call.cap 6 19 (i32, i64) -> (i32) vinst (vbad, vgh)\n  vr = i64.extend_i32_s vo\n",
            false,
        ),
    ];
    let mut wrong = Vec::new();
    for (handle, prelude) in &spend {
        let spent = matches!(*handle, "joined" | "detached");
        for (op, call, ebadf_when_spent) in &ops {
            let want = match (ebadf_when_spent, spent) {
                (true, true) => &ebadf,
                (true, false) => &fault,
                (false, _) => &einval,
            };
            let src = three_children(&format!("{prelude}{call}"));
            for lane in lanes() {
                let got = run_lane(&src, lane);
                if &got != want {
                    wrong.push(format!(
                        "{op} on a {handle} handle ({lane:?}): {got:?} != {want:?}"
                    ));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "want uniform answers across all backends:\n{}",
        wrong.join("\n")
    );
}

/// #2043 — a handle names a slot at a generation: slot 1's first handle joins child 1, and once
/// child 1 is detached a fourth child takes its slot at the next generation, while child 1's own
/// handle stays spent: its join's status is `-EBADF` (#2667).
#[test]
fn a_handle_names_its_slot_at_a_generation_on_the_jit() {
    pin_all(
        &three_children(&format!(
            "  vn = i32.const {}\n  vst, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (vn)\n",
            handles::pack(1, 1)
        )),
        Ok(vec![7]),
        "slot 1, generation 1 joins child 1",
    );
    let detach_then_spawn = "  vd = call.cap 6 10 (i32) -> (i32) vinst (vh1)\n  vh3 = call.cap 6 17 (i64) -> (i32) vinst (vrp)\n";
    pin_all(
        &three_children(&format!("{detach_then_spawn}  vr = i64.extend_i32_s vh3\n")),
        Ok(vec![i64::from(handles::pack(1, 2))]),
        "the fourth child takes slot 1, generation 2",
    );
    pin_all(
        &three_children(&format!(
            "{detach_then_spawn}  vr, vv = call.cap 6 1 (i32) -> (i64, i64) vinst (vh1)\n"
        )),
        Ok(vec![temen_ir::errno::EBADF]),
        "and child 1's handle stays spent",
    );
}
