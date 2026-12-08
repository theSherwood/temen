//! §5 the **fuel/epoch kill-path on Bytecode and Cranelift** — a host can stop a *runaway* guest
//! (an infinite loop / unbounded tail recursion), trapping `OutOfFuel`. Bytecode bounds execution
//! via its per-step fuel counter; Cranelift polls the host-owned interrupt cell at every loop
//! back-edge and function entry and traps `OutOfFuel` the moment the host sets it. Both engines
//! agree on the outcome for a non-terminating program: it terminates as `Trap::OutOfFuel` rather
//! than hanging the host thread.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use std::sync::Arc;
use std::time::Duration;

use temen_ir::{child_image, SpawnRec};
use temen_jit::{compile_and_run, JitOutcome};
use temen_kernel::{ContextExit, DomainControl, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Serialize this binary's tests (I33): every test here races a wall-clock watchdog against
/// deliberately-runaway guest code, and sibling tests competing for the process's cores distort
/// that timing.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A non-terminating **intra-function loop** (block1 branches to itself forever) — caught by the
/// per-back-edge kill-path check.
const INFINITE_LOOP: &str = "\
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1(v0)
}
block 1 (v1: i64) {
  v2 = i64.const 1
  v3 = i64.add v1 v2
  br 1(v3)
  }
}
";

/// A non-terminating **tail-recursion** (function 0 tail-calls itself forever) — runs in O(1)
/// native stack, so it never faults; only the *function-entry* kill-path check can stop it.
const INFINITE_TAIL_RECURSION: &str = "\
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 1
  v2 = i64.add v0 v1
  return_call 0(v2)
  }
}
";

/// A **finite** countdown N → 0 — used to prove an *armed-but-never-tripped* run still completes
/// correctly (the poll sees the cell stay zero every iteration and never false-trips).
const FINITE_COUNTDOWN: &str = "\
func (i32) -> (i32) {
block 0 (v0: i32) {
  br 1(v0)
}
block 1 (v1: i32) {
  v2 = i32.const -1
  v3 = i32.add v1 v2
  br_if v3 1(v3) 2(v3)
}
block 2 (v4: i32) {
  return v4
  }
}
";

/// Run a non-terminating module on Cranelift with the kill-path armed by a watchdog thread that
/// ends the domain after `delay`. Returns the exit — which must be `Trapped(Trap::OutOfFuel)`.
fn jit_with_watchdog(src: &str, delay: Duration) -> ContextExit {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");

    let (ctrl_tx, ctrl_rx) = std::sync::mpsc::channel::<DomainControl>();
    let watchdog = std::thread::spawn(move || {
        if let Ok(ctrl) = ctrl_rx.recv_timeout(Duration::from_secs(30)) {
            std::thread::sleep(delay);
            ctrl.end(ContextExit::Trapped(Trap::OutOfFuel));
        }
    });

    let cfg = RunConfig {
        mode: RunMode::Parallel,
        limits: Limits {
            fuel: u64::MAX,
            ..Limits::default()
        },
        on_domain_created: Some(Arc::new(move |_, ctrl| {
            let _ = ctrl_tx.send(ctrl);
        })),
        ..RunConfig::default()
    };
    let out = run(
        compile_cranelift(&m).expect("compile cranelift"),
        0,
        &[0i64],
        cfg,
    );
    watchdog.join().unwrap();
    out.exit
}

#[test]
fn jit_killpath_stops_infinite_loop() {
    let _serial = serial();
    // Bytecode: a small fuel budget bounds the infinite loop → OutOfFuel.
    let m = parse_module(INFINITE_LOOP).expect("parse");
    verify_module(&m).expect("verify");
    let bc = run(
        compile_bytecode(&m).expect("compile bytecode"),
        0,
        &[0i64],
        RunConfig {
            limits: Limits {
                fuel: 100_000,
                ..Limits::default()
            },
            ..RunConfig::default()
        },
    )
    .exit;
    assert_eq!(
        bc,
        ContextExit::Trapped(Trap::OutOfFuel),
        "bytecode must bound the infinite loop"
    );

    // Cranelift: a watchdog arms the kill-path; the per-back-edge poll trips it → OutOfFuel.
    let jit = jit_with_watchdog(INFINITE_LOOP, Duration::from_millis(100));
    assert_eq!(
        jit,
        ContextExit::Trapped(Trap::OutOfFuel),
        "JIT must stop the runaway loop with OutOfFuel"
    );
}

#[test]
fn jit_killpath_stops_infinite_tail_recursion() {
    let _serial = serial();
    // Bytecode: fuel bounds the unbounded tail recursion → OutOfFuel.
    let m = parse_module(INFINITE_TAIL_RECURSION).expect("parse");
    verify_module(&m).expect("verify");
    let bc = run(
        compile_bytecode(&m).expect("compile bytecode"),
        0,
        &[0i64],
        RunConfig {
            limits: Limits {
                fuel: 100_000,
                ..Limits::default()
            },
            ..RunConfig::default()
        },
    )
    .exit;
    assert_eq!(
        bc,
        ContextExit::Trapped(Trap::OutOfFuel),
        "bytecode must bound the tail recursion"
    );

    // Cranelift: the *function-entry* check (not the back-edge one) is what catches this — tail
    // calls never grow the stack, so without it the guest would spin forever.
    let jit = jit_with_watchdog(INFINITE_TAIL_RECURSION, Duration::from_millis(100));
    assert_eq!(
        jit,
        ContextExit::Trapped(Trap::OutOfFuel),
        "JIT must stop the runaway tail recursion with OutOfFuel"
    );
}

#[test]
fn jit_armed_finite_run_completes_normally() {
    let _serial = serial();
    let m = parse_module(FINITE_COUNTDOWN).expect("parse");
    verify_module(&m).expect("verify");

    let bc = run(
        compile_bytecode(&m).expect("compile bytecode"),
        0,
        &[1000i64],
        RunConfig {
            limits: Limits {
                fuel: 10_000_000,
                ..Limits::default()
            },
            ..RunConfig::default()
        },
    )
    .exit;
    assert_eq!(bc, ContextExit::Returned(vec![0]), "countdown returns 0");

    let jit = run(
        compile_cranelift(&m).expect("compile cranelift"),
        0,
        &[1000i64],
        RunConfig {
            mode: RunMode::Parallel,
            limits: Limits {
                fuel: u64::MAX,
                ..Limits::default()
            },
            on_domain_created: Some(Arc::new(|_, _ctrl| {})),
            ..RunConfig::default()
        },
    )
    .exit;
    assert_eq!(
        jit,
        ContextExit::Returned(vec![0]),
        "an armed-but-untripped finite run must complete normally"
    );
}

#[test]
fn jit_unarmed_path_is_unchanged() {
    let _serial = serial();
    let m = parse_module(FINITE_COUNTDOWN).expect("parse");
    verify_module(&m).expect("verify");
    let jit = compile_and_run(&m, 0, &[1000i64]).expect("jit");
    assert_eq!(jit, JitOutcome::Returned(vec![0]));
}

/// A §14 parent (a powerbox `_start`) that spawns its `"child"` (its child image, #2219: func 1,
/// exported as `_child`) detached through a spawn record at 17408, paid from its `"budget"`, and
/// `join`s it. The child **spins forever**, so the run's kill must reach *into the child*: the
/// host's deadline watchdog sets the run's interrupt cell, the parent's parked `join` traps
/// `OutOfFuel`, and the run's teardown ends the running child with it. Without that, the run waits
/// on the child and hangs.
const PARENT_WITH_RUNAWAY_CHILD: &str = "\
memory 17
export 0 func \"_start\" 0
export 1 func \"_child\" 1
data 16640 \"instantiator\"
data 16656 \"budget\"
data 16672 \"child\"
func () -> (i32) {
block 0 () {
  vip = i64.const 16640
  vil = i64.const 12
  vi = self.resolve vip vil
  vbp = i64.const 16656
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vrb = i64.const 17420
  i32.store vrb vb
  vcp = i64.const 16672
  vcl = i64.const 5
  vc = self.resolve vcp vcl
  vrm = i64.const 17416
  i32.store vrm vc
  vrp = i64.const 17408
  v5 = call.cap 6 17 (i64) -> (i32) vi (vrp)
  v6_st, v6 = call.cap 6 1 (i32) -> (i64, i64) vi (v5)
  v7 = i32.wrap_i64 v6
  return v7
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1(v0)
}
block 1 (v1: i64) {
  v2 = i64.const 1
  v3 = i64.add v1 v2
  br 1(v3)
  }
}
";

#[test]
fn jit_killpath_stops_runaway_child() {
    let _serial = serial();
    if !temen_jit::fiber_supported() {
        return;
    }
    let src = format!(
        "{PARENT_WITH_RUNAWAY_CHILD}{}",
        rec::segment(17408, &SpawnRec::default())
    );
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");
    let child_m = child_image(&m)
        .expect("exports _child")
        .expect("valid child image");
    verify_module(&child_m).expect("verify child");

    // The run is on its own thread so a hang fails this test instead of stalling the suite.
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            deadline: Some(Duration::from_millis(100)),
            initial_grants: vec![
                InitialGrant {
                    name: "instantiator".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::OwnBudget,
                },
                InitialGrant {
                    name: "child".into(),
                    kind: GrantKind::Module(
                        compile_cranelift(&child_m).expect("compile child cranelift"),
                    ),
                },
            ],
            ..RunConfig::default()
        };
        let out = run(
            compile_cranelift(&m).expect("compile parent cranelift"),
            0,
            &[],
            cfg,
        );
        let _ = tx.send(out.exit);
    });
    let exit = rx
        .recv_timeout(Duration::from_secs(20))
        .expect("the run hung on its runaway child");
    assert_eq!(
        exit,
        ContextExit::Trapped(Trap::Killed),
        "a runaway detached JIT child must be killed when the deadline expires"
    );
}
