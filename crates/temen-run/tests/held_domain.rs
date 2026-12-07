//! #2695 step 2 — a domain its embedder **holds** ([`DomainSession`] with `held: true`).
//!
//! It outlives its entry and takes calls until it ends itself or its embedder ends it. Between
//! calls its threads keep running. Each call, the embedder's or a domain's of its run, runs as an
//! activation: a new fiber in the domain at the op's handler, called with exactly the op's
//! arguments, on the caller's thread, which funds it. The domain's calls run one at a time, each
//! until it parks (`Single`, DESIGN.md §12a).
//!
//! Legacy `temen_run::hold(Executor::Jit, ...)` tree-walker fallback tests remain gated behind
//! `#[cfg(feature = "legacy-host")]` until Stage 3c-B4b-3 deletes `crates/temen-run/src/held.rs`.

#[path = "../../temen-interp/tests/support/rec.rs"]
mod rec;

use std::sync::{mpsc, Arc};
use std::time::Duration;

use temen_ir::{handles, SpawnRec, GRANT_SERVE_LIVE_TAG};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, DomainSession, Engine, GrantKind, HeldCallOutcome,
    InitialGrant, JitGrantConfig, RunConfig, RunMode, StdPowerbox,
};

/// The ops of the domain's one offer, `"svc"`.
const PAIR: u32 = 0;
const BOOM: u32 = 1;
const QUIT: u32 = 2;
const JOIN_WORKER: u32 = 3;
const WAIT_SIGNAL: u32 = 4;
const SIGNAL: u32 = 5;
const TOTAL: u32 = 7;
const JOIN_CHILD: u32 = 8;
const TLS: u32 = 9;
const OBSERVE: u32 = 10;
const BUMP: u32 = 11;

/// The entries, each answering 1: the plain one, one that spawns a worker thread, one that spawns a
/// child domain, the same waiting 50 ms before it returns, and one that traps.
const ENTRY: u32 = 0;
const ENTRY_WITH_WORKER: u32 = 1;
const ENTRY_WITH_CHILD: u32 = 2;
const ENTRY_WITH_CHILD_THEN_WAIT: u32 = 3;
const ENTRY_TRAPS: u32 = 4;

/// `CAP_REVOKED`: what a call into a dead domain answers.
const CAP_REVOKED: i64 = -9;
const EINVAL: i64 = -22;

/// The held domain. Every entry stores 7 at 16384 and sets its thread-local word to 1234; each
/// handler is one op of `"svc"`:
///
/// - `pair(x)` answers `(x + mem[16384], 2x)`.
/// - `boom()` traps `Unreachable`; `quit()` exits 3 through the `Exit` handle the entry kept.
/// - `join_worker()` releases the worker thread [`ENTRY_WITH_WORKER`] spawned (it waits on 16416),
///   joins it and answers what it returns: `mem[16384] * 10`.
/// - `wait_signal()` waits until 16424 is set and answers it; `signal()` sets it to 1.
/// - `run(a, b)` answers `a + b` and adds it to 16432, which `total()` answers.
///   [`ENTRY_WITH_CHILD`]'s child calls `run` through the live self-serve grant (#744) its spawn
///   gives it, named `"exec"`, and `join_child()` joins the child and answers its result.
/// - `tls()` answers the thread-local word it runs with.
/// - `observe(n)` reads 16464, spins `n` times, and answers how far 16464 moved meanwhile; `bump()`
///   adds 1 to it.
fn parent() -> String {
    let child = SpawnRec {
        grants_ptr: 16640,
        grants_n: 1,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
data 16684 "exec"
{rec}type 0 func (i64) -> (i64, i64)
type 1 func () -> ()
type 2 func () -> (i64)
type 3 func (i64, i64) -> (i64)
type 4 func (i64) -> (i64)
type 5 interface {{ pair: 0, boom: 1, quit: 1, join_worker: 2, wait_signal: 2, signal: 2, run: 3, total: 2, join_child: 2, tls: 2, observe: 4, bump: 2 }}
export 0 interface "svc" 5 {{ pair: 5, boom: 6, quit: 7, join_worker: 8, wait_signal: 9, signal: 10, run: 11, total: 12, join_child: 13, tls: 14, observe: 15, bump: 16 }}

func (i32) -> (i64) {{
block 0 (vexit: i32) {{
  va = i64.const 16384
  vseed = i64.const 7
  i64.store va vseed
  vh = i64.const 16400
  i32.store vh vexit
  vt = i64.const 1234
  vcpu.tls.set vt
  vr = i64.const 1
  return vr
  }}
}}

func (i32) -> (i64) {{
block 0 (vexit: i32) {{
  va = i64.const 16384
  vseed = i64.const 7
  i64.store va vseed
  vz = i64.const 0
  vt = thread.spawn 17 vz vz
  vth = i64.const 16408
  i32.store vth vt
  vr = i64.const 1
  return vr
  }}
}}

func (i32, i32, i32) -> (i64) {{
block 0 (vi: i32, vm: i32, vb: i32) {{
  va = i64.const 16384
  vseed = i64.const 7
  i64.store va vseed
  vsi = i64.const 16444
  i32.store vsi vi
  vma = i64.const {module_at}
  i32.store vma vm
  vba = i64.const {budget_at}
  i32.store vba vb
  vgh = i32.const {tag}
{grant}  vrp = i64.const 17408
  vch = call.cap 6 17 (i64) -> (i32) vi (vrp)
  vsc = i64.const 16440
  i32.store vsc vch
  vr = i64.const 1
  return vr
  }}
}}

func (i32, i32, i32) -> (i64) {{
block 0 (vi: i32, vm: i32, vb: i32) {{
  vr = call 2 (vi, vm, vb)
  vc = i64.const 16456
  vexp = i32.const 0
  vto = i64.const 50000000
  vst = i32.atomic.wait vc vexp vto
  return vr
  }}
}}

func (i32) -> (i64) {{
block 0 (vexit: i32) {{
  unreachable
  }}
}}

func (i64) -> (i64, i64) {{
block 0 (vx: i64) {{
  va = i64.const 16384
  vs = i64.load va
  vsum = i64.add vs vx
  vk = i64.const 2
  vd = i64.mul vx vk
  return vsum, vd
  }}
}}

func () -> () {{
block 0 () {{
  unreachable
  }}
}}

func () -> () {{
block 0 () {{
  vh = i64.const 16400
  vexit = i32.load vh
  vc = i32.const 3
  call.cap 1 0 (i32) -> () vexit (vc)
  return
  }}
}}

func () -> (i64) {{
block 0 () {{
  vc = i64.const 16416
  vone = i32.const 1
  i32.store vc vone
  vn = i32.const 1
  vw = atomic.notify vc vn
  vth = i64.const 16408
  vt = i32.load vth
  vst, vv = thread.join vt
  return vv
  }}
}}

func () -> (i64) {{
block 0 () {{
  vc = i64.const 16424
  vexp = i32.const 0
  vto = i64.const -1
  vst = i32.atomic.wait vc vexp vto
  vv = i32.load vc
  vr = i64.extend_i32_s vv
  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
  vc = i64.const 16424
  vone = i32.const 1
  i32.store vc vone
  vn = i32.const 1
  vw = atomic.notify vc vn
  vr = i64.const 1
  return vr
  }}
}}

func (i64, i64) -> (i64) {{
block 0 (va: i64, vb: i64) {{
  vs = i64.add va vb
  vl = i64.const 16432
  vold = i64.load vl
  vnew = i64.add vold vs
  i64.store vl vnew
  return vs
  }}
}}

func () -> (i64) {{
block 0 () {{
  vl = i64.const 16432
  vt = i64.load vl
  return vt
  }}
}}

func () -> (i64) {{
block 0 () {{
  vsi = i64.const 16444
  vi = i32.load vsi
  vsc = i64.const 16440
  vch = i32.load vsc
  vst, vv = call.cap 6 1 (i32) -> (i64, i64) vi (vch)
  return vv
  }}
}}

func () -> (i64) {{
block 0 () {{
  vt = vcpu.tls.get
  return vt
  }}
}}

func (i64) -> (i64) {{
block 0 (vlim: i64) {{
  vx = i64.const 16464
  v0 = i64.load vx
  vn = i64.const 0
  br 1(v0, vn, vlim)
}}
block 1 (w0: i64, wn: i64, wl: i64) {{
  vgo = i64.lt_u wn wl
  br_if vgo 2(w0, wn, wl) 3(w0)
}}
block 2 (x0: i64, xn: i64, xl: i64) {{
  vone = i64.const 1
  xm = i64.add xn vone
  br 1(x0, xm, xl)
}}
block 3 (y0: i64) {{
  vy = i64.const 16464
  v1 = i64.load vy
  vd = i64.sub v1 y0
  return vd
  }}
}}

func () -> (i64) {{
block 0 () {{
  vx = i64.const 16464
  v0 = i64.load vx
  vone = i64.const 1
  v1 = i64.add v0 vone
  i64.store vx v1
  return v1
  }}
}}

func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vc = i64.const 16416
  vexp = i32.const 0
  vto = i64.const -1
  vst = i32.atomic.wait vc vexp vto
  va = i64.const 16384
  vx = i64.load va
  vk = i64.const 10
  vr = i64.mul vx vk
  return vr
  }}
}}
"#,
        rec = rec::segment(17408, &child),
        grant = rec::grant("ge", 16640, 16684, 4, "vgh"),
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        tag = GRANT_SERVE_LIVE_TAG as i32,
    )
}

/// The child [`ENTRY_WITH_CHILD`] spawns: it resolves `"exec"`, the offer over its parent, calls
/// `run(40, 2)`, then calls `run` again with that answer, `run(42, 0)`, and returns the second.
const CHILD: &str = r#"memory 15
data 16384 "exec"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vnp = i64.const 16384
  vl = i64.const 4
  vexec = self.resolve vnp vl
  va = i64.const 40
  vb = i64.const 2
  vr = call.cap 268435456 6 (i64, i64) -> (i64) vexec (va, vb)
  vz = i64.const 0
  vr2 = call.cap 268435456 6 (i64, i64) -> (i64) vexec (vr, vz)
  return vr2
  }
}
"#;

/// A child for [`ENTRY_WITH_CHILD`] that calls `bump()` through `"exec"` [`BUMPS`] times, and
/// returns how many it made.
const BUMPER: &str = r#"memory 15
data 16384 "exec"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vnp = i64.const 16384
  vl = i64.const 4
  vexec = self.resolve vnp vl
  vn = i64.const 0
  br 1(vexec, vn)
}
block 1 (we: i32, wn: i64) {
  vlim = i64.const 1000
  vgo = i64.lt_u wn vlim
  br_if vgo 2(we, wn) 3(wn)
}
block 2 (xe: i32, xn: i64) {
  vb = call.cap 268435456 11 () -> (i64) xe ()
  vone = i64.const 1
  xm = i64.add xn vone
  br 1(xe, xm)
}
block 3 (yn: i64) {
  return yn
  }
}
"#;

/// The calls [`BUMPER`] makes.
const BUMPS: i64 = 1000;

/// How long `observe` spins: long enough to measure, short of a quantum of the pump.
const SPIN: i64 = 20_000;

/// How long `observe` spins to outlast several of the pump's quanta.
const LONG_SPIN: i64 = 400_000;

fn module(src: &str) -> Arc<temen_ir::Module> {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse: {e:?}\n{src}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}\n{src}"));
    Arc::new(m)
}

/// `f` on a thread of its own, so a run that hangs fails the test instead of stalling the suite.
fn bounded<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(60))
        .expect("the run ends")
}

fn grant_handle(cfg: &RunConfig, name: &str) -> i64 {
    let idx = cfg
        .initial_grants
        .iter()
        .position(|g| g.name == name)
        .unwrap_or_else(|| panic!("missing initial grant {name:?}"));
    i64::from(handles::pack(idx as u32, 1))
}

fn exit_cfg() -> (RunConfig, i64, Arc<StdPowerbox>) {
    let pb = StdPowerbox::new(Vec::new());
    let mut cfg = RunConfig {
        mode: RunMode::Parallel,
        held: true,
        limits: Limits {
            fuel: u64::MAX,
            ..Limits::default()
        },
        ..RunConfig::default()
    };
    pb.configure_run(&mut cfg);
    let exit = grant_handle(&cfg, "exit");
    (cfg, exit, pb)
}

fn hold_session(
    m: &temen_ir::Module,
    entry: u32,
    args: &[i64],
    cfg: RunConfig,
) -> Result<(DomainSession, Vec<i64>), Trap> {
    let eng = compile_cranelift(m).expect("compile cranelift");
    let mut d = DomainSession::new(eng, cfg)?;
    let results = d.start_held(entry, args)?;
    Ok((d, results))
}

/// Start `entry` of [`parent`] with an `Exit` handle.
fn start(entry: u32) -> (DomainSession, Arc<StdPowerbox>) {
    let m = module(&parent());
    let (cfg, exit, pb) = exit_cfg();
    let (domain, results) =
        hold_session(&m, entry, &[exit], cfg).unwrap_or_else(|t| panic!("the entry ends in {t:?}"));
    assert_eq!(results, vec![1], "start answers the entry");
    (domain, pb)
}

/// A call of `op` with `args` and fuel to spare.
fn call(d: &DomainSession, op: u32, args: &[i64]) -> HeldCallOutcome {
    let mut fuel = 1_000_000;
    d.call_held(0, op, args, &mut fuel)
}

/// Build a held `RunConfig` with `Instantiator`, compiled child `Module`, and `BudgetLimits`.
fn child_cfg(child_src: &str) -> (RunConfig, Vec<i64>) {
    let child_m = module(child_src);
    let child_eng = compile_cranelift(&child_m).expect("compile child");
    let mut cfg = RunConfig {
        mode: RunMode::Parallel,
        held: true,
        limits: Limits {
            fuel: u64::MAX,
            ..Limits::default()
        },
        ..RunConfig::default()
    };
    cfg.initial_grants.push(InitialGrant {
        name: "instantiator".to_string(),
        kind: GrantKind::Instantiator,
    });
    cfg.initial_grants.push(InitialGrant {
        name: "child_mod".to_string(),
        kind: GrantKind::Module(child_eng),
    });
    cfg.initial_grants.push(InitialGrant {
        name: "child_budget".to_string(),
        kind: GrantKind::BudgetLimits(Limits {
            fuel: u64::MAX,
            mem: 1 << 20,
            tasks: u64::MAX,
            lanes: u32::MAX,
        }),
    });
    let args = vec![
        grant_handle(&cfg, "instantiator"),
        grant_handle(&cfg, "child_mod"),
        grant_handle(&cfg, "child_budget"),
    ];
    (cfg, args)
}

/// A held domain takes calls once its entry has returned. Each sees what the entry wrote and
/// replies with every result its op declares.
#[test]
fn a_held_domain_takes_calls_after_its_entry_returns() {
    bounded(|| {
        let (d, _pb) = start(ENTRY);
        assert_eq!(call(&d, PAIR, &[5]), HeldCallOutcome::Results(vec![12, 10]));
        assert_eq!(
            call(&d, PAIR, &[30]),
            HeldCallOutcome::Results(vec![37, 60])
        );
        assert_eq!(d.finish_held(), None, "the domain was alive until its end");
    });
}

/// A call runs on the fuel its caller lends it, and what it leaves comes back. One lent too little
/// runs out inside the handler, whose trap ends the domain, as any handler's does (INVARIANTS #6).
#[test]
fn a_call_runs_on_the_fuel_it_is_lent() {
    bounded(|| {
        let (d, _pb) = start(ENTRY);
        let mut fuel = 1_000_000u64;
        assert_eq!(
            d.call_held(0, OBSERVE, &[SPIN], &mut fuel),
            HeldCallOutcome::Results(vec![0])
        );
        assert!(
            fuel <= 1_000_000 - 20_000,
            "the call burned its loop: {fuel} left"
        );
        let mut fuel = 10u64;
        assert_eq!(
            d.call_held(0, OBSERVE, &[SPIN], &mut fuel),
            HeldCallOutcome::Failed(CAP_REVOKED)
        );
        assert_eq!(fuel, 0, "it burned all it was lent");
        assert_eq!(d.finish_held(), Some(Trap::OutOfFuel));
    });
}

/// An activation runs as the domain's main thread would: with the thread-local word it left.
#[test]
fn an_activation_sees_the_main_threads_thread_local_word() {
    bounded(|| {
        let (d, _pb) = start(ENTRY);
        assert_eq!(call(&d, TLS, &[]), HeldCallOutcome::Results(vec![1234]));
    });
}

/// A call of another arity than its handler, or of an op the export lacks, is refused `-EINVAL`,
/// and the domain goes on serving.
#[test]
fn a_call_the_domain_cannot_take_is_refused() {
    bounded(|| {
        let (d, _pb) = start(ENTRY);
        assert_eq!(call(&d, PAIR, &[5, 6]), HeldCallOutcome::Failed(EINVAL));
        assert_eq!(call(&d, 99, &[]), HeldCallOutcome::Failed(EINVAL));
        assert_eq!(call(&d, PAIR, &[5]), HeldCallOutcome::Results(vec![12, 10]));
    });
}

/// An activation's trap ends the domain, as any member's does: its call and every later one answer
/// `CAP_REVOKED`, and the end reports the trap.
#[test]
fn a_trap_in_an_activation_ends_the_domain() {
    bounded(|| {
        let (d, _pb) = start(ENTRY);
        assert_eq!(call(&d, BOOM, &[]), HeldCallOutcome::Failed(CAP_REVOKED));
        assert_eq!(call(&d, PAIR, &[5]), HeldCallOutcome::Failed(CAP_REVOKED));
        assert_eq!(d.finish_held(), Some(Trap::Unreachable));
    });
}

/// So does its exit.
#[test]
fn an_exit_in_an_activation_ends_the_domain() {
    bounded(|| {
        let (d, _pb) = start(ENTRY);
        assert_eq!(call(&d, QUIT, &[]), HeldCallOutcome::Failed(CAP_REVOKED));
        assert_eq!(d.finish_held(), Some(Trap::Exit(3)));
    });
}

/// A held domain is a process: a thread its entry spawned runs on after the entry returns, and a
/// call releases it, joins it and answers what it computed.
#[test]
fn a_thread_the_entry_spawned_runs_on_between_calls() {
    bounded(|| {
        let (d, _pb) = start(ENTRY_WITH_WORKER);
        assert_eq!(
            call(&d, JOIN_WORKER, &[]),
            HeldCallOutcome::Results(vec![70])
        );
    });
}

/// A resting domain whose every thread waits is idle, not deadlocked: its embedder can always call in.
#[test]
fn a_resting_domain_whose_threads_all_wait_is_idle() {
    bounded(|| {
        let (d, _pb) = start(ENTRY_WITH_WORKER);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(
            call(&d, JOIN_WORKER, &[]),
            HeldCallOutcome::Results(vec![70])
        );
        assert_eq!(d.finish_held(), None);
    });
}

/// A call that parks lets the next call in: here the second call is what releases the first.
#[test]
fn a_parked_call_lets_the_next_call_in() {
    bounded(|| {
        let (d, _pb) = start(ENTRY);
        let d = Arc::new(d);
        let waiter = std::thread::spawn({
            let d = Arc::clone(&d);
            move || call(&d, WAIT_SIGNAL, &[])
        });
        assert_eq!(call(&d, SIGNAL, &[]), HeldCallOutcome::Results(vec![1]));
        assert_eq!(
            waiter.join().expect("the waiter"),
            HeldCallOutcome::Results(vec![1])
        );
    });
}

/// A call parked when the domain ends answers the end, as a call into a dead domain does: here one
/// waits on a signal that never comes, and another call traps.
#[test]
fn a_parked_call_answers_the_domains_end() {
    bounded(|| {
        let (d, _pb) = start(ENTRY);
        let d = Arc::new(d);
        let waiter = std::thread::spawn({
            let d = Arc::clone(&d);
            move || call(&d, WAIT_SIGNAL, &[])
        });
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(call(&d, BOOM, &[]), HeldCallOutcome::Failed(CAP_REVOKED));
        assert_eq!(
            waiter.join().expect("the waiter"),
            HeldCallOutcome::Failed(CAP_REVOKED)
        );
    });
}

/// The domain's calls run one at a time: while `observe` spins, no `bump` lands, though they are
/// called at once from other threads.
#[test]
fn calls_run_one_at_a_time() {
    bounded(|| {
        let (d, _pb) = start(ENTRY);
        let d = Arc::new(d);
        for _ in 0..5 {
            let bumpers: Vec<_> = (0..3)
                .map(|_| {
                    let d = Arc::clone(&d);
                    std::thread::spawn(move || call(&d, BUMP, &[]))
                })
                .collect();
            assert_eq!(
                call(&d, OBSERVE, &[SPIN]),
                HeldCallOutcome::Results(vec![0])
            );
            for b in bumpers {
                assert!(matches!(
                    b.join().expect("a bumper"),
                    HeldCallOutcome::Results(_)
                ));
            }
        }
    });
}

fn a_child_calls_its_held_parent(entry: u32) {
    bounded(move || {
        let m = module(&parent());
        let (cfg, args) = child_cfg(CHILD);
        let (d, _) = hold_session(&m, entry, &args, cfg).expect("hold");
        assert_eq!(
            call(&d, JOIN_CHILD, &[]),
            HeldCallOutcome::Results(vec![42])
        );
        assert_eq!(
            call(&d, TOTAL, &[]),
            HeldCallOutcome::Results(vec![42 + 42])
        );
    });
}

/// A call from inside the run waits for the gate as the embedder's do: a child bumps while the
/// embedder's `observe` spins, and no bump lands while it does.
#[test]
fn calls_from_inside_the_run_run_one_at_a_time() {
    bounded(|| {
        let m = module(&parent());
        let (cfg, args) = child_cfg(BUMPER);
        let (d, _) = hold_session(&m, ENTRY_WITH_CHILD, &args, cfg).expect("hold");
        for _ in 0..3 {
            assert_eq!(
                call(&d, OBSERVE, &[LONG_SPIN]),
                HeldCallOutcome::Results(vec![0])
            );
        }
        assert_eq!(
            call(&d, JOIN_CHILD, &[]),
            HeldCallOutcome::Results(vec![BUMPS])
        );
    });
}

#[test]
fn a_call_from_a_child_is_served_while_its_parent_rests() {
    a_child_calls_its_held_parent(ENTRY_WITH_CHILD);
}

/// The same, with the parent's entry waiting 50 ms before it returns, so the child's first call
/// most likely arrives while the entry runs: it waits, and runs once the domain rests.
#[test]
fn a_call_that_arrives_during_the_entry_runs_once_it_returns() {
    a_child_calls_its_held_parent(ENTRY_WITH_CHILD_THEN_WAIT);
}

/// A domain whose entry traps is never held: `start_held` answers the trap.
#[test]
fn a_domain_that_ends_in_its_entry_is_not_held() {
    bounded(|| {
        let m = module(&parent());
        let (cfg, exit, _pb) = exit_cfg();
        let started = hold_session(&m, ENTRY_TRAPS, &[exit], cfg);
        assert!(matches!(started, Err(Trap::Unreachable)));
    });
}

/// Dropping the handle ends the domain, its parked thread included.
#[test]
fn dropping_the_handle_ends_the_domain() {
    bounded(|| drop(start(ENTRY_WITH_WORKER)));
}

/// #3133 — a domain whose handler makes a fiber that outlives its call: `mk(start)` makes a fiber
/// that counts up from 41 and suspends each count, resumes it once first when `start` is not 0, and
/// answers its handle; `go(h)` resumes it and answers `status · 1000 + value`.
const FIBER_MAKER: &str = r#"memory 16
type 0 func (i64) -> (i64)
type 1 interface { mk: 0, go: 0 }
export 0 interface "svc" 1 { mk: 1, go: 2 }
func () -> (i64) {
block 0 () {
  vr = i64.const 1
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vstart: i64) {
  vf = ref.func 3
  vz = i64.const 0
  vk = cont.new vf vz
  vgo = i64.ne vstart vz
  br_if vgo 1(vk) 2(vk)
}
block 1 (vk1: i64) {
  vz1 = i64.const 0
  vs, vv = cont.resume vk1 vz1
  br 2(vk1)
}
block 2 (vk2: i64) {
  return vk2
  }
}
func (i64) -> (i64) {
block 0 (vh: i64) {
  vz = i64.const 0
  vs, vv = cont.resume vh vz
  vs64 = i64.extend_i32_s vs
  vk = i64.const 1000
  vm = i64.mul vs64 vk
  vr = i64.add vm vv
  return vr
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vc = i64.const 41
  br 1(vc)
}
block 1 (vi: i64) {
  vone = i64.const 1
  vj = i64.add vi vone
  vx = suspend vj
  br 1(vj)
  }
}
"#;

/// #3133, #3080 — a domain that makes fibers is held on the JIT, and each call that resumes a fiber
/// pays for its execution from its own loan (both when the fiber is started inside `mk` and when
/// started only on the first `go`).
#[test]
fn a_domain_that_makes_fibers_is_held_on_the_jit_and_charges_as_the_tree_walker() {
    bounded(|| {
        for start in [0, 1] {
            for loan in [u64::MAX, 1_000_000] {
                let m = module(FIBER_MAKER);
                let cfg = RunConfig {
                    mode: RunMode::Parallel,
                    held: true,
                    limits: Limits {
                        fuel: u64::MAX,
                        ..Limits::default()
                    },
                    ..RunConfig::default()
                };
                let (d, results) = hold_session(&m, 0, &[], cfg).expect("hold");
                assert_eq!(results, vec![1]);
                let mut replies = Vec::new();
                let mut lefts = Vec::new();
                let mut fuel = loan;
                replies.push(d.call_held(0, 0, &[start], &mut fuel));
                lefts.push(fuel);
                for _ in 0..3 {
                    let mut fuel = loan;
                    replies.push(d.call_held(0, 1, &[0], &mut fuel));
                    lefts.push(fuel);
                }
                assert_eq!(d.finish_held(), None);
                let want: Vec<HeldCallOutcome> = [0, 42 + start, 43 + start, 44 + start]
                    .map(|v| HeldCallOutcome::Results(vec![v]))
                    .to_vec();
                assert_eq!(
                    replies, want,
                    "start {start}, loan {loan}: fiber handle then counts"
                );
                if loan != u64::MAX {
                    // Each `go` call resumes the fiber through one loop back-edge + suspend.
                    for (i, &rem) in lefts[1..].iter().enumerate() {
                        assert!(
                            rem < loan,
                            "start {start}, go #{i}: resuming call must charge its own loan ({rem} vs {loan})"
                        );
                    }
                }
            }
        }
    });
}

/// #3080 — `mk()` makes a fiber that runs 10,000 back-edges and returns 7, and answers its handle;
/// `go(h)` resumes it to its end and answers what it returned.
const A_LONG_FIBER: &str = r#"memory 16
type 0 func (i64) -> (i64)
type 1 interface { mk: 0, go: 0 }
export 0 interface "svc" 1 { mk: 1, go: 2 }
func () -> (i64) {
block 0 () {
  vr = i64.const 1
  return vr
  }
}
func (i64) -> (i64) {
block 0 (va: i64) {
  vf = ref.func 3
  vz = i64.const 0
  vk = cont.new vf vz
  return vk
  }
}
func (i64) -> (i64) {
block 0 (vh: i64) {
  vz = i64.const 0
  vs, vv = cont.resume vh vz
  return vv
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vz = i64.const 0
  br 1(vz)
}
block 1 (vi: i64) {
  vone = i64.const 1
  vj = i64.add vi vone
  vn = i64.const 10000
  vmore = i64.lt_u vj vn
  br_if vmore 1(vj) 2()
}
block 2 () {
  vr = i64.const 7
  return vr
  }
}
"#;

/// #3080 — the call that resumes a fiber is the one it charges: a fiber made in a call lent plenty
/// runs out of fuel in a later call lent 100, which ends the domain.
#[test]
fn a_fiber_made_in_one_call_runs_out_in_the_call_that_resumes_it() {
    bounded(|| {
        let m = module(A_LONG_FIBER);
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            held: true,
            limits: Limits {
                fuel: u64::MAX,
                ..Limits::default()
            },
            ..RunConfig::default()
        };
        let (d, _) = hold_session(&m, 0, &[], cfg).expect("hold");
        let mut fuel = 1_000_000;
        assert_eq!(
            d.call_held(0, 0, &[0], &mut fuel),
            HeldCallOutcome::Results(vec![0])
        );
        let mut fuel = 100;
        assert_eq!(
            d.call_held(0, 1, &[0], &mut fuel),
            HeldCallOutcome::Failed(CAP_REVOKED)
        );
        assert_eq!(fuel, 0);
        assert_eq!(
            d.finish_held(),
            Some(Trap::OutOfFuel),
            "the second call ends the domain"
        );
    });
}

/// #3133 — an offer of one op, `seven()`, with no fiber op and no serve loop.
const SEVEN: &str = r#"memory 16
type 0 func () -> (i64)
type 1 interface { seven: 0 }
export 0 interface "svc" 1 { seven: 1 }
func () -> (i64) {
block 0 () {
  vr = i64.const 1
  return vr
  }
}
func () -> (i64) {
block 0 () {
  vr = i64.const 7
  return vr
  }
}
"#;

/// #3080, #3138 — a plain call on a held domain charges zero fuel for entry overhead.
#[test]
fn a_domain_whose_units_may_host_fibers_is_held_on_the_jit() {
    bounded(|| {
        let m = module(SEVEN);
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            held: true,
            limits: Limits {
                fuel: u64::MAX,
                ..Limits::default()
            },
            ..RunConfig::default()
        };
        let (d, results) = hold_session(&m, 0, &[], cfg).expect("hold");
        assert_eq!(results, vec![1]);
        let mut fuel = 1_000_000;
        assert_eq!(
            d.call_held(0, 0, &[], &mut fuel),
            HeldCallOutcome::Results(vec![7])
        );
        assert_eq!(fuel, 1_000_000, "handler entry is free (#3138)");
    });
}

/// #3133 — a §14 child whose thread serves one call of its offer `addmul` and ends: the handler
/// makes a fiber over its first argument and leaves its handle at 2048, and the child's root joins
/// the thread and resumes the fiber twice (it suspends 5, then returns `5 + 40`), answering 50.
const SERVES_A_FIBER: &str = r#"memory 12
type 0 func (i64, i64) -> (i64, i64)
type 1 interface { addmul: 0 }
export 0 interface "addmul" 1 { addmul: 1 }
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i64.const 0
  vt = thread.spawn 2 vz vz
  vs, vv = thread.join vt
  vat = i64.const 2048
  vk = i64.load vat
  vrs, vr = cont.resume vk vz
  vrs2, vr2 = cont.resume vk vz
  vsum = i64.add vr vr2
  return vsum
  }
}
func (i64, i64) -> (i64, i64) {
block 0 (va: i64, vb: i64) {
  vf = ref.func 3
  vk = cont.new vf va
  vat = i64.const 2048
  i64.store vat vk
  vs = i64.add va vb
  vm = i64.mul va vb
  return vs, vm
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vz = i32.const 0
  vn = svc.wait vz
  return vn
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vc = i64.const 5
  vx = suspend vc
  vd = i64.add vc vsp
  return vd
  }
}
"#;

/// The root that spawns [`SERVES_A_FIBER`] detached, calls `addmul(40, 2)` through a live offer over
/// its export, joins it, and answers `join · 1_000_000 + sum · 1000 + product`.
fn calls_a_server() -> String {
    format!(
        r#"memory 17

func (i32, i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32, v3: i32) {{
  vrm = i64.const 17416
  i32.store vrm v1
  vrb = i64.const 17420
  i32.store vrb v2
  vrp = i64.const 17408
  v5 = call.cap 6 17 (i64) -> (i32) v0 (vrp)
  v6 = i64.const 0
  v7 = call.cap 6 14 (i32, i64) -> (i32) v0 (v5, v6)
  va = i64.const 40
  vb = i64.const 2
  vsum, vprod = call.cap 268435456 0 (i64, i64) -> (i64, i64) v7 (va, vb)
  vthousand = i64.const 1000
  vsh = i64.mul vsum vthousand
  vcall = i64.add vsh vprod
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) v0 (v5)
  vk = i64.const 1000000
  vm = i64.mul vj vk
  vs = i64.add vm vcall
  return vs
  }}
}}
{rec}"#,
        rec = rec::segment(17408, &SpawnRec::default())
    )
}

/// #3133 — not a held domain; here so the `asan-held` lane runs it. A serve handler runs on its
/// window's context, and a fiber it makes lands in the run's table. When the vCPU that served ended,
/// its serve site went, and the window's context with it, so the child's root resumed the fiber onto
/// freed memory. The fiber now runs on a context of its own. Both Bytecode and Cranelift answer
/// 50 · 1_000_000 + 42_080.
#[test]
fn a_serve_handlers_fiber_outlives_the_thread_that_served() {
    let caller = module(&calls_a_server());
    let server = module(SERVES_A_FIBER);
    for jit in [false, true] {
        let (caller, server) = (Arc::clone(&caller), Arc::clone(&server));
        let exit = bounded(move || {
            let pb = StdPowerbox::new(Vec::new());
            let (caller_eng, server_eng): (Engine, Engine) = if jit {
                (
                    compile_cranelift(&caller).expect("compile caller jit"),
                    compile_cranelift(&server).expect("compile server jit"),
                )
            } else {
                (
                    compile_bytecode(&caller).expect("compile caller bc"),
                    compile_bytecode(&server).expect("compile server bc"),
                )
            };
            let mut cfg = RunConfig {
                mode: RunMode::Parallel,
                limits: Limits {
                    fuel: 5_000_000,
                    ..Limits::default()
                },
                ..RunConfig::default()
            };
            pb.configure_run(&mut cfg);
            cfg.initial_grants.push(InitialGrant {
                name: "instantiator".to_string(),
                kind: GrantKind::Instantiator,
            });
            cfg.initial_grants.push(InitialGrant {
                name: "server_mod".to_string(),
                kind: GrantKind::Module(server_eng),
            });
            cfg.initial_grants.push(InitialGrant {
                name: "server_budget".to_string(),
                kind: GrantKind::BudgetLimits(Limits {
                    fuel: u64::MAX,
                    mem: 1 << 20,
                    tasks: u64::MAX,
                    lanes: u32::MAX,
                }),
            });
            let args = [
                grant_handle(&cfg, "instantiator"),
                grant_handle(&cfg, "server_mod"),
                grant_handle(&cfg, "server_budget"),
                grant_handle(&cfg, "clock"),
            ];
            run(caller_eng, 0, &args, cfg).exit
        });
        assert_eq!(
            exit,
            ContextExit::Returned(vec![50_042_080]),
            "the JIT: {jit}"
        );
    }
}

/// #2877 — a held module that uses `setjmp` and serves no interface: its entry takes a checkpoint
/// and returns, so the domain rests, and every call is refused, because a held domain's activations
/// are calls of its served handlers and it has none.
#[cfg(unix)]
#[test]
fn a_held_domain_with_setjmp_and_no_interface_takes_no_call() {
    bounded(|| {
        let m = module(
            "memory 17
func (i32) -> (i64) {
block 0 (vexit: i32) {
  vb = i64.const 40000
  vs = setjmp vb
  vr = i64.extend_i32_u vs
  vone = i64.const 1
  vt = i64.add vr vone
  return vt
  }
}
",
        );
        let (cfg, exit, _pb) = exit_cfg();
        let (d, results) = hold_session(&m, 0, &[exit], cfg).expect("hold");
        assert_eq!(results, vec![1], "start answers the entry");
        assert_eq!(
            call(&d, 0, &[]),
            HeldCallOutcome::Failed(EINVAL),
            "no op to call"
        );
    });
}

/// #3000 — a held domain whose own activation calls the domain: its child hands the parent the live
/// offer over itself (`keep(me)`, a `cap` the call grants into the parent), and `outer()` then calls
/// `inner()` through it. `inner()` waits on a word nobody sets; `peek()` answers whether it has
/// started, and runs only once it has parked, since the calls run one at a time. `join_child()`
/// joins the child; `kept()` answers whether `keep` has run.
fn self_caller() -> String {
    let child = SpawnRec {
        grants_ptr: 16640,
        grants_n: 1,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
data 16684 "exec"
{rec}type 0 func () -> (i64)
type 1 func (cap) -> (i64)
type 2 func () -> ()
type 3 interface {{ keep: 1, inner: 0, outer: 0, peek: 0, boom: 2, join_child: 0, kept: 0 }}
export 0 interface "svc" 3 {{ keep: 1, inner: 2, outer: 3, peek: 4, boom: 5, join_child: 6, kept: 7 }}

func (i32, i32, i32) -> (i64) {{
block 0 (vi: i32, vm: i32, vb: i32) {{
  vsi = i64.const 16444
  i32.store vsi vi
  vma = i64.const {module_at}
  i32.store vma vm
  vba = i64.const {budget_at}
  i32.store vba vb
  vgh = i32.const {tag}
{grant}  vrp = i64.const 17408
  vch = call.cap 6 17 (i64) -> (i32) vi (vrp)
  vsc = i64.const 16440
  i32.store vsc vch
  vr = i64.const 1
  return vr
  }}
}}

func (cap) -> (i64) {{
block 0 (vme: cap) {{
  va = i64.const 16500
  i32.store va vme
  vk = i64.const 16504
  vone = i32.const 1
  i32.store vk vone
  vr = i64.const 1
  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
  vs = i64.const 16600
  vone = i32.const 1
  i32.store vs vone
  vc = i64.const 16424
  vexp = i32.const 0
  vto = i64.const -1
  vst = i32.atomic.wait vc vexp vto
  vr = i64.const 5
  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
  va = i64.const 16500
  vme = i32.load va
  vr = call.cap 268435456 1 () -> (i64) vme ()
  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
  vs = i64.const 16600
  vv = i32.load vs
  vr = i64.extend_i32_s vv
  return vr
  }}
}}

func () -> () {{
block 0 () {{
  unreachable
  }}
}}

func () -> (i64) {{
block 0 () {{
  vsi = i64.const 16444
  vi = i32.load vsi
  vsc = i64.const 16440
  vch = i32.load vsc
  vst, vv = call.cap 6 1 (i32) -> (i64, i64) vi (vch)
  return vv
  }}
}}

func () -> (i64) {{
block 0 () {{
  vk = i64.const 16504
  vv = i32.load vk
  vr = i64.extend_i32_s vv
  return vr
  }}
}}
"#,
        rec = rec::segment(17408, &child),
        grant = rec::grant("ge", 16640, 16684, 4, "vgh"),
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        tag = GRANT_SERVE_LIVE_TAG as i32,
    )
}

/// The child [`self_caller`] spawns: it resolves `"exec"` and hands it to its parent, `keep(exec)`.
const GIVER: &str = r#"memory 15
data 16384 "exec"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vnp = i64.const 16384
  vl = i64.const 4
  vexec = self.resolve vnp vl
  vr = call.cap 268435456 0 (cap) -> (i64) vexec (vexec)
  return vr
  }
}
"#;

/// #3000 — an activation's own call into its domain that parks, when the domain then ends: the
/// embedder's `outer()` calls `inner()` through the offer over the domain itself, `inner()` parks
/// for good, and the domain is finished. Both calls answer the end, and the run ends.
#[test]
fn a_nested_self_call_parked_at_the_end() {
    bounded(|| {
        let m = module(&self_caller());
        let (cfg, args) = child_cfg(GIVER);
        let (d, _) = hold_session(&m, 0, &args, cfg).expect("hold");
        let d = Arc::new(d);
        assert_eq!(
            call(&d, 5, &[]),
            HeldCallOutcome::Results(vec![1]),
            "the child gave"
        );
        let outer = std::thread::spawn({
            let d = Arc::clone(&d);
            move || call(&d, 2, &[])
        });
        let mut seen = HeldCallOutcome::Results(vec![0]);
        for _ in 0..100_000 {
            seen = call(&d, 3, &[]);
            if seen == HeldCallOutcome::Results(vec![1]) {
                break;
            }
            std::thread::yield_now();
        }
        assert_eq!(
            seen,
            HeldCallOutcome::Results(vec![1]),
            "inner() started and parked"
        );
        assert_eq!(
            call(&d, 4, &[]),
            HeldCallOutcome::Failed(CAP_REVOKED),
            "boom() ends it"
        );
        let outer = outer.join().expect("the outer call");
        assert_eq!(
            outer,
            HeldCallOutcome::Failed(CAP_REVOKED),
            "the outer call answers the end"
        );
    });
}

/// The child [`self_caller`] spawns for the guest's own end: it hands its parent `"exec"`, waits
/// until `inner()` has parked (`peek()` answers 1), and ends the domain itself with `boom()`.
const GIVER_THEN_BOOM: &str = r#"memory 15
data 16384 "exec"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vnp = i64.const 16384
  vl = i64.const 4
  vexec = self.resolve vnp vl
  vr = call.cap 268435456 0 (cap) -> (i64) vexec (vexec)
  br 1(vexec)
}
block 1 (we: i32) {
  vp = call.cap 268435456 3 () -> (i64) we ()
  vone = i64.const 1
  vgo = i64.ne vp vone
  br_if vgo 1(we) 2(we)
}
block 2 (xe: i32) {
  call.cap 268435456 4 () -> () xe ()
  vz = i64.const 0
  return vz
  }
}
"#;

/// #3000 — the same, reached by the guest alone: the embedder makes one call, `outer()`, and the
/// domain's own child ends the domain once `inner()` has parked. The call answers the end.
#[test]
fn a_nested_self_call_parked_when_the_guest_ends_its_domain() {
    bounded(|| {
        let m = module(&self_caller());
        let (cfg, args) = child_cfg(GIVER_THEN_BOOM);
        let (d, _) = hold_session(&m, 0, &args, cfg).expect("hold");
        let mut kept = HeldCallOutcome::Results(vec![0]);
        for _ in 0..1_000_000 {
            kept = call(&d, 6, &[]);
            if kept != HeldCallOutcome::Results(vec![0]) {
                break;
            }
            std::thread::yield_now();
        }
        assert_eq!(
            kept,
            HeldCallOutcome::Results(vec![1]),
            "the child kept its offer in the parent"
        );
        assert_eq!(call(&d, 2, &[]), HeldCallOutcome::Failed(CAP_REVOKED));
        assert_eq!(d.finish_held(), Some(Trap::Unreachable));
    });
}

/// #2993 — a held domain whose module names no `Instantiator`, thread or fiber op, and whose child
/// comes from a §22 unit it installs.
fn unit_spawner() -> String {
    const SPAWN: &str = "memory 17\nfunc (i64, i64) -> (i64) {\nblock 0 (vi: i64, vr: i64) {\n  vi32 = i32.wrap_i64 vi\n  vch = call.cap 6 17 (i64) -> (i32) vi32 (vr)\n  vc64 = i64.extend_i32_u vch\n  return vc64\n  }\n}\n";
    const JOIN: &str = "memory 17\nfunc (i64, i64) -> (i64) {\nblock 0 (vi: i64, vc: i64) {\n  vi32 = i32.wrap_i64 vi\n  vc32 = i32.wrap_i64 vc\n  vst, vv = call.cap 6 1 (i32) -> (i64, i64) vi32 (vc32)\n  vk = i64.const 1000\n  vs = i64.mul vst vk\n  vr = i64.add vs vv\n  return vr\n  }\n}\n";
    const WAIT: &str = "memory 17\nfunc (i64, i64) -> (i64) {\nblock 0 (va: i64, vb: i64) {\n  vexp = i32.const 0\n  vto = i64.const -1\n  vst = i32.atomic.wait va vexp vto\n  vr = i64.extend_i32_s vst\n  return vr\n  }\n}\n";
    const KILL: &str = "memory 17\nfunc (i64, i64) -> (i64) {\nblock 0 (vi: i64, vc: i64) {\n  vi32 = i32.wrap_i64 vi\n  vc32 = i32.wrap_i64 vc\n  vr = call.cap 6 12 (i32) -> (i32) vi32 (vc32)\n  vr64 = i64.extend_i32_s vr\n  return vr64\n  }\n}\n";
    let units: Vec<Vec<u8>> = [SPAWN, JOIN, WAIT, KILL]
        .iter()
        .map(|u| temen_encode::encode_module(&module(u)))
        .collect();
    let child = SpawnRec {
        grants_ptr: 16640,
        grants_n: 1,
        ..SpawnRec::default()
    };
    let data: String = (units.iter().enumerate())
        .map(|(i, u)| {
            let bytes: String = u.iter().map(|b| format!("\\x{b:02x}")).collect();
            format!("data {} \"{bytes}\"\n", 20480 + 1024 * i)
        })
        .collect();
    let install: String = (units.iter().enumerate())
        .map(|(i, u)| {
            format!(
                "  vu{i} = i64.const {at}\n  vn{i} = i64.const {len}\n  \
                 vk{i} = call.cap 11 0 (i64, i64) -> (i64) vjit (vu{i}, vn{i})\n  \
                 vc{i} = call.cap 11 3 (i64) -> (i64) vjit (vk{i})\n  \
                 vs{i} = i64.const {slot}\n  i64.store vs{i} vc{i}\n",
                at = 20480 + 1024 * i,
                len = u.len(),
                slot = 16800 + 8 * i,
            )
        })
        .collect();
    let unit = |i: usize, p: &str, a: &str, b: &str, r: &str| {
        format!(
            "  {p}sa = i64.const {slot}\n  {p}c = i64.load {p}sa\n  {p}cs = i32.wrap_i64 {p}c\n  \
             {r} = call.dyn (i64, i64) -> (i64) {p}cs ({a}, {b})\n",
            slot = 16800 + 8 * i,
        )
    };
    let handles =
        "  vsi = i64.const 16444\n  vi32 = i32.load vsi\n  vi = i64.extend_i32_u vi32\n  \
                   vsc = i64.const 16440\n  vch32 = i32.load vsc\n  vch = i64.extend_i32_u vch32\n";
    format!(
        r#"memory 17
data 16684 "exec"
{data}{rec}type 0 func () -> (i64)
type 1 func () -> ()
type 2 interface {{ ping: 0, join: 0, wait: 0, kill: 0, peek: 0, boom: 1 }}
export 0 interface "svc" 2 {{ ping: 1, join: 2, wait: 3, kill: 4, peek: 5, boom: 6 }}

func (i32, i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vm: i32, vb: i32, vjit: i32) {{
  vsi = i64.const 16444
  i32.store vsi vinst
  vma = i64.const {module_at}
  i32.store vma vm
  vba = i64.const {budget_at}
  i32.store vba vb
  vgh = i32.const {tag}
{grant}{install}  vi = i64.extend_i32_u vinst
  vrec = i64.const 17408
{spawn}  vch32 = i32.wrap_i64 vch
  vsc = i64.const 16440
  i32.store vsc vch32
  vr = i64.const 1
  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
  vr = i64.const 1
  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
{handles}{join}  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
  vs = i64.const 16600
  vone = i32.const 1
  i32.store vs vone
  vw = i64.const 16424
  vz = i64.const 0
{wait}  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
{handles}{kill}  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
  vs = i64.const 16600
  vv = i32.load vs
  vr = i64.extend_i32_s vv
  return vr
  }}
}}

func () -> () {{
block 0 () {{
  unreachable
  }}
}}
"#,
        rec = rec::segment(17408, &child),
        grant = rec::grant("ge", 16640, 16684, 4, "vgh"),
        spawn = unit(0, "p", "vi", "vrec", "vch"),
        join = unit(1, "p", "vi", "vch", "vr"),
        wait = unit(2, "p", "vw", "vz", "vr"),
        kill = unit(3, "p", "vi", "vch", "vr"),
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        tag = GRANT_SERVE_LIVE_TAG as i32,
    )
}

/// A child for [`unit_spawner`] that calls `op` on its parent through `"exec"` and returns the
/// answer plus 40.
fn unit_child(op: u32) -> String {
    format!(
        r#"memory 15
data 16384 "exec"
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vnp = i64.const 16384
  vl = i64.const 4
  vexec = self.resolve vnp vl
  vr = call.cap 268435456 {op} () -> (i64) vexec ()
  vk = i64.const 40
  vr2 = i64.add vr vk
  return vr2
  }}
}}
"#
    )
}

/// Hold [`unit_spawner`], its child calling `op`.
fn hold_unit_spawner(op: u32) -> DomainSession {
    let m = module(&unit_spawner());
    let (mut cfg, mut args) = child_cfg(&unit_child(op));
    cfg = cfg.with_jit_config(JitGrantConfig::new(8).with_quota(4, 1 << 20));
    args.push(grant_handle(&cfg, "jit"));
    hold_session(&m, 0, &args, cfg).expect("hold").0
}

/// Wait, within a bound, until the child's `wait()` has started: `peek()` answers 1.
fn until_the_child_waits(d: &DomainSession) {
    let mut seen = HeldCallOutcome::Results(vec![0]);
    for _ in 0..1_000_000 {
        seen = call(d, 4, &[]);
        if seen != HeldCallOutcome::Results(vec![0]) {
            break;
        }
        std::thread::yield_now();
    }
    assert_eq!(
        seen,
        HeldCallOutcome::Results(vec![1]),
        "the child's wait() started"
    );
}

mod unit_children {
    use super::*;

    /// #2993 — a child that an installed unit spawned calls its held parent and is answered.
    #[test]
    fn a_child_an_installed_unit_spawned_calls_its_held_parent() {
        bounded(|| {
            let d = hold_unit_spawner(0);
            assert_eq!(call(&d, 1, &[]), HeldCallOutcome::Results(vec![41]));
        });
    }

    /// #2993 — the domain ends while that child's call is parked in it: the call unwinds, and the
    /// domain's end returns.
    #[test]
    fn a_unit_childs_call_parked_at_its_parents_end_unwinds() {
        bounded(|| {
            let d = hold_unit_spawner(2);
            until_the_child_waits(&d);
            assert_eq!(
                call(&d, 5, &[]),
                HeldCallOutcome::Failed(CAP_REVOKED),
                "boom() ends it"
            );
            drop(d);
        });
    }

    /// #2993 — the child is killed while its call is parked in its held parent: the parent's end
    /// waits for it cleanly before tearing down.
    #[test]
    fn a_killed_unit_childs_parked_call_ends_before_its_parent() {
        bounded(|| {
            let d = hold_unit_spawner(2);
            until_the_child_waits(&d);
            assert_eq!(
                call(&d, 3, &[]),
                HeldCallOutcome::Results(vec![0]),
                "kill()"
            );
            let killed = temen_ir::trap_code::THREAD_FAULT * 1000;
            assert_eq!(
                call(&d, 1, &[]),
                HeldCallOutcome::Results(vec![killed]),
                "join()"
            );
            drop(d);
        });
    }
}

/// [`self_caller`] whose `outer()` calls `kept()` through the offer over the domain itself, and
/// whose `kept()` counts 100 down: a nested activation with work of its own.
fn nested_counter() -> String {
    let s = self_caller().replacen(
        "  vr = call.cap 268435456 1 () -> (i64) vme ()\n",
        "  vr = call.cap 268435456 6 () -> (i64) vme ()\n",
        1,
    );
    let kept = "func () -> (i64) {\nblock 0 () {\n  vk = i64.const 16504\n  vv = i32.load vk\n  vr = i64.extend_i32_s vv\n  return vr\n  }\n}\n";
    let counts = "func () -> (i64) {\nblock 0 () {\n  vn = i64.const 100\n  br 1(vn)\n}\nblock 1 (vi: i64) {\n  vone = i64.const 1\n  vj = i64.sub vi vone\n  vd = i64.eqz vj\n  br_if vd 2(vj) 1(vj)\n}\nblock 2 (vr: i64) {\n  vk = i64.const 42\n  return vk\n  }\n}\n";
    assert!(s.contains(kept), "the fixture's kept()");
    s.replacen(kept, counts, 1)
}

/// `outer()` of [`nested_counter`] on a loan of `loan`: its reply and what it burned.
fn nested_outer(loan: u64) -> (HeldCallOutcome, u64) {
    bounded(move || {
        let m = module(&nested_counter());
        let (cfg, args) = child_cfg(GIVER);
        let (d, _) = hold_session(&m, 0, &args, cfg).expect("hold");
        assert_eq!(
            call(&d, 5, &[]),
            HeldCallOutcome::Results(vec![1]),
            "the child gave"
        );
        let mut fuel = loan;
        let reply = d.call_held(0, 2, &[], &mut fuel);
        (reply, loan - fuel)
    })
}

/// #3069 — a nested activation on a loan can burn all of it: the waiting caller hands back what its
/// draw left before the call, as it cannot run meanwhile. An activation's entry is free (#3138).
#[test]
fn a_nested_activation_on_the_jit_can_burn_its_whole_loan() {
    let (done, cost) = nested_outer(1_000_000);
    assert_eq!(done, HeldCallOutcome::Results(vec![42]));
    assert_eq!(
        cost, 99,
        "the inner loop's 99 back-edges: an activation's entry is free (#3138)"
    );
    assert_eq!(
        nested_outer(cost),
        (HeldCallOutcome::Results(vec![42]), cost)
    );
    assert_eq!(
        nested_outer(cost - 1),
        (HeldCallOutcome::Failed(CAP_REVOKED), cost - 1)
    );
}

/// #3158 — the back-edges of [`qh_held`]'s `spin()`: many quanta of work.
const QH_HANDLER_TURNS: u64 = 200_000_000;
/// #3158 — the back-edges of [`qh_spinner`]: it outlasts the handler.
const QH_SPIN_TURNS: u64 = 2_000_000_000;

/// #3158 — a held domain whose entry spawns three §14 children: two spinners, and a caller holding
/// the domain's own offer as `"exec"`. Its `spin()` never parks and runs [`QH_HANDLER_TURNS`]
/// back-edges; `join_c()` joins the caller and answers `1000·status + value`.
fn qh_held() -> String {
    let c = SpawnRec {
        grants_ptr: 16640,
        grants_n: 1,
        ..SpawnRec::default()
    };
    let d = SpawnRec::default();
    format!(
        r#"memory 17
data 16684 "exec"
{rec_c}{rec_d1}{rec_d2}type 0 func () -> (i64)
type 1 interface {{ spin: 0, join_c: 0 }}
export 0 interface "svc" 1 {{ spin: 1, join_c: 2 }}

func (i32, i32, i32, i32) -> (i64) {{
block 0 (vi: i32, vmc: i32, vmd: i32, vb: i32) {{
  vsi = i64.const 16444
  i32.store vsi vi
  vd1m = i64.const {d1_module}
  i32.store vd1m vmd
  vd1b = i64.const {d1_budget}
  i32.store vd1b vb
  vd1r = i64.const 17536
  vd1 = call.cap 6 17 (i64) -> (i32) vi (vd1r)
  vd2m = i64.const {d2_module}
  i32.store vd2m vmd
  vd2b = i64.const {d2_budget}
  i32.store vd2b vb
  vd2r = i64.const 17664
  vd2 = call.cap 6 17 (i64) -> (i32) vi (vd2r)
  vcm = i64.const {c_module}
  i32.store vcm vmc
  vcb = i64.const {c_budget}
  i32.store vcb vb
  vgh = i32.const {tag}
{grant}  vcr = i64.const 17408
  vc = call.cap 6 17 (i64) -> (i32) vi (vcr)
  vsc = i64.const 16440
  i32.store vsc vc
  vr = i64.const 1
  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
  vz = i64.const 0
  br 1(vz)
}}
block 1 (vi: i64) {{
  vone = i64.const 1
  vj = i64.add vi vone
  vn = i64.const {QH_HANDLER_TURNS}
  vmore = i64.lt_u vj vn
  br_if vmore 1(vj) 2()
}}
block 2 () {{
  v42 = i64.const 42
  return v42
  }}
}}

func () -> (i64) {{
block 0 () {{
  vsi = i64.const 16444
  vi = i32.load vsi
  vsc = i64.const 16440
  vc = i32.load vsc
  vst, vv = call.cap 6 1 (i32) -> (i64, i64) vi (vc)
  vk = i64.const 1000
  vsk = i64.mul vst vk
  vr = i64.add vsk vv
  return vr
  }}
}}
"#,
        rec_c = rec::segment(17408, &c),
        rec_d1 = rec::segment(17536, &d),
        rec_d2 = rec::segment(17664, &d),
        grant = rec::grant("ge", 16640, 16684, 4, "vgh"),
        c_module = 17408 + SpawnRec::MODULE_AT,
        c_budget = 17408 + SpawnRec::BUDGET_AT,
        d1_module = 17536 + SpawnRec::MODULE_AT,
        d1_budget = 17536 + SpawnRec::BUDGET_AT,
        d2_module = 17664 + SpawnRec::MODULE_AT,
        d2_budget = 17664 + SpawnRec::BUDGET_AT,
        tag = GRANT_SERVE_LIVE_TAG as i32,
    )
}

/// The caller child: answers what `spin()` through `"exec"` answers.
const QH_CALLER: &str = r#"memory 15
data 16384 "exec"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vnp = i64.const 16384
  vl = i64.const 4
  vexec = self.resolve vnp vl
  vr = call.cap 268435456 0 () -> (i64) vexec ()
  return vr
  }
}
"#;

/// A child that spins [`QH_SPIN_TURNS`] back-edges and never parks.
fn qh_spinner() -> String {
    format!(
        "memory 15\nfunc (i64) -> (i64) {{\nblock 0 (v0: i64) {{\n  vz = i64.const 0\n  br 1(vz)\n}}\nblock 1 (vi: i64) {{\n  vone = i64.const 1\n  vj = i64.add vi vone\n  vn = i64.const {QH_SPIN_TURNS}\n  vmore = i64.lt_u vj vn\n  br_if vmore 1(vj) 2()\n}}\nblock 2 () {{\n  vz2 = i64.const 0\n  return vz2\n  }}\n}}\n"
    )
}

/// #3158 — a quantum that ends inside a handler run inline on a child's stack does not park it.
/// Under ASan too (`asan-held`): the stack checks read the stack pointer's register, not a local's
/// address, which ASan's fake stack puts on neither the thread's stack nor a fiber's.
#[test]
fn a_quantum_ending_inside_a_handler_run_inline_on_a_pool_task_does_not_park_it() {
    let reply = bounded(|| {
        let m = module(&qh_held());
        let caller_eng = compile_cranelift(&module(QH_CALLER)).expect("compile caller");
        let spinner_eng = compile_cranelift(&module(&qh_spinner())).expect("compile spinner");
        let mut cfg = RunConfig {
            mode: RunMode::Parallel,
            held: true,
            limits: Limits {
                fuel: u64::MAX,
                ..Limits::default()
            },
            ..RunConfig::default()
        };
        cfg.initial_grants.push(InitialGrant {
            name: "instantiator".to_string(),
            kind: GrantKind::Instantiator,
        });
        cfg.initial_grants.push(InitialGrant {
            name: "caller_mod".to_string(),
            kind: GrantKind::Module(caller_eng),
        });
        cfg.initial_grants.push(InitialGrant {
            name: "spinner_mod".to_string(),
            kind: GrantKind::Module(spinner_eng),
        });
        cfg.initial_grants.push(InitialGrant {
            name: "child_budget".to_string(),
            kind: GrantKind::BudgetLimits(Limits {
                fuel: u64::MAX,
                mem: 1 << 20,
                tasks: u64::MAX,
                lanes: u32::MAX,
            }),
        });
        let args = [
            grant_handle(&cfg, "instantiator"),
            grant_handle(&cfg, "caller_mod"),
            grant_handle(&cfg, "spinner_mod"),
            grant_handle(&cfg, "child_budget"),
        ];
        let (d, _) = hold_session(&m, 0, &args, cfg).expect("hold");
        call(&d, 1, &[])
    });
    assert_eq!(
        reply,
        HeldCallOutcome::Results(vec![42]),
        "the caller joined, answering 42"
    );
}

/// Legacy `temen_run::hold(Executor::Jit, ...)` fallback-to-`Executor::TreeWalker` tests — kept
/// gated behind `#[cfg(feature = "legacy-host")]` until Stage 3c-B4b-3 deletes `held.rs`.
#[cfg(feature = "legacy-host")]
mod legacy_hold_fallback {
    use super::*;
    use temen_interp::{Executor, HeldDomain, Host, Reply, Trap as InterpTrap, Value};

    fn host_for(m: &Arc<temen_ir::Module>) -> (Host, i32) {
        let mut host = Host::new();
        host.set_self_module(m);
        let exit = host.grant_exit();
        (host, exit)
    }

    fn legacy_child_host(m: &Arc<temen_ir::Module>, child: &str) -> (Host, Vec<Value>) {
        let mut host = Host::new();
        host.set_self_module(m);
        let args = vec![
            Value::I32(host.grant_instantiator()),
            Value::I32(host.grant_module(&module(child))),
            Value::I32(host.grant_budget(-1, 1 << 20, -1)),
        ];
        (host, args)
    }

    fn legacy_call(d: &HeldDomain, op: u32, args: &[i64]) -> Reply {
        let mut fuel = 1_000_000;
        d.call(0, op, args, &mut fuel)
    }

    #[test]
    fn a_durable_domain_is_refused() {
        for on in [Executor::TreeWalker, Executor::Jit] {
            bounded(move || {
                let m = module(&parent());
                let (mut host, exit) = host_for(&m);
                host.set_durable(true);
                let started = temen_run::hold(on, m, ENTRY, &[Value::I32(exit)], u64::MAX, host);
                assert!(matches!(started, Err((InterpTrap::ThreadFault, _))));
            });
        }
    }

    const SERVING: &str = r#"memory 16
type 0 func () -> (i64)
type 1 interface { seven: 0 }
export 0 interface "svc" 1 { seven: 1 }
func () -> (i64) {
block 0 () {
  vr = i64.const 1
  return vr
  }
}
func () -> (i64) {
block 0 () {
  vr = i64.const 7
  return vr
  }
}
func () -> (i64) {
block 0 () {
  vz = i32.const 0
  vn = svc.wait vz
  return vn
  }
}
"#;

    #[test]
    fn a_domain_that_serves_is_held_by_the_tree_walker_on_the_jit() {
        bounded(|| {
            let m = module(SERVING);
            let mut host = Host::new();
            host.set_self_module(&m);
            let started = temen_run::hold(Executor::Jit, m, 0, &[], u64::MAX, host);
            let (d, results) = started.unwrap_or_else(|(t, _)| panic!("the entry ends in {t:?}"));
            assert_eq!(d.executor(), Executor::TreeWalker);
            assert_eq!(results, vec![Value::I64(1)]);
            assert_eq!(legacy_call(&d, 0, &[]), Reply::Results(vec![7]));
        });
    }

    #[test]
    fn a_held_module_with_setjmp_that_serves_answers_its_calls() {
        for on in [Executor::TreeWalker, Executor::Jit] {
            bounded(move || {
                let m = module(
                    r#"memory 17
type 0 func () -> (i64)
type 1 interface { seven: 0 }
export 0 interface "svc" 1 { seven: 1 }
func (i32) -> (i64) {
block 0 (vexit: i32) {
  vb = i64.const 40000
  vs = setjmp vb
  vr = i64.extend_i32_u vs
  vone = i64.const 1
  vt = i64.add vr vone
  return vt
  }
}
func () -> (i64) {
block 0 () {
  v7 = i64.const 7
  return v7
  }
}
"#,
                );
                let (host, exit) = host_for(&m);
                let started = temen_run::hold(on, m, 0, &[Value::I32(exit)], u64::MAX, host);
                let (d, results) =
                    started.unwrap_or_else(|(t, _)| panic!("the entry ends in {t:?}"));
                assert_eq!(results, vec![Value::I64(1)], "start answers the entry");
                assert_eq!(legacy_call(&d, 0, &[]), Reply::Results(vec![7]));
            });
        }
    }

    #[test]
    fn an_activations_call_of_an_installed_unit_traps_on_the_interpreters() {
        bounded(|| {
            let m = module(&unit_spawner());
            let mut host = Host::new();
            host.set_self_module(&m);
            let jit = temen_run::grant_jit(&mut host, &m, 0);
            host.set_jit_quota(4, 1 << 20);
            let args = [
                Value::I32(host.grant_instantiator()),
                Value::I32(host.grant_module(&module(&unit_child(0)))),
                Value::I32(host.grant_budget(-1, 1 << 20, -1)),
                Value::I32(jit),
            ];
            let (d, _) = temen_run::hold(Executor::TreeWalker, m, 0, &args, u64::MAX, host)
                .unwrap_or_else(|(t, _)| panic!("the entry ends in {t:?}"));
            assert_eq!(legacy_call(&d, 1, &[]), Reply::Failed(CAP_REVOKED));
            let (_, end) = d.end();
            assert_eq!(end, Some(InterpTrap::IndirectCallType));
        });
    }

    const A_UNIT_THAT_RUNS_A_PARENT_FIBER: &str = "memory 16
func (i64, i64) -> (i64) {
block 0 (vmode: i64, vh: i64) {
  vz = i64.const 0
  vresume = i64.ne vmode vz
  br_if vresume 2(vh) 1()
}
block 1 () {
  vf = ref.func 1
  vsp = i64.const 32768
  vk = cont.new vf vsp
  vz1 = i64.const 0
  vs, vv = cont.resume vk vz1
  return vk
}
block 2 (vk2: i64) {
  vz2 = i64.const 0
  vs2, vv2 = cont.resume vk2 vz2
  return vv2
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vsus = ref.func 2
  vparent = i32.const 3
  vr = call.dyn (i32) -> (i64) vparent (vsus)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vy = suspend vx
  return vy
  }
}
";

    const A_UNIT_FIBER_CROSSES_CALLS: &str = r#"memory 16
type 0 func () -> (i64)
type 1 func (i64) -> (i64)
type 2 interface { mk: 0, go: 1 }
export 0 interface "svc" 2 { mk: 1, go: 2 }
func (i32) -> (i64) {
block 0 (vjit: i32) {
  vblob = i64.const 20480
  vlen = i64.const LEN
  vu = call.cap 11 0 (i64, i64) -> (i64) vjit (vblob, vlen)
  vslot = call.cap 11 3 (i64) -> (i64) vjit (vu)
  vat = i64.const 16384
  i64.store vat vslot
  return vslot
  }
}
func () -> (i64) {
block 0 () {
  vat = i64.const 16384
  vslot = i64.load vat
  vs = i32.wrap_i64 vslot
  vz = i64.const 0
  vh = call.dyn (i64, i64) -> (i64) vs (vz, vz)
  return vh
  }
}
func (i64) -> (i64) {
block 0 (vh: i64) {
  vat = i64.const 16384
  vslot = i64.load vat
  vs = i32.wrap_i64 vslot
  vone = i64.const 1
  vr = call.dyn (i64, i64) -> (i64) vs (vone, vh)
  return vr
  }
}
func (i32) -> (i64) {
block 0 (vsus: i32) {
  vz = i64.const 0
  br 1(vz, vsus)
}
block 1 (vi: i64, vs1: i32) {
  vone = i64.const 1
  vj = i64.add vi vone
  vn = i64.const 1000
  vmore = i64.lt_u vj vn
  br_if vmore 1(vj, vs1) 2(vs1)
}
block 2 (vs2: i32) {
  vz1 = i64.const 0
  vx = call.dyn (i64) -> (i64) vs2 (vz1)
  vz2 = i64.const 0
  br 3(vz2)
}
block 3 (vi2: i64) {
  vone2 = i64.const 1
  vj2 = i64.add vi2 vone2
  vn2 = i64.const 1000
  vmore2 = i64.lt_u vj2 vn2
  br_if vmore2 3(vj2) 4()
}
block 4 () {
  v7 = i64.const 7
  return v7
  }
}
"#;

    #[test]
    fn a_domain_whose_units_may_host_fibers_and_that_drives_jit_is_held_by_the_tree_walker() {
        let unit =
            temen_text::parse_module(A_UNIT_THAT_RUNS_A_PARENT_FIBER).expect("parse the unit");
        temen_verify::verify_module(&unit).expect("verify the unit");
        let blob = temen_encode::encode_module(&unit);
        let escaped: String = blob.iter().map(|b| format!("\\x{b:02x}")).collect();
        let src = format!(
            "{}data 20480 \"{escaped}\"\n",
            A_UNIT_FIBER_CROSSES_CALLS.replace("LEN", &blob.len().to_string())
        );
        let on = |on: Executor| {
            let src = src.clone();
            bounded(move || {
                let m = module(&src);
                let mut host = Host::new();
                host.set_self_module(&m);
                let jit = temen_run::grant_jit_fibers(&mut host, &m, 4);
                let started = temen_run::hold(on, m, 0, &[Value::I32(jit)], u64::MAX, host);
                let (d, _) = started.unwrap_or_else(|(t, _)| panic!("the entry ends in {t:?}"));
                assert_eq!(d.executor(), Executor::TreeWalker, "asked for {on:?}");
                let mut fuel = 1_000_000;
                let made = (d.call(0, 0, &[], &mut fuel), fuel);
                let handle = match &made.0 {
                    Reply::Results(r) => r[0],
                    other => panic!("mk(): {other:?}"),
                };
                let mut fuel = 1_000_000;
                let resumed = (d.call(0, 1, &[handle], &mut fuel), fuel);
                (made, resumed)
            })
        };
        let oracle = on(Executor::TreeWalker);
        assert_eq!(oracle.1 .0, Reply::Results(vec![7]), "the fiber returned 7");
        assert_eq!(on(Executor::Jit), oracle);
    }

    fn fiber_self_caller() -> String {
        let s = nested_counter();
        let outer = "  va = i64.const 16500\n  vme = i32.load va\n  vr = call.cap 268435456 6 () -> (i64) vme ()\n  return vr\n";
        assert!(s.contains(outer), "outer()");
        let fiber_outer = "  vf = i32.const 8\n  vsp = i64.const 40960\n  vk = cont.new vf vsp\n  vz = i64.const 0\n  vs1, vv1 = cont.resume vk vz\n  vs2, vv2 = cont.resume vk vz\n  vs1w = i64.extend_i32_u vs1\n  vs2w = i64.extend_i32_u vs2\n  vm1 = i64.const 1000000\n  vm2 = i64.const 1000\n  va1 = i64.mul vs1w vm1\n  va2 = i64.mul vs2w vm2\n  vb = i64.add va1 va2\n  vr = i64.add vb vv2\n  return vr\n";
        let s = s.replacen(outer, fiber_outer, 1);
        format!("{s}\nfunc (i64, i64) -> (i64) {{\nblock 0 (vsp: i64, varg: i64) {{\n  va = i64.const 16500\n  vme = i32.load va\n  vr = call.cap 268435456 6 () -> (i64) vme ()\n  return vr\n  }}\n}}\n")
    }

    #[test]
    fn a_fibers_call_into_its_own_held_domain_is_held_by_the_tree_walker() {
        for on in [Executor::TreeWalker, Executor::Jit] {
            let (reply, charged, executor) = bounded(move || {
                let m = module(&fiber_self_caller());
                let (host, args) = legacy_child_host(&m, GIVER);
                let started = temen_run::hold(on, m, 0, &args, u64::MAX, host);
                let (d, _) = started.unwrap_or_else(|(t, _)| panic!("the entry ends in {t:?}"));
                assert_eq!(
                    legacy_call(&d, 5, &[]),
                    Reply::Results(vec![1]),
                    "the child gave"
                );
                let mut fuel = 1_000_000u64;
                let reply = d.call(0, 2, &[], &mut fuel);
                (reply, 1_000_000 - fuel, d.executor())
            });
            assert_eq!(executor, Executor::TreeWalker, "asked for {on:?}");
            assert_eq!(
                (reply, charged),
                (Reply::Results(vec![3_003_000]), 2),
                "asked for {on:?}"
            );
        }
    }

    #[derive(Clone, Copy)]
    enum FiberCallsIn {
        BuiltinsId,
        InvokedUnit,
    }

    fn unit_blob(src: &str) -> (String, usize) {
        let unit = temen_text::parse_module(src).expect("parse the unit");
        temen_verify::verify_module(&unit).expect("verify the unit");
        let blob = temen_encode::encode_module(&unit);
        let escaped: String = blob.iter().map(|b| format!("\\x{b:02x}")).collect();
        (format!("data 20480 \"{escaped}\"\n"), blob.len())
    }

    const A_UNIT_THAT_CALLS_KEPT: &str = "memory 17\nfunc () -> (i64) {\nblock 0 () {\n  va = i64.const 16500\n  vme = i32.load va\n  vr = call.cap 268435456 3 () -> (i64) vme ()\n  return vr\n  }\n}\n";

    fn fiber_offer_caller(how: FiberCallsIn) -> String {
        let child = SpawnRec {
            grants_ptr: 16640,
            grants_n: 2,
            ..SpawnRec::default()
        };
        let fiber_outer = "  vf = i32.const 6\n  vsp = i64.const 40960\n  vk = cont.new vf vsp\n  vz = i64.const 0\n  vs1, vv1 = cont.resume vk vz\n  vs2, vv2 = cont.resume vk vz\n  vs1w = i64.extend_i32_u vs1\n  vs2w = i64.extend_i32_u vs2\n  vm1 = i64.const 1000000\n  vm2 = i64.const 1000\n  va1 = i64.mul vs1w vm1\n  va2 = i64.mul vs2w vm2\n  vsum = i64.add va1 va2\n  vr = i64.add vsum vv2\n  return vr\n";
        let (body, blob, install, outer) = match how {
            FiberCallsIn::BuiltinsId => (
                "  va = i64.const 16500\n  vme = i32.load va\n  vz = i64.const 0\n  vr = call.cap 0 1 (i64, i64) -> (i64) vme (vz, vz)\n  return vr\n".to_string(),
                String::new(),
                String::new(),
                fiber_outer.to_string(),
            ),
            FiberCallsIn::InvokedUnit => {
                let (blob, len) = unit_blob(A_UNIT_THAT_CALLS_KEPT);
                (
                    format!("  vj = i64.const 16520\n  vjit = i32.load vj\n  vb = i64.const 20480\n  vl = i64.const {len}\n  vu = call.cap 11 0 (i64, i64) -> (i64) vjit (vb, vl)\n  vr = call.cap 11 1 (i64) -> (i64) vjit (vu)\n  return vr\n"),
                    blob,
                    String::new(),
                    fiber_outer.to_string(),
                )
            }
        };
        let counts = "block 0 () {\n  vn = i64.const 100\n  br 1(vn)\n}\nblock 1 (vi: i64) {\n  vone = i64.const 1\n  vj = i64.sub vi vone\n  vd = i64.eqz vj\n  br_if vd 2(vj) 1(vj)\n}\nblock 2 (vr: i64) {\n  vk = i64.const 42\n  return vk\n  }\n}\n";
        let counts_rw = counts.replacen("block 0 () {", "block 0 (va: i64, vb: i64) {", 1);
        format!(
            r#"memory 17
data 16684 "exec"
data 16690 "strm"
{rec}{blob}type 0 func () -> (i64)
type 1 func (cap) -> (i64)
type 2 func () -> ()
type 3 func (i64, i64) -> (i64)
type 4 interface {{ keep: 1, outer: 0, join_child: 0, kept: 0 }}
type 5 interface {{ read: 3, write: 3, close: 2 }}
export 0 interface "svc" 4 {{ keep: 1, outer: 2, join_child: 3, kept: 7 }}
export 1 interface "strm" 5 {{ read: 4, write: 4, close: 5 }}

func (i32, i32, i32, i32) -> (i64) {{
block 0 (vi: i32, vm: i32, vb: i32, vjit: i32) {{
  vsi = i64.const 16444
  i32.store vsi vi
  vsj = i64.const 16520
  i32.store vsj vjit
{install}  vma = i64.const {module_at}
  i32.store vma vm
  vba = i64.const {budget_at}
  i32.store vba vb
  vgh = i32.const {tag}
{grant}  vgs = i32.const {tag_strm}
{grant_strm}  vrp = i64.const 17408
  vch = call.cap 6 17 (i64) -> (i32) vi (vrp)
  vsc = i64.const 16440
  i32.store vsc vch
  vr = i64.const 1
  return vr
  }}
}}

func (cap) -> (i64) {{
block 0 (vme: cap) {{
  va = i64.const 16500
  i32.store va vme
  vr = i64.const 1
  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
{outer}  }}
}}

func () -> (i64) {{
block 0 () {{
  vsi = i64.const 16444
  vi = i32.load vsi
  vsc = i64.const 16440
  vch = i32.load vsc
  vst, vv = call.cap 6 1 (i32) -> (i64, i64) vi (vch)
  return vv
  }}
}}

func (i64, i64) -> (i64) {{
{counts_rw}
func () -> () {{
block 0 () {{
  return
  }}
}}

func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
{body}  }}
}}

func () -> (i64) {{
{counts}"#,
            rec = rec::segment(17408, &child),
            grant = rec::grant("ge", 16640, 16684, 4, "vgh"),
            grant_strm = rec::grant("gs", 16656, 16690, 4, "vgs"),
            module_at = 17408 + SpawnRec::MODULE_AT,
            budget_at = 17408 + SpawnRec::BUDGET_AT,
            tag = GRANT_SERVE_LIVE_TAG as i32,
            tag_strm = (GRANT_SERVE_LIVE_TAG | 1) as i32,
        )
    }

    fn offer_giver(name: &str) -> String {
        format!(
            r#"memory 15
data 16384 "exec"
data 16392 "{name}"
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vnp = i64.const 16384
  vl = i64.const 4
  vexec = self.resolve vnp vl
  vgp = i64.const 16392
  vgl = i64.const {len}
  vg = self.resolve vgp vgl
  vr = call.cap 268435456 0 (cap) -> (i64) vexec (vg)
  return vr
  }}
}}
"#,
            len = name.len()
        )
    }

    fn fiber_offer_outer(on: Executor, how: FiberCallsIn) -> (Executor, Reply, u64) {
        bounded(move || {
            let m = module(&fiber_offer_caller(how));
            let give = match how {
                FiberCallsIn::BuiltinsId => "strm",
                FiberCallsIn::InvokedUnit => "exec",
            };
            let (mut host, mut args) = legacy_child_host(&m, &offer_giver(give));
            args.push(Value::I32(match how {
                FiberCallsIn::BuiltinsId => -1,
                FiberCallsIn::InvokedUnit => temen_run::grant_jit(&mut host, &m, 4),
            }));
            let started = temen_run::hold(on, m, 0, &args, u64::MAX, host);
            let (d, _) = started.unwrap_or_else(|(t, _)| panic!("the entry ends in {t:?}"));
            assert_eq!(
                legacy_call(&d, 2, &[]),
                Reply::Results(vec![1]),
                "the child gave"
            );
            let mut fuel = 1_000_000u64;
            let reply = d.call(0, 1, &[], &mut fuel);
            (d.executor(), reply, 1_000_000 - fuel)
        })
    }

    #[test]
    fn a_fibers_call_into_its_own_held_domain_through_a_builtins_id_is_held_by_the_tree_walker() {
        for on in [Executor::TreeWalker, Executor::Jit] {
            assert_eq!(
                fiber_offer_outer(on, FiberCallsIn::BuiltinsId),
                (Executor::TreeWalker, Reply::Results(vec![3_003_000]), 2),
                "asked for {on:?}"
            );
        }
    }

    #[test]
    fn a_fibers_unit_that_calls_into_its_own_held_domain_is_held_by_the_tree_walker() {
        for on in [Executor::TreeWalker, Executor::Jit] {
            assert_eq!(
                fiber_offer_outer(on, FiberCallsIn::InvokedUnit),
                (Executor::TreeWalker, Reply::Failed(CAP_REVOKED), 1),
                "asked for {on:?}"
            );
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum ImportCall {
        BoundToAGuestOffer,
        BoundToAHostCap,
        Rebindable,
        Dynamic,
    }

    fn import_caller(how: ImportCall) -> String {
        let rebindable = matches!(how, ImportCall::Rebindable);
        let attach = if rebindable {
            "  vme = export.handle 0\n  vst = import.attach 0 vme\n"
        } else {
            ""
        };
        let call = if matches!(how, ImportCall::Dynamic) {
            "  vme = export.handle 0\n  vr = call.import.dyn 1.kept vme ()\n"
        } else {
            "  vr = call.import 0 ()\n"
        };
        format!(
            r#"memory 17
type 0 func () -> (i64)
type 1 interface {{ outer: 0, kept: 0 }}
import 0 "k" () -> (i64){mode}
export 0 interface "svc" 1 {{ outer: 1, kept: 2 }}

func () -> (i64) {{
block 0 () {{
{attach}  vr = i64.const 1
  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
  vf = i32.const 3
  vsp = i64.const 40960
  vk = cont.new vf vsp
  vz = i64.const 0
  vs1, vv1 = cont.resume vk vz
  vs2, vv2 = cont.resume vk vz
  vs1w = i64.extend_i32_u vs1
  vs2w = i64.extend_i32_u vs2
  vm1 = i64.const 1000000
  vm2 = i64.const 1000
  va1 = i64.mul vs1w vm1
  va2 = i64.mul vs2w vm2
  vsum = i64.add va1 va2
  vr = i64.add vsum vv1
  return vr
  }}
}}

func () -> (i64) {{
block 0 () {{
  vn = i64.const 100
  br 1(vn)
}}
block 1 (vi: i64) {{
  vone = i64.const 1
  vj = i64.sub vi vone
  vd = i64.eqz vj
  br_if vd 2(vj) 1(vj)
}}
block 2 (vr: i64) {{
  vk = i64.const 42
  return vk
  }}
}}

func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
{call}  return vr
  }}
}}
"#,
            mode = if rebindable { " rebindable" } else { "" },
        )
    }

    fn import_outer(on: Executor, how: ImportCall) -> (Executor, Reply, u64) {
        bounded(move || {
            let m = module(&import_caller(how));
            let mut host = Host::new();
            host.set_self_module(&m);
            let kept = temen_ir::FuncType {
                params: vec![],
                results: vec![temen_ir::ValType::I64],
            };
            let binding = match how {
                ImportCall::BoundToAGuestOffer => {
                    let funcs: Arc<[temen_ir::Func]> = m.funcs.clone().into();
                    let types: Arc<[temen_ir::TypeEntry]> = m.types.clone().into();
                    let h = host
                        .wire_offer_func(&funcs, &types, &[2])
                        .expect("wire kept()");
                    let id = host.intern_interface(&[], std::slice::from_ref(&kept));
                    assert!(temen_interp::guest_implementable(id), "a guest id");
                    temen_interp::BoundImport::required(id, 0, h)
                }
                ImportCall::BoundToAHostCap => {
                    let h = host.grant_host_proc(temen_interp::HostProcGrant::new(
                        temen_interp::ProcHandler::Sync(Box::new(
                            |_op, _args, out, _mem, _minter| temen_interp::put_results(out, &[7]),
                        )),
                        temen_interp::CapState::Stateless,
                    ));
                    temen_interp::BoundImport::required(temen_ir::cap_id::HOST_PROC, 0, h)
                }
                ImportCall::Rebindable | ImportCall::Dynamic => temen_interp::BoundImport {
                    type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                    op: 1,
                    handle: 0,
                    bound: false,
                    rebindable: matches!(how, ImportCall::Rebindable),
                },
            };
            host.set_import_bindings(vec![binding]);
            let started = temen_run::hold(on, m, 0, &[], u64::MAX, host);
            let (d, _) = started.unwrap_or_else(|(t, _)| panic!("the entry ends in {t:?}"));
            let mut fuel = 1_000_000u64;
            let reply = d.call(0, 0, &[], &mut fuel);
            (d.executor(), reply, 1_000_000 - fuel)
        })
    }

    #[test]
    fn a_fibers_import_call_is_held_by_what_its_binding_may_reach() {
        let reply =
            |value: i64| Reply::Results(vec![1_000_000 + 1000 * i64::from(-9i32 as u32) + value]);
        for (how, held, answer, charged) in [
            (ImportCall::BoundToAGuestOffer, Executor::TreeWalker, 42, 2),
            (ImportCall::BoundToAHostCap, Executor::Jit, 7, 2),
            (ImportCall::Rebindable, Executor::TreeWalker, 42, 102),
            (ImportCall::Dynamic, Executor::TreeWalker, 42, 102),
        ] {
            assert_eq!(
                import_outer(Executor::TreeWalker, how),
                (Executor::TreeWalker, reply(answer), charged),
                "{how:?}, asked for the tree-walker"
            );
            assert_eq!(
                import_outer(Executor::Jit, how),
                (held, reply(answer), charged),
                "{how:?}, asked for the JIT"
            );
        }
    }
}
