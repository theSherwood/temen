//! #3381 — Injectable [`VirtualClock`] overrides `Clock.now` and timer deadlines
//! (`atomic.wait`, cooperative sleep) so long-timeout tests finish in milliseconds without
//! sleeping wall time, identically across `Backend::Bytecode` and `Backend::Jit`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use temen_run::{
    instantiate, instantiate_with_imports, Backend, HostCap, Imports, Outcome, RunConfig, Value,
    VirtualClock,
};

/// `WAIT_TIMED_OUT`.
const TIMED_OUT: i64 = 2;

fn atomic_wait_module(timeout_ns: i64) -> temen_ir::Module {
    let src = format!(
        r#"memory 16
export 0 func "_start" 0
func () -> (i64) {{
block 0 () {{
  va = i64.const 16392
  ve = i32.const 0
  vto = i64.const {timeout_ns}
  vst = i32.atomic.wait va ve vto
  v64 = i64.extend_i32_u vst
  return v64
}}
}}
"#
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

fn clock_wait_delta_module(timeout_ns: i64) -> temen_ir::Module {
    let src = format!(
        r#"memory 16
export 0 func "_start" 0
func () -> (i64) {{
block 0 () {{
  vh = i32.const 0
  vt0 = call.sym "clock" () -> (i64) vh ()
  va = i64.const 16392
  ve = i32.const 0
  vto = i64.const {timeout_ns}
  vst = i32.atomic.wait va ve vto
  vt1 = call.sym "clock" () -> (i64) vh ()
  vdt = i64.sub vt1 vt0
  return vdt
}}
}}
"#
    );
    let m = temen_text::parse_module(&src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

fn extract_i64(outcome: Outcome, backend: Backend) -> i64 {
    match outcome {
        Outcome::Returned(v) => match v.as_slice() {
            [Value::I64(x)] => *x,
            other => panic!("{backend:?}: unexpected result {other:?}"),
        },
        other => panic!("{backend:?}: unexpected outcome {other:?}"),
    }
}

#[test]
fn virtual_clock_auto_advances_60s_atomic_wait_instantly_on_all_backends() {
    let wait_ns: i64 = 60_000_000_000;
    let start_ns: u64 = 1_000_000;
    for backend in [Backend::Bytecode, Backend::Jit] {
        let vc = VirtualClock::new(start_ns);
        let inst = instantiate(atomic_wait_module(wait_ns)).expect("instantiate");
        let cfg = RunConfig {
            virtual_clock: Some(Arc::clone(&vc)),
            ..RunConfig::default()
        };
        let t0 = Instant::now();
        let run = inst.run(backend, &cfg).expect("run");
        let elapsed = t0.elapsed();
        let status = extract_i64(run.outcome, backend);
        assert_eq!(status, TIMED_OUT, "{backend:?}: expected WAIT_TIMED_OUT");
        assert!(
            elapsed < Duration::from_secs(2),
            "{backend:?}: 60s virtual wait took {elapsed:?} wall time"
        );
        assert!(
            vc.now_ns() >= start_ns + wait_ns as u64,
            "{backend:?}: virtual clock did not advance past deadline (now={})",
            vc.now_ns()
        );
    }
}

#[test]
fn virtual_clock_clock_now_observes_elapsed_virtual_time_on_all_backends() {
    let wait_ns: i64 = 30_000_000_000;
    let start_ns: u64 = 5_000_000_000;
    for backend in [Backend::Bytecode, Backend::Jit] {
        let vc = VirtualClock::new(start_ns);
        let imports = Imports::new().provide("clock", HostCap::clock());
        let inst =
            instantiate_with_imports(clock_wait_delta_module(wait_ns), imports).expect("inst");
        let cfg = RunConfig {
            virtual_clock: Some(Arc::clone(&vc)),
            ..RunConfig::default()
        };
        let t0 = Instant::now();
        let run = inst.run(backend, &cfg).expect("run");
        let elapsed = t0.elapsed();
        let delta = extract_i64(run.outcome, backend);
        assert!(
            delta >= wait_ns,
            "{backend:?}: Clock.now delta {delta} < wait {wait_ns}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "{backend:?}: 30s virtual wait took {elapsed:?} wall time"
        );
    }
}

#[test]
fn virtual_clock_manual_advance_wakes_blocked_waiter_on_all_backends() {
    let wait_ns: i64 = 10_000_000_000;
    let start_ns: u64 = 1_000;
    for backend in [Backend::Bytecode, Backend::Jit] {
        let vc = VirtualClock::manual(start_ns);
        let vc_driver = Arc::clone(&vc);
        let driver = std::thread::spawn(move || {
            let blocked = vc_driver.wait_for_waiters(1, Duration::from_secs(10));
            vc_driver.advance_by(wait_ns as u64);
            assert!(blocked, "{backend:?}: guest never blocked on virtual wait");
        });
        let inst = instantiate(atomic_wait_module(wait_ns)).expect("instantiate");
        let cfg = RunConfig {
            virtual_clock: Some(Arc::clone(&vc)),
            ..RunConfig::default()
        };
        let t0 = Instant::now();
        let run = inst.run(backend, &cfg).expect("run");
        let elapsed = t0.elapsed();
        driver.join().expect("driver");
        let status = extract_i64(run.outcome, backend);
        assert_eq!(status, TIMED_OUT, "{backend:?}: expected WAIT_TIMED_OUT");
        assert!(
            elapsed < Duration::from_secs(2),
            "{backend:?}: manual 10s virtual wait took {elapsed:?} wall time"
        );
        assert_eq!(vc.now_ns(), start_ns + wait_ns as u64);
    }
}

#[test]
fn virtual_clock_multi_waiter_shared_clock_does_not_livelock() {
    let wait_ns: i64 = 10_000_000_000;
    let start_ns: u64 = 1_000;
    for backend in [Backend::Bytecode, Backend::Jit] {
        let vc = VirtualClock::manual(start_ns);
        let module = atomic_wait_module(wait_ns);
        let vc_driver = Arc::clone(&vc);
        let driver = std::thread::spawn(move || {
            let blocked = vc_driver.wait_for_waiters(4, Duration::from_secs(10));
            vc_driver.advance_by(wait_ns as u64);
            assert!(blocked, "{backend:?}: not all 4 guests blocked");
        });
        let t0 = Instant::now();
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let m = module.clone();
                let vc = Arc::clone(&vc);
                std::thread::spawn(move || {
                    let inst = instantiate(m).expect("instantiate");
                    let cfg = RunConfig {
                        virtual_clock: Some(vc),
                        ..RunConfig::default()
                    };
                    extract_i64(inst.run(backend, &cfg).expect("run").outcome, backend)
                })
            })
            .collect();
        driver.join().expect("driver");
        for h in handles {
            assert_eq!(h.join().expect("guest"), TIMED_OUT);
        }
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_secs(3),
            "{backend:?}: 4-way shared manual virtual wait took {elapsed:?}"
        );
    }
}
