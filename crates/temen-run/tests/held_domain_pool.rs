//! #2695 step 2 — what a held domain ([`HeldDomain`]) takes of the process. It keeps its window's
//! share of the process's address space (#2305) while its embedder holds it, as a process holds its
//! own, and hands it back when it ends, as an ordinary root does when its entry returns. On the
//! Cranelift JIT, no pool worker runs its calls: each runs on its caller's thread, parked or not. Its
//! own binary: the address space and the JIT's pool counter are the process's, and tests in one
//! binary share their process, so its tests take turns ([`PROCESS`]).

use std::sync::{Arc, Mutex};
use std::time::Duration;

use temen_kernel::{maps_pool, MAPS_PER_DOMAIN, MAPS_PER_VCPU};
use temen_runtime::{compile_cranelift, DomainSession, HeldCallOutcome, RunConfig, RunMode};

/// The address space a window of the default reservation holds of the pool.
const WINDOW: u64 = 1 << temen_ir::DEFAULT_RESERVED_LOG2;

/// One test at a time: each reads what the process holds.
static PROCESS: Mutex<()> = Mutex::new(());

/// A domain whose offer's ops are `twice(x)`, answering `2x`; `wait_signal()`, waiting until 16424
/// is set; `signal()`, setting it; and `join_worker()`, which releases the worker thread
/// [`WITH_WORKER`] spawned (it waits on 16416), joins it and answers its 70. Its entries answer 1.
const DOMAIN: &str = r#"memory 16
type 0 func (i64) -> (i64)
type 1 func () -> (i64)
type 2 interface { twice: 0, wait_signal: 1, signal: 1, join_worker: 1 }
export 0 interface "svc" 2 { twice: 2, wait_signal: 3, signal: 4, join_worker: 5 }
func () -> (i64) {
block 0 () {
  vr = i64.const 1
  return vr
  }
}
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vt = thread.spawn 6 vz vz
  vth = i64.const 16408
  i32.store vth vt
  vr = i64.const 1
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vk = i64.const 2
  vr = i64.mul vx vk
  return vr
  }
}
func () -> (i64) {
block 0 () {
  vc = i64.const 16424
  vexp = i32.const 0
  vto = i64.const -1
  vst = i32.atomic.wait vc vexp vto
  vv = i32.load vc
  vr = i64.extend_i32_s vv
  return vr
  }
}
func () -> (i64) {
block 0 () {
  vc = i64.const 16424
  vone = i32.const 1
  i32.store vc vone
  vn = i32.const 1
  vw = atomic.notify vc vn
  vr = i64.const 1
  return vr
  }
}
func () -> (i64) {
block 0 () {
  vc = i64.const 16416
  vone = i32.const 1
  i32.store vc vone
  vn = i32.const 1
  vw = atomic.notify vc vn
  vth = i64.const 16408
  vt = i32.load vth
  vst, vv = thread.join vt
  return vv
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vc = i64.const 16416
  vexp = i32.const 0
  vto = i64.const -1
  vst = i32.atomic.wait vc vexp vto
  vr = i64.const 70
  return vr
  }
}
"#;

/// [`DOMAIN`]'s entries: the plain one, and one that spawns a worker thread.
const PLAIN: u32 = 0;
const WITH_WORKER: u32 = 1;

/// [`DOMAIN`]'s ops.
const TWICE: u32 = 0;
const WAIT_SIGNAL: u32 = 1;
const SIGNAL: u32 = 2;
const JOIN_WORKER: u32 = 3;

/// RAII lease holding `WINDOW` bytes of `temen_mem::va_pool`.
struct HeldVa(u64);

impl Drop for HeldVa {
    fn drop(&mut self) {
        temen_mem::va_pool::give(self.0);
    }
}

/// Hold a VA reservation of the default window size from `temen_mem::va_pool`, returning `None`
/// when the pool has no room.
fn take_window() -> Option<HeldVa> {
    temen_mem::va_pool::try_take(WINDOW, true).then(|| HeldVa(WINDOW))
}

/// Hold `entry` of [`DOMAIN`] on `Engine::Cranelift`, and run `f` with it on a thread of its own,
/// so a run that hangs fails the test instead of stalling the suite.
fn with_held<T: Send + 'static>(
    entry: u32,
    f: impl FnOnce(DomainSession) -> T + Send + 'static,
) -> T {
    let m = temen_text::parse_module(DOMAIN).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let eng = compile_cranelift(&m).expect("compile");
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            held: true,
            reserved_size_log2: Some(temen_ir::DEFAULT_RESERVED_LOG2),
            ..RunConfig::default()
        };
        let mut d = DomainSession::new(eng, cfg).expect("session");
        let results = d
            .start_held(entry, &[])
            .unwrap_or_else(|t| panic!("the entry ends in {t:?}"));
        assert_eq!(results, vec![1]);
        let _ = tx.send(f(d));
    });
    rx.recv_timeout(Duration::from_secs(60))
        .expect("the domain ends")
}

/// A call of `op` with `args` and fuel to spare.
fn call(d: &DomainSession, op: u32, args: &[i64]) -> HeldCallOutcome {
    let mut fuel = 1_000_000;
    d.call_held(0, op, args, &mut fuel)
}

#[test]
fn a_held_domain_holds_its_window_until_it_ends() {
    let _turn = PROCESS.lock().unwrap_or_else(|e| e.into_inner());
    let pool = temen_mem::va_pool::limit();
    let slots = pool / WINDOW;
    if pool == u64::MAX || maps_pool() < 2 * slots * (MAPS_PER_DOMAIN + MAPS_PER_VCPU) {
        eprintln!("skipped: no address-space pool, or a pool of mappings too small to fill it");
        return;
    }
    let mut others: Vec<HeldVa> = std::iter::from_fn(take_window).collect();
    assert_eq!(
        others.len() as u64,
        slots,
        "the pool holds its windows before the run"
    );
    others.pop();
    let (while_held, trap, after) = with_held(PLAIN, |d| {
        assert_eq!(call(&d, TWICE, &[21]), HeldCallOutcome::Results(vec![42]));
        let while_held = take_window().is_some();
        let trap = d.finish_held();
        drop(d);
        let after = take_window().is_some();
        (while_held, trap, after)
    });
    assert!(!while_held, "a held domain keeps its window");
    assert_eq!(trap, None);
    assert!(after, "its end hands the window back");
    drop(others);
}

/// What a held domain's call costs its caller, best of six rounds (a perf probe, run on demand,
/// not in CI):
///
///   cargo test --release -p temen-run --test held_domain_pool -- --ignored --nocapture
#[test]
#[ignore = "perf probe — run with --ignored --nocapture"]
fn held_call_cost() {
    let _turn = PROCESS.lock().unwrap_or_else(|e| e.into_inner());
    const N: i64 = 100_000;
    println!("\na held domain's call of `twice`, {N} a round:");
    let ns = with_held(PLAIN, |d| {
        let mut best = f64::INFINITY;
        for _ in 0..6 {
            let t = std::time::Instant::now();
            for x in 0..N {
                assert_eq!(call(&d, TWICE, &[x]), HeldCallOutcome::Results(vec![2 * x]));
            }
            best = best.min(t.elapsed().as_nanos() as f64 / N as f64);
        }
        let _ = d.finish_held();
        best
    });
    println!("  Cranelift: {ns:.0} ns a call");
}

/// On the JIT, each call runs on its caller's thread, and one that parks resumes there (D2(a),
/// #2695): no pool worker resumes one, whatever it waits on. Here a call parks on a futex until
/// another call, from another thread, releases it, and a call parks on a join of the domain's own
/// thread, which is no pool task either.
#[test]
fn no_pool_worker_runs_a_call_on_the_jit() {
    let _turn = PROCESS.lock().unwrap_or_else(|e| e.into_inner());
    let trap = with_held(WITH_WORKER, |d| {
        for x in 0..10 {
            assert_eq!(call(&d, TWICE, &[x]), HeldCallOutcome::Results(vec![2 * x]));
        }
        let d = Arc::new(d);
        let waiter = std::thread::spawn({
            let d = Arc::clone(&d);
            move || call(&d, WAIT_SIGNAL, &[])
        });
        // Let the waiter park first; if it has not, it finds the signal and answers the same.
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(call(&d, SIGNAL, &[]), HeldCallOutcome::Results(vec![1]));
        assert_eq!(
            waiter.join().expect("the waiter"),
            HeldCallOutcome::Results(vec![1])
        );
        assert_eq!(
            call(&d, JOIN_WORKER, &[]),
            HeldCallOutcome::Results(vec![70])
        );
        let d = Arc::into_inner(d).expect("the waiter let go");
        d.finish_held()
    });
    assert_eq!(trap, None);
}
