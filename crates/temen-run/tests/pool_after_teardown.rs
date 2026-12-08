//! #2993 (review A) — a run's pool is joined before the run returns, even for a task filed into it
//! while its teardown runs. One test in this binary: it counts the process's pool workers.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use std::time::Duration;
use temen_ir::{handles, Module, SpawnRec};
use temen_kernel::Limits;
use temen_runtime::{
    compile_cranelift, exit_values, run, GrantKind, InitialGrant, RunConfig, RunMode,
};

const PARENT_LOG2: u8 = 23;
const CHILD_LOG2: u8 = 16;

fn parse(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// Run `f` on a thread of its own, failing rather than hanging if it never returns.
fn bounded(f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = std::sync::mpsc::channel();
    let t = std::thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    match rx.recv_timeout(Duration::from_secs(120)) {
        Ok(()) => t.join().expect("the runs"),
        // A panic drops the sender: report it as itself.
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            std::panic::resume_unwind(t.join().expect_err("the runs panicked"))
        }
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("a run's teardown hung"),
    }
}

/// #2993 (review A) — the root's spawned thread spawns and joins long-running §14 children in a loop
/// while the root returns: a spawn of the thread's may land while the root's teardown runs, and must
/// not get a worker that outlives the run. The pool is ended before the vCPUs are joined, a task
/// filed after is ended as it is filed, and the pool is joined once the last vCPU is (#3018).
/// Before, a stray worker read the freed `Domain` (a host SIGSEGV in 7 of 10 runs on main, ASan:
/// heap-use-after-free in `Domain::hub`). Here, at each run's return, no worker of a pool is alive.
#[test]
fn a_child_a_thread_spawns_as_its_root_returns_ends_with_the_run() {
    bounded(three_runs);
}

fn three_runs() {
    let child = SpawnRec {
        size_log2: CHILD_LOG2.into(),
        ..SpawnRec::default()
    };
    let parent = parse(&format!(
        "memory {PARENT_LOG2}
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vmod: i32, vbud: i32) {{
  vma = i64.const {module_at}
  i32.store vma vmod
  vba = i64.const {budget_at}
  i32.store vba vbud
  vsi = i64.const 16444
  i32.store vsi vinst
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
  br 1(vz)
}}
block 1 (wn: i64) {{
  vlim = i64.const 20000000
  vgo = i64.lt_u wn vlim
  br_if vgo 2(wn) 3()
}}
block 2 (xn: i64) {{
  vone = i64.const 1
  xm = i64.add xn vone
  br 1(xm)
}}
block 3 () {{
  vr = i64.const 1
  return vr
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vsp: i64, varg: i64) {{
  vn = i64.const 0
  br 1(vn)
}}
block 1 (wn: i64) {{
  vlim = i64.const 100
  vgo = i64.lt_u wn vlim
  br_if vgo 2(wn) 3(wn)
}}
block 2 (xn: i64) {{
  vsi = i64.const 16444
  vinst = i32.load vsi
  vrp = i64.const 17408
  ch = call.cap 6 17 (i64) -> (i32) vinst (vrp)
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (ch)
  vone = i64.const 1
  xm = i64.add xn vone
  br 1(xm)
}}
block 3 (yn: i64) {{
  return yn
  }}
}}
{rec}",
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    ));
    let spinner = parse(
        "memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  vn = i64.const 0
  br 1(vn)
}
block 1 (wn: i64) {
  vlim = i64.const 300000000
  vgo = i64.lt_u wn vlim
  br_if vgo 2(wn) 3(wn)
}
block 2 (xn: i64) {
  vone = i64.const 1
  xm = i64.add xn vone
  br 1(xm)
}
block 3 (yn: i64) {
  return yn
  }
}
",
    );
    let parent_eng = compile_cranelift(&parent).expect("compile parent");
    let spinner_eng = compile_cranelift(&spinner).expect("compile spinner");
    for _ in 0..3 {
        let grants = vec![
            InitialGrant {
                name: "instantiator".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "spinner".into(),
                kind: GrantKind::Module(spinner_eng.clone()),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: u64::MAX,
                    fuel: u64::MAX,
                    tasks: u64::MAX,
                    lanes: u32::MAX,
                }),
            },
        ];
        let args = [
            handles::pack(0, 1) as i32 as i64,
            handles::pack(1, 1) as i32 as i64,
            handles::pack(2, 1) as i32 as i64,
        ];
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            limits: Limits {
                lanes: 4,
                ..Limits::default()
            },
            reserved_size_log2: Some(PARENT_LOG2),
            initial_grants: grants,
            ..RunConfig::default()
        };
        let out = run(parent_eng.clone(), 0, &args, cfg);
        assert_eq!(
            exit_values(&out.exit),
            Some([1i64].as_slice()),
            "exit={:?} vcpus={} notes={:?}",
            out.exit,
            out.vcpus_spawned,
            out.notes
        );
    }
}
