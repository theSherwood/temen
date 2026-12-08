//! `self.parallelism` (self-namespace op 19): how many of a domain's vCPUs may run at once. That is
//! the workers its driver has (`RunConfig::workers`, or by default the host's available
//! parallelism in `RunMode::Parallel`, and 1 in `RunMode::Cooperative`), bounded by its D66 lane
//! cap (`Limits::lanes`).

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, Module, SpawnRec, DEFAULT_RESERVED_LOG2};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};

/// `self.parallelism`, returned.
const ASK: &str = "memory 16
func () -> (i64) {
block 0 () {
  v0 = i32.const 0
  v1 = call.cap 4294967295 19 () -> (i64) v0 ()
  return v1
  }
}
";

/// A detached child that returns its own `self.parallelism`.
const CHILD: &str = "memory 12
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i32.const 0
  v2 = call.cap 4294967295 19 () -> (i64) v1 ()
  return v2
  }
}
";

/// The root (args `(instantiator, CHILD, budget)`): split a budget with a lane of 2 from `budget`,
/// spawn `CHILD` detached on it through the spawn record at 17408 ([`spawn`] lays it), and return what
/// the child answers.
const SPAWN: &str = "memory 16
func (i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vmod: i32, vbud: i32) {
  vf = i64.const -1
  vm = i64.const 4096
  vs = i64.const -1
  vc = i64.const -1
  vl = i64.const 2
  vb = call.cap 14 0 (i64, i64, i64, i64, i64) -> (i32) vbud (vf, vm, vs, vc, vl)
  vrm = i64.const 17416
  i32.store vrm vmod
  vrb = i64.const 17420
  i32.store vrb vb
  vrp = i64.const 17408
  vh = call.cap 6 17 (i64) -> (i32) vinst (vrp)
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  return vr
  }
}
";

fn spawn() -> String {
    let spawn = SpawnRec {
        size_log2: 12,
        ..SpawnRec::default()
    };
    format!("{SPAWN}{}", rec::segment(17408, &spawn))
}

fn module(src: &str) -> Module {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse: {e:?}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    m
}

fn default_parallel_workers() -> i64 {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, 32) as i64
}

fn run_parallel_engines(
    what: &str,
    src: &str,
    workers: Option<usize>,
    lane: Option<u32>,
    with_child: bool,
    want: i64,
) {
    let m = module(src);
    let child_mod = with_child.then(|| module(CHILD));
    let expected = ContextExit::Returned(vec![want]);
    for (label, cranelift) in [("Bytecode Parallel", false), ("Cranelift", true)] {
        if cranelift && !temen_jit::fiber_supported() {
            continue;
        }
        let eng = if cranelift {
            compile_cranelift(&m).expect("compile root cranelift")
        } else {
            compile_bytecode(&m).expect("compile root bytecode")
        };
        let mut limits = Limits::default();
        if let Some(l) = lane {
            limits.lanes = l;
        }
        let mut initial_grants = Vec::new();
        let mut args = Vec::new();
        if let Some(ref c) = child_mod {
            let c_eng = if cranelift {
                compile_cranelift(c).expect("compile child cranelift")
            } else {
                compile_bytecode(c).expect("compile child bytecode")
            };
            initial_grants.push(InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            });
            initial_grants.push(InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(c_eng),
            });
            initial_grants.push(InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: 1 << 20,
                    ..Limits::default()
                }),
            });
            args = (0..3u32)
                .map(|i| handles::pack(i, 1) as i32 as i64)
                .collect();
        }
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            workers,
            limits,
            reserved_size_log2: Some(DEFAULT_RESERVED_LOG2),
            initial_grants,
            ..RunConfig::default()
        };
        assert_eq!(run(eng, 0, &args, cfg).exit, expected, "{what}: {label}");
    }
}

#[test]
fn a_domain_reports_its_drivers_workers() {
    run_parallel_engines(
        "workers unset",
        ASK,
        None,
        None,
        false,
        default_parallel_workers(),
    );
    run_parallel_engines("six workers", ASK, Some(6), None, false, 6);
    // Cooperative mode always runs on one thread, so `self.parallelism` reports 1.
    let coop = run(
        compile_bytecode(&module(ASK)).expect("compile"),
        0,
        &[],
        RunConfig {
            mode: RunMode::Cooperative,
            workers: Some(6),
            ..RunConfig::default()
        },
    )
    .exit;
    assert_eq!(coop, ContextExit::Returned(vec![1]), "cooperative mode");
}

#[test]
fn the_lane_cap_bounds_the_workers() {
    run_parallel_engines("lane 3 of 8 workers", ASK, Some(8), Some(3), false, 3);
    run_parallel_engines("lane 3 of 2 workers", ASK, Some(2), Some(3), false, 2);
}

/// A child runs on its parent's driver, so it has its parent's workers, within its own lane.
#[test]
fn a_child_has_its_parents_workers_within_its_own_lane() {
    let sp = spawn();
    for (workers, want) in [(8, 2), (1, 1)] {
        let what = format!("a child's lane of 2, {workers} workers");
        run_parallel_engines(&what, &sp, Some(workers), None, true, want);
    }
}

/// temen-run sets each backend's workers: the bytecode engine runs cooperatively on one thread,
/// and the JIT runs the host's available parallelism.
#[test]
fn each_temen_run_backend_reports_its_drivers_workers() {
    use temen_run::{Backend, Outcome, RunConfig, Value};
    let workers = default_parallel_workers();
    for (backend, want) in [(Backend::Bytecode, 1), (Backend::Jit, workers)] {
        let run = temen_run::instantiate(module(ASK))
            .expect("instantiates")
            .run(backend, &RunConfig::default());
        match run {
            Ok(r) => assert_eq!(
                r.outcome,
                Outcome::Returned(vec![Value::I64(want)]),
                "{backend:?}"
            ),
            Err(e) if backend == Backend::Jit && e.contains("nsupported") => {}
            Err(e) => panic!("{backend:?}: {e}"),
        }
    }
}
