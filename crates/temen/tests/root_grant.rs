//! #2113 — **the root's grant is its node's ceilings**, on every engine: Cooperative Bytecode,
//! Parallel Bytecode, and Cranelift.
//!
//! The embedder grants a run `mem` and `tasks` as the ceilings of the run's own budget node
//! (`RunConfig::limits`), and the root is charged against them like any domain against its own
//! budget: its window and main vCPU from the start, then each live fiber `FIBER_STACK` of `mem`,
//! each page it grows its window by, each live vCPU it spawns one `tasks`, all or nothing up the
//! chain. Past a ceiling the op fails (`cont.new` traps `FiberFault`, `thread.spawn` traps
//! `ThreadFault`, a `map` is `-ENOMEM`). A run whose embedder names no grant holds the default
//! one, large enough for every program here.

use temen_ir::{handles, Module, FIBER_STACK};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};

/// The window every program here declares.
const WINDOW: u64 = 1 << 16;

/// Two fibers the root makes and never resumes.
const TWO_FIBERS: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 0
  v2 = cont.new v0 v1
  v3 = cont.new v0 v1
  return v1
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  return varg
  }
}
"#;

/// One vCPU, spawned and joined: its result, 5.
const SPAWN_JOIN: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 5
  v1 = thread.spawn 1 v0 v0
  v2_st, v2 = thread.join v1
  return v2
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  return varg
  }
}
"#;

/// Eight vCPUs, each spawned and joined before the next: only one is ever live. Returns 42.
const SPAWN_JOIN_LOOP: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  br 1(v0)
}
block 1 (v1: i64) {
  v2 = i64.const 8
  v3 = i64.lt_u v1 v2
  br_if v3 2(v1) 3()
}
block 2 (v4: i64) {
  v5 = i64.const 7
  v6 = thread.spawn 1 v5 v5
  v7_st, v7 = thread.join v6
  v8 = i64.const 1
  v9 = i64.add v4 v8
  br 1(v9)
}
block 3 () {
  v10 = i64.const 42
  return v10
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  return varg
  }
}
"#;

/// The root makes a fiber, then spawns a vCPU that makes one too and returns 7: both are the run's.
const FIBERS_ACROSS_VCPUS: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = ref.func 2
  v1 = i64.const 0
  v2 = cont.new v0 v1
  v3 = thread.spawn 1 v1 v1
  v4_st, v4 = thread.join v3
  return v4
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  v0 = ref.func 2
  v1 = cont.new v0 varg
  v2 = i64.const 7
  return v2
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  return varg
  }
}
"#;

/// The root grows its window by 64 KiB twice through the `AddressSpace` it is handed, and returns
/// `first * 1000 + second`: each map's answer.
const GROW_TWICE: &str = r#"
memory 16
func (i32) -> (i64) {
block 0 (vas: i32) {
  a1 = i64.const 65536
  a2 = i64.const 131072
  n = i64.const 65536
  rw = i64.const 3
  r1 = call.cap 3 0 (i64, i64, i64) -> (i64) vas (a1, n, rw)
  r2 = call.cap 3 0 (i64, i64, i64) -> (i64) vas (a2, n, rw)
  k = i64.const 1000
  h = i64.mul r1 k
  sum = i64.add h r2
  return sum
  }
}
"#;

fn module(src: &str) -> Module {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse: {e:?}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    m
}

fn make_cfg(
    mode: RunMode,
    grant: Option<(Option<u64>, Option<u64>)>,
    space: bool,
) -> (RunConfig, Vec<i64>) {
    let mut limits = Limits::default();
    if let Some((mem, tasks)) = grant {
        if let Some(m) = mem {
            limits.mem = m;
        }
        if let Some(t) = tasks {
            limits.tasks = t;
        }
    }
    let mut initial_grants = Vec::new();
    let mut args = Vec::new();
    if space {
        initial_grants.push(InitialGrant {
            name: "memory".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: 1 << 20,
            },
        });
        args.push(handles::pack(0, 1) as i32 as i64);
    }
    let cfg = RunConfig {
        mode,
        reserved_size_log2: Some(20),
        limits,
        initial_grants,
        ..RunConfig::default()
    };
    (cfg, args)
}

/// Run `src`'s function 0 under `grant` on Cooperative Bytecode, Parallel Bytecode, and Cranelift
/// (where supported) and assert each gives `want`.
fn run_everywhere(
    what: &str,
    src: &str,
    grant: Option<(Option<u64>, Option<u64>)>,
    space: bool,
    needs_fiber_rt: bool,
    want: ContextExit,
) {
    let m = module(src);

    for (label, mode) in [
        ("bytecode-coop", RunMode::Cooperative),
        ("bytecode-par", RunMode::Parallel),
    ] {
        let (cfg, args) = make_cfg(mode, grant, space);
        let out = run(
            compile_bytecode(&m).expect("compile bytecode"),
            0,
            &args,
            cfg,
        );
        assert_eq!(out.exit, want, "{what}: {label}");
    }

    if !needs_fiber_rt || temen_jit::fiber_supported() {
        let (cfg, args) = make_cfg(RunMode::Parallel, grant, space);
        let out = run(
            compile_cranelift(&m).expect("compile cranelift"),
            0,
            &args,
            cfg,
        );
        assert_eq!(out.exit, want, "{what}: Cranelift");
    }
}

fn every_engine(
    what: &str,
    src: &str,
    grant: Option<(Option<u64>, Option<u64>)>,
    want: ContextExit,
) {
    run_everywhere(what, src, grant, false, true, want);
}

/// The root's fibers spend its `mem`, past its window: room for one, and the second `cont.new` traps.
#[test]
fn a_fiber_past_the_roots_mem_grant_traps() {
    let fibers = |n: u64| Some((Some(WINDOW + n * FIBER_STACK), None));
    every_engine(
        "room for one",
        TWO_FIBERS,
        fibers(1),
        ContextExit::Trapped(Trap::FiberFault),
    );
    every_engine(
        "room for two",
        TWO_FIBERS,
        fibers(2),
        ContextExit::Returned(vec![0]),
    );
    every_engine(
        "the default grant",
        TWO_FIBERS,
        None,
        ContextExit::Returned(vec![0]),
    );
}

/// The root's window counts against its `mem`: a byte short of the window and two fibers is room for
/// one fiber, not two.
#[test]
fn the_roots_window_spends_its_mem_grant() {
    let short = Some((Some(WINDOW + 2 * FIBER_STACK - 1), None));
    every_engine(
        "a byte short",
        TWO_FIBERS,
        short,
        ContextExit::Trapped(Trap::FiberFault),
    );
}

/// The root's growth spends its `mem`: room for one 64 KiB map past the window, and the second is
/// `-ENOMEM`.
#[test]
fn growth_past_the_roots_mem_grant_is_enomem() {
    let grown = |n: u64| Some((Some(WINDOW + n * WINDOW), None));
    run_everywhere(
        "room for one",
        GROW_TWICE,
        grown(1),
        true,
        false,
        ContextExit::Returned(vec![-12]),
    );
    run_everywhere(
        "room for two",
        GROW_TWICE,
        grown(2),
        true,
        false,
        ContextExit::Returned(vec![0]),
    );
    run_everywhere(
        "the default grant",
        GROW_TWICE,
        None,
        true,
        false,
        ContextExit::Returned(vec![0]),
    );
}

/// The root's vCPUs spend its `tasks`, its main vCPU first: room for the root alone, and
/// `thread.spawn` traps.
#[test]
fn a_vcpu_past_the_roots_spawn_grant_traps() {
    let vcpus = |n: u64| Some((None, Some(n)));
    every_engine(
        "the root alone",
        SPAWN_JOIN,
        vcpus(1),
        ContextExit::Trapped(Trap::ThreadFault),
    );
    every_engine(
        "one more",
        SPAWN_JOIN,
        vcpus(2),
        ContextExit::Returned(vec![5]),
    );
    every_engine(
        "the default grant",
        SPAWN_JOIN,
        None,
        ContextExit::Returned(vec![5]),
    );
}

/// `tasks` bounds live vCPUs, not spawns: a joined vCPU hands its `tasks` back, so room for one
/// beside the root is room for any number of them in turn.
#[test]
fn the_spawn_grant_bounds_live_vcpus_not_spawns() {
    every_engine(
        "one live",
        SPAWN_JOIN_LOOP,
        Some((None, Some(2))),
        ContextExit::Returned(vec![42]),
    );
}

/// `mem` is the run's, not a vCPU's: a spawned vCPU's fiber spends the same grant as the root's.
#[test]
fn the_mem_grant_spans_the_runs_vcpus() {
    let fibers = |n: u64| Some((Some(WINDOW + n * FIBER_STACK), None));
    every_engine(
        "room for one",
        FIBERS_ACROSS_VCPUS,
        fibers(1),
        ContextExit::Trapped(Trap::FiberFault),
    );
    every_engine(
        "room for two",
        FIBERS_ACROSS_VCPUS,
        fibers(2),
        ContextExit::Returned(vec![7]),
    );
}
