//! #1775 — a vCPU's `vcpu.tls` word starts at its id **in its domain**, on every engine:
//! Cooperative Bytecode, Parallel Bytecode, and the Cranelift JIT. A domain's root starts at 0,
//! a §14 child's root among them, and its threads at 1, 2, … in the order the domain spawns them,
//! whatever other domains spawned in between.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, Module, SpawnRec, DEFAULT_RESERVED_LOG2};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};

/// The root (args `(instantiator, CHILD, budget)`): a thread, then a detached `CHILD` (through the v1
/// record at 17408 that [`root`] lays), then another thread, each joined before the next starts.
/// Returns the first thread's seed, the child's result and the second thread's seed.
const ROOT: &str = "memory 18
func (i32, i32, i32) -> (i64, i64, i64) {
block 0 (vinst: i32, vmod: i32, vbud: i32) {
  z = i64.const 0
  ha = thread.spawn 1 z z
  ta_st, ta = thread.join ha
  rm = i64.const 17416
  i32.store rm vmod
  rb = i64.const 17420
  i32.store rb vbud
  rp = i64.const 17408
  hc = call.cap 6 17 (i64) -> (i32) vinst (rp)
  rc_st, rc = call.cap 6 1 (i32) -> (i64, i64) vinst (hc)
  hb = thread.spawn 1 z z
  tb_st, tb = thread.join hb
  return ta, rc, tb
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  t = vcpu.tls.get
  return t
  }
}
";

/// The child: its own seed, then two threads', as the digits `root·100 + first·10 + second`.
const CHILD: &str = "memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  r0 = vcpu.tls.get
  z = i64.const 0
  h1 = thread.spawn 1 z z
  r1_st, r1 = thread.join h1
  h2 = thread.spawn 1 z z
  r2_st, r2 = thread.join h2
  k100 = i64.const 100
  k10 = i64.const 10
  a = i64.mul r0 k100
  b = i64.mul r1 k10
  s = i64.add a b
  r = i64.add s r2
  return r
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  t = vcpu.tls.get
  return t
  }
}
";

/// The root's threads are its 1 and 2, the child's root is 0 and its threads 1 and 2.
const WANT: [i64; 3] = [1, 12, 2];

fn module(src: &str) -> Module {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse: {e:?}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    m
}

/// [`ROOT`] with its spawn record at 17408: `CHILD`'s 64 KiB window.
fn root() -> Module {
    let spawn = SpawnRec {
        size_log2: 16,
        ..SpawnRec::default()
    };
    module(&format!("{ROOT}{}", rec::segment(17408, &spawn)))
}

fn run_on(root_mod: &Module, child_mod: &Module, cranelift: bool, mode: RunMode) -> ContextExit {
    let (root_eng, child_eng) = if cranelift {
        (
            compile_cranelift(root_mod).expect("compile root cranelift"),
            compile_cranelift(child_mod).expect("compile child cranelift"),
        )
    } else {
        (
            compile_bytecode(root_mod).expect("compile root bytecode"),
            compile_bytecode(child_mod).expect("compile child bytecode"),
        )
    };
    let inst = handles::pack(0, 1) as i32 as i64;
    let child = handles::pack(1, 1) as i32 as i64;
    let budget = handles::pack(2, 1) as i32 as i64;
    let cfg = RunConfig {
        mode,
        reserved_size_log2: Some(DEFAULT_RESERVED_LOG2),
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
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
    run(root_eng, 0, &[inst, child, budget], cfg).exit
}

#[test]
fn a_domains_vcpus_are_numbered_within_it() {
    let m = root();
    let child = module(CHILD);
    let want = ContextExit::Returned(WANT.to_vec());
    assert_eq!(
        run_on(&m, &child, false, RunMode::Cooperative),
        want,
        "Coop"
    );
    assert_eq!(
        run_on(&m, &child, false, RunMode::Parallel),
        want,
        "Parallel"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(
            run_on(&m, &child, true, RunMode::Parallel),
            want,
            "Cranelift"
        );
    }
}
