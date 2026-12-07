//! CALLS.md §10.6 / increment 5 — `fuel.remaining` (self-namespace op 13): a domain reads its own
//! remaining fuel. Observable, so it must return the **identical** value on every backend — fuel is
//! a checked, safepoint-anchored cross-engine quantity (INVARIANTS.md 9), so the readout matches by
//! construction.

use temen_kernel::{ContextExit, Limits};
use temen_runtime::{compile_bytecode, compile_cranelift, run, RunConfig, RunMode};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Read `fuel.remaining` once at entry and return it. `4294967295` = `CAP_SELF_TYPE_ID`, op `13`.
const FUEL_READBACK: &str = "\
func () -> (i64) {
block 0 () {
  vz = i32.const 0
  vr = call.cap 4294967295 13 () -> (i64) vz ()
  return vr
  }
}
";

/// Read fuel, spin a finite back-edge loop (charging fuel), then read again and return the
/// difference — the read-before-minus-read-after **call-metering** idiom (§10.6). The measured cost
/// must be identical on both engines.
const FUEL_METER: &str = "\
func (i32) -> (i64) {
block 0 (v0: i32) {
  vz = i32.const 0
  vbefore = call.cap 4294967295 13 () -> (i64) vz ()
  br 1(v0, vbefore)
}
block 1 (v1: i32, vb: i64) {
  vm1 = i32.const -1
  v2 = i32.add v1 vm1
  br_if v2 1(v2, vb) 2(vb)
}
block 2 (vb2: i64) {
  vzz = i32.const 0
  vafter = call.cap 4294967295 13 () -> (i64) vzz ()
  vcost = i64.sub vb2 vafter
  return vcost
  }
}
";

fn run_i64(src: &str, args: &[i64], budget: u64, cranelift: bool) -> i64 {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    let engine = if cranelift {
        compile_cranelift(&m).expect("compile cranelift")
    } else {
        compile_bytecode(&m).expect("compile bytecode")
    };
    let mut cfg = RunConfig {
        mode: if cranelift {
            RunMode::Parallel
        } else {
            RunMode::Cooperative
        },
        limits: Limits {
            fuel: budget,
            ..Limits::default()
        },
        fuel_chunk: budget,
        ..RunConfig::default()
    };
    cfg.limits.fuel = budget;
    match run(engine, 0, args, cfg).exit {
        ContextExit::Returned(v) => v.first().copied().unwrap_or(0),
        other => panic!("engine did not return cleanly: {other:?}"),
    }
}

#[test]
fn fuel_remaining_readback_matches_interp_and_jit() {
    const BUDGET: u64 = 1_000_000;
    let bc = run_i64(FUEL_READBACK, &[], BUDGET, false);
    let jit = run_i64(FUEL_READBACK, &[], BUDGET, true);
    assert_eq!(
        bc,
        (BUDGET - 1) as i64,
        "fuel.remaining at entry = budget minus the top-level-entry charge"
    );
    assert_eq!(
        jit, bc,
        "fuel.remaining must read identically on bytecode and JIT"
    );
}

#[test]
fn fuel_remaining_metering_matches_interp_and_jit() {
    const BUDGET: u64 = 10_000_000;
    let bc = run_i64(FUEL_METER, &[1000], BUDGET, false);
    let jit = run_i64(FUEL_METER, &[1000], BUDGET, true);
    assert!(bc > 0, "the loop between the two reads charges fuel");
    assert_eq!(
        jit, bc,
        "read-before minus read-after must meter the same cost on both engines"
    );
}
