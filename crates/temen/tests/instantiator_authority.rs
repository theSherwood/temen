//! #1729 — every `Instantiator` op checks its `Instantiator` operand, on every engine.
//!
//! The child ops — `join` (1), `poll` (9), `detach` (10), `kill` (12), `child_offer` (14) — take a
//! child handle, and the child table is the caller's own, so skipping the check reaches nothing the
//! caller could not reach anyway. It is still the authority the op is made against: a revoked or
//! forged `Instantiator` must trap `CapFault` on every engine.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, SpawnRec, DEFAULT_RESERVED_LOG2};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// A handle the guest was never granted.
const FORGED: i32 = 9999;

/// Spawn the child (func 1's child image, #2219) detached through the real `Instantiator`, paid from
/// the root's `Budget` (a spawn record at 17408), then apply `op` to the live child through `FORGED`.
fn guest(op: u32) -> temen_ir::Module {
    let call = match op {
        1 => "  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vf (vh)".to_string(),
        14 => "  vx = i64.const 0\n  vo = call.cap 6 14 (i32, i64) -> (i32) vf (vh, vx)\n  vr = i64.extend_i32_s vo".to_string(),
        _ => format!("  vs = call.cap 6 {op} (i32) -> (i32) vf (vh)\n  vr = i64.extend_i32_s vs"),
    };
    let src = format!(
        r#"memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (vi: i32, vb: i32, vm: i32) {{
  vam = i64.const 17416
  i32.store vam vm
  vab = i64.const 17420
  i32.store vab vb
  vp = i64.const 17408
  vh = call.cap 6 17 (i64) -> (i32) vi (vp)
  vf = i32.const {FORGED}
{call}
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  v = i64.const 42
  return v
  }}
}}
{rec}"#,
        rec = rec::segment(17408, &SpawnRec::default())
    );
    let m = parse_module(&src).expect("parse guest");
    verify_module(&m).expect("verify guest");
    m
}

fn run_on(m: &temen_ir::Module, cranelift: bool, mode: RunMode) -> ContextExit {
    let child = temen_ir::child_image_at(m, 1).expect("child image");
    let (root_eng, child_eng) = if cranelift {
        (
            compile_cranelift(m).expect("compile root cranelift"),
            compile_cranelift(&child).expect("compile child cranelift"),
        )
    } else {
        (
            compile_bytecode(m).expect("compile root bytecode"),
            compile_bytecode(&child).expect("compile child bytecode"),
        )
    };
    let inst = handles::pack(0, 1) as i32 as i64;
    let budget = handles::pack(1, 1) as i32 as i64;
    let child_h = handles::pack(2, 1) as i32 as i64;
    let cfg = RunConfig {
        mode,
        reserved_size_log2: Some(DEFAULT_RESERVED_LOG2),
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
                name: "child".into(),
                kind: GrantKind::Module(child_eng),
            },
        ],
        ..RunConfig::default()
    };
    run(root_eng, 0, &[inst, budget, child_h], cfg).exit
}

#[test]
fn a_forged_instantiator_is_a_cap_fault_on_every_child_op() {
    for op in [1, 9, 10, 12, 14] {
        let m = guest(op);
        assert_eq!(
            run_on(&m, false, RunMode::Cooperative),
            ContextExit::Trapped(Trap::CapFault),
            "op {op}: bytecode cooperative"
        );
        assert_eq!(
            run_on(&m, false, RunMode::Parallel),
            ContextExit::Trapped(Trap::CapFault),
            "op {op}: bytecode parallel"
        );
        if temen_jit::fiber_supported() {
            assert_eq!(
                run_on(&m, true, RunMode::Parallel),
                ContextExit::Trapped(Trap::CapFault),
                "op {op}: cranelift"
            );
        }
    }
}
