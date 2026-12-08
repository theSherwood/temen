//! `synth_manifest_child_start`: a module a frontend linked itself (a runtime plus a program, no
//! translator-made `_start`) runs as a §14 child. Its synthesized `_start` takes the starter
//! capability, ignores it, calls the entry with the powerbox `sp`, and returns the entry's result
//! widened to the `i64` status `join` reads — spawned detached through a spawn record, on
//! Cooperative Bytecode, Parallel Bytecode, and Cranelift.
//!
//! And `vm_region_create` in `CHILD_BINDABLE`: a child whose manifest imports it (a separately
//! compiled runtime that can mint §13 regions) binds it to its own `AddressSpace` instead of failing
//! the spawn closed, and mints a region.
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, Module, SpawnRec, ValType};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

const PARENT_LOG2: u8 = 23;

/// A library-shaped entry `(i64 sp) -> (i32)`: stores 42 on its data stack and returns it, so the
/// synthesized `_start` must pass a real, writable `sp`.
const STORE: &str = "memory 16
func (i64) -> (i32) {
block 0 (sp: i64) {
  v1 = i32.const 42
  i32.store sp v1
  v2 = i32.load sp
  return v2
  }
}
";

/// Mints a 64 KiB region through the manifest import and returns 1 if it got a handle.
const MINT: &str = "memory 16
import 0 \"vm_region_create\" (i64) -> (i64)
func (i64) -> (i32) {
block 0 (sp: i64) {
  len = i64.const 65536
  h = call.import 0 (len)
  z = i64.const 0
  ok = i64.ge_s h z
  return ok
  }
}
";

/// The parent (args `(instantiator, child module, budget)`): spawn the child detached through the v1
/// record at 17408, with a `2^child_log2` window, join it, return its status.
fn parent(child_log2: u8) -> String {
    let spawn = SpawnRec {
        size_log2: child_log2.into(),
        ..SpawnRec::default()
    };
    format!(
        "memory {PARENT_LOG2}
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vmod: i32, vbud: i32) {{
  rm = i64.const 17416
  i32.store rm vmod
  rb = i64.const 17420
  i32.store rb vbud
  rp = i64.const 17408
  ch = call.cap 6 17 (i64) -> (i32) vinst (rp)
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (ch)
  return vr
  }}
}}
{rec}",
        rec = rec::segment(17408, &spawn)
    )
}

fn parse(src: &str) -> Module {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    m
}

/// `src`'s function 0 as the entry of a synthesized child `_start`.
fn child(src: &str) -> Module {
    let m = temen_ir::synth_manifest_child_start(parse(src), 0, false).expect("synth");
    verify_module(&m).expect("verify the child");
    m
}

fn log2(m: &Module) -> u8 {
    m.memory.expect("a window").size_log2
}

fn run_on(child_mod: &Module, cranelift: bool, mode: RunMode) -> ContextExit {
    let parent_mod = parse(&parent(log2(child_mod)));
    let (p_eng, c_eng) = if cranelift {
        (
            compile_cranelift(&parent_mod).expect("compile parent cranelift"),
            compile_cranelift(child_mod).expect("compile child cranelift"),
        )
    } else {
        (
            compile_bytecode(&parent_mod).expect("compile parent bytecode"),
            compile_bytecode(child_mod).expect("compile child bytecode"),
        )
    };
    let args: [i64; 3] = std::array::from_fn(|i| handles::pack(i as u32, 1) as i32 as i64);
    let cfg = RunConfig {
        mode,
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(c_eng),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits::default()),
            },
        ],
        ..RunConfig::default()
    };
    run(p_eng, 0, &args, cfg).exit
}

/// Runs `child` on every engine and checks each returns `want`.
fn every_engine(child_mod: &Module, want: i64) {
    let expected = ContextExit::Returned(vec![want]);
    assert_eq!(
        run_on(child_mod, false, RunMode::Cooperative),
        expected,
        "bytecode cooperative"
    );
    assert_eq!(
        run_on(child_mod, false, RunMode::Parallel),
        expected,
        "bytecode parallel"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(
            run_on(child_mod, true, RunMode::Parallel),
            expected,
            "Cranelift"
        );
    }
}

#[test]
fn the_child_start_has_the_instantiate_module_abi() {
    let m = child(STORE);
    assert_eq!(m.funcs[0].params, vec![ValType::I64], "one starter param");
    assert_eq!(m.funcs[0].results, vec![ValType::I64], "an i64 status");
    assert!(m.exports.iter().any(|e| e.name == "_start" && e.func == 0));
}

#[test]
fn a_linked_module_runs_as_a_child_with_a_real_data_stack() {
    every_engine(&child(STORE), 42);
}

#[test]
fn a_child_binds_vm_region_create_to_its_own_address_space() {
    every_engine(&child(MINT), 1);
}

#[test]
fn a_child_entry_with_no_result_returns_status_zero() {
    let src = "memory 16
func (i64) -> () {
block 0 (sp: i64) {
  return
  }
}
";
    every_engine(&child(src), 0);
}

#[test]
fn a_child_entry_result_that_cannot_widen_is_refused() {
    let src = "memory 16
func (i64) -> (f64) {
block 0 (sp: i64) {
  v = f64.const 1.0
  return v
  }
}
";
    let err = temen_ir::synth_manifest_child_start(parse(src), 0, false).unwrap_err();
    assert!(err.contains("i64 status"), "{err}");
}
