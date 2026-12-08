//! #1867 — **the carve spawn is refused on every engine.** Ops 0 (`instantiate`), 5
//! (`instantiate_module`) and 13 (`instantiate_module_named`) spawned a child into a carve of its
//! spawner's window. That placement is retired (INVARIANTS #13): each traps `CapFault` on
//! Cooperative Bytecode, Parallel Bytecode, and the Cranelift JIT alike (INVARIANTS #9).
//!
//! Each form is otherwise well-formed — a granted module where one is named, a 4 KiB carve the
//! window holds, an entry that exists — so only the form is refused, and the same harness runs an
//! op-17 record of the same child to its join on every engine. A deleted coroutine op (op 2,
//! #2069) rides along.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, Module, SpawnRec, DEFAULT_RESERVED_LOG2};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};

fn module(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// The module a form names: a 4 KiB window, its entry returning 42.
const CHILD: &str = "memory 12
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 42
  return v1
  }
}
";

/// Where every parent keeps its spawn record.
const REC: u64 = 17408;

/// A parent `(inst, module, budget) -> i64` that runs `body` and returns its `vr`, then func 1, an
/// entry that returns 42. `body` sees `vi` (the `Instantiator`), `vmod` and `vb` (the module and the
/// `Budget`), `vm` (the module, as an `i64`), the carve's `ve` (entry 1), `vo` (64 KiB), `vs`
/// (`size_log2` 12) and `vz` (0), and `vp` (the record at [`REC`]).
fn parent(body: &str, data: &str) -> Module {
    module(&format!(
        "memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (vi: i32, vmod: i32, vb: i32) {{
  vm = i64.extend_i32_s vmod
  ve = i64.const 1
  vo = i64.const 65536
  vs = i64.const 12
  vz = i64.const 0
  vp = i64.const {REC}
{body}
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  v1 = i64.const 42
  return v1
  }}
}}
{data}"
    ))
}

/// A parent that makes the spawn `call` and returns its handle.
fn spawn(call: &str, data: &str) -> Module {
    parent(&format!("  vh = {call}\n  vr = i64.extend_i32_s vh"), data)
}

fn forms() -> Vec<(&'static str, Module)> {
    vec![
        (
            "op 0",
            spawn(
                "call.cap 6 0 (i64, i64, i64, i64) -> (i32) vi (ve, vo, vs, vz)",
                "",
            ),
        ),
        (
            "op 5",
            spawn(
                "call.cap 6 5 (i64, i64, i64, i64, i64) -> (i32) vi (vm, vz, vo, vs, vz)",
                "",
            ),
        ),
        (
            "op 13",
            spawn(
                "call.cap 6 13 (i64, i64, i64, i64, i64, i64, i64) -> (i32) vi (vm, vz, vz, vz, vo, vs, vz)",
                "",
            ),
        ),
        (
            "op 2",
            spawn(
                "call.cap 6 2 (i64, i64, i64, i64) -> (i32) vi (ve, vo, vs, vz)",
                "",
            ),
        ),
    ]
}

fn run_on(m: &Module, cranelift: bool, mode: RunMode) -> ContextExit {
    let child = module(CHILD);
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
    let ch = handles::pack(1, 1) as i32 as i64;
    let bud = handles::pack(2, 1) as i32 as i64;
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
    run(root_eng, 0, &[inst, ch, bud], cfg).exit
}

#[test]
fn every_engine_traps_a_carve_spawn_with_capfault() {
    for (form, m) in forms() {
        assert_eq!(
            run_on(&m, false, RunMode::Cooperative),
            ContextExit::Trapped(Trap::CapFault),
            "{form} on bytecode cooperative"
        );
        assert_eq!(
            run_on(&m, false, RunMode::Parallel),
            ContextExit::Trapped(Trap::CapFault),
            "{form} on bytecode parallel"
        );
        assert_eq!(
            run_on(&m, true, RunMode::Parallel),
            ContextExit::Trapped(Trap::CapFault),
            "{form} on the Cranelift JIT"
        );
    }
}

/// The control: an op-17 record naming the same child, paid from the `Budget`, spawns and joins to
/// 42 on every engine — so the harness can spawn, and each refusal above is the form's.
#[test]
fn the_same_harness_runs_a_record_spawn() {
    let m = parent(
        &format!(
            "  vma = i64.const {}
  i32.store vma vmod
  vba = i64.const {}
  i32.store vba vb
  vh = call.cap 6 17 (i64) -> (i32) vi (vp)
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vi (vh)",
            REC + SpawnRec::MODULE_AT,
            REC + SpawnRec::BUDGET_AT,
        ),
        &rec::segment(REC, &SpawnRec::default()),
    );
    let want = ContextExit::Returned(vec![42]);
    assert_eq!(
        run_on(&m, false, RunMode::Cooperative),
        want,
        "bytecode cooperative"
    );
    assert_eq!(
        run_on(&m, false, RunMode::Parallel),
        want,
        "bytecode parallel"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(
            run_on(&m, true, RunMode::Parallel),
            want,
            "the Cranelift JIT"
        );
    }
}
