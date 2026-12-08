//! #2219 — **a child runs a module the spawner holds, from its function 0, on every engine.** A spawn
//! that names `-1`, which once named the spawner's own program, faults: `-1` is a forged `Module`
//! handle like any other. A child starts at its module's child bootstrap, so the record names no
//! entry (#2091). And `Module` op 0, which looked an export up by name to pick an entry, is gone; its
//! number stays retired, so no stale call of it reaches the ops a `Module` has now (#1908, #2874).
//! #2067 — so is op 15, the positional spawn: the op-17 record is the one spawn form. Each traps
//! `CapFault` on Cooperative Bytecode, Parallel Bytecode, and the Cranelift JIT alike (INVARIANTS #9).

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

/// The granted child: a 4 KiB window, its function 0 a child entry that returns 42, exported as
/// `"go"`.
const CHILD: &str = "memory 12
export 0 func \"go\" 0
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 42
  return v1
  }
}
";

/// Where every parent keeps its spawn record.
const REC: u64 = 17408;
/// Where the parent keeps the export name `"go"`.
const NAME: u64 = 17536;

/// A record at [`REC`], and the export name at [`NAME`].
fn record() -> String {
    format!(
        "{}data {NAME} \"go\"\n",
        rec::segment(REC, &SpawnRec::default())
    )
}

/// A parent `(inst, module, budget) -> i64` that runs `body` and returns its `vr`, then func 1, an
/// entry that returns 7, which a spawn of the parent's own program would reach. `body` sees `vi`
/// (the `Instantiator`), `vmod` and `vb` (the module and the `Budget`), `vm` and `vb64` (both as
/// `i64`s), `vz` (0) and `vp` (the record at [`REC`]), whose `budget` is already stored.
fn parent(body: &str, data: &str) -> Module {
    module(&format!(
        "memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (vi: i32, vmod: i32, vb: i32) {{
  vm = i64.extend_i32_s vmod
  vb64 = i64.extend_i32_s vb
  vz = i64.const 0
  vp = i64.const {REC}
  vba = i64.const {budget_at}
  i32.store vba vb
{body}
  return vr
  }}
}}
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  v1 = i64.const 7
  return v1
  }}
}}
{data}",
        budget_at = REC + SpawnRec::BUDGET_AT,
    ))
}

/// Text IR that stores the `i32` in `handle` as the record's module.
fn module_is(handle: &str) -> String {
    format!(
        "  vma = i64.const {}\n  i32.store vma {handle}\n",
        REC + SpawnRec::MODULE_AT
    )
}

/// Spawn through the record, join the child, and return its result.
const SPAWN_REC: &str = "  vh = call.cap 6 17 (i64) -> (i32) vi (vp)
  vst, vr = call.cap 6 1 (i32) -> (i64, i64) vi (vh)";

/// The retired op 15's 7-arg form `(budget, module, grants_ptr, grants_n, entry, size_log2, quota)`,
/// naming the granted module at entry 0 — the spawn the record makes; join the child and return its
/// result.
const OP15: &str = "  vh = call.cap 6 15 (i64, i64, i64, i64, i64, i64, i64) -> (i32) vi (vb64, vm, vz, vz, vz, vz, vz)
  vst, vr = call.cap 6 1 (i32) -> (i64, i64) vi (vh)";

fn forms() -> Vec<(&'static str, Module)> {
    vec![
        (
            "a record naming module -1",
            parent(
                &format!("  vself = i32.const -1\n{}{SPAWN_REC}", module_is("vself")),
                &record(),
            ),
        ),
        ("op 15, the retired positional spawn", parent(OP15, &record())),
        (
            "Module op 0",
            parent(
                &format!(
                    "  vn = i64.const {NAME}\n  vl = i64.const 2\n  vr = call.cap 8 0 (i64, i64) -> (i64) vmod (vn, vl)"
                ),
                &record(),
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
    let args: [i64; 3] = std::array::from_fn(|i| handles::pack(i as u32, 1) as i32 as i64);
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
    run(root_eng, 0, &args, cfg).exit
}

#[test]
fn every_engine_traps_each_retired_spawn_form_with_capfault() {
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

/// The control: the record, naming the granted module at entry 0, spawns and joins to its 42 on
/// every engine — so the harness can spawn, and each refusal above is the retired part's.
#[test]
fn the_same_harness_runs_a_granted_module_from_function_0() {
    let m = parent(&format!("{}{SPAWN_REC}", module_is("vmod")), &record());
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
