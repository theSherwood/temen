//! A §22 unit's `Instantiator`, by route (#1578, #2219) — on the tree-walk oracle, every bytecode
//! driver and Cranelift alike.
//!
//! DESIGN §22 gives a unit two ways in. **Install** + `call.dyn` runs it in the caller's own frames,
//! where a spawn is an ordinary spawn: its record names a `Module` the domain holds, and the child
//! starts at that module's function 0. `-1` names no module, from a unit's frame as from the
//! program's (#2219); it used to name the spawning frame's program, the unit's own (#1726, #2143).
//! **Invoke** runs a unit as a seam-free leaf, where the whole `Instantiator` is unavailable: a child
//! would outlive the synchronous call over code nothing keeps (an invoked unit is never installed),
//! and no one could join it.
//!
//! The unit spawns detached, through a spawn record the guest carries at 17408, paid from the guest's
//! `"budget"`, running the module the host granted as `"kid"`, whose function 0 returns 42.
//!
//! Before #1578 the invoke route spawned on the oracle and Cranelift and `CapFault`ed on bytecode.

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, SpawnRec};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, JitGrantConfig, RunConfig,
    RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// Install the unit and `call.dyn` it with the `Instantiator` handle.
const INSTALL: &str = r#"memory 17
func (i32, i32, i32) -> (i64) {
block 0 (vjit: i32, vcode: i32, vinst: i32) {
  vc = i64.extend_i32_u vcode
  vslot = call.cap 9 3 (i64) -> (i64) vjit (vc)
  vs32 = i32.wrap_i64 vslot
  vh = i64.extend_i32_u vinst
  vr = call.dyn (i64) -> (i64) vs32 (vh)
  return vr
  }
}
"#;

/// `Jit.invoke` the unit with the `Instantiator` handle.
const INVOKE: &str = r#"memory 17
func (i32, i32, i32) -> (i64) {
block 0 (vjit: i32, vcode: i32, vinst: i32) {
  vc = i64.extend_i32_u vcode
  vh = i64.extend_i32_u vinst
  vr = call.cap 9 1 (i64, i64) -> (i64) vjit (vc, vh)
  return vr
  }
}
"#;

/// The module the host grants as `"kid"`: its function 0 returns 42.
const KID: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v = i64.const 42
  return v
  }
}
"#;

/// The unit's module operand: the `"kid"` grant, resolved by name.
const NAMES_KID: &str =
    "  vkp = i64.const 16416\n  vkl = i64.const 3\n  vm = self.resolve vkp vkl\n";

/// The unit's module operand: `-1`, which names no module.
const MINUS_ONE: &str = "  vm = i32.const -1\n";

/// The unit: put the `"budget"` and `module` (IR that defines `vm`) into the guest's record at
/// 17408, spawn it, join it, and return the child's result.
fn unit(module: &str) -> String {
    format!(
        "memory 17
func (i64) -> (i64) {{
block 0 (vi64: i64) {{
  vi = i32.wrap_i64 vi64
  vnp = i64.const 16400
  vnl = i64.const 6
  vb = self.resolve vnp vnl
  vbp = i64.const 17420
  i32.store vbp vb
{module}  vmp = i64.const 17416
  i32.store vmp vm
  vrp = i64.const 17408
  vh = call.cap 6 0 (i64) -> (i32) vi (vrp)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vi (vh)
  return vj
  }}
}}
"
    )
}

/// What a run came to, in one vocabulary across all engines.
#[derive(Debug, PartialEq)]
enum Outcome {
    Returned(i64),
    CapFault,
    Other(String),
}

/// The guest: `route`, the `"budget"` and `"kid"` names and the unit's spawn record.
fn guest(route: &str) -> temen_ir::Module {
    let rec = rec::segment(17408, &SpawnRec::default());
    let m = parse_module(&format!(
        "{route}data 16400 \"budget\"\ndata 16416 \"kid\"\n{rec}"
    ))
    .expect("parse guest");
    verify_module(&m).expect("verify guest");
    m
}

fn grants(module: &str, threads: bool, cranelift: bool) -> (Vec<InitialGrant>, [i64; 3]) {
    let kid = parse_module(KID).expect("parse kid");
    verify_module(&kid).expect("verify kid");
    let kid_eng = if cranelift {
        compile_cranelift(&kid).expect("compile kid cranelift")
    } else {
        compile_bytecode(&kid).expect("compile kid bytecode")
    };
    let unit_mod = parse_module(&unit(module)).expect("parse unit");
    verify_module(&unit_mod).expect("verify unit");
    let blob = temen_encode::encode_module(&unit_mod);
    let jit_cfg = JitGrantConfig::new(4).with_hosts_threads(threads);
    let list = vec![
        InitialGrant {
            name: "jit".into(),
            kind: GrantKind::Jit(jit_cfg),
        },
        InitialGrant {
            name: "code".into(),
            kind: GrantKind::JitCode {
                jit_name: "jit".into(),
                blob,
                symtab: None,
            },
        },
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
            name: "kid".into(),
            kind: GrantKind::Module(kid_eng),
        },
    ];
    let args = [
        i64::from(handles::pack(0, 1)),
        i64::from(handles::pack(1, 1)),
        i64::from(handles::pack(2, 1)),
    ];
    (list, args)
}

fn run_lane(
    module: &str,
    threads: bool,
    cranelift: bool,
    eng: temen_runtime::Engine,
    mode: RunMode,
) -> Outcome {
    let (initial_grants, args) = grants(module, threads, cranelift);
    let cfg = RunConfig {
        mode,
        jit_table_log2: 4,
        initial_grants,
        ..RunConfig::default()
    };
    match run(eng, 0, &args, cfg).exit {
        ContextExit::Returned(v) if v.len() == 1 => Outcome::Returned(v[0]),
        ContextExit::Trapped(Trap::CapFault) => Outcome::CapFault,
        other => Outcome::Other(format!("{other:?}")),
    }
}

/// Assert that `route` reaching the unit that spawns `module` comes to `want` on Cooperative
/// Bytecode, Parallel Bytecode, and Cranelift.
fn on_every_engine(route: &str, module: &str, want: Outcome) {
    on_every_engine_with(route, module, false, want);
}

/// [`on_every_engine`], the `Jit` hosting threads when `threads`.
fn on_every_engine_with(route: &str, module: &str, threads: bool, want: Outcome) {
    let m = guest(route);
    let bc = compile_bytecode(&m).expect("compile bytecode");
    let mut got = vec![
        (
            "CoopBytecode",
            run_lane(module, threads, false, bc.clone(), RunMode::Cooperative),
        ),
        (
            "ParallelBytecode",
            run_lane(module, threads, false, bc, RunMode::Parallel),
        ),
    ];
    if temen_jit::fiber_supported() {
        let jit = compile_cranelift(&m).expect("compile cranelift");
        got.push((
            "Cranelift",
            run_lane(module, threads, true, jit, RunMode::Parallel),
        ));
    }
    let wrong: Vec<_> = got.iter().filter(|(_, o)| *o != want).collect();
    assert!(
        wrong.is_empty(),
        "want {want:?} on every engine, but {wrong:?}"
    );
}

/// An installed unit spawns a module the domain holds, and joins it.
#[test]
fn an_installed_unit_spawns_a_granted_module() {
    on_every_engine(INSTALL, NAMES_KID, Outcome::Returned(42));
}

/// #2219 — from an installed unit's frame, `-1` names no module: the spawn faults, as from the
/// program's.
#[test]
fn an_installed_units_minus_one_names_no_module() {
    on_every_engine(INSTALL, MINUS_ONE, Outcome::CapFault);
}

/// Decision 31 (#3155) — an invoked unit runs in the caller's own frames, so it reaches
/// `Instantiator` identically to an installed unit and spawns + joins the granted module.
#[test]
fn an_invoked_unit_spawns_a_granted_module() {
    on_every_engine(INVOKE, NAMES_KID, Outcome::Returned(42));
}

/// #2993 — the same, the `Jit` hosting threads: the run's thread domain is made after the compile's
/// nursery, which the embedder has configured by then (its grant hooks), and a granted spawn still
/// spawns.
#[test]
fn an_installed_unit_spawns_a_granted_module_when_the_jit_hosts_threads() {
    on_every_engine_with(INSTALL, NAMES_KID, true, Outcome::Returned(42));
}
