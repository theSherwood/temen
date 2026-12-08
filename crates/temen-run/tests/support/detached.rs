//! The detached-spawn fixtures more than one test binary drives: a parent that spawns a child
//! detached from a spawn record (`Instantiator` op 17, [`temen_ir::SpawnRec`]), the powerbox grants
//! for it, and its run on `temen-runtime` (`Engine::Bytecode` and `Engine::Cranelift`). A binary
//! that holds a process-wide resource (the address space, #2305) needs its own process, so it
//! includes these by `#[path]` rather than copying them.
#![allow(dead_code)] // each including binary uses a different subset

#[path = "../../../temen-runtime/tests/support/rec.rs"]
pub mod rec;

use temen_ir::{handles, Module, SpawnRec};
use temen_kernel::Limits;
use temen_runtime::{
    compile_bytecode, compile_cranelift, exit_values, run, Engine, GrantKind, InitialGrant,
    RunConfig, RunMode, RunOutput,
};

pub fn grant(name: &str, kind: GrantKind) -> InitialGrant {
    InitialGrant {
        name: name.to_string(),
        kind,
    }
}

pub fn module(text: &str) -> Module {
    let m = temen_text::parse_module(text).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// The two native `temen-runtime` engines exercised by detached-spawn tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Bytecode,
    Cranelift,
}

impl BackendKind {
    pub const ALL: [BackendKind; 2] = [BackendKind::Bytecode, BackendKind::Cranelift];

    pub fn compile(self, m: &Module) -> Engine {
        match self {
            BackendKind::Bytecode => compile_bytecode(m).expect("compile bytecode"),
            BackendKind::Cranelift => compile_cranelift(m).expect("compile cranelift"),
        }
    }

    pub fn mode(self) -> RunMode {
        match self {
            BackendKind::Bytecode => RunMode::Cooperative,
            BackendKind::Cranelift => RunMode::Parallel,
        }
    }
}

/// Build the standard 3 grants `[Instantiator, child Module, Budget(limits)]` and their packed
/// guest `i32` handles `[0, 1, 2]`.
pub fn grants_with_limits(
    backend: BackendKind,
    child: &Module,
    limits: Limits,
) -> (Vec<InitialGrant>, [i32; 3]) {
    let grants = vec![
        grant("instantiator", GrantKind::Instantiator),
        grant("child", GrantKind::Module(backend.compile(child))),
        grant("budget", GrantKind::BudgetLimits(limits)),
    ];
    let h = [
        handles::pack(0, 1) as i32,
        handles::pack(1, 1) as i32,
        handles::pack(2, 1) as i32,
    ];
    (grants, h)
}

/// Unbounded budget limits (`lanes: u32::MAX` means inherit the spawner's lane ceiling).
pub fn unbounded_limits() -> Limits {
    Limits {
        mem: u64::MAX,
        fuel: u64::MAX,
        tasks: u64::MAX,
        lanes: u32::MAX,
    }
}

/// Standard 3 grants `[Instantiator, child Module, Budget(mem = minter_quota)]`.
pub fn grants(
    backend: BackendKind,
    child: &Module,
    minter_quota: u64,
) -> (Vec<InitialGrant>, [i32; 3]) {
    grants_with_limits(
        backend,
        child,
        Limits {
            mem: minter_quota,
            ..unbounded_limits()
        },
    )
}

/// Run `parent` on `backend` with `initial_grants`, `args`, optional `reserved_log2`, and an
/// optional `RunConfig` customizer.
pub fn run_on_reserved(
    backend: BackendKind,
    parent: &Module,
    initial_grants: Vec<InitialGrant>,
    args: &[i64],
    reserved_log2: Option<u8>,
    customize: impl FnOnce(&mut RunConfig),
) -> RunOutput {
    let engine = backend.compile(parent);
    let mut cfg = RunConfig {
        mode: backend.mode(),
        reserved_size_log2: reserved_log2,
        initial_grants,
        ..RunConfig::default()
    };
    customize(&mut cfg);
    run(engine, 0, args, cfg)
}

/// Extract the first `i64` return word from `out`, panicking on trap or exit.
pub fn returned_i64(out: &RunOutput) -> i64 {
    match exit_values(&out.exit) {
        Some(v) => v.first().copied().unwrap_or(-1),
        None => panic!("expected normal return, got {:?}", out.exit),
    }
}

/// `v0` Instantiator, `v1` the child `Module`, `v2` the `Budget`: spawn the child detached from the
/// record at 17408 (window 2^16, grants `(gp, gn)`), and if the spawn is refused return the room left
/// in `v2`, else `-1`.
pub fn parent_room_after_refusal(gp: u64, gn: u64) -> String {
    let child = SpawnRec {
        size_log2: 16,
        grants_ptr: gp,
        grants_n: gn,
        ..SpawnRec::default()
    };
    format!(
        r#"memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (v0: i32, v1: i32, v2: i32) {{
  vma = i64.const {module_at}
  i32.store vma v1
  vba = i64.const {budget_at}
  i32.store vba v2
  vrp = i64.const 17408
  vh = call.cap 6 17 (i64) -> (i32) v0 (vrp)
  vz32 = i32.const 0
  vneg = i32.lt_s vh vz32
  br_if vneg 1(v2) 2()
}}
block 1 (vb: i32) {{
  vf = i64.const 1
  vr = call.cap 14 1 (i64) -> (i64) vb (vf)
  return vr
}}
block 2 () {{
  vm = i64.const -1
  return vm
  }}
}}
{rec}"#,
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

/// #1956 — a detached child (`memory 16`) that reads a depth `d` from its payload. While `d > 0` it
/// spawns the module it was granted as `"nester"` (itself) detached from its own `"budget"`, by its
/// spawn record at 17408, with `d - 1` as the payload and `"nester"` granted on, joins it and returns
/// `10 * result + d`; at `d = 0` it returns 7. `orphan` makes the `d = 1` level return 5 without
/// joining, and the `d = 0` level count down 200 000 first, so it outlives its parent.
pub fn nester(orphan: bool) -> String {
    let (join, leaf) = if orphan {
        (
            "vfive = i64.const 5\n  return vfive",
            "vn = i64.const 200000\n  br 3(vn)",
        )
    } else {
        (
            "vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)\n  vten = i64.const 10\n  vm = i64.mul vj vten\n  vr = i64.add vm vd1\n  return vr",
            "v7 = i64.const 7\n  return v7",
        )
    };
    let child = SpawnRec {
        size_log2: 16,
        grants_ptr: 20032,
        grants_n: 1,
        args: (24576, 8),
        ..SpawnRec::default()
    };
    format!(
        r#"memory 16
data 20000 "budget"
data 20016 "nester"
func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vab = i64.const {args}
  vd = i64.load vab
  vz = i64.const 0
  vleaf = i64.eq vd vz
  br_if vleaf 2() 1(v0, vd)
}}
block 1 (vi: i64, vd1: i64) {{
  vone = i64.const 1
  vnext = i64.sub vd1 vone
  vpp = i64.const 24576
  i64.store vpp vnext
  vnp = i64.const 20000
  vnl = i64.const 6
  vb = self.resolve vnp vnl
  vmp = i64.const 20016
  vml = i64.const 6
  vnest = self.resolve vmp vml
{grant}  vma = i64.const {module_at}
  i32.store vma vnest
  vba = i64.const {budget_at}
  i32.store vba vb
  vrp = i64.const 17408
  vinst = i32.wrap_i64 vi
  vh = call.cap 6 17 (i64) -> (i32) vinst (vrp)
  {join}
}}
block 2 () {{
  {leaf}
}}
block 3 (vc: i64) {{
  vdec = i64.const 1
  vc1 = i64.sub vc vdec
  vdone = i64.eqz vc1
  br_if vdone 4() 3(vc1)
}}
block 4 () {{
  v7l = i64.const 7
  return v7l
  }}
}}
{rec}"#,
        args = temen_ir::module_args_base(),
        grant = rec::grant("g", 20032, 20016, 6, "vnest"),
        module_at = 17408 + SpawnRec::MODULE_AT,
        budget_at = 17408 + SpawnRec::BUDGET_AT,
        rec = rec::segment(17408, &child),
    )
}

/// Run `f` on a thread of its own: a run that deadlocks fails here instead of hanging the suite.
pub fn within_a_minute<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(std::time::Duration::from_secs(60))
        .unwrap_or_else(|_| panic!("{what}: no result within a minute (deadlocked?)"))
}
