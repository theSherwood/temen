//! #1727 — a confined child's spawn handles resolve in **its own** powerbox, on every driver.
//!
//! Shape: the root spawns a *middle* child detached, and the middle child spawns a *grandchild* and
//! joins it, each through a spawn record. In the refusal cases the middle child names one handle it was
//! never granted but the root holds: another module, a cap it re-grants by name, or a `Budget`.
//! Invariant #3 (authority moves only down the grant graph) says each such spawn fails closed, and #9
//! says every driver fails it identically. The control passes only handles the middle child holds, so
//! the spawn machinery itself is known to work.
#![cfg(unix)]

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{cap_id, handles, Module, SpawnRec};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run as run_runtime, Engine, GrantKind, InitialGrant,
    RunConfig, RunMode, StdPowerbox, STD_HANDLE_STDERR, STD_HANDLE_STDOUT,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// The grandchild: a 64 KiB window whose entry returns a fixed value — reaching it means the spawn
/// was admitted.
const GRAND: &str = "memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 4242
  return v1
  }
}
";

/// The middle child's spawn of the grandchild: its own `mod`, paid from its own `budget`, except for
/// the one handle a refusal case swaps in.
#[derive(Clone, Copy)]
enum Spawn {
    /// Its own handles: the control.
    Own,
    /// A module it was never granted.
    Module(i32),
    /// Its own module, re-granting a cap it was never granted as `stdout`.
    Granting(i32),
    /// Its own module, paid from a budget it was never granted.
    Budget(i32),
}

/// The middle child (128 KiB, entry `(i64 instantiator) -> (i64)`): spawn the grandchild through the
/// record at 17408 and return what `join` returns.
fn middle(spawn: Spawn) -> String {
    let module = match spawn {
        Spawn::Module(h) => format!("  vmod = i32.const {h}\n"),
        _ => "  mnp = i64.const 16484\n  mnl = i64.const 3\n  vmod = self.resolve mnp mnl\n".into(),
    };
    let budget = match spawn {
        Spawn::Budget(h) => format!("  vbud = i32.const {h}\n"),
        _ => "  bnp = i64.const 16490\n  bnl = i64.const 6\n  vbud = self.resolve bnp bnl\n".into(),
    };
    // One grant record `{name_off=16500, name_len=6, handle, flags=0}` at 16384.
    let (grants, rec) = match spawn {
        Spawn::Granting(h) => (
            format!(
                "  g0 = i64.const 16384\n  gv0 = i32.const 16500\n  i32.store g0 gv0\n  \
                 g4 = i64.const 16388\n  gv4 = i32.const 6\n  i32.store g4 gv4\n  \
                 g8 = i64.const 16392\n  gv8 = i32.const {h}\n  i32.store g8 gv8\n"
            ),
            SpawnRec {
                grants_ptr: 16384,
                grants_n: 1,
                ..SpawnRec::default()
            },
        ),
        _ => (String::new(), SpawnRec::default()),
    };
    format!(
        "memory 17
data 16484 \"mod\"
data 16490 \"budget\"
data 16500 \"stdout\"
{rec}func (i64) -> (i64) {{
block 0 (vs: i64) {{
  vinst = i32.wrap_i64 vs
{module}{budget}{grants}  ma = i64.const 17416
  i32.store ma vmod
  ba = i64.const 17420
  i32.store ba vbud
  rp = i64.const 17408
  ch = call.cap 6 17 (i64) -> (i32) vinst (rp)
  r_st, r = call.cap 6 1 (i32) -> (i64, i64) vinst (ch)
  return r
  }}
}}
",
        rec = rec::segment(17408, &rec),
    )
}

/// The root (args `(instantiator, middle module, grandchild module, budget)`): spawn the middle child
/// detached, paid from `budget` and granted the grandchild module as `mod`, join it, and return how it
/// ended, `(status, value)` as the join answers it (#2066).
fn root() -> String {
    let rec = SpawnRec {
        grants_ptr: 16384,
        grants_n: 1,
        ..SpawnRec::default()
    };
    format!(
        "memory 17
data 16484 \"mod\"
{rec}func (i32, i32, i32, i32) -> (i64, i64) {{
block 0 (vinst: i32, vmid: i32, vgrand: i32, vbud: i32) {{
  g0 = i64.const 16384
  gv0 = i32.const 16484
  i32.store g0 gv0
  g4 = i64.const 16388
  gv4 = i32.const 3
  i32.store g4 gv4
  g8 = i64.const 16392
  i32.store g8 vgrand
  ma = i64.const 17416
  i32.store ma vmid
  ba = i64.const 17420
  i32.store ba vbud
  rp = i64.const 17408
  ch = call.cap 6 17 (i64) -> (i32) vinst (rp)
  r_st, r = call.cap 6 1 (i32) -> (i64, i64) vinst (ch)
  return r_st, r
  }}
}}
",
        rec = rec::segment(17408, &rec),
    )
}

fn parse(src: &str) -> Module {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    m
}

/// The root's handles that nothing below it holds.
#[derive(Clone, Copy)]
struct Unheld {
    stdout: i32,
    module: i32,
    budget: i32,
}

#[derive(Clone, Copy, Debug)]
enum Driver {
    Cooperative,
    Parallel,
    Cranelift,
}

fn compile_for(driver: Driver, m: &Module) -> Engine {
    match driver {
        Driver::Cooperative | Driver::Parallel => compile_bytecode(m).expect("compile bytecode"),
        Driver::Cranelift => compile_cranelift(m).expect("compile cranelift"),
    }
}

/// The root's powerbox, laid out slot for slot against the middle child's. A detached child holds its
/// `Instantiator` and `AddressSpace` first, then its own `budget`, then its grants — here `mod`. The
/// root holds a padding stream opposite the `AddressSpace`, a budget opposite the middle's own, and
/// the **same** module opposite `mod`, so each of the middle's own handles names a cap of the same
/// kind in either table: on a driver that looks in the root's table, an unheld handle is then reached
/// rather than masked by an earlier lookup failing first. Everything after is the root's alone.
fn run(driver: Driver, spawn: impl Fn(Unheld) -> Spawn) -> ContextExit {
    let root_m = parse(&root());
    let grand_m = parse(GRAND);
    let unheld = Unheld {
        stdout: handles::pack(4, 1) as i32,
        module: handles::pack(5, 1) as i32,
        budget: handles::pack(6, 1) as i32,
    };
    let mid_m = parse(&middle(spawn(unheld)));

    let root_eng = compile_for(driver, &root_m);
    let grand_eng = compile_for(driver, &grand_m);
    let mid_eng = compile_for(driver, &mid_m);

    let mode = match driver {
        Driver::Cooperative => RunMode::Cooperative,
        Driver::Parallel | Driver::Cranelift => RunMode::Parallel,
    };
    let budget_lim = Limits {
        mem: 1 << 20,
        ..Limits::default()
    };
    let cfg = RunConfig {
        mode,
        caps: StdPowerbox::new(Vec::new()),
        initial_grants: vec![
            // Slot 0: instantiator
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            // Slot 1: padding stream opposite child's AddressSpace
            InitialGrant {
                name: "stderr".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDERR,
                },
            },
            // Slot 2: budget opposite middle child's own budget
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(budget_lim),
            },
            // Slot 3: grand module opposite middle child's `mod`
            InitialGrant {
                name: "grand".into(),
                kind: GrantKind::Module(grand_eng.clone()),
            },
            // Slot 4: unheld stdout
            InitialGrant {
                name: "unheld_stdout".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDOUT,
                },
            },
            // Slot 5: unheld module
            InitialGrant {
                name: "unheld_mod".into(),
                kind: GrantKind::Module(grand_eng),
            },
            // Slot 6: unheld budget
            InitialGrant {
                name: "unheld_budget".into(),
                kind: GrantKind::BudgetLimits(budget_lim),
            },
            // Slot 7: middle module
            InitialGrant {
                name: "mid".into(),
                kind: GrantKind::Module(mid_eng),
            },
        ],
        ..RunConfig::default()
    };
    let args = [
        handles::pack(0, 1) as i32 as i64,
        handles::pack(7, 1) as i32 as i64,
        handles::pack(3, 1) as i32 as i64,
        handles::pack(2, 1) as i32 as i64,
    ];
    run_runtime(root_eng, 0, &args, cfg).exit
}

fn drivers() -> Vec<Driver> {
    let mut ds = vec![Driver::Cooperative, Driver::Parallel];
    if temen_jit::fiber_supported() {
        ds.push(Driver::Cranelift);
    }
    ds
}

/// Every driver refuses the spawn identically, so the middle child ends in a trap which the root's
/// join answers with a non-zero status.
fn refused_everywhere(spawn: impl Fn(Unheld) -> Spawn + Copy) {
    let want = run(Driver::Cooperative, spawn);
    assert!(
        matches!(&want, ContextExit::Returned(v) if v.first().copied() != Some(0)),
        "the middle child's spawn must be refused, got {want:?}"
    );
    let wrong: Vec<_> = drivers()
        .into_iter()
        .skip(1)
        .map(|d| (d, run(d, spawn)))
        .filter(|(_, got)| *got != want)
        .collect();
    assert!(
        wrong.is_empty(),
        "resolved the middle child's handle in the root's powerbox (cooperative: {want:?}): {wrong:?}",
    );
}

#[test]
fn control_a_middle_child_spawns_with_its_own_handles() {
    for d in drivers() {
        assert_eq!(
            run(d, |_| Spawn::Own),
            ContextExit::Returned(vec![0, 4242]),
            "{d:?}"
        );
    }
}

#[test]
fn a_middle_child_cannot_spawn_a_module_only_the_root_holds() {
    refused_everywhere(|u| Spawn::Module(u.module));
}

#[test]
fn a_middle_child_cannot_grant_a_cap_only_the_root_holds() {
    refused_everywhere(|u| Spawn::Granting(u.stdout));
}

#[test]
fn a_middle_child_cannot_spend_a_budget_only_the_root_holds() {
    refused_everywhere(|u| Spawn::Budget(u.budget));
}
