//! **The honesty pin for the frontier matrix (#1413).**
//!
//! `crates/temen-parity/src/frontier.rs` states how each powerbox capability behaves on each
//! INVARIANTS #14 axis. This drives the **real** `temen-runtime` predicates and fails when the
//! manifest disagrees with them:
//!
//! | axis | predicate |
//! |---|---|
//! | nesting | `Instantiator` op 17 (`instantiate_rec`) re-grant admission on `temen-runtime` |
//! | durability (non-probe rows & `Module` attestation) | `validate_durable_cut` + v56 snapshot capture on `temen-runtime` |

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;
mod support;

use std::sync::Arc;
use support::capability_probe::{a_module, rows, ProbeBox};
use support::cites_an_issue;
use temen_durable::{init_durable_window, transform_module_assume_confined, write_state};
use temen_ir::durable_abi::{ShadowArena, STATE_UNWINDING};
use temen_ir::SpawnRec;
use temen_kernel::{ContextExit, Limits};
use temen_parity::frontier::{capability_axes, Axis, Capability};
use temen_parity::Status;
use temen_runtime::{
    compile_bytecode, module_digest, run, JitGrantConfig, RunMode, RuntimeSharedRegion,
    RuntimeSnapshotError,
};

const ARENA: ShadowArena = ShadowArena::new(32768, 49152);

/// Index of an axis in the `[Cell; 7]` a row carries.
fn col(a: Axis) -> usize {
    Axis::ALL.iter().position(|x| *x == a).expect("axis listed")
}

/// Grant one handle of each mintable capability kind onto `pb`.
fn mintable(pb: &mut ProbeBox, m: &temen_ir::Module) -> Vec<(Capability, i32)> {
    let eng = compile_bytecode(m).expect("compile child");
    let page = temen_runtime::host_region_granularity().max(4096) as usize;
    let backing = temen_run::new_runtime_shared_region(page).expect("shared region");
    let reg = RuntimeSharedRegion::from_backing(backing);
    vec![
        (Capability::Stream, pb.grant_stdout()),
        (Capability::Exit, pb.grant_exit()),
        (Capability::Clock, pb.grant_clock()),
        (Capability::SharedRegion, pb.grant_shared_region(reg)),
        (Capability::AddressSpace, pb.grant_address_space(0, 1 << 16)),
        (Capability::Instantiator, pb.grant_instantiator()),
        (
            Capability::Budget,
            pb.grant_budget(Limits {
                mem: 1 << 16,
                ..Limits::default()
            }),
        ),
        (Capability::Code, pb.grant_module(eng, false)),
        (Capability::ModuleLoader, pb.grant_module_loader()),
        (Capability::Jit, pb.grant_jit(JitGrantConfig::new(0))),
        (Capability::Attester, pb.grant_attester()),
    ]
}

/// Spawn a §14 child via `Instantiator` op 0 (`spawn`) passing a 1-entry grant list
/// naming `handle` (`"g" -> handle`). Returns `true` iff `temen-runtime` admitted the child.
fn child_accepts_grant(
    pb_builder: impl FnOnce(&mut ProbeBox) -> i32,
    child_mod: &temen_ir::Module,
) -> bool {
    const REC_AT: u64 = 17536;
    const GRANTS_AT: u64 = 16640;
    const NAME_AT: u64 = 16684;
    let rec = SpawnRec {
        grants_ptr: GRANTS_AT,
        grants_n: 1,
        ..SpawnRec::default()
    };
    let src = format!(
        "memory 17
data {NAME_AT} \"g\"
func (i32, i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vmod: i32, vbud: i32, vgrant: i32) {{
  va0 = i64.const {GRANTS_AT}
  vnp = i32.const {NAME_AT}
  i32.store va0 vnp
  va1 = i64.const {g1}
  vnl = i32.const 1
  i32.store va1 vnl
  va2 = i64.const {g2}
  i32.store va2 vgrant
  vma = i64.const {m}
  i32.store vma vmod
  vba = i64.const {b}
  i32.store vba vbud
  vrp = i64.const {REC_AT}
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vr = i64.extend_i32_s vch
  return vr
  }}
}}
{seg}",
        g1 = GRANTS_AT + 4,
        g2 = GRANTS_AT + 8,
        m = REC_AT + SpawnRec::MODULE_AT,
        b = REC_AT + SpawnRec::BUDGET_AT,
        seg = rec::segment(REC_AT, &rec),
    );
    let root = temen_text::parse_module(&src).expect("parse nesting probe");
    temen_verify::verify_module(&root).expect("verify nesting probe");
    let eng_root = compile_bytecode(&root).expect("compile nesting probe");
    let eng_child = compile_bytecode(child_mod).expect("compile child");

    let mut pb = ProbeBox::new();
    let inst = pb.grant_instantiator();
    let cmod = pb.grant_module(eng_child, false);
    let bud = pb.grant_budget(Limits {
        mem: 1 << 20,
        ..Limits::default()
    });
    let grant_h = pb_builder(&mut pb);
    let (cfg, _std, _keep) = pb.into_run_config(RunMode::Cooperative);
    let out = run(
        eng_root,
        0,
        &[
            i64::from(inst),
            i64::from(cmod),
            i64::from(bud),
            i64::from(grant_h),
        ],
        cfg,
    );
    matches!(out.exit, ContextExit::Returned(ref v) if v.first().copied().unwrap_or(-1) >= 0)
}

/// Freeze a minimal durable domain holding whatever handles `setup` grants onto `pb`, returning
/// `Ok(())` when v56 snapshot capture succeeded or `Err(RuntimeSnapshotError)` when refused.
fn try_freeze_holding(setup: impl FnOnce(&mut ProbeBox)) -> Result<(), RuntimeSnapshotError> {
    let raw = temen_text::parse_module(
        "memory 16
func (i32) -> (i64) {
block 0 (vclk: i32) {
  vr = call.cap 2 0 () -> (i64) vclk ()
  return vr
  }
}
",
    )
    .expect("parse");
    let mut m = raw;
    m.memory = Some(temen_ir::Memory {
        size_log2: 16,
        shadow: Some(ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("instrument");
    temen_verify::verify_module(&inst).expect("verify");
    let digest = module_digest(&inst);
    let eng = compile_bytecode(&inst).expect("compile");

    let mut win = init_durable_window(1 << 16, ARENA);
    write_state(&mut win, ARENA, STATE_UNWINDING);

    let mut pb = ProbeBox::new();
    pb.std_pb.set_stepping_clock_ns(0, 1);
    let clk = pb.grant_clock();
    setup(&mut pb);
    pb.durable_run = Some(true);
    pb.init_mem = Some(win);
    pb.module_digest = Some(digest);
    let (cfg, _std, _keep) = pb.into_run_config(RunMode::Cooperative);
    let out = run(eng, 0, &[i64::from(clk)], cfg);
    drop(_keep);
    if out.snapshot.is_some() {
        Ok(())
    } else if out.notes.iter().any(|n| n.contains("non-durable")) {
        Err(RuntimeSnapshotError::NonDurable(
            "refused by validate_durable_cut",
        ))
    } else {
        Err(RuntimeSnapshotError::Malformed("no snapshot produced"))
    }
}

/// **Nesting.** For every mintable capability, the manifest's `nesting` cell must match what
/// `temen-runtime` actually lets a §14 child be granted via `instantiate_rec`.
#[test]
fn the_nesting_column_matches_what_a_child_can_actually_be_granted() {
    let m = a_module();
    let n = col(Axis::Nesting);

    type GrantFn = Box<dyn Fn(&mut ProbeBox) -> i32>;
    let cases: Vec<(Capability, GrantFn)> = vec![
        (Capability::Stream, Box::new(|pb| pb.grant_stdout())),
        (Capability::Exit, Box::new(|pb| pb.grant_exit())),
        (Capability::Clock, Box::new(|pb| pb.grant_clock())),
        (
            Capability::SharedRegion,
            Box::new(|pb| {
                let page = temen_runtime::host_region_granularity().max(4096) as usize;
                let backing = temen_run::new_runtime_shared_region(page).expect("region");
                pb.grant_shared_region(RuntimeSharedRegion::from_backing(backing))
            }),
        ),
        (
            Capability::AddressSpace,
            Box::new(|pb| pb.grant_address_space(0, 1 << 16)),
        ),
        (
            Capability::Instantiator,
            Box::new(|pb| pb.grant_instantiator()),
        ),
        (
            Capability::Budget,
            Box::new(|pb| {
                pb.grant_budget(Limits {
                    mem: 1 << 16,
                    ..Limits::default()
                })
            }),
        ),
        (
            Capability::Code,
            Box::new({
                let m = m.clone();
                move |pb| pb.grant_module(compile_bytecode(&m).expect("compile"), false)
            }),
        ),
        (
            Capability::ModuleLoader,
            Box::new(|pb| pb.grant_module_loader()),
        ),
        (
            Capability::Jit,
            Box::new(|pb| pb.grant_jit(JitGrantConfig::new(0))),
        ),
        (Capability::Attester, Box::new(|pb| pb.grant_attester())),
    ];

    for (cap, grant_fn) in cases {
        let crossed = child_accepts_grant(|pb| grant_fn(pb), &m);
        let claimed = capability_axes(cap)[n].status;
        let expected = match claimed {
            Status::Full => true,
            Status::Conditional if cap == Capability::Code => true,
            Status::Declines => false,
            other => panic!(
                "{}: nesting cell is {other:?}, which this test cannot check",
                cap.name()
            ),
        };
        assert_eq!(
            crossed,
            expected,
            "{}: the frontier manifest says nesting = {claimed:?}, but temen-runtime {} a child holding it",
            cap.name(),
            if crossed { "allowed" } else { "refused" },
        );
    }
}

/// **Durability, where no capability probe reaches.** For a mintable row not in `rows()` (`Jit`),
/// the manifest's `durability` cell must match `temen-runtime`'s real v57 snapshot cut validator.
#[test]
fn the_durability_column_matches_the_durable_capture_classifier() {
    let d = col(Axis::Durability);
    let run_rows: Vec<Capability> = rows().into_iter().map(|r| r.cap).collect();
    assert!(!run_rows.contains(&Capability::Jit));

    let claimed = capability_axes(Capability::Jit)[d].status;
    let res = try_freeze_holding(|pb| {
        pb.grant_jit(JitGrantConfig::new(0));
    });
    match claimed {
        Status::Full => assert!(res.is_ok(), "Jit must survive durable freeze, got {res:?}"),
        Status::Declines => assert!(res.is_err(), "Jit was expected to decline freeze"),
        other => panic!("Jit durability cell is {other:?}, uncheckable here"),
    }
}

/// Every capability this test *can* mint must be in `mintable` — so the coverage set cannot quietly
/// shrink while the matrix keeps claiming to be conformance-tested.
#[test]
fn the_uncheckable_rows_are_exactly_the_ones_that_need_a_live_peer_or_a_host_closure() {
    let m = a_module();
    let mut pb = ProbeBox::new();
    let covered: Vec<Capability> = mintable(&mut pb, &m).into_iter().map(|(c, _)| c).collect();
    let uncovered: Vec<&'static str> = Capability::ALL
        .iter()
        .filter(|c| !covered.contains(c))
        .map(|c| c.name())
        .collect();
    assert_eq!(
        uncovered,
        vec!["PipeEnd", "Post", "HostIface", "Offer", "LiveImpl"],
        "the set of rows this test cannot mint changed."
    );
}

#[test]
fn audited_coverage_does_not_regress() {
    let (n, d) = (col(Axis::Nesting), col(Axis::Durability));
    for c in Capability::ALL {
        let cells = capability_axes(c);
        for (axis, i) in [(Axis::Nesting, n), (Axis::Durability, d)] {
            assert_ne!(
                cells[i].status,
                Status::Unaudited,
                "{}: the `{}` axis is conformance-tested, so every row must be classified on it",
                c.name(),
                axis.short(),
            );
        }
    }

    let audited = Capability::ALL
        .iter()
        .flat_map(|c| capability_axes(*c))
        .filter(|cell| cell.status != Status::Unaudited)
        .count();
    assert!(audited >= 80, "audited cell count fell to {audited}");
}

#[test]
fn every_known_gap_names_its_issue() {
    for c in Capability::ALL {
        for (cell, axis) in capability_axes(c).into_iter().zip(Axis::ALL) {
            if cell.status != Status::NotYet {
                continue;
            }
            assert!(
                cites_an_issue(cell.note),
                "{}/{}: a `NotYet` cell must cite the issue tracking the gap (`#1234`), got {:?}",
                c.name(),
                axis.short(),
                cell.note,
            );
        }
    }
}

#[test]
fn a_cited_issue_is_a_hash_followed_by_a_number() {
    for yes in [
        "join (op 1) traps ThreadFault on the oracle (#1573)",
        "#1578",
        "two of them, #1573 and #1578",
    ] {
        assert!(cites_an_issue(yes), "{yes:?} cites an issue");
    }
    for no in [
        "the spawn family reaches drive_nested's catch-all",
        "see DESIGN §22 #approach",
        "trailing hash #",
        "",
    ] {
        assert!(!cites_an_issue(no), "{no:?} does not cite an issue");
    }
    assert!(cites_an_issue("INVARIANTS #14 forbids parking this"));
}

/// **The `Module` durability row's conditional half (#1361, #2245):**
/// - an attested-freezable `GrantKind::Module` survives a freeze;
/// - an un-attested `GrantKind::NonDurableModule` refuses the freeze with `NonDurable`.
#[test]
fn a_module_handle_is_durable_iff_the_restoring_host_grants_it_again() {
    let m = a_module();
    let eng_durable = compile_bytecode(&m).expect("compile");
    let eng_plain = compile_bytecode(&m).expect("compile");

    let durable_res = try_freeze_holding(|pb| {
        pb.grant_module(eng_durable, true);
    });
    assert!(
        durable_res.is_ok(),
        "an attested-freezable Module grant must survive freeze, got {durable_res:?}"
    );

    let plain_res = try_freeze_holding(|pb| {
        pb.grant_module(eng_plain, false);
    });
    assert!(
        matches!(plain_res, Err(RuntimeSnapshotError::NonDurable(_))),
        "an un-attested Module grant must refuse freeze with NonDurable, got {plain_res:?}"
    );
    let _ = Arc::new(m);
}
