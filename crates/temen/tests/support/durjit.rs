//! Cross-backend arm of the canonical `FrameSnap` freeze/thaw equivalence property (#3319).
//!
//! Un-instrumented IR freezes and thaws natively on both `temen-runtime` Bytecode and Cranelift.
//! This module reuses the in-scope generator (`durgen`) and asserts the two backends agree on:
//!
//!   1. **Uninterrupted** — Bytecode and Cranelift return the same value;
//!   2. **Freeze** — both serialize through the `temen-snapshot::runtime` codec to canonical
//!      `FrameSnap` artifacts with identical digest, pages, and fiber metadata, and pass the
//!      canonical decode -> re-encode byte-identity invariant;
//!   3. **Cross-engine thaw portability** — the artifact frozen by **Bytecode** thaws on
//!      **Cranelift** (and vice versa) under a continued host clock, reproducing the uninterrupted
//!      result.
//!
//! Shared by `crates/temen/tests/durable_jit.rs` and `fuzz/fuzz_targets/durable*_jit.rs`.

#![allow(dead_code)] // each includer uses a subset

#[path = "durgen.rs"]
pub mod durgen;

use std::sync::Arc;

use durgen::{
    gen_loop_module, gen_module, gen_recycle_fiber_module, FreezeClockCap, Gen, RecycleModule,
};
use temen_ir::{cap_id, handles, Module};
use temen_kernel::{ContextExit, DomainId, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, module_digest, run, thaw_with_args, CapHandler, Engine,
    GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_snapshot::runtime::{decode_runtime_artifact, encode_runtime_artifact};

fn compile_engine(m: &Module, cranelift: bool) -> Option<Engine> {
    if cranelift {
        match compile_cranelift(m) {
            Ok(e) => Some(e),
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("Allocation error") || msg.contains("Unsupported") {
                    None
                } else {
                    panic!("Cranelift failed to compile a verified module: {msg}\n{m:#?}");
                }
            }
        }
    } else {
        Some(compile_bytecode(m).expect("bytecode compile verified module"))
    }
}

type ClockRunResult = (ContextExit, Option<Vec<u8>>, i64);

fn run_clock_engine(
    m: &Module,
    digest: [u8; 32],
    cranelift: bool,
    clock_v: i64,
    freeze_on_call: Option<u32>,
    freeze_from_start: bool,
) -> Option<ClockRunResult> {
    let eng = compile_engine(m, cranelift)?;
    let cap = FreezeClockCap::new(clock_v, freeze_on_call);
    let cap_cb = Arc::clone(&cap);
    let clk = handles::pack(0, 1);
    let cfg = RunConfig {
        mode: if cranelift {
            RunMode::Parallel
        } else {
            RunMode::Cooperative
        },
        limits: Limits {
            fuel: 1_000_000,
            ..Limits::default()
        },
        caps: Arc::clone(&cap) as Arc<dyn CapHandler>,
        initial_grants: vec![InitialGrant {
            name: "clock".into(),
            kind: GrantKind::Host {
                type_id: cap_id::CLOCK,
                inner_handle: 0,
            },
        }],
        module_digest: Some(digest),
        on_domain_created: Some(Arc::new(move |id, ctl| {
            if id == DomainId(0) {
                *cap_cb.ctl.lock().unwrap() = Some(ctl.clone());
                if freeze_from_start {
                    ctl.trigger_freeze();
                }
            }
        })),
        ..RunConfig::default()
    };
    let mut out = run(eng, 0, &[i64::from(clk)], cfg);
    let snap = out.snapshot.take();
    let clock_after = cap.current_clock_ns();
    Some((out.exit, snap, clock_after))
}

fn thaw_clock_engine(
    m: &Module,
    digest: [u8; 32],
    cranelift: bool,
    clock_v: i64,
    snap: &[u8],
) -> Option<ContextExit> {
    let eng = compile_engine(m, cranelift)?;
    let cap = FreezeClockCap::new(clock_v, None);
    let clk = handles::pack(0, 1);
    let cfg = RunConfig {
        mode: if cranelift {
            RunMode::Parallel
        } else {
            RunMode::Cooperative
        },
        limits: Limits {
            fuel: 1_000_000,
            ..Limits::default()
        },
        caps: cap as Arc<dyn CapHandler>,
        initial_grants: vec![InitialGrant {
            name: "clock".into(),
            kind: GrantKind::Host {
                type_id: cap_id::CLOCK,
                inner_handle: 0,
            },
        }],
        ..RunConfig::default()
    };
    let thawed = thaw_with_args(eng, digest, 0, &[i64::from(clk)], snap, cfg)
        .expect("cross-engine thaw failed");
    Some(thawed.exit)
}

/// Check the cross-backend property on one generated in-scope **call-chain** module.
pub fn fuzz_one_xbackend(g: &mut Gen) {
    let m = gen_module(g);
    let clock_v = g.u64v() as i64;
    check_xbackend(&m, clock_v, false);
}

/// Check the cross-backend property on one generated **poll-free-loop** module:
/// freeze-from-start lands on the loop backedge poll on both backends and thaws across them.
pub fn fuzz_loop_one_xbackend(g: &mut Gen) {
    let m = gen_loop_module(g);
    let clock_v = g.u64v() as i64;
    check_xbackend(&m, clock_v, true);
}

pub fn check_xbackend(m: &Module, clock_v: i64, freeze_from_start: bool) {
    temen_verify::verify_module(m).expect("generated IR must verify");
    let digest = module_digest(m);
    let freeze_call = if freeze_from_start { None } else { Some(0) };

    // Bytecode reference: uninterrupted result and frozen artifact.
    let (base_exit, _, _) = run_clock_engine(m, digest, false, clock_v, None, false).unwrap();
    let ContextExit::Returned(base) = base_exit else {
        panic!("generated programs are trap-free, got {base_exit:?}\n{m:#?}");
    };
    let (fr_bc_exit, snap_bc_bytes, clock_after_bc) =
        run_clock_engine(m, digest, false, clock_v, freeze_call, freeze_from_start).unwrap();
    assert!(
        matches!(fr_bc_exit, ContextExit::Returned(_)),
        "bytecode freeze returns cleanly, got {fr_bc_exit:?}"
    );
    let snap_bc = snap_bc_bytes.expect("bytecode freeze captures canonical snapshot");

    // (1) Uninterrupted: Cranelift agrees with Bytecode's value.
    let Some((j_base, _, _)) = run_clock_engine(m, digest, true, clock_v, None, false) else {
        return;
    };
    assert_eq!(
        j_base,
        ContextExit::Returned(base.clone()),
        "Bytecode/Cranelift disagree in uninterrupted run\n{m:#?}"
    );

    // (2) Freeze: Cranelift captures a canonical FrameSnap artifact with matching digest/pages.
    let Some((j_fr, snap_j_bytes, clock_after_j)) =
        run_clock_engine(m, digest, true, clock_v, freeze_call, freeze_from_start)
    else {
        return;
    };
    assert!(
        matches!(j_fr, ContextExit::Returned(_)),
        "Cranelift freeze returns cleanly, not a trap: {j_fr:?}\n{m:#?}"
    );
    let snap_j = snap_j_bytes.expect("Cranelift freeze captures canonical snapshot");

    let art_bc = decode_runtime_artifact(&snap_bc).expect("decode bytecode artifact");
    let art_j = decode_runtime_artifact(&snap_j).expect("decode Cranelift artifact");
    assert_eq!(art_bc.module_digest, digest);
    assert_eq!(art_j.module_digest, digest);
    assert!(art_bc.has_frames());
    assert!(art_j.has_frames());
    assert_eq!(
        art_bc.pages, art_j.pages,
        "Bytecode/Cranelift produce identical window pages\n{m:#?}"
    );
    assert_eq!(
        art_bc.fibers, art_j.fibers,
        "Bytecode/Cranelift produce identical fiber state\n{m:#?}"
    );

    // Canonical decode -> re-encode byte-identity.
    assert_eq!(
        encode_runtime_artifact(&art_bc),
        snap_bc,
        "re-encoding a decoded bytecode artifact is byte-identical\n{m:#?}"
    );
    assert_eq!(
        encode_runtime_artifact(&art_j),
        snap_j,
        "re-encoding a decoded Cranelift artifact is byte-identical\n{m:#?}"
    );

    // (3) Cross-engine thaw portability: Bytecode -> Cranelift AND Cranelift -> Bytecode.
    if let Some(exit) = thaw_clock_engine(m, digest, true, clock_after_bc, &snap_bc) {
        assert_eq!(
            exit,
            ContextExit::Returned(base.clone()),
            "Bytecode -> Cranelift thaw disagrees\n{m:#?}"
        );
    }
    let exit_j_to_bc = thaw_clock_engine(m, digest, false, clock_after_j, &snap_j).unwrap();
    assert_eq!(
        exit_j_to_bc,
        ContextExit::Returned(base),
        "Cranelift -> Bytecode thaw disagrees\n{m:#?}"
    );
}

/// Cross-backend recycling freeze/thaw property: slot 0 is recycled to generation > 0, fiber B
/// parks there, and both Bytecode and Cranelift capture matching `FiberSnap` + canonical frames
/// and thaw across backends to the uninterrupted result.
pub fn fuzz_recycle_fiber_one_xbackend(g: &mut Gen) {
    let RecycleModule {
        module: m,
        generation,
    } = gen_recycle_fiber_module(g);
    temen_verify::verify_module(&m).expect("generated recycling IR must verify");
    let digest = module_digest(&m);
    let clock_v = g.u64v() as i64;

    let (base_exit, _, _) = run_clock_engine(&m, digest, false, clock_v, None, false).unwrap();
    let ContextExit::Returned(base) = base_exit else {
        panic!("generated recycling programs are trap-free, got {base_exit:?}\n{m:#?}");
    };
    let (bc_exit, bc_snap_opt, clock_after_bc) =
        run_clock_engine(&m, digest, false, clock_v, Some(0), false).unwrap();
    assert!(
        matches!(bc_exit, ContextExit::Returned(_)),
        "bytecode freeze returns cleanly, got {bc_exit:?}\n{m:#?}"
    );
    let bc_snap = bc_snap_opt.expect("bytecode freeze produces canonical artifact");
    let bc_art = decode_runtime_artifact(&bc_snap).expect("decode bytecode recycle artifact");
    assert_eq!(
        (bc_art.fibers[0].slot, bc_art.fibers[0].gen),
        (0, generation as u32),
        "bytecode froze the recycled slot 0 at the bumped generation\n{m:#?}"
    );

    let Some((j_exit, j_snap_opt, clock_after_j)) =
        run_clock_engine(&m, digest, true, clock_v, Some(0), false)
    else {
        return;
    };
    assert!(
        matches!(j_exit, ContextExit::Returned(_)),
        "Cranelift freeze returns cleanly, got {j_exit:?}\n{m:#?}"
    );
    let j_snap = j_snap_opt.expect("Cranelift freeze produces canonical artifact");
    let j_art = decode_runtime_artifact(&j_snap).expect("decode Cranelift recycle artifact");
    assert_eq!(
        (j_art.fibers[0].slot, j_art.fibers[0].gen),
        (0, generation as u32),
        "Cranelift froze the recycled slot 0 at the bumped generation\n{m:#?}"
    );
    assert_eq!(bc_art.pages, j_art.pages);
    assert_eq!(bc_art.fibers, j_art.fibers);
    assert_eq!(encode_runtime_artifact(&bc_art), bc_snap);
    assert_eq!(encode_runtime_artifact(&j_art), j_snap);

    if let Some(exit) = thaw_clock_engine(&m, digest, true, clock_after_bc, &bc_snap) {
        assert_eq!(
            exit,
            ContextExit::Returned(base.clone()),
            "Bytecode -> Cranelift recycle thaw disagrees\n{m:#?}"
        );
    }
    let exit_j_to_bc = thaw_clock_engine(&m, digest, false, clock_after_j, &j_snap).unwrap();
    assert_eq!(
        exit_j_to_bc,
        ContextExit::Returned(base),
        "Cranelift -> Bytecode recycle thaw disagrees\n{m:#?}"
    );
}
