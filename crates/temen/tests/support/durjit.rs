//! Cross-backend arm of the freeze/thaw equivalence property (DURABILITY.md §7/§12.6).
//!
//! The instrumented IR the durable transform emits is ordinary control flow + window
//! loads/stores — nothing VM-specific — so the *same* artifact must drive identically on
//! `temen-runtime` Bytecode and Cranelift. This module reuses the in-scope generator (`durgen`,
//! shared with `temen-durable`'s `durable_fuzz` smoke) and asserts the two backends agree on
//! three claims:
//!
//!   1. **NORMAL** — instrumented run returns the same value on both backends;
//!   2. **freeze** — both leave a byte-identical shadow region *and* serialize through the v56
//!      `temen-snapshot::runtime` codec to an equivalent canonical artifact (header digest +
//!      window pages + fibers), plus the §12.6 **canonical** invariant (decode → re-encode
//!      reproduces the artifact byte-for-byte);
//!   3. **thaw portability** — the artifact frozen by **Bytecode** is decoded/thawed on
//!      **Cranelift** under a continued host clock, still reproducing the uninterrupted result
//!      (so Cranelift reloads the saved `call.cap` value, it does not re-issue the call) and
//!      flipping the state word back to `NORMAL`.
//!
//! Shared by the stable `cargo test` driver (`crates/temen/tests/durable_jit.rs`) and the
//! libFuzzer targets (`fuzz/fuzz_targets/durable*_jit.rs`).

#![allow(dead_code)] // each includer uses a subset

#[path = "../../../temen-durable/tests/support/durgen.rs"]
pub mod durgen;

use std::sync::Arc;

use durgen::{gen_loop_module, gen_module, gen_recycle_fiber_module, Gen, RecycleModule, WINDOW};
use temen_durable::{
    arm_freeze_after, init_durable_window, read_state, transform_module, write_state, STATE_NORMAL,
    STATE_UNWINDING,
};
use temen_ir::{cap_id, handles, Module};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, module_digest, run, thaw_with_args, Engine, GrantKind,
    InitialGrant, RunConfig, RunMode, StdPowerbox, STD_HANDLE_CLOCK,
};
use temen_snapshot::runtime::{
    decode_runtime_artifact, encode_runtime_artifact, PageSnapState, RuntimeArtifact,
};

/// The arena every durable test module declares: the pre-#1503 fixed placement `[guard+64, 1<<16)`.
const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

/// The root context's shadow-SP word — the first 8 bytes of its region (§12.8 4A.5).
fn read_sp(w: &[u8]) -> usize {
    let b = TEST_ARENA.region_base(0) as usize;
    u64::from_le_bytes(w[b..b + 8].try_into().unwrap()) as usize
}

fn window_with(state: i32) -> Vec<u8> {
    let mut w = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut w, TEST_ARENA, state);
    w
}

/// Reconstruct a dense `WINDOW`-sized byte slice from a v56 `RuntimeArtifact`'s sparse pages.
fn artifact_window(art: &RuntimeArtifact) -> Vec<u8> {
    let mut buf = vec![0u8; WINDOW];
    for p in &art.pages {
        let bytes = match &p.state {
            PageSnapState::ReadWrite(Some(b)) | PageSnapState::ReadOnly(Some(b)) => b.as_slice(),
            _ => continue,
        };
        let start = (p.page_idx as usize) * 4096;
        let end = (start + bytes.len()).min(buf.len());
        if start < end {
            buf[start..end].copy_from_slice(&bytes[..end - start]);
        }
    }
    buf
}

fn compile_engine(inst: &Module, cranelift: bool) -> Option<Engine> {
    if cranelift {
        match compile_cranelift(inst) {
            Ok(e) => Some(e),
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("Allocation error") || msg.contains("Unsupported") {
                    None
                } else {
                    panic!(
                        "Cranelift failed to compile a verified instrumented module: {msg}\n{inst:#?}"
                    );
                }
            }
        }
    } else {
        Some(compile_bytecode(inst).expect("bytecode compile verified instrumented module"))
    }
}

type ClockRunResult = (ContextExit, Vec<u8>, Option<Vec<u8>>, i64);

fn run_clock_engine(
    inst: &Module,
    digest: [u8; 32],
    cranelift: bool,
    clock_v: i64,
    initial_window: Vec<u8>,
) -> Option<ClockRunResult> {
    let eng = compile_engine(inst, cranelift)?;
    let std_pb = StdPowerbox::new(Vec::new());
    std_pb.set_stepping_clock_ns(clock_v, 1);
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
        caps: Arc::clone(&std_pb) as _,
        initial_grants: vec![InitialGrant {
            name: "clock".into(),
            kind: GrantKind::Host {
                type_id: cap_id::CLOCK,
                inner_handle: STD_HANDLE_CLOCK,
            },
        }],
        init_mem: Some(initial_window),
        module_digest: Some(digest),
        ..RunConfig::default()
    };
    let mut out = run(eng, 0, &[i64::from(clk)], cfg);
    let win = if let Some(ref snap) = out.snapshot {
        let art = decode_runtime_artifact(snap).expect("decode snapshot");
        artifact_window(&art)
    } else {
        let mut buf = vec![0u8; WINDOW];
        if let Some(ref mem) = out.memory {
            for page in 0..(WINDOW / 4096) {
                let off = page * 4096;
                let _ = mem.read_bytes(off as u64, &mut buf[off..off + 4096]);
            }
        }
        buf
    };
    let snap = out.snapshot.take();
    let clock_after = std_pb.current_clock_ns();
    Some((out.exit, win, snap, clock_after))
}

/// Check the cross-backend property on one generated in-scope **call-chain** module.
pub fn fuzz_one_xbackend(g: &mut Gen) {
    let m = gen_module(g);
    let clock_v = g.u64v() as i64;
    check_xbackend(&m, clock_v);
}

/// Check the cross-backend property on one generated **poll-free-loop** module (Phase-4 Slice A):
/// the loop-header back-edge poll must freeze byte-identically on both backends and thaw across the
/// backend boundary, like any other resume point.
pub fn fuzz_loop_one_xbackend(g: &mut Gen) {
    let m = gen_loop_module(g);
    let clock_v = g.u64v() as i64;
    check_xbackend(&m, clock_v);
}

pub fn check_xbackend(m: &Module, clock_v: i64) {
    let inst = transform_module(m).expect("an in-scope module must transform");
    temen_verify::verify_module(&inst).expect("instrumented IR must verify");
    let digest = module_digest(&inst);

    // Bytecode reference: uninterrupted result and frozen artifact. `clock_after` is how far the
    // clock advanced during freeze — the thaw host continues from there (D-scope: the host clock
    // is not in the artifact), so any suspend points re-performed after the resume match the
    // baseline while the frozen point's result is reloaded.
    let (base_exit, _, _, _) =
        run_clock_engine(&inst, digest, false, clock_v, window_with(STATE_NORMAL)).unwrap();
    let ContextExit::Returned(base) = base_exit else {
        panic!("generated programs are trap-free, got {base_exit:?}\n{inst:#?}");
    };
    let (fr_bc_exit, snap_bc_win, snap_bc_bytes, clock_after) =
        run_clock_engine(&inst, digest, false, clock_v, window_with(STATE_UNWINDING)).unwrap();
    assert!(
        matches!(fr_bc_exit, ContextExit::Returned(_)),
        "bytecode freeze returns a placeholder, got {fr_bc_exit:?}"
    );
    let snap_bc = snap_bc_bytes.expect("bytecode freeze captures v56 snapshot");
    assert_eq!(read_state(&snap_bc_win, TEST_ARENA), STATE_UNWINDING);

    // (1) NORMAL: Cranelift agrees with Bytecode's value.
    let Some((j_base, _, _, _)) =
        run_clock_engine(&inst, digest, true, clock_v, window_with(STATE_NORMAL))
    else {
        return;
    };
    assert_eq!(
        j_base,
        ContextExit::Returned(base.clone()),
        "Bytecode/Cranelift disagree in NORMAL phase\n{inst:#?}"
    );

    // (2) freeze: the persisted shadow region & artifact are backend-independent.
    let Some((j_fr, snap_j_win, snap_j_bytes, _)) =
        run_clock_engine(&inst, digest, true, clock_v, window_with(STATE_UNWINDING))
    else {
        return;
    };
    assert!(
        matches!(j_fr, ContextExit::Returned(_)),
        "Cranelift freeze returns a placeholder, not a trap: {j_fr:?}\n{inst:#?}"
    );
    let snap_j = snap_j_bytes.expect("Cranelift freeze captures v56 snapshot");
    assert_eq!(
        read_state(&snap_j_win, TEST_ARENA),
        STATE_UNWINDING,
        "Cranelift leaves the artifact UNWINDING\n{inst:#?}"
    );
    let sp = read_sp(&snap_bc_win).max(read_sp(&snap_j_win));
    assert_eq!(
        &snap_bc_win[..sp],
        &snap_j_win[..sp],
        "Bytecode/Cranelift freeze artifacts diverge over the live shadow region [0,{sp})\n{inst:#?}"
    );

    // (2b) Both backends' v56 artifacts decode cleanly with matching digest, shadow arena, and
    // sparse window pages (canonical content equality across backends).
    let art_bc = decode_runtime_artifact(&snap_bc).expect("decode bytecode v56 artifact");
    let art_j = decode_runtime_artifact(&snap_j).expect("decode Cranelift v56 artifact");
    assert_eq!(art_bc.module_digest, digest);
    assert_eq!(art_j.module_digest, digest);
    assert_eq!(
        art_bc.pages, art_j.pages,
        "Bytecode/Cranelift produce identical v56 window pages\n{inst:#?}"
    );
    assert_eq!(
        art_bc.fibers, art_j.fibers,
        "Bytecode/Cranelift produce identical v56 fiber state\n{inst:#?}"
    );

    // (2c) §12.6 canonical invariant: decode → re-encode reproduces the artifact byte-for-byte.
    let reencoded = encode_runtime_artifact(&art_bc);
    assert_eq!(
        reencoded, snap_bc,
        "re-encoding a decoded v56 artifact is byte-identical\n{inst:#?}"
    );

    // (3) thaw portability through the codec: resume the **Bytecode-frozen** v56 artifact on
    // **Cranelift**, on a host whose clock *continues* from the freeze. Must reproduce `base`
    // (the frozen point's result reloaded, not re-issued — a re-issue would consume the next tick)
    // and end NORMAL.
    let Some(clif_eng) = compile_engine(&inst, true) else {
        return;
    };
    let thaw_pb = StdPowerbox::new(Vec::new());
    thaw_pb.set_stepping_clock_ns(clock_after, 1);
    let clk = handles::pack(0, 1);
    let thaw_cfg = RunConfig {
        mode: RunMode::Parallel,
        limits: Limits {
            fuel: 1_000_000,
            ..Limits::default()
        },
        caps: Arc::clone(&thaw_pb) as _,
        initial_grants: vec![InitialGrant {
            name: "clock".into(),
            kind: GrantKind::Host {
                type_id: cap_id::CLOCK,
                inner_handle: STD_HANDLE_CLOCK,
            },
        }],
        ..RunConfig::default()
    };
    let thawed = thaw_with_args(clif_eng, digest, 0, &[i64::from(clk)], &snap_bc, thaw_cfg)
        .expect("Cranelift thaw of Bytecode artifact");
    assert_eq!(
        thawed.exit,
        ContextExit::Returned(base),
        "Bytecode/Cranelift disagree in thaw phase\n{inst:#?}"
    );
    let mut final_j = vec![0u8; WINDOW];
    if let Some(ref mem) = thawed.memory {
        for page in 0..(WINDOW / 4096) {
            let off = page * 4096;
            let _ = mem.read_bytes(off as u64, &mut final_j[off..off + 4096]);
        }
    }
    assert_eq!(
        read_state(&final_j, TEST_ARENA),
        STATE_NORMAL,
        "Cranelift thaw must flip the state word back to NORMAL\n{inst:#?}"
    );
}

/// Cross-backend recycling freeze/thaw property (recycling step 4): a churn module recycles a slot
/// to generation > 0, parks the real fiber there, and is frozen **mid-run** via `arm_freeze_after`.
/// Bytecode and Cranelift must flatten the recycled fiber to a **byte-identical** durable reserve
/// and v56 fiber metadata (residue generation included), and the Bytecode-frozen artifact must
/// **thaw on Cranelift** to the uninterrupted result — the recycled durable round-trip, both backends.
pub fn fuzz_recycle_fiber_one_xbackend(g: &mut Gen) {
    let RecycleModule {
        module: m,
        arm,
        generation,
    } = gen_recycle_fiber_module(g);
    let inst = transform_module(&m).expect("an in-scope recycling fiber module must transform");
    temen_verify::verify_module(&inst).expect("instrumented recycling IR must verify");
    let digest = module_digest(&inst);

    let run_recycle = |cranelift: bool,
                       arm_after: Option<i64>|
     -> Option<(ContextExit, Vec<u8>, Option<Vec<u8>>)> {
        let eng = compile_engine(&inst, cranelift)?;
        let mut win = init_durable_window(WINDOW, TEST_ARENA);
        if let Some(n) = arm_after {
            arm_freeze_after(&mut win, TEST_ARENA, n);
        }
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
            init_mem: Some(win),
            module_digest: Some(digest),
            ..RunConfig::default()
        };
        let mut out = run(eng, 0, &[], cfg);
        let snap = out.snapshot.take();
        let win_out = if let Some(ref bytes) = snap {
            artifact_window(&decode_runtime_artifact(bytes).expect("decode recycle snap"))
        } else {
            Vec::new()
        };
        Some((out.exit, win_out, snap))
    };

    // Bytecode reference: uninterrupted baseline, then mid-run armed freeze.
    let (base_exit, _, _) = run_recycle(false, None).unwrap();
    let ContextExit::Returned(base) = base_exit else {
        panic!("generated recycling programs are trap-free, got {base_exit:?}\n{inst:#?}");
    };
    let (bc_exit, bc_win, bc_snap_opt) = run_recycle(false, Some(arm)).unwrap();
    assert!(
        matches!(bc_exit, ContextExit::Returned(_)),
        "bytecode armed freeze returns a placeholder, got {bc_exit:?}\n{inst:#?}"
    );
    let bc_snap = bc_snap_opt.expect("bytecode armed freeze produces v56 artifact");
    let bc_art = decode_runtime_artifact(&bc_snap).expect("decode bytecode recycle artifact");
    assert_eq!(
        (bc_art.fibers[0].slot, bc_art.fibers[0].gen),
        (0, generation as u32),
        "bytecode froze the recycled slot 0 at the bumped generation\n{inst:#?}"
    );

    // Cranelift armed freeze.
    let Some((j_exit, j_win, j_snap_opt)) = run_recycle(true, Some(arm)) else {
        return;
    };
    assert!(
        matches!(j_exit, ContextExit::Returned(_)),
        "Cranelift armed freeze returns a placeholder, got {j_exit:?}\n{inst:#?}"
    );
    let j_snap = j_snap_opt.expect("Cranelift armed freeze produces v56 artifact");
    let j_art = decode_runtime_artifact(&j_snap).expect("decode Cranelift recycle artifact");
    assert_eq!(
        (j_art.fibers[0].slot, j_art.fibers[0].gen),
        (0, generation as u32),
        "Cranelift froze the recycled slot 0 at the bumped generation\n{inst:#?}"
    );

    // (2) The two backends armed-freeze the recycled fiber into a byte-identical durable reserve
    // and matching v56 window pages + fiber metadata (residue generation included).
    let reserve = TEST_ARENA.end as usize;
    assert_eq!(
        &bc_win[..reserve],
        &j_win[..reserve],
        "Bytecode/Cranelift armed-freeze the recycled fiber into a byte-identical durable reserve\n{inst:#?}"
    );
    assert_eq!(
        bc_art.pages, j_art.pages,
        "Bytecode/Cranelift produce identical v56 window pages for the recycled fiber\n{inst:#?}"
    );
    assert_eq!(
        bc_art.fibers, j_art.fibers,
        "Bytecode/Cranelift produce identical v56 fiber metadata for the recycled fiber\n{inst:#?}"
    );
    assert_eq!(
        encode_runtime_artifact(&bc_art),
        bc_snap,
        "recycled v56 artifact canonical round-trip\n{inst:#?}"
    );

    // (3) Thaw portability: thaw the Bytecode artifact on Cranelift — the gen-bearing handle
    // resolves to the re-seeded fiber, which re-parks; forward execution reproduces `base`.
    let Some(clif_eng) = compile_engine(&inst, true) else {
        return;
    };
    let thaw_cfg = RunConfig {
        mode: RunMode::Parallel,
        limits: Limits {
            fuel: 1_000_000,
            ..Limits::default()
        },
        ..RunConfig::default()
    };
    let thawed = thaw_with_args(clif_eng, digest, 0, &[], &bc_snap, thaw_cfg)
        .expect("Cranelift failed to thaw recycled Bytecode artifact");
    assert_eq!(
        thawed.exit,
        ContextExit::Returned(base),
        "Bytecode/Cranelift disagree in recycle-thaw phase\n{inst:#?}"
    );
}
