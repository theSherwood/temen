//! **#1534 & #3319 — any C guest on the LLVM on-ramp is natively a durable domain.**
//!
//! With canonical `FrameSnap` (#3319), translated LLVM/C modules require zero `--shadow-arena`
//! reservation and zero IR-to-IR shadow-stack transform: `durable_probe.ll` freezes mid-loop on
//! Bytecode or Cranelift, serializes through `temen-snapshot`, restores into a fresh host, and
//! thaws across every `Bytecode <-> Cranelift` combination to finish the remaining lines.

#![cfg(all(unix, target_arch = "x86_64"))]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use temen_ir::Module;
use temen_kernel::{ContextExit, DomainControl};
use temen_runtime::{
    compile_bytecode, compile_cranelift, module_digest, run, thaw, Engine as RuntimeEngine,
    RunConfig, RunMode, StdPowerbox,
};
use temen_snapshot::runtime::decode_runtime_artifact;

const FULL_OUT: &str = "tick\ntick\ntick\ntick\ntick\n";

const PROBE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/durable_probe.ll"
);

fn translated() -> Module {
    let m = temen_llvm::translate_ll_path_with_options(PROBE, Default::default())
        .expect("translate")
        .module;
    temen_verify::verify_module(&m).expect("a translated module verifies");
    m
}

#[derive(Clone, Copy, Debug)]
enum Engine {
    Bytecode,
    Cranelift,
}

fn compile_for(engine: Engine, m: &Module) -> RuntimeEngine {
    match engine {
        Engine::Bytecode => compile_bytecode(m).expect("compile bytecode"),
        Engine::Cranelift => compile_cranelift(m).expect("compile cranelift"),
    }
}

fn mode_for(engine: Engine) -> RunMode {
    match engine {
        Engine::Bytecode => RunMode::Cooperative,
        Engine::Cranelift => RunMode::Parallel,
    }
}

fn freeze_and_thaw(freeze_on: Engine, thaw_on: Engine) {
    let m = translated();
    let digest = module_digest(&m);

    // Freeze right after the 2nd stdout write so the first half is a non-empty proper prefix and
    // the loop counter is live in the canonical IR frame.
    let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
    let ctl_for_cb = Arc::clone(&ctl_slot);
    let ctl_for_tee = Arc::clone(&ctl_slot);
    let writes = Arc::new(AtomicUsize::new(0));
    let writes_for_tee = Arc::clone(&writes);

    let freeze_pb = StdPowerbox::new(Vec::new());
    freeze_pb.set_stdout_tee(move |_chunk| {
        if writes_for_tee.fetch_add(1, Ordering::AcqRel) == 1 {
            if let Some(ref ctl) = *ctl_for_tee.lock().unwrap() {
                ctl.trigger_freeze();
            }
        }
    });
    let mut freeze_cfg = RunConfig {
        mode: mode_for(freeze_on),
        module_digest: Some(digest),
        import_slot_rules: vec![Some(temen_runtime::ImportSlotRule::NamedOp {
            grant_name: "stdout".into(),
            op: 1,
        })],
        on_domain_created: Some(Arc::new(move |_id, ctl| {
            *ctl_for_cb.lock().unwrap() = Some(ctl);
        })),
        ..RunConfig::default()
    };
    freeze_pb.configure_run(&mut freeze_cfg);

    let frozen = run(compile_for(freeze_on, &m), 0, &[], freeze_cfg);
    let artifact = frozen
        .snapshot
        .unwrap_or_else(|| panic!("expected freeze snapshot on {freeze_on:?}"));
    let decoded = decode_runtime_artifact(&artifact).expect("decode canonical artifact");
    assert_eq!(decoded.module_digest, digest);
    assert!(decoded.has_frames());

    let first = String::from_utf8(freeze_pb.stdout()).expect("utf8");
    assert!(
        FULL_OUT.starts_with(&first) && !first.is_empty() && first != FULL_OUT,
        "the frozen half is a proper prefix of the uninterrupted output, got {first:?}"
    );

    let thaw_pb = StdPowerbox::new(Vec::new());
    let mut thaw_cfg = RunConfig {
        mode: mode_for(thaw_on),
        import_slot_rules: vec![Some(temen_runtime::ImportSlotRule::NamedOp {
            grant_name: "stdout".into(),
            op: 1,
        })],
        ..RunConfig::default()
    };
    thaw_pb.configure_run(&mut thaw_cfg);

    let thawed = thaw(compile_for(thaw_on, &m), digest, 0, &artifact, thaw_cfg)
        .unwrap_or_else(|e| panic!("thaw {freeze_on:?} -> {thaw_on:?}: {e}"));
    assert!(
        matches!(thawed.exit, ContextExit::Returned(_)),
        "thawed exit on {thaw_on:?}: {:?}",
        thawed.exit
    );
    let second = String::from_utf8(thaw_pb.stdout()).expect("utf8");
    assert_eq!(
        format!("{first}{second}"),
        FULL_OUT,
        "frozen half {first:?} ({freeze_on:?}) + thawed half {second:?} ({thaw_on:?}) must equal the uninterrupted run"
    );
}

#[test]
fn a_translated_c_guest_freezes_mid_loop_and_thaws() {
    freeze_and_thaw(Engine::Bytecode, Engine::Bytecode);
}

#[test]
fn a_guest_frozen_on_bytecode_thaws_on_cranelift() {
    freeze_and_thaw(Engine::Bytecode, Engine::Cranelift);
}

#[test]
fn a_guest_frozen_on_cranelift_thaws_on_bytecode_and_cranelift() {
    freeze_and_thaw(Engine::Cranelift, Engine::Bytecode);
    freeze_and_thaw(Engine::Cranelift, Engine::Cranelift);
}
