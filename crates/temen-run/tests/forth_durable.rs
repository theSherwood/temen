//! #1236 — **freeze/thaw a live Forth session.**
//!
//! With canonical `FrameSnap` durability (#3319), the un-instrumented Forth kernel (`forth.temt`)
//! and its guest-JIT words freeze and thaw natively on both bytecode and Cranelift — and across
//! them — with zero shadow-stack instrumentation and zero runtime-private words in guest memory.
#![cfg(all(unix, target_arch = "x86_64"))]

fn kernel() -> temen_ir::Module {
    let m = temen_text::parse_module(include_str!("../demos/forth/forth.temt"))
        .expect("forth.temt parses");
    temen_verify::verify_module(&m).expect("forth.temt verifies");
    m
}

/// The un-instrumented Forth kernel parses, verifies, and compiles cleanly for both backends.
#[test]
fn the_uninstrumented_kernel_verifies_and_compiles() {
    let m = kernel();
    let _ = compile_bytecode(&m).expect("bytecode compiles forth kernel");
    let _ = compile_cranelift(&m).expect("cranelift compiles forth kernel");
}

// ---------------------------------------------------------------------------------------------
// Steps 2 + 3 — the kernel as a live durable domain: words compile under a durable `Jit` grant,
// and a session freezes mid-transcript (a `task` suspended) and thaws to the same output.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

use temen_kernel::{ContextExit, DomainControl, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, module_digest, run, thaw, JitDurableMode, JitGrantConfig,
    RunConfig, RunMode, StdPowerbox,
};
use temen_snapshot::runtime::decode_runtime_artifact;

const JIT_TABLE_LOG2: u8 = 10;

/// The transcript every freeze/thaw check runs: a definition, a `task` resumed twice (so it is
/// **suspended** with state when the freeze lands between its resumes), a second definition and a
/// third resume after the freeze point, and memory words whose line-units load/store the REPL stack.
const SESSION: &str = ": counter ( x -- y ) begin 1+ dup yield drop again ;\n\
    ' counter task\n\
    dup 0 resume . . cr\n\
    dup 10 resume . . cr\n\
    : sq ( n -- n ) dup * ;\n\
    7 sq . cr\n\
    dup 100 resume . . cr\n\
    variable x  42 x !  x @ . cr\n\
    drop\n";
const SESSION_OUT: &str = "1 0 \n2 0 \n49 \n3 0 \n42 \n";

fn instrumented() -> (temen_ir::Module, [u8; 32]) {
    let m = kernel();
    let digest = module_digest(&m);
    (m, digest)
}

#[derive(Clone, Copy, Debug)]
enum Backend {
    Bytecode,
    Jit,
}

fn compile_for(backend: Backend, m: &temen_ir::Module) -> temen_runtime::Engine {
    match backend {
        Backend::Bytecode => compile_bytecode(m).expect("compile bytecode"),
        Backend::Jit => compile_cranelift(m).expect("compile jit"),
    }
}

fn durable_config(
    pb: &Arc<StdPowerbox>,
    digest: [u8; 32],
    durable_mode: JitDurableMode,
) -> RunConfig {
    let mut cfg = RunConfig {
        mode: RunMode::Parallel,
        module_digest: Some(digest),
        limits: Limits {
            fuel: 50_000_000_000,
            ..Limits::default()
        },
        ..RunConfig::default()
    }
    .with_jit_config(JitGrantConfig::new(JIT_TABLE_LOG2).with_durable_mode(durable_mode));
    pb.configure_run(&mut cfg);
    cfg
}

/// **Step 3 — the install fence and the durable gate admit the kernel's words.** Under a durable
/// `Jit` grant every unit the kernel submits is instrumented before verify: pure words, memory
/// words, and the fiber words. The transcript's output is the plain run's, byte for byte.
#[test]
fn the_kernels_words_compile_under_a_durable_jit_grant() {
    let (inst, digest) = instrumented();
    for backend in [Backend::Bytecode, Backend::Jit] {
        let pb = StdPowerbox::new(SESSION.as_bytes().to_vec());
        let cfg = durable_config(&pb, digest, JitDurableMode::AssumeConfined);
        let out = run(compile_for(backend, &inst), 0, &[], cfg);
        assert!(
            matches!(out.exit, ContextExit::Returned(_)),
            "{backend:?}: expected clean return, got {:?}",
            out.exit
        );
        assert_eq!(
            String::from_utf8(pb.stdout()).unwrap(),
            SESSION_OUT,
            "a durable session on {backend:?} must print exactly what a plain one does"
        );
    }
}

/// Under canonical `FrameSnap` (#3319), guest-JIT units require no shadow arena so `Strict` runs
/// the full Forth transcript cleanly, while `JitDurableMode::Disabled` still fails closed (`-EINVAL`).
#[test]
fn the_strict_durable_grant_runs_and_disabled_refuses() {
    let (inst, digest) = instrumented();
    let pb = StdPowerbox::new(SESSION.as_bytes().to_vec());
    let cfg = durable_config(&pb, digest, JitDurableMode::Strict);
    let out = run(compile_for(Backend::Bytecode, &inst), 0, &[], cfg);
    assert!(
        matches!(out.exit, ContextExit::Returned(_)),
        "expected clean return, got {:?}",
        out.exit
    );
    assert_eq!(
        String::from_utf8(pb.stdout()).unwrap(),
        SESSION_OUT,
        "Strict durable grant runs Forth session natively via canonical FrameSnap"
    );

    let pb_dis = StdPowerbox::new(SESSION.as_bytes().to_vec());
    let mut cfg_dis = durable_config(&pb_dis, digest, JitDurableMode::Disabled);
    cfg_dis.durable_run = Some(true);
    let out_dis = run(compile_for(Backend::Bytecode, &inst), 0, &[], cfg_dis);
    assert!(matches!(out_dis.exit, ContextExit::Returned(_)));
    let printed = String::from_utf8(pb_dis.stdout()).unwrap();
    assert!(
        printed.starts_with("compile error -22\n"),
        "Disabled durable grant must refuse compilation (-EINVAL), got {printed:?}"
    );
}

/// **Step 2 — freeze a live session, thaw it, continue.** Trigger freeze as soon as the first
/// `resume` prints `"1 0 \n"` (while `counter` is suspended holding `1`), serialize into the
/// engine-neutral `temen-snapshot::runtime` container, thaw into a fresh `StdPowerbox` carrying
/// only the unconsumed tail of `SESSION`, and verify the concatenated stdout matches `SESSION_OUT`
/// across Bytecode, Cranelift JIT, and cross-engine freeze/thaw.
fn freeze_and_thaw(freeze_on: Backend, thaw_on: Backend) {
    let (inst, digest) = instrumented();
    let pb = StdPowerbox::new(SESSION.as_bytes().to_vec());
    let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
    let seen = Arc::new(Mutex::new(Vec::<u8>::new()));
    let triggered = Arc::new(AtomicBool::new(false));
    {
        let ctl_slot = Arc::clone(&ctl_slot);
        let seen = Arc::clone(&seen);
        let triggered = Arc::clone(&triggered);
        pb.set_stdout_tee(move |chunk| {
            let mut s = seen.lock().unwrap();
            s.extend_from_slice(chunk);
            if s.starts_with(b"1 0 \n") && !triggered.swap(true, Ordering::AcqRel) {
                if let Some(ref ctl) = *ctl_slot.lock().unwrap() {
                    ctl.trigger_freeze();
                }
            }
        });
    }
    let mut cfg = durable_config(&pb, digest, JitDurableMode::AssumeConfined);
    let prev_cb = cfg.on_domain_created.take();
    let ctl_cb = Arc::clone(&ctl_slot);
    cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
        *ctl_cb.lock().unwrap() = Some(ctl.clone());
        if let Some(ref prev) = prev_cb {
            prev(id, ctl);
        }
    }));

    let out = run(compile_for(freeze_on, &inst), 0, &[], cfg);
    let snap = out.snapshot.unwrap_or_else(|| {
        panic!(
            "the armed run on {freeze_on:?} must have frozen, got exit {:?}",
            out.exit
        )
    });
    let first = String::from_utf8(pb.stdout()).unwrap();
    assert!(
        SESSION_OUT.starts_with(&first) && !first.is_empty() && first != SESSION_OUT,
        "the frozen half is a proper prefix of the uninterrupted output, got {first:?}"
    );
    let art = decode_runtime_artifact(&snap).expect("snapshot decodes");
    assert!(
        !art.jit_tables.is_empty() && !art.jit_tables[0].units.is_empty(),
        "snapshot carries the compiled Forth words"
    );
    assert!(
        !art.fibers.is_empty(),
        "snapshot carries the suspended `counter` task"
    );

    // Thaw into a fresh powerbox holding only the unconsumed tail of stdin.
    let consumed = pb.snapshot_streams().stdin_pos;
    let remaining_stdin = SESSION.as_bytes()[consumed..].to_vec();
    let thaw_pb = StdPowerbox::new(remaining_stdin);
    let mut thaw_cfg = RunConfig {
        mode: RunMode::Parallel,
        limits: Limits {
            fuel: 50_000_000_000,
            ..Limits::default()
        },
        ..RunConfig::default()
    }
    .with_jit_config(
        JitGrantConfig::new(JIT_TABLE_LOG2).with_durable_mode(JitDurableMode::AssumeConfined),
    );
    thaw_pb.configure_run(&mut thaw_cfg);

    let tout = thaw(compile_for(thaw_on, &inst), digest, 0, &snap, thaw_cfg)
        .unwrap_or_else(|e| panic!("thaw {freeze_on:?} -> {thaw_on:?} failed: {e}"));
    let second = String::from_utf8(thaw_pb.stdout()).unwrap();
    assert!(
        matches!(tout.exit, ContextExit::Returned(_)),
        "thawed run ({freeze_on:?} -> {thaw_on:?}) ended abnormally: {:?}",
        tout.exit
    );
    assert_eq!(
        format!("{first}{second}"),
        SESSION_OUT,
        "frozen half {first:?} ({freeze_on:?}) + thawed half {second:?} ({thaw_on:?}) must equal the uninterrupted transcript"
    );
}

#[test]
fn a_live_session_freezes_with_a_suspended_task_and_thaws() {
    freeze_and_thaw(Backend::Bytecode, Backend::Bytecode);
}

#[test]
fn a_live_session_freezes_and_thaws_on_the_jit() {
    freeze_and_thaw(Backend::Jit, Backend::Jit);
}

#[test]
fn a_session_frozen_on_the_tree_walker_thaws_on_the_jit() {
    freeze_and_thaw(Backend::Bytecode, Backend::Jit);
}

#[test]
fn a_session_frozen_on_the_jit_thaws_on_bytecode() {
    freeze_and_thaw(Backend::Jit, Backend::Bytecode);
}
