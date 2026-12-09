//! #1236 — **freeze/thaw a live Forth session.**
//!
//! Step 1: *is the Forth kernel a durable domain?* Yes, on both halves. Its **code** is durable-ready: the durable transform accepts all 77 functions
//! through `transform_module_assume_confined`, and the instrumented module verifies. Its **memory map**
//! declares where the durable runtime may keep its per-context shadow regions — `memory 20 shadow
//! 475136 524288`, i.e. `[0x74000, 0x80000)`, inside the `sandbox` spawn-scratch page — and the verifier
//! holds that declaration to the geometry every backend assumes, including that no data segment
//! overlaps it (the R9 "guest bytes never alias the arena" contract, checked statically).
//!
//! History: before #1503 the arena was a substrate constant under `0x10000`, and the kernel's 24 data
//! segments at `0x8000` sat inside it — a live collision once a session had a root plus a few `task`
//! fibers. The fix was never to move the data: placement is the guest's (INVARIANTS.md #16), so the
//! kernel now says where its arena goes and the collision cannot exist. `transform_module` (the strict
//! path for an *untrusted* module) still fails closed with `GuestUsesMemory` because the kernel does
//! guest loads/stores at all; a cooperating toolchain's module — this one — uses `assume_confined`.
//!
//! Steps 2–3 (below the step-1 checks): the kernel's *words* are durable too — under a durable `Jit`
//! grant every submitted unit is instrumented before verify (the confined durable validator, since a
//! REPL line-unit touches the REPL stack), the R8 install fence admits the suspending fiber words —
//! and a live session freezes mid-transcript with a `task` parked at its `yield`, serializes through
//! `temen-snapshot`, restores into a fresh host, and thaws to the uninterrupted output, on the
//! tree-walker, on the JIT, and across them.
#![cfg(all(unix, target_arch = "x86_64"))]

fn kernel() -> temen_ir::Module {
    let m = temen_text::parse_module(include_str!("../demos/forth/forth.temt"))
        .expect("forth.temt parses");
    temen_verify::verify_module(&m).expect("forth.temt verifies");
    m
}

/// The kernel's **code** is durable-ready: every function passes the durable transform's shape rules
/// through the confined path, and the instrumented module verifies. This is the half of #1236 that
/// needed no work — if it ever regresses, the memory-map work below is pointless.
#[test]
fn the_durable_transform_accepts_the_whole_kernel() {
    let m = kernel();
    let t = temen_durable::transform_module_assume_confined(&m)
        .expect("the durable transform accepts the kernel through the confined path");
    assert_eq!(
        t.funcs.len(),
        m.funcs.len(),
        "the transform instruments in place; it must not add or drop functions"
    );
    temen_verify::verify_module(&t).expect("the instrumented kernel verifies");
}

/// …and the **strict** path refuses it, because the kernel does guest memory ops that could alias
/// the reserved region. That refusal is correct and is what `assume_confined` exists to let a
/// cooperating guest opt out of — once it genuinely reserves the region (see the module docs).
#[test]
fn the_strict_transform_refuses_the_kernel_for_aliasing_the_durable_reserve() {
    let m = kernel();
    assert_eq!(
        temen_durable::transform_module(&m),
        Err(temen_durable::TransformError::GuestUsesMemory),
        "the strict path must fail closed for a guest whose memory ops could alias the durable control words or its arena"
    );
}

/// The kernel **declares** its shadow arena, the verifier accepts it, and it is clear of every data
/// segment — the precondition #1236's freeze/thaw needs, now a property of the module rather than a
/// gap to work around. It also holds enough contexts for a REPL with a root and a handful of `task`
/// fibers.
#[test]
fn the_kernel_declares_an_arena_clear_of_its_data() {
    use temen_ir::durable_abi::{ShadowArena, DEFAULT_SHADOW_STRIDE};
    let m = kernel(); // `kernel()` already ran the verifier, which rejects a data/arena overlap
    let arena = m
        .memory
        .and_then(|x| x.shadow)
        .expect("forth.temt declares a shadow arena");
    assert_eq!(
        arena,
        ShadowArena::new(0x74000, 0x80000),
        "the arena lives in the sandbox spawn-scratch page, below the child carve"
    );
    for (i, d) in m.data.iter().enumerate() {
        let end = d.offset + d.bytes.len() as u64;
        assert!(
            end <= arena.base || d.offset >= arena.end,
            "data segment {i} [{:#x}, {end:#x}) overlaps the arena [{:#x}, {:#x})",
            d.offset,
            arena.base,
            arena.end
        );
    }
    assert!(
        arena.contexts() >= 8,
        "a REPL with a root and a few task fibers needs several contexts; got {} (stride {DEFAULT_SHADOW_STRIDE})",
        arena.contexts()
    );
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
    let inst = temen_durable::transform_module_assume_confined(&kernel())
        .expect("the durable transform accepts the kernel through the confined path");
    temen_verify::verify_module(&inst).expect("instrumented kernel verifies");
    let digest = module_digest(&inst);
    (inst, digest)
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

/// The gap the confined validator closes, pinned: the **strict** durable grant refuses the first
/// line-unit that resumes a fiber (it also loads/stores the REPL stack), so the transcript degrades
/// to `compile error` there.
#[test]
fn the_strict_durable_grant_refuses_a_line_unit_that_resumes_a_fiber() {
    let (inst, digest) = instrumented();
    let pb = StdPowerbox::new(SESSION.as_bytes().to_vec());
    let cfg = durable_config(&pb, digest, JitDurableMode::Strict);
    let out = run(compile_for(Backend::Bytecode, &inst), 0, &[], cfg);
    assert!(
        matches!(out.exit, ContextExit::Returned(_)),
        "expected clean return, got {:?}",
        out.exit
    );
    let printed = String::from_utf8(pb.stdout()).unwrap();
    assert!(
        printed.starts_with("compile error -22\n"),
        "the strict validator must refuse the resuming line-unit (R9: it touches guest memory), got {printed:?}"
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
