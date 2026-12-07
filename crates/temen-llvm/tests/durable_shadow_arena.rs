//! **#1534 — a C guest on the LLVM on-ramp is a durable domain.**
//!
//! #1503 made the durable shadow arena a module-declared, verified parameter (`memory N shadow BASE
//! END`, INVARIANTS.md #16: no default placement — a module that declares none is not freezable).
//! Every hand-written and Forth-emitted module declares one; the translator did not, so
//! `transform_module*` failed closed with `NoShadowArena` for every C guest. `--shadow-arena
//! <contexts>` (`TranslateOptions::shadow_contexts`) reserves the arena as BSS above the other
//! low-window reserves and below the heap — allocator-neutral by construction, and clear of every
//! data segment, which is R9's "guest bytes never alias the arena" as a static check.
//!
//! The fixture (`fixtures/durable_probe.c`) is a loop that writes one line per iteration through the
//! powerbox `Stream` cap. Armed with `arm_freeze_after_backedges`, a run unwinds mid-loop into that
//! arena, freezes through `temen-snapshot`, restores into a **fresh** host and thaws to finish the
//! remaining lines: the two halves' stdout concatenated is the uninterrupted run's.

#![cfg(all(unix, target_arch = "x86_64"))]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use temen_ir::durable_abi::{ShadowArena, DEFAULT_SHADOW_STRIDE, MAX_SHADOW_CONTEXTS};
use temen_ir::Module;
use temen_kernel::{ContextExit, DomainControl};
use temen_runtime::{
    compile_bytecode, compile_cranelift, module_digest, run, thaw, Engine as RuntimeEngine,
    RunConfig, RunMode, StdPowerbox,
};
use temen_snapshot::runtime::decode_runtime_artifact;

/// The probe's five lines, the uninterrupted run's stdout.
const FULL_OUT: &str = "tick\ntick\ntick\ntick\ntick\n";

const PROBE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/durable_probe.ll"
);

/// A guest that *does* use the data stack (frames) and the float scratch (`printf`), so its window
/// already reserves the regions the arena has to sit above.
const PIPELINE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/pipeline.ll");

/// Translate `ll`, reserving `contexts` shadow regions (`None` = no arena, today's default).
fn translate(ll: &str, contexts: Option<u32>) -> Result<Module, temen_llvm::Error> {
    let opts = temen_llvm::TranslateOptions {
        shadow_contexts: contexts,
        ..Default::default()
    };
    let m = temen_llvm::translate_ll_path_with_options(ll, opts)?.module;
    temen_verify::verify_module(&m).expect("a translated module verifies");
    Ok(m)
}

/// The probe, which every durable check below runs.
fn translated(contexts: Option<u32>) -> Result<Module, temen_llvm::Error> {
    translate(PROBE, contexts)
}

fn arena_of(m: &Module) -> ShadowArena {
    m.memory
        .and_then(|x| x.shadow)
        .expect("the module declares a shadow arena")
}

/// The gap #1534 closes: without the flag the translator emits no arena — which is right for a
/// non-durable guest, and is exactly why the durable transform fails closed on it.
#[test]
fn without_the_flag_a_c_guest_is_not_freezable() {
    let m = translated(None).expect("translate");
    assert!(
        m.memory
            .expect("the probe declares a window")
            .shadow
            .is_none(),
        "a guest that asked for no arena must reserve none"
    );
    assert_eq!(
        temen_durable::transform_module_assume_confined(&m),
        Err(temen_durable::TransformError::NoShadowArena),
        "the transform must fail closed on a module that declares no arena (INVARIANTS.md #16)"
    );
}

/// With the flag the arena is where the verifier and every backend need it: clear of the NULL guard,
/// 8-aligned, `contexts` whole regions, inside the window — and clear of the guest's own data (R9). `verify_module` in `translated()` has already rejected a violation of any of
/// these; the assertions name them so a regression says which one moved.
#[test]
fn the_flag_declares_a_verified_arena_clear_of_the_guest_image() {
    let m = translated(Some(4)).expect("translate");
    let a = arena_of(&m);
    let win = m.memory.expect("window").size();
    assert!(
        a.base >= temen_ir::module_null_guard(),
        "arena on the NULL guard"
    );
    assert_eq!(a.base % 8, 0, "arena base must be 8-aligned");
    assert_eq!(a.contexts(), 4, "four regions were asked for");
    assert_eq!(a.size(), 4 * DEFAULT_SHADOW_STRIDE);
    assert!(
        a.end <= win,
        "arena [{:#x}, {:#x}) outside the window {win:#x}",
        a.base,
        a.end
    );
    for (i, d) in m.data.iter().enumerate() {
        let end = d.offset + d.bytes.len() as u64;
        assert!(
            end <= a.base || d.offset >= a.end,
            "data segment {i} [{:#x}, {end:#x}) overlaps the arena [{:#x}, {:#x})",
            d.offset,
            a.base,
            a.end
        );
    }
    // …and not merely clear of them *byte*-wise: the arena is written during freeze/thaw while D40
    // protects read-only segments page-granularly, so sharing a page with the last read-only global
    // faults on the first shadow push (it did, before the base was page-aligned).
    assert_eq!(
        a.base % temen_ir::POWERBOX_STACK_PAGE,
        0,
        "the arena base must be host-page-aligned, not just 8-aligned"
    );
}

/// The arena sits on top of what the window already holds, not at a fixed offset — so a guest whose
/// window already reserves a data stack and float scratch pays **nothing** for it, and one that
/// reserves neither does not pay for a data stack it never uses.
#[test]
fn the_arena_is_placed_above_what_the_window_already_holds() {
    let bare = translate(PIPELINE, None).expect("translate");
    let durable = translate(PIPELINE, Some(8)).expect("translate");
    let (bare, durable) = (
        bare.memory.expect("window"),
        durable.memory.expect("window"),
    );
    assert_eq!(
        bare.size_log2, durable.size_log2,
        "a guest with frames + float scratch has room for the arena in the window it already had"
    );
    let a = durable.shadow.expect("arena");
    assert!(
        a.end <= durable.size(),
        "arena [{:#x}, {:#x}) inside the window {:#x}",
        a.base,
        a.end,
        durable.size()
    );
    // The frameless probe is the other side of the rule: its window grows to hold the arena, but
    // only by the arena — not by the 1 MiB data-stack reserve it never uses.
    let probe = translated(Some(4))
        .expect("translate")
        .memory
        .expect("window");
    let a = probe.shadow.expect("arena");
    assert!(
        probe.size() < a.base + 4 * temen_ir::POWERBOX_STACK_RESERVE,
        "a frameless guest must not be sized as if it reserved a data stack (window {:#x}, arena at {:#x})",
        probe.size(),
        a.base
    );
}

/// The durable transform accepts the translated guest on the **strict** path — the one for an
/// untrusted module — and the instrumented module verifies. The probe passes its string constant by
/// address but never loads or stores through it, so R9's "no guest memory ops" rule holds; a C guest
/// that does touch memory (most of them) needs `transform_module_assume_confined`, the cooperating-
/// toolchain path the Forth kernel takes (#1236). Both are checked here, since the arena is what
/// either one needs.
#[test]
fn the_durable_transform_accepts_a_translated_c_guest() {
    let m = translated(Some(4)).expect("translate");
    for (path, t) in [
        ("strict", temen_durable::transform_module(&m)),
        (
            "confined",
            temen_durable::transform_module_assume_confined(&m),
        ),
    ] {
        let inst = t.unwrap_or_else(|e| panic!("the {path} transform accepts the guest: {e:?}"));
        assert_eq!(
            inst.funcs.len(),
            m.funcs.len(),
            "{path}: the transform instruments in place; it must not add or drop functions"
        );
        temen_verify::verify_module(&inst)
            .unwrap_or_else(|e| panic!("the {path}-instrumented guest verifies: {e:?}"));
    }
}

/// The count is the module's, so it is range-checked where it is declared rather than deferred to
/// the verifier's `ShadowArenaInvalid`.
#[test]
fn the_context_count_is_range_checked() {
    for n in [0, MAX_SHADOW_CONTEXTS as u32 + 1] {
        assert!(
            matches!(translated(Some(n)), Err(temen_llvm::Error::Unsupported(_))),
            "{n} contexts must be refused at translate time"
        );
    }
    translated(Some(MAX_SHADOW_CONTEXTS as u32)).expect("the cap itself is accepted");
}

/// `--shadow-region` (#1872) widens each region: the declared arena holds the same contexts at the
/// wider stride, and a stride the verifier would refuse is refused where it is declared.
#[test]
fn the_region_stride_is_declared_and_range_checked() {
    let with = |stride: u64| {
        temen_llvm::translate_ll_path_with_options(
            PROBE,
            temen_llvm::TranslateOptions {
                shadow_contexts: Some(4),
                shadow_stride: stride,
                ..Default::default()
            },
        )
        .map(|t| t.module)
    };
    let wide = with(8 * DEFAULT_SHADOW_STRIDE).expect("translate");
    temen_verify::verify_module(&wide).expect("a wide-region guest verifies");
    let a = arena_of(&wide);
    assert_eq!(a.stride, 8 * DEFAULT_SHADOW_STRIDE);
    assert_eq!(a.contexts(), 4);
    for bad in [DEFAULT_SHADOW_STRIDE / 2, DEFAULT_SHADOW_STRIDE + 8] {
        assert!(
            matches!(with(bad), Err(temen_llvm::Error::Unsupported(_))),
            "a {bad}-byte region must be refused at translate time"
        );
    }
}

/// The `temen-runtime` engines a durable translated guest runs on.
#[derive(Clone, Copy, Debug)]
enum Engine {
    Bytecode,
    Cranelift,
}

fn compile_for(engine: Engine, inst: &Module) -> RuntimeEngine {
    match engine {
        Engine::Bytecode => compile_bytecode(inst).expect("compile bytecode"),
        Engine::Cranelift => compile_cranelift(inst).expect("compile cranelift"),
    }
}

fn mode_for(engine: Engine) -> RunMode {
    match engine {
        Engine::Bytecode => RunMode::Cooperative,
        Engine::Cranelift => RunMode::Parallel,
    }
}

/// The whole point: a translated C guest **freezes mid-loop and thaws to finish**. The run unwinds
/// into its declared arena with the loop counter live in a shadow frame; the canonical v56 artifact
/// thaws into a fresh host that never ran the guest, and the thawed half prints exactly the lines
/// the frozen half did not. The artifact is engine-neutral (DURABILITY.md §4 "JIT parity"), so
/// every freeze/thaw engine combination (`Bytecode <-> Cranelift`) produces the exact same output.
fn freeze_and_thaw(freeze_on: Engine, thaw_on: Engine) {
    let m = translated(Some(4)).expect("translate");
    let inst = temen_durable::transform_module(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("instrumented verifies");
    let digest = module_digest(&inst);

    // Freeze right after the 2nd stdout write so the first half is a non-empty proper prefix and
    // the loop counter is live in the shadow frame.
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

    let frozen = run(compile_for(freeze_on, &inst), 0, &[], freeze_cfg);
    let artifact = frozen
        .snapshot
        .unwrap_or_else(|| panic!("expected freeze snapshot on {freeze_on:?}"));
    let decoded = decode_runtime_artifact(&artifact).expect("decode canonical v56 artifact");
    assert_eq!(decoded.module_digest, digest);
    assert!(decoded.shadow.is_some());

    let first = String::from_utf8(freeze_pb.stdout()).expect("utf8");
    assert!(
        FULL_OUT.starts_with(&first) && !first.is_empty() && first != FULL_OUT,
        "the frozen half is a proper prefix of the uninterrupted output, got {first:?}"
    );

    // Thaw into a fresh host that never ran the guest.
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

    let thawed = thaw(compile_for(thaw_on, &inst), digest, 0, &artifact, thaw_cfg)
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
