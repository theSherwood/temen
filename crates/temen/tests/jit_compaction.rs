//! DESIGN.md §22 — **code-memory compaction reclaim** and **exact-slot table management** for the
//! guest-driven `Jit`.
//!
//! Under `temen-jit::kernel_engine` + `temen-runtime`, each guest-JIT unit is an independent
//! `Arc<CompiledKernelModule>` installed into the domain's [`KernelFnTable`]. Uninstalling a slot
//! and releasing its `JitCode` handle lets quiescent compaction (`JitSession::compact` /
//! `DomainSession::compact_jit`) drop superseded units and reclaim their code memory immediately,
//! while keeping live slots and live handles intact.

mod support {
    #[path = "kernel_unit.rs"]
    pub mod kernel_unit;
}

use std::sync::Arc;
use support::kernel_unit::KernelDomain;
use temen_encode::encode_module;
use temen_interp::Host;
use temen_ir::{Module, DEFAULT_RESERVED_LOG2};
use temen_jit::{JitOutcome, TrapKind};
use temen_run::{grant_jit, JitSession};
use temen_text::parse_module;
use temen_verify::verify_module;

/// A unit `(i32, i32) -> (i32)` computing `a * b + k`.
fn unit_mul_add(k: i32) -> Module {
    let src = format!(
        "func (i32, i32) -> (i32) {{\nblock 0 (v0: i32, v1: i32) {{\n  v2 = i32.mul v0 v1\n  v3 = i32.const {k}\n  v4 = i32.add v2 v3\n  return v4\n  }}\n}}\n"
    );
    let m = parse_module(&src).expect("parse unit");
    verify_module(&m).expect("verify unit");
    m
}

/// The dispatching parent: `(slot, a, b) -> call.dyn[slot](a, b)`.
const DISPATCH_PARENT: &str = "func (i32, i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32, v2: i32) {\n  v3 = call.dyn (i32, i32) -> (i32) v0 (v1, v2)\n  return v3\n  }\n}\n";

fn dispatch(dom: &KernelDomain, slot: u32, a: i32, b: i32) -> i64 {
    match dom.run_base(0, &[slot as i64, a as i64, b as i64]) {
        JitOutcome::Returned(s) if s.len() == 1 => s[0],
        other => panic!("expected one scalar, got {other:?}"),
    }
}

/// Redefining a function many times at the same `KernelFnTable` slot (`uninstall` + `install_at`)
/// drops superseded `Arc<CompiledKernelModule>`s as soon as the slot releases them, while keeping
/// the live definition dispatching at its exact slot.
#[test]
fn recompaction_reclaims_superseded_definitions() {
    let base = parse_module(DISPATCH_PARENT).expect("parse parent");
    verify_module(&base).expect("verify parent");
    let mut dom = KernelDomain::new(&base, DEFAULT_RESERVED_LOG2, 6);

    let mut slot = None;
    let mut weak_first = None;
    let last_k = 39;
    for k in 0..=last_k {
        let unit = dom.compile_unit(&unit_mul_add(k));
        if k == 0 {
            weak_first = Some(Arc::downgrade(&unit));
        }
        if let Some(s) = slot {
            assert!(dom.table.uninstall(s), "uninstall previous definition");
            assert!(
                dom.table.install_at(s, Arc::clone(&unit), 0),
                "reinstall at the freed slot"
            );
        } else {
            slot = Some(dom.table.install(Arc::clone(&unit), 0).expect("install"));
        }
    }
    let slot = slot.unwrap();
    assert_eq!(dispatch(&dom, slot, 6, 7), 81);
    assert_eq!(dispatch(&dom, slot, 10, 10), 139);
    // The superseded first unit was reclaimed when uninstalled and dropped.
    assert!(
        weak_first.unwrap().upgrade().is_none(),
        "superseded unit must be reclaimed when uninstalled"
    );
}

/// `KernelFnTable::install_at` reproduces exact slot indices across an `uninstall` gap: slots 1
/// and 3 remain callable while slot 2 stays a trapping hole (`IndirectCallType`).
#[test]
fn recompaction_preserves_slots_across_a_gap() {
    let base = parse_module(DISPATCH_PARENT).expect("parse parent");
    verify_module(&base).expect("verify parent");
    let mut dom = KernelDomain::new(&base, DEFAULT_RESERVED_LOG2, 4);

    let mut slots = Vec::new();
    for k in [100, 200, 300] {
        let unit = dom.compile_unit(&unit_mul_add(k));
        slots.push(dom.table.install(unit, 0).expect("install"));
    }
    assert_eq!(slots, vec![1, 2, 3], "dense initial install");
    assert!(dom.table.uninstall(slots[1]));
    assert_eq!(dispatch(&dom, slots[0], 2, 3), 106);
    assert_eq!(dispatch(&dom, slots[2], 2, 3), 306);
    let gap = dom.run_base(0, &[slots[1] as i64, 2, 3]);
    assert!(matches!(
        gap,
        JitOutcome::Trapped(TrapKind::IndirectCallType)
    ));

    // Rebuilding into a fresh domain with `install_at` reproduces exact slots 1 and 3 with gap 2.
    let mut fresh = KernelDomain::new(&base, DEFAULT_RESERVED_LOG2, 4);
    let u100 = fresh.compile_unit(&unit_mul_add(100));
    let u300 = fresh.compile_unit(&unit_mul_add(300));
    assert!(fresh.table.install_at(slots[0], u100, 0));
    assert!(fresh.table.install_at(slots[2], u300, 0));

    assert_eq!(dispatch(&fresh, slots[0], 2, 3), 106);
    assert_eq!(dispatch(&fresh, slots[2], 2, 3), 306);
    let gap = fresh.run_base(0, &[slots[1] as i64, 2, 3]);
    assert!(
        matches!(gap, JitOutcome::Trapped(TrapKind::IndirectCallType)),
        "the uninstalled gap must remain a trapping padding slot: {gap:?}"
    );
}

/// `KernelFnTable::install_at` guards: refuses slot 0 (base module function), out-of-range slots,
/// and already-occupied slots.
#[test]
fn install_at_rejects_invalid_targets() {
    let base = parse_module(DISPATCH_PARENT).expect("parse parent");
    verify_module(&base).expect("verify parent");
    let mut dom = KernelDomain::new(&base, DEFAULT_RESERVED_LOG2, 4);
    let unit = dom.compile_unit(&unit_mul_add(7));

    assert!(
        !dom.table.install_at(0, Arc::clone(&unit), 0),
        "slot 0 is the real function"
    );
    assert!(
        !dom.table.install_at(16, Arc::clone(&unit), 0),
        "slot 16 is out of range"
    );
    assert!(
        !dom.table.install_at(99, Arc::clone(&unit), 0),
        "way out of range"
    );

    assert!(
        dom.table.install_at(5, Arc::clone(&unit), 0),
        "slot 5 is installable padding"
    );
    assert!(
        !dom.table.install_at(5, unit, 0),
        "install_at must refuse an occupied slot"
    );
}

/// A unit blob `(i32, i32) -> (i32)` = `a * b + k`, declaring the parent's `memory 16` so it passes
/// the `Jit` memory-match precondition.
fn unit_blob(k: i32) -> Vec<u8> {
    let src = format!(
        "memory 16\nfunc (i32, i32) -> (i32) {{\nblock 0 (v0: i32, v1: i32) {{\n  v2 = i32.mul v0 v1\n  v3 = i32.const {k}\n  v4 = i32.add v2 v3\n  return v4\n  }}\n}}\n"
    );
    let m = parse_module(&src).expect("parse blob");
    verify_module(&m).expect("verify blob");
    encode_module(&m)
}

// ---------------------------------------------------------------------------------------------
// Auto-compacting guest-driven REPL (`temen_run::JitSession`) — the capstone: a *real* guest that
// drives compile/invoke/release through `call.cap` across many prompts over a persistent window,
// with the session auto-compacting at an occupancy watermark. This closes the §6 loop: a long REPL
// that JITs a fresh unit every prompt never exhausts the 256 MiB code arena, and the guest never
// observes the reclaim.

/// The REPL guest entry `(jit_handle, x) -> (i32)`: compile the blob into a fresh unit, invoke it
/// with `(x, x)`, **release** it (so it becomes dead code the next compaction reclaims), and
/// accumulate the result into window[16384] (above the #1094 NULL guard, persisted across prompts).
/// `BLOBLEN` is patched to the blob's byte length before parsing.
const REPL_INVOKE_SHELL: &str = "memory 16\nfunc (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i64.const 20480\n  v3 = i64.const BLOBLEN\n  v4 = call.cap 11 0 (i64, i64) -> (i64) v0 (v2, v3)\n  v5 = call.cap 11 1 (i64, i32, i32) -> (i32) v0 (v4, v1, v1)\n  v6 = call.cap 11 2 (i64) -> (i64) v0 (v4)\n  v7 = i64.const 16384\n  v8 = i32.load v7\n  v9 = i32.add v8 v5\n  i32.store v7 v9\n  return v9\n  }\n}\n";

/// Drive a `watermark`-auto-compacting `JitSession` for `n` prompts; the blob is seeded at window
/// offset 20480 once and reused every prompt. Returns `(per-prompt results, final window[..16],
/// final occupancy, compactions run)`.
fn run_session(watermark: usize, n: usize) -> (Vec<i64>, Vec<u8>, usize, usize) {
    let blob = unit_blob(10); // x*x + 10
    let base_src = REPL_INVOKE_SHELL.replace("BLOBLEN", &blob.len().to_string());
    let base = parse_module(&base_src).expect("parse shell");
    verify_module(&base).expect("verify shell");

    let mut host = Host::new();
    let jit_h = grant_jit(&mut host, &base, 0); // invoke-only: no install table needed
    let domain = host.resolve_jit_domain(jit_h).expect("domain");
    // The session takes ownership of the host (boxed `Mutex<Host>`, stable address).
    let mut session = JitSession::new(&base, 0, DEFAULT_RESERVED_LOG2, 0, domain, watermark, host)
        .expect("session");

    // Seed the blob into the carried window at offset 20480 (above the #1094 NULL guard, where the
    // guest `call.cap compile`s it); it persists across prompts like any guest state.
    session.seed_window(20480, &blob);

    let mut results = Vec::new();
    for i in 0..n {
        let x = (i as i64) + 2;
        let out = session.run_prompt(&[jit_h as i64, x]).expect("prompt");
        match out {
            JitOutcome::Returned(s) if s.len() == 1 => results.push(s[0]),
            other => panic!("prompt returned {other:?}"),
        }
    }
    (
        results,
        session.window()[..16].to_vec(),
        session.occupancy(),
        session.compactions(),
    )
}

/// **Auto-compaction keeps a long REPL's arena bounded, transparently — on a byte-accurate
/// watermark.** A 30-prompt session that JITs + invokes + releases a fresh unit every prompt
/// produces identical per-prompt results and window state whether auto-compaction is off
/// (`watermark = 0`) or on (a byte watermark of ~4 units), and with it on the session compacts and
/// keeps its **byte** occupancy near the watermark while off it grows with every prompt. The
/// watermark is derived from a one-prompt probe so the test is robust to per-platform code sizes.
#[test]
fn jit_session_auto_compacts_transparently() {
    let n = 30;
    // Probe: one prompt's code-byte cost (a fresh unit + trampoline), to set a watermark that
    // triggers roughly every ~4 prompts regardless of the target's instruction encoding.
    let (_, _, unit_bytes, _) = run_session(0, 1);
    assert!(
        unit_bytes > 0,
        "a compiled unit must report nonzero code bytes"
    );
    let watermark = unit_bytes * 4;

    let (r_off, w_off, occ_off, c_off) = run_session(0, n);
    let (r_on, w_on, occ_on, c_on) = run_session(watermark, n);

    assert_eq!(r_off, r_on, "per-prompt results must be identical");
    assert_eq!(w_off, w_on, "persistent window must be identical");
    // The accumulator advanced: each prompt added x*x + 10 for x = 2..(n+1).
    let expected: i64 = (0..n as i64).map(|i| (i + 2) * (i + 2) + 10).sum();
    assert_eq!(*r_on.last().unwrap(), expected);

    assert_eq!(c_off, 0, "watermark 0 disables auto-compaction");
    assert!(c_on > 0, "the byte watermark must trip auto-compaction");
    assert!(
        occ_off > watermark,
        "without compaction the byte occupancy grows past the watermark: {occ_off}"
    );
    // After each prompt the session compacts once occupancy reaches the watermark; since every unit
    // is released, a compaction drops occupancy to ~0, so the final occupancy is bounded by the
    // watermark plus at most one prompt's worth.
    assert!(
        occ_on <= watermark + unit_bytes && occ_on < occ_off,
        "auto-compaction must bound byte occupancy near the watermark: {occ_on} (off {occ_off}, wm {watermark})"
    );
}

/// A **multi-threaded** REPL shell: `(jit, x) -> (i32)` spawns a worker that compiles+invokes+
/// releases `(7,7)=59` while main compiles+invokes+releases `(x,x)=x*x+10`, joins (so the prompt is
/// quiescent at its end), and accumulates `main+worker` into window[16384] (above the #1094 NULL guard). `BLOBLEN` is patched in. Each
/// prompt redefines (compile) + releases two units, so the arena accumulates dead code that
/// compaction reclaims — exactly the single-threaded REPL pattern, but threaded.
const REPL_THREADED_SHELL: &str = "memory 16\nfunc (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i64.extend_i32_u v0\n  v3 = i64.const 2048\n  v4 = thread.spawn 1 v3 v2\n  v5 = i64.const 20480\n  v6 = i64.const BLOBLEN\n  v7 = call.cap 11 0 (i64, i64) -> (i64) v0 (v5, v6)\n  v8 = call.cap 11 1 (i64, i32, i32) -> (i32) v0 (v7, v1, v1)\n  v9 = call.cap 11 2 (i64) -> (i64) v0 (v7)\n  v10_st, v10 = thread.join v4\n  v11 = i32.wrap_i64 v10\n  v12 = i64.const 16384\n  v13 = i32.load v12\n  v14 = i32.add v13 v8\n  v15 = i32.add v14 v11\n  i32.store v12 v15\n  return v15\n  }\n}\nfunc (i64, i64) -> (i64) {\nblock 0 (v0: i64, v1: i64) {\n  v2 = i32.wrap_i64 v1\n  v3 = i64.const 20480\n  v4 = i64.const BLOBLEN\n  v5 = call.cap 11 0 (i64, i64) -> (i64) v2 (v3, v4)\n  v6 = i32.const 7\n  v7 = call.cap 11 1 (i64, i32, i32) -> (i32) v2 (v5, v6, v6)\n  v8 = call.cap 11 2 (i64) -> (i64) v2 (v5)\n  v9 = i64.extend_i32_u v7\n  return v9\n  }\n}\n";

/// Drive a `watermark`-auto-compacting `JitSession` for a **multi-threaded** guest: each prompt
/// spawns a worker that concurrently `Jit.compile`s (so the session's `Mutex<Host>` serialization is
/// exercised), the prompt joins it (quiescent end), and compaction runs between prompts. Returns
/// `(per-prompt results, final window[..8], final occupancy, compactions)`.
#[cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]
fn run_threaded_session(watermark: usize, n: usize) -> (Vec<i64>, Vec<u8>, usize, usize) {
    let blob = unit_blob(10);
    let base_src = REPL_THREADED_SHELL.replace("BLOBLEN", &blob.len().to_string());
    let base = parse_module(&base_src).expect("parse threaded shell");
    verify_module(&base).expect("verify threaded shell");

    let mut host = Host::new();
    let jit_h = grant_jit(&mut host, &base, 0);
    let domain = host.resolve_jit_domain(jit_h).expect("domain");
    let mut session = JitSession::new(&base, 0, DEFAULT_RESERVED_LOG2, 0, domain, watermark, host)
        .expect("session");
    session.seed_window(20480, &blob);

    let mut results = Vec::new();
    for i in 0..n {
        let x = (i as i64) + 2;
        let out = session.run_prompt(&[jit_h as i64, x]).expect("prompt");
        match out {
            JitOutcome::Returned(s) if s.len() == 1 => results.push(s[0]),
            other => panic!("threaded prompt returned {other:?}"),
        }
    }
    (
        results,
        session.window()[..8].to_vec(),
        session.occupancy(),
        session.compactions(),
    )
}

/// **Compaction works for a multi-threaded guest — byte-accurate watermark.** A 12-prompt session
/// whose every prompt spawns a worker that concurrently `Jit.compile`s produces identical per-prompt
/// results and window state whether auto-compaction is off (`watermark=0`) or on (a byte watermark
/// of ~2 prompts), and with it on the session compacts and bounds its **byte** occupancy. This pins
/// both the threaded-compile serialization through `JitSession`'s `Mutex<Host>` and that compaction
/// (a quiescent, between-prompts rebuild re-baking the locked thunk) is transparent across it.
#[test]
#[cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]
fn threaded_session_compacts_transparently() {
    let n = 12;
    // Probe one prompt's code-byte cost (main + worker each compile a unit), so the watermark is
    // robust to per-platform code sizes.
    let (_, _, prompt_bytes, _) = run_threaded_session(0, 1);
    assert!(
        prompt_bytes > 0,
        "a prompt's compiled units must report nonzero code bytes"
    );
    let watermark = prompt_bytes * 2;

    let (r_off, w_off, occ_off, c_off) = run_threaded_session(0, n);
    let (r_on, w_on, occ_on, c_on) = run_threaded_session(watermark, n);

    assert_eq!(
        r_off, r_on,
        "per-prompt results must match with/without compaction"
    );
    assert_eq!(w_off, w_on, "persistent window must match");
    // Each prompt adds main (x*x+10, x=2..n+1) + worker (7*7+10 = 59).
    let expected: i64 = (0..n as i64).map(|i| (i + 2) * (i + 2) + 10 + 59).sum();
    assert_eq!(*r_on.last().unwrap(), expected);

    assert_eq!(c_off, 0, "watermark 0 disables auto-compaction");
    assert!(
        c_on > 0,
        "the byte watermark must trip auto-compaction in the threaded session"
    );
    assert!(
        occ_off > watermark,
        "no-compaction byte occupancy grows past the watermark, got {occ_off}"
    );
    assert!(
        occ_on <= watermark + prompt_bytes && occ_on < occ_off,
        "auto-compaction bounds the threaded session's byte occupancy: {occ_on} (off {occ_off}, wm {watermark})"
    );
}
