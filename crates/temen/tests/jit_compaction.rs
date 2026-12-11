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
use temen_ir::{handles, Module, DEFAULT_RESERVED_LOG2};
use temen_jit::{JitOutcome, TrapKind};
use temen_kernel::ContextExit;
use temen_runtime::{
    compile_bytecode, compile_cranelift, DomainSession, GrantKind, InitialGrant, JitGrantConfig,
    RunConfig, RunMode,
};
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
const REPL_INVOKE_SHELL: &str = "memory 16\nfunc (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i64.const 20480\n  v3 = i64.const BLOBLEN\n  v4 = call.cap 9 0 (i64, i64) -> (i64) v0 (v2, v3)\n  v5 = call.cap 9 1 (i64, i32, i32) -> (i32) v0 (v4, v1, v1)\n  v6 = call.cap 9 2 (i64) -> (i64) v0 (v4)\n  v7 = i64.const 16384\n  v8 = i32.load v7\n  v9 = i32.add v8 v5\n  i32.store v7 v9\n  return v9\n  }\n}\n";

/// Drive a `watermark`-compacting `DomainSession` for `n` prompts; the blob is seeded at window
/// offset 20480 once and reused every prompt. Returns `(per-prompt results, final window[16384..16400],
/// final code-byte occupancy, compactions run)`.
fn run_session(
    shell: &str,
    use_cranelift: bool,
    watermark: usize,
    n: usize,
) -> (Vec<i64>, Vec<u8>, usize, usize) {
    let blob = unit_blob(10); // x*x + 10
    let base_src = shell.replace("BLOBLEN", &blob.len().to_string());
    let base = parse_module(&base_src).expect("parse shell");
    verify_module(&base).expect("verify shell");

    let eng = if use_cranelift {
        compile_cranelift(&base).expect("compile cranelift")
    } else {
        compile_bytecode(&base).expect("compile bytecode")
    };
    let cfg = RunConfig {
        mode: RunMode::Parallel,
        initial_grants: vec![InitialGrant {
            name: "jit".into(),
            kind: GrantKind::Jit(JitGrantConfig::new(0)),
        }],
        ..RunConfig::default()
    };
    let jit_h = i64::from(handles::pack(0, 1));
    let mut session = DomainSession::new(eng, cfg).expect("session");
    session.seed_window(20480, &blob);

    let mut results = Vec::new();
    let mut compactions = 0usize;
    for i in 0..n {
        let x = (i as i64) + 2;
        let out = session.call_func(0, &[jit_h, x]);
        match out.exit {
            ContextExit::Returned(s) if s.len() == 1 => results.push(s[0]),
            other => panic!("prompt returned {other:?}"),
        }
        if watermark > 0 && session.jit_code_bytes() >= watermark {
            let reclaimed = session.compact_jit();
            assert!(
                reclaimed > 0,
                "watermark tripped with dead units to reclaim"
            );
            compactions += 1;
        }
    }
    (
        results,
        session.read_window(16384, 16),
        session.jit_code_bytes(),
        compactions,
    )
}

/// **Compaction keeps a long REPL's retained JIT code bounded, transparently — on a byte-accurate
/// watermark.** A 30-prompt session that JITs + invokes + releases a fresh unit every prompt
/// produces identical per-prompt results and window state whether compaction is off (`watermark = 0`)
/// or on (a byte watermark of ~4 units), across both Bytecode and Cranelift.
#[test]
fn jit_session_auto_compacts_transparently() {
    let n = 30;
    let mut backends = vec![("Bytecode", false)];
    if temen_jit::fiber_supported() {
        backends.push(("Cranelift", true));
    }
    for (name, use_cranelift) in backends {
        let (_, _, unit_bytes, _) = run_session(REPL_INVOKE_SHELL, use_cranelift, 0, 1);
        assert!(
            unit_bytes > 0,
            "{name}: a compiled unit must report nonzero code bytes"
        );
        let watermark = unit_bytes * 4;

        let (r_off, w_off, occ_off, c_off) = run_session(REPL_INVOKE_SHELL, use_cranelift, 0, n);
        let (r_on, w_on, occ_on, c_on) =
            run_session(REPL_INVOKE_SHELL, use_cranelift, watermark, n);

        assert_eq!(r_off, r_on, "{name}: per-prompt results must be identical");
        assert_eq!(w_off, w_on, "{name}: persistent window must be identical");
        let expected: i64 = (0..n as i64).map(|i| (i + 2) * (i + 2) + 10).sum();
        assert_eq!(*r_on.last().unwrap(), expected, "{name}");

        assert_eq!(c_off, 0, "{name}: watermark 0 disables compaction");
        assert!(c_on > 0, "{name}: the byte watermark must trip compaction");
        assert!(
            occ_off > watermark,
            "{name}: without compaction occupancy grows past watermark: {occ_off}"
        );
        assert!(
            occ_on <= watermark + unit_bytes && occ_on < occ_off,
            "{name}: compaction bounds byte occupancy: {occ_on} (off {occ_off}, wm {watermark})"
        );
    }
}

/// A **multi-threaded** REPL shell: `(jit, x) -> (i32)` spawns a worker that compiles+invokes+
/// releases `(7,7)=59` while main compiles+invokes+releases `(x,x)=x*x+10`, joins (so the prompt is
/// quiescent at its end), and accumulates `main+worker` into window[16384].
const REPL_THREADED_SHELL: &str = "memory 16\nfunc (i32, i32) -> (i32) {\nblock 0 (v0: i32, v1: i32) {\n  v2 = i64.extend_i32_u v0\n  v3 = i64.const 2048\n  v4 = thread.spawn 1 v3 v2\n  v5 = i64.const 20480\n  v6 = i64.const BLOBLEN\n  v7 = call.cap 9 0 (i64, i64) -> (i64) v0 (v5, v6)\n  v8 = call.cap 9 1 (i64, i32, i32) -> (i32) v0 (v7, v1, v1)\n  v9 = call.cap 9 2 (i64) -> (i64) v0 (v7)\n  v10_st, v10 = thread.join v4\n  v11 = i32.wrap_i64 v10\n  v12 = i64.const 16384\n  v13 = i32.load v12\n  v14 = i32.add v13 v8\n  v15 = i32.add v14 v11\n  i32.store v12 v15\n  return v15\n  }\n}\nfunc (i64, i64) -> (i64) {\nblock 0 (v0: i64, v1: i64) {\n  v2 = i32.wrap_i64 v1\n  v3 = i64.const 20480\n  v4 = i64.const BLOBLEN\n  v5 = call.cap 9 0 (i64, i64) -> (i64) v2 (v3, v4)\n  v6 = i32.const 7\n  v7 = call.cap 9 1 (i64, i32, i32) -> (i32) v2 (v5, v6, v6)\n  v8 = call.cap 9 2 (i64) -> (i64) v2 (v5)\n  v9 = i64.extend_i32_u v7\n  return v9\n  }\n}\n";

/// **Compaction works for a multi-threaded guest — byte-accurate watermark.**
#[test]
fn threaded_session_compacts_transparently() {
    let n = 12;
    let mut backends = vec![("Bytecode", false)];
    if temen_jit::fiber_supported() {
        backends.push(("Cranelift", true));
    }
    for (name, use_cranelift) in backends {
        let (_, _, prompt_bytes, _) = run_session(REPL_THREADED_SHELL, use_cranelift, 0, 1);
        assert!(
            prompt_bytes > 0,
            "{name}: a prompt's compiled units must report nonzero code bytes"
        );
        let watermark = prompt_bytes * 2;

        let (r_off, w_off, occ_off, c_off) = run_session(REPL_THREADED_SHELL, use_cranelift, 0, n);
        let (r_on, w_on, occ_on, c_on) =
            run_session(REPL_THREADED_SHELL, use_cranelift, watermark, n);

        assert_eq!(
            r_off, r_on,
            "{name}: per-prompt results must match with/without compaction"
        );
        assert_eq!(w_off, w_on, "{name}: persistent window must match");
        let expected: i64 = (0..n as i64).map(|i| (i + 2) * (i + 2) + 10 + 59).sum();
        assert_eq!(*r_on.last().unwrap(), expected, "{name}");

        assert_eq!(c_off, 0, "{name}: watermark 0 disables compaction");
        assert!(
            c_on > 0,
            "{name}: the byte watermark must trip compaction in the threaded session"
        );
        assert!(
            occ_off > watermark,
            "{name}: no-compaction byte occupancy grows past watermark, got {occ_off}"
        );
        assert!(
            occ_on <= watermark + prompt_bytes && occ_on < occ_off,
            "{name}: compaction bounds threaded session occupancy: {occ_on} (off {occ_off}, wm {watermark})"
        );
    }
}

/// Guest-driven `Jit.compact` (op 8, `#3325`): keeps one permanent installed unit live (`v3`)
/// while looping 20 times through compile -> install -> call.dyn -> uninstall -> release -> compact
/// under a tight `max_units = 4` / `max_blob_bytes = 4 * BLOBLEN` quota.
///
/// Returns `sum_of_live_and_temp_results + total_reclaimed * 1_000_000`.
const GUEST_COMPACT_SHELL: &str = "memory 16
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 20480
  v2 = i64.const BLOBLEN
  v3 = call.cap 9 0 (i64, i64) -> (i64) v0 (v1, v2)
  v4 = call.cap 9 3 (i64) -> (i64) v0 (v3)
  v5 = i32.wrap_i64 v4
  v6 = call.cap 9 2 (i64) -> (i64) v0 (v3)
  v7 = i32.const 0
  v8 = i64.const 0
  v9 = i64.const 0
  br 1 (v0, v5, v7, v8, v9)
}
block 1 (v10: i32, v11: i32, v12: i32, v13: i64, v14: i64) {
  v15 = i32.const 20
  v16 = i32.ge_u v12 v15
  br_if v16 3 (v13, v14) 2 (v10, v11, v12, v13, v14)
}
block 2 (v20: i32, v21: i32, v22: i32, v23: i64, v24: i64) {
  v25 = i64.const 20480
  v26 = i64.const BLOBLEN
  v27 = call.cap 9 0 (i64, i64) -> (i64) v20 (v25, v26)
  v28 = call.cap 9 3 (i64) -> (i64) v20 (v27)
  v29 = i32.wrap_i64 v28
  v30 = call.dyn (i32, i32) -> (i32) v29 (v22, v22)
  v31 = call.cap 9 4 (i64) -> (i64) v20 (v28)
  v32 = call.cap 9 2 (i64) -> (i64) v20 (v27)
  v33 = call.cap 9 8 () -> (i64) v20 ()
  v34 = call.dyn (i32, i32) -> (i32) v21 (v22, v22)
  v35 = i32.add v30 v34
  v36 = i64.extend_i32_s v35
  v37 = i64.add v23 v36
  v38 = i64.add v24 v33
  v39 = i32.const 1
  v40 = i32.add v22 v39
  br 1 (v20, v21, v40, v37, v38)
}
block 3 (v50: i64, v51: i64) {
  v52 = i64.const 1000000
  v53 = i64.mul v51 v52
  v54 = i64.add v53 v50
  return v54
}
}
";

#[test]
fn guest_driven_jit_compact_reclaims_dead_units_and_refunds_quota() {
    let blob = unit_blob(10); // x*x + 10
    let base_src = GUEST_COMPACT_SHELL.replace("BLOBLEN", &blob.len().to_string());
    let base = parse_module(&base_src).expect("parse guest compact shell");
    verify_module(&base).expect("verify guest compact shell");

    let mut backends = vec![("Bytecode", false)];
    if temen_jit::fiber_supported() {
        backends.push(("Cranelift", true));
    }

    // Expected: 20 iterations, each adds 2 * (i*i + 10) and reclaims 1 unit.
    let expected_sum: i64 = (0..20i64).map(|i| 2 * (i * i + 10)).sum();
    let expected = 20 * 1_000_000 + expected_sum;

    for (name, use_cranelift) in backends {
        let eng = if use_cranelift {
            compile_cranelift(&base).expect("compile cranelift")
        } else {
            compile_bytecode(&base).expect("compile bytecode")
        };
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            initial_grants: vec![InitialGrant {
                name: "jit".into(),
                // Tight quota: 4 units / 4 blobs — 20 iterations MUST fail without quota refund.
                kind: GrantKind::Jit(JitGrantConfig::new(4).with_quota(4, (blob.len() as u64) * 4)),
            }],
            ..RunConfig::default()
        };
        let jit_h = i64::from(handles::pack(0, 1));
        let mut session = DomainSession::new(eng, cfg).expect("session");
        session.seed_window(20480, &blob);

        let out = session.call_func(0, &[jit_h]);
        match out.exit {
            ContextExit::Returned(s) if s.len() == 1 => {
                assert_eq!(
                    s[0], expected,
                    "{name}: guest-driven Jit.compact must reclaim all 20 temp units and keep live slot intact"
                );
            }
            other => panic!("{name}: unexpected exit {other:?}"),
        }

        // Only the 1 permanent installed unit should remain live in code memory.
        let one_unit_bytes = {
            let (_, _, b, _) = run_session(REPL_INVOKE_SHELL, use_cranelift, 0, 1);
            b
        };
        let final_bytes = session.jit_code_bytes();
        assert_eq!(
            final_bytes, one_unit_bytes,
            "{name}: only the 1 permanent unit should remain resident after guest compaction"
        );
    }
}

/// Hostile dynamic unit `(jit_h: i32, own_slot: i64) -> (i64)`: uninstalls its own dispatch slot
/// and invokes `Jit.compact` (op 8) while its own frame is still live on the call stack, then
/// returns `reclaimed * 1000 + 42`.
const SELF_COMPACT_UNIT: &str = "memory 16
func (i32, i64) -> (i64) {
block 0 (v0: i32, v1: i64) {
  v2 = call.cap 9 4 (i64) -> (i64) v0 (v1)
  v3 = call.cap 9 8 () -> (i64) v0 ()
  v4 = i64.const 1000
  v5 = i64.mul v3 v4
  v6 = i64.const 42
  v7 = i64.add v5 v6
  return v7
}
}
";

/// Hostile driver: installs `SELF_COMPACT_UNIT`, releases its handle, enters it via `call.dyn`
/// (which tries to self-uninstall and self-compact), then compacts again after it returns.
/// Returns `inside_ret * 100 + after_reclaimed`.
const SELF_COMPACT_HOST: &str = "memory 16
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 20480
  v2 = i64.const BLOBLEN
  v3 = call.cap 9 0 (i64, i64) -> (i64) v0 (v1, v2)
  v4 = call.cap 9 3 (i64) -> (i64) v0 (v3)
  v5 = i32.wrap_i64 v4
  v6 = call.cap 9 2 (i64) -> (i64) v0 (v3)
  v7 = call.dyn (i32, i64) -> (i64) v5 (v0, v4)
  v8 = call.cap 9 8 () -> (i64) v0 ()
  v9 = i64.const 100
  v10 = i64.mul v7 v9
  v11 = i64.add v10 v8
  return v11
}
}
";

/// Security invariant (`#3325`): an untrusted guest calling `Jit.uninstall(self); Jit.compact()`
/// from *inside* a running dynamic JIT unit must never unmap its own executable code out from
/// under its live return address. On Cranelift, conservative stack pinning keeps the unit resident
/// until it returns (`inside_reclaimed == 0`, `after_reclaimed == 1`); on Bytecode, the active
/// frame holds its own `Arc<Code>` so execution returns cleanly either way. Both engines return
/// cleanly with zero code bytes left after the post-return compact.
#[test]
fn guest_jit_compact_pins_unit_currently_on_call_stack() {
    let unit_m = parse_module(SELF_COMPACT_UNIT).expect("parse self compact unit");
    verify_module(&unit_m).expect("verify self compact unit");
    let blob = encode_module(&unit_m);

    let base_src = SELF_COMPACT_HOST.replace("BLOBLEN", &blob.len().to_string());
    let base = parse_module(&base_src).expect("parse self compact host");
    verify_module(&base).expect("verify self compact host");

    let mut backends = vec![("Bytecode", false)];
    if temen_jit::fiber_supported() {
        backends.push(("Cranelift", true));
    }

    for (name, use_cranelift) in backends {
        let eng = if use_cranelift {
            compile_cranelift(&base).expect("compile cranelift")
        } else {
            compile_bytecode(&base).expect("compile bytecode")
        };
        let cfg = RunConfig {
            mode: RunMode::Parallel,
            initial_grants: vec![InitialGrant {
                name: "jit".into(),
                kind: GrantKind::Jit(JitGrantConfig::new(4)),
            }],
            ..RunConfig::default()
        };
        let jit_h = i64::from(handles::pack(0, 1));
        let mut session = DomainSession::new(eng, cfg).expect("session");
        session.seed_window(20480, &blob);

        let out = session.call_func(0, &[jit_h]);
        match out.exit {
            ContextExit::Returned(s) if s.len() == 1 => {
                let inside_ret = s[0] / 100;
                let after_reclaimed = s[0] % 100;
                let inside_reclaimed = inside_ret / 1000;
                let payload = inside_ret % 1000;
                assert_eq!(payload, 42, "{name}: dynamic unit must return 42 cleanly");
                if use_cranelift {
                    assert_eq!(
                        inside_reclaimed, 0,
                        "{name}: Cranelift must pin the executing unit while on stack"
                    );
                    assert_eq!(
                        after_reclaimed, 1,
                        "{name}: Cranelift must reclaim the unit once its frame returns"
                    );
                } else {
                    assert_eq!(
                        inside_reclaimed + after_reclaimed,
                        1,
                        "{name}: total reclaimed units across both compacts must be 1"
                    );
                }
            }
            other => panic!("{name}: unexpected exit {other:?}"),
        }
        assert_eq!(
            session.jit_code_bytes(),
            0,
            "{name}: zero code bytes must remain after post-return compact"
        );
    }
}
