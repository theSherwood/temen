//! The snapshot codec end-to-end: freeze → **serialize** → restore → thaw ≡ uninterrupted run,
//! through the real §12 artifact (not a kept-in-memory window), plus the two §12.6 invariants
//! (canonical re-serialize; identity-gated refusal) and the non-durable freeze refusal.

use temen_durable::{
    arm_freeze_after, begin_thaw, init_durable_window, transform_module,
    transform_module_assume_confined, write_state, STATE_UNWINDING,
};
use temen_interp::put_results;
use temen_interp::{
    run_capture_reserved_with_host, Attestation, FrozenDetached, Host, HostProcGrant, ProcHandler,
    Reply, Value,
};
use temen_ir::{Memory, Module};
mod support;
use temen_snapshot::{freeze, restore, FreezeError, RestoreError};

/// The arena every durable test module declares: the pre-#1503 fixed placement `[guard+64, 1<<16)`.
const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 18;
const WINDOW: usize = 1 << SIZE_LOG2;

// Calls Clock.now and *uses* the result after the call, so a thaw that re-issued the call
// (clock now 0) instead of reloading the saved 42 would be observable (100 vs 142).
const SRC: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v3 = i64.const 100
  v4 = i64.add v2 v3
  return v4
  }
}
"#;

// A serving module: one impl export (`counter`), whose `bump` op is function 1, `(i64) -> (i64)`.
// Serve state names its handlers (#3034): a dispatch is to an op it serves, with that op's arguments.
const SRC_SERVER: &str = r#"
type 0 func (i64) -> (i64)
type 1 interface { bump: 0 }
export 0 interface "counter" 1 { bump: 1 }

func () -> (i64) {
block 0 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  return vn
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vone = i64.const 1
  vr = i64.add vx vone
  return vr
  }
}
"#;

// A *different* instrumented module (adds 200), for the identity-gate test.
const SRC_OTHER: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v3 = i64.const 200
  v4 = i64.add v2 v3
  return v4
  }
}
"#;

// A fiber'd module (slice 3.1.5): root resumes a fiber that suspends once, then resumes it again;
// the fiber returns 7 + 100. Freezing between the two resumes parks the fiber, so the artifact
// must carry the fiber's continuation (window shadow region) + its residue (Section 2).
const SRC_FIBER: &str = r#"
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 0
  v4, v5 = cont.resume v2 v3
  v6 = i64.const 7
  v7, v8 = cont.resume v2 v6
  return v8
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 42
  v3 = suspend v2
  v4 = i64.const 100
  v5 = i64.add v3 v4
  return v5
  }
}
"#;

// A detached-shaped domain (#1289 R1): it polls `Clock.now` (the freeze point; the saved 42 must
// reload, not re-issue to 0), then reads `self.attest` and returns `clock + packed_attestation`. A
// thaw whose restore defaulted the attestation would report a different packed value here, so the
// return value proves the artifact carried the domain's exposure across the codec.
const SRC_ATTEST: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  va = self.attest
  v3 = i64.extend_i32_u va
  v4 = i64.add v2 v3
  return v4
  }
}
"#;

fn instrument(src: &str) -> Module {
    let mut m = temen_text::parse_module(src).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");
    inst
}

/// What a registrar was asked for: `(name, captured state)` per call.
type CapLog = std::sync::Arc<std::sync::Mutex<Vec<(String, Vec<u8>)>>>;

#[test]
fn freeze_serialize_restore_thaw_through_the_codec() {
    let inst = instrument(SRC);

    // Baseline: uninterrupted run, clock at 42.
    let mut host = Host::new();
    host.clock_ns = 42;
    let clk = host.grant_clock();
    let mut fuel = 100_000u64;
    let (baseline, _) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &init_durable_window(WINDOW, TEST_ARENA),
        SIZE_LOG2,
        &mut host,
    );
    assert_eq!(
        baseline,
        Ok(vec![Value::I64(142)]),
        "uninterrupted: 42 + 100"
    );

    // Freeze run: UNWINDING → the poll unwinds out, leaving shadow state in the window.
    let mut fhost = Host::new();
    fhost.clock_ns = 42;
    let clk = fhost.grant_clock();
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fuel = 100_000u64;
    let (frozen, snapshot) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &win,
        SIZE_LOG2,
        &mut fhost,
    );
    assert_eq!(
        frozen,
        Ok(vec![Value::I64(0)]),
        "freeze returns a placeholder"
    );

    // Serialize the real artifact.
    let artifact = freeze(&inst, &snapshot, &fhost).expect("freeze");

    // Restore into a FRESH host (clock now 0 — D-scope: resources aren't in the artifact).
    let mut thost = Host::new();
    let window = restore(&artifact, &inst, &mut thost).expect("restore");

    // §12.6 invariant 1 — canonical: re-serializing the freshly-restored domain at the same
    // safepoint reproduces the artifact byte-for-byte.
    assert_eq!(
        freeze(&inst, &window, &thost).expect("re-freeze"),
        artifact,
        "re-serialize of a restored domain is byte-identical"
    );

    // Thaw: flip to REWINDING and re-enter; the stack rebuilds from the restored window. The
    // guest receives the clock as a handle argument; restore reinstated it at its original
    // slot/generation, so the same handle value still resolves.
    let mut win = window;
    begin_thaw(&mut win, TEST_ARENA, 0);
    let caps = thost.capture_durable_handles().expect("durable");
    let clk = caps[0].handle();
    let mut fuel = 100_000u64;
    let (thawed, _) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &win,
        SIZE_LOG2,
        &mut thost,
    );
    assert_eq!(thawed, baseline, "thawed run equals the uninterrupted run");
    assert_eq!(
        thawed,
        Ok(vec![Value::I64(142)]),
        "saved cap result (42) reloaded, not re-issued (which would give 100)"
    );
}

/// #1289 R1 / R3 (slice 3): a **detached-shaped** domain (its own window, `window_exposed = false`)
/// that an ancestor may freeze (`freeze_exposed = true`) freezes as its own **root-shaped artifact**
/// (the one codec form) and thaws through the real §12 artifact with its exposure intact. The domain
/// reads `self.attest` after the freeze point; the thawed run reports the **restored** packed
/// attestation (v20 Section 6, slice 2) rather than the boundary default — proving the artifact is
/// self-describing about a detached child's placement/exposure end-to-end (not just at `restore`).
#[test]
fn a_detached_shaped_domains_attestation_survives_freeze_serialize_thaw() {
    let inst = instrument(SRC_ATTEST);
    // Detached + ancestor-freezable: window not exposed, freeze exposed, tier 1.
    let attest = Attestation {
        tier: 1,
        window_exposed: false,
        freeze_exposed: true,
    };
    let packed = 1i64 | (1 << 9); // tier | (window_exposed<<8) | (freeze_exposed<<9) = 513

    // Baseline: uninterrupted run, clock at 42 → 42 + packed.
    let mut host = Host::new();
    host.clock_ns = 42;
    host.set_attestation(attest);
    let clk = host.grant_clock();
    let mut fuel = 100_000u64;
    let (baseline, _) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &init_durable_window(WINDOW, TEST_ARENA),
        SIZE_LOG2,
        &mut host,
    );
    assert_eq!(
        baseline,
        Ok(vec![Value::I64(42 + packed)]),
        "uninterrupted: clock 42 + packed detached attestation"
    );

    // Freeze at the Clock.now poll (UNWINDING from the start), then serialize the real artifact.
    let mut fhost = Host::new();
    fhost.clock_ns = 42;
    fhost.set_attestation(attest);
    let clk = fhost.grant_clock();
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fuel = 100_000u64;
    let (frozen, snapshot) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &win,
        SIZE_LOG2,
        &mut fhost,
    );
    assert_eq!(
        frozen,
        Ok(vec![Value::I64(0)]),
        "freeze returns a placeholder"
    );
    let artifact = freeze(&inst, &snapshot, &fhost).expect("freeze");

    // Restore into a FRESH host that was NOT told the domain is detached — the artifact must carry it.
    let mut thost = Host::new();
    assert_eq!(
        thost.attestation(),
        Attestation::default(),
        "the restore host starts at the root default (not detached)"
    );
    let window = restore(&artifact, &inst, &mut thost).expect("restore");
    assert_eq!(
        thost.attestation(),
        attest,
        "restore re-stamped the detached attestation from the artifact"
    );

    // Thaw + run: the domain re-reads self.attest and must report the restored (detached) exposure.
    let mut win = window;
    begin_thaw(&mut win, TEST_ARENA, 0);
    let caps = thost.capture_durable_handles().expect("durable");
    let clk = caps[0].handle();
    let mut fuel = 100_000u64;
    let (thawed, _) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &win,
        SIZE_LOG2,
        &mut thost,
    );
    assert_eq!(
        thawed, baseline,
        "thawed run == uninterrupted: saved clock (42) reloaded AND detached attestation restored"
    );
}

#[test]
fn fiber_freeze_serialize_restore_thaw_through_the_codec() {
    let inst = instrument(SRC_FIBER);

    // Baseline: uninterrupted run → 107.
    let mut host = Host::new();
    let mut fuel = 100_000u64;
    let (baseline, _) = run_capture_reserved_with_host(
        &inst,
        0,
        &[],
        &mut fuel,
        &init_durable_window(WINDOW, TEST_ARENA),
        SIZE_LOG2,
        &mut host,
    );
    assert_eq!(
        baseline,
        Ok(vec![Value::I64(107)]),
        "uninterrupted: 7 + 100"
    );

    // Freeze run: UNWINDING from the start unwinds the root at resume #1 (fiber parked), then the
    // freeze driver flattens the parked fiber into its shadow region and exports its residue.
    let mut fhost = Host::new();
    fhost.set_durable(true);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fuel = 100_000u64;
    let (frozen, snapshot) =
        run_capture_reserved_with_host(&inst, 0, &[], &mut fuel, &win, SIZE_LOG2, &mut fhost);
    assert!(frozen.is_ok(), "freeze returns a placeholder: {frozen:?}");
    assert_eq!(fhost.frozen_fibers().len(), 1, "one fiber flattened");

    // Serialize the real artifact (now carrying Section 2 — the fiber residue).
    let artifact = freeze(&inst, &snapshot, &fhost).expect("freeze");

    // Restore into a FRESH host: re-grants handles (none here) and re-seeds the frozen fibers.
    let mut thost = Host::new();
    thost.set_durable(true);
    let window = restore(&artifact, &inst, &mut thost).expect("restore");
    assert_eq!(
        thost.frozen_fibers().len(),
        1,
        "restore re-seeded the frozen fiber"
    );

    // §12.6 invariant 1 — canonical: re-serializing the restored domain at the same safepoint
    // reproduces the artifact byte-for-byte (Section 2 included).
    assert_eq!(
        freeze(&inst, &window, &thost).expect("re-freeze"),
        artifact,
        "re-serialize of a restored fiber'd domain is byte-identical"
    );

    // Thaw: flip to REWINDING and re-enter. The root rewinds and re-issues cont.resume; the
    // re-seeded fiber re-enters its entry, rewinds, re-parks; forward execution then completes.
    let mut win = window;
    begin_thaw(&mut win, TEST_ARENA, 0);
    let mut fuel = 100_000u64;
    let (thawed, _) =
        run_capture_reserved_with_host(&inst, 0, &[], &mut fuel, &win, SIZE_LOG2, &mut thost);
    assert_eq!(
        thawed, baseline,
        "thawed fiber'd run equals the uninterrupted run"
    );
}

#[test]
fn restore_refuses_a_mismatched_module() {
    // Freeze under SRC, then try to restore against a different instrumented module.
    let inst = instrument(SRC);
    let mut host = Host::new();
    host.grant_clock();
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let artifact = freeze(&inst, &win, &host).expect("freeze");

    let other = instrument(SRC_OTHER);
    let mut thost = Host::new();
    let err = restore(&artifact, &other, &mut thost).expect_err("digest mismatch must refuse");
    assert_eq!(err, RestoreError::ModuleMismatch, "R5 identity gate");
}

/// #1289 R1 / O14 (v20): a **non-default** `Attestation` rides the artifact (Section 6) and the
/// restore host is re-stamped with it, instead of the boundary defaulting the domain's
/// placement/exposure. The case that matters for R1 is an ancestor-freezable detached-shaped child
/// (`freeze_exposed = true`, `window_exposed = false`) — non-default, so it must survive the cut.
#[test]
fn a_non_default_attestation_round_trips_through_the_codec() {
    let inst = instrument(SRC);
    let mut host = Host::new();
    host.grant_clock(); // slot 0 — SRC calls Clock.now
    let attest = Attestation {
        tier: 1,
        window_exposed: false,
        freeze_exposed: true,
    };
    host.set_attestation(attest);
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let artifact = freeze(&inst, &win, &host).expect("freeze");

    // A fresh restore host defaults to the root attestation; restore must overwrite it from the artifact.
    let mut thost = Host::new();
    assert_eq!(
        thost.attestation(),
        Attestation::default(),
        "a fresh host starts at the root default"
    );
    restore(&artifact, &inst, &mut thost).expect("restore");
    assert_eq!(
        thost.attestation(),
        attest,
        "the artifact carried the domain's attestation across the freeze→thaw boundary"
    );
}

/// A **default** (root) attestation elides Section 6 — the artifact is byte-identical regardless of
/// how the default was reached, and an absent section leaves the restore host as the embedder
/// configured it (the canonical/minimal-artifact discipline the rest of the codec follows).
#[test]
fn a_default_attestation_elides_the_attest_section() {
    let inst = instrument(SRC);
    let mut host = Host::new();
    host.grant_clock();
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let artifact_default = freeze(&inst, &win, &host).expect("freeze default");

    let mut host2 = Host::new();
    host2.grant_clock();
    host2.set_attestation(Attestation::default());
    let artifact_set = freeze(&inst, &win, &host2).expect("freeze default-set");
    assert_eq!(
        artifact_default, artifact_set,
        "a default attestation elides the section regardless of how it was set"
    );

    // An absent section leaves whatever the embedder pre-stamped on the restore host (v19 behavior).
    let mut thost = Host::new();
    let preset = Attestation {
        tier: 3,
        window_exposed: false,
        freeze_exposed: false,
    };
    thost.set_attestation(preset);
    restore(&artifact_default, &inst, &mut thost).expect("restore");
    assert_eq!(
        thost.attestation(),
        preset,
        "an absent attest section leaves the host as the embedder configured it"
    );
}

#[test]
fn freeze_refuses_a_non_durable_handle() {
    let inst = instrument(SRC);
    let mut host = Host::new();
    host.grant_clock();
    host.grant_blocking(std::time::Duration::ZERO, None); // non-durable (out-of-line state)
    let win = init_durable_window(WINDOW, TEST_ARENA);
    match freeze(&inst, &win, &host) {
        Err(FreezeError::NonDurableHandle(h)) => assert_eq!(h.slot, 1),
        other => panic!("expected NonDurableHandle refusal, got {other:?}"),
    }
}

/// §12.5 handle hardening: draining the non-durable handle turns the refusal above into a successful
/// serialize. `Host::drain_non_durable` closes the out-of-line `Blocking` (the guest relinquishes
/// that authority), leaving only the re-grantable `Clock`, so the domain becomes snapshottable.
#[test]
fn freeze_succeeds_after_draining_a_non_durable_handle() {
    let inst = instrument(SRC);
    let mut host = Host::new();
    host.grant_clock();
    host.grant_blocking(std::time::Duration::ZERO, None); // non-durable — blocks the freeze until drained
    let win = init_durable_window(WINDOW, TEST_ARENA);
    assert!(
        matches!(
            freeze(&inst, &win, &host),
            Err(FreezeError::NonDurableHandle(_))
        ),
        "the live blocking handle refuses the freeze"
    );

    let drained = host.drain_non_durable();
    assert_eq!(drained.len(), 1, "the blocking handle was drained");
    freeze(&inst, &win, &host).expect("a drained domain serializes");
}

// Multi-vCPU (slice 3.2.1): the root spawns a child over the shared window; both read the (advancing)
// clock once, then the root joins and sums. Frozen mid-run, the artifact must carry each vCPU's
// continuation (its own window shadow region) + the control-section residue (spawned vCPUs + the
// root's extent). The handle stash uses linear memory, so transform on the confined path.
const SRC_MULTIVCPU: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 65536
  i32.store v1 v0
  v2 = i64.const 0
  v3 = i64.const 0
  v4 = thread.spawn 1 v2 v3
  v5 = i32.const 0
  v6 = call.cap 2 0 (i32) -> (i64) v0 (v5)
  v7_st, v7 = thread.join v4
  v8 = i64.add v6 v7
  return v8
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 65536
  v3 = i32.load v2
  v4 = i32.const 0
  v5 = call.cap 2 0 (i32) -> (i64) v3 (v4)
  v6 = i64.const 10
  v7 = i64.add v5 v6
  return v7
  }
}
"#;

#[test]
fn multivcpu_freeze_serialize_restore_thaw_through_the_codec() {
    let mut m = temen_text::parse_module(SRC_MULTIVCPU).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = temen_durable::transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    // Baseline: clock 42 → reads {42, 43}; result = 42 + (43 + 10) = 95 (order-invariant sum).
    let baseline = {
        let mut host = Host::new();
        host.set_durable(true);
        host.clock_ns = 42;
        let clk = host.grant_clock();
        let mut fuel = 100_000u64;
        let (r, _) = run_capture_reserved_with_host(
            &inst,
            0,
            &[Value::I32(clk)],
            &mut fuel,
            &init_durable_window(WINDOW, TEST_ARENA),
            SIZE_LOG2,
            &mut host,
        );
        r.expect("uninterrupted")
    };
    assert_eq!(
        baseline,
        vec![Value::I64(95)],
        "uninterrupted: 42 + (43 + 10)"
    );

    // Freeze run: UNWINDING → both vCPUs unwind into their own regions; capture the window.
    let mut fhost = Host::new();
    fhost.set_durable(true);
    fhost.clock_ns = 42;
    let clk = fhost.grant_clock();
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fuel = 100_000u64;
    let (frozen, snapshot) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &win,
        SIZE_LOG2,
        &mut fhost,
    );
    assert!(frozen.is_ok(), "freeze returns a placeholder: {frozen:?}");
    assert_eq!(fhost.frozen_vcpus().len(), 1, "one spawned vCPU flattened");
    assert_eq!(
        fhost.child_generations(),
        &[1],
        "its slot's counter (#2043)"
    );

    // Serialize the real artifact (carrying the control section's vCPU residue + root extent).
    let artifact = freeze(&inst, &snapshot, &fhost).expect("freeze");

    // Restore into a FRESH host whose clock has advanced (D-scope: resources aren't in the artifact).
    let mut thost = Host::new();
    thost.set_durable(true);
    thost.clock_ns = 1000; // far past the saved reads; a re-issue would be observable
    let window = restore(&artifact, &inst, &mut thost).expect("restore");
    assert_eq!(
        thost.frozen_vcpus().len(),
        1,
        "restore re-seeded the spawned vCPU residue"
    );
    assert_eq!(
        thost.child_generations(),
        &[1],
        "and the child table it names its slot in"
    );

    // §12.6 invariant 1 — canonical: re-serializing the freshly-restored domain reproduces the
    // artifact byte-for-byte (control section, vCPU residue included).
    assert_eq!(
        freeze(&inst, &window, &thost).expect("re-freeze"),
        artifact,
        "re-serialize of a restored multi-vCPU domain is byte-identical"
    );

    // Thaw: REWINDING re-enter. The child is re-spawned and rewinds; the root rewinds, joins, sums.
    // Both clock reads reload (42, 43 → 95), not re-issue (which would use clock 1000+ → ≠ 95).
    let mut win = window;
    begin_thaw(&mut win, TEST_ARENA, 0);
    let clk = thost.capture_durable_handles().expect("durable")[0].handle();
    let mut fuel = 100_000u64;
    let (thawed, _) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &win,
        SIZE_LOG2,
        &mut thost,
    );
    assert_eq!(
        thawed,
        Ok(baseline),
        "thawed multi-vCPU run equals the uninterrupted run"
    );
    assert_eq!(
        thawed,
        Ok(vec![Value::I64(95)]),
        "saved clock reads reloaded, not re-issued"
    );
}

/// #2043 — the restore refuses child records the artifact's child table does not name, as it refuses
/// any non-canonical artifact: a joinable record at a slot the table never issued, two records at one
/// slot, and an unjoinable record anywhere but slot 0. Each case tampers with the residue of a real
/// freeze of [`SRC_MULTIVCPU`] before it is serialized.
#[test]
fn restore_refuses_child_records_the_child_table_does_not_name() {
    let mut m = temen_text::parse_module(SRC_MULTIVCPU).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = temen_durable::transform_module_assume_confined(&m).expect("transform");
    let mut fhost = Host::new();
    fhost.set_durable(true);
    let clk = fhost.grant_clock();
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fuel = 100_000u64;
    let (frozen, snapshot) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &win,
        SIZE_LOG2,
        &mut fhost,
    );
    assert!(frozen.is_ok(), "freeze returns a placeholder: {frozen:?}");
    let vcpu = fhost.frozen_vcpus()[0].clone();
    assert_eq!((vcpu.slot, vcpu.joinable), (0, true), "the child at slot 0");

    // #3034 — each case edits the residue of the real artifact, through the codec's own writers.
    let artifact = freeze(&inst, &snapshot, &fhost).expect("freeze");
    let refused = |what: &str, edit: &dyn Fn(&mut temen_snapshot::ResidueEdit)| {
        let mut r = temen_snapshot::decode_residue(&artifact).expect("decode");
        edit(&mut r);
        let bent = temen_snapshot::encode_residue(&artifact, &r).expect("encode");
        let got = restore(&bent, &inst, &mut Host::new());
        assert!(
            matches!(got, Err(RestoreError::Malformed)),
            "{what}: {:?}",
            got.err()
        );
    };
    refused("a slot the table never issued", &|r| r.children.clear());
    refused("two records at one slot", &|r| {
        let second = temen_interp::FrozenVCpu {
            task: r.vcpus[0].task + 1,
            shadow_sp: r.vcpus[0].shadow_sp - TEST_ARENA.stride,
            ..r.vcpus[0].clone()
        };
        r.vcpus.push(second);
    });
    refused("an unjoinable record at slot 1", &|r| {
        r.children = vec![1, 1];
        r.vcpus[0].slot = 1;
        r.vcpus[0].joinable = false;
    });
}

// Slice 3.2.2 — vCPU + fiber coexistence through the codec. The root spawns a child vCPU and owns a
// fiber (which parks); the artifact's control section must carry BOTH the fiber residue and the
// spawned-vCPU residue (+ root extent), and the thaw must reconstruct both into non-colliding regions.
const SRC_FIBER_AND_VCPU: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 65536
  i32.store v1 v0
  v2 = i64.const 0
  v3 = i64.const 0
  v4 = thread.spawn 1 v2 v3
  v5 = ref.func 2
  v6 = i64.const 4096
  v7 = cont.new v5 v6
  v8 = i64.const 0
  v9, v10 = cont.resume v7 v8
  v13_st, v13 = thread.join v4
  v14 = i64.add v10 v13
  return v14
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 65536
  v3 = i32.load v2
  v4 = i32.const 0
  v5 = call.cap 2 0 (i32) -> (i64) v3 (v4)
  v6 = i64.const 10
  v7 = i64.add v5 v6
  return v7
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 5
  v3 = suspend v2
  v4 = i64.const 1000
  v5 = i64.add v3 v4
  return v5
  }
}
"#;

#[test]
fn vcpu_and_fiber_freeze_serialize_restore_thaw_through_the_codec() {
    let mut m = temen_text::parse_module(SRC_FIBER_AND_VCPU).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = temen_durable::transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    // Baseline: fiber yields 5; child reads clock (42) + 10; result = 5 + 52 = 57.
    let baseline = {
        let mut host = Host::new();
        host.set_durable(true);
        host.clock_ns = 42;
        let clk = host.grant_clock();
        let mut fuel = 100_000u64;
        let (r, _) = run_capture_reserved_with_host(
            &inst,
            0,
            &[Value::I32(clk)],
            &mut fuel,
            &init_durable_window(WINDOW, TEST_ARENA),
            SIZE_LOG2,
            &mut host,
        );
        r.expect("uninterrupted")
    };
    assert_eq!(
        baseline,
        vec![Value::I64(57)],
        "uninterrupted: 5 + (42 + 10)"
    );

    // Freeze run.
    let mut fhost = Host::new();
    fhost.set_durable(true);
    fhost.clock_ns = 42;
    let clk = fhost.grant_clock();
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fuel = 100_000u64;
    let (frozen, snapshot) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &win,
        SIZE_LOG2,
        &mut fhost,
    );
    assert!(frozen.is_ok(), "freeze returns a placeholder: {frozen:?}");
    assert_eq!(fhost.frozen_fibers().len(), 1, "fiber flattened");
    assert_eq!(fhost.frozen_vcpus().len(), 1, "spawned vCPU captured");

    // Serialize: the control section now carries BOTH a fiber record and a vCPU record.
    let artifact = freeze(&inst, &snapshot, &fhost).expect("freeze");

    // Restore on a fresh host whose clock advanced.
    let mut thost = Host::new();
    thost.set_durable(true);
    thost.clock_ns = 1000;
    let window = restore(&artifact, &inst, &mut thost).expect("restore");
    assert_eq!(thost.frozen_fibers().len(), 1, "fiber residue re-seeded");
    assert_eq!(thost.frozen_vcpus().len(), 1, "vCPU residue re-seeded");

    // §12.6 invariant 1 — canonical re-serialize is byte-identical (both residues included).
    assert_eq!(
        freeze(&inst, &window, &thost).expect("re-freeze"),
        artifact,
        "re-serialize of a restored vCPU+fiber domain is byte-identical"
    );

    // Thaw: the fiber re-seeds and re-parks, the child re-spawns and reloads its clock; result == 57.
    let mut win = window;
    begin_thaw(&mut win, TEST_ARENA, 0);
    let clk = thost.capture_durable_handles().expect("durable")[0].handle();
    let mut fuel = 100_000u64;
    let (thawed, _) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &win,
        SIZE_LOG2,
        &mut thost,
    );
    assert_eq!(
        thawed,
        Ok(baseline),
        "thawed vCPU+fiber run reloads its clock read (57), not re-issues it"
    );
}

// Recycling step 2 (DURABILITY.md §12.8): the control section carries each fiber's **generation**, so a
// thaw re-seeds a recycled (generation > 0) fiber at the generation its guest handle expects. The
// end-to-end durable round-trip of a recycled fiber isn't reachable with a freeze-at-first-safepoint
// harness (a recycled parked fiber requires a prior fiber-finish, i.e. a prior safepoint), so this
// pins the codec leg directly: a forced gen-N residue survives freeze → serialize → restore intact.
#[test]
fn fiber_residue_generation_round_trips_through_the_codec() {
    let inst = instrument(SRC_FIBER);

    // A real freeze produces a (gen-0) fiber residue + the matching window image.
    let mut fhost = Host::new();
    fhost.set_durable(true);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fuel = 100_000u64;
    let (frozen, snapshot) =
        run_capture_reserved_with_host(&inst, 0, &[], &mut fuel, &win, SIZE_LOG2, &mut fhost);
    assert!(frozen.is_ok(), "freeze placeholder: {frozen:?}");
    let mut residue = fhost.frozen_fibers().to_vec();
    assert_eq!(residue.len(), 1, "one fiber flattened");
    assert_eq!(
        residue[0].generation, 0,
        "a non-recycled fiber is generation 0"
    );

    // Stamp a non-zero generation (as slot recycling would) and serialize from a host carrying it.
    residue[0].generation = 7;
    let mut shost = Host::new();
    shost.set_durable(true);
    shost
        .admit_thaw(
            &inst,
            temen_interp::Residue {
                fibers: residue,
                ..Default::default()
            },
            temen_interp::Serve::default(),
        )
        .expect("a recycled fiber's residue");
    let artifact = freeze(&inst, &snapshot, &shost).expect("freeze");

    // Restore: the generation must come back intact (format v2 carries it).
    let mut thost = Host::new();
    thost.set_durable(true);
    let _ = restore(&artifact, &inst, &mut thost).expect("restore");
    let back = thost.frozen_fibers();
    assert_eq!(back.len(), 1, "residue restored");
    assert_eq!(
        back[0].generation, 7,
        "the fiber residue's generation round-trips through the codec"
    );
}

// A fiber'd module that **recycles a slot before freezing** (recycling step 2/3 + the mid-run freeze
// trigger, end to end). The root first runs fiber A (func 2) to completion — that *frees* registry
// slot 0 and bumps its generation to 1 — then creates the real fiber B (func 1) which reuses slot 0
// at **generation 1**, resumes B once (it suspends/parks), and resumes it again to completion (7 +
// 100). Freezing while B is parked must flatten B carrying generation 1, and the thaw must re-seed it
// there so B's guest handle ((1 << 24) | 0) still resolves. This is the case the freeze-before-start
// harness can't reach: a recycled parked fiber needs a prior fiber-finish (a prior safepoint), so the
// freeze has to land *mid-run* — which `arm_freeze_after` makes deterministic.
const SRC_RECYCLE: &str = r#"
func () -> (i64) {
block 0 () {
  v0 = ref.func 2
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 0
  v4, v5 = cont.resume v2 v3
  v6 = ref.func 1
  v7 = i64.const 4096
  v8 = cont.new v6 v7
  v9 = i64.const 0
  v10, v11 = cont.resume v8 v9
  v12 = i64.const 7
  v13, v14 = cont.resume v8 v12
  return v14
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 42
  v3 = suspend v2
  v4 = i64.const 100
  v5 = i64.add v3 v4
  return v5
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 0
  return v2
  }
}
"#;

#[test]
fn recycled_fiber_freeze_serialize_restore_thaw_through_the_codec() {
    let inst = instrument(SRC_RECYCLE);

    // Baseline: uninterrupted → 107 (A recycles slot 0, B reuses it and completes 7 + 100).
    let mut host = Host::new();
    let mut fuel = 100_000u64;
    let (baseline, _) = run_capture_reserved_with_host(
        &inst,
        0,
        &[],
        &mut fuel,
        &init_durable_window(WINDOW, TEST_ARENA),
        SIZE_LOG2,
        &mut host,
    );
    assert_eq!(
        baseline,
        Ok(vec![Value::I64(107)]),
        "uninterrupted: 7 + 100"
    );

    // Freeze run: arm so the freeze lands mid-run, once slot 0 has been recycled and B is parked.
    // The trigger fires at the third safepoint (resume A; resume B #1; B's suspend), so B is parked
    // and slot 0 is at generation 1 when the root unwinds.
    let mut fhost = Host::new();
    fhost.set_durable(true);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_after(&mut win, TEST_ARENA, 3);
    let mut fuel = 100_000u64;
    let (frozen, snapshot) =
        run_capture_reserved_with_host(&inst, 0, &[], &mut fuel, &win, SIZE_LOG2, &mut fhost);
    assert!(frozen.is_ok(), "freeze returns a placeholder: {frozen:?}");
    let residue = fhost.frozen_fibers();
    assert_eq!(residue.len(), 1, "exactly the parked fiber B flattened");
    assert_eq!(residue[0].slot, 0, "B reused the recycled slot 0");
    assert_eq!(
        residue[0].generation, 1,
        "the recycled slot's generation (1) is recorded in the residue"
    );

    // Serialize → restore: the recycled generation survives the codec and re-seeds the fiber.
    let artifact = freeze(&inst, &snapshot, &fhost).expect("freeze");
    let mut thost = Host::new();
    thost.set_durable(true);
    let window = restore(&artifact, &inst, &mut thost).expect("restore");
    assert_eq!(thost.frozen_fibers().len(), 1, "restore re-seeded fiber B");
    assert_eq!(
        thost.frozen_fibers()[0].generation,
        1,
        "the re-seeded fiber is at generation 1 (its handle is (1 << 24) | 0)"
    );

    // §12.6 invariant 1 — canonical re-serialize is byte-identical.
    assert_eq!(
        freeze(&inst, &window, &thost).expect("re-freeze"),
        artifact,
        "re-serialize of a restored recycled-fiber domain is byte-identical"
    );

    // Thaw: the root rewinds and re-issues resume B; the gen-1 handle resolves to the re-seeded
    // fiber, which re-parks, and forward execution then resumes it to completion → 107.
    let mut win = window;
    begin_thaw(&mut win, TEST_ARENA, 0);
    let mut fuel = 100_000u64;
    let (thawed, _) =
        run_capture_reserved_with_host(&inst, 0, &[], &mut fuel, &win, SIZE_LOG2, &mut thost);
    assert_eq!(
        thawed, baseline,
        "thawed recycled-fiber run equals the uninterrupted run"
    );
    assert_eq!(thawed, Ok(vec![Value::I64(107)]));
}

// Slice 3.4 (v4): a **nested** vCPU tree (root → child → grandchild) through the §12 codec — proves a
// non-zero `parent_task` round-trips (a grandchild's parent is its child, not the root) and the
// per-parent join table rebuilds on thaw.
const SRC_NESTED: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 65536
  i32.store v1 v0
  v2 = i64.const 0
  v3 = i64.const 0
  v4 = thread.spawn 1 v2 v3
  v5 = i32.const 0
  v6 = call.cap 2 0 (i32) -> (i64) v0 (v5)
  v7_st, v7 = thread.join v4
  v8 = i64.add v6 v7
  return v8
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 65536
  v3 = i32.load v2
  v4 = i64.const 0
  v5 = i64.const 0
  v6 = thread.spawn 2 v4 v5
  v7 = i32.const 0
  v8 = call.cap 2 0 (i32) -> (i64) v3 (v7)
  v9_st, v9 = thread.join v6
  v10 = i64.add v8 v9
  return v10
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 65536
  v3 = i32.load v2
  v4 = i32.const 0
  v5 = call.cap 2 0 (i32) -> (i64) v3 (v4)
  return v5
  }
}
"#;

#[test]
fn nested_spawn_tree_freeze_serialize_restore_thaw_through_the_codec() {
    let mut m = temen_text::parse_module(SRC_NESTED).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = temen_durable::transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    // Baseline: clock 42 → reads {42,43,44} sum to 129 (order-invariant).
    let baseline = {
        let mut host = Host::new();
        host.set_durable(true);
        host.clock_ns = 42;
        let clk = host.grant_clock();
        let mut fuel = 100_000u64;
        let (r, _) = run_capture_reserved_with_host(
            &inst,
            0,
            &[Value::I32(clk)],
            &mut fuel,
            &init_durable_window(WINDOW, TEST_ARENA),
            SIZE_LOG2,
            &mut host,
        );
        r.expect("uninterrupted")
    };
    assert_eq!(
        baseline,
        vec![Value::I64(129)],
        "uninterrupted: 42 + 43 + 44"
    );

    // Freeze run.
    let mut fhost = Host::new();
    fhost.set_durable(true);
    fhost.clock_ns = 42;
    let clk = fhost.grant_clock();
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fuel = 100_000u64;
    let (frozen, snapshot) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &win,
        SIZE_LOG2,
        &mut fhost,
    );
    assert!(frozen.is_ok(), "freeze placeholder: {frozen:?}");
    assert_eq!(
        fhost.frozen_vcpus().len(),
        2,
        "child + grandchild flattened"
    );

    let artifact = freeze(&inst, &snapshot, &fhost).expect("freeze");

    // Restore into a fresh host with an advanced clock.
    let mut thost = Host::new();
    thost.set_durable(true);
    thost.clock_ns = 1000;
    let window = restore(&artifact, &inst, &mut thost).expect("restore");
    // The grandchild's non-zero `parent_task` survived the v4 codec (parent = the child, task 1).
    let mut seeded = thost.frozen_vcpus().to_vec();
    seeded.sort_by_key(|f| f.task);
    assert_eq!(seeded.len(), 2, "both vCPUs re-seeded");
    assert_eq!(
        (seeded[1].task, seeded[1].parent_task),
        (2, 1),
        "grandchild restores with parent_task = child (not root)"
    );

    // §12.6 canonical: re-serialize is byte-identical (parent_task included).
    assert_eq!(
        freeze(&inst, &window, &thost).expect("re-freeze"),
        artifact,
        "re-serialize of a restored nested tree is byte-identical"
    );

    // Thaw: the grandchild's handle resolves in the child's rebuilt table; all reads reload → 129.
    let mut win = window;
    begin_thaw(&mut win, TEST_ARENA, 0);
    let clk = thost.capture_durable_handles().expect("durable")[0].handle();
    let mut fuel = 100_000u64;
    let (thawed, _) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &win,
        SIZE_LOG2,
        &mut thost,
    );
    assert_eq!(
        thawed,
        Ok(baseline),
        "thawed nested tree equals the uninterrupted run (reload, not re-issue)"
    );
}

/// DURABILITY.md §13.4 step 3 (v13) — the **serve trio** round-trips: a domain frozen with a
/// non-empty inbound queue, completion cells, and a live ticket counter restores them exactly
/// (queue in FIFO order, cells intact, counter monotonic), and the §12.6 canonical re-freeze
/// of the restored domain is byte-identical.
#[test]
fn serve_state_round_trips_through_the_codec() {
    use temen_interp::SvcDispatch;

    let inst = instrument(SRC_SERVER);
    let win = init_durable_window(WINDOW, TEST_ARENA);

    let mut host = Host::new();
    let bump = |arg, ticket| SvcDispatch {
        export: 0,
        op: 0,
        args: vec![arg],
        ticket,
    };
    host.admit_thaw(
        &inst,
        temen_interp::Residue::default(),
        temen_interp::Serve {
            queue: vec![bump(7, 5), bump(-3, 6)],
            results: vec![(3, Reply::Results(vec![999, -1])), (4, Reply::Failed(-9))],
            next_ticket: 7,
            ..Default::default()
        },
    )
    .expect("state a run makes");
    let artifact = freeze(&inst, &win, &host).expect("freeze with serve state");

    let mut rhost = Host::new();
    let rwin = restore(&artifact, &inst, &mut rhost).expect("restore");
    assert_eq!(
        rhost.svc_state(),
        host.svc_state(),
        "queue (FIFO), completion cells, and ticket counter restore exactly"
    );

    // §12.6: re-freezing the restored domain reproduces the artifact byte-for-byte.
    let refrozen = freeze(&inst, &rwin, &rhost).expect("re-freeze");
    assert_eq!(
        refrozen, artifact,
        "canonical re-serialize is byte-identical"
    );
}

/// #3034 — every ticket a domain minted lies below its counter, and the counter leaves room for the
/// `+ 1` the next dispatch makes: on `b099bbb` a counter of `u64::MAX` restored, and the next enqueue
/// overflowed (a debug panic).
#[test]
fn a_ticket_counter_no_run_makes_is_refused() {
    use temen_interp::SvcDispatch;
    let inst = instrument(SRC_SERVER);
    // The rule is `thaw::validate`'s, which both an embedder's seed and a restore go through: refused
    // there, it is never frozen, so never restored.
    let refused = |queue: Vec<SvcDispatch>, next: u64| {
        let serve = temen_interp::Serve {
            queue,
            next_ticket: next,
            ..Default::default()
        };
        Host::new()
            .admit_thaw(&inst, temen_interp::Residue::default(), serve)
            .is_err()
    };
    let dispatch = |ticket| SvcDispatch {
        export: 0,
        op: 0,
        args: vec![1],
        ticket,
    };
    assert!(refused(Vec::new(), u64::MAX), "a counter past TASK_MAX");
    assert!(refused(vec![dispatch(7)], 7), "a ticket at the counter");
    assert!(!refused(vec![dispatch(6)], 7), "a ticket below it");
}

/// #1901 (v35), #1676 (v36) — a domain's **reply waits** and **frozen handlers** ride the serve
/// section, even when its own serve trio is empty: restored exactly, and the canonical re-freeze is
/// byte-identical.
///
/// #3034 — a frozen handler is a live fiber of the domain's residue replying to a ticket the domain
/// minted, and a wait is in a context of the domain, so a handler naming no fiber, a ticket at or past
/// the counter, and a wait in a context the domain does not run are refused.
#[test]
fn reply_waits_and_frozen_handlers_round_trip_through_the_codec() {
    let inst = instrument(SRC);
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let mut host = Host::new();
    host.admit_thaw(
        &inst,
        temen_interp::Residue::default(),
        temen_interp::Serve {
            waits: vec![(0, 4)],
            ..Default::default()
        },
    )
    .expect("the root's own context");
    let artifact = freeze(&inst, &win, &host).expect("freeze with a reply wait");
    let mut rhost = Host::new();
    let rwin = restore(&artifact, &inst, &mut rhost).expect("restore");
    assert_eq!(rhost.reply_waits(), vec![(0, 4)]);
    let refrozen = freeze(&inst, &rwin, &rhost).expect("re-freeze");
    assert_eq!(
        refrozen, artifact,
        "canonical re-serialize is byte-identical"
    );
    // A wait in a context the domain does not run: refused at the seed.
    let ctx3 = temen_interp::Serve {
        waits: vec![(3, 0)],
        ..Default::default()
    };
    assert!(Host::new()
        .admit_thaw(&inst, temen_interp::Residue::default(), ctx3)
        .is_err());

    // A handler with no fiber behind it, and its ticket past the counter: neither is one a run makes,
    // and the seed refuses each, changing nothing.
    let mut h = Host::new();
    for handlers in [vec![(1, 9)], vec![(1, 0)]] {
        let forged = temen_interp::Serve {
            next_ticket: 1,
            handlers,
            ..Default::default()
        };
        assert!(h
            .admit_thaw(&inst, temen_interp::Residue::default(), forged)
            .is_err());
    }
    assert!(h.frozen_handlers().is_empty());
}

/// The serve section is **elided** when the trio is empty (a never-served domain), so the
/// artifact's TLV walk carries no `TAG_SERVE` (4) — and restoring such an artifact leaves the
/// host's serve state at its empty default.
#[test]
fn empty_serve_state_elides_the_section() {
    let inst = instrument(SRC);
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let host = Host::new();
    let artifact = freeze(&inst, &win, &host).expect("freeze without serve state");

    // Walk the TLV container (magic, u16 version, then tag/len/body) and collect tags.
    let mut tags = Vec::new();
    let mut at = 6; // 4-byte magic + 2-byte version
    while at < artifact.len() {
        let (tag, n) = read_uleb_at(&artifact, at);
        at += n;
        let (len, n) = read_uleb_at(&artifact, at);
        at += n + len as usize;
        tags.push(tag);
    }
    assert!(
        !tags.contains(&4),
        "no TAG_SERVE section for an empty serve trio: {tags:?}"
    );

    let mut rhost = Host::new();
    restore(&artifact, &inst, &mut rhost).expect("restore");
    assert_eq!(
        rhost.svc_state(),
        (Vec::new(), Vec::new(), 0),
        "restored serve state stays at the empty default"
    );
}

/// Minimal LEB128 read for the TLV walk above: returns `(value, bytes_consumed)`.
fn read_uleb_at(b: &[u8], at: usize) -> (u64, usize) {
    let (mut v, mut shift, mut n) = (0u64, 0u32, 0usize);
    loop {
        let byte = b[at + n];
        v |= u64::from(byte & 0x7f) << shift;
        n += 1;
        if byte & 0x80 == 0 {
            return (v, n);
        }
        shift += 7;
    }
}

/// A serving domain: one `svc.poll`, then `served * 1000 + cell`, its `bump(x)` handler storing `x`
/// at the cell.
const SRC_SERVE: &str = r#"
memory 18
type 0 func (i64) -> (i64)
type 1 interface { bump: 0 }
export 0 interface "counter" 1 { bump: 1 }

func () -> (i64) {
block 0 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  vc = i64.const 65600
  vafter = i64.load vc
  vk = i64.const 1000
  vm = i64.mul vn vk
  vr = i64.add vm vafter
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vc = i64.const 65600
  i64.store vc vx
  vone = i64.const 1
  vr = i64.add vx vone
  return vr
  }
}
"#;

/// §13.4 slice 4b + v13 end-to-end: a **serving domain** frozen at its serve point round-trips
/// through the real artifact. The freeze run reaches `svc.poll` under `UNWINDING` (inert
/// sentinel — no drain), the artifact's serve section carries the untouched queue, and the
/// restored domain's re-issued serve op drains it: the handler finally runs against the
/// restored window and the completion cell fills — identical to the uninterrupted run.
#[test]
fn serving_freeze_serialize_restore_thaw_through_the_codec() {
    let mut m = temen_text::parse_module(SRC_SERVE).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = std::sync::Arc::new(transform_module_assume_confined(&m).expect("transform"));
    temen_verify::verify_module(&inst).expect("verify");

    // Freeze a domain with one queued dispatch, stopped at its serve point.
    let mut host = Host::new();
    host.set_durable(true);
    host.set_self_module(&inst);
    let ticket = host.svc_enqueue(0, 0, vec![41]).expect("enqueue");
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fuel = 1_000_000u64;
    let (r, snap) =
        run_capture_reserved_with_host(&inst, 0, &[], &mut fuel, &win, SIZE_LOG2, &mut host);
    assert!(r.is_ok(), "freeze returns a placeholder: {r:?}");
    let artifact = freeze(&inst, &snap, &host).expect("freeze artifact");

    // Restore into a fresh host: the serve section re-seeds the trio; thaw drains it.
    let mut rhost = Host::new();
    let rwin = restore(&artifact, &inst, &mut rhost).expect("restore");
    assert_eq!(
        rhost.svc_state().0.len(),
        1,
        "the artifact carried the queued dispatch"
    );
    rhost.set_durable(true);
    rhost.set_self_module(&inst);
    let mut twin = rwin.clone();
    begin_thaw(&mut twin, TEST_ARENA, 0);
    let mut fuel = 1_000_000u64;
    let (thawed, _) =
        run_capture_reserved_with_host(&inst, 0, &[], &mut fuel, &twin, SIZE_LOG2, &mut rhost);
    assert_eq!(
        thawed,
        Ok(vec![Value::I64(1041)]),
        "the restored domain served the restored dispatch (served*1000 + cell)"
    );
    assert_eq!(
        rhost.svc_result(ticket),
        Some(Reply::Results(vec![42])),
        "the completion cell filled on thaw"
    );
}

/// §13.4 step 5 — **cross-cut O10 re-issue, reload-not-reissue guard.** A cross-cut caller is a
/// dispatch enqueued from *outside* the freeze cut (an embedder / a domain in another run) that is
/// in-flight when the serving domain freezes. The flagship above pins that it is served *once* on
/// thaw; this pins the other half of O10 — a *completed* boundary call is **not resurrected**. We
/// freeze a domain with a queued dispatch, thaw and let the re-issued serve op drain it (served
/// once), then **re-freeze the thawed-and-served domain and thaw again**: the drained dispatch is
/// gone from the restored serve trio, so the second serve run finds an empty queue (`served = 0`)
/// and no completion cell is refilled. Re-issue applies to the *in-flight* dispatch on the first
/// thaw; it must not re-fire once the call has completed — the R8/R11 rule at the serve boundary.
///
/// (The complementary *in-cut* caller — a guest parked in `CapReply` on a live offer inside the
/// same run — is not reachable under today's freeze triggers: enqueuing wakes the callee's
/// `svc.wait`, so the server serves before the run can quiesce, and freeze-on-quiesce drains only
/// `svc_waiters`, never `ticket_waiters`; a `CapReply` fiber park still fails the freeze closed.
/// When a future trigger admits it, the decided policy is the same O10 re-issue — the caller's
/// rewound frame re-issues the `call.cap` on thaw — so this guard is the semantics it will inherit.)
#[test]
fn a_completed_cross_cut_dispatch_is_not_resurrected_on_refreeze() {
    const SRC_SERVE: &str = r#"
memory 18
type 0 func (i64) -> (i64)
type 1 interface { bump: 0 }
export 0 interface "counter" 1 { bump: 1 }

func () -> (i64) {
block 0 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  vc = i64.const 65600
  vafter = i64.load vc
  vk = i64.const 1000
  vm = i64.mul vn vk
  vr = i64.add vm vafter
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vc = i64.const 65600
  i64.store vc vx
  vone = i64.const 1
  vr = i64.add vx vone
  return vr
  }
}
"#;
    let mut m = temen_text::parse_module(SRC_SERVE).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = std::sync::Arc::new(transform_module_assume_confined(&m).expect("transform"));
    temen_verify::verify_module(&inst).expect("verify");

    // Freeze #1: one cross-cut dispatch queued, stopped at the serve point.
    let mut host = Host::new();
    host.set_durable(true);
    host.set_self_module(&inst);
    let ticket = host.svc_enqueue(0, 0, vec![41]).expect("enqueue");
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fuel = 1_000_000u64;
    let (r1, snap1) =
        run_capture_reserved_with_host(&inst, 0, &[], &mut fuel, &win, SIZE_LOG2, &mut host);
    assert!(r1.is_ok(), "freeze #1 returns a placeholder: {r1:?}");
    let artifact1 = freeze(&inst, &snap1, &host).expect("freeze #1");

    // Thaw #1: the re-issued serve op drains the one dispatch — served exactly once.
    let mut rhost = Host::new();
    let rwin = restore(&artifact1, &inst, &mut rhost).expect("restore #1");
    assert_eq!(
        rhost.svc_state().0.len(),
        1,
        "artifact #1 carried the dispatch"
    );
    rhost.set_durable(true);
    rhost.set_self_module(&inst);
    let mut twin = rwin.clone();
    begin_thaw(&mut twin, TEST_ARENA, 0);
    let mut fuel = 1_000_000u64;
    let (thawed1, _) =
        run_capture_reserved_with_host(&inst, 0, &[], &mut fuel, &twin, SIZE_LOG2, &mut rhost);
    assert_eq!(
        thawed1,
        Ok(vec![Value::I64(1041)]),
        "thaw #1 served the cross-cut dispatch once (served*1000 + cell)"
    );
    // Inspect the serve trio *without consuming* the cell (`svc_result` removes it on read): the
    // dispatch is drained from the queue, and its completion cell holds the delivered result.
    let (q1, cells1, _next1) = rhost.svc_state();
    assert!(
        q1.is_empty(),
        "the served dispatch is drained from the queue, not retained"
    );
    assert_eq!(
        cells1,
        vec![(ticket, Reply::Results(vec![42]))],
        "the delivered result sits in the completion cell (unconsumed)"
    );

    // Re-freeze the post-thaw serve state directly (like the empty-elision path — no re-run to a
    // serve point is needed; the serve trio lives on the host). The wire must NOT carry the
    // already-served dispatch back onto the queue: restoring artifact #2 yields an empty queue, and
    // the ticket's completion cell **reloads** its saved result (42) rather than the call being
    // re-issued (which would re-append the dispatch and re-run the handler on the next thaw).
    let win_rf = init_durable_window(WINDOW, TEST_ARENA);
    let artifact2 = freeze(&inst, &win_rf, &rhost).expect("re-freeze post-serve");
    let mut rhost2 = Host::new();
    restore(&artifact2, &inst, &mut rhost2).expect("restore #2");
    assert!(
        rhost2.svc_state().0.is_empty(),
        "artifact #2 carries no resurrected dispatch"
    );
    assert_eq!(
        rhost2.svc_result(ticket),
        Some(Reply::Results(vec![42])),
        "the completed result reloads across the re-freeze, it is not re-issued"
    );
}

/// §13.4 slice 4d — a **supervisor holding a live cap** onto a serving child freezes (its
/// `LiveImpl` handle captured structurally by the callee's join slot, v15) and thaws with the
/// cap **re-linked** to the re-created child. The supervisor spawns its own program's server, the
/// durable image of func 2, detached, mints a `child_offer` cap over its `echo` export (the image
/// keeps the program's exports), then parks in `svc.wait` holding the cap; freeze-on-quiesce
/// captures the subtree. On thaw the runtime re-launches the child and re-links the supervisor's
/// restored `LiveImpl`; a dispatch seeded into the supervisor's own queue lets its `svc.wait`
/// return, and it then calls `echo(7)` through the re-linked cap — reaching the re-launched child
/// (which serves it from its own re-parked accept loop) and returning 107. A broken re-link would
/// fault or hang instead.
const SRC_4D_SUPERVISOR: &str = r#"
memory 18
type 0 func (i64) -> (i64)
type 1 interface { echo: 0 }
export 0 interface "svc" 1 { echo: 1 }
func (i32, i32, i32) -> (i64) {
block 0 (v0: i32, v1: i32, v2: i32) {
  ; a spawn record at 17536 (op 17): the durable image `v1`, its declared window, no pager or
  ; pre-mapped region, paid from the budget `v2`
  q0a0 = i64.const 17536
  q0v0 = i64.const -4294967296
  i64.store q0a0 q0v0
  i32.store q0a0 v1 offset=8
  i32.store q0a0 v2 offset=12
  q0v6 = i64.const 4294967295
  i64.store q0a0 q0v6 offset=48
  v5 = call.cap 6 17 (i64) -> (i32) v0 (q0a0)
  v6 = i64.const 0
  v7 = call.cap 6 14 (i32, i64) -> (i32) v0 (v5, v6)
  vz = i32.const 0
  vn = call.cap 4294967295 10 () -> (i64) vz ()
  va = i64.const 7
  vr = call.cap 268435456 0 (i64) -> (i64) v7 (va)
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  v1 = i64.const 100
  vr = i64.add vx v1
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i32.const 0
  vn = call.cap 4294967295 10 () -> (i64) vz ()
  return vn
  }
}
"#;

#[test]
fn a_supervisor_holding_a_live_cap_freezes_and_thaws_with_the_cap_relinked() {
    use temen_durable::arm_freeze_on_quiesce;

    let mut m = temen_text::parse_module(SRC_4D_SUPERVISOR).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = std::sync::Arc::new(transform_module_assume_confined(&m).expect("transform"));
    temen_verify::verify_module(&inst).expect("verify");
    // The server's image is cut from the uninstrumented program and then instrumented, so its
    // bootstrap is instrumented too (#2245).
    let server = temen_ir::child_image_at(&m, 2).expect("the server's image");
    let server = transform_module_assume_confined(&server).expect("transform the image");
    temen_verify::verify_module(&server).expect("verify the image");

    // Freeze the supervisor (parked in svc.wait, holding the child_offer cap) + the idle child.
    let mut h = Host::new();
    h.set_durable(true);
    h.set_self_module(&inst);
    let args = [
        h.grant_instantiator(),
        h.grant_durable_module(&server),
        h.grant_budget(-1, 1 << 20, -1),
    ]
    .map(Value::I32);
    h.grant_freeze_authority();
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_on_quiesce(&mut win, TEST_ARENA);
    let mut fuel = 5_000_000u64;
    let (r, snap) =
        run_capture_reserved_with_host(&inst, 0, &args, &mut fuel, &win, SIZE_LOG2, &mut h);
    assert!(
        r.is_ok(),
        "the cap-holding supervisor freezes (was refused pre-4d): {r:?}"
    );
    let artifact = freeze(&inst, &snap, &h).expect("freeze artifact with a live cap");

    // Restore + thaw: the child is re-created and the supervisor's LiveImpl re-linked. Seed a
    // dispatch into the supervisor's own queue so its svc.wait returns and it calls the child.
    let mut rhost = Host::new();
    rhost.set_durable(true);
    rhost.set_self_module(&inst);
    rhost.grant_durable_module(&server); // the child's program, re-granted (D-scope)
    let rwin = restore(&artifact, &inst, &mut rhost).expect("restore");
    rhost
        .svc_enqueue(0, 0, vec![0])
        .expect("seed a dispatch for the supervisor's svc.wait");
    let mut twin = rwin.clone();
    begin_thaw(&mut twin, TEST_ARENA, 0);
    let mut fuel = 5_000_000u64;
    let (thawed, _) =
        run_capture_reserved_with_host(&inst, 0, &args, &mut fuel, &twin, SIZE_LOG2, &mut rhost);
    assert_eq!(
        thawed,
        Ok(vec![Value::I64(107)]),
        "the thawed supervisor called echo(7) through the re-linked cap and got 107"
    );
}

/// #1681 — a live cap a manager **re-grants** rides the freeze in the child it was granted to. The
/// manager (func 0) spawns a server `S` (func 1, which serves until its clients are gone and returns
/// how many calls it served), mints a `child_offer` over its `bump` export, and spawns a guest `G`
/// (func 3) granted that offer as `"svc"`. `G` calls `bump(41)` through it. The manager polls `G`
/// in a loop, where its back-edge countdown fires, then joins both: `served·1000 + reply`, `1042`.
///
/// One lane runs the freeze run, so the countdown fires before either child runs; each unwinds at
/// its first suspend point, `G` holding the re-granted offer. The offer names `S` by its task id, so
/// `G`'s powerbox captures it, and the thaw re-links it to the re-launched `S`. Before #1681 a
/// re-grant named no callee, and the freeze refused `G`'s powerbox.
const SRC_REGRANTED_OFFER: &str = r#"
memory 18
type 0 func (i64) -> (i64)
type 1 interface { bump: 0 }
export 0 interface "counter" 1 { bump: 2 }
data 66048 "svc"
func (i32, i32, i32, i32) -> (i64) {
block 0 (v0: i32, vsi: i32, vgi: i32, vb: i32) {
  ; S's spawn record at 65536: its image's declared window, no pager or pre-mapped region
  qs = i64.const 65536
  qsv = i64.const -4294967296
  i64.store qs qsv
  i32.store qs vsi offset=8
  i32.store qs vb offset=12
  qneg = i64.const 4294967295
  i64.store qs qneg offset=48
  vs = call.cap 6 17 (i64) -> (i32) v0 (qs)
  vz = i64.const 0
  vcap = call.cap 6 14 (i32, i64) -> (i32) v0 (vs, vz)
  ; G's grant list at 66000: "svc" -> the offer
  ql = i64.const 66000
  vnp = i32.const 66048
  i32.store ql vnp
  vthree = i32.const 3
  i32.store ql vthree offset=4
  i32.store ql vcap offset=8
  ; G's spawn record at 65600, granted that list
  qg = i64.const 65600
  i64.store qg qsv
  i32.store qg vgi offset=8
  i32.store qg vb offset=12
  i64.store qg ql offset=16
  vone = i64.const 1
  i64.store qg vone offset=24
  i64.store qg qneg offset=48
  vg = call.cap 6 17 (i64) -> (i32) v0 (qg)
  br 1(v0, vs, vg, vz)
}
block 1 (vi0: i32, vs1: i32, vg1: i32, vi: i64) {
  vpoll = call.cap 6 9 (i32) -> (i32) vi0 (vg1)
  vone1 = i64.const 1
  vi2 = i64.add vi vone1
  vlim = i64.const 32
  vmore = i64.ne vi2 vlim
  br_if vmore 1(vi0, vs1, vg1, vi2) 2(vi0, vs1, vg1)
}
block 2 (vi3: i32, vs2: i32, vg2: i32) {
  vg_st, vgr = call.cap 6 1 (i32) -> (i64, i64) vi3 (vg2)
  vs_st, vsn = call.cap 6 1 (i32) -> (i64, i64) vi3 (vs2)
  vk = i64.const 1000
  vm = i64.mul vsn vk
  vres = i64.add vm vgr
  return vres
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vz = i64.const 0
  br 1(vz)
}
block 1 (vt: i64) {
  vz32 = i32.const 0
  vn = call.cap 4294967295 10 () -> (i64) vz32 ()
  vt2 = i64.add vt vn
  vzero = i64.const 0
  vdone = i64.eq vn vzero
  br_if vdone 2(vt2) 1(vt2)
}
block 2 (vr: i64) {
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vone = i64.const 1
  vr = i64.add vx vone
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  vp = i64.const 66048
  vl = i64.const 3
  vh = self.resolve vp vl
  vx = i64.const 41
  vr = call.cap 268435456 0 (i64) -> (i64) vh (vx)
  return vr
  }
}
"#;

/// `src` instrumented confined, and its child images of `funcs`, each instrumented in turn so its
/// bootstrap is too (#2245).
fn with_images(src: &str, funcs: &[u32]) -> (std::sync::Arc<Module>, Vec<Module>) {
    let mut m = temen_text::parse_module(src).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = std::sync::Arc::new(transform_module_assume_confined(&m).expect("transform"));
    temen_verify::verify_module(&inst).expect("verify");
    let images = funcs
        .iter()
        .map(|&f| {
            let image = temen_ir::child_image_at(&m, f).expect("child image");
            let image = transform_module_assume_confined(&image).expect("transform the image");
            temen_verify::verify_module(&image).expect("verify the image");
            image
        })
        .collect();
    (inst, images)
}

/// A durable host granting the instantiator, each of `images` and a budget, in that order (the
/// root's arguments), plus freeze authority over detached progeny. One lane when `one_lane`.
fn durable_spawner(images: &[Module], one_lane: bool) -> (Host, Vec<Value>) {
    let mut h = Host::new();
    h.set_durable(true);
    if one_lane {
        h.set_lane_cap(1);
    }
    let mut args = vec![Value::I32(h.grant_instantiator())];
    args.extend(images.iter().map(|m| Value::I32(h.grant_durable_module(m))));
    args.push(Value::I32(h.grant_budget(-1, 1 << 20, -1)));
    h.grant_freeze_authority();
    (h, args)
}

/// Run `inst` uninterrupted, then frozen twice on one lane, through the codec into a fresh host each
/// time, and thawed: from a fresh run by a back-edge countdown at 16, then from its thaw at 8 more.
/// What each answers, and how many detached children rode each freeze.
fn freeze_thaw_spawner(inst: &Module, images: &[Module]) -> (Vec<Value>, Vec<Value>, [usize; 2]) {
    use temen_durable::arm_freeze_after_backedges;

    let (mut h, args) = durable_spawner(images, false);
    let mut fuel = 5_000_000u64;
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let (r, _) = run_capture_reserved_with_host(inst, 0, &args, &mut fuel, &win, SIZE_LOG2, &mut h);
    let whole = r.expect("the uninterrupted run");

    let (mut h, args) = durable_spawner(images, true);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    let mut rode = [0; 2];
    for (round, backedges) in [(0, 16), (1, 8)] {
        arm_freeze_after_backedges(&mut win, TEST_ARENA, backedges);
        let mut fuel = 5_000_000u64;
        let (r, snap) =
            run_capture_reserved_with_host(inst, 0, &args, &mut fuel, &win, SIZE_LOG2, &mut h);
        assert_eq!(
            r,
            Ok(vec![Value::I64(0)]),
            "the root unwinds for freeze {round}"
        );
        assert_eq!(
            h.take_freeze_declined(),
            None,
            "freeze {round} is not declined"
        );
        rode[round] = h.captured_detached().len();
        let art = freeze(inst, &snap, &h).expect("freeze");
        h = durable_spawner(images, round == 0).0;
        win = restore(&art, inst, &mut h).expect("restore");
        begin_thaw(&mut win, TEST_ARENA, 0);
    }
    let mut fuel = 5_000_000u64;
    let (r, _) = run_capture_reserved_with_host(inst, 0, &args, &mut fuel, &win, SIZE_LOG2, &mut h);
    (whole, r.expect("the thawed run"), rode)
}

#[test]
fn a_regranted_live_cap_rides_the_freeze_and_thaws_relinked() {
    let (inst, images) = with_images(SRC_REGRANTED_OFFER, &[1, 3]);
    let (whole, thawed, rode) = freeze_thaw_spawner(&inst, &images);
    assert_eq!(
        whole,
        vec![Value::I64(1042)],
        "uninterrupted: S served G's one call"
    );
    assert_eq!(
        rode,
        [2, 2],
        "S and G both ride, G holding the re-granted offer"
    );
    assert_eq!(
        thawed,
        vec![Value::I64(1042)],
        "the twice-thawed G's call reaches the re-launched S through the re-linked offer"
    );
}

/// #1681 — a live cap a **thread** mints over its own detached child is re-linked to that child,
/// not to the child its domain's root holds at the same join slot. The root (func 0) spawns `A`
/// (func 1) at its join slot 0, mints an offer over it, and starts thread `T` (func 4), which spawns
/// `B` (func 3) at *its* join slot 0, mints an offer over `B`, polls `B` in a loop, where its
/// back-edge countdown fires, and calls `bump(41)` through its offer. Each child serves one call:
/// `bump` adds the child's own word, `1` in `A`, `2` in `B`. The root then calls `bump(0)` on `A`
/// and answers `T's reply · 1000 + A's`: `43001`.
///
/// One lane runs the freeze run: the root parks in its join on `T`, `A` parks serving, and `T`'s
/// countdown fires before `B` runs. The thaw used to re-link each offer by its join slot under the
/// root's id, so `T`'s offer found `A`. Named by task id, it finds `B`.
const SRC_THREAD_MINTED_OFFER: &str = r#"
memory 18
type 0 func (i64) -> (i64)
type 1 interface { bump: 0 }
export 0 interface "counter" 1 { bump: 2 }
func (i32, i32, i32, i32) -> (i64) {
block 0 (v0: i32, vai: i32, vbi: i32, vb: i32) {
  ; A's spawn record at 65536: its image's declared window, no pager or pre-mapped region
  qa = i64.const 65536
  qsv = i64.const -4294967296
  i64.store qa qsv
  i32.store qa vai offset=8
  i32.store qa vb offset=12
  qneg = i64.const 4294967295
  i64.store qa qneg offset=48
  va = call.cap 6 17 (i64) -> (i32) v0 (qa)
  vz = i64.const 0
  vcapa = call.cap 6 14 (i32, i64) -> (i32) v0 (va, vz)
  ; what T spawns B with, at 70100: the instantiator, B's image, the budget
  pt = i64.const 70100
  i32.store pt v0
  i32.store pt vbi offset=4
  i32.store pt vb offset=8
  vt = thread.spawn 4 vz vz
  vtr_st, vtr = thread.join vt
  vx = i64.const 0
  vra = call.cap 268435456 0 (i64) -> (i64) vcapa (vx)
  va_st, va_n = call.cap 6 1 (i32) -> (i64, i64) v0 (va)
  vk = i64.const 1000
  vm = i64.mul vtr vk
  vres = i64.add vm vra
  return vres
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  pw = i64.const 70000
  vw = i64.const 1
  i64.store pw vw
  vz32 = i32.const 0
  vn = call.cap 4294967295 10 () -> (i64) vz32 ()
  return vn
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  pw = i64.const 70000
  vw = i64.load pw
  vr = i64.add vx vw
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  pw = i64.const 70000
  vw = i64.const 2
  i64.store pw vw
  vz32 = i32.const 0
  vn = call.cap 4294967295 10 () -> (i64) vz32 ()
  return vn
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  pt = i64.const 70100
  vi = i32.load pt
  vbi = i32.load pt offset=4
  vbb = i32.load pt offset=8
  qb = i64.const 66560
  qsv = i64.const -4294967296
  i64.store qb qsv
  i32.store qb vbi offset=8
  i32.store qb vbb offset=12
  qneg = i64.const 4294967295
  i64.store qb qneg offset=48
  vbh = call.cap 6 17 (i64) -> (i32) vi (qb)
  vz = i64.const 0
  vcap = call.cap 6 14 (i32, i64) -> (i32) vi (vbh, vz)
  br 1(vi, vbh, vcap, vz)
}
block 1 (vi1: i32, vb1: i32, vc1: i32, vk: i64) {
  vpoll = call.cap 6 9 (i32) -> (i32) vi1 (vb1)
  vone = i64.const 1
  vk2 = i64.add vk vone
  vlim = i64.const 32
  vmore = i64.ne vk2 vlim
  br_if vmore 1(vi1, vb1, vc1, vk2) 2(vi1, vb1, vc1)
}
block 2 (vi2: i32, vb2: i32, vc2: i32) {
  vx = i64.const 41
  vr = call.cap 268435456 0 (i64) -> (i64) vc2 (vx)
  vb_st, vb_n = call.cap 6 1 (i32) -> (i64, i64) vi2 (vb2)
  return vr
  }
}
"#;

#[test]
fn a_live_cap_a_thread_mints_thaws_onto_its_own_child() {
    let (inst, images) = with_images(SRC_THREAD_MINTED_OFFER, &[1, 3]);
    let (whole, thawed, rode) = freeze_thaw_spawner(&inst, &images);
    assert_eq!(
        whole,
        vec![Value::I64(43001)],
        "uninterrupted: B answers T, A the root"
    );
    assert_eq!(rode, [2, 2], "A and B both ride");
    assert_eq!(
        thawed,
        vec![Value::I64(43001)],
        "T's re-linked offer reaches B, not the root's child at the same join slot"
    );
}

// ---- #1455: named host capabilities through the real artifact -------------------------------
//
// Before this, a live `HostProc` refused the freeze outright — so a playground reactor, or any other
// guest holding a `display`/`keyboard`/`fs` capability, could never be frozen at all. A registered
// **name** is what makes one durable: the artifact carries the name plus whatever state the provider
// serialized, and the thawing embedder's registrar decides what to grant back.

/// A named, stateful host capability survives freeze → serialize → restore: the name and the
/// provider's bytes reach the registrar, and the guest's handle value still resolves afterwards.
#[test]
fn a_named_host_cap_round_trips_through_the_codec() {
    let inst = instrument(SRC);
    let mut host = Host::new();
    host.grant_clock();
    let h = host.grant_host_proc(HostProcGrant::new(
        ProcHandler::Sync(Box::new(|_op, _args, out, _mem, _| put_results(out, &[0]))),
        temen_interp::CapState::Captured {
            capture: Box::new(|| b"cursor=7".to_vec()),
            restore: Box::new(|_| {}),
        },
    ));
    host.register_cap_name("fs", h);

    let win = init_durable_window(WINDOW, TEST_ARENA);
    let artifact = freeze(&inst, &win, &host).expect("a named host capability is freezable");

    let seen: CapLog = Default::default();
    let log = std::sync::Arc::clone(&seen);
    let mut thost = Host::new();
    thost.set_named_cap_registrar(Box::new(move |name, state, _payer| {
        log.lock().unwrap().push((name.to_string(), state.to_vec()));
        Some(temen_interp::NamedCapGrant {
            grant: HostProcGrant::new(
                ProcHandler::Sync(Box::new(|_op, _args, out, _mem, _| put_results(out, &[99]))),
                temen_interp::CapState::Stateless,
            ),
            process: None,
        })
    }));
    restore(&artifact, &inst, &mut thost).expect("restore with a registrar that serves `fs`");

    assert_eq!(
        &*seen.lock().unwrap(),
        &[("fs".to_string(), b"cursor=7".to_vec())],
        "the registrar was handed the captured name and the provider's state"
    );
    assert_eq!(
        thost.cap_call(temen_interp::cap_id::HOST_PROC, 0, h, &[], 1, None),
        Ok(vec![99]),
        "the guest-held handle value still reaches the re-granted capability"
    );
}

/// #1491 — a memfs rides the artifact **whole**: a file the guest wrote, and the descriptor it still
/// has open with its cursor mid-file, are what the thawed guest reads. The registrar rebuilds the
/// store from the state the artifact carries; it used to be able to offer only a fresh, empty one.
#[test]
fn a_memfs_round_trips_through_the_codec_with_its_files_and_cursors() {
    struct VecMem(Vec<u8>);
    impl temen_interp::GuestMem for VecMem {
        fn read_bytes(&self, ptr: u64, len: u64) -> Option<Vec<u8>> {
            self.0
                .get(ptr as usize..(ptr + len) as usize)
                .map(<[u8]>::to_vec)
        }
        fn write_bytes(&mut self, ptr: u64, data: &[u8]) -> Option<()> {
            let end = ptr as usize + data.len();
            self.0.get_mut(ptr as usize..end)?.copy_from_slice(data);
            Some(())
        }
    }
    use temen_fs::{FS_OPEN, FS_READ, FS_SEEK, FS_WRITE, O_CREATE, O_READ, O_WRITE};
    let vm_fs = |host: &mut Host, h: i32, args: &[i64], mem: &mut VecMem| -> i64 {
        host.cap_call(temen_interp::cap_id::HOST_PROC, 0, h, args, 1, Some(mem))
            .expect("vm_fs call")[0]
    };

    let inst = instrument(SRC);
    let mut host = Host::new();
    host.grant_clock();
    let h = support::grant_vm_fs(&mut host, None);
    // Path "f" at 0, payload "hi" at 8.
    let mut mem = VecMem(vec![0u8; 32]);
    mem.0[0] = b'f';
    mem.0[8..10].copy_from_slice(b"hi");
    let flags = O_CREATE | O_READ | O_WRITE;
    let fd = vm_fs(&mut host, h, &[FS_OPEN as i64, 0, 1, flags, 0], &mut mem);
    assert_eq!(
        vm_fs(&mut host, h, &[FS_WRITE as i64, fd, 8, 2], &mut mem),
        2
    );
    assert_eq!(
        vm_fs(&mut host, h, &[FS_SEEK as i64, fd, 0, 1], &mut mem),
        1
    );

    let win = init_durable_window(WINDOW, TEST_ARENA);
    let artifact = freeze(&inst, &win, &host).expect("a named memfs is freezable");

    let mut thost = Host::new();
    thost.set_named_cap_registrar(Box::new(support::regrant_vm_fs));
    restore(&artifact, &inst, &mut thost).expect("restore with a registrar that serves `vm_fs`");
    // #1699 — the registrar re-granted the store's state with its handler, so the next capture
    // (a freeze, a moment) reads it as the first did.
    assert_eq!(
        thost.capture_cap_states(),
        host.capture_cap_states(),
        "a thawed memfs is captured again, not frozen empty"
    );
    // #1859 — the restore re-registered the carried name, so the thawed domain re-freezes to the same
    // artifact (a bare host has no powerbox to name the capability otherwise).
    assert_eq!(thost.resolve_cap_name("vm_fs"), Some(h));
    assert_eq!(
        freeze(&inst, &win, &thost).expect("a thawed named memfs is freezable"),
        artifact,
        "a thawed domain re-freezes to the artifact it came from"
    );

    // The descriptor survived, cursor and all: reading from it picks up after the "h".
    let mut mem = VecMem(vec![0u8; 32]);
    assert_eq!(
        vm_fs(&mut thost, h, &[FS_READ as i64, fd, 16, 8], &mut mem),
        1
    );
    assert_eq!(
        mem.0[16], b'i',
        "the thawed guest reads on from where it left off"
    );
}

/// The authority seam, through the artifact: a restoring host that does not serve the name grants
/// nothing and the restore fails, naming what it refused. An artifact asks; it never confers.
#[test]
fn restore_refuses_an_artifact_naming_a_cap_the_embedder_does_not_serve() {
    let inst = instrument(SRC);
    let mut host = Host::new();
    host.grant_clock();
    let h = host.grant_host_proc(HostProcGrant::new(
        ProcHandler::Sync(Box::new(|_op, _args, out, _mem, _| put_results(out, &[0]))),
        temen_interp::CapState::Stateless,
    ));
    host.register_cap_name("fs", h);
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let artifact = freeze(&inst, &win, &host).expect("freeze");

    let mut bare = Host::new(); // no registrar
    match restore(&artifact, &inst, &mut bare) {
        Err(RestoreError::NamedCapRefused(name)) => assert_eq!(name, "fs"),
        other => panic!("expected a NamedCapRefused refusal, got {other:?}"),
    }
}

/// An unnamed host capability is still non-durable — the refusal that made this issue necessary is
/// unchanged for a capability with no reconstruction rule.
#[test]
fn freeze_still_refuses_an_unnamed_host_cap() {
    let inst = instrument(SRC);
    let mut host = Host::new();
    host.grant_clock();
    host.grant_host_proc(HostProcGrant::new(
        ProcHandler::Sync(Box::new(|_op, _args, out, _mem, _| put_results(out, &[0]))),
        temen_interp::CapState::Stateless,
    )); // never named
    let win = init_durable_window(WINDOW, TEST_ARENA);
    match freeze(&inst, &win, &host) {
        Err(FreezeError::NonDurableHandle(h)) => assert_eq!(h.slot, 1),
        other => panic!("expected NonDurableHandle refusal, got {other:?}"),
    }
}

/// A domain with no named capability emits no Section 7 — an artifact without one keeps the previous
/// section layout, so the new section costs nothing to every guest that does not use it.
#[test]
fn a_cap_free_domain_elides_the_named_section() {
    let inst = instrument(SRC);
    let mut plain = Host::new();
    plain.grant_clock();
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let without = freeze(&inst, &win, &plain).expect("freeze");

    let mut with = Host::new();
    with.grant_clock();
    let h = with.grant_host_proc(HostProcGrant::new(
        ProcHandler::Sync(Box::new(|_op, _args, out, _mem, _| put_results(out, &[0]))),
        temen_interp::CapState::Stateless,
    ));
    with.register_cap_name("fs", h);
    let named = freeze(&inst, &win, &with).expect("freeze");

    assert!(
        named.len() > without.len(),
        "the named section is emitted only when there is one to carry"
    );
}

// ---------------------------------------------------------------------------------------------
// #1502, #1944 — a `Budget` rides the artifact. Before #1502, a durable domain that held a `Budget`
// (which INVARIANTS #3 makes every domain that can mint a detached child) could not be frozen without
// draining it, and the thaw's fresh re-grant forgot what had been spent. Now the artifact carries
// each node the handles reach, with its ceilings, its charges and its parent, and the thaw may only
// lower a ceiling.
// ---------------------------------------------------------------------------------------------

use temen_interp::{cap_id, BudgetState};

/// A host holding a partly-spent budget, frozen **without** draining. `mem` remaining before the
/// freeze; the handle the guest holds.
fn budget_host() -> (Host, i32, i64) {
    let mut host = Host::new();
    host.grant_clock();
    let h = host.grant_budget_channel(7, 1 << 20, 3, -1);
    assert!(host.budget_mem_take(h, 4096));
    (host, h, (1 << 20) - 4096)
}

fn read_mem(host: &mut Host, h: i32) -> i64 {
    host.cap_call(cap_id::BUDGET, 1, h, &[1], 1, None)
        .expect("the guest-held handle still dispatches")[0]
}

/// **The headline.** A budget-holding domain freezes without draining, and thaws — with no hook —
/// holding exactly what it had left, not the original grant.
#[test]
fn a_budget_survives_freeze_and_thaw_with_its_remaining_intact() {
    let inst = instrument(SRC);
    let (host, h, remaining) = budget_host();
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let artifact = freeze(&inst, &win, &host).expect("a Budget no longer refuses the freeze");

    // No hook: the carried state verbatim. An unbounded run, so a read reports the carried node
    // alone: a guest sees the run's own node's `channel` too (#2337).
    let mut thost = Host::new();
    thost.set_grant(-1, -1, -1, -1);
    restore(&artifact, &inst, &mut thost).expect("restore");
    assert_eq!(
        read_mem(&mut thost, h),
        remaining,
        "the thawed domain holds what was left at freeze — what it minted stays minted (#3)"
    );
    assert_eq!(
        thost.cap_call(cap_id::BUDGET, 1, h, &[3], 1, None),
        Ok(vec![-1]),
        "an unbounded channel round-trips through the codec"
    );
}

/// The hook may **attenuate**: a re-hosted domain under a tighter ceiling gets less than it carried,
/// and an unbounded field may become bounded. It sees and lowers a node's ceilings; the node's charge
/// rides unchanged, so the room left is the lowered ceiling minus what was charged.
#[test]
fn the_thaw_hook_may_attenuate_a_carried_budget() {
    let inst = instrument(SRC);
    let (host, h, _) = budget_host();
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let artifact = freeze(&inst, &win, &host).expect("freeze");

    let mut thost = Host::new();
    thost.set_budget_thaw_hook(Box::new(|c| {
        Some(BudgetState {
            mem: c.mem / 2,
            channel: 512, // unbounded → bounded is an attenuation
            ..c
        })
    }));
    restore(&artifact, &inst, &mut thost).expect("an attenuating hook is honoured");
    assert_eq!(
        read_mem(&mut thost, h),
        (1 << 19) - 4096,
        "the mem ceiling halved, less the 4096 charged"
    );
    assert_eq!(
        thost.cap_call(cap_id::BUDGET, 1, h, &[3], 1, None),
        Ok(vec![512]),
        "channel bounded by the hook"
    );
}

/// The hook may **never raise**: more than carried on a bounded field, lifting a bounded field to
/// unbounded, or declining outright all refuse the restore before any handle is pinned — naming the
/// carried and offered ceilings so an embedder can tell a sign error from a deliberate refusal.
#[test]
fn the_thaw_hook_may_not_raise_or_decline_without_refusing_the_restore() {
    let inst = instrument(SRC);
    let (host, _h, _) = budget_host();
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let artifact = freeze(&inst, &win, &host).expect("freeze");

    let cases: Vec<(&str, temen_interp::BudgetThawHook)> = vec![
        (
            "raise a bounded field",
            Box::new(|c| {
                Some(BudgetState {
                    mem: c.mem + 1,
                    ..c
                })
            }),
        ),
        (
            "lift a bounded field to unbounded",
            Box::new(|c| Some(BudgetState { fuel: -1, ..c })),
        ),
        ("decline outright", Box::new(|_| None)),
    ];
    for (what, hook) in cases {
        let mut thost = Host::new();
        thost.set_budget_thaw_hook(hook);
        match restore(&artifact, &inst, &mut thost) {
            Err(RestoreError::BudgetRefused(e)) => {
                assert_eq!(
                    e.carried.mem,
                    1 << 20,
                    "{what}: the refusal names the carried ceilings"
                );
            }
            other => panic!("{what}: expected BudgetRefused, got {other:?}"),
        }
        assert!(
            thost.capture_durable_handles().unwrap().is_empty(),
            "{what}: a refused restore pins nothing"
        );
    }
}

/// #1944 — a split node rides with its parent and its charge: after the thaw it is still capped by
/// its parent, and re-freezing the thawed domain is byte-identical (§12.6).
#[test]
fn a_budget_tree_rides_the_artifact_with_its_links_and_charges() {
    let inst = instrument(SRC);
    let (mut host, root, _) = budget_host();
    let child = host
        .cap_call(cap_id::BUDGET, 0, root, &[0, 1 << 19, 0], 1, None)
        .expect("split")[0] as i32;
    assert!(host.budget_mem_take(child, 8192), "the child's window");
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let artifact = freeze(&inst, &win, &host).expect("freeze");

    let mut thost = Host::new();
    restore(&artifact, &inst, &mut thost).expect("restore");
    assert_eq!(read_mem(&mut thost, root), (1 << 20) - 4096 - 8192);
    assert_eq!(read_mem(&mut thost, child), (1 << 19) - 8192);
    assert_eq!(
        freeze(&inst, &win, &thost).expect("re-freeze"),
        artifact,
        "a thawed tree re-freezes to the same bytes"
    );
    // The child is still under the root: fill the root, and the child has no room left.
    assert!(thost.budget_mem_take(root, (1 << 20) - 4096 - 8192));
    assert_eq!(read_mem(&mut thost, child), 0);
    assert!(!thost.budget_mem_take(child, 1));
}

// ---------------------------------------------------------------------------------------------
// #1361 step 2 — a completed-but-unjoined **detached** §14 child rides the control section. A
// detached child owns a separate window; a completed one has nothing to unwind, so only its
// `thread.join` result crosses the freeze boundary (reload-not-reissue), the same shape a completed
// nested child uses. This exercises the codec half end to end; the live capture and re-launch of a
// running detached child (#1361 step 4) are pinned by `detached_roundtrip.rs` and `temen`'s
// `durable_detached_jit.rs`.
// ---------------------------------------------------------------------------------------------

/// A detached residue — `(parent_task, slot, join-result)` per child — round-trips through the codec
/// and re-freezes byte-identically. A negative result exercises the two's-complement uleb, and two
/// records exercise the canonical `(parent_task, slot)` sort + the trailing-block framing.
/// [`SRC`] that, on a path it never takes, spawns a detached child (#3034: a residue with detached
/// children is one only a module with an `Instantiator` call makes).
const SRC_SPAWNS: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  vz = i32.const 0
  vc = i32.eq v0 vz
  br_if vc 1() 2(v0)
}
block 1 () {
  v1 = i64.const 100
  return v1
}
block 2 (vi: i32) {
  vrp = i64.const 0
  vs = call.cap 6 17 (i64) -> (i32) vi (vrp)
  vs64 = i64.extend_i32_u vs
  return vs64
  }
}
"#;

#[test]
fn a_completed_detached_child_rides_the_control_section() {
    let inst = instrument(SRC_SPAWNS);
    let win = init_durable_window(WINDOW, TEST_ARENA);

    let mut host = Host::new();
    host.set_durable(true);
    // #2043 — its child table: slots 0 to 4 issued, slot 1's child joined.
    let detached = vec![
        FrozenDetached {
            parent_task: 0,
            slot: 0,
            completed_result: Ok(33),
        },
        FrozenDetached {
            parent_task: 0,
            slot: 2,
            completed_result: Ok(-7),
        },
        // #1674: a trap rides as its code, `Exit`'s own code in the high half included.
        FrozenDetached {
            parent_task: 0,
            slot: 3,
            completed_result: Err(temen_interp::Trap::Exit(-2).code()),
        },
        FrozenDetached {
            parent_task: 0,
            slot: 4,
            completed_result: Err(temen_interp::Trap::MemoryFault.code()),
        },
    ];
    host.admit_thaw(
        &inst,
        temen_interp::Residue {
            children: vec![1; 5],
            detached,
            ..Default::default()
        },
        temen_interp::Serve::default(),
    )
    .expect("a detached residue");
    let artifact = freeze(&inst, &win, &host).expect("a detached residue is freezable");

    let mut thost = Host::new();
    thost.set_durable(true);
    restore(&artifact, &inst, &mut thost).expect("restores");
    assert_eq!(
        thost.frozen_detached(),
        host.frozen_detached(),
        "the detached residue round-trips exactly: (parent_task, slot, outcome), negative and trapped included",
    );

    let win2 = init_durable_window(WINDOW, TEST_ARENA);
    assert_eq!(
        freeze(&inst, &win2, &thost).expect("re-freeze"),
        artifact,
        "canonical re-freeze is byte-identical",
    );
}

// ---------------------------------------------------------------------------------------------
// #1361 — a **freezable** module handle rides the artifact. Before this, a durable domain holding
// any `Module` grant could not be frozen at all: `capture_durable_handles` refused every one, so a
// parent that had spawned a §14 child (a spawn names a module handle) hit `NonDurableHandle` before
// any capture logic ran. Now an attested-freezable grant is carried by its §4 **content digest** —
// a name, never the bytes — and the restoring host re-grants the module it chooses to.
// ---------------------------------------------------------------------------------------------

/// A granted module. A thawed handle is asked *which* module it names, by digest, rather than
/// merely whether it resolved.
const SRC_GRANT_A: &str = r#"
export 0 func "alpha" 0
func () -> (i64) {
block 0 () {
  v0 = i64.const 1
  return v0
  }
}
"#;

/// A second, content-distinct grant, so a handle that resolved to the wrong grant names another
/// digest.
const SRC_GRANT_B: &str = r#"
export 0 func "beta" 0
func () -> (i64) {
block 0 () {
  v0 = i64.const 2
  return v0
  }
}
"#;

fn verified(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// The digest of the module behind `h`, or `None` if `h` names none.
fn named(host: &Host, h: i32) -> Option<[u8; 32]> {
    host.spawn_module(h)
        .map(|m| temen_interp::module_digest(&m))
}

/// **The headline**, and the discriminating half: the thaw host re-grants the module at a *different*
/// index than the freeze host held it at. A binding that carried the index would come back pointing
/// at the wrong grant; carrying the digest makes it land on the right one.
#[test]
fn a_freezable_module_handle_survives_freeze_and_thaw_at_a_different_index() {
    let inst = instrument(SRC);
    let (a, b) = (verified(SRC_GRANT_A), verified(SRC_GRANT_B));

    let mut host = Host::new();
    host.grant_clock();
    let h = host.grant_durable_module(&a); // the freeze host's only grant: index 0
    let digest = temen_interp::module_digest(&a);
    assert_ne!(digest, temen_interp::module_digest(&b), "the grants differ");
    assert_eq!(named(&host, h), Some(digest));

    let win = init_durable_window(WINDOW, TEST_ARENA);
    let artifact =
        freeze(&inst, &win, &host).expect("an attested module no longer refuses a freeze");

    let mut thost = Host::new();
    thost.grant_clock();
    thost.grant_durable_module(&b); // index 0 on the thaw host
    thost.grant_durable_module(&a); // index 1 — where the artifact's digest must land
    restore(&artifact, &inst, &mut thost).expect("restore");

    assert_eq!(
        named(&thost, h),
        Some(digest),
        "the guest's handle value resolves to the module the artifact named, not to whatever grant \
         sits at the captured index"
    );
}

/// The authority seam, fail-closed: an artifact *names* a module, it never carries one. A host that
/// re-granted a different build has nothing to resolve against, and the restore refuses rather than
/// thawing a domain whose handle points at nothing.
#[test]
fn a_thaw_that_was_not_re_granted_the_module_fails_closed() {
    let inst = instrument(SRC);
    let a = verified(SRC_GRANT_A);

    let mut host = Host::new();
    host.grant_clock();
    host.grant_durable_module(&a);
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let artifact = freeze(&inst, &win, &host).expect("freeze");

    let mut thost = Host::new();
    thost.grant_clock();
    thost.grant_durable_module(&verified(SRC_GRANT_B)); // a different module entirely
    match restore(&artifact, &inst, &mut thost) {
        Err(RestoreError::ModuleUnresolved(_)) => {}
        other => panic!("expected ModuleUnresolved, got {other:?}"),
    }

    // And a host that re-granted it *non*-durably is the same refusal: the §4 attestation is a
    // compile-mode fact only the granting host knows, so an un-attested re-grant is not the module
    // the artifact asked for.
    let mut plain = Host::new();
    plain.grant_clock();
    plain.grant_module(&a);
    assert!(
        matches!(
            restore(&artifact, &inst, &mut plain),
            Err(RestoreError::ModuleUnresolved(_))
        ),
        "an un-attested re-grant does not satisfy a durable module handle"
    );
}

/// The other half of the conditional row: a grant the host never attested freezable is still
/// non-durable, so it still refuses the freeze and still drains.
#[test]
fn an_unattested_module_grant_still_refuses_the_freeze() {
    let inst = instrument(SRC);
    let mut host = Host::new();
    host.grant_clock();
    host.grant_module(&verified(SRC_GRANT_A)); // slot 1, no §4 attestation
    let win = init_durable_window(WINDOW, TEST_ARENA);
    match freeze(&inst, &win, &host) {
        Err(FreezeError::NonDurableHandle(h)) => assert_eq!(h.slot, 1),
        other => panic!("expected NonDurableHandle refusal, got {other:?}"),
    }

    assert_eq!(host.drain_non_durable().len(), 1, "the drain takes it");
    assert!(
        freeze(&inst, &win, &host).is_ok(),
        "and the drained domain is snapshottable again"
    );
}

// ---- #2941: a restore that refuses leaves its host as it found it. ----

/// `art` with `(tag, body)` appended: a section past every one the artifact holds.
fn with_section(art: &[u8], tag: u64, body: &[u8]) -> Vec<u8> {
    let mut out = art.to_vec();
    let mut put = |mut v: u64| loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        out.push(if v == 0 { b } else { b | 0x80 });
        if v == 0 {
            break;
        }
    };
    put(tag);
    put(body.len() as u64);
    out.extend_from_slice(body);
    out
}

/// A region backing a test factory makes, which counts itself while it lives.
struct Counted(std::sync::Mutex<Vec<u8>>);
static LIVE_BACKINGS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static MADE_BACKINGS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl temen_interp::SharedBacking for Counted {
    fn size(&self) -> u64 {
        self.0.lock().unwrap().len() as u64
    }
    fn read_byte(&self, off: u64) -> u8 {
        self.0.lock().unwrap()[off as usize]
    }
    fn write_byte(&self, off: u64, b: u8) {
        self.0.lock().unwrap()[off as usize] = b;
    }
    fn atomic(&self, _off: u64, _width: u32, _f: &mut dyn FnMut(u64) -> Option<u64>) -> u64 {
        0
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        LIVE_BACKINGS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// The factory: a working backing while `FAIL_FROM` allows, then a refusal.
static FAIL_FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

fn counted_backing(len: usize) -> Result<temen_interp::RegionBacking, i64> {
    use std::sync::atomic::Ordering::SeqCst;
    if MADE_BACKINGS.fetch_add(1, SeqCst) >= FAIL_FROM.load(SeqCst) {
        return Err(-12); // ENOMEM
    }
    LIVE_BACKINGS.fetch_add(1, SeqCst);
    Ok(std::sync::Arc::new(Counted(std::sync::Mutex::new(vec![
        0;
        len
    ]))))
}

/// **#2941 part 2.** A restore that refuses leaves its host as it found it, whichever step refuses,
/// and the same host then restores a good artifact and thaws it to the uninterrupted answer.
///
/// The artifact is a real freeze (the clock's saved 42 reloads on thaw: 142) whose domain also holds
/// a named capability, a budget node and two §13 regions. The refusals:
/// - in `decode`: a malformed late section (Section 13 empty; Section 14 with no badge). On `11ada7d`
///   restore had already re-granted the named capability, re-minted the budget node and pinned the
///   handles when it reached it;
/// - in `grant`, after the registrar and the budget hook have answered: the second region's backing
///   refused. The first, rebuilt and charged, is dropped, which hands its charge back.
///
/// After each, the host's footprint (what a restore writes that a freeze may not read back: host
/// procs, regions, pipes, budget nodes and its own node's charges, its registrar and hook) equals a
/// fresh host's, its residue and serve state are empty, and it re-freezes as a fresh host. The retry
/// on the same host needs the registrar and the hook the refused restore borrowed.
#[test]
fn a_refused_restore_leaves_the_host_as_it_found_it() {
    use std::sync::atomic::Ordering::SeqCst;
    let inst = instrument(SRC);
    let prots = |w: &[u8]| vec![temen_snapshot::PageProt::Rw; w.len() / 4096];
    let freeze_p = |w: &[u8], h: &Host| {
        temen_snapshot::freeze_with_prots(&inst, w, &prots(w), SIZE_LOG2, h).expect("freeze")
    };
    // A real freeze of a domain holding the clock, a named capability, a budget node and two regions.
    let mut fhost = Host::new();
    fhost.clock_ns = 42;
    let clk = fhost.grant_clock();
    let fs = fhost.grant_host_proc(HostProcGrant::new(
        ProcHandler::Sync(Box::new(|_op, _args, out, _mem, _| put_results(out, &[0]))),
        temen_interp::CapState::Stateless,
    ));
    fhost.register_cap_name("fs", fs);
    fhost.grant_budget_channel(7, 1 << 20, 3, -1);
    fhost.grant_shared_region(4096);
    fhost.grant_shared_region(4096);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fuel = 100_000u64;
    let (frozen, snapshot) = run_capture_reserved_with_host(
        &inst,
        0,
        &[Value::I32(clk)],
        &mut fuel,
        &win,
        SIZE_LOG2,
        &mut fhost,
    );
    assert_eq!(frozen, Ok(vec![Value::I64(0)]), "the freeze's placeholder");
    let artifact = freeze_p(&snapshot, &fhost);

    // The restoring host: its registrar and budget hook, which count the questions they answer.
    let asked = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let restoring = || {
        let mut h = Host::new();
        h.set_region_factory(counted_backing);
        let a = std::sync::Arc::clone(&asked);
        h.set_named_cap_registrar(Box::new(move |_name, _state, _payer| {
            a.fetch_add(1, SeqCst);
            Some(temen_interp::NamedCapGrant {
                grant: HostProcGrant::new(
                    ProcHandler::Sync(Box::new(|_op, _args, out, _mem, _| put_results(out, &[1]))),
                    temen_interp::CapState::Stateless,
                ),
                process: None,
            })
        }));
        let a = std::sync::Arc::clone(&asked);
        h.set_budget_thaw_hook(Box::new(move |carried| {
            a.fetch_add(1, SeqCst);
            Some(carried)
        }));
        h
    };
    let fresh = restoring();
    let fresh_art = freeze_p(&win, &fresh);
    let thaws = |h: &mut Host| {
        FAIL_FROM.store(usize::MAX, SeqCst);
        let mut w = restore(&artifact, &inst, h).expect("the good artifact restores");
        begin_thaw(&mut w, TEST_ARENA, 0);
        let clk = h.capture_durable_handles().expect("durable")[0].handle();
        let mut fuel = 100_000u64;
        let (r, _) = run_capture_reserved_with_host(
            &inst,
            0,
            &[Value::I32(clk)],
            &mut fuel,
            &w,
            SIZE_LOG2,
            h,
        );
        r
    };
    let mut control = restoring();
    assert_eq!(
        thaws(&mut control),
        Ok(vec![Value::I64(142)]),
        "the control"
    );

    let refusals: [(&str, Vec<u8>, usize, RestoreError); 3] = [
        (
            "an empty child table",
            with_section(&artifact, 13, &[0]),
            usize::MAX,
            RestoreError::Malformed,
        ),
        (
            "an end post with no badge",
            with_section(&artifact, 14, &[0, 0, 0]),
            usize::MAX,
            RestoreError::Malformed,
        ),
        (
            "the second region's backing, after the registrar and the hook",
            artifact.clone(),
            1,
            RestoreError::RegionRefused(-12),
        ),
    ];
    for (what, bent, fail_from, want) in refusals {
        let mut h = restoring();
        MADE_BACKINGS.store(0, SeqCst);
        LIVE_BACKINGS.store(0, SeqCst);
        FAIL_FROM.store(fail_from, SeqCst);
        asked.store(0, SeqCst);
        assert_eq!(restore(&bent, &inst, &mut h).err(), Some(want), "{what}");
        if fail_from == 1 {
            assert_eq!(
                asked.load(SeqCst),
                2,
                "{what}: the registrar and the hook answered first"
            );
            assert_eq!(
                MADE_BACKINGS.load(SeqCst),
                2,
                "{what}: the second backing was asked for"
            );
        }
        assert_eq!(
            LIVE_BACKINGS.load(SeqCst),
            0,
            "{what}: no backing outlives the refusal"
        );
        assert_eq!(h.restore_footprint(), fresh.restore_footprint(), "{what}");
        assert!(
            h.residue().is_empty() && h.serve() == temen_interp::Serve::default(),
            "{what}"
        );
        assert_eq!(
            freeze_p(&win, &h),
            fresh_art,
            "{what}: re-freezes as a fresh host"
        );
        assert_eq!(
            thaws(&mut h),
            Ok(vec![Value::I64(142)]),
            "{what}: then restores and thaws"
        );
    }
}

/// #3034 — a module with no shadow arena has no thaw residue, but a freeze writes its serve state
/// whenever its ticket counter moved, and a restore admits it by the same serve rules: the round trip
/// holds both ways (the codec's re-freeze is byte-identical). At `8e132d7` the pass refused any serve
/// state for an arena-less module.
#[test]
fn an_arena_less_domains_serve_state_round_trips() {
    let mut m = temen_text::parse_module(SRC_SERVER).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: None,
    });
    temen_verify::verify_module(&m).expect("verify");
    let m = std::sync::Arc::new(m);
    let win = vec![0u8; WINDOW];
    let mut host = Host::new();
    host.set_self_module(&m);
    host.svc_enqueue(0, 0, vec![41]).expect("a dispatch");
    let artifact = freeze(&m, &win, &host).expect("freeze with serve state");
    let mut rhost = Host::new();
    let rwin = restore(&artifact, &m, &mut rhost).expect("restore");
    assert_eq!(rhost.svc_state(), host.svc_state());
    assert_eq!(freeze(&m, &rwin, &rhost).expect("re-freeze"), artifact);
}

/// #3034 — the runtime's enqueue admits a dispatch with any argument count, and the serve loop
/// answers a wrong one `EINVAL`: a queue a run can freeze with, so a restore admits it, and the thaw
/// answers its caller as the uninterrupted run does. (At `8e132d7` the pass required the handler's
/// arity and refused the artifact.)
#[test]
fn a_dispatch_with_the_wrong_argument_count_rides_a_freeze_and_is_answered_einval() {
    let mut m = temen_text::parse_module(SRC_SERVE).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = std::sync::Arc::new(transform_module_assume_confined(&m).expect("transform"));
    let host = || {
        let mut h = Host::new();
        h.set_durable(true);
        h.set_self_module(&inst);
        let t = h
            .svc_enqueue(0, 0, Vec::new())
            .expect("enqueue admits any count");
        (h, t)
    };
    let einval = Some(Reply::Failed(-22));
    let (mut base, t) = host();
    let mut fuel = 1_000_000u64;
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let (want, _) =
        run_capture_reserved_with_host(&inst, 0, &[], &mut fuel, &win, SIZE_LOG2, &mut base);
    assert_eq!(base.svc_result(t), einval, "uninterrupted: answered EINVAL");

    let (mut fh, t) = host();
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fuel = 1_000_000u64;
    let (r, snap) =
        run_capture_reserved_with_host(&inst, 0, &[], &mut fuel, &win, SIZE_LOG2, &mut fh);
    assert!(r.is_ok(), "freeze returns a placeholder: {r:?}");
    let artifact = freeze(&inst, &snap, &fh).expect("freeze artifact");
    let mut rhost = Host::new();
    let mut twin = restore(&artifact, &inst, &mut rhost).expect("a queue a run froze with");
    rhost.set_durable(true);
    rhost.set_self_module(&inst);
    begin_thaw(&mut twin, TEST_ARENA, 0);
    let mut fuel = 1_000_000u64;
    let (thawed, _) =
        run_capture_reserved_with_host(&inst, 0, &[], &mut fuel, &twin, SIZE_LOG2, &mut rhost);
    assert_eq!(thawed, want, "the thaw ends as the uninterrupted run");
    assert_eq!(rhost.svc_result(t), einval, "thawed: answered EINVAL");
}

/// #3100 — a restore's §13 regions are bounded by the `channel` they are charged at their rebuild
/// (`region_cost`, past every ceiling: `Fits::Pool`), its windows by `mem`, each against its own
/// grant. Two one-page regions restore under exactly 8 KiB of `channel` and are refused one page
/// under, the host as it was; and a cut whose window fills its `mem` grant exactly restores with the
/// regions beside it.
#[test]
fn a_restores_regions_count_with_its_windows() {
    let inst = instrument(SRC);
    let mut fhost = Host::new();
    fhost.grant_shared_region(4096);
    fhost.grant_shared_region(4096);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let prots = vec![temen_snapshot::PageProt::Rw; WINDOW / 4096];
    let art =
        temen_snapshot::freeze_with_prots(&inst, &win, &prots, SIZE_LOG2, &fhost).expect("freeze");
    let regions = 2 * 4096u64;
    let restore = |mem: u64, channel: u64| {
        let mut h = Host::new();
        h.set_grant(mem as i64, channel as i64, -1, -1);
        let fresh = h.restore_footprint();
        let got = temen_snapshot::restore_layout(&art, &inst, &mut h).map(|_| ());
        (got, fresh == h.restore_footprint())
    };
    let w = WINDOW as u64;
    assert_eq!(
        restore(w, regions - 4096),
        (
            Err(RestoreError::WindowOverBudget {
                need: regions,
                room: regions - 4096
            }),
            true
        ),
        "a page of channel short"
    );
    assert_eq!(
        restore(w, regions).0,
        Ok(()),
        "exactly its mem and its channel"
    );
}
