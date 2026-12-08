//! Phase-1 go/no-go: a frozen domain round-trips on `temen-runtime`.
//!
//! The property (DURABILITY.md §7, §12.6):
//!
//! > freeze → serialize window → restore → thaw → run-to-end  ≡  uninterrupted run

#[path = "support/rt.rs"]
mod rt;

use rt::TestHost;
use temen_durable::{
    begin_thaw, init_durable_window, read_state, transform_module, write_state, STATE_UNWINDING,
};
use temen_ir::Memory;

/// The arena every durable test module declares: the pre-#1503 fixed placement `[guard+64, 1<<16)`.
const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 18; // 256 KiB window, fully mapped (reserved == mapped)
const WINDOW: usize = 1 << SIZE_LOG2;

// A guest that calls Clock.now (the may-suspend `call.cap`) and then *uses the result*
// after the call — so a buggy thaw that re-issued the call instead of reloading the
// saved value would be observable.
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

fn module() -> temen_ir::Module {
    let mut m = temen_text::parse_module(SRC).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    transform_module(&m).expect("transform")
}

#[test]
fn freeze_serialize_restore_thaw_equals_uninterrupted_run() {
    let inst = module();
    temen_verify::verify_module(&inst).expect("verify");

    // ---- Baseline: the uninterrupted run (the oracle). Clock seeded at 42. ----
    let mut host = TestHost::new();
    host.set_clock_ns(42);
    let clk = host.grant_clock();
    let (baseline, _, _) = host.run_capture(
        &inst,
        0,
        &[i64::from(clk)],
        100_000,
        &init_durable_window(WINDOW, TEST_ARENA),
        SIZE_LOG2,
    );
    assert_eq!(baseline, Ok(vec![142]), "uninterrupted: 42 + 100");

    // ---- Freeze: seed UNWINDING; the poll after the call unwinds out to the host. ----
    let mut host = TestHost::new();
    host.set_clock_ns(42);
    let clk = host.grant_clock();
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let (frozen, snapshot, _) =
        host.run_capture(&inst, 0, &[i64::from(clk)], 100_000, &win, SIZE_LOG2);
    assert_eq!(frozen, Ok(vec![0]), "freeze returns a placeholder");
    assert_eq!(
        read_state(&snapshot, TEST_ARENA),
        STATE_UNWINDING,
        "state word is still UNWINDING in the artifact (the stack unwound, not completed)"
    );

    // ---- Restore + thaw: a FRESH host (clock defaults to 0). ----
    let mut win = snapshot.clone();
    begin_thaw(&mut win, TEST_ARENA, 0);
    let mut host = TestHost::new();
    let clk = host.grant_clock();
    let (thawed, _, _) = host.run_capture(&inst, 0, &[i64::from(clk)], 100_000, &win, SIZE_LOG2);

    assert_eq!(
        thawed, baseline,
        "thawed run is bytewise-equivalent to the uninterrupted run"
    );
    assert_eq!(
        thawed,
        Ok(vec![142]),
        "the saved cap result (42) was reloaded, not re-issued (which would give 100)"
    );
}

#[test]
fn normal_run_of_instrumented_module_matches_unmodified_behavior() {
    let inst = module();
    let mut host = TestHost::new();
    host.set_clock_ns(7);
    let clk = host.grant_clock();
    let (r, _, _) = host.run_capture(
        &inst,
        0,
        &[i64::from(clk)],
        100_000,
        &init_durable_window(WINDOW, TEST_ARENA),
        SIZE_LOG2,
    );
    assert_eq!(r, Ok(vec![107]), "7 + 100, instrumentation inert");
}
