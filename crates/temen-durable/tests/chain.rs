//! Multi-frame call-chain freeze/thaw on `temen-runtime` (DURABILITY.md §12.7, R8).

#[path = "support/rt.rs"]
mod rt;

use rt::TestHost;
use temen_durable::{
    begin_thaw, init_durable_window, read_state, read_thaw_state, transform_module, write_state,
    STATE_NORMAL, STATE_UNWINDING,
};
use temen_ir::{Memory, Module};
use temen_kernel::Trap;

const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 18;
const WINDOW: usize = 1 << SIZE_LOG2;

fn instrument(src: &str) -> Module {
    let mut m = temen_text::parse_module(src).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("instrumented IR must verify");
    inst
}

fn run(inst: &Module, clock_ns: i64, window: &[u8]) -> (Result<Vec<i64>, Trap>, Vec<u8>) {
    let mut host = TestHost::new();
    host.set_clock_ns(clock_ns);
    let clk = host.grant_clock();
    let (r, win, _) = host.run_capture(inst, 0, &[i64::from(clk)], 1_000_000, window, SIZE_LOG2);
    (r, win)
}

fn assert_roundtrips(inst: &Module) -> Vec<i64> {
    let (baseline, _) = run(inst, 42, &init_durable_window(WINDOW, TEST_ARENA));
    let baseline = baseline.expect("baseline runs to completion");

    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let (frozen, snapshot) = run(inst, 42, &win);
    assert!(frozen.is_ok(), "freeze returns a placeholder, not a trap");
    assert_eq!(
        read_state(&snapshot, TEST_ARENA),
        STATE_UNWINDING,
        "artifact is still UNWINDING (the whole chain unwound, none completed)"
    );

    let mut win = snapshot.clone();
    begin_thaw(&mut win, TEST_ARENA, 0);
    let (thawed, final_win) = run(inst, 0, &win);
    assert_eq!(
        thawed,
        Ok(baseline.clone()),
        "thaw equals the uninterrupted run"
    );
    assert_eq!(
        read_thaw_state(&final_win, TEST_ARENA, 0),
        STATE_NORMAL,
        "the deepest frame flipped the state back to NORMAL exactly once"
    );
    baseline
}

const DEAD_VALUES: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 10
  v2 = i64.const 20
  v3 = i64.const 30
  v4 = i32.const 0
  v5 = call.cap 2 0 (i32) -> (i64) v0 (v4)
  v6 = i64.add v5 v1
  return v6
  }
}
"#;

#[test]
fn dead_values_across_cap_call_are_dropped() {
    let inst = instrument(DEAD_VALUES);
    assert_eq!(
        assert_roundtrips(&inst),
        vec![52],
        "42 + 10; dead consts dropped"
    );
}

const TWO_LEVEL: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call 1 (v0)
  v2 = i64.const 1000
  v3 = i64.add v1 v2
  return v3
  }
}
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

#[test]
fn two_level_chain_round_trips() {
    let inst = instrument(TWO_LEVEL);
    assert_eq!(assert_roundtrips(&inst), vec![1142], "1000 + (100 + 42)");
}

const THREE_LEVEL: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call 1 (v0)
  v2 = i64.const 300
  v3 = i64.add v1 v2
  return v3
  }
}
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call 2 (v0)
  v2 = i64.const 20
  v3 = i64.add v1 v2
  return v3
  }
}
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v3 = i64.const 1
  v4 = i64.add v2 v3
  return v4
  }
}
"#;

#[test]
fn three_level_chain_round_trips() {
    let inst = instrument(THREE_LEVEL);
    assert_eq!(assert_roundtrips(&inst), vec![363], "42 + 1 + 20 + 300");
}

const LIVE_ACROSS_CALL: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 7
  v2 = call 1 (v0)
  v3 = i64.add v1 v1
  v4 = i64.add v2 v3
  return v4
  }
}
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v3 = i64.const 5
  v4 = i64.add v2 v3
  return v4
  }
}
"#;

#[test]
fn live_value_across_propagated_call_survives() {
    let inst = instrument(LIVE_ACROSS_CALL);
    assert_eq!(assert_roundtrips(&inst), vec![61], "(42+5) + (7+7)");
}
