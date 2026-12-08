//! Multi-block CFGs: a suspend op in a non-entry block, across branches and loops.

#[path = "support/rt.rs"]
mod rt;

use rt::TestHost;
use temen_durable::{
    begin_thaw, init_durable_window, read_state, read_thaw_state, transform_module, write_state,
    STATE_NORMAL, STATE_UNWINDING,
};
use temen_ir::{Memory, Module};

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

fn run(inst: &Module, clock_ns: i64, window: &[u8]) -> (Vec<i64>, Vec<u8>, i64) {
    let mut host = TestHost::new();
    host.set_clock_ns(clock_ns);
    let clk = host.grant_clock();
    let (r, win, _) = host.run_capture(inst, 0, &[i64::from(clk)], 1_000_000, window, SIZE_LOG2);
    (r.expect("runs to completion"), win, host.clock_ns())
}

fn assert_roundtrips(src: &str, expected: i64) {
    let inst = instrument(src);

    let (baseline, _, _) = run(&inst, 42, &init_durable_window(WINDOW, TEST_ARENA));
    assert_eq!(baseline, vec![expected], "uninterrupted run");

    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let (_, snapshot, clock_after) = run(&inst, 42, &win);
    assert_eq!(
        read_state(&snapshot, TEST_ARENA),
        STATE_UNWINDING,
        "froze, did not complete"
    );

    let mut win = snapshot.clone();
    begin_thaw(&mut win, TEST_ARENA, 0);
    let (thawed, final_win, _) = run(&inst, clock_after, &win);
    assert_eq!(
        thawed, baseline,
        "thaw of a non-entry-block freeze equals the oracle"
    );
    assert_eq!(
        read_thaw_state(&final_win, TEST_ARENA, 0),
        STATE_NORMAL,
        "thaw ends NORMAL"
    );
}

const COND: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 1
  br_if v1 1(v0) 2(v0)
}
block 1 (v0: i32) {
  v2 = i32.const 0
  v3 = call.cap 2 0 (i32) -> (i64) v0 (v2)
  v4 = i64.const 100
  v5 = i64.add v3 v4
  return v5
}
block 2 (v0: i32) {
  v6 = i64.const 999
  return v6
  }
}
"#;

#[test]
fn suspend_in_conditional_branch_round_trips() {
    assert_roundtrips(COND, 142);
}

const LOOP: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v0: i32, v1: i64, v2: i64) {
  v3 = i32.const 0
  v4 = call.cap 2 0 (i32) -> (i64) v0 (v3)
  v5 = i64.add v1 v4
  v6 = i64.const 1
  v7 = i64.add v2 v6
  v8 = i64.const 3
  v9 = i64.lt_s v7 v8
  br_if v9 1(v0, v5, v7) 2(v5)
}
block 2 (v10: i64) {
  return v10
  }
}
"#;

#[test]
fn suspend_in_loop_body_round_trips() {
    assert_roundtrips(LOOP, 129);
}
