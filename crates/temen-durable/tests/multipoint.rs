//! Multiple resume points in one function (DURABILITY.md §9, the `br_table` arms).

#[path = "support/rt.rs"]
mod rt;

use rt::TestHost;
use temen_durable::{
    begin_thaw, init_durable_window, read_state, read_thaw_state, transform_module_assume_confined,
    STATE_NORMAL,
};
use temen_ir::{Memory, Module};

const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 18;
const WINDOW: usize = 1 << SIZE_LOG2;

fn instrument(src: &str) -> Module {
    let freeze = TEST_ARENA
        .freeze_word()
        .expect("the arena holds the freeze word");
    let src = src.replace("FREEZE_WORD", &freeze.to_string());
    let mut m = temen_text::parse_module(&src).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("transform");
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

fn assert_resume_at_point(oracle: &str, freezable: &str, expected: i64) {
    let oracle = instrument(oracle);
    let freezable = instrument(freezable);

    let (baseline, _, _) = run(&oracle, 42, &init_durable_window(WINDOW, TEST_ARENA));
    assert_eq!(baseline, vec![expected], "oracle result");

    let (_, snapshot, clock_after) = run(&freezable, 42, &init_durable_window(WINDOW, TEST_ARENA));
    assert_ne!(
        read_state(&snapshot, TEST_ARENA),
        STATE_NORMAL,
        "the guest flipped the state word and unwound (did not complete normally)"
    );

    let mut win = snapshot.clone();
    begin_thaw(&mut win, TEST_ARENA, 0);
    let (thawed, final_win, _) = run(&freezable, clock_after, &win);
    assert_eq!(
        thawed, baseline,
        "thaw at the frozen resume point equals the oracle"
    );
    assert_eq!(
        read_thaw_state(&final_win, TEST_ARENA, 0),
        STATE_NORMAL,
        "thaw ends NORMAL"
    );
}

const ORACLE_2: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v3 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v4 = i64.add v2 v3
  return v4
  }
}
"#;

const FREEZE_AT_0: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v_a = i64.const FREEZE_WORD
  v_u = i32.const 1
  i32.store v_a v_u
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v3 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v4 = i64.add v2 v3
  return v4
  }
}
"#;

const FREEZE_AT_1: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v_a = i64.const FREEZE_WORD
  v_u = i32.const 1
  i32.store v_a v_u
  v3 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v4 = i64.add v2 v3
  return v4
  }
}
"#;

#[test]
fn resume_at_first_of_two_points() {
    assert_resume_at_point(ORACLE_2, FREEZE_AT_0, 85);
}

#[test]
fn resume_at_second_of_two_points() {
    assert_resume_at_point(ORACLE_2, FREEZE_AT_1, 85);
}

const ORACLE_3: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v3 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v4 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v5 = i64.const 10
  v6 = i64.const 100
  v7 = i64.mul v3 v5
  v8 = i64.mul v4 v6
  v9 = i64.add v2 v7
  v10 = i64.add v9 v8
  return v10
  }
}
"#;

const FREEZE_AT_2: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v3 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v_a = i64.const FREEZE_WORD
  v_u = i32.const 1
  i32.store v_a v_u
  v4 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v5 = i64.const 10
  v6 = i64.const 100
  v7 = i64.mul v3 v5
  v8 = i64.mul v4 v6
  v9 = i64.add v2 v7
  v10 = i64.add v9 v8
  return v10
  }
}
"#;

#[test]
fn resume_at_third_of_three_points() {
    assert_resume_at_point(ORACLE_3, FREEZE_AT_2, 4872);
}

const ORACLE_PROP: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call 1 (v0)
  v2 = call 2 (v0)
  v3 = i64.add v1 v2
  return v3
  }
}
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v3 = i64.const 1000
  v4 = i64.add v2 v3
  return v4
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

const FREEZE_PROP_AT_1: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call 1 (v0)
  v_a = i64.const FREEZE_WORD
  v_u = i32.const 1
  i32.store v_a v_u
  v2 = call 2 (v0)
  v3 = i64.add v1 v2
  return v3
  }
}
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v3 = i64.const 1000
  v4 = i64.add v2 v3
  return v4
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
fn resume_at_interior_propagated_point() {
    assert_resume_at_point(ORACLE_PROP, FREEZE_PROP_AT_1, 1086);
}
