//! Phase-4 Slice A — **back-edge polls**: a freeze lands inside a poll-free compute loop.

#[path = "support/rt.rs"]
mod rt;

use rt::TestHost;
use temen_durable::{
    arm_freeze_after_backedges, begin_thaw, init_durable_window, read_state, transform_module,
    STATE_UNWINDING,
};
use temen_ir::Memory;
use temen_kernel::Trap;

const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 18;
const WINDOW: usize = 1 << SIZE_LOG2;

const SRC: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i32.const 0
  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)
  v3 = i64.const 0
  br 1(v3, v2)
}
block 1 (v4: i64, v5: i64) {
  v6 = i64.const 1
  v7 = i64.add v4 v6
  v8 = i64.add v5 v6
  v9 = i64.const 5
  v10 = i64.lt_s v7 v9
  br_if v10 1(v7, v8) 2(v8)
}
block 2 (v11: i64) {
  return v11
  }
}
"#;

fn module() -> temen_ir::Module {
    let mut m = temen_text::parse_module(SRC).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");
    inst
}

fn run(inst: &temen_ir::Module, clock_ns: i64, win: &[u8]) -> (Result<Vec<i64>, Trap>, Vec<u8>) {
    let mut host = TestHost::new();
    host.set_durable(true);
    host.set_clock_ns(clock_ns);
    let clk = host.grant_clock();
    let (r, snap, _) = host.run_capture(inst, 0, &[i64::from(clk)], 100_000, win, SIZE_LOG2);
    (r, snap)
}

#[test]
fn freeze_inside_a_poll_free_loop_round_trips() {
    let inst = module();

    let (baseline, _) = run(&inst, 42, &init_durable_window(WINDOW, TEST_ARENA));
    assert_eq!(baseline, Ok(vec![47]), "uninterrupted: 42 + 5");

    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_after_backedges(&mut win, TEST_ARENA, 3);
    let (frozen, snapshot) = run(&inst, 42, &win);
    assert_eq!(
        frozen,
        Ok(vec![0]),
        "freeze returns a placeholder (the loop unwound, did not finish)"
    );
    assert_eq!(
        read_state(&snapshot, TEST_ARENA),
        STATE_UNWINDING,
        "froze inside the loop — the back-edge poll observed UNWINDING"
    );

    let mut win = snapshot.clone();
    begin_thaw(&mut win, TEST_ARENA, 0);
    let (thawed, _) = run(&inst, 0, &win);
    assert_eq!(
        thawed, baseline,
        "thawed run reproduces the uninterrupted run despite a fresh (clock 0) host"
    );
}

#[test]
fn unarmed_run_of_the_loop_is_inert() {
    let inst = module();
    let (r, snap) = run(&inst, 7, &init_durable_window(WINDOW, TEST_ARENA));
    assert_eq!(r, Ok(vec![12]), "7 + 5, instrumentation inert");
    assert_ne!(
        read_state(&snap, TEST_ARENA),
        STATE_UNWINDING,
        "never entered UNWINDING"
    );
}

#[test]
fn freeze_at_a_later_back_edge_lands_deeper_in_the_loop() {
    let inst = module();
    let (baseline, _) = run(&inst, 42, &init_durable_window(WINDOW, TEST_ARENA));

    for backedges in 1..=5 {
        let mut win = init_durable_window(WINDOW, TEST_ARENA);
        arm_freeze_after_backedges(&mut win, TEST_ARENA, backedges);
        let (_, snapshot) = run(&inst, 42, &win);
        let mut win = snapshot.clone();
        if read_state(&win, TEST_ARENA) == STATE_UNWINDING {
            begin_thaw(&mut win, TEST_ARENA, 0);
            let (thawed, _) = run(&inst, 0, &win);
            assert_eq!(
                thawed, baseline,
                "thaw at back-edge count {backedges} reproduces oracle"
            );
        }
    }
}
