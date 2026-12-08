//! A memory-using durable guest round-trips through the **confined** path (R9 / §12.7).

#[path = "support/rt.rs"]
mod rt;

use rt::TestHost;
use temen_durable::{
    begin_thaw, init_durable_window, read_state, read_thaw_state, transform_module,
    transform_module_assume_confined, write_state, TransformError, STATE_NORMAL, STATE_UNWINDING,
};
use temen_ir::{Memory, Module};

const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 18;
const WINDOW: usize = 1 << SIZE_LOG2;

fn module(src: &str) -> Module {
    let mut m = temen_text::parse_module(src).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    m
}

fn run(inst: &Module, clock_ns: i64, window: &[u8]) -> (Vec<i64>, Vec<u8>) {
    let mut host = TestHost::new();
    host.set_clock_ns(clock_ns);
    let clk = host.grant_clock();
    let (r, win, _) = host.run_capture(inst, 0, &[i64::from(clk)], 1_000_000, window, SIZE_LOG2);
    (r.expect("runs to completion"), win)
}

fn guest_src() -> String {
    format!(
        "func (i32) -> (i64) {{\n\
block 0 (v0: i32) {{\n\
  v1 = i64.const {addr}\n\
  v2 = i64.const 77\n\
  i64.store v1 v2\n\
  v3 = i32.const 0\n\
  v4 = call.cap 2 0 (i32) -> (i64) v0 (v3)\n\
  v5 = i64.load v1\n\
  v6 = i64.add v4 v5\n\
  return v6\n\
  }}\n\
}}\n",
        addr = TEST_ARENA.end
    )
}

#[test]
fn guest_memory_survives_freeze_thaw_via_confined_path() {
    let m = module(&guest_src());
    let inst = transform_module_assume_confined(&m).expect("confined transform");
    temen_verify::verify_module(&inst).expect("instrumented IR must verify");

    let (baseline, _) = run(&inst, 42, &init_durable_window(WINDOW, TEST_ARENA));
    assert_eq!(baseline, vec![119], "42 + stored 77");

    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let (_, snapshot) = run(&inst, 42, &win);
    assert_eq!(
        read_state(&snapshot, TEST_ARENA),
        STATE_UNWINDING,
        "froze, did not complete"
    );

    let mut win = snapshot.clone();
    begin_thaw(&mut win, TEST_ARENA, 0);
    let (thawed, final_win) = run(&inst, 0, &win);
    assert_eq!(
        thawed, baseline,
        "guest memory + durable state round-tripped"
    );
    assert_eq!(
        read_thaw_state(&final_win, TEST_ARENA, 0),
        STATE_NORMAL,
        "thaw ends NORMAL"
    );
}

#[test]
fn strict_path_rejects_the_same_memory_using_guest() {
    let m = module(&guest_src());
    assert_eq!(transform_module(&m), Err(TransformError::GuestUsesMemory));
}

#[test]
fn a_module_that_declares_no_arena_is_refused() {
    let mut m = temen_text::parse_module(
        "func (i32) -> (i64) {\nblock 0 (v0: i32) {\n  v1 = i32.const 0\n  v2 = call.cap 2 0 (i32) -> (i64) v0 (v1)\n  return v2\n  }\n}\n",
    )
    .unwrap();
    m.memory = Some(Memory {
        size_log2: 12,
        shadow: None,
    });
    assert_eq!(transform_module(&m), Err(TransformError::NoShadowArena));
}
