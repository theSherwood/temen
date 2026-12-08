//! #1300 Phase 2 — a **`call.import`** is a suspend point exactly like `call.cap`.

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
    let _clk = host.grant_clock();
    let (r, win, _) = host.run_capture(inst, 0, &[], 1_000_000, window, SIZE_LOG2);
    (r, win)
}

const IMPORT_LEAF: &str = r#"
import 0 "clock" (i32) -> (i64)
func () -> (i64) {
block 0 ()
{
  v1 = i64.const 10
  vz = i32.const 0
  vclk = call.import 0 (vz)
  vsum = i64.add vclk v1
  return vsum
  }
}
"#;

#[test]
fn a_call_import_suspend_point_reloads_its_result_on_thaw() {
    let inst = instrument(IMPORT_LEAF);
    let (baseline, _) = run(&inst, 42, &init_durable_window(WINDOW, TEST_ARENA));
    let baseline = baseline.expect("baseline runs to completion");
    assert_eq!(baseline, vec![52], "baseline: clock + 10");

    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let (frozen, snapshot) = run(&inst, 42, &win);
    assert!(frozen.is_ok(), "freeze returns a placeholder, not a trap");
    assert_eq!(read_state(&snapshot, TEST_ARENA), STATE_UNWINDING);

    let mut win = snapshot.clone();
    begin_thaw(&mut win, TEST_ARENA, 0);
    let (thawed, final_win) = run(&inst, 0, &win);
    assert_eq!(thawed, Ok(baseline), "thaw equals the uninterrupted run");
    assert_eq!(read_thaw_state(&final_win, TEST_ARENA, 0), STATE_NORMAL);
}
