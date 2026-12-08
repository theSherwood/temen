//! #1300 Phase 2 (item 3) — **scalar conversions in a may-suspend prefix** freeze/thaw on
//! `temen-runtime`.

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

const CONVERTING_PREFIX: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32)
{
  vc = i32.const 7
  v1 = i64.extend_i32_u vc
  v2 = i32.wrap_i64 v1
  v3 = f64.convert_i32_s v2
  v4 = f32.demote_f64 v3
  v5 = i32.trunc_sat_f32_s v4
  v6 = i64.extend_i32_s v5
  v7 = f64.convert_i64_u v6
  v8 = i64.trunc_f64_s v7
  v9 = i64.reinterpret_f64 v7
  v10 = f64.reinterpret_i64 v9
  v11 = i64.trunc_f64_u v10
  vz = i32.const 0
  vclk = call.cap 2 0 (i32) -> (i64) v0 (vz)
  vsum = i64.add vclk v11
  vsum2 = i64.add vsum v8
  return vsum2
  }
}
"#;

#[test]
fn a_converting_prefix_survives_freeze_and_thaw() {
    let inst = instrument(CONVERTING_PREFIX);
    let (baseline, _) = run(&inst, 42, &init_durable_window(WINDOW, TEST_ARENA));
    let baseline = baseline.expect("baseline runs to completion");
    assert_eq!(baseline, vec![42 + 7 + 7], "baseline: clock + 7 + 7");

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
