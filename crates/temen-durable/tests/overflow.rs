//! The shadow stack traps on overflow instead of corrupting guest memory (R9 / §12.7).

#[path = "support/rt.rs"]
mod rt;

use rt::TestHost;
use temen_durable::{
    init_durable_window, transform_module, write_state, DEFAULT_SHADOW_STRIDE, STATE_UNWINDING,
};
use temen_ir::durable_abi::ShadowArena;
use temen_ir::{Memory, Module};
use temen_kernel::Trap;

const TEST_ARENA: ShadowArena = ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 18;
const WINDOW: usize = 1 << SIZE_LOG2;

const LEAF: &str = r#"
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

fn instrument() -> Module {
    instrument_in(TEST_ARENA)
}

fn instrument_in(arena: ShadowArena) -> Module {
    let mut m = temen_text::parse_module(LEAF).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(arena),
    });
    let inst = transform_module(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");
    inst
}

fn freeze_with_sp(inst: &Module, sp: u64) -> Result<Vec<i64>, Trap> {
    let arena = inst.memory.and_then(|m| m.shadow).expect("an arena");
    let mut win = init_durable_window(WINDOW, arena);
    write_state(&mut win, arena, STATE_UNWINDING);
    win[arena.region_base(0) as usize..arena.region_base(0) as usize + 8]
        .copy_from_slice(&sp.to_le_bytes());
    let mut host = TestHost::new();
    host.set_clock_ns(42);
    let clk = host.grant_clock();
    let (r, _, _) = host.run_capture(inst, 0, &[i64::from(clk)], 1_000_000, &win, SIZE_LOG2);
    r
}

#[test]
fn shadow_overflow_traps_instead_of_corrupting() {
    let inst = instrument();

    assert!(
        freeze_with_sp(&inst, TEST_ARENA.end - 8).is_err(),
        "a push past the reserve traps, never writes guest memory"
    );

    assert!(
        freeze_with_sp(&inst, TEST_ARENA.frame_base(0)).is_ok(),
        "a freeze that fits within the reserve still works"
    );
}

#[test]
fn shadow_overflow_into_the_next_context_traps() {
    let inst = instrument();
    let region_end = TEST_ARENA.region_base(0) + DEFAULT_SHADOW_STRIDE;
    assert_eq!(region_end, TEST_ARENA.region_base(1));
    assert!(region_end < TEST_ARENA.end);
    assert!(
        freeze_with_sp(&inst, region_end - 8).is_err(),
        "a push past the context's region traps, never writes the next context's frames"
    );
    assert!(
        freeze_with_sp(&inst, region_end - 64).is_ok(),
        "a frame that still fits in the region pushes"
    );
}

#[test]
fn the_bound_is_the_declared_stride() {
    let wide = ShadowArena {
        stride: 4 * DEFAULT_SHADOW_STRIDE,
        ..ShadowArena::new(16448, 16448 + 3 * 4 * DEFAULT_SHADOW_STRIDE)
    };
    let inst = instrument_in(wide);
    let region_end = wide.region_base(1);
    assert!(
        freeze_with_sp(&inst, wide.region_base(0) + 2 * DEFAULT_SHADOW_STRIDE).is_ok(),
        "a push past a default region but inside the declared one fits"
    );
    assert!(
        freeze_with_sp(&inst, region_end - 8).is_err(),
        "a push past the declared region traps"
    );
}
