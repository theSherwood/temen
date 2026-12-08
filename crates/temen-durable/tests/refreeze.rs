//! A thawed frame is a live frame (#1768).

#[path = "support/rt.rs"]
mod rt;

use rt::TestHost;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use temen_durable::{
    begin_thaw, init_durable_window, read_state, transform_module, STATE_UNWINDING,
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
  v1 = call 1 (v0)
  v2 = i64.const 1000
  v3 = i64.add v1 v2
  return v3
  }
}
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = call.cap 268435456 0 () -> (i64) v0 ()
  v2 = call.cap 268435456 0 () -> (i64) v0 ()
  v3 = i64.add v1 v2
  return v3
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

fn run(
    inst: &temen_ir::Module,
    made: i64,
    freeze_on: Option<i64>,
    win: &[u8],
) -> (Result<Vec<i64>, Trap>, Vec<u8>) {
    let mut host = TestHost::new();
    host.set_durable(true);
    let calls = Arc::new(AtomicI64::new(0));
    let hf = host.grant_host_proc(move |_op, _args, mem| {
        let n = calls.fetch_add(1, Ordering::Relaxed) + 1;
        if Some(n) == freeze_on {
            let mem = mem.expect("a window");
            let word = TEST_ARENA
                .freeze_word()
                .expect("the module declares its arena");
            mem.write_bytes(word, &STATE_UNWINDING.to_le_bytes())
                .expect("the freeze word is mapped");
        }
        Ok(vec![made + n])
    });
    let (r, snap, _) = host.run_capture(inst, 0, &[i64::from(hf)], 100_000, win, SIZE_LOG2);
    (r, snap)
}

#[test]
fn a_freeze_beneath_a_thaws_reissued_call_unwinds_the_caller_again() {
    let inst = module();
    let (baseline, _) = run(&inst, 0, None, &init_durable_window(WINDOW, TEST_ARENA));
    assert_eq!(baseline, Ok(vec![1003]), "1000 + 1 + 2");

    let (r, first) = run(&inst, 0, Some(1), &init_durable_window(WINDOW, TEST_ARENA));
    assert_eq!(r, Ok(vec![0]), "the first freeze unwinds both frames");
    assert_eq!(read_state(&first, TEST_ARENA), STATE_UNWINDING);

    let mut win = first.clone();
    begin_thaw(&mut win, TEST_ARENA, 0);
    let (r, second) = run(&inst, 1, Some(1), &win);
    assert_eq!(
        r,
        Ok(vec![0]),
        "the second freeze unwinds `outer` again, not runs it on with `inner`'s placeholder"
    );
    assert_eq!(read_state(&second, TEST_ARENA), STATE_UNWINDING);

    let mut win = second;
    begin_thaw(&mut win, TEST_ARENA, 0);
    let (r, _) = run(&inst, 2, None, &win);
    assert_eq!(
        r, baseline,
        "the second artifact thaws to the uninterrupted run"
    );
}
