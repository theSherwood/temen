//! The **mid-run freeze trigger** (DURABILITY.md §12, "freeze after N safepoints").

#[path = "support/rt.rs"]
mod rt;

use rt::{thaw_seed_from_harvest, TestHost};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use temen_durable::{
    arm_freeze_after, begin_thaw, init_durable_window, read_state, transform_module,
    STATE_UNWINDING,
};
use temen_ir::{Memory, Module};

const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 18;
const WINDOW: usize = 1 << SIZE_LOG2;

const SRC: &str = "memory 18 shadow 16448 65536\n\
    func (i32) -> (i64) {\n\
    block 0 (v0: i32) {\n\
    \x20 v1 = ref.func 1\n\
    \x20 v2 = i64.const 4096\n\
    \x20 v3 = cont.new v1 v2\n\
    \x20 v4 = call.cap 268435456 0 () -> (i64) v0 ()\n\
    \x20 v5 = i64.const 0\n\
    \x20 v6, v7 = cont.resume v3 v5\n\
    \x20 v8 = call.cap 268435456 0 () -> (i64) v0 ()\n\
    \x20 v9, v10 = cont.resume v3 v5\n\
    \x20 v11 = call.cap 268435456 0 () -> (i64) v0 ()\n\
    \x20 v12, v13 = cont.resume v3 v5\n\
    \x20 v14 = call.cap 268435456 0 () -> (i64) v0 ()\n\
    \x20 return v14\n\
      }\n\
    }\n\
    func (i64, i64) -> (i64) {\n\
    block 0 (v0: i64, v1: i64) {\n\
    \x20 v2 = i64.const 1\n\
    \x20 v3 = suspend v2\n\
    \x20 v4 = i64.const 2\n\
    \x20 v5 = suspend v4\n\
    \x20 v6 = i64.const 0\n\
    \x20 return v6\n\
      }\n\
    }\n";

fn instrument() -> Module {
    let mut m = temen_text::parse_module(SRC).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");
    inst
}

fn run_armed(n: i64) -> (u64, bool) {
    let inst = instrument();
    let calls = Arc::new(AtomicU64::new(0));
    let sink = Arc::clone(&calls);
    let mut host = TestHost::new();
    host.set_durable(true);
    let hf = host.grant_host_proc(move |_op, _args, _mem| {
        sink.fetch_add(1, Ordering::Relaxed);
        Ok(vec![0])
    });

    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_after(&mut win, TEST_ARENA, n);
    let (res, snap, _) = host.run_capture(&inst, 0, &[i64::from(hf)], 100_000, &win, SIZE_LOG2);
    assert!(res.is_ok(), "armed run trapped: {res:?}");
    (
        calls.load(Ordering::Relaxed),
        read_state(&snap, TEST_ARENA) == STATE_UNWINDING,
    )
}

#[test]
fn arming_freezes_mid_run_after_n_fiber_safepoints() {
    assert_eq!(run_armed(1), (1, true), "freeze at the 1st fiber safepoint");
    assert_eq!(
        run_armed(3),
        (2, true),
        "freeze at the 3rd (one more cycle)"
    );
    assert_eq!(run_armed(5), (3, true), "freeze at the 5th (last resume)");
}

#[test]
fn arming_past_the_last_safepoint_runs_to_completion() {
    assert_eq!(run_armed(99), (4, false), "no freeze; ran to completion");
}

#[test]
fn an_unarmed_durable_run_is_untouched() {
    let inst = instrument();
    let calls = Arc::new(AtomicU64::new(0));
    let sink = Arc::clone(&calls);
    let mut host = TestHost::new();
    host.set_durable(true);
    let hf = host.grant_host_proc(move |_op, _args, _mem| {
        sink.fetch_add(1, Ordering::Relaxed);
        Ok(vec![0])
    });
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let (res, snap, _) = host.run_capture(&inst, 0, &[i64::from(hf)], 100_000, &win, SIZE_LOG2);
    assert!(res.is_ok(), "unarmed durable run trapped: {res:?}");
    assert_eq!(calls.load(Ordering::Relaxed), 4, "ran to completion");
    assert_ne!(
        read_state(&snap, TEST_ARENA),
        STATE_UNWINDING,
        "never entered UNWINDING"
    );
}

const SRC_REDELIVERY: &str = "memory 18 shadow 16448 65536\n\
    func () -> (i64, i64) {\n\
    block 0 () {\n\
    \x20 v1 = ref.func 1\n\
    \x20 v2 = i64.const 4096\n\
    \x20 v3 = cont.new v1 v2\n\
    \x20 v5 = i64.const 0\n\
    \x20 v6, v7 = cont.resume v3 v5\n\
    \x20 v8 = i64.const 10\n\
    \x20 v9, v10 = cont.resume v3 v8\n\
    \x20 return v7 v10\n\
      }\n\
    }\n\
    func (i64, i64) -> (i64) {\n\
    block 0 (v0: i64, v1: i64) {\n\
    \x20 v2 = i64.const 1\n\
    \x20 v3 = suspend v2\n\
    \x20 v4 = i64.add v3 v2\n\
    \x20 v5 = suspend v4\n\
    \x20 v6 = i64.const 0\n\
    \x20 return v6\n\
      }\n\
    }\n";

#[test]
fn a_resume_of_a_parked_fiber_frozen_mid_delivery_continues_with_the_delivered_value() {
    let mut m = temen_text::parse_module(SRC_REDELIVERY).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    let mut fhost = TestHost::new();
    fhost.set_durable(true);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_after(&mut win, TEST_ARENA, 3);
    let (r, snap, out) = fhost.run_capture(&inst, 0, &[], 100_000, &win, SIZE_LOG2);
    assert!(r.is_ok(), "freeze returns a placeholder: {r:?}");
    assert_eq!(
        read_state(&snap, TEST_ARENA),
        STATE_UNWINDING,
        "froze at resume #2"
    );
    let harvest = out.freeze_harvest.as_ref().expect("freeze harvest");
    assert_eq!(harvest.fibers.len(), 1, "the in-flight fiber was captured");

    let mut thaw_win = snap;
    begin_thaw(&mut thaw_win, TEST_ARENA, 0);
    let mut thost = TestHost::new();
    thost.set_durable(true);
    thost.set_thaw(thaw_seed_from_harvest(harvest, TEST_ARENA));
    let (r, _, _) = thost.run_capture(&inst, 0, &[], 100_000, &thaw_win, SIZE_LOG2);
    assert_eq!(
        r,
        Ok(vec![1, 11]),
        "the thawed fiber continues with the re-delivered 10 (#1538)"
    );
}
