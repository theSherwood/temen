//! DURABILITY.md §13.4 — freezing a serving domain on `temen-runtime`.

#[path = "support/rt.rs"]
mod rt;

use rt::{decode_snap, svc_reply, TestHost};
use temen_durable::{
    arm_freeze_after, arm_freeze_on_quiesce, begin_thaw, init_durable_window, read_state,
    transform_module_assume_confined, write_state, STATE_UNWINDING,
};
use temen_ir::Memory;
use temen_kernel::SvcReply;

const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 17;
const WINDOW: usize = 1 << SIZE_LOG2;

const SRC_SERVING_HANDLER_FIBER: &str = r#"
memory 17
type 0 func (i64) -> (i64)
type 1 interface { bump: 0 }
export 0 interface "counter" 1 { bump: 1 }

func () -> (i64) {
block 0 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  return vn
  }
}

func (i64) -> (i64) {
block 0 (vx: i64) {
  vf = ref.func 2
  vsp = i64.const 4096
  vk = cont.new vf vsp
  vs, vv = cont.resume vk vx
  vone = i64.const 1
  vr = i64.add vx vone
  return vr
  }
}

func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  return vb
  }
}
"#;

#[test]
fn a_mid_handler_freeze_thaws_and_the_handler_replies() {
    let mut m = temen_text::parse_module(SRC_SERVING_HANDLER_FIBER).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    // Baseline (durable, NORMAL): the dispatch serves through the fiber-spinning handler.
    {
        let mut h = TestHost::new();
        h.set_durable(true);
        let t = h.svc_enqueue(0, 0, vec![41]);
        let (r, _, _) = h.run_capture(
            &inst,
            0,
            &[],
            1_000_000,
            &init_durable_window(WINDOW, TEST_ARENA),
            SIZE_LOG2,
        );
        assert_eq!(r, Ok(vec![1]), "one dispatch served");
        assert_eq!(
            svc_reply(&t),
            Some(SvcReply::Ok(vec![42])),
            "the handler's real reply"
        );
    }

    // Armed at the first fiber safepoint — the handler's own `cont.resume`.
    let mut h = TestHost::new();
    h.set_durable(true);
    let t = h.svc_enqueue(0, 0, vec![41]);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_after(&mut win, TEST_ARENA, 1);
    let (r, snap, out) = h.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
    assert!(r.is_ok(), "the freeze returns a placeholder: {r:?}");
    assert_eq!(
        read_state(&snap, TEST_ARENA),
        STATE_UNWINDING,
        "the cut was taken"
    );
    assert!(
        !matches!(svc_reply(&t), Some(SvcReply::Ok(_))),
        "no bogus Ok reply settled"
    );
    let art = decode_snap(&out);
    assert!(
        !art.serve_handlers.is_empty() || !art.fibers.is_empty(),
        "the unwound handler / fiber rides in the v56 artifact"
    );

    // Thaw from the captured v56 artifact.
    let mut h2 = TestHost::new();
    h2.set_durable(true);
    let (r_thaw, _, _) = h2
        .thaw_art(&inst, 0, &[], 1_000_000, art)
        .expect("thaw artifact");
    assert_eq!(r_thaw, Ok(vec![1]), "one dispatch served across the cut");
}

#[test]
fn the_serve_op_numbers_match_the_ir_abi() {
    assert_eq!(
        temen_durable::SVC_POLL_OP,
        temen_ir::durable_abi::SVC_POLL_OP
    );
    assert_eq!(
        temen_durable::SVC_WAIT_OP,
        temen_ir::durable_abi::SVC_WAIT_OP
    );
}

const SRC_SERVING_POLL: &str = r#"
memory 17
type 0 func (i64) -> (i64)
type 1 interface { bump: 0 }
export 0 interface "counter" 1 { bump: 1 }

func () -> (i64) {
block 0 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  vc = i64.const 65600
  vafter = i64.load vc
  vk = i64.const 1000
  vm = i64.mul vn vk
  vr = i64.add vm vafter
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vc = i64.const 65600
  i64.store vc vx
  vone = i64.const 1
  vr = i64.add vx vone
  return vr
  }
}
"#;

#[test]
fn a_domain_frozen_at_its_serve_point_thaws_and_drains_the_restored_queue() {
    let mut m = temen_text::parse_module(SRC_SERVING_POLL).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    {
        let mut h = TestHost::new();
        h.set_durable(true);
        let _ = h.svc_enqueue(0, 0, vec![41]);
        let (r, _, _) = h.run_capture(
            &inst,
            0,
            &[],
            1_000_000,
            &init_durable_window(WINDOW, TEST_ARENA),
            SIZE_LOG2,
        );
        assert_eq!(r, Ok(vec![1041]), "served*1000 + cell");
    }

    let snap = {
        let mut h = TestHost::new();
        h.set_durable(true);
        let t = h.svc_enqueue(0, 0, vec![41]);
        let mut win = init_durable_window(WINDOW, TEST_ARENA);
        write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
        let (r, snap, _) = h.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
        assert!(r.is_ok(), "freeze returns a placeholder: {r:?}");
        assert!(
            !matches!(svc_reply(&t), Some(SvcReply::Ok(_))),
            "the queue was not drained under UNWINDING"
        );
        assert_eq!(
            i64::from_le_bytes(snap[65600..65608].try_into().unwrap()),
            0,
            "the handler did not execute during the freeze"
        );
        snap
    };

    let mut h2 = TestHost::new();
    h2.set_durable(true);
    let t = h2.svc_enqueue(0, 0, vec![41]);
    let mut win = snap;
    begin_thaw(&mut win, TEST_ARENA, 0);
    let (r_thaw, _, _) = h2.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
    assert_eq!(
        r_thaw,
        Ok(vec![1041]),
        "the thawed drain serves the restored dispatch identically"
    );
    assert_eq!(
        svc_reply(&t),
        Some(SvcReply::Ok(vec![42])),
        "the completion cell filled on thaw"
    );
}

const SRC_IDLE_SERVER: &str = r#"
memory 17
type 0 func (i64) -> (i64)
type 1 interface { bump: 0 }
export 0 interface "counter" 1 { bump: 1 }

func () -> (i64) {
block 0 () {
  vz = i32.const 0
  vn = call.cap 4294967295 10 () -> (i64) vz ()
  vc = i64.const 65600
  vafter = i64.load vc
  vk = i64.const 1000
  vm = i64.mul vn vk
  vr = i64.add vm vafter
  return vr
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vc = i64.const 65600
  i64.store vc vx
  vone = i64.const 1
  vr = i64.add vx vone
  return vr
  }
}
"#;

#[test]
fn an_idle_server_freezes_on_quiesce_and_thaws_still_serving() {
    let mut m = temen_text::parse_module(SRC_IDLE_SERVER).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    let snap = {
        let mut h = TestHost::new();
        h.set_durable(true);
        let mut win = init_durable_window(WINDOW, TEST_ARENA);
        arm_freeze_on_quiesce(&mut win, TEST_ARENA);
        let (r, snap, _) = h.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
        assert!(r.is_ok(), "the idle server unwinds on quiesce: {r:?}");
        assert_eq!(read_state(&snap, TEST_ARENA), STATE_UNWINDING);
        snap
    };

    let mut h2 = TestHost::new();
    h2.set_durable(true);
    let ticket = h2.svc_enqueue(0, 0, vec![41]);
    let mut win = snap;
    begin_thaw(&mut win, TEST_ARENA, 0);
    let (r_thaw, _, _) = h2.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
    assert_eq!(
        r_thaw,
        Ok(vec![1041]),
        "the thawed server drains and serves the restored dispatch (served*1000 + cell)"
    );
    assert_eq!(
        svc_reply(&ticket),
        Some(SvcReply::Ok(vec![42])),
        "the handler's reply"
    );
}

const SRC_PARKED_HANDLER: &str = r#"
memory 17
type 0 func (i64) -> (i64)
type 1 interface { hold: 0, poke: 0 }
export 0 interface "latch" 1 { hold: 1, poke: 2 }

func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1(vz)
}
block 1 (vacc: i64) {
  vs = i32.const 0
  vn = call.cap 4294967295 10 () -> (i64) vs ()
  vacc2 = i64.add vacc vn
  vtwo = i64.const 2
  vmore = i64.lt_s vacc2 vtwo
  br_if vmore 1(vacc2) 2(vacc2)
}
block 2 (vr: i64) {
  return vr
  }
}

func (i64) -> (i64) {
block 0 (vx: i64) {
  vaddr = i64.const 66000
  vexp = i32.const 0
  vinf = i64.const -1
  vst = i32.atomic.wait vaddr vexp vinf
  vr = i64.const 100
  return vr
  }
}

func (i64) -> (i64) {
block 0 (vx: i64) {
  vaddr = i64.const 66000
  vone = i32.const 1
  i32.atomic.store vaddr vone
  vn = atomic.notify vaddr vone
  vr = i64.const 7
  return vr
  }
}
"#;

#[test]
fn a_parked_handler_freezes_and_its_thaw_replies() {
    let mut m = temen_text::parse_module(SRC_PARKED_HANDLER).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    // Uninterrupted: both queued; `hold` parks, `poke` wakes it, both reply.
    {
        let mut h = TestHost::new();
        h.set_durable(true);
        let t_hold = h.svc_enqueue(0, 0, vec![0]);
        let t_poke = h.svc_enqueue(0, 1, vec![0]);
        let (r, _, _) = h.run_capture(
            &inst,
            0,
            &[],
            1_000_000,
            &init_durable_window(WINDOW, TEST_ARENA),
            SIZE_LOG2,
        );
        assert_eq!(r, Ok(vec![2]), "two served");
        assert_eq!(
            (svc_reply(&t_hold), svc_reply(&t_poke)),
            (Some(SvcReply::Ok(vec![100])), Some(SvcReply::Ok(vec![7])))
        );
    }

    // Frozen with `hold` parked.
    let mut h = TestHost::new();
    h.set_durable(true);
    let _t_hold = h.svc_enqueue(0, 0, vec![0]);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_on_quiesce(&mut win, TEST_ARENA);
    let (r, snap, out) = h.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
    assert!(r.is_ok(), "the freeze returns a placeholder: {r:?}");
    assert_eq!(
        read_state(&snap, TEST_ARENA),
        STATE_UNWINDING,
        "the cut was taken"
    );
    let art = decode_snap(&out);
    assert!(
        !art.serve_handlers.is_empty(),
        "the parked handler rides in the v56 artifact"
    );

    // `poke` arrives; the thaw resumes `hold` in `parked_serves`, and `poke` wakes it.
    let mut h2 = TestHost::new();
    h2.set_durable(true);
    let t_poke = h2.svc_enqueue(0, 1, vec![0]);
    let (r, _, _) = h2
        .thaw_art(&inst, 0, &[], 1_000_000, art)
        .expect("thaw artifact");
    assert_eq!(r, Ok(vec![2]), "two served across the cut");
    assert_eq!(svc_reply(&t_poke), Some(SvcReply::Ok(vec![7])));
}
