//! **#1584 — a parked child must not veto its parent's freeze.**

#[path = "support/rt.rs"]
mod rt;

use rt::{thaw_seed_from_harvest, TestHost};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use temen_durable::{
    arm_freeze_after_backedges, arm_freeze_on_quiesce, begin_thaw, init_durable_window,
    transform_module_assume_confined, write_state, STATE_UNWINDING,
};
use temen_ir::Memory;
use temen_kernel::{DomainControl, Trap};
use temen_runtime::DurableFreezeHarvest;

const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);
const SIZE_LOG2: u8 = 17;
const WINDOW: usize = 1 << SIZE_LOG2;

type Inst = Arc<temen_ir::Module>;

fn instrumented(src: &str) -> Inst {
    let mut m = temen_text::parse_module(src).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = Arc::new(transform_module_assume_confined(&m).expect("transform"));
    temen_verify::verify_module(&inst).expect("verify");
    inst
}

const SRC_FUTEX_PARKED_ROOT: &str = r#"
memory 17
func () -> (i64) {
block 0 () {
  vaddr = i64.const 66000
  vexp = i32.const 0
  vinf = i64.const -1
  vst = i32.atomic.wait vaddr vexp vinf
  vst64 = i64.extend_i32_u vst
  vk = i64.const 1000
  vr = i64.add vk vst64
  return vr
  }
}
"#;

#[test]
fn a_futex_parked_vcpu_does_not_veto_its_owners_freeze() {
    let inst = instrumented(SRC_FUTEX_PARKED_ROOT);
    let mut h = TestHost::new();
    h.set_durable(true);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_on_quiesce(&mut win, TEST_ARENA);
    let (r, snap, _) = h.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
    assert_eq!(
        r,
        Ok(vec![0]),
        "the owner asked for a freeze and must get one — the unwind return, not a result"
    );

    let mut h2 = TestHost::new();
    h2.set_durable(true);
    let mut win2 = snap.clone();
    win2[66000..66004].copy_from_slice(&1i32.to_le_bytes());
    begin_thaw(&mut win2, TEST_ARENA, 0);
    let (r2, _, _) = h2.run_capture(&inst, 0, &[], 1_000_000, &win2, SIZE_LOG2);
    assert_eq!(
        r2,
        Ok(vec![1001]),
        "the thawed root re-issues its wait and sees the changed word (1000 + NOT_EQUAL)"
    );
}

#[test]
fn a_heap_pointer_neither_arms_nor_is_changed_by_the_quiesce_flag() {
    let brk = (temen_ir::POWERBOX_NULL_GUARD + temen_ir::POWERBOX_HEAP_BRK) as usize;
    let heap = 0x2_0010u64.to_le_bytes();

    let inst = instrumented(SRC_FUTEX_PARKED_ROOT);
    let mut h = TestHost::new();
    h.set_durable(true);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    win[brk..brk + 8].copy_from_slice(&heap);
    let (r, _, _) = h.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
    assert!(
        matches!(r, Err(Trap::ThreadFault)),
        "no one armed a freeze: {r:?}"
    );

    let mut m = temen_text::parse_module(SRC_FUTEX_PARKED_ROOT).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: None,
    });
    let mut h = TestHost::new();
    let mut plain = vec![0u8; WINDOW];
    plain[brk..brk + 8].copy_from_slice(&heap);
    plain[TEST_ARENA.quiesce_flag().expect("an arena's flag") as usize] = b'm';
    let (r, _, _) = h.run_capture(&m, 0, &[], 1_000_000, &plain, SIZE_LOG2);
    assert!(
        matches!(r, Err(Trap::ThreadFault)),
        "a plain run deadlocks: {r:?}"
    );

    arm_freeze_on_quiesce(&mut win, TEST_ARENA);
    assert_eq!(
        win[brk..brk + 8],
        heap,
        "arming leaves the heap pointer alone"
    );
}

const SRC_JOIN_ON_A_FUTEX_PARKED_CHILD: &str = r#"
memory 17
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
  vr_st, vr = thread.join vt
  vk = i64.const 2000
  vs = i64.add vk vr
  return vs
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vaddr = i64.const 66000
  vexp = i32.const 0
  vinf = i64.const -1
  vst = i32.atomic.wait vaddr vexp vinf
  vst64 = i64.extend_i32_u vst
  vk = i64.const 100
  vr = i64.mul vst64 vk
  return vr
  }
}
"#;

#[test]
fn a_join_parked_root_takes_the_freeze_its_child_was_re_admitted_for() {
    let inst = instrumented(SRC_JOIN_ON_A_FUTEX_PARKED_CHILD);
    let mut h = TestHost::new();
    h.set_durable(true);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_on_quiesce(&mut win, TEST_ARENA);
    let (r, snap, out) = h.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
    assert_eq!(
        r,
        Ok(vec![0]),
        "both vCPUs unwind: the root must not run through the freeze on its child's coat-tails"
    );
    let harvest = out.freeze_harvest.as_ref().expect("freeze harvest");
    assert_eq!(
        harvest.threads.len(),
        1,
        "the child recorded its re-attach residue"
    );

    let mut h2 = TestHost::new();
    h2.set_durable(true);
    h2.set_thaw(thaw_seed_from_harvest(harvest, TEST_ARENA));
    let mut win2 = snap.clone();
    win2[66000..66004].copy_from_slice(&1i32.to_le_bytes());
    begin_thaw(&mut win2, TEST_ARENA, 0);
    let (r2, _, _) = h2.run_capture(&inst, 0, &[], 1_000_000, &win2, SIZE_LOG2);
    assert_eq!(
        r2,
        Ok(vec![2100]),
        "the thawed subtree re-issues both suspend points and completes"
    );
}

fn freeze(
    inst: &Inst,
    arm: impl FnOnce(&mut Vec<u8>),
) -> (
    Result<Vec<i64>, Trap>,
    Vec<u8>,
    Option<DurableFreezeHarvest>,
) {
    let mut h = TestHost::new();
    h.set_durable(true);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm(&mut win);
    let (r, snap, out) = h.run_capture(inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
    (r, snap, out.freeze_harvest.map(|b| *b))
}

fn thaw_with_the_word_changed(
    inst: &Inst,
    snap: &[u8],
    harvest: &DurableFreezeHarvest,
) -> Result<Vec<i64>, Trap> {
    let mut h2 = TestHost::new();
    h2.set_durable(true);
    h2.set_thaw(thaw_seed_from_harvest(harvest, TEST_ARENA));
    let mut win = snap.to_vec();
    win[66000..66004].copy_from_slice(&1i32.to_le_bytes());
    begin_thaw(&mut win, TEST_ARENA, 0);
    h2.run_capture(inst, 0, &[], 1_000_000, &win, SIZE_LOG2).0
}

const SRC_SIBLING_PARKED_BEFORE_THE_FREEZE: &str = r#"
memory 17
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vt = thread.spawn 1 vz vz
  vsl = i64.const 66008
  vse = i32.const 0
  vto = i64.const 1000000
  vslept = i32.atomic.wait vsl vse vto
  vi0 = i64.const 0
  br 1(vt, vi0)
}
block 1 (vt1: i32, vi: i64) {
  vone = i64.const 1
  vi2 = i64.add vi vone
  vlim = i64.const 1000
  vmore = i64.ne vi2 vlim
  br_if vmore 1(vt1, vi2) 2(vt1)
}
block 2 (vt2: i32) {
  vr_st, vr = thread.join vt2
  vk = i64.const 2000
  vs = i64.add vk vr
  return vs
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vaddr = i64.const 66000
  vexp = i32.const 0
  vinf = i64.const -1
  vst = i32.atomic.wait vaddr vexp vinf
  vst64 = i64.extend_i32_u vst
  vk = i64.const 100
  vr = i64.mul vst64 vk
  return vr
  }
}
"#;

#[test]
fn a_freeze_in_flight_brings_a_sibling_parked_before_it() {
    let inst = instrumented(SRC_SIBLING_PARKED_BEFORE_THE_FREEZE);
    let (r, snap, harvest) = freeze(&inst, |w| arm_freeze_after_backedges(w, TEST_ARENA, 5));
    assert_eq!(r, Ok(vec![0]), "the root unwinds for the freeze");
    let harvest = harvest.expect("freeze harvest");
    assert_eq!(harvest.threads.len(), 1, "the parked sibling is in the cut");
    assert_eq!(
        thaw_with_the_word_changed(&inst, &snap, &harvest),
        Ok(vec![2100]),
        "the sibling re-issues its wait (NOT_EQUAL, 1·100), the root finishes its loop and joins"
    );
}

#[test]
fn a_child_that_parks_inside_an_in_flight_freeze_is_captured() {
    let inst = instrumented(SRC_JOIN_ON_A_FUTEX_PARKED_CHILD);
    let (r, snap, harvest) = freeze(&inst, |w| write_state(w, TEST_ARENA, STATE_UNWINDING));
    assert_eq!(r, Ok(vec![0]), "a freeze, not a deadlock");
    let harvest = harvest.expect("freeze harvest");
    assert_eq!(
        harvest.threads.len(),
        1,
        "the child recorded its re-attach residue"
    );
    assert_eq!(
        thaw_with_the_word_changed(&inst, &snap, &harvest),
        Ok(vec![2100])
    );
}

const SRC_FIBER_PARKED_UNDER_A_BLOCKING_RESUME: &str = r#"
memory 17
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 0
  v2 = cont.new v0 v1
  br 1(v2)
}
block 1 (vk: i64) {
  vz = i64.const 0
  vs, vv = cont.resume.block vk vz
  vone = i32.const 1
  vdone = i32.eq vs vone
  br_if vdone 2(vv) 1(vk)
}
block 2 (vr: i64) {
  vk2 = i64.const 1000
  vout = i64.add vk2 vr
  return vout
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vaddr = i64.const 66000
  vexp = i32.const 0
  vinf = i64.const -1
  vst = i32.atomic.wait vaddr vexp vinf
  vst64 = i64.extend_i32_u vst
  vk = i64.const 100
  vr = i64.add vk vst64
  return vr
  }
}
"#;

#[test]
fn a_futex_parked_fiber_does_not_veto_freeze_on_quiesce() {
    let inst = instrumented(SRC_FIBER_PARKED_UNDER_A_BLOCKING_RESUME);
    let t = Instant::now();
    let (r, snap, harvest) = freeze(&inst, |w| arm_freeze_on_quiesce(w, TEST_ARENA));
    assert_eq!(r, Ok(vec![0]), "a freeze, not OutOfFuel");
    assert!(
        t.elapsed() < Duration::from_secs(4),
        "idle, not a spin: {:?}",
        t.elapsed()
    );
    let harvest = harvest.expect("freeze harvest");
    assert_eq!(
        harvest.fibers.len(),
        1,
        "the parked fiber is flattened into the cut"
    );
    assert_eq!(
        thaw_with_the_word_changed(&inst, &snap, &harvest),
        Ok(vec![1101]),
        "the fiber re-issues its wait (NOT_EQUAL → 100 + 1), the resumer collects it"
    );
}

#[test]
fn an_unarmed_durable_run_idles_into_the_deadlock_verdict() {
    let inst = instrumented(SRC_FIBER_PARKED_UNDER_A_BLOCKING_RESUME);
    let t = Instant::now();
    let (r, _, _) = freeze(&inst, |_| {});
    assert!(
        matches!(r, Err(Trap::ThreadFault)),
        "expected deadlock: {r:?}"
    );
    assert!(t.elapsed() < Duration::from_secs(4), "{:?}", t.elapsed());
}

#[test]
fn a_thawed_fiber_park_idles_and_freezes_again() {
    let inst = instrumented(SRC_FIBER_PARKED_UNDER_A_BLOCKING_RESUME);
    let (r, snap, harvest) = freeze(&inst, |w| arm_freeze_on_quiesce(w, TEST_ARENA));
    assert_eq!(r, Ok(vec![0]));
    let harvest = harvest.expect("freeze harvest");

    let mut h2 = TestHost::new();
    h2.set_durable(true);
    h2.set_thaw(thaw_seed_from_harvest(&harvest, TEST_ARENA));
    let mut win2 = snap.clone();
    begin_thaw(&mut win2, TEST_ARENA, 0);
    arm_freeze_on_quiesce(&mut win2, TEST_ARENA);
    let (r2, _, out2) = h2.run_capture(&inst, 0, &[], 1_000_000, &win2, SIZE_LOG2);
    assert_eq!(r2, Ok(vec![0]), "the thawed run parks again and re-freezes");
    let harvest2 = out2.freeze_harvest.as_ref().expect("second freeze harvest");
    assert_eq!(harvest2.fibers.len(), 1, "the fiber is back in the cut");
}

const SRC_PIPE_PARKED_ROOT: &str = r#"
memory 17
func (i32, i32) -> (i64) {
block 0 (vr: i32, vw: i32) {
  vz = i64.const 0
  vw64 = i64.extend_i32_u vw
  vt = thread.spawn 1 vz vw64
  vbuf = i64.const 66100
  vlen = i64.const 1
  vn = call.cap 0 0 (i64, i64) -> (i64) vr (vbuf, vlen)
  vj_st, vj = thread.join vt
  vk = i64.const 1000
  vnk = i64.mul vn vk
  vb = i32.load8_u vbuf
  vb64 = i64.extend_i32_u vb
  vs = i64.add vnk vb64
  vres = i64.add vs vj
  return vres
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vi0 = i64.const 0
  br 1(varg, vi0)
}
block 1 (va: i64, vi: i64) {
  vone = i64.const 1
  vi2 = i64.add vi vone
  vlim = i64.const 1000
  vmore = i64.ne vi2 vlim
  br_if vmore 1(va, vi2) 2(va)
}
block 2 (va2: i64) {
  vw = i32.wrap_i64 va2
  vbuf = i64.const 66200
  vx = i32.const 120
  i32.store8 vbuf vx
  vlen = i64.const 1
  vn = call.cap 0 1 (i64, i64) -> (i64) vw (vbuf, vlen)
  vr = i64.const 7
  return vr
  }
}
"#;

#[test]
fn a_pipe_parked_root_is_abandoned_and_its_read_reissued_on_thaw() {
    let inst = instrumented(SRC_PIPE_PARKED_ROOT);
    let mut h = TestHost::new();
    h.set_durable(true);
    let (w, r) = h.grant_pipe();
    let args = [i64::from(r), i64::from(w)];
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_after_backedges(&mut win, TEST_ARENA, 5);
    let (res, snap, out) = h.run_capture(&inst, 0, &args, 1_000_000, &win, SIZE_LOG2);
    assert_eq!(res, Ok(vec![0]), "the root unwinds for the freeze");
    let harvest = out.freeze_harvest.as_ref().expect("freeze harvest");
    assert_eq!(harvest.threads.len(), 1, "the sibling is in the cut");

    let mut win2 = snap;
    begin_thaw(&mut win2, TEST_ARENA, 0);
    h.set_thaw(thaw_seed_from_harvest(harvest, TEST_ARENA));
    let (res2, _, _) = h.run_capture(&inst, 0, &args, 1_000_000, &win2, SIZE_LOG2);
    assert_eq!(
        res2,
        Ok(vec![1000 + i64::from(b'x') + 7]),
        "the thawed root re-issues its read and gets the sibling's byte"
    );
}

const SRC_WRITES_ONCE: &str = r#"
memory 17
func (i32) -> (i64) {
block 0 (vout: i32) {
  vbuf = i64.const 66100
  vx = i32.const 120
  i32.store8 vbuf vx
  vlen = i64.const 1
  vn = call.cap 0 1 (i64, i64) -> (i64) vout (vbuf, vlen)
  vk = i64.const 1000
  vr = i64.add vn vk
  return vr
  }
}
"#;

#[test]
fn a_stopped_domain_reaches_its_freeze_point_without_leaving_the_domain() {
    let inst = instrumented(SRC_WRITES_ONCE);
    let mut h = TestHost::new();
    h.set_durable(true);
    h.set_on_domain_created(Arc::new(|_id, ctl: DomainControl| {
        ctl.set_paused(true);
    }));
    let out_h = h.grant_stdout();
    let args = [i64::from(out_h)];
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);

    let (tx, rx) = std::sync::mpsc::channel();
    let (inst2, win2) = (Arc::clone(&inst), win.clone());
    std::thread::spawn(move || {
        let (r, snap, _) = h.run_capture(&inst2, 0, &args, 1_000_000, &win2, SIZE_LOG2);
        let _ = tx.send((r, snap, h));
    });
    let (res, snap, mut h) = rx
        .recv_timeout(Duration::from_secs(20))
        .expect("the freeze completes while the domain is stopped");
    assert_eq!(res, Ok(vec![0]), "the root unwinds for the freeze");
    assert!(
        h.stdout().is_empty(),
        "nothing left the domain while it was stopped"
    );

    h.set_on_domain_created(Arc::new(|_id, _ctl| {}));
    let mut win2 = snap;
    begin_thaw(&mut win2, TEST_ARENA, 0);
    let (res2, _, _) = h.run_capture(&inst, 0, &args, 1_000_000, &win2, SIZE_LOG2);
    assert_eq!(res2, Ok(vec![1001]), "the thaw re-issues the write");
    assert_eq!(h.stdout(), b"x");
}

const SRC_STOPS_AFTER_A_FIBER_PARK: &str = r#"
memory 17
func (i32, i32) -> (i64) {
block 0 (vstop: i32, vout: i32) {
  vf = ref.func 1
  vsp = i64.const 4096
  vk = cont.new vf vsp
  vz = i64.const 0
  vs, vx = cont.resume vk vz
  vq = call.cap 268435456 0 (i64) -> (i64) vstop (vz)
  vbuf = i64.const 66100
  vc = i32.const 120
  i32.store8 vbuf vc
  vlen = i64.const 1
  vn = call.cap 0 1 (i64, i64) -> (i64) vout (vbuf, vlen)
  vt = i64.const 1000
  vr = i64.add vn vt
  return vr
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vaddr = i64.const 66000
  vexp = i32.const 0
  vinf = i64.const -1
  vst = i32.atomic.wait vaddr vexp vinf
  vst64 = i64.extend_i32_u vst
  return vst64
  }
}
"#;

#[test]
fn a_vcpu_stopped_before_the_freeze_is_brought_through_it() {
    let inst = instrumented(SRC_STOPS_AFTER_A_FIBER_PARK);
    let ctl_cell: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
    let mut h = TestHost::new();
    h.set_durable(true);
    {
        let ctl_cell = Arc::clone(&ctl_cell);
        h.set_on_domain_created(Arc::new(move |_id, ctl| {
            *ctl_cell.lock().unwrap() = Some(ctl);
        }));
    }
    let stop = {
        let ctl_cell = Arc::clone(&ctl_cell);
        h.grant_host_proc(move |_op, _args, _mem| {
            if let Some(ctl) = ctl_cell.lock().unwrap().as_ref() {
                ctl.set_paused(true);
            }
            Ok(vec![0])
        })
    };
    let out_h = h.grant_stdout();
    let args = [i64::from(stop), i64::from(out_h)];
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_on_quiesce(&mut win, TEST_ARENA);

    let (tx, rx) = std::sync::mpsc::channel();
    let (inst2, win2) = (Arc::clone(&inst), win.clone());
    std::thread::spawn(move || {
        let (r, snap, out) = h.run_capture(&inst2, 0, &args, 1_000_000, &win2, SIZE_LOG2);
        let _ = tx.send((r, snap, out.freeze_harvest.map(|b| *b), h));
    });
    let (res, snap, harvest, mut h) = rx
        .recv_timeout(Duration::from_secs(20))
        .expect("the freeze completes with the root parked stopped");
    assert_eq!(res, Ok(vec![0]), "the root unwinds for the freeze");
    assert!(
        h.stdout().is_empty(),
        "nothing left the domain while it was stopped"
    );
    let harvest = harvest.expect("freeze harvest");
    assert_eq!(harvest.fibers.len(), 1, "the fiber is in the cut");

    *ctl_cell.lock().unwrap() = None;
    let mut win2 = snap;
    begin_thaw(&mut win2, TEST_ARENA, 0);
    h.set_thaw(thaw_seed_from_harvest(&harvest, TEST_ARENA));
    let (res2, _, _) = h.run_capture(&inst, 0, &args, 1_000_000, &win2, SIZE_LOG2);
    assert_eq!(res2, Ok(vec![1001]), "the thaw re-issues the write");
    assert_eq!(h.stdout(), b"x");
}

fn within_20s(
    inst: &Inst,
    args: &[i64],
    win: &[u8],
    mut h: TestHost,
) -> (
    Result<Vec<i64>, Trap>,
    Vec<u8>,
    Option<DurableFreezeHarvest>,
    TestHost,
) {
    let (tx, rx) = std::sync::mpsc::channel();
    let (inst, args, win) = (Arc::clone(inst), args.to_vec(), win.to_vec());
    std::thread::spawn(move || {
        let (r, snap, out) = h.run_capture(&inst, 0, &args, 1_000_000, &win, SIZE_LOG2);
        let _ = tx.send((r, snap, out.freeze_harvest.map(|b| *b), h));
    });
    rx.recv_timeout(Duration::from_secs(20))
        .expect("the run completes")
}

const SRC_STDIN_PARKED_ROOT: &str = r#"
memory 17
func (i32, i32) -> (i64) {
block 0 (vin: i32, vout: i32) {
  vz = i64.const 0
  vo64 = i64.extend_i32_u vout
  vt = thread.spawn 1 vz vo64
  vbuf = i64.const 66100
  vlen = i64.const 1
  vn = call.cap 0 0 (i64, i64) -> (i64) vin (vbuf, vlen)
  vj_st, vj = thread.join vt
  vk = i64.const 1000
  vnk = i64.mul vn vk
  vb = i32.load8_u vbuf
  vb64 = i64.extend_i32_u vb
  vs = i64.add vnk vb64
  vres = i64.add vs vj
  return vres
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vi0 = i64.const 0
  br 1(varg, vi0)
}
block 1 (va: i64, vi: i64) {
  vone = i64.const 1
  vi2 = i64.add vi vone
  vlim = i64.const 1000
  vmore = i64.ne vi2 vlim
  br_if vmore 1(va, vi2) 2(va)
}
block 2 (va2: i64) {
  vw = i32.wrap_i64 va2
  vbuf = i64.const 66200
  vy = i32.const 121
  i32.store8 vbuf vy
  vlen = i64.const 1
  vn = call.cap 0 1 (i64, i64) -> (i64) vw (vbuf, vlen)
  vr = i64.const 7
  return vr
  }
}
"#;

fn stdin_host() -> (TestHost, [i64; 2]) {
    let mut h = TestHost::new();
    h.set_durable(true);
    let vin = h.grant_stdin();
    let vout = h.grant_stdout();
    h.set_stdin_blocking(true);
    (h, [i64::from(vin), i64::from(vout)])
}

#[test]
fn a_stdin_parked_root_is_abandoned_and_its_read_reissued_on_thaw() {
    let inst = instrumented(SRC_STDIN_PARKED_ROOT);
    let (h, args) = stdin_host();
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_after_backedges(&mut win, TEST_ARENA, 5);
    let (res, snap, harvest, mut h) = within_20s(&inst, &args, &win, h);
    assert_eq!(res, Ok(vec![0]), "the root unwinds for the freeze");
    let harvest = harvest.expect("freeze harvest");
    assert_eq!(harvest.threads.len(), 1, "the sibling is in the cut");

    h.push_stdin(b"x");
    h.set_thaw(thaw_seed_from_harvest(&harvest, TEST_ARENA));
    let mut win2 = snap;
    begin_thaw(&mut win2, TEST_ARENA, 0);
    let (res2, _, _, _) = within_20s(&inst, &args, &win2, h);
    assert_eq!(
        res2,
        Ok(vec![1000 + i64::from(b'x') + 7]),
        "the thawed root re-issues its read and gets the sibling's byte"
    );
}

#[test]
fn a_stdin_read_under_a_landing_freeze_is_abandoned_and_reissued() {
    let inst = instrumented(SRC_STDIN_PARKED_ROOT);
    let (h, args) = stdin_host();
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let (res, snap, harvest, mut h) = within_20s(&inst, &args, &win, h);
    assert_eq!(res, Ok(vec![0]), "the root unwinds for the freeze");
    let harvest = harvest.expect("freeze harvest");

    h.push_stdin(b"x");
    h.set_thaw(thaw_seed_from_harvest(&harvest, TEST_ARENA));
    let mut win2 = snap;
    begin_thaw(&mut win2, TEST_ARENA, 0);
    let (res2, _, _, _) = within_20s(&inst, &args, &win2, h);
    assert_eq!(res2, Ok(vec![1000 + i64::from(b'x') + 7]));
}
