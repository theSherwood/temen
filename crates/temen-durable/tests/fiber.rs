//! Phase-3.1 — fiber durable freeze/thaw on `temen-runtime`.

#[path = "support/rt.rs"]
mod rt;

use rt::{thaw_seed_from_harvest, TestHost};
use temen_durable::{
    arm_freeze_after, begin_thaw, init_durable_window, read_state, read_thaw_state,
    transform_module, transform_module_assume_confined, write_state, DEFAULT_SHADOW_STRIDE,
    STATE_NORMAL, STATE_UNWINDING,
};
use temen_ir::{Inst, Memory, Module, Terminator};
use temen_kernel::Trap;

const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 17;
const WINDOW: usize = 1 << SIZE_LOG2;

const SRC: &str = r#"
func () -> (i32, i64, i32, i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 10
  v4, v5 = cont.resume v2 v3
  v6 = i64.const 7
  v7, v8 = cont.resume v2 v6
  return v4 v5 v7 v8
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = suspend v1
  v3 = i64.const 100
  v4 = i64.add v2 v3
  return v4
  }
}
"#;

fn run_normal(m: &Module) -> Result<Vec<i64>, Trap> {
    let mut host = TestHost::new();
    let (r, _, _) = host.run_capture(
        m,
        0,
        &[],
        1_000_000,
        &init_durable_window(WINDOW, TEST_ARENA),
        SIZE_LOG2,
    );
    r
}

#[test]
fn fiber_module_is_inert_under_instrumentation_in_normal() {
    let mut m = temen_text::parse_module(SRC).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });

    let base = run_normal(&m).expect("baseline fiber run");
    assert_eq!(base, vec![0, 10, 1, 107]);

    let inst = transform_module(&m).expect("a fiber'd module transforms");
    temen_verify::verify_module(&inst).expect("instrumented fiber'd IR verifies");
    let got = run_normal(&inst).expect("instrumented fiber'd module runs in NORMAL");

    assert_eq!(
        got, base,
        "instrumentation is inert in NORMAL for a fiber'd module"
    );
}

fn op_and_trap_counts(m: &Module) -> (usize, usize, usize) {
    let mut resumes = 0;
    let mut suspends = 0;
    let mut unreachable = 0;
    for f in &m.funcs {
        for b in &f.blocks {
            for i in &b.insts {
                match i {
                    Inst::ContResume { .. } => resumes += 1,
                    Inst::Suspend { .. } => suspends += 1,
                    _ => {}
                }
            }
            if matches!(b.term, Terminator::Unreachable) {
                unreachable += 1;
            }
        }
    }
    (resumes, suspends, unreachable)
}

#[test]
fn both_fiber_thaw_arms_reissue_their_op() {
    let mut m = temen_text::parse_module(SRC).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let (res0, susp0, _) = op_and_trap_counts(&m);
    assert_eq!((res0, susp0), (2, 1), "source: 2 cont.resume, 1 suspend");

    let inst = transform_module(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("instrumented IR verifies");
    let (res1, susp1, traps) = op_and_trap_counts(&inst);

    assert_eq!(
        res1,
        2 * res0,
        "each cont.resume gains a re-issuing rewind arm"
    );
    assert_eq!(
        susp1,
        2 * susp0,
        "each suspend gains a re-parking rewind arm"
    );
    assert_eq!(
        traps, 2,
        "only the per-function forged-id TRAP blocks are Unreachable"
    );
}

fn le_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b.try_into().unwrap())
}
fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b.try_into().unwrap())
}

#[test]
fn freeze_driver_flattens_a_parked_fiber_into_its_region() {
    const SRC2: &str = r#"
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 99
  v4, v5 = cont.resume v2 v3
  return v5
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 42
  v3 = suspend v2
  v4 = i64.const 7
  v5 = i64.add v3 v4
  return v5
  }
}
"#;
    let mut m = temen_text::parse_module(SRC2).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("instrumented IR verifies");

    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut host = TestHost::new();
    host.set_durable(true);
    let (res, snap, out) = host.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
    assert!(
        res.is_ok(),
        "freeze returns a placeholder, not a trap: {res:?}"
    );

    let root_base = TEST_ARENA.region_base(0);
    let fiber_base = TEST_ARENA.region_base(1);

    let root_region = &snap[root_base as usize..(root_base + DEFAULT_SHADOW_STRIDE) as usize];
    assert!(
        root_region.iter().any(|&b| b != 0),
        "the root unwound a frame into context 0's region"
    );

    let harvest = out.freeze_harvest.as_ref().expect("freeze harvest");
    assert_eq!(harvest.fibers.len(), 1, "one fiber was flattened");
    assert_eq!(harvest.fibers[0].slot, 0, "the single fiber holds slot 0");
    let fiber_sp = harvest.fibers[0].shadow_sp;
    assert!(
        fiber_sp > fiber_base && fiber_sp <= fiber_base + DEFAULT_SHADOW_STRIDE,
        "the fiber flattened a frame into its own region [{fiber_base}, +stride): sp={fiber_sp}"
    );
    let active_sp = le_u64(&snap[root_base as usize..root_base as usize + 8]);
    assert!(
        active_sp >= root_base && active_sp < fiber_base,
        "the active shadow-SP is left at the root's region for thaw: {active_sp}"
    );
    let rid = le_u32(&snap[(fiber_sp - 4) as usize..fiber_sp as usize]);
    assert_eq!(
        rid, 1,
        "the fiber unwound at its suspend point (zero forward progress)"
    );
}

#[test]
fn single_fiber_freeze_thaw_round_trips() {
    const SRC3: &str = r#"
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 0
  v4, v5 = cont.resume v2 v3
  v6 = i64.const 7
  v7, v8 = cont.resume v2 v6
  return v8
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 42
  v3 = suspend v2
  v4 = i64.const 100
  v5 = i64.add v3 v4
  return v5
  }
}
"#;
    let mut m = temen_text::parse_module(SRC3).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("instrumented IR verifies");

    let want = run_normal(&inst).expect("uninterrupted run");
    assert_eq!(want, vec![107], "uninterrupted result");

    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
    let mut fhost = TestHost::new();
    fhost.set_durable(true);
    let (rf, frozen_win, out) = fhost.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
    assert!(rf.is_ok(), "freeze returns a placeholder: {rf:?}");
    let harvest = out.freeze_harvest.as_ref().expect("freeze harvest");
    assert_eq!(harvest.fibers.len(), 1, "the parked fiber was flattened");

    let mut thaw_win = frozen_win;
    begin_thaw(&mut thaw_win, TEST_ARENA, 0);
    let mut thost = TestHost::new();
    thost.set_durable(true);
    thost.set_thaw(thaw_seed_from_harvest(harvest, TEST_ARENA));
    let (rt, _, _) = thost.run_capture(&inst, 0, &[], 1_000_000, &thaw_win, SIZE_LOG2);
    assert_eq!(
        rt.expect("thaw runs to completion"),
        want,
        "freeze → thaw reproduces the uninterrupted result"
    );
}

#[test]
fn active_resume_chain_fiber_freezes_and_thaws() {
    const SRC: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 65536
  i32.store v1 v0
  v2 = ref.func 1
  v3 = i64.const 4096
  v4 = cont.new v2 v3
  v5 = i64.const 0
  v6, v7 = cont.resume v4 v5
  return v7
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 65536
  v3 = i32.load v2
  v4 = i32.const 0
  v5 = call.cap 2 0 (i32) -> (i64) v3 (v4)
  v6 = i64.const 5
  v7 = i64.add v5 v6
  return v7
  }
}
"#;
    let mut m = temen_text::parse_module(SRC).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    let want = {
        let mut h = TestHost::new();
        h.set_clock_ns(42);
        let clk = h.grant_clock();
        let (r, _, _) = h.run_capture(
            &inst,
            0,
            &[i64::from(clk)],
            1_000_000,
            &init_durable_window(WINDOW, TEST_ARENA),
            SIZE_LOG2,
        );
        r.expect("uninterrupted")
    };
    assert_eq!(want, vec![47], "uninterrupted: clock 42 + 5");

    let (harvest, snap, clock_after) = {
        let mut h = TestHost::new();
        h.set_durable(true);
        h.set_clock_ns(42);
        let clk = h.grant_clock();
        let mut win = init_durable_window(WINDOW, TEST_ARENA);
        write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
        let (r, snap, out) = h.run_capture(&inst, 0, &[i64::from(clk)], 1_000_000, &win, SIZE_LOG2);
        assert!(r.is_ok(), "freeze returns a placeholder: {r:?}");
        (
            *out.freeze_harvest.expect("freeze harvest"),
            snap,
            h.clock_ns(),
        )
    };
    assert_eq!(
        harvest.fibers.len(),
        1,
        "the active (mid-call.cap) fiber was captured as Frozen, not dropped as Done"
    );
    assert!(
        clock_after > 42,
        "the freeze actually called the clock once"
    );

    let r_thaw = {
        let mut win = snap.clone();
        begin_thaw(&mut win, TEST_ARENA, 0);
        let mut h = TestHost::new();
        h.set_durable(true);
        h.set_clock_ns(clock_after);
        let clk = h.grant_clock();
        h.set_thaw(thaw_seed_from_harvest(&harvest, TEST_ARENA));
        let (r, _, _) = h.run_capture(&inst, 0, &[i64::from(clk)], 1_000_000, &win, SIZE_LOG2);
        r
    };
    assert_eq!(
        r_thaw,
        Ok(want),
        "thawed active-chain fiber reloads the saved clock (47), not a re-issued one"
    );
}

#[test]
fn forged_fiber_generation_is_rejected() {
    const OK: &str = r#"
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v4 = i64.const 0
  v5, v6 = cont.resume v2 v4
  return v6
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 99
  return v2
  }
}
"#;
    const FORGED: &str = r#"
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 16777216
  v4 = i64.const 0
  v5, v6 = cont.resume v3 v4
  return v6
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 99
  return v2
  }
}
"#;
    let mut ok = temen_text::parse_module(OK).expect("parse OK");
    ok.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    assert_eq!(
        run_normal(&ok),
        Ok(vec![99]),
        "genuine handle (generation 0) resumes"
    );

    let mut forged = temen_text::parse_module(FORGED).expect("parse FORGED");
    forged.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    assert_eq!(
        run_normal(&forged),
        Err(Trap::FiberFault),
        "a forged generation is rejected (the recycled-slot ABA guard)"
    );
}

#[test]
fn recycling_reuses_a_freed_slot_with_a_bumped_generation() {
    const REUSE: &str = r#"
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 0
  v4, v5 = cont.resume v2 v3
  v6 = cont.new v0 v1
  return v6
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 7
  return v2
  }
}
"#;
    let mut reuse = temen_text::parse_module(REUSE).expect("parse REUSE");
    reuse.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    assert_eq!(
        run_normal(&reuse),
        Ok(vec![16777216]),
        "the freed slot 0 is reused at generation 1 ⇒ handle (1<<24)|0"
    );

    const STALE: &str = r#"
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 0
  v4, v5 = cont.resume v2 v3
  v6 = cont.new v0 v1
  v9 = i64.const 0
  v7, v8 = cont.resume v9 v3
  v10 = i64.extend_i32_s v7
  v11 = i64.const 32
  v12 = i64.shl v10 v11
  v13 = i64.or v12 v8
  return v13
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 7
  return v2
  }
}
"#;
    let mut stale = temen_text::parse_module(STALE).expect("parse STALE");
    stale.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    assert_eq!(
        run_normal(&stale),
        Ok(vec![-9 << 32]),
        "a stale (gen-0) handle to a recycled slot is spent (-EBADF, 0), never fiber B"
    );

    let forged = STALE.replace("v9 = i64.const 0", "v9 = i64.const 83886080");
    let mut forged = temen_text::parse_module(&forged).expect("parse FORGED");
    forged.memory = stale.memory;
    assert_eq!(
        run_normal(&forged),
        Err(Trap::FiberFault),
        "a never-issued generation is a forgery"
    );
}

#[test]
fn a_freeze_at_a_spent_resume_thaws_to_the_uninterrupted_run() {
    const SPENT: &str = r#"
func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 7
  v4, v5 = cont.resume v2 v3
  v6, v7 = cont.resume v2 v3
  v8 = i64.extend_i32_s v6
  v9 = i64.const 1000
  v10 = i64.mul v8 v9
  v11 = i64.add v10 v5
  v12 = i64.add v11 v7
  v13 = i64.const 8192
  v14 = cont.new v0 v13
  v15, v16 = cont.resume v14 v9
  v17 = i64.add v12 v16
  return v17
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 100
  v3 = i64.add v1 v2
  return v3
  }
}
"#;
    let mut m = temen_text::parse_module(SPENT).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("instrumented IR verifies");
    let want = run_normal(&inst).expect("uninterrupted run");
    assert_eq!(want, vec![-9 * 1000 + 107 + 1100], "uninterrupted result");
    for cut in 1..=3 {
        let mut win = init_durable_window(WINDOW, TEST_ARENA);
        arm_freeze_after(&mut win, TEST_ARENA, cut);
        let mut fhost = TestHost::new();
        fhost.set_durable(true);
        let (rf, frozen_win, out) = fhost.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
        assert!(
            rf.is_ok(),
            "cut {cut}: the freeze returns a placeholder: {rf:?}"
        );
        let harvest = out.freeze_harvest.as_ref().expect("freeze harvest");
        let mut thaw_win = frozen_win;
        begin_thaw(&mut thaw_win, TEST_ARENA, 0);
        let mut thost = TestHost::new();
        thost.set_durable(true);
        thost.set_thaw(thaw_seed_from_harvest(harvest, TEST_ARENA));
        let (rt, done_win, _) = thost.run_capture(&inst, 0, &[], 1_000_000, &thaw_win, SIZE_LOG2);
        assert_eq!(rt.expect("the thaw runs to completion"), want, "cut {cut}");
        assert_eq!(
            read_thaw_state(&done_win, TEST_ARENA, 0),
            STATE_NORMAL,
            "cut {cut}: the thaw flips the root's thaw word back to NORMAL"
        );
    }
}

const SRC_FUTEX_PARKED_FIBER: &str = r#"
func () -> (i32, i64, i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 0
  v4, v5 = cont.resume v2 v3
  v6, v7 = cont.resume v2 v3
  v8 = i64.const 65600
  v9 = i64.const 7
  i64.store v8 v9
  v10 = i32.const 1
  v11 = atomic.notify v8 v10
  v12, v13 = cont.resume v2 v3
  v14 = i64.load v8
  return v12 v13 v14
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  v2 = i64.const 65600
  v3 = i32.const 0
  v4 = i64.const -1
  v5 = i32.atomic.wait v2 v3 v4
  v6 = i64.load v2
  v7 = i64.const 100
  v8 = i64.add v6 v7
  return v8
  }
}
"#;

#[test]
fn a_futex_event_parked_fiber_freezes_and_the_thawed_wait_reissues() {
    let mut m = temen_text::parse_module(SRC_FUTEX_PARKED_FIBER).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    assert_eq!(
        run_normal(&inst),
        Ok(vec![1, 107, 7]),
        "uninterrupted run: the notified wait completes with 7 + 100"
    );

    let (harvest, snap) = {
        let mut h = TestHost::new();
        h.set_durable(true);
        let mut win = init_durable_window(WINDOW, TEST_ARENA);
        arm_freeze_after(&mut win, TEST_ARENA, 2);
        let (r, snap, out) = h.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
        assert!(r.is_ok(), "freeze returns a placeholder: {r:?}");
        (*out.freeze_harvest.expect("freeze harvest"), snap)
    };
    assert_eq!(
        harvest.fibers.len(),
        1,
        "the event-parked fiber was flattened"
    );

    let r_thaw = {
        let mut win = snap.clone();
        begin_thaw(&mut win, TEST_ARENA, 0);
        let mut h = TestHost::new();
        h.set_durable(true);
        h.set_thaw(thaw_seed_from_harvest(&harvest, TEST_ARENA));
        let (r, _, _) = h.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
        r
    };
    assert_eq!(
        r_thaw,
        Ok(vec![1, 107, 7]),
        "(FIBER_RETURNED, restored cell + 100, cell) — the thawed park re-derived itself"
    );
}

const SRC_WOKEN_PARKED_FIBER: &str = r#"
func () -> (i32, i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 0
  v4, v5 = cont.resume v2 v3
  v6 = i64.const 65600
  v7 = i64.const 7
  i64.store v6 v7
  v8 = i32.const 1
  v9 = atomic.notify v6 v8
  v10 = ref.func 2
  v11 = i64.const 8192
  v12 = cont.new v10 v11
  v13, v14 = cont.resume v12 v3
  return v13 v14
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  v2 = i64.const 65600
  v3 = i32.const 0
  v4 = i64.const -1
  v5 = i32.atomic.wait v2 v3 v4
  v6 = i64.load v2
  v7 = i64.const 100
  v8 = i64.add v6 v7
  return v8
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  v2 = suspend vb
  return v2
  }
}
"#;

#[test]
fn a_woken_event_parked_fiber_freezes_without_a_placeholder() {
    let mut m = temen_text::parse_module(SRC_WOKEN_PARKED_FIBER).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    let mut h = TestHost::new();
    h.set_durable(true);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_after(&mut win, TEST_ARENA, 2);
    let (r, _, out) = h.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
    assert!(r.is_ok(), "freeze returns a placeholder: {r:?}");
    let harvest = out.freeze_harvest.as_ref().expect("freeze harvest");
    let mut slots: Vec<usize> = harvest.fibers.iter().map(|f| f.slot).collect();
    slots.sort_unstable();
    assert_eq!(
        slots,
        vec![0, 1],
        "both the woken event-park (A) and the suspend-park (B) were flattened"
    );
}

const SRC_CAP_PARKED_FIBER: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 65608
  i32.store v1 v0
  v2 = ref.func 1
  v3 = i64.const 4096
  v4 = cont.new v2 v3
  v5 = i64.const 0
  v6, v7 = cont.resume v4 v5
  v8, v9 = cont.resume v4 v5
  return v9
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  v2 = i64.const 65608
  v3 = i32.load v2
  v4 = i64.const 65600
  v5 = i64.const 4
  v6 = call.cap 0 0 (i64, i64) -> (i64) v3 (v4, v5)
  return v6
  }
}
"#;

#[test]
fn an_unwoken_cap_parked_fiber_freezes_and_its_thaw_reissues_the_read() {
    let mut m = temen_text::parse_module(SRC_CAP_PARKED_FIBER).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    let mut h = TestHost::new();
    h.set_durable(true);
    let handle = h.grant_stdin();
    h.set_stdin_blocking(true);
    let mut win = init_durable_window(WINDOW, TEST_ARENA);
    arm_freeze_after(&mut win, TEST_ARENA, 2);
    let args = [i64::from(handle)];
    let (r, snap, out) = h.run_capture(&inst, 0, &args, 1_000_000, &win, SIZE_LOG2);
    assert!(r.is_ok(), "the freeze returns a placeholder: {r:?}");
    assert_eq!(
        read_state(&snap, TEST_ARENA),
        STATE_UNWINDING,
        "the cut was taken"
    );
    let harvest = out.freeze_harvest.as_ref().expect("freeze harvest");
    assert_eq!(harvest.fibers.len(), 1, "the parked fiber rides");

    h.push_stdin(b"abcd");
    h.set_thaw(thaw_seed_from_harvest(harvest, TEST_ARENA));
    let mut twin = snap;
    begin_thaw(&mut twin, TEST_ARENA, 0);
    let (r, _, _) = h.run_capture(&inst, 0, &args, 1_000_000, &twin, SIZE_LOG2);
    assert_eq!(r, Ok(vec![4]), "the re-issued read returned its 4 bytes");
}

const SRC_WOKEN_PARK_COLLECTED_LATE: &str = r#"
func () -> (i32, i64, i64) {
block 0 () {
  vwc = i64.const 65608
  vfive = i64.const 5
  i64.store vwc vfive
  v0 = ref.func 1
  v1 = i64.const 4096
  v2 = cont.new v0 v1
  v3 = i64.const 0
  v4, v5 = cont.resume v2 v3
  v6 = i64.const 65600
  v7 = i64.const 7
  i64.store v6 v7
  v8 = i32.const 1
  v9 = atomic.notify v6 v8
  vnine = i64.const 9
  i64.store vwc vnine
  v10 = ref.func 2
  v11 = i64.const 8192
  v12 = cont.new v10 v11
  v13, v14 = cont.resume v12 v3
  br 1(v2, v3)
}
block 1 (vk: i64, vz: i64) {
  vs, vv = cont.resume vk vz
  vpk = i32.const 3
  vp = i32.eq vs vpk
  br_if vp 1(vk, vz) 2(vs, vv)
}
block 2 (vrs: i32, vrv: i64) {
  vc = i64.const 65600
  vload = i64.load vc
  return vrs vrv vload
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vwc = i64.const 65608
  vw = i64.load vwc
  v2 = i64.const 65600
  v3 = i32.const 0
  v4 = i64.const -1
  v5 = i32.atomic.wait v2 v3 v4
  v6 = i64.load v2
  vt = i64.const 1000
  vm = i64.mul vw vt
  v8 = i64.add vm v6
  return v8
  }
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  v2 = suspend vb
  return v2
  }
}
"#;

#[test]
fn a_woken_event_park_thaws_through_a_post_rewind_claim() {
    let mut m = temen_text::parse_module(SRC_WOKEN_PARK_COLLECTED_LATE).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    assert_eq!(
        run_normal(&inst),
        Ok(vec![1, 5007, 7]),
        "uninterrupted run: witness_read(5)*1000 + cell(7)"
    );

    let (harvest, snap) = {
        let mut h = TestHost::new();
        h.set_durable(true);
        let mut win = init_durable_window(WINDOW, TEST_ARENA);
        arm_freeze_after(&mut win, TEST_ARENA, 2);
        let (r, snap, out) = h.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
        assert!(r.is_ok(), "freeze returns a placeholder: {r:?}");
        (*out.freeze_harvest.expect("freeze harvest"), snap)
    };
    let mut slots: Vec<usize> = harvest.fibers.iter().map(|f| f.slot).collect();
    slots.sort_unstable();
    assert_eq!(
        slots,
        vec![0, 1],
        "A (woken park) and B (suspend park) both flattened"
    );

    let r_thaw = {
        let mut win = snap.clone();
        begin_thaw(&mut win, TEST_ARENA, 0);
        let mut h = TestHost::new();
        h.set_durable(true);
        h.set_thaw(thaw_seed_from_harvest(&harvest, TEST_ARENA));
        let (r, _, _) = h.run_capture(&inst, 0, &[], 1_000_000, &win, SIZE_LOG2);
        r
    };
    assert_eq!(
        r_thaw,
        Ok(vec![1, 5007, 7]),
        "the post-rewind claim rewinds the woken park (spilled witness 5 reloaded)"
    );
}

const SRC_CONSUMED_PARK: &str = "memory 18 shadow 16448 65536\n\
    func (i32) -> (i64, i64) {\n\
    block 0 (v0: i32) {\n\
    \x20 v1 = ref.func 1\n\
    \x20 v2 = i64.const 4096\n\
    \x20 v3 = cont.new v1 v2\n\
    \x20 v5 = i64.const 0\n\
    \x20 v6, v7 = cont.resume v3 v5\n\
    \x20 v8 = call.cap 268435456 0 () -> (i64) v0 ()\n\
    \x20 v9 = i64.const 10\n\
    \x20 v10, v11 = cont.resume v3 v9\n\
    \x20 return v7 v11\n\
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

fn consumed_park_host(freeze: bool) -> (TestHost, i32) {
    let mut h = TestHost::new();
    h.set_durable(true);
    let hf = h.grant_host_proc(move |_op, _args, mem| {
        if freeze {
            if let Some(m) = mem {
                let word = TEST_ARENA
                    .freeze_word()
                    .expect("the module declares its arena");
                m.write_bytes(word, &STATE_UNWINDING.to_le_bytes())
                    .expect("the freeze word is in the window");
            }
        }
        Ok(vec![0])
    });
    (h, hf)
}

#[test]
fn a_consumed_park_delivers_the_next_resume_after_thaw() {
    let mut m = temen_text::parse_module(SRC_CONSUMED_PARK).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("verify");

    let (mut fh, hf) = consumed_park_host(true);
    let win = init_durable_window(WINDOW, TEST_ARENA);
    let (res, snap, out) = fh.run_capture(&inst, 0, &[i64::from(hf)], 100_000, &win, SIZE_LOG2);
    assert!(res.is_ok(), "freeze returns a placeholder: {res:?}");
    let harvest = out.freeze_harvest.as_ref().expect("freeze harvest");
    assert_eq!(harvest.fibers.len(), 1, "the idle fiber was flattened");
    assert!(
        harvest.fibers[0].consumed,
        "its park (under NORMAL, taken by resume #1) is recorded as consumed"
    );

    let mut thaw_win = snap;
    begin_thaw(&mut thaw_win, TEST_ARENA, 0);
    let (mut th, hf2) = consumed_park_host(false);
    th.set_thaw(thaw_seed_from_harvest(harvest, TEST_ARENA));
    let (r, _, _) = th.run_capture(&inst, 0, &[i64::from(hf2)], 100_000, &thaw_win, SIZE_LOG2);
    assert_eq!(
        r,
        Ok(vec![1, 11]),
        "the forward resume #2 delivers 10 into the thawed fiber (#1538)"
    );
}
