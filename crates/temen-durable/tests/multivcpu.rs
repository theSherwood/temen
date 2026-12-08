//! Phase-3.2 — **multi-vCPU** durable freeze/thaw on `temen-runtime`.

#[path = "support/rt.rs"]
mod rt;

use rt::{thaw_seed_from_harvest, TestHost};
use temen_durable::{
    begin_thaw, init_durable_window, transform_module_assume_confined, write_state, STATE_UNWINDING,
};
use temen_ir::{Memory, Module};

const TEST_ARENA: temen_ir::durable_abi::ShadowArena =
    temen_ir::durable_abi::ShadowArena::new(16448, 65536);

const SIZE_LOG2: u8 = 17;
const WINDOW: usize = 1 << SIZE_LOG2;

const SRC: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 65536
  i32.store v1 v0
  v2 = i64.const 0
  v3 = i64.const 0
  v4 = thread.spawn 1 v2 v3
  v5 = i32.const 0
  v6 = call.cap 2 0 (i32) -> (i64) v0 (v5)
  v7_st, v7 = thread.join v4
  v8 = i64.add v6 v7
  return v8
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 65536
  v3 = i32.load v2
  v4 = i32.const 0
  v5 = call.cap 2 0 (i32) -> (i64) v3 (v4)
  v6 = i64.const 10
  v7 = i64.add v5 v6
  return v7
  }
}
"#;

fn instrument() -> Module {
    instrument_src(SRC)
}

fn instrument_src(src: &str) -> Module {
    let mut m = temen_text::parse_module(src).expect("parse");
    m.memory = Some(Memory {
        size_log2: SIZE_LOG2,
        shadow: Some(TEST_ARENA),
    });
    let inst = transform_module_assume_confined(&m).expect("transform");
    temen_verify::verify_module(&inst).expect("instrumented multi-vCPU IR verifies");
    inst
}

#[test]
fn two_vcpu_domain_freezes_and_thaws() {
    let inst = instrument();

    let want = {
        let mut h = TestHost::new();
        h.set_durable(true);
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
    assert_eq!(want, vec![95], "uninterrupted: 42 + (43 + 10)");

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
        harvest.threads.len(),
        1,
        "the spawned vCPU was captured, not lost"
    );
    assert_eq!(
        harvest.threads[0].task, 1,
        "the child is task 1 (root is task 0)"
    );
    assert_eq!(
        clock_after, 44,
        "the freeze ran both clock reads exactly once (42, 43 → counter 44)"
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
        "thawed two-vCPU domain reloads the saved clock reads (95), not re-issued ones (99)"
    );
}

const SRC_FIBER_AND_VCPU: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 65536
  i32.store v1 v0
  v2 = i64.const 0
  v3 = i64.const 0
  v4 = thread.spawn 1 v2 v3
  v5 = ref.func 2
  v6 = i64.const 4096
  v7 = cont.new v5 v6
  v8 = i64.const 0
  v9, v10 = cont.resume v7 v8
  v13_st, v13 = thread.join v4
  v14 = i64.add v10 v13
  return v14
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 65536
  v3 = i32.load v2
  v4 = i32.const 0
  v5 = call.cap 2 0 (i32) -> (i64) v3 (v4)
  v6 = i64.const 10
  v7 = i64.add v5 v6
  return v7
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 5
  v3 = suspend v2
  v4 = i64.const 1000
  v5 = i64.add v3 v4
  return v5
  }
}
"#;

#[test]
fn vcpu_and_fiber_coexist_through_freeze_thaw() {
    let inst = instrument_src(SRC_FIBER_AND_VCPU);

    let want = {
        let mut h = TestHost::new();
        h.set_durable(true);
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
    assert_eq!(want, vec![57], "uninterrupted: 5 + (42 + 10)");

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
    assert_eq!(harvest.fibers.len(), 1, "the root's fiber was flattened");
    assert_eq!(harvest.threads.len(), 1, "the spawned vCPU was captured");
    assert_eq!(harvest.threads[0].task, 1, "child is task 1");
    assert!(
        clock_after > 42,
        "the freeze ran the child's clock read once"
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
        "thawed vCPU+fiber domain reloads the saved clock read (57), not a re-issued one"
    );
}

const SRC_CHILD_FIBER: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 0
  v2 = i64.const 0
  v3 = thread.spawn 1 v1 v2
  v4 = i32.const 0
  v5 = call.cap 2 0 (i32) -> (i64) v0 (v4)
  v6_st, v6 = thread.join v3
  v7 = i64.add v5 v6
  return v7
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = ref.func 2
  v3 = i64.const 4096
  v4 = cont.new v2 v3
  v5 = i64.const 0
  v6, v7 = cont.resume v4 v5
  v8 = i64.const 100
  v9 = i64.add v7 v8
  return v9
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 5
  v3 = suspend v2
  v4 = i64.const 1000
  v5 = i64.add v3 v4
  return v5
  }
}
"#;

#[test]
fn child_owns_fiber_through_freeze_thaw() {
    let inst = instrument_src(SRC_CHILD_FIBER);

    let want = {
        let mut h = TestHost::new();
        h.set_durable(true);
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
    assert_eq!(want, vec![147], "uninterrupted: 42 + (5 + 100)");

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
    assert_eq!(harvest.fibers.len(), 1, "the *child's* fiber was flattened");
    assert_eq!(harvest.threads.len(), 1, "the spawned vCPU was captured");
    assert_eq!(harvest.threads[0].task, 1, "child is task 1");
    assert!(clock_after > 42, "the freeze ran the clock read once");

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
        "thawed child-owned-fiber domain reloads the saved clock read (147)"
    );
}

const SRC_NESTED: &str = r#"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 65536
  i32.store v1 v0
  v2 = i64.const 0
  v3 = i64.const 0
  v4 = thread.spawn 1 v2 v3
  v5 = i32.const 0
  v6 = call.cap 2 0 (i32) -> (i64) v0 (v5)
  v7_st, v7 = thread.join v4
  v8 = i64.add v6 v7
  return v8
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 65536
  v3 = i32.load v2
  v4 = i64.const 0
  v5 = i64.const 0
  v6 = thread.spawn 2 v4 v5
  v7 = i32.const 0
  v8 = call.cap 2 0 (i32) -> (i64) v3 (v7)
  v9_st, v9 = thread.join v6
  v10 = i64.add v8 v9
  return v10
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 65536
  v3 = i32.load v2
  v4 = i32.const 0
  v5 = call.cap 2 0 (i32) -> (i64) v3 (v4)
  return v5
  }
}
"#;

#[test]
fn nested_spawn_tree_freezes_and_thaws() {
    let inst = instrument_src(SRC_NESTED);

    let want = {
        let mut h = TestHost::new();
        h.set_durable(true);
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
    assert_eq!(want, vec![129], "uninterrupted: 42 + 43 + 44");

    let (harvest, snap, clock_after) = {
        let mut h = TestHost::new();
        h.set_durable(true);
        h.set_clock_ns(42);
        let clk = h.grant_clock();
        let mut win = init_durable_window(WINDOW, TEST_ARENA);
        write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
        let (r, snap, out) = h.run_capture(&inst, 0, &[i64::from(clk)], 1_000_000, &win, SIZE_LOG2);
        assert!(r.is_ok(), "freeze placeholder: {r:?}");
        (
            *out.freeze_harvest.expect("freeze harvest"),
            snap,
            h.clock_ns(),
        )
    };
    assert_eq!(harvest.threads.len(), 2, "child + grandchild both captured");
    let mut by_task = harvest.threads.clone();
    by_task.sort_by_key(|f| f.task);
    assert_eq!(
        (by_task[0].task, by_task[0].parent_task),
        (1, 0),
        "child: task 1, parent root"
    );
    assert_eq!(
        (by_task[1].task, by_task[1].parent_task),
        (2, 1),
        "grandchild: task 2, parent child"
    );
    assert_eq!(
        clock_after, 45,
        "three clock reads ran once each (42,43,44 → 45)"
    );

    let r_thaw = {
        let mut win = snap.clone();
        begin_thaw(&mut win, TEST_ARENA, 0);
        let mut h = TestHost::new();
        h.set_durable(true);
        h.set_clock_ns(99);
        let clk = h.grant_clock();
        h.set_thaw(thaw_seed_from_harvest(&harvest, TEST_ARENA));
        let (r, _, _) = h.run_capture(&inst, 0, &[i64::from(clk)], 1_000_000, &win, SIZE_LOG2);
        r
    };
    assert_eq!(
        r_thaw,
        Ok(want),
        "thawed nested tree reloads its saved clock reads (129), not re-issued ones (300)"
    );
}

#[test]
fn a_frozen_threads_entry_is_paid_once() {
    let inst = instrument();
    const BUDGET: u64 = 1_000_000;

    let unfrozen = {
        let mut h = TestHost::new();
        h.set_durable(true);
        h.set_clock_ns(42);
        let clk = h.grant_clock();
        let (r, _, out) = h.run_capture(
            &inst,
            0,
            &[i64::from(clk)],
            BUDGET,
            &init_durable_window(WINDOW, TEST_ARENA),
            SIZE_LOG2,
        );
        assert_eq!(r, Ok(vec![95]));
        out.fuel_used
    };
    assert_eq!(unfrozen, 2, "the root's entry and the thread's");

    let (harvest, snap, clock_after, freeze) = {
        let mut h = TestHost::new();
        h.set_durable(true);
        h.set_clock_ns(42);
        let clk = h.grant_clock();
        let mut win = init_durable_window(WINDOW, TEST_ARENA);
        write_state(&mut win, TEST_ARENA, STATE_UNWINDING);
        let (r, snap, out) = h.run_capture(&inst, 0, &[i64::from(clk)], BUDGET, &win, SIZE_LOG2);
        assert!(r.is_ok(), "freeze returns a placeholder: {r:?}");
        (
            *out.freeze_harvest.expect("freeze harvest"),
            snap,
            h.clock_ns(),
            out.fuel_used,
        )
    };
    assert_eq!(harvest.threads.len(), 1, "the thread was captured");
    assert_eq!(freeze, unfrozen, "the freeze paid the thread's entry, once");

    let thaw = {
        let mut win = snap.clone();
        begin_thaw(&mut win, TEST_ARENA, 0);
        let mut h = TestHost::new();
        h.set_durable(true);
        h.set_clock_ns(clock_after);
        let clk = h.grant_clock();
        h.set_thaw(thaw_seed_from_harvest(&harvest, TEST_ARENA));
        let (r, _, out) = h.run_capture(&inst, 0, &[i64::from(clk)], BUDGET, &win, SIZE_LOG2);
        assert_eq!(r, Ok(vec![95]), "the thaw ends as the unfrozen run");
        out.fuel_used
    };
    // Root entry (1) + root rewind back-edge (1) + child rewind back-edge (1) = 3 under the
    // unified `BudgetTree` (if the restored thread had paid a second entry charge, this would be 4).
    assert_eq!(thaw, 3, "the thaw pays no thread entry");
}
