//! **Dirty-aware checkpoint restores, single-seek source-line `stepBack`, and cross-thread
//! `thread.spawn` rewind parity** (`#3337`, `#3338`).
//!
//! With the legacy `UndoJournal` retired (`#3337`), time-travel reverse stepping runs over a single
//! unified mechanism: `CheckpointLadder<Checkpoint>` + dirty-aware `PageImage` restore
//! (`O(|dirty|)` pages rather than full-window scans) + single-seek `step_back_source_line` over
//! `StoppableTurn` history.

use temen_dap::{BytecodeBackend, Debuggee, Value};
use temen_text::parse_module;

/// A counter loop that stores its running sum to the window each iteration, so a faithful backward
/// step has to put back both the call stack and the window bytes.
const LOOP_WITH_MEM: &str = "\
memory 16
func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.const 0
  br 1(v0, v1)
}
block 1 (v2: i32, v3: i32) {
  v4 = i32.eqz v2
  br_if v4 2(v3) 3(v2, v3)
}
block 2 (v5: i32) {
  return v5
}
block 3 (v6: i32, v7: i32) {
  v8 = i32.add v7 v6
  v9 = i64.const 16384
  i32.store v9 v8
  v10 = i32.const -1
  v11 = i32.add v6 v10
  br 1(v11, v8)
  }
}";

/// Multi-line program with `-g` source mapping where each source line spans multiple IR ops.
const MULTI_OP_LINES: &str = r#"
memory 16
func () -> (i32) {
block 0 () {
  v0 = i32.const 10
  v1 = i32.const 20
  v2 = i32.add v0 v1
  v3 = i32.const 30
  v4 = i32.add v2 v3
  v5 = i64.const 16384
  i32.store v5 v4
  v6 = i32.const 1
  v7 = i32.add v4 v6
  return v7
  }
}

debug.file 0 "/work/lines.c"
debug.fname 0 "main"
debug.loc 0 0 0 0 1 1
debug.loc 0 0 1 0 1 1
debug.loc 0 0 2 0 1 1
debug.loc 0 0 3 0 2 1
debug.loc 0 0 4 0 2 1
debug.loc 0 0 5 0 2 1
debug.loc 0 0 6 0 3 1
debug.loc 0 0 7 0 3 1
debug.loc 0 0 8 0 3 1
"#;

/// Multithreaded program (`thread.spawn` + `thread.join`) mutating shared window cells across two
/// threads (`#3338` regression pin).
const THREAD_SPAWN_MEM: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  vsp = i64.const 0
  va = i64.const 100
  vt = thread.spawn 1 vsp va
  vaddr = i64.const 16384
  v1 = i64.const 1
  v_a = i64.atomic.rmw.add vaddr v1
  v2 = i64.const 2
  v_b = i64.atomic.rmw.add vaddr v2
  v3 = i64.const 3
  v_c = i64.atomic.rmw.add vaddr v3
  vj_st, vj = thread.join vt
  vsum = i64.load vaddr
  vtot = i64.add vsum vj
  return vtot
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, arg: i64) {
  vaddr = i64.const 16384
  v10 = i64.const 10
  v_x = i64.atomic.rmw.add vaddr v10
  v20 = i64.const 20
  v_y = i64.atomic.rmw.add vaddr v20
  vout = i64.add arg v20
  return vout
  }
}
"#;

fn backend(src: &str, args: &[Value]) -> BytecodeBackend {
    let m = parse_module(src).expect("parses");
    BytecodeBackend::new(m, 0, args, u64::MAX, false, Vec::new(), false, None, None)
        .expect("bytecode backend")
}

fn observe(b: &mut BytecodeBackend) -> (u64, u64, Vec<u8>) {
    (
        b.turn(),
        b.clock(),
        b.read_window(16384, 8).unwrap_or_default(),
    )
}

/// Consecutive `step_back()` calls hit the dirty-aware `PageImage::restore_bytecode_mem_tracked`
/// fast path (`O(|dirty|)` pages) and match a cold from-0 oracle byte-for-byte.
#[test]
fn step_back_uses_dirty_fast_restore_and_agrees_with_cold_oracle() {
    let mut hot = backend(LOOP_WITH_MEM, &[Value::I32(400)]);
    for _ in 0..3000 {
        hot.step();
    }
    let mut walked = Vec::new();
    for _ in 0..40 {
        hot.step_back();
        walked.push(observe(&mut hot));
    }
    let (fast_restores, full_restores) = hot.rewind_restore_counts();
    assert!(
        fast_restores >= 39,
        "consecutive rewinds to the same checkpoint must hit dirty-aware fast path \
         (fast={fast_restores}, full={full_restores})"
    );

    for (turn, clock, mem) in walked {
        let mut cold = backend(LOOP_WITH_MEM, &[Value::I32(400)]);
        cold.seek(turn);
        assert_eq!(observe(&mut cold), (turn, clock, mem));
    }
}

/// Source-line `step_back_source_line` computes the target turn from `StoppableTurn` history in
/// memory and executes **one** checkpoint-ladder rewind (not one rewind per IR op on the line).
#[test]
fn step_back_source_line_uses_single_rewind_per_line() {
    let mut b = backend(MULTI_OP_LINES, &[]);
    // Advance onto line 3 (inst 6..8).
    for _ in 0..7 {
        b.step();
    }
    assert_eq!(b.rewind_restore_counts(), (0, 0));

    // One source-line step back from line 3 -> first op of line 2 (inst 3) in ONE rewind!
    b.step_back_source_line(false);
    let (fast1, full1) = b.rewind_restore_counts();
    assert_eq!(
        fast1 + full1,
        1,
        "stepping back a 3-op source line must perform exactly 1 rewind, got fast={fast1} full={full1}"
    );
    assert_eq!(b.frame_pcs()[0].inst, 3, "lands on first op of line 2");

    // Second source-line step back from line 2 -> first op of line 1 (inst 0) in ONE more rewind!
    b.step_back_source_line(false);
    let (fast2, full2) = b.rewind_restore_counts();
    assert_eq!(
        fast2 + full2,
        2,
        "second source-line step back must add exactly 1 rewind, got fast={fast2} full={full2}"
    );
    assert_eq!(b.frame_pcs()[0].inst, 0, "lands on first op of line 1");
}

/// Regression pin (`#3338`): stepping backward across `thread.spawn` and interleaved worker writes
/// via `BytecodeBackend` reproduces the exact turn, clock, and shared-window state of a cold
/// from-0 replay at every step.
#[test]
fn step_back_across_thread_spawn_matches_cold_oracle() {
    let mut warm = backend(THREAD_SPAWN_MEM, &[]);
    let final_stop = warm.run_until_stop();
    assert_eq!(
        final_stop,
        temen_dap::Stop::Finished(Ok(vec![Value::I64(1 + 2 + 3 + 10 + 20 + 120)]))
    );

    let end_turn = warm.turn();
    assert!(end_turn >= 10, "threaded program ran multiple turns");

    // Walk backward all the way across `thread.join`, worker ops, and `thread.spawn` to turn 0.
    for _ in 0..end_turn {
        warm.step_back();
        let obs = observe(&mut warm);
        let mut cold = backend(THREAD_SPAWN_MEM, &[]);
        cold.seek(obs.0);
        assert_eq!(
            obs,
            observe(&mut cold),
            "step_back across thread.spawn drifted at turn {}",
            obs.0
        );
        if obs.0 == 0 {
            break;
        }
    }
    assert_eq!(warm.turn(), 0);
    // Re-running to completion after rewinding across `thread.spawn` reproduces the exact return.
    assert_eq!(
        warm.run_until_stop(),
        temen_dap::Stop::Finished(Ok(vec![Value::I64(1 + 2 + 3 + 10 + 20 + 120)]))
    );
}
