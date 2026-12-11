//! Stage 3b-2b (`#3191`): DAP feature-parity tests for `temen-bytecode::debug`,
//! `temen-runtime::RuntimeDebugSession`, `StdPowerbox` blocking stdin / stream rewind, and
//! `DeclaredCapHub` (`hostCaps`).

use std::sync::{Arc, Mutex};

use temen_ir::{DebugInfo, FuncName, Loc, VarInfo, VarLoc};
use temen_kernel::{ContextExit, Trap};
use temen_runtime::debug::{
    func_name, BlockedOn, IrPc, JournalPolicy, MemEvent, SchedTraceEvent, ValueSite, VarValue,
};
use temen_runtime::{
    compile_bytecode, CapRouter, DebugStop, DeclaredCapHub, GrantKind, InitialGrant, RunConfig,
    RuntimeDebugSession, StdPowerbox,
};

fn parse(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).expect("parse IR");
    temen_verify::verify_module(&m).expect("verify IR");
    m
}

#[test]
fn dap_access_sink_observes_load_store_copy_fill_and_atomic_rmw() {
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  p0 = i64.const 32768
  v42 = i64.const 42
  i64.store p0 v42
  v0 = i64.load p0
  p1 = i64.const 32800
  fill_val = i32.const 7
  fill_len = i64.const 16
  mem.fill p1 fill_val fill_len
  p2 = i64.const 32832
  copy_len = i64.const 8
  mem.copy p2 p1 copy_len
  one = i64.const 1
  old = i64.atomic.rmw.add p0 one
  r = i64.add v0 old
  return r
}
}
"#,
    );

    let eng = compile_bytecode(&m).expect("compile");
    let mut sess = RuntimeDebugSession::new(eng, 0, &[], RunConfig::default()).expect("sess");
    let events: Arc<Mutex<Vec<(u64, usize, MemEvent)>>> = Arc::new(Mutex::new(Vec::new()));
    let ev_sink = Arc::clone(&events);
    sess.set_access_sink(Some(Box::new(move |turn, task, ev| {
        ev_sink.lock().unwrap().push((turn, task, ev));
    })));

    assert_eq!(
        sess.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![84]))
    );

    let got: Vec<MemEvent> = events.lock().unwrap().iter().map(|&(_, _, e)| e).collect();
    assert_eq!(
        got,
        vec![
            MemEvent::Store {
                addr: 32768,
                width: 8
            },
            MemEvent::Load {
                addr: 32768,
                width: 8
            },
            MemEvent::Fill {
                dst: 32800,
                len: 16
            },
            MemEvent::Copy {
                dst: 32832,
                src: 32800,
                len: 8
            },
            MemEvent::AtomicRmw {
                addr: 32768,
                width: 8
            },
        ]
    );
}

#[test]
fn dap_sched_trace_sched_sink_and_blocked_on_across_futex_and_join() {
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  ; Spawn worker (func 1); worker waits on futex at 32768 while main spins a bit, then notifies.
  sp = i64.const 49152
  arg = i64.const 5
  th = thread.spawn 1 sp arg
  ; Give worker turns to run and park on futex 32768.
  n0 = i64.const 0
  br 1(th, n0)
}
block 1 (th: i32, i: i64) {
  lim = i64.const 20
  c = i64.lt_s i lim
  br_if c 2(th, i) 3(th)
}
block 2 (th: i32, i: i64) {
  one = i64.const 1
  ni = i64.add i one
  br 1(th, ni)
}
block 3 (th: i32) {
  addr = i64.const 32768
  v1 = i32.const 1
  i32.atomic.store addr v1
  woke = atomic.notify addr v1
  woke64 = i64.extend_i32_u woke
  st, res = thread.join th
  out = i64.add res woke64
  return out
}
}
func (i64, i64) -> (i64) {
block 0 (_sp: i64, x: i64) {
  addr = i64.const 32768
  exp = i32.const 0
  to = i64.const -1
  _w = i32.atomic.wait addr exp to
  r = call 2 (x)
  return r
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  ten = i64.const 10
  y = i64.add x ten
  return y
}
}
"#,
    );

    let eng = compile_bytecode(&m).expect("compile");
    let mut sess = RuntimeDebugSession::new(eng, 0, &[], RunConfig::default()).expect("sess");
    sess.set_sched_trace(true);
    let live_events: Arc<Mutex<Vec<SchedTraceEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let live_sink = Arc::clone(&live_events);
    sess.set_sched_sink(Some(Box::new(move |ev| {
        live_sink.lock().unwrap().push(*ev);
    })));

    let mut saw_futex_blocked = false;
    loop {
        if !sess.blocked_on().is_empty() {
            let b = sess.blocked_on();
            if b.iter().any(|&(_, kind)| kind == BlockedOn::Futex(32768)) {
                saw_futex_blocked = true;
            }
        }
        match sess.step_in() {
            DebugStop::Step => continue,
            DebugStop::Exited(exit) => {
                assert_eq!(exit, ContextExit::Returned(vec![16]));
                break;
            }
            other => panic!("unexpected stop: {other:?}"),
        }
    }

    assert!(
        saw_futex_blocked,
        "must observe worker BlockedOn::Futex(32768)"
    );
    let trace = sess.sched_trace().expect("sched_trace enabled");
    assert_eq!(trace, live_events.lock().unwrap().as_slice());

    assert!(trace
        .iter()
        .any(|e| matches!(e, SchedTraceEvent::Spawn { parent: 0, .. })));
    assert!(trace
        .iter()
        .any(|e| matches!(e, SchedTraceEvent::ParkWait { key: 32768, .. })));
    assert!(trace
        .iter()
        .any(|e| matches!(e, SchedTraceEvent::WakeNotify { waker: 0, .. })));
    assert!(trace
        .iter()
        .any(|e| matches!(e, SchedTraceEvent::Call { func: 2, .. })));
    assert!(trace
        .iter()
        .any(|e| matches!(e, SchedTraceEvent::Return { .. })));
    assert!(trace
        .iter()
        .any(|e| matches!(e, SchedTraceEvent::Join { task: 0, .. })));
}

#[test]
fn dap_single_thread_sched_seed_and_force_switch() {
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  sp = i64.const 49152
  arg = i64.const 12
  th = thread.spawn 1 sp arg
  i0 = i64.const 0
  br 1(th, i0)
}
block 1 (th: i32, i: i64) {
  lim = i64.const 12
  c = i64.lt_s i lim
  br_if c 2(th, i) 3(th, i)
}
block 2 (th: i32, i: i64) {
  one = i64.const 1
  ni = i64.add i one
  br 1(th, ni)
}
block 3 (th: i32, acc: i64) {
  _st, res = thread.join th
  out = i64.add acc res
  return out
}
}
func (i64, i64) -> (i64) {
block 0 (_sp: i64, n: i64) {
  i0 = i64.const 0
  br 1(n, i0)
}
block 1 (n: i64, i: i64) {
  c = i64.lt_s i n
  br_if c 2(n, i) 3(i)
}
block 2 (n: i64, i: i64) {
  one = i64.const 1
  ni = i64.add i one
  br 1(n, ni)
}
block 3 (acc: i64) {
  return acc
}
}
"#,
    );

    // 1. Test `single_thread` + `force_switch`.
    let eng = compile_bytecode(&m).expect("compile");
    let mut sess = RuntimeDebugSession::new(eng, 0, &[], RunConfig::default()).expect("sess");
    // Step until worker thread is spawned and runnable alongside root (ctx 0).
    while sess.threads().len() < 2 {
        assert_eq!(sess.step_in(), DebugStop::Step);
    }
    let threads = sess.threads();
    let root = threads[0].clone();
    let worker = threads[1].clone();
    assert!(sess.select_thread(root.domain, root.ctx));

    // With `single_thread(true)`, 5 consecutive steps MUST only run `root`.
    sess.set_single_thread(true);
    for _ in 0..5 {
        assert_eq!(sess.step_in(), DebugStop::Step);
        assert_eq!(sess.last_ran_thread(), Some((root.domain, root.ctx)));
    }
    sess.set_single_thread(false);

    // `force_switch(Some(worker))` forces the very next turn onto `worker`.
    assert_eq!(
        sess.force_switch(Some(u64::from(worker.ctx.0))),
        Some(u64::from(worker.ctx.0))
    );
    assert_eq!(sess.step_in(), DebugStop::Step);
    assert_eq!(sess.last_ran_thread(), Some((worker.domain, worker.ctx)));
    assert_eq!(
        sess.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![24]))
    );

    // 2. Test `sched_seed` determinism and variation across distinct seeds.
    let run_with_seed = |seed: u64| -> Vec<usize> {
        let eng = compile_bytecode(&m).expect("compile");
        let mut s = RuntimeDebugSession::new(eng, 0, &[], RunConfig::default()).expect("sess");
        s.set_sched_seed(Some(seed));
        s.set_sched_trace(true);
        assert_eq!(
            s.run_until_stop(),
            DebugStop::Exited(ContextExit::Returned(vec![24]))
        );
        s.sched_trace()
            .unwrap()
            .iter()
            .filter_map(|e| match *e {
                SchedTraceEvent::Turn { task, .. } => Some(task),
                _ => None,
            })
            .collect()
    };
    let s1_a = run_with_seed(101);
    let s1_b = run_with_seed(101);
    let s2 = run_with_seed(202);
    assert_eq!(s1_a, s1_b, "identical sched_seed must be deterministic");
    assert_ne!(s1_a, s2, "distinct sched_seeds should vary interleaving");
}

#[test]
fn dap_write_var_record_write_window_and_replay_across_seek() {
    let mut m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  p = i64.const 32768
  x = i64.const 10
  y = i64.const 5
  i64.store p y
  mem_v = i64.load p
  sum = i64.add x mem_v
  return sum
}
}
"#,
    );
    let mut di = DebugInfo::default();
    di.files.push("calc.temen".to_string());
    di.func_names.push(FuncName {
        func: 0,
        name: "compute_sum".to_string(),
    });
    di.locs.push(Loc {
        func: 0,
        block: 0,
        inst: 4,
        file: 0,
        line: 12,
        col: 1,
    });
    di.vars.push(VarInfo {
        func: 0,
        name: "x".to_string(),
        ty: "i64".to_string(),
        type_id: None,
        loc: VarLoc::Ssa { value: 1 }, // x = i64.const 10
        scope: None,
    });
    m.debug_info = Some(di);

    let eng = compile_bytecode(&m).expect("compile");
    let mut sess = RuntimeDebugSession::new(eng, 0, &[], RunConfig::default()).expect("sess");

    let di_arc = sess.debug_info().expect("debug_info");
    assert_eq!(func_name(&di_arc, 0), Some("compute_sum"));
    assert_eq!(
        sess.bind_line_with_line("calc.temen", 10),
        Some((
            12,
            IrPc {
                func: 0,
                block: 0,
                inst: 4
            }
        ))
    );
    let bp = IrPc {
        func: 0,
        block: 0,
        inst: 4, // right before `mem_v = i64.load p`
    };
    sess.add_breakpoint(bp);
    assert_eq!(sess.run_until_stop(), DebugStop::Breakpoint(bp));
    assert_eq!(
        sess.resolve_value_watch(0, "x"),
        Some((0, ValueSite::Single(1)))
    );
    assert!(matches!(
        sess.read_var(0, "x", 8),
        Some(VarValue::Reg(r)) if r.i64() == 10
    ));

    // Mutate SSA `x` from 10 -> 100 and memory at 32768 from 5 -> 23.
    assert!(sess.write_var(0, "x", 100, 8));
    assert!(sess.record_write_window(32768, &23i64.to_le_bytes()));
    assert!(matches!(
        sess.read_var(0, "x", 8),
        Some(VarValue::Reg(r)) if r.i64() == 100
    ));

    assert_eq!(
        sess.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![123]))
    );

    // Time-travel back to turn 0 and replay forward: recorded mutations MUST re-apply!
    assert_eq!(sess.seek(0), DebugStop::Step);
    sess.clear_breakpoints();
    assert_eq!(
        sess.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![123]))
    );
}

#[test]
fn dap_mem_map_info_fault_addr_and_post_trap_step_back() {
    let mut m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  valid = i64.const 32768
  val = i64.const 77
  i64.store valid val
  ptr = i64.const 256
  loaded = i64.load ptr
  return loaded
}
}
"#,
    );
    let mut di = DebugInfo::default();
    di.vars.push(VarInfo {
        func: 0,
        name: "ptr".to_string(),
        ty: "i64".to_string(),
        type_id: None,
        loc: VarLoc::Ssa { value: 2 }, // ptr = i64.const 256
        scope: None,
    });
    m.debug_info = Some(di);

    let eng = compile_bytecode(&m).expect("compile");
    let mut sess = RuntimeDebugSession::new(eng, 0, &[], RunConfig::default()).expect("sess");

    let map = sess.mem_map_info().expect("mem_map_info");
    assert!(map.page_size >= 4096 && map.page_size.is_power_of_two());
    assert_eq!(map.mapped % map.page_size, 0);
    assert!(map.mapped >= 65536);
    assert!(!map.page_runs.is_empty());

    // Run until NULL-guard fault at 0x100 (256).
    assert_eq!(
        sess.run_until_stop(),
        DebugStop::Exited(ContextExit::Trapped(Trap::MemoryFault))
    );
    assert_eq!(sess.fault_addr(), Some(256));
    let trap_turn = sess.turn();

    // Step backward right before the trapping load, fix `ptr` -> 32768, and resume cleanly!
    assert_eq!(sess.step_back(), DebugStop::Step);
    assert_eq!(sess.turn(), trap_turn - 1);
    assert!(matches!(
        sess.read_var(0, "ptr", 8),
        Some(VarValue::Reg(r)) if r.i64() == 256
    ));
    assert!(sess.write_var(0, "ptr", 32768, 8));
    assert_eq!(
        sess.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![77]))
    );
}

#[test]
fn dap_blocking_stdin_provide_stdin_and_stream_extra_state_hook() {
    let m = parse(
        r#"
memory 16
data 32768 "stdout"
data 32784 "stdin"
data 32800 "hi"
func () -> (i64) {
block 0 () {
  p_out_name = i64.const 32768
  l_out_name = i64.const 6
  h_out = self.resolve p_out_name l_out_name
  p_in_name = i64.const 32784
  l_in_name = i64.const 5
  h_in = self.resolve p_in_name l_in_name

  p_hi = i64.const 32800
  l_hi = i64.const 2
  _w0 = call.cap 0 1 (i64, i64) -> (i64) h_out (p_hi, l_hi)

  p_buf = i64.const 32832
  l_buf = i64.const 8
  n = call.cap 0 0 (i64, i64) -> (i64) h_in (p_buf, l_buf)
  _w1 = call.cap 0 1 (i64, i64) -> (i64) h_out (p_buf, n)
  return n
}
}
"#,
    );

    let pb = StdPowerbox::new(Vec::new());
    pb.set_stdin_blocking(true);
    let mut cfg = RunConfig::default();
    pb.configure_run(&mut cfg);

    let eng = compile_bytecode(&m).expect("compile");
    let mut sess = RuntimeDebugSession::new(eng, 0, &[], cfg).expect("sess");
    let pb_cap = Arc::clone(&pb);
    let pb_res = Arc::clone(&pb);
    sess.add_extra_state_hook(
        move || pb_cap.snapshot_streams(),
        move |snap| pb_res.restore_streams(snap),
    );

    // Runs past stdout write `"hi"`, then parks on blocking `stdin.read`.
    assert_eq!(sess.run_until_stop(), DebugStop::Idle);
    assert!(pb.is_stdin_parked());
    assert_eq!(pb.stdout(), b"hi");

    // Feed stdin bytes and wake the parked reader via `sess.wait_index()`.
    pb.provide_stdin(b"ok", Some(sess.wait_index()));
    assert!(!pb.is_stdin_parked());

    assert_eq!(
        sess.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![2]))
    );
    assert_eq!(pb.stdout(), b"hiok");

    // Rewinding to turn 0 must restore `StdPowerbox` streams back to empty via the extra-state hook.
    assert_eq!(sess.seek(0), DebugStop::Step);
    assert_eq!(pb.stdout(), b"");
}

#[test]
fn dap_declared_cap_hub_parks_and_resumes_with_provide_cap() {
    let m = parse(
        r#"
memory 16
data 32768 "gfx"
func () -> (i64) {
block 0 () {
  p = i64.const 32768
  l = i64.const 3
  h = self.resolve p l
  a = i64.const 10
  b = i64.const 20
  r = call.cap 99 7 (i64, i64) -> (i64) h (a, b)
  return r
}
}
"#,
    );

    let hub = DeclaredCapHub::new();
    let mut router = CapRouter::new();
    router.route_type(99, hub.handler("gfx"));
    let cfg = RunConfig {
        caps: Arc::new(router),
        initial_grants: vec![InitialGrant {
            name: "gfx".to_string(),
            kind: GrantKind::Host {
                type_id: 99,
                inner_handle: 1,
            },
        }],
        ..RunConfig::default()
    };

    let eng = compile_bytecode(&m).expect("compile");
    let mut sess = RuntimeDebugSession::new(eng, 0, &[], cfg).expect("sess");

    // Calling declared host cap `"gfx"` parks until the debugger supplies the result.
    assert_eq!(sess.run_until_stop(), DebugStop::Idle);
    let req = hub.pending_request().expect("pending declared cap request");
    assert_eq!(req.name, "gfx");
    assert_eq!(req.op, 7);
    assert_eq!(req.args, vec![10, 20]);
    assert_eq!(hub.get(req.id).as_ref(), Some(&req));

    assert!(hub.provide_cap(req.id, 777, Some(sess.wait_index())));
    assert!(hub.pending_request().is_none());

    assert_eq!(
        sess.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![777]))
    );
}

#[test]
fn dap_undo_journal_parity_and_budget_eviction_fallback() {
    // Tight loop writing 8 bytes per iteration into `[32768, 33568)`.
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  i0 = i64.const 0
  br 1(i0)
}
block 1 (i: i64) {
  lim = i64.const 80
  c = i64.lt_s i lim
  br_if c 2(i) 3(i)
}
block 2 (i: i64) {
  base = i64.const 32768
  eight = i64.const 8
  off = i64.mul i eight
  addr = i64.add base off
  val = i64.mul i i
  i64.store addr val
  one = i64.const 1
  ni = i64.add i one
  br 1(ni)
}
block 3 (n: i64) {
  return n
}
}
"#,
    );

    let make = || {
        let eng = compile_bytecode(&m).expect("compile");
        RuntimeDebugSession::new(eng, 0, &[], RunConfig::default()).expect("sess")
    };

    // Session A: armed UndoJournal (default policy).
    let mut fast = make();
    // Session B: cold checkpoint-replay oracle (journal disarmed).
    let mut cold = make();
    cold.set_journal_armed(false);

    // Advance both 500 turns.
    assert_eq!(fast.run_until_turn(500), DebugStop::Step);
    assert_eq!(cold.run_until_turn(500), DebugStop::Step);

    // Walk backward 40 turns on both and assert exact PC + memory parity at every step!
    for _ in 0..40 {
        assert!(fast.can_undo_to(fast.turn() - 1));
        assert_eq!(fast.step_back(), DebugStop::Step);
        assert_eq!(cold.step_back(), DebugStop::Step);
        assert_eq!(fast.turn(), cold.turn());
        assert_eq!(fast.current_ir_pc(), cold.current_ir_pc());
        assert_eq!(
            fast.read_window(32768, 640).unwrap(),
            cold.read_window(32768, 640).unwrap()
        );
    }
    assert_eq!(fast.backward_counts(), (40, 0));
    assert_eq!(cold.backward_counts(), (0, 40));

    // Session C: tight byte_budget forces eviction -> serves recent steps via UndoJournal and
    // older steps transparently via checkpoint-ladder replay, matching cold oracle byte-for-byte.
    let mut tight = make();
    tight.set_journal_policy(JournalPolicy {
        byte_budget: 64,
        segment_stride: 16,
    });
    let mut oracle = make();
    oracle.set_journal_armed(false);

    assert_eq!(tight.run_until_turn(500), DebugStop::Step);
    assert_eq!(oracle.run_until_turn(500), DebugStop::Step);

    for _ in 0..120 {
        assert_eq!(tight.step_back(), DebugStop::Step);
        assert_eq!(oracle.step_back(), DebugStop::Step);
        assert_eq!(tight.turn(), oracle.turn());
        assert_eq!(tight.current_ir_pc(), oracle.current_ir_pc());
        assert_eq!(
            tight.read_window(32768, 640).unwrap(),
            oracle.read_window(32768, 640).unwrap()
        );
    }
    let (undo_n, replay_n) = tight.backward_counts();
    assert!(
        undo_n > 0 && replay_n > 0,
        "tight budget must exercise both undo ({undo_n}) and replay fallback ({replay_n})"
    );
    assert_eq!(undo_n + replay_n, 120);
}

#[test]
fn debug_replay_preserves_host_answered_cap_park_to_wake_timing() {
    // Regression pin for #2558:
    // Root spawns a worker thread and counts up in memory at addr 32800.
    // The worker calls a declared host capability `"gfx"` (which parks until the host answers),
    // then stores `1` at flag addr 32808 and returns the host value.
    // While the worker is parked, root continues running across a `CHECKPOINT_STRIDE = 1024`
    // boundary. Only then does the host answer the cap.
    // On replay (from turn 0 AND from the mid-park checkpoint), the worker MUST stay parked until
    // the exact recorded wake turn, raise the flag at the exact live turn, and never re-invoke
    // the host capability.
    let m = parse(
        r#"
memory 16
data 32768 "gfx"
func () -> (i64) {
block 0 () {
  sp = i64.const 49152
  arg = i64.const 7
  tid = thread.spawn 1 sp arg
  i0 = i64.const 0
  br 1(tid, i0)
}
block 1 (tid: i32, i: i64) {
  lim = i64.const 400
  c = i64.lt_s i lim
  br_if c 2(tid, i) 3(tid, i)
}
block 2 (tid: i32, i: i64) {
  caddr = i64.const 32800
  i64.store caddr i
  one = i64.const 1
  ni = i64.add i one
  br 1(tid, ni)
}
block 3 (tid: i32, n: i64) {
  _st, wres = thread.join tid
  out = i64.add n wres
  return out
}
}
func (i64, i64) -> (i64) {
block 0 (_sp: i64, x: i64) {
  p = i64.const 32768
  l = i64.const 3
  h = self.resolve p l
  r = call.cap 99 7 (i64) -> (i64) h (x)
  faddr = i64.const 32808
  one = i64.const 1
  i64.store faddr one
  return r
}
}
"#,
    );

    let hub = DeclaredCapHub::new();
    let mut router = CapRouter::new();
    router.route_type(99, hub.handler("gfx"));
    let cfg = RunConfig {
        caps: Arc::new(router),
        initial_grants: vec![InitialGrant {
            name: "gfx".to_string(),
            kind: GrantKind::Host {
                type_id: 99,
                inner_handle: 1,
            },
        }],
        ..RunConfig::default()
    };

    let eng = compile_bytecode(&m).expect("compile");
    let mut sess = RuntimeDebugSession::new(eng, 0, &[], cfg).expect("sess");

    let read_i64 = |s: &RuntimeDebugSession, addr: u64| -> i64 {
        let b = s.read_window(addr, 8).expect("read");
        i64::from_le_bytes(b.try_into().unwrap())
    };

    // 1. Step until the worker parks on `"gfx"`.
    let req = loop {
        if let Some(req) = hub.pending_request() {
            break req;
        }
        assert_eq!(sess.step_in(), DebugStop::Step);
    };
    let park_turn = sess.turn();
    assert!(
        park_turn < 1024,
        "worker should park before checkpoint 1024 (parked at {park_turn})"
    );
    assert_eq!(
        read_i64(&sess, 32808),
        0,
        "flag must be 0 when worker parks"
    );

    // 2. Keep the worker parked while root runs past CHECKPOINT_STRIDE (1024), so a checkpoint is
    //    saved mid-park!
    let answer_at_turn = (park_turn + 200).max(1150);
    assert_eq!(sess.run_until_turn(answer_at_turn), DebugStop::Step);
    assert!(
        sess.checkpoint_count() >= 2,
        "must have saved a mid-park checkpoint at turn 1024"
    );
    assert_eq!(
        read_i64(&sess, 32808),
        0,
        "flag must still be 0 before host answers"
    );

    // 3. Answer the host cap now and step to find the exact turn `flag_turn` when flag becomes 1.
    assert!(hub.provide_cap(req.id, 4242, Some(sess.wait_index())));
    let flag_turn = loop {
        assert_eq!(sess.step_in(), DebugStop::Step);
        if read_i64(&sess, 32808) == 1 {
            break sess.turn();
        }
    };
    let counter_at_flag = read_i64(&sess, 32800);
    assert!(
        flag_turn > answer_at_turn,
        "flag raised at {flag_turn} must be strictly after answer turn {answer_at_turn}"
    );
    assert_eq!(
        sess.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![400 + 4242]))
    );
    assert!(
        hub.pending_request().is_none(),
        "no stray host requests after live run"
    );

    // 4. Replay from turn 0 across the entire park window:
    //    - Mid-park turn (`park_turn + 50`): flag MUST still be 0!
    assert_eq!(sess.seek(0), DebugStop::Step);
    assert_eq!(sess.seek(park_turn + 50), DebugStop::Step);
    assert_eq!(
        read_i64(&sess, 32808),
        0,
        "replay from 0 must keep worker parked at turn {}",
        park_turn + 50
    );
    //    - Turn just before `flag_turn`: flag MUST still be 0!
    assert_eq!(sess.seek(flag_turn - 1), DebugStop::Step);
    assert_eq!(
        read_i64(&sess, 32808),
        0,
        "replay from 0 must not raise flag before live flag_turn {flag_turn}"
    );
    //    - Exact `flag_turn`: flag MUST now be 1 with identical root counter!
    assert_eq!(sess.seek(flag_turn), DebugStop::Step);
    assert_eq!(
        read_i64(&sess, 32808),
        1,
        "replay from 0 must raise flag at exact live flag_turn {flag_turn}"
    );
    assert_eq!(read_i64(&sess, 32800), counter_at_flag);

    // 5. Replay from the mid-park checkpoint (turn 1024 -> target `flag_turn - 1` and `flag_turn`):
    assert_eq!(sess.seek(1030), DebugStop::Step);
    assert_eq!(
        read_i64(&sess, 32808),
        0,
        "mid-park checkpoint restore must keep worker parked at 1030"
    );
    assert_eq!(sess.seek(flag_turn - 1), DebugStop::Step);
    assert_eq!(
        read_i64(&sess, 32808),
        0,
        "mid-park checkpoint replay must not raise flag early"
    );
    assert_eq!(sess.seek(flag_turn), DebugStop::Step);
    assert_eq!(
        read_i64(&sess, 32808),
        1,
        "mid-park checkpoint replay must raise flag at exact live flag_turn {flag_turn}"
    );
    assert_eq!(read_i64(&sess, 32800), counter_at_flag);
    assert!(
        hub.pending_request().is_none(),
        "replay must never re-invoke live DeclaredCapHub"
    );
}
