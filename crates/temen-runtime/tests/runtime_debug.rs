//! Stage 2d (`#3203`): Zero-overhead DAP / debugger / time-travel tests over
//! `RuntimeDebugSession` (`Engine::Bytecode` + `DomainWorld`):
//! - Breakpoints (`IrPc`, `bind_line`, `source_loc`), `step_in` / `step_over` / `step_out`
//! - Memory watchpoints (`Read` / `Write` / `ReadWrite`) & SSA value watchpoints
//! - All 6 `VarLoc` forms (`Window`, `Ssa`, `SsaList`, `WindowVia`, `Fixed`, `Tls`) + lexical scopes
//! - Live process seams (`fork`, `execve`, `pspawn`) through `DomainWorld` (`#2554`)
//! - `DomainControl::set_paused(bool)` -> `DebugStop::Idle` -> resume (`#2615`)
//! - Deterministic `CapTape` + `SchedTape` + checkpoint-ladder `seek` & `step_back`

use std::sync::atomic::{AtomicI64, AtomicU32, Ordering};
use std::sync::Arc;

use temen_ir::{DebugInfo, Loc, SsaLoc, VarInfo, VarLoc};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainId, GuestMem, NoopLifecycleHooks, Trap, WaitIndex,
};
use temen_runtime::debug::{
    DebugInspector, DebugValue, InspectorStop, IrPc, ModulePc, StopReason, ValueSite, VarValue,
    WatchKind,
};
use temen_runtime::{
    compile_bytecode, CapHandler, CapResult, CloneDomainPlan, DebugStop, ExecImageSource,
    ForkedTwin, ReplaceImagePlan, RunConfig, RuntimeDebugSession, SpawnProcessPlan,
};

fn parse(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).expect("parse IR");
    temen_verify::verify_module(&m).expect("verify IR");
    m
}

#[test]
fn debug_breakpoints_stepping_and_source_locs() {
    let mut m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v10 = i64.const 10
  vr = call 1 (v10)
  v1 = i64.const 1
  vout = i64.add vr v1
  return vout
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  v2 = i64.const 2
  vy = i64.mul x v2
  v3 = i64.const 3
  vz = i64.add vy v3
  return vz
}
}
"#,
    );
    let mut di = DebugInfo::default();
    di.files.push("main.temen".to_string());
    di.locs.push(Loc {
        func: 0,
        block: 0,
        inst: 0,
        file: 0,
        line: 5,
        col: 1,
    });
    di.locs.push(Loc {
        func: 0,
        block: 0,
        inst: 1,
        file: 0,
        line: 6,
        col: 1,
    });
    di.locs.push(Loc {
        func: 1,
        block: 0,
        inst: 1,
        file: 0,
        line: 20,
        col: 3,
    });
    m.debug_info = Some(di);

    let eng = compile_bytecode(&m).expect("compile");
    let mut dbg = RuntimeDebugSession::new(eng, 0, &[], RunConfig::default()).expect("debug sess");

    // `bind_line` resolves main.temen:20 -> func 1, block 0, inst 1.
    let bp = dbg.bind_line("main.temen", 20).expect("bind line 20");
    assert_eq!(
        bp,
        IrPc {
            func: 1,
            block: 0,
            inst: 1
        }
    );
    dbg.add_breakpoint(bp);

    assert_eq!(dbg.run_until_stop(), DebugStop::Breakpoint(bp));
    assert_eq!(dbg.source_loc(), Some(("main.temen".to_string(), 20, 3)));
    // Call stack has 2 frames: func 1 (innermost) and func 0 (caller).
    let frames = dbg.frames();
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].func, 1);
    assert_eq!(frames[1].func, 0);

    // `step_out` exits func 1 back into func 0.
    dbg.remove_breakpoint(bp);
    assert_eq!(dbg.step_out(), DebugStop::Step);
    assert_eq!(dbg.frames().len(), 1);
    assert_eq!(dbg.frames()[0].func, 0);

    // Run to completion: 10 * 2 + 3 + 1 = 24.
    assert_eq!(
        dbg.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![24]))
    );
}

#[test]
fn debug_mem_and_value_watchpoints() {
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vp = i64.const 32768
  v42 = i64.const 42
  i64.store vp v42
  vgot = i64.load vp
  v1 = i64.const 1
  vsum = i64.add vgot v1
  return vsum
}
}
"#,
    );
    let eng = compile_bytecode(&m).expect("compile");
    let mut dbg = RuntimeDebugSession::new(eng, 0, &[], RunConfig::default()).expect("debug sess");

    let w_write = dbg.add_mem_watch(32768, 8, WatchKind::Write);
    let w_read = dbg.add_mem_watch(32768, 8, WatchKind::Read);
    // Watch SSA value `vsum` (val index 4 in func 0 block 0).
    let w_val = dbg.add_value_watch(0, ValueSite::Single(4));

    // Hits write watchpoint before `i64.store`.
    match dbg.run_until_stop() {
        DebugStop::MemWatch { id, access } => {
            assert_eq!(id, w_write);
            assert_eq!(access.addr, 32768);
            assert_eq!(access.len, 8);
            assert!(access.write);
        }
        other => panic!("expected Write MemWatch, got {other:?}"),
    }

    // Next stop hits read watchpoint before `i64.load`.
    match dbg.run_until_stop() {
        DebugStop::MemWatch { id, access } => {
            assert_eq!(id, w_read);
            assert_eq!(access.addr, 32768);
            assert_eq!(access.len, 8);
            assert!(!access.write);
        }
        other => panic!("expected Read MemWatch, got {other:?}"),
    }

    // Next stop hits SSA ValueWatch when `vsum = 43` is computed!
    match dbg.run_until_stop() {
        DebugStop::ValueWatch { id, value } => {
            assert_eq!(id, w_val);
            assert_eq!(value, 43);
        }
        other => panic!("expected ValueWatch, got {other:?}"),
    }

    assert_eq!(
        dbg.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![43]))
    );
}

#[test]
fn debug_var_all_six_varloc_forms_and_lexical_scopes() {
    // Function takes `sp` (param 0, val 0 -> used by `VarLoc::Window`) and sets up:
    // - Window: [sp + 8] = 0x11223344
    // - Ssa: val 2 = 77
    // - SsaList: val 2 before inst 8, val 3 (88) from inst 8 onward
    // - WindowVia: base = val 4 (36864), off = 16 -> [36880] = 0xAABBCCDD
    // - Fixed: [40960] = 0x55667788
    // - Tls: [tls_root + 24] = 0x99887766 (with tls_root = 45056)
    let mut m = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (sp: i64) {
  v_win = i32.const 287454020
  i32.store sp v_win offset=8
  v_ssa = i64.const 77
  v_ssa2 = i64.const 88
  v_via_base = i64.const 36864
  v_via_val = i32.const -1430532899
  i32.store v_via_base v_via_val offset=16
  v_fix_addr = i64.const 40960
  v_fix_val = i32.const 1432778632
  i32.store v_fix_addr v_fix_val offset=0
  v_tls_addr = i64.const 45080
  v_tls_val = i32.const -1719109786
  i32.store v_tls_addr v_tls_val offset=0
  v_end = i64.add v_ssa v_ssa2
  return v_end
}
}
"#,
    );

    let mut di = DebugInfo::default();
    di.files.push("vars.temen".to_string());
    di.tls_root = Some(45056);
    di.locs.push(Loc {
        func: 0,
        block: 0,
        inst: 13,
        file: 0,
        line: 15,
        col: 1,
    });

    // 1. Window (sp + 8)
    di.vars.push(VarInfo {
        func: 0,
        name: "win_var".into(),
        ty: "u32".into(),
        loc: VarLoc::Window { off: 8 },
        type_id: None,
        scope: None,
    });
    // 2. Ssa (val 2 = v_ssa = 77)
    di.vars.push(VarInfo {
        func: 0,
        name: "ssa_var".into(),
        ty: "i64".into(),
        loc: VarLoc::Ssa { value: 2 },
        type_id: None,
        scope: None,
    });
    // 3. SsaList (switches from val 2 at inst 2 to val 3 at inst 8)
    di.vars.push(VarInfo {
        func: 0,
        name: "list_var".into(),
        ty: "i64".into(),
        loc: VarLoc::SsaList(vec![
            SsaLoc {
                block: 0,
                inst: 2,
                value: 2,
            },
            SsaLoc {
                block: 0,
                inst: 8,
                value: 3,
            },
        ]),
        type_id: None,
        scope: None,
    });
    // 4. WindowVia (base = val 4 = 36864, off = 16)
    di.vars.push(VarInfo {
        func: 0,
        name: "via_var".into(),
        ty: "u32".into(),
        loc: VarLoc::WindowVia {
            base: vec![SsaLoc {
                block: 0,
                inst: 4,
                value: 4,
            }],
            off: 16,
        },
        type_id: None,
        scope: None,
    });
    // 5. Fixed (addr = 40960)
    di.vars.push(VarInfo {
        func: 0,
        name: "fixed_var".into(),
        ty: "u32".into(),
        loc: VarLoc::Fixed { addr: 40960 },
        type_id: None,
        scope: None,
    });
    // 6. Tls (off = 24 -> 45056 + 24 = 45080)
    di.vars.push(VarInfo {
        func: 0,
        name: "tls_var".into(),
        ty: "u32".into(),
        loc: VarLoc::Tls { off: 24 },
        type_id: None,
        scope: None,
    });
    // Shadowed variable: outer scope (1..=30) = val 2 (77); inner scope (10..=20) = val 3 (88).
    di.vars.push(VarInfo {
        func: 0,
        name: "shadow".into(),
        ty: "i64".into(),
        loc: VarLoc::Ssa { value: 2 },
        type_id: None,
        scope: Some((1, 30)),
    });
    di.vars.push(VarInfo {
        func: 0,
        name: "shadow".into(),
        ty: "i64".into(),
        loc: VarLoc::Ssa { value: 3 },
        type_id: None,
        scope: Some((10, 20)),
    });
    m.debug_info = Some(di);

    let eng = compile_bytecode(&m).expect("compile");
    let mut dbg =
        RuntimeDebugSession::new(eng, 0, &[32768], RunConfig::default()).expect("debug sess");

    // Break at `v_end = i64.add` (inst 13): all 6 stores and SSA values are live!
    let bp = IrPc {
        func: 0,
        block: 0,
        inst: 13,
    };
    dbg.add_breakpoint(bp);
    assert_eq!(dbg.run_until_stop(), DebugStop::Breakpoint(bp));

    // Check ALL 6 VarLoc forms + addresses + inner lexical scope shadowing!
    assert_eq!(dbg.var_addr(0, "win_var"), Some(32776));
    assert_eq!(
        dbg.read_var(0, "win_var", 4),
        Some(VarValue::Bytes(0x1122_3344u32.to_le_bytes().to_vec()))
    );

    match dbg.read_var(0, "ssa_var", 8) {
        Some(VarValue::Reg(r)) => assert_eq!(r.i64(), 77),
        other => panic!("expected Ssa Reg(77), got {other:?}"),
    }

    match dbg.read_var(0, "list_var", 8) {
        Some(VarValue::Reg(r)) => assert_eq!(r.i64(), 88),
        other => panic!("expected SsaList Reg(88), got {other:?}"),
    }

    assert_eq!(dbg.var_addr(0, "via_var"), Some(36880));
    assert_eq!(
        dbg.read_var(0, "via_var", 4),
        Some(VarValue::Bytes(0xAABB_CCDDu32.to_le_bytes().to_vec()))
    );

    assert_eq!(dbg.var_addr(0, "fixed_var"), Some(40960));
    assert_eq!(
        dbg.read_var(0, "fixed_var", 4),
        Some(VarValue::Bytes(0x5566_7788u32.to_le_bytes().to_vec()))
    );

    assert_eq!(dbg.var_addr(0, "tls_var"), Some(45080));
    assert_eq!(
        dbg.read_var(0, "tls_var", 4),
        Some(VarValue::Bytes(0x9988_7766u32.to_le_bytes().to_vec()))
    );

    // Inner lexical scope 1 shadows outer scope 0 at inst 13 (`val 4 = 88`).
    match dbg.read_var(0, "shadow", 8) {
        Some(VarValue::Reg(r)) => assert_eq!(r.i64(), 88),
        other => panic!("expected inner shadowed Reg(88), got {other:?}"),
    }

    assert_eq!(
        dbg.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![165]))
    );
}

#[test]
fn debug_honors_domain_control_set_paused_and_returns_idle_2615() {
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  br 1 (v0)
}
block 1 (vi: i64) {
  v1 = i64.const 1
  vn = i64.add vi v1
  v10 = i64.const 10
  vlt = i64.lt_s vn v10
  br_if vlt 1 (vn) 2 (vn)
}
block 2 (vr: i64) {
  return vr
}
}
"#,
    );
    let eng = compile_bytecode(&m).expect("compile");
    let mut dbg = RuntimeDebugSession::new(eng, 0, &[], RunConfig::default()).expect("debug sess");
    let ctl = dbg.domain_ctl();

    // Advance a few turns, then pause via `DomainControl::set_paused(true)`.
    assert_eq!(dbg.run_until_turn(5), DebugStop::Step);
    assert_eq!(dbg.turn(), 5);

    ctl.set_paused(true);
    // Scheduler MUST skip paused domain and return `DebugStop::Idle` (`#2615`) without advancing!
    assert_eq!(dbg.run_until_stop(), DebugStop::Idle);
    assert_eq!(dbg.turn(), 5);
    let threads = dbg.threads();
    assert_eq!(threads.len(), 1);
    assert!(threads[0].paused);

    // Still Idle on repeated step_in while paused.
    assert_eq!(dbg.step_in(), DebugStop::Idle);
    assert_eq!(dbg.turn(), 5);

    // Resume via `set_paused(false)` -> finishes cleanly!
    ctl.set_paused(false);
    assert_eq!(
        dbg.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![10]))
    );
}

#[test]
fn debug_process_seams_fork_execve_and_pspawn_live_2554() {
    // Child target executed via `execve` and `pspawn`: signals op=99 with arg 555 and returns 555.
    let target = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  v555 = i64.const 555
  vr = call.cap 300 99 (i64) -> (i64) vh (v555)
  return vr
}
}
"#,
    );
    let target_eng = compile_bytecode(&target).expect("compile target");

    // Parent: calls `fork` (op=0); child calls `execve` (op=1); parent calls `pspawn` (op=2) and
    // returns `fork_pid + pspawn_pid`.
    let parent = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  vfpid = call.cap 300 0 () -> (i64) vh ()
  v0 = i64.const 0
  vis_child = i64.eq vfpid v0
  br_if vis_child 1 () 2 (vfpid)
}
block 1 () {
  vh = i32.const 1
  vdead = call.cap 300 1 () -> (i64) vh ()
  return vdead
}
block 2 (vfpid: i64) {
  vh = i32.const 1
  vspid = call.cap 300 2 () -> (i64) vh ()
  vwait = call.cap 300 3 () -> (i64) vh ()
  vsum = i64.add vfpid vspid
  return vsum
}
}
"#,
    );

    struct SeamCap {
        target: temen_runtime::Engine,
        hits: Arc<AtomicU32>,
        waits: Arc<std::sync::Mutex<Option<Arc<WaitIndex>>>>,
    }

    impl CapHandler for SeamCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            if op == 99 {
                let n = self.hits.fetch_add(1, Ordering::AcqRel) + 1;
                if n >= 2 {
                    if let Some(ref w) = *self.waits.lock().unwrap() {
                        w.notify_all(
                            temen_kernel::WaitKey::Object(temen_kernel::WaitableId(30099)),
                            temen_kernel::WakeReason::Ready,
                        );
                    }
                }
                return CapOutcome::Ready(vec![args.first().copied().unwrap_or(0)]);
            }
            if op == 3 {
                if self.hits.load(Ordering::Acquire) >= 2 {
                    return CapOutcome::Ready(vec![0]);
                }
                return CapOutcome::Park {
                    key: temen_kernel::WaitKey::Object(temen_kernel::WaitableId(30099)),
                    deadline: None,
                    interruptible: true,
                };
            }
            CapOutcome::Ready(vec![0])
        }

        fn call_ex(
            &self,
            domain: DomainId,
            ctx: ContextId,
            handle: i32,
            type_id: u32,
            op: u32,
            args: &[i64],
            mem: Option<&dyn GuestMem>,
        ) -> CapResult {
            match op {
                0 => {
                    let target = self.target.clone();
                    let hits = Arc::clone(&self.hits);
                    let waits_slot = Arc::clone(&self.waits);
                    CapResult::CloneDomain(Box::new(CloneDomainPlan {
                        child_pid: Some(10),
                        fork_factory: Box::new(move |_pid, _did, _ctl, w: Arc<WaitIndex>| {
                            *waits_slot.lock().unwrap() = Some(w);
                            Some(ForkedTwin {
                                hooks: Arc::new(NoopLifecycleHooks),
                                caps: Arc::new(SeamCap {
                                    target,
                                    hits,
                                    waits: waits_slot,
                                }),
                                abandon: None,
                            })
                        }),
                    }))
                }
                1 => CapResult::ReplaceImage(Box::new(ReplaceImagePlan {
                    source: ExecImageSource::Compiled(self.target.clone()),
                    args_blob: None,
                    keep_handles: None,
                    named_grants: None,
                    on_commit: Box::new(|_| {}),
                    on_rollback: None,
                })),
                2 => {
                    let target = self.target.clone();
                    let hits = Arc::clone(&self.hits);
                    let waits_slot = Arc::clone(&self.waits);
                    CapResult::SpawnProcess(Box::new(SpawnProcessPlan {
                        child_pid: Some(20),
                        fork_factory: Box::new(move |_pid, _did, _ctl, w: Arc<WaitIndex>| {
                            *waits_slot.lock().unwrap() = Some(w);
                            Some(ForkedTwin {
                                hooks: Arc::new(NoopLifecycleHooks),
                                caps: Arc::new(SeamCap {
                                    target: target.clone(),
                                    hits,
                                    waits: waits_slot,
                                }),
                                abandon: None,
                            })
                        }),
                        image: ReplaceImagePlan {
                            source: ExecImageSource::Compiled(self.target.clone()),
                            args_blob: None,
                            keep_handles: None,
                            named_grants: None,
                            on_commit: Box::new(|_| {}),
                            on_rollback: None,
                        },
                    }))
                }
                _ => CapResult::Kernel(self.call(domain, ctx, handle, type_id, op, args, mem)),
            }
        }
    }

    let hits = Arc::new(AtomicU32::new(0));
    let waits = Arc::new(std::sync::Mutex::new(None));
    let cfg = RunConfig {
        caps: Arc::new(SeamCap {
            target: target_eng,
            hits: Arc::clone(&hits),
            waits,
        }),
        ..RunConfig::default()
    };
    let mut dbg =
        RuntimeDebugSession::new(compile_bytecode(&parent).expect("compile"), 0, &[], cfg)
            .expect("debug sess");

    // Must run live through `fork`, `execve`, and `pspawn` with ZERO `Declined` traps (`#2554`)!
    assert_eq!(
        dbg.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![30]))
    );
    assert_eq!(
        hits.load(Ordering::Acquire),
        2,
        "both fork+execve and pspawn children executed op=99 inside debug session"
    );
    assert!(
        !dbg.cap_tape().records.is_empty(),
        "CapTape recorded live process seam calls"
    );
}

#[test]
fn debug_time_travel_checkpoint_ladder_seek_and_step_back() {
    // Runs > 1500 turns (crossing CHECKPOINT_STRIDE = 1024), mutating [32768] each iteration and
    // calling a non-deterministic counter capability so deterministic CapTape replay is proven!
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh = i32.const 1
  vseed = call.cap 400 0 () -> (i64) vh ()
  vp = i64.const 32768
  i64.store vp vseed
  v0 = i64.const 0
  br 1 (v0)
}
block 1 (vi: i64) {
  vp = i64.const 32768
  vcur = i64.load vp
  v1 = i64.const 1
  vnext_val = i64.add vcur v1
  i64.store vp vnext_val
  vnext_i = i64.add vi v1
  vlim = i64.const 250
  vlt = i64.lt_s vnext_i vlim
  br_if vlt 1 (vnext_i) 2 (vnext_val)
}
block 2 (vr: i64) {
  return vr
}
}
"#,
    );

    struct NonDetCap {
        counter: AtomicI64,
    }

    impl CapHandler for NonDetCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            _args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            // Returns a DIFFERENT value if re-called (proving CapTape replay didn't re-invoke!).
            let v = self.counter.fetch_add(1000, Ordering::AcqRel) + 1000;
            CapOutcome::Ready(vec![v])
        }
    }

    let cfg = RunConfig {
        caps: Arc::new(NonDetCap {
            counter: AtomicI64::new(0),
        }),
        ..RunConfig::default()
    };
    let mut dbg = RuntimeDebugSession::new(compile_bytecode(&m).expect("compile"), 0, &[], cfg)
        .expect("debug sess");

    // Step to turn 100 and record exact memory snapshot at turn 100.
    assert_eq!(dbg.run_until_turn(100), DebugStop::Step);
    assert_eq!(dbg.turn(), 100);
    let mem_at_100 = dbg.read_window(32768, 8).expect("read mem@100");
    let pc_at_100 = dbg.current_ir_pc();

    // Advance past CHECKPOINT_STRIDE (1024) to turn 1300!
    assert_eq!(dbg.run_until_turn(1300), DebugStop::Step);
    assert_eq!(dbg.turn(), 1300);
    assert!(
        dbg.checkpoint_count() >= 2,
        "checkpoint ladder must have saved turn 0 and turn 1024"
    );
    let mem_at_1300 = dbg.read_window(32768, 8).expect("read mem@1300");
    assert_ne!(mem_at_1300, mem_at_100);

    // Seek backward across the checkpoint boundary to turn 100: must replay CapTape (seed = 1000,
    // NOT 2000!) and restore exact window bytes & IR PC!
    assert_eq!(dbg.seek(100), DebugStop::Step);
    assert_eq!(dbg.turn(), 100);
    assert_eq!(dbg.current_ir_pc(), pc_at_100);
    assert_eq!(dbg.read_window(32768, 8).expect("read rewound"), mem_at_100);

    // `step_back()` moves cleanly to turn 99.
    assert_eq!(dbg.step_back(), DebugStop::Step);
    assert_eq!(dbg.turn(), 99);

    // Seek forward to turn 1300 again: exact same window state!
    assert_eq!(dbg.seek(1300), DebugStop::Step);
    assert_eq!(
        dbg.read_window(32768, 8).expect("read re-forward"),
        mem_at_1300
    );

    // Finish execution: seed (1000) + 250 increments = 1250.
    assert_eq!(
        dbg.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![1250]))
    );
}

#[test]
fn debug_read_ssa_requires_def_inst_executed() {
    let mut m = parse(
        r#"
func (i64) -> (i64) {
block 0 (x: i64) {
  v1 = i64.const 42
  v2 = i64.add x v1
  return v2
}
}
"#,
    );
    let mut di = DebugInfo::default();
    di.vars.push(VarInfo {
        func: 0,
        name: "param_x".to_string(),
        ty: "i64".to_string(),
        loc: VarLoc::Ssa { value: 0 }, // block param — live at inst 0
        scope: None,
        type_id: None,
    });
    di.vars.push(VarInfo {
        func: 0,
        name: "local_c".to_string(),
        ty: "i64".to_string(),
        loc: VarLoc::Ssa { value: 1 }, // defined by inst 0 (i64.const 42)
        scope: None,
        type_id: None,
    });
    m.debug_info = Some(di);

    let mut dbg = RuntimeDebugSession::new(
        compile_bytecode(&m).expect("compile"),
        0,
        &[7],
        RunConfig::default(),
    )
    .expect("debug sess");

    // At entry (inst 0), param_x is already live, while local_c's defining inst hasn't run yet.
    assert!(matches!(dbg.read_var(0, "param_x", 8), Some(VarValue::Reg(r)) if r.i64() == 7));
    assert_eq!(
        dbg.read_var(0, "local_c", 8),
        None,
        "SSA value must not read as live before its defining instruction executes"
    );

    // After stepping over inst 0, local_c is live with value 42.
    assert_eq!(dbg.step_in(), DebugStop::Step);
    assert!(matches!(dbg.read_var(0, "local_c", 8), Some(VarValue::Reg(r)) if r.i64() == 42));
}

#[test]
fn debug_inspector_forward_only_breakpoints_values_and_reserved_window() {
    let m = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (n: i64) {
  v0 = i64.const 0
  br 1 (v0, n)
}
block 1 (i: i64, n: i64) {
  vaddr = i64.const 16384
  i64.store vaddr i
  v1 = i64.const 1
  vn = i64.add i v1
  vlt = i64.lt_s vn n
  br_if vlt 1 (vn, n) 2 (vn)
}
block 2 (res: i64) {
  return res
}
}
"#,
    );

    // Direct forward-only RuntimeDebugSession takes 0 checkpoints even across CHECKPOINT_STRIDE.
    let mut fwd = RuntimeDebugSession::new_forward_only(
        compile_bytecode(&m).expect("compile"),
        0,
        &[300],
        RunConfig::default(),
    )
    .expect("fwd sess");
    assert_eq!(
        fwd.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![300]))
    );
    assert!(fwd.turn() > 1500, "loop exceeded CHECKPOINT_STRIDE");
    assert_eq!(
        fwd.checkpoint_count(),
        0,
        "forward-only sessions must not allocate time-travel checkpoints"
    );

    // DebugInspector: breakpoint, read_ir_value, step, clear_breakpoint, and reserved read_window.
    let mut insp = DebugInspector::attach(&m, 0, &[DebugValue::I64(3)], 1_000_000);
    let bp = ModulePc {
        module: 0,
        func: 0,
        block: 1,
        inst: 1, // i64.store vaddr i
    };
    insp.set_breakpoint(bp);

    assert_eq!(
        insp.run_until_stop(),
        InspectorStop::Break {
            reason: StopReason::Breakpoint,
            pc: bp,
        }
    );
    // Block 1 param 0 (`i`, flat ValIdx 2 after block 0's `n` and `v0`) is 0 on first iteration.
    assert_eq!(insp.read_ir_value(0, 2), Some(DebugValue::I64(0)));
    assert!(insp.clock() > 0);

    // Step past the store, then read mapped window + uncommitted reserved tail (1 MiB > 64 KiB).
    assert!(matches!(
        insp.step(),
        InspectorStop::Break {
            reason: StopReason::Step,
            ..
        }
    ));
    let win = insp
        .read_window(0, 1 << 20)
        .expect("read_window spans [0, reserved) with demand-zeroed tail");
    assert_eq!(win.len(), 1 << 20);
    assert!(win[1 << 16..].iter().all(|&b| b == 0));

    // Past the reserved ceiling must still fail closed with MemoryFault.
    let past_reserved = 1u64 << temen_ir::default_reserved_log2();
    assert_eq!(insp.read_window(past_reserved, 8), Err(Trap::MemoryFault));

    assert!(insp.clear_breakpoint(bp));
    assert!(!insp.clear_breakpoint(bp));
    assert_eq!(
        insp.run_until_stop(),
        InspectorStop::Finished(Ok(vec![DebugValue::I64(3)]))
    );
}

#[test]
fn debug_sched_plan_replays_explicit_context_order() {
    // Two spawned threads race load/add/store on mem[16384].
    // With a witness plan that interleaves their loads before either stores, final sum is 1;
    // with a plan that runs thread 1 to completion before thread 2 loads, final sum is 2.
    let m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vsp = i64.const 0
  va = i64.const 1
  vh0 = thread.spawn 1 vsp va
  vh1 = thread.spawn 1 vsp va
  vj0_st, vj0 = thread.join vh0
  vj1_st, vj1 = thread.join vh1
  vaddr = i64.const 16384
  vr = i64.load vaddr
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vaddr = i64.const 16384
  vc = i64.load vaddr
  vn = i64.add vc varg
  i64.store vaddr vn
  vz = i64.const 0
  return vz
}
}
"#,
    );

    let run_with_plan = |plan: Vec<u64>| -> i64 {
        let mut dbg = RuntimeDebugSession::new(
            compile_bytecode(&m).expect("compile"),
            0,
            &[],
            RunConfig::default(),
        )
        .expect("debug sess");
        dbg.set_sched_plan(Some(plan));
        match dbg.run_until_stop() {
            DebugStop::Exited(ContextExit::Returned(vals)) => vals[0],
            other => panic!("expected clean return, got {other:?}"),
        }
    };

    // Context 0 spawns ctx 1 (turn 2) and ctx 2 (turn 3), then blocks on join (turn 4).
    // Serialize: ctx 1 finishes all 6 ops before ctx 2 starts -> counter == 2.
    let serialized = vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2];
    assert_eq!(run_with_plan(serialized), 2);

    // Interleave: ctx 1 loads (2 ops), ctx 2 loads (2 ops), then both add+store -> lost update == 1.
    let interleaved = vec![0, 0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2];
    assert_eq!(run_with_plan(interleaved), 1);
}

#[test]
fn debug_checkpoint_ladder_page_dedup_and_budget_eviction() {
    // 1 MiB window (`memory 20`) with a loop touching 1 page at offset 16384 plus an untouchable
    // baseline page at offset 32768 (written once before the loop so it stays shared across every
    // checkpoint via Arc<[u8]>).
    let m = parse(
        r#"
memory 20
func (i64) -> (i64) {
block 0 (n: i64) {
  vbase = i64.const 32768
  vseed = i64.const 123456789
  i64.store vbase vseed
  v0 = i64.const 0
  br 1 (v0, n)
}
block 1 (i: i64, n: i64) {
  vaddr = i64.const 16384
  i64.store vaddr i
  v1 = i64.const 1
  vn = i64.add i v1
  vlt = i64.lt_s vn n
  br_if vlt 1 (vn, n) 2 (vn)
}
block 2 (res: i64) {
  return res
}
}
"#,
    );

    // Forward-only session must NOT arm dirty tracking or take checkpoints.
    let fwd = RuntimeDebugSession::new_forward_only(
        compile_bytecode(&m).expect("compile"),
        0,
        &[10],
        RunConfig::default(),
    )
    .expect("fwd sess");
    assert_eq!(fwd.checkpoint_count(), 0);
    assert!(
        !fwd.root_world()
            .bytecode_mem()
            .expect("bmem")
            .is_dirty_tracking_enabled(),
        "forward-only debug session should leave dirty tracking unarmed"
    );

    // Full time-travel session arms dirty tracking and deduplicates unchanged pages across checkpoints.
    let mut dbg = RuntimeDebugSession::new(
        compile_bytecode(&m).expect("compile"),
        0,
        &[3000],
        RunConfig::default(),
    )
    .expect("dbg sess");
    assert!(
        dbg.root_world()
            .bytecode_mem()
            .expect("bmem")
            .is_dirty_tracking_enabled(),
        "time-travel debug session must arm dirty tracking on root domain"
    );
    assert_eq!(
        dbg.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![3000]))
    );
    let cps = dbg.checkpoint_count();
    let held = dbg.checkpoint_held_bytes();
    assert!(
        cps >= 12,
        "expected >= 12 checkpoints across 3000-iteration loop, got {cps}"
    );
    // Each checkpoint only mutates ONE 4 KiB page (16384); page 32768 is Arc-shared and the
    // remaining ~254 pages of the 1 MiB window are zero-elided! Without PageImage dedup, 12+
    // checkpoints of a 1 MiB window would hold >= 12 MiB; with PageImage, < 128 KiB total.
    assert!(
        held > 0 && held < 128 * 1024,
        "expected {cps} checkpoints over 1 MiB window to hold < 128 KiB, got {held} bytes"
    );

    // Sample a mid-run turn before eviction, then apply a tight byte budget that forces eviction
    // while keeping checkpoint 0 pinned, and verify seek still reproduces the exact same memory!
    let target_turn = 5500u64;
    assert_eq!(dbg.seek(target_turn), DebugStop::Step);
    let expected_val = i64::from_le_bytes(
        dbg.read_window(16384, 8)
            .expect("read 16384")
            .try_into()
            .expect("8 bytes"),
    );
    let expected_seed = i64::from_le_bytes(
        dbg.read_window(32768, 8)
            .expect("read 32768")
            .try_into()
            .expect("8 bytes"),
    );
    assert_eq!(expected_seed, 123456789);
    assert!(expected_val > 0);

    // Return to end and enforce a tight 16 KiB checkpoint budget (only ~3-4 unique pages fit).
    assert_eq!(
        dbg.run_until_stop(),
        DebugStop::Exited(ContextExit::Returned(vec![3000]))
    );
    dbg.set_checkpoint_budget(16 * 1024);
    assert!(
        dbg.checkpoint_held_bytes() <= 16 * 1024,
        "checkpoint budget must bound held bytes: {}",
        dbg.checkpoint_held_bytes()
    );
    assert!(
        dbg.checkpoint_count() < cps,
        "tight budget must evict intermediate checkpoints: {} vs {cps}",
        dbg.checkpoint_count()
    );
    assert!(
        dbg.checkpoint_count() >= 1,
        "checkpoint 0 must stay pinned under eviction"
    );

    // Seeking to target_turn and turn 0 must still work accurately after eviction!
    assert_eq!(dbg.seek(target_turn), DebugStop::Step);
    let got_val = i64::from_le_bytes(
        dbg.read_window(16384, 8)
            .expect("read 16384 after eviction")
            .try_into()
            .expect("8 bytes"),
    );
    let got_seed = i64::from_le_bytes(
        dbg.read_window(32768, 8)
            .expect("read 32768 after eviction")
            .try_into()
            .expect("8 bytes"),
    );
    assert_eq!(got_val, expected_val);
    assert_eq!(got_seed, 123456789);

    assert_eq!(dbg.seek(0), DebugStop::Step);
    let at_zero = i64::from_le_bytes(
        dbg.read_window(32768, 8)
            .expect("read 32768 at turn 0")
            .try_into()
            .expect("8 bytes"),
    );
    assert_eq!(
        at_zero, 0,
        "turn 0 pin must restore pristine initial memory"
    );
}
