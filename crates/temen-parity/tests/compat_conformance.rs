//! **Unified native compatibility honesty pin (`COMPATIBILITY.md`, `#3356`, `INVARIANTS.md` #14 & #15).**
//!
//! Replaces the four pre-consolidation conformance files (`frontier_conformance.rs`,
//! `axis_conformance.rs`, `code_origin_conformance.rs`, `run_mode_conformance.rs`) with one
//! shared harness over the `wasm32`-clean portable probes in `temen_parity::probes`:
//!
//! 1. **All 14 `Mechanic` probes × all 15 native `Runner`s** (including `FreezeParallel`,
//!    `FreezeCrossEngine`, `FreezeHeld`, `FreezeDebugger`, `FreezeSession`, and `PicLibrary`),
//!    enforced bidirectionally against `temen_parity::compat::mechanic_exception`.
//! 2. **Live-attach & reverse-execution pin** (`Cranelift` mid-loop freeze →
//!    `RuntimeDebugSession::from_artifact_bytes` → forward step → `step_back` → resume).
//! 3. **All 18 `Capability` rows** pinned against live `temen-runtime` predicates (nesting
//!    re-grant admission, `v61` durable cut capture including both sides of conditional caps,
//!    cross-engine execution of previously-unaudited `Post`/`Jit`/`Offer`/`LiveImpl`/PIC caps,
//!    `§22` code-origin install + invoke routes, and `wasm-JIT` leaf decline).
//! 4. **Authority & handle-liveness checks (`#1743`)** across all backends and code-origin routes.
//! 5. **Structural guards** (`temen_ir::cap_id` exhaustiveness, every `NotYet` cites `#<issue>`,
//!    audited cell floor).

mod support;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::Duration;

use support::capability_probe::{
    a_module, durable_jit_config, probe_module_with, rows, unit_module_with, AsyncPlus100Cap,
    ProbeBox, MAX_ARGC, PROBE_BEYOND,
};
use support::cites_an_issue;
use temen_ir::{cap_id, Module, SpawnRec};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Limits, WaitableId,
};
use temen_parity::compat::{
    capability_axes, capability_cell, composition_row, mechanic_exception, summary_counts, Axis,
    Capability, Composition, Runner,
};
use temen_parity::probes::{
    mechanic_probes, offer_live_impl_probe_ir, parse_ir, parse_link_unit, spawn_rec_segment,
    AuthorityCheck, GrantRecipe, Mechanic, MechanicProbe, OutsideEvent, PIC_LIB_UNIT_IR,
    POST_CAP_PROBE_IR,
};
use temen_parity::Status;
use temen_runtime::debug::{DebugStop, RuntimeDebugSession};
use temen_runtime::driver::{CoopPump, DomainSession, PumpStep};
use temen_runtime::tierup::TierUpConfig;
use temen_runtime::{
    compile_bytecode, compile_cranelift, compile_library_bytecode, compile_library_cranelift,
    link_libraries, module_digest, run, thaw_with_args, CapHandler, Engine, InitialSvcRequest,
    JitGrantConfig, RunMode, RuntimeSharedRegion, RuntimeSnapshotError, StdPowerbox,
};
use temen_snapshot::runtime::decode_runtime_artifact;

/// Maximum duration for any single bounded run. A harness must fail, never hang.
const BOUND: Duration = Duration::from_secs(30);
const ANSWER_POLL: Duration = Duration::from_millis(1);
const DURABLE_RESERVED_LOG2: u8 = 18;
const REACTOR_FRAMES: usize = 2;

// ---- Shared Runner Machinery ---------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum End {
    Value(i64),
    Trap(String),
    Declined,
    Stuck(String),
}

fn end_of_exit(exit: ContextExit) -> End {
    match exit {
        ContextExit::Returned(v) => match v[..] {
            [x] => End::Value(x),
            _ => End::Stuck(format!("returned {v:?}")),
        },
        ContextExit::Trapped(t) => End::Trap(format!("{t:?}")),
        ContextExit::Exited(code) => End::Trap(format!("Exit({code})")),
    }
}

fn bounded<T: Send + 'static>(what: String, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(BOUND)
        .unwrap_or_else(|_| panic!("{what}: did not finish within {BOUND:?}"))
}

fn verified_module(src: &str) -> Module {
    let m = parse_ir(src);
    temen_verify::verify_module(&m).expect("probe module must verify");
    m
}

fn ensure_durable_mem(m: &Module) -> Module {
    let mut m = m.clone();
    let size_log2 = m.memory.map_or(16, |w| w.size_log2.max(16));
    m.memory = Some(temen_ir::Memory { size_log2 });
    temen_verify::verify_module(&m).expect("durable-sized probe module must verify");
    m
}

fn compile_engine(cranelift: bool, m: &Module) -> Option<Engine> {
    if cranelift {
        compile_cranelift(m).ok()
    } else {
        compile_bytecode(m).ok()
    }
}

// ---- Job-control stopper (for Signals probe) -----------------------------------------------------

#[derive(Default)]
struct Stopper {
    ctl: Mutex<Option<DomainControl>>,
    stopped: AtomicBool,
    continued: AtomicBool,
    asked: (Mutex<bool>, Condvar),
    closed: AtomicBool,
}

impl Stopper {
    fn attach(&self, ctl: DomainControl) {
        let mut slot = self.ctl.lock().unwrap();
        if self.is_stopped() {
            ctl.set_paused(true);
        }
        *slot = Some(ctl);
    }

    fn set(&self, stopped: bool) {
        if !stopped {
            self.continued.store(true, Ordering::SeqCst);
        }
        {
            let slot = self.ctl.lock().unwrap();
            self.stopped.store(stopped, Ordering::SeqCst);
            if let Some(ref ctl) = *slot {
                ctl.set_paused(stopped);
            }
        }
        if stopped {
            self.wake_waiter();
        }
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    fn continue_each_stop(&self) {
        let (asked, cv) = &self.asked;
        loop {
            let mut a = asked.lock().unwrap();
            while !*a {
                a = cv.wait(a).unwrap();
            }
            *a = false;
            drop(a);
            if self.closed.load(Ordering::SeqCst) {
                return;
            }
            if self.is_stopped() {
                self.set(false);
            }
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.wake_waiter();
    }

    fn wake_waiter(&self) {
        *self.asked.0.lock().unwrap() = true;
        self.asked.1.notify_all();
    }
}

struct StopCap(Arc<Stopper>);
impl CapHandler for StopCap {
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
        self.0.set(true);
        CapOutcome::Ready(vec![0])
    }
}

struct ContinuedCap(Arc<Stopper>);
impl CapHandler for ContinuedCap {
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
        CapOutcome::Ready(vec![i64::from(self.0.continued.load(Ordering::SeqCst))])
    }
}

fn feed_later(std_pb: &StdPowerbox, bytes: &'static [u8]) {
    let (asked, on_ask) = mpsc::channel::<()>();
    let (supply, input) = mpsc::channel::<Vec<u8>>();
    std::thread::spawn(move || {
        if on_ask.recv().is_ok() {
            let _ = supply.send(bytes.to_vec());
        }
    });
    std_pb.set_stdin_source(move || {
        let _ = asked.send(());
        Some(input.recv().unwrap_or_default())
    });
}

/// Build a native [`ProbeBox`] + entry args from a portable [`GrantRecipe`] slice.
fn materialize_grants(
    root: &Module,
    grants: &[GrantRecipe],
    pass_grants_as_args: bool,
    durable: bool,
    cranelift_pic: bool,
    stopper: &Arc<Stopper>,
) -> (ProbeBox, Vec<i64>) {
    let mut pb = ProbeBox::new();
    let mut args = Vec::new();
    let mut has_stop = false;

    for &g in grants {
        let handle: Option<i32> = match g {
            GrantRecipe::Stdout => Some(pb.grant_stdout()),
            GrantRecipe::Stdin => Some(pb.grant_stdin()),
            GrantRecipe::Clock => Some(pb.grant_clock()),
            GrantRecipe::Exit => Some(pb.grant_exit()),
            GrantRecipe::AddressSpace => Some(pb.grant_address_space(0, u64::MAX)),
            GrantRecipe::SharedRegion => {
                let page = temen_runtime::host_region_granularity().max(4096) as usize;
                let backing = temen_run::new_runtime_shared_region(page).expect("OS shmem region");
                Some(pb.grant_shared_region(RuntimeSharedRegion::from_backing(backing)))
            }
            GrantRecipe::Instantiator => Some(pb.grant_instantiator()),
            GrantRecipe::Budget { fuel, mem } => Some(pb.grant_budget(Limits {
                fuel: if fuel == 0 {
                    Limits::default().fuel
                } else {
                    fuel
                },
                mem: if mem == 0 { Limits::default().mem } else { mem },
                ..Limits::default()
            })),
            GrantRecipe::ChildModule { src } => {
                let cm = if durable {
                    ensure_durable_mem(&verified_module(src))
                } else {
                    verified_module(src)
                };
                let eng = compile_bytecode(&cm).expect("compile child module");
                Some(pb.grant_module(eng, durable))
            }
            GrantRecipe::RootChildAt { func_idx } => {
                let cm = temen_ir::child_image_at(root, func_idx).expect("child_image_at");
                let eng = compile_bytecode(&cm).expect("compile root child");
                Some(pb.grant_module(eng, durable))
            }
            GrantRecipe::Jit { table_log2 } => {
                Some(pb.grant_jit(durable_jit_config(durable, table_log2)))
            }
            GrantRecipe::PicLibrary { src } => {
                let unit = parse_link_unit(src);
                let lib = if cranelift_pic {
                    compile_library_cranelift(&unit).expect("compile_library_cranelift")
                } else {
                    compile_library_bytecode(&unit).expect("compile_library_bytecode")
                };
                Some(pb.grant_compiled_library("mylib", lib))
            }
            GrantRecipe::HostAsyncPlus100 => {
                let (cap, ctl_slot) =
                    AsyncPlus100Cap::new(Some(Duration::from_millis(1)), WaitableId(0x6100_0001));
                pb.on_domain_created(move |_id, ctl| {
                    *ctl_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
                });
                Some(pb.grant_host_proc("plus100", cap))
            }
            GrantRecipe::HostOffloadPlus100 => {
                let (cap, ctl_slot) = AsyncPlus100Cap::new(None, WaitableId(0x6100_0002));
                pb.on_domain_created(move |_id, ctl| {
                    *ctl_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(ctl);
                });
                Some(pb.grant_host_proc("plus100", cap))
            }
            GrantRecipe::HostStop => {
                has_stop = true;
                Some(pb.grant_host_proc("stop", Arc::new(StopCap(Arc::clone(stopper)))))
            }
            GrantRecipe::HostContinued => {
                Some(pb.grant_host_proc("continued", Arc::new(ContinuedCap(Arc::clone(stopper)))))
            }
            GrantRecipe::InitialSvcBumpPair => {
                for x in [5, 30] {
                    pb.initial_svc_requests.push(InitialSvcRequest {
                        export_idx: 0,
                        op: 0,
                        args: vec![x],
                        reply_slot: Arc::new(Mutex::new(None)),
                    });
                }
                None
            }
            GrantRecipe::FreezeAuthority => {
                let _ = pb.grant_freeze_authority();
                None
            }
        };
        if pass_grants_as_args {
            if let Some(h) = handle {
                args.push(i64::from(h));
            }
        }
    }

    if has_stop {
        let s = Arc::clone(stopper);
        pb.on_domain_created(move |_id, ctl| s.attach(ctl));
    }
    if durable && temen_ir::spawns_detached(root) {
        let _ = pb.grant_freeze_authority();
    }
    (pb, args)
}

fn pump_to_end(
    pump: &mut CoopPump,
    std_pb: &StdPowerbox,
    outside: OutsideEvent,
    stopper: &Stopper,
) -> End {
    let mut feed = match outside {
        OutsideEvent::FeedStdin(b) => Some(b),
        _ => None,
    };
    loop {
        match pump.pump() {
            PumpStep::Done(out) => return end_of_exit(out.exit),
            PumpStep::CapPark { .. } | PumpStep::Paused => {}
            PumpStep::Idle { .. } if stopper.is_stopped() => stopper.set(false),
            PumpStep::Idle { .. } => match feed.take() {
                Some(bytes) => std_pb.provide_stdin(bytes, Some(&pump.waits())),
                None => {
                    std::thread::sleep(ANSWER_POLL);
                    pump.pass_time(ANSWER_POLL.as_nanos() as u64);
                }
            },
            _ => return End::Stuck("unexpected browser-only PumpStep".into()),
        }
    }
}

fn debug_to_end(
    session: &mut RuntimeDebugSession,
    std_pb: &StdPowerbox,
    outside: OutsideEvent,
    stopper: &Stopper,
) -> End {
    let mut feed = match outside {
        OutsideEvent::FeedStdin(b) => Some(b),
        _ => None,
    };
    loop {
        match session.run_until_stop() {
            DebugStop::Exited(exit) => return end_of_exit(exit),
            DebugStop::Breakpoint(_)
            | DebugStop::Step
            | DebugStop::MemWatch { .. }
            | DebugStop::ValueWatch { .. } => {}
            DebugStop::Idle if stopper.is_stopped() => stopper.set(false),
            DebugStop::Idle if !std_pb.is_stdin_parked() => std::thread::sleep(ANSWER_POLL),
            DebugStop::Idle if feed.is_some() => {
                let bytes = feed.take().unwrap_or_default();
                std_pb.provide_stdin(bytes, Some(session.wait_index()));
            }
            DebugStop::Idle => return End::Stuck("debug session stuck Idle".into()),
        }
    }
}

fn configure_unheld_outside(
    pb: &mut ProbeBox,
    outside: OutsideEvent,
    armed: bool,
    stopper: &Arc<Stopper>,
) {
    if let OutsideEvent::FeedStdin(bytes) = outside {
        feed_later(&pb.std_pb, bytes);
    }
    if armed {
        pb.external_wake = true;
        let s = Arc::clone(stopper);
        std::thread::spawn(move || s.continue_each_stop());
    }
}

/// Freeze `m` at its first safepoint on `(freeze_clif, freeze_mode)` and thaw on
/// `(thaw_clif, thaw_mode)`.
#[allow(clippy::too_many_arguments)]
fn run_freeze_thaw_pair(
    m: &Module,
    grants: &[GrantRecipe],
    pass_args: bool,
    outside: OutsideEvent,
    armed: bool,
    want: i64,
    freeze_clif: bool,
    freeze_mode: RunMode,
    thaw_clif: bool,
    thaw_mode: RunMode,
) -> End {
    let dm = ensure_durable_mem(m);
    let digest = module_digest(&dm);
    let dur_res = temen_ir::default_reserved_log2().max(DURABLE_RESERVED_LOG2);

    let Some(freeze_eng) = compile_engine(freeze_clif, &dm) else {
        return End::Declined;
    };
    let stopper = Arc::new(Stopper::default());
    let (mut pb, args) = materialize_grants(&dm, grants, pass_args, true, freeze_clif, &stopper);
    configure_unheld_outside(&mut pb, outside, false, &stopper);
    pb.reserved_size_log2 = Some(dur_res);
    pb.durable_run = Some(true);
    pb.module_digest = Some(digest);
    let (mut cfg, _std_pb, _keep) = pb.into_run_config(freeze_mode);
    let prev = cfg.on_domain_created.take();
    cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
        if let Some(ref p) = prev {
            p(id, ctl.clone());
        }
        if id == DomainId(0) {
            ctl.trigger_freeze();
        }
    }));
    let out = run(freeze_eng, 0, &args, cfg);
    let frozen_clean = matches!(out.exit, ContextExit::Returned(ref v) if v.is_empty());
    let froze_end = end_of_exit(out.exit);
    let snap = out.snapshot;
    let refused = out
        .notes
        .iter()
        .find(|n| n.starts_with("snapshot-refused:"))
        .cloned();
    drop(_keep);
    stopper.close();

    let snap_bytes = match (frozen_clean, froze_end, snap, refused) {
        (true, _, Some(bytes), _) => bytes,
        (true, _, None, Some(note)) if note.contains("non-durable") => return End::Declined,
        (true, _, None, Some(note)) => return End::Stuck(note),
        (true, _, None, None) => return End::Stuck("run ended before freeze landed".into()),
        (_, End::Declined, _, _) => return End::Declined,
        (_, other, _, _) => return End::Stuck(format!("freeze did not unwind root: {other:?}")),
    };

    let Some(thaw_eng) = compile_engine(thaw_clif, &dm) else {
        return End::Declined;
    };
    let thaw_stopper = Arc::new(Stopper::default());
    let (mut tpb, targs) =
        materialize_grants(&dm, grants, pass_args, true, thaw_clif, &thaw_stopper);
    // Unread `ServeQueue` requests are now preserved durably inside the snapshot (#3374);
    // do not re-inject `initial_svc_requests` on mid-execution thaw.
    tpb.initial_svc_requests.clear();
    configure_unheld_outside(&mut tpb, outside, armed, &thaw_stopper);
    tpb.reserved_size_log2 = Some(dur_res);
    tpb.durable_run = Some(true);
    let (tcfg, _tstd, _tkeep) = tpb.into_run_config(thaw_mode);
    let res = match thaw_with_args(thaw_eng, digest, 0, &targs, &snap_bytes, tcfg) {
        Ok(tout) => end_of_exit(tout.exit),
        Err(why) => {
            if matches!(why, RuntimeSnapshotError::DigestMismatch) {
                End::Declined
            } else {
                End::Stuck(format!("thaw failed: {why}"))
            }
        }
    };
    thaw_stopper.close();
    let _ = want;
    res
}

fn run_mechanic_once(runner: Runner, probe: &MechanicProbe, armed: bool) -> End {
    let m = verified_module(&(probe.src)());
    let res_log2 = temen_ir::default_reserved_log2();
    let dur_res = res_log2.max(DURABLE_RESERVED_LOG2);

    match runner {
        Runner::Coop | Runner::Parallel | Runner::Cranelift => {
            let clif = runner == Runner::Cranelift;
            let Some(eng) = compile_engine(clif, &m) else {
                return End::Declined;
            };
            let mode = if runner == Runner::Coop {
                RunMode::Cooperative
            } else {
                RunMode::Parallel
            };
            let stopper = Arc::new(Stopper::default());
            let (mut pb, args) = materialize_grants(
                &m,
                probe.grants,
                probe.pass_grants_as_args,
                false,
                clif,
                &stopper,
            );
            configure_unheld_outside(&mut pb, probe.outside, armed, &stopper);
            pb.reserved_size_log2 = Some(res_log2);
            let (cfg, _std, _keep) = pb.into_run_config(mode);
            let end = end_of_exit(run(eng, 0, &args, cfg).exit);
            stopper.close();
            end
        }
        Runner::HeldCoop | Runner::HeldParallel | Runner::HeldCranelift => {
            let clif = runner == Runner::HeldCranelift;
            let Some(eng) = compile_engine(clif, &m) else {
                return End::Declined;
            };
            let mode = if runner == Runner::HeldCoop {
                RunMode::Cooperative
            } else {
                RunMode::Parallel
            };
            let stopper = Arc::new(Stopper::default());
            let (mut pb, args) = materialize_grants(
                &m,
                probe.grants,
                probe.pass_grants_as_args,
                false,
                clif,
                &stopper,
            );
            pb.std_pb
                .set_stdin_blocking(matches!(probe.outside, OutsideEvent::FeedStdin(_)));
            pb.reserved_size_log2 = Some(res_log2);
            let (cfg, std_pb, _keep) = pb.into_run_config(mode);
            let end = match CoopPump::new(eng, 0, &args, cfg) {
                Ok(mut p) => pump_to_end(&mut p, &std_pb, probe.outside, &stopper),
                Err(t) => End::Stuck(format!("CoopPump::new: {t:?}")),
            };
            stopper.close();
            end
        }
        Runner::Debugger => {
            let Ok(eng) = compile_bytecode(&m) else {
                return End::Declined;
            };
            let stopper = Arc::new(Stopper::default());
            let (mut pb, args) = materialize_grants(
                &m,
                probe.grants,
                probe.pass_grants_as_args,
                false,
                false,
                &stopper,
            );
            pb.std_pb
                .set_stdin_blocking(matches!(probe.outside, OutsideEvent::FeedStdin(_)));
            pb.reserved_size_log2 = Some(res_log2);
            let (cfg, std_pb, _keep) = pb.into_run_config(RunMode::Cooperative);
            let end = match RuntimeDebugSession::new(eng, 0, &args, cfg) {
                Ok(mut d) => debug_to_end(&mut d, &std_pb, probe.outside, &stopper),
                Err(t) => End::Stuck(format!("RuntimeDebugSession::new: {t:?}")),
            };
            stopper.close();
            end
        }
        Runner::SessionOneShot
        | Runner::SessionHeld
        | Runner::SessionParallelOneShot
        | Runner::SessionParallelHeld
        | Runner::SessionCraneliftOneShot
        | Runner::SessionCraneliftHeld => {
            let (clif, mode, held) = match runner {
                Runner::SessionOneShot => (false, RunMode::Cooperative, false),
                Runner::SessionHeld => (false, RunMode::Cooperative, true),
                Runner::SessionParallelOneShot => (false, RunMode::Parallel, false),
                Runner::SessionParallelHeld => (false, RunMode::Parallel, true),
                Runner::SessionCraneliftOneShot => (true, RunMode::Parallel, false),
                Runner::SessionCraneliftHeld => (true, RunMode::Parallel, true),
                _ => unreachable!(),
            };
            let Some(eng) = compile_engine(clif, &m) else {
                return End::Declined;
            };
            let stopper = Arc::new(Stopper::default());
            let (mut pb, args) = materialize_grants(
                &m,
                probe.grants,
                probe.pass_grants_as_args,
                false,
                clif,
                &stopper,
            );
            if held {
                pb.std_pb
                    .set_stdin_blocking(matches!(probe.outside, OutsideEvent::FeedStdin(_)));
            } else {
                configure_unheld_outside(&mut pb, probe.outside, armed, &stopper);
            }
            pb.reserved_size_log2 = Some(res_log2);
            let (cfg, std_pb, _keep) = pb.into_run_config(mode);
            let Ok(mut sess) = DomainSession::new(eng, cfg) else {
                stopper.close();
                return End::Declined;
            };
            let mut first = None;
            for frame in 0..REACTOR_FRAMES {
                let got = if held {
                    match sess.begin_pump(0, &args, TierUpConfig::default()) {
                        Ok(mut p) => pump_to_end(&mut p, &std_pb, probe.outside, &stopper),
                        Err(t) => End::Stuck(format!("begin_pump frame {frame}: {t:?}")),
                    }
                } else {
                    if frame > 0 {
                        if let OutsideEvent::FeedStdin(bytes) = probe.outside {
                            std_pb.provide_stdin(bytes, None);
                        }
                    }
                    end_of_exit(sess.call_func(0, &args).exit)
                };
                if frame == 0 {
                    if !matches!(got, End::Value(_)) {
                        stopper.close();
                        return got;
                    }
                    first = Some(got);
                } else if !matches!(got, End::Value(_)) {
                    stopper.close();
                    return End::Stuck(format!("frame {frame} gave {got:?}"));
                }
            }
            stopper.close();
            first.unwrap_or(End::Stuck("no frames ran".into()))
        }
        Runner::FreezeCoop => run_freeze_thaw_pair(
            &m,
            probe.grants,
            probe.pass_grants_as_args,
            probe.outside,
            armed,
            probe.want,
            false,
            RunMode::Cooperative,
            false,
            RunMode::Cooperative,
        ),
        Runner::FreezeParallel => run_freeze_thaw_pair(
            &m,
            probe.grants,
            probe.pass_grants_as_args,
            probe.outside,
            armed,
            probe.want,
            false,
            RunMode::Parallel,
            false,
            RunMode::Parallel,
        ),
        Runner::FreezeCranelift => run_freeze_thaw_pair(
            &m,
            probe.grants,
            probe.pass_grants_as_args,
            probe.outside,
            armed,
            probe.want,
            true,
            RunMode::Parallel,
            true,
            RunMode::Parallel,
        ),
        Runner::FreezeCrossEngine => {
            let b_to_c = run_freeze_thaw_pair(
                &m,
                probe.grants,
                probe.pass_grants_as_args,
                probe.outside,
                armed,
                probe.want,
                false,
                RunMode::Cooperative,
                true,
                RunMode::Parallel,
            );
            if b_to_c != End::Value(probe.want)
                && !(probe.outside == OutsideEvent::ContinueStop
                    && !armed
                    && matches!(b_to_c, End::Trap(ref t) if t == "ThreadFault"))
            {
                return b_to_c;
            }
            run_freeze_thaw_pair(
                &m,
                probe.grants,
                probe.pass_grants_as_args,
                probe.outside,
                armed,
                probe.want,
                true,
                RunMode::Parallel,
                false,
                RunMode::Cooperative,
            )
        }
        Runner::FreezeHeld => {
            // Freeze a live held `CoopPump` (`#2659`) via `domain_ctl().trigger_freeze()`, then
            // thaw via `thaw_with_args` and complete.
            let dm = ensure_durable_mem(&m);
            let digest = module_digest(&dm);
            let Ok(eng) = compile_bytecode(&dm) else {
                return End::Declined;
            };
            let stopper = Arc::new(Stopper::default());
            let (mut pb, args) = materialize_grants(
                &dm,
                probe.grants,
                probe.pass_grants_as_args,
                true,
                false,
                &stopper,
            );
            pb.std_pb
                .set_stdin_blocking(matches!(probe.outside, OutsideEvent::FeedStdin(_)));
            pb.reserved_size_log2 = Some(dur_res);
            pb.durable_run = Some(true);
            pb.module_digest = Some(digest);
            let (cfg, _std_pb, _keep) = pb.into_run_config(RunMode::Cooperative);
            let mut pump = match CoopPump::new(eng.clone(), 0, &args, cfg) {
                Ok(p) => p,
                Err(t) => return End::Stuck(format!("CoopPump::new: {t:?}")),
            };
            let snap_bytes = match pump.freeze_now() {
                Ok(b) => b,
                Err(e) => {
                    stopper.close();
                    return End::Stuck(format!("CoopPump::freeze_now: {e}"));
                }
            };
            drop(pump);
            drop(_keep);
            stopper.close();

            let thaw_stopper = Arc::new(Stopper::default());
            let (mut tpb, targs) = materialize_grants(
                &dm,
                probe.grants,
                probe.pass_grants_as_args,
                true,
                false,
                &thaw_stopper,
            );
            tpb.initial_svc_requests.clear();
            configure_unheld_outside(&mut tpb, probe.outside, true, &thaw_stopper);
            tpb.reserved_size_log2 = Some(dur_res);
            tpb.durable_run = Some(true);
            let (tcfg, _tstd, _tkeep) = tpb.into_run_config(RunMode::Cooperative);
            let end = match thaw_with_args(eng, digest, 0, &targs, &snap_bytes, tcfg) {
                Ok(out) => end_of_exit(out.exit),
                Err(e) => End::Stuck(format!("held thaw failed: {e}")),
            };
            thaw_stopper.close();
            end
        }
        Runner::FreezeDebugger => {
            // Live-attach freeze + debug + re-freeze + thaw (`#2658`, `#3344`):
            // 1. Freeze on `Bytecode`.
            // 2. Attach `RuntimeDebugSession::from_artifact_bytes`.
            // 3. Step one op, capture `freeze_artifact()`, and resume to completion.
            let dm = ensure_durable_mem(&m);
            let digest = module_digest(&dm);
            let Ok(eng) = compile_bytecode(&dm) else {
                return End::Declined;
            };
            let stopper = Arc::new(Stopper::default());
            let (mut pb, args) = materialize_grants(
                &dm,
                probe.grants,
                probe.pass_grants_as_args,
                true,
                false,
                &stopper,
            );
            configure_unheld_outside(&mut pb, probe.outside, false, &stopper);
            pb.reserved_size_log2 = Some(dur_res);
            pb.durable_run = Some(true);
            pb.module_digest = Some(digest);
            let (mut cfg, _std_pb, _keep) = pb.into_run_config(RunMode::Cooperative);
            let prev = cfg.on_domain_created.take();
            cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
                if let Some(ref p) = prev {
                    p(id, ctl.clone());
                }
                if id == DomainId(0) {
                    ctl.trigger_freeze();
                }
            }));
            let out = run(eng.clone(), 0, &args, cfg);
            drop(_keep);
            stopper.close();
            let Some(snap_bytes) = out.snapshot else {
                return End::Stuck("FreezeDebugger: initial freeze produced no snapshot".into());
            };

            let dbg_stopper = Arc::new(Stopper::default());
            let (mut dpb, dargs) = materialize_grants(
                &dm,
                probe.grants,
                probe.pass_grants_as_args,
                true,
                false,
                &dbg_stopper,
            );
            dpb.initial_svc_requests.clear();
            dpb.std_pb
                .set_stdin_blocking(matches!(probe.outside, OutsideEvent::FeedStdin(_)));
            dpb.reserved_size_log2 = Some(dur_res);
            dpb.durable_run = Some(true);
            let (dcfg, dstd, _dkeep) = dpb.into_run_config(RunMode::Cooperative);
            let mut dbg = match RuntimeDebugSession::from_artifact_bytes(
                eng.clone(),
                &[digest],
                0,
                &dargs,
                &snap_bytes,
                dcfg,
            ) {
                Ok(d) => d,
                Err(e) => {
                    dbg_stopper.close();
                    return End::Stuck(format!("from_artifact_bytes failed: {e}"));
                }
            };
            // Step once and exercise `freeze_artifact()` mid-debug-session!
            match dbg.step_in() {
                DebugStop::Exited(exit) => {
                    dbg_stopper.close();
                    return end_of_exit(exit);
                }
                _ => {
                    if let Err(e) = dbg.freeze_artifact() {
                        dbg_stopper.close();
                        return End::Stuck(format!("RuntimeDebugSession::freeze_artifact: {e}"));
                    }
                }
            }
            let end = debug_to_end(&mut dbg, &dstd, probe.outside, &dbg_stopper);
            dbg_stopper.close();
            end
        }
        Runner::FreezeSession => {
            // Run frame 0 on `DomainSession`, capture `freeze_idle()`, restore via
            // `DomainSession::from_artifact()`, and run frame 1!
            let dm = ensure_durable_mem(&m);
            let digest = module_digest(&dm);
            let Ok(eng) = compile_bytecode(&dm) else {
                return End::Declined;
            };
            let stopper = Arc::new(Stopper::default());
            let (mut pb, args) = materialize_grants(
                &dm,
                probe.grants,
                probe.pass_grants_as_args,
                true,
                false,
                &stopper,
            );
            configure_unheld_outside(&mut pb, probe.outside, armed, &stopper);
            pb.reserved_size_log2 = Some(dur_res);
            pb.durable_run = Some(true);
            pb.module_digest = Some(digest);
            let (cfg, _std_pb, _keep) = pb.into_run_config(RunMode::Cooperative);
            let Ok(mut sess) = DomainSession::new(eng.clone(), cfg) else {
                stopper.close();
                return End::Declined;
            };
            let f0 = end_of_exit(sess.call_func(0, &args).exit);
            if f0 != End::Value(probe.want) {
                stopper.close();
                return f0;
            }
            let idle_bytes = match sess.freeze_idle() {
                Ok(b) => b,
                Err(e) => {
                    stopper.close();
                    return End::Stuck(format!("DomainSession::freeze_idle: {e}"));
                }
            };
            drop(sess);
            drop(_keep);
            stopper.close();

            let art = match decode_runtime_artifact(&idle_bytes) {
                Ok(a) => a,
                Err(e) => return End::Stuck(format!("decode idle artifact: {e}")),
            };
            let stopper2 = Arc::new(Stopper::default());
            let (mut pb2, args2) = materialize_grants(
                &dm,
                probe.grants,
                probe.pass_grants_as_args,
                true,
                false,
                &stopper2,
            );
            configure_unheld_outside(&mut pb2, probe.outside, armed, &stopper2);
            pb2.reserved_size_log2 = Some(dur_res);
            pb2.durable_run = Some(true);
            pb2.module_digest = Some(digest);
            let (cfg2, _std2, _keep2) = pb2.into_run_config(RunMode::Cooperative);
            let mut restored = match DomainSession::from_artifact(eng, &art, cfg2) {
                Ok(s) => s,
                Err(e) => {
                    stopper2.close();
                    return End::Stuck(format!("DomainSession::from_artifact: {e}"));
                }
            };
            let f1 = end_of_exit(restored.call_func(0, &args2).exit);
            stopper2.close();
            f1
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Verdict {
    Matched,
    Declined,
    Other(String),
}

fn eval_mechanic(runner: Runner, probe: MechanicProbe) -> Verdict {
    bounded(
        format!("{:?} on {}", probe.mechanic, runner.label()),
        move || {
            if probe.outside == OutsideEvent::ContinueStop && runner.is_unheld() {
                // #2529: an unheld stopped domain with unarmed external wake must trap `ThreadFault`;
                // with armed external wake it must be continued and return `probe.want`.
                let alone = run_mechanic_once(runner, &probe, false);
                let continued = run_mechanic_once(runner, &probe, true);
                return match (&alone, &continued) {
                    (End::Trap(t), End::Value(x)) if t == "ThreadFault" && *x == probe.want => {
                        Verdict::Matched
                    }
                    (End::Declined, End::Declined) => Verdict::Declined,
                    _ => Verdict::Other(format!("unarmed={alone:?}, continued={continued:?}")),
                };
            }
            match run_mechanic_once(runner, &probe, true) {
                End::Value(x) if x == probe.want => Verdict::Matched,
                End::Declined => Verdict::Declined,
                other => Verdict::Other(format!("{other:?}")),
            }
        },
    )
}

fn condition_holds(m: Mechanic, r: Runner) -> bool {
    match (m, r) {
        (Mechanic::Threads | Mechanic::Fibers | Mechanic::Children | Mechanic::Fork, r)
            if r.uses_cranelift() =>
        {
            temen_jit::fiber_supported()
        }
        _ => true,
    }
}

// ---- Test 1: All 14 Mechanics × All 15 Native Runners (Bidirectional Pin) ------------------------

#[test]
fn every_mechanic_runner_matches_the_manifest() {
    let probes = mechanic_probes();
    assert_eq!(probes.len(), Mechanic::ALL.len());
    let mut wrong = Vec::new();

    for probe in &probes {
        for &runner in &Runner::NATIVE_ALL {
            let verdict = eval_mechanic(runner, *probe);
            let exc = mechanic_exception(probe.mechanic, runner);
            let ok = match exc.map(|c| c.status) {
                None => verdict == Verdict::Matched,
                Some(Status::Declines) => verdict != Verdict::Matched,
                Some(Status::NotYet) => verdict != Verdict::Matched,
                Some(Status::Conditional) if condition_holds(probe.mechanic, runner) => {
                    verdict == Verdict::Matched
                }
                Some(Status::Conditional) => verdict == Verdict::Declined,
                Some(s) => panic!("invalid exception status {s:?}"),
            };
            if !ok {
                let msg = match exc {
                    None => format!(
                        "  {} × {}: expected Matched, got {verdict:?} (fix or add NotYet citing an issue)",
                        probe.mechanic.label(),
                        runner.label(),
                    ),
                    Some(c) if c.status == Status::NotYet => format!(
                        "  {} × {}: now passes ({verdict:?}), so its NotYet exception is stale — delete it and close its issue ({})",
                        probe.mechanic.label(),
                        runner.label(),
                        c.note,
                    ),
                    Some(c) => format!(
                        "  {} × {}: manifest says {:?} ({}), got {verdict:?}",
                        probe.mechanic.label(),
                        runner.label(),
                        c.status,
                        c.note,
                    ),
                };
                wrong.push(msg);
            }
        }
    }

    assert!(
        wrong.is_empty(),
        "COMPATIBILITY.md disagrees with live native runs ({} mismatches):\n{}",
        wrong.len(),
        wrong.join("\n"),
    );
}

// ---- Test 2: Live-Attach from Frozen Cranelift + Reverse Step (#3344) ----------------------------

#[test]
fn debugger_live_attach_from_frozen_cranelift_and_reverse_step() {
    // A loop that calls a clock cap each iteration so Cranelift freezes cleanly mid-loop,
    // then RuntimeDebugSession attaches to the frozen artifact, steps forward, steps BACK,
    // and resumes to the exact final sum!
    let src = r#"memory 16
func (i32) -> (i64) {
block 0 (vclk: i32) {
  vz = i64.const 0
  br 1(vclk, vz, vz)
}
block 1 (vclk: i32, vi: i64, vsum: i64) {
  vlimit = i64.const 6
  vdone = i64.ge_s vi vlimit
  br_if vdone 3(vsum) 2(vclk, vi, vsum)
}
block 2 (vclk: i32, vi: i64, vsum: i64) {
  vt = call.cap 2 0 () -> (i64) vclk ()
  vone = i64.const 1
  vnext = i64.add vi vone
  vnsum = i64.add vsum vnext
  br 1(vclk, vnext, vnsum)
}
block 3 (vsum: i64) {
  return vsum
}
}
"#;
    let m = verified_module(src);
    let digest = module_digest(&m);
    let cr_eng = compile_cranelift(&m).expect("compile cranelift");
    let bc_eng = compile_bytecode(&m).expect("compile bytecode");

    let mut pb = ProbeBox::new();
    pb.std_pb.set_stepping_clock_ns(0, 1);
    let clk = pb.grant_clock();
    pb.durable_run = Some(true);
    pb.module_digest = Some(digest);
    let (mut cfg, _std, _keep) = pb.into_run_config(RunMode::Parallel);
    let prev = cfg.on_domain_created.take();
    cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
        if let Some(ref p) = prev {
            p(id, ctl.clone());
        }
        if id == DomainId(0) {
            ctl.trigger_freeze();
        }
    }));
    let frozen = run(cr_eng, 0, &[i64::from(clk)], cfg);
    let snap = frozen.snapshot.expect("Cranelift mid-loop freeze snapshot");

    let mut dpb = ProbeBox::new();
    dpb.std_pb.set_stepping_clock_ns(0, 1);
    let dclk = dpb.grant_clock();
    dpb.durable_run = Some(true);
    let (dcfg, _dstd, _dkeep) = dpb.into_run_config(RunMode::Cooperative);
    let mut dbg = RuntimeDebugSession::from_artifact_bytes(
        bc_eng,
        &[digest],
        0,
        &[i64::from(dclk)],
        &snap,
        dcfg,
    )
    .expect("live-attach RuntimeDebugSession::from_artifact_bytes");

    let t0 = dbg.turn();
    for _ in 0..5 {
        let stop = dbg.step_in();
        assert!(
            !matches!(stop, DebugStop::Exited(_)),
            "should still be mid-loop after 5 steps"
        );
    }
    let t_fwd = dbg.turn();
    assert!(t_fwd > t0, "forward stepping must advance turn");
    let _ = dbg.step_back();
    assert!(
        dbg.turn() < t_fwd,
        "reverse step_back must rewind turn ({} < {})",
        dbg.turn(),
        t_fwd
    );

    match dbg.run_until_stop() {
        DebugStop::Exited(ContextExit::Returned(v)) => assert_eq!(v, vec![21]),
        other => panic!("expected Returned([21]) after live-attach resume, got {other:?}"),
    }
}

// ---- Test 3: Structural & Exhaustiveness Invariants ----------------------------------------------

#[test]
fn all_cap_ids_are_classified() {
    // Pin every builtin `temen_ir::cap_id` constant 0..=12 so a new builtin cap fails here until
    // added to `compat::Capability`.
    let builtins = [
        (cap_id::STREAM, "STREAM"),
        (cap_id::EXIT, "EXIT"),
        (cap_id::CLOCK, "CLOCK"),
        (cap_id::ADDRESS_SPACE, "ADDRESS_SPACE"),
        (cap_id::SHARED_REGION, "SHARED_REGION"),
        (cap_id::POST, "POST"),
        (cap_id::INSTANTIATOR, "INSTANTIATOR"),
        (cap_id::MODULE_LOADER, "MODULE_LOADER"),
        (cap_id::CODE, "CODE"),
        (cap_id::JIT, "JIT"),
        (cap_id::BUDGET, "BUDGET"),
        (cap_id::FREEZE_AUTHORITY, "FREEZE_AUTHORITY"),
        (cap_id::ATTESTER, "ATTESTER"),
    ];
    for (id, name) in builtins {
        assert!(
            Capability::ALL.iter().any(|c| c.cap_id() == Some(id)),
            "temen_ir::cap_id::{name} ({id}) is missing from compat::Capability::ALL"
        );
    }
}

#[test]
fn every_known_gap_names_its_issue() {
    for &c in &Capability::ALL {
        for (cell, axis) in capability_axes(c).into_iter().zip(Axis::ALL) {
            if cell.status == Status::NotYet {
                assert!(
                    cites_an_issue(cell.note),
                    "Capability {} × {}: NotYet must cite `#<issue>`, got {:?}",
                    c.name(),
                    axis.short(),
                    cell.note,
                );
            }
        }
    }
    for &m in &Mechanic::ALL {
        for &r in &Runner::NATIVE_ALL {
            if let Some(cell) = mechanic_exception(m, r) {
                if cell.status == Status::NotYet {
                    assert!(
                        cites_an_issue(cell.note),
                        "Mechanic {} × {}: NotYet must cite `#<issue>`, got {:?}",
                        m.label(),
                        r.label(),
                        cell.note,
                    );
                }
            }
        }
    }
    for &m in &Mechanic::ALL {
        for &br in &temen_parity::compat::BrowserRunner::ALL {
            if let Some(cell) = temen_parity::compat::browser_mechanic_exception(m, br) {
                if cell.status == Status::NotYet {
                    assert!(
                        cites_an_issue(cell.note),
                        "Browser Mechanic {} × {}: NotYet must cite `#<issue>`, got {:?}",
                        m.label(),
                        br.label(),
                        cell.note,
                    );
                }
            }
        }
    }
    for &comp in &Composition::ALL {
        let row = composition_row(comp);
        if row.status == Status::NotYet {
            assert!(
                cites_an_issue(&row.note),
                "Composition {}: NotYet must cite `#<issue>`, got {:?}",
                comp.label(),
                row.note,
            );
        }
    }
}

#[test]
fn audited_coverage_does_not_regress() {
    let (full, cond, decl, notyet, unau) = summary_counts();
    let audited = full + cond + decl + notyet;
    assert_eq!(
        unau, 0,
        "zero Unaudited cells allowed once browser & target runners are wired (#3357); got {unau}"
    );
    assert!(
        audited >= 356,
        "audited cell count fell to {audited} (unaudited={unau})"
    );
}

// ---- Test 4: Capability Nesting, Durability, Direct Execution & Authority (#1743) ----------------

fn child_accepts_grant(pb_builder: impl FnOnce(&mut ProbeBox) -> i32, child_mod: &Module) -> bool {
    const REC_AT: u64 = 17536;
    const GRANTS_AT: u64 = 16640;
    const NAME_AT: u64 = 16684;
    let rec = SpawnRec {
        grants_ptr: GRANTS_AT,
        grants_n: 1,
        ..SpawnRec::default()
    };
    let src = format!(
        "memory 17
data {NAME_AT} \"g\"
func (i32, i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vmod: i32, vbud: i32, vgrant: i32) {{
  va0 = i64.const {GRANTS_AT}
  vnp = i32.const {NAME_AT}
  i32.store va0 vnp
  va1 = i64.const {g1}
  vnl = i32.const 1
  i32.store va1 vnl
  va2 = i64.const {g2}
  i32.store va2 vgrant
  vma = i64.const {m}
  i32.store vma vmod
  vba = i64.const {b}
  i32.store vba vbud
  vrp = i64.const {REC_AT}
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrp)
  vr = i64.extend_i32_s vch
  return vr
  }}
}}
{seg}",
        g1 = GRANTS_AT + 4,
        g2 = GRANTS_AT + 8,
        m = REC_AT + SpawnRec::MODULE_AT,
        b = REC_AT + SpawnRec::BUDGET_AT,
        seg = spawn_rec_segment(REC_AT, &rec),
    );
    let root = verified_module(&src);
    let eng_root = compile_bytecode(&root).expect("compile nesting probe");
    let eng_child = compile_bytecode(child_mod).expect("compile child");

    let mut pb = ProbeBox::new();
    let inst = pb.grant_instantiator();
    let cmod = pb.grant_module(eng_child, false);
    let bud = pb.grant_budget(Limits {
        mem: 1 << 20,
        ..Limits::default()
    });
    let grant_h = pb_builder(&mut pb);
    let (cfg, _std, _keep) = pb.into_run_config(RunMode::Cooperative);
    let out = run(
        eng_root,
        0,
        &[
            i64::from(inst),
            i64::from(cmod),
            i64::from(bud),
            i64::from(grant_h),
        ],
        cfg,
    );
    matches!(out.exit, ContextExit::Returned(ref v) if v.first().copied().unwrap_or(-1) >= 0)
}

#[test]
fn capabilities_nesting_matches_runtime() {
    let m = a_module();
    let pic_unit = parse_link_unit(PIC_LIB_UNIT_IR);
    let pic_lib = compile_library_bytecode(&pic_unit).expect("pic lib");
    let pic_prog = Arc::new(
        link_libraries(std::slice::from_ref(&pic_lib), Some("add_own")).expect("link pic"),
    );

    type GrantFn = Box<dyn Fn(&mut ProbeBox) -> i32>;
    let cases: Vec<(Capability, GrantFn)> = vec![
        (Capability::Stream, Box::new(|pb| pb.grant_stdout())),
        (Capability::PipeEnd, Box::new(|pb| pb.grant_pipe().0)),
        (Capability::Exit, Box::new(|pb| pb.grant_exit())),
        (Capability::Clock, Box::new(|pb| pb.grant_clock())),
        (
            Capability::SharedRegion,
            Box::new(|pb| {
                let page = temen_runtime::host_region_granularity().max(4096) as usize;
                let backing = temen_run::new_runtime_shared_region(page).expect("region");
                pb.grant_shared_region(RuntimeSharedRegion::from_backing(backing))
            }),
        ),
        (
            Capability::AddressSpace,
            Box::new(|pb| pb.grant_address_space(0, 1 << 16)),
        ),
        (
            Capability::Instantiator,
            Box::new(|pb| pb.grant_instantiator()),
        ),
        (
            Capability::Budget,
            Box::new(|pb| {
                pb.grant_budget(Limits {
                    mem: 1 << 16,
                    ..Limits::default()
                })
            }),
        ),
        (
            Capability::Code,
            Box::new({
                let m = m.clone();
                move |pb| pb.grant_module(compile_bytecode(&m).expect("compile"), false)
            }),
        ),
        (
            Capability::ModuleLoader,
            Box::new(|pb| pb.grant_module_loader()),
        ),
        (
            Capability::Jit,
            Box::new(|pb| pb.grant_jit(JitGrantConfig::new(0))),
        ),
        (
            Capability::FreezeAuthority,
            Box::new(|pb| pb.grant_freeze_authority()),
        ),
        (Capability::Attester, Box::new(|pb| pb.grant_attester())),
    ];

    for (cap, grant_fn) in cases {
        let crossed = child_accepts_grant(|pb| grant_fn(pb), &m);
        let claimed = capability_cell(cap, Axis::Nesting).status;
        let expected = match claimed {
            Status::Full => true,
            Status::Conditional if cap == Capability::Code => true,
            Status::Declines => false,
            other => panic!("{}: unexpected Nesting status {other:?}", cap.name()),
        };
        assert_eq!(
            crossed,
            expected,
            "{}: manifest Nesting={claimed:?} but runtime {} child re-grant",
            cap.name(),
            if crossed { "allowed" } else { "refused" },
        );
    }

    // Stage 4 PIC handles (`CompiledLibrary`, `LinkedProgram`) also cross into children cleanly.
    assert!(child_accepts_grant(
        |pb| pb.grant_compiled_library("lib", pic_lib.clone()),
        &m
    ));
    assert!(child_accepts_grant(
        |pb| pb.grant_linked_program("prog", Arc::clone(&pic_prog)),
        &m
    ));
}

fn try_freeze_holding(setup: impl FnOnce(&mut ProbeBox)) -> Result<(), RuntimeSnapshotError> {
    let raw = verified_module(
        "memory 16
func (i32) -> (i64) {
block 0 (vclk: i32) {
  vr = call.cap 2 0 () -> (i64) vclk ()
  return vr
  }
}
",
    );
    let digest = module_digest(&raw);
    let eng = compile_bytecode(&raw).expect("compile");

    let mut pb = ProbeBox::new();
    pb.std_pb.set_stepping_clock_ns(0, 1);
    let clk = pb.grant_clock();
    setup(&mut pb);
    pb.durable_run = Some(true);
    pb.module_digest = Some(digest);
    let (mut cfg, _std, _keep) = pb.into_run_config(RunMode::Cooperative);
    let prev = cfg.on_domain_created.take();
    cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
        if let Some(ref p) = prev {
            p(id, ctl.clone());
        }
        if id == DomainId(0) {
            ctl.trigger_freeze();
        }
    }));
    let out = run(eng, 0, &[i64::from(clk)], cfg);
    drop(_keep);
    if out.snapshot.is_some() {
        Ok(())
    } else if out.notes.iter().any(|n| n.contains("non-durable")) {
        Err(RuntimeSnapshotError::NonDurable("refused"))
    } else {
        Err(RuntimeSnapshotError::Malformed("no snapshot produced"))
    }
}

#[test]
fn capabilities_durability_matches_runtime() {
    let m = a_module();
    let pic_unit = parse_link_unit(PIC_LIB_UNIT_IR);
    let pic_lib = compile_library_bytecode(&pic_unit).expect("pic lib");
    let pic_prog = Arc::new(
        link_libraries(std::slice::from_ref(&pic_lib), Some("add_own")).expect("link pic"),
    );

    // Always-durable caps.
    assert!(try_freeze_holding(|pb| {
        pb.grant_stdout();
    })
    .is_ok());
    assert!(try_freeze_holding(|pb| {
        pb.grant_exit();
    })
    .is_ok());
    assert!(try_freeze_holding(|pb| {
        pb.grant_address_space(0, 1 << 16);
    })
    .is_ok());
    assert!(try_freeze_holding(|pb| {
        pb.grant_instantiator();
    })
    .is_ok());
    assert!(try_freeze_holding(|pb| {
        pb.grant_budget(Limits::default());
    })
    .is_ok());
    assert!(try_freeze_holding(|pb| {
        pb.grant_jit(JitGrantConfig::new(0));
    })
    .is_ok());
    assert!(try_freeze_holding(|pb| {
        pb.grant_freeze_authority();
    })
    .is_ok());

    // Conditional `Code`: attested Module + PIC CompiledLibrary + LinkedProgram succeed;
    // un-attested NonDurableModule refuses.
    assert!(try_freeze_holding(|pb| {
        pb.grant_module(compile_bytecode(&m).unwrap(), true);
    })
    .is_ok());
    assert!(try_freeze_holding(|pb| {
        pb.grant_compiled_library("lib", pic_lib.clone());
    })
    .is_ok());
    assert!(try_freeze_holding(|pb| {
        pb.grant_linked_program("prog", Arc::clone(&pic_prog));
    })
    .is_ok());
    assert!(matches!(
        try_freeze_holding(|pb| {
            pb.grant_module(compile_bytecode(&m).unwrap(), false);
        }),
        Err(RuntimeSnapshotError::NonDurable(_))
    ));

    // Conditional `PipeEnd`: cut-internal pair succeeds; external-endpoint pipe refuses.
    assert!(try_freeze_holding(|pb| {
        pb.grant_pipe();
    })
    .is_ok());
    assert!(matches!(
        try_freeze_holding(|pb| {
            pb.grant_external_input_pipe();
        }),
        Err(RuntimeSnapshotError::NonDurable(_))
    ));

    // Conditional `Offer`: named `PureOffer` and exclusive `AnimatedOffer` freeze cleanly (#3373).
    let offer_mod = verified_module(
        "memory 16
type 0 (i64) -> (i64)
type 1 interface { inc: 0 }
export 0 interface \"svc\" 1 { 0 }
func (i64) -> (i64) {
block 0 (x: i64) {
  v1 = i64.const 1
  r = i64.add x v1
  return r
  }
}
",
    );
    assert!(try_freeze_holding(|pb| {
        pb.grant_pure_offer("pure_svc", compile_bytecode(&offer_mod).unwrap(), 0);
    })
    .is_ok());
    assert!(try_freeze_holding(|pb| {
        pb.grant_animated_offer("anim_svc", compile_bytecode(&offer_mod).unwrap(), 0);
    })
    .is_ok());

    // Durable re-grantable cap (`ModuleLoader`, `#1682`); non-durable cap (`Attester`).
    assert!(try_freeze_holding(|pb| {
        pb.grant_module_loader();
    })
    .is_ok());
    assert!(matches!(
        try_freeze_holding(|pb| {
            pb.grant_attester();
        }),
        Err(RuntimeSnapshotError::NonDurable(_))
    ));
}

#[test]
fn previously_unaudited_capabilities_run_identically_across_engines() {
    // 1. `Post` capability (was `Unaudited` across 5 columns in FRONTIER.md).
    let post_probe = MechanicProbe {
        mechanic: Mechanic::SharedRegion,
        src: || POST_CAP_PROBE_IR.into(),
        grants: &[GrantRecipe::SharedRegion],
        pass_grants_as_args: true,
        outside: OutsideEvent::Nothing,
        want: 0,
    };
    for runner in [
        Runner::Coop,
        Runner::Parallel,
        Runner::Cranelift,
        Runner::HeldCoop,
        Runner::Debugger,
        Runner::SessionOneShot,
        Runner::FreezeCoop,
    ] {
        let got = run_mechanic_once(runner, &post_probe, false);
        assert_eq!(
            got,
            End::Value(0),
            "Post capability probe diverged on {}: {got:?}",
            runner.label()
        );
    }

    // 2. `Offer` + `LiveImpl` capability (was `Unaudited` across 5 columns in FRONTIER.md).
    let offer_probe = MechanicProbe {
        mechanic: Mechanic::Serving,
        src: offer_live_impl_probe_ir,
        grants: &[
            GrantRecipe::Instantiator,
            GrantRecipe::RootChildAt { func_idx: 1 },
            GrantRecipe::Budget {
                fuel: 0,
                mem: 8 << 20,
            },
        ],
        pass_grants_as_args: true,
        outside: OutsideEvent::Nothing,
        want: 123,
    };
    for runner in [
        Runner::Coop,
        Runner::Parallel,
        Runner::Cranelift,
        Runner::HeldCoop,
        Runner::Debugger,
        Runner::SessionOneShot,
    ] {
        if runner == Runner::Cranelift && !temen_jit::fiber_supported() {
            continue;
        }
        let got = run_mechanic_once(runner, &offer_probe, false);
        assert_eq!(
            got,
            End::Value(123),
            "Offer/LiveImpl capability probe diverged on {}: {got:?}",
            runner.label()
        );
    }
}

/// Authority & handle-liveness checks (`#1743`): backends must agree identically on invalid
/// handles, closed handles, and `SharedRegion.readonly()` attenuation (never skipping `CapFault`
/// or `-EACCES`).
#[test]
fn authority_and_handle_liveness_match_across_backends() {
    for &check in &AuthorityCheck::ALL {
        let probe = MechanicProbe {
            mechanic: Mechanic::SharedRegion,
            src: check.src_fn(),
            grants: check.grants(),
            pass_grants_as_args: !check.grants().is_empty(),
            outside: OutsideEvent::Nothing,
            want: 0,
        };
        let reference = run_mechanic_once(Runner::Coop, &probe, false);
        for runner in [
            Runner::Parallel,
            Runner::Cranelift,
            Runner::HeldCoop,
            Runner::Debugger,
        ] {
            let got = run_mechanic_once(runner, &probe, false);
            assert_eq!(
                got,
                reference,
                "Authority check {} diverged on {}: ref={reference:?}, got={got:?}",
                check.id(),
                runner.label()
            );
        }
    }
}

// ---- Test 5: Code-Origin (§22 Install + Invoke) & WasmJit Leaf Decline ---------------------------

const INVOKE_TRAMPOLINE: &str = r#"memory 16
func (i32, i32, i32) -> (i64) {
block 0 (vjit: i32, vcode: i32, vcap: i32) {
  vc = i64.extend_i32_u vcode
  vh = i64.extend_i32_u vcap
  vr = call.cap 9 1 (i64, i64) -> (i64) vjit (vc, vh)
  return vr
  }
}
"#;

const INSTALL_TRAMPOLINE: &str = r#"memory 16
func (i32, i32, i32) -> (i64) {
block 0 (vjit: i32, vcode: i32, vcap: i32) {
  vc = i64.extend_i32_u vcode
  vslot = call.cap 9 3 (i64) -> (i64) vjit (vc)
  vs32 = i32.wrap_i64 vslot
  vh = i64.extend_i32_u vcap
  vr = call.dyn (i64) -> (i64) vs32 (vh)
  return vr
  }
}
"#;

fn run_on_coop(m: &Module, pb: ProbeBox, args: &[i64]) -> End {
    let Ok(eng) = compile_bytecode(m) else {
        return End::Declined;
    };
    let (cfg, _std, _keep) = pb.into_run_config(RunMode::Cooperative);
    end_of_exit(run(eng, 0, args, cfg).exit)
}

#[test]
fn capabilities_code_origin_matches_base_module() {
    let invoke_base = verified_module(INVOKE_TRAMPOLINE);
    let install_base = verified_module(INSTALL_TRAMPOLINE);

    for row in rows() {
        let ops: Vec<u32> = if row.ops.is_empty() {
            (0..PROBE_BEYOND).collect()
        } else {
            row.ops.to_vec()
        };
        for op in ops {
            for mint in &row.mints {
                for argc in 0..MAX_ARGC {
                    for res in ["i64", "i32"] {
                        let (_, _, real_all) = mint();
                        let real: Vec<(usize, i64)> = real_all
                            .iter()
                            .filter(|(o, _, _)| *o == op)
                            .map(|(_, idx, v)| (*idx, *v))
                            .collect();
                        let base_m = probe_module_with(row.iface, op, argc, res, &real);
                        let unit_m = unit_module_with(row.iface, op, argc, res, &real);
                        let blob = temen_encode::encode_module(&unit_m);

                        let (mut pb_b, h_b, _) = mint();
                        let _ = pb_b.grant_jit(JitGrantConfig::new(4));
                        let _ = pb_b.grant_jit_code("jit", blob.clone());
                        let b_end = run_on_coop(&base_m, pb_b, &[i64::from(h_b)]);

                        for (route_name, tramp) in
                            [("install", &install_base), ("invoke", &invoke_base)]
                        {
                            let (mut pb_u, h_u, _) = mint();
                            let jit_h = pb_u.grant_jit(JitGrantConfig::new(4));
                            let code_h = pb_u.grant_jit_code("jit", blob.clone());
                            let u_end = run_on_coop(
                                tramp,
                                pb_u,
                                &[i64::from(jit_h), i64::from(code_h), i64::from(h_u)],
                            );
                            let norm = |e: &End| match e {
                                End::Declined => End::Trap("Malformed".into()),
                                other => other.clone(),
                            };
                            assert_eq!(
                                norm(&b_end),
                                norm(&u_end),
                                "{} code_origin ({route_name}) op {op} argc {argc}->{res}: base={b_end:?}, unit={u_end:?}",
                                row.cap.name(),
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn wasm_jit_declines_every_capability_call() {
    for row in rows() {
        let op = row.ops.first().copied().unwrap_or(0);
        let m = probe_module_with(row.iface, op, 0, "i64", &[]);
        assert!(
            temen_wasm_jit::compile_module(&m).is_err(),
            "{}: temen-wasm-jit must decline `call.cap` (leaf accelerator)",
            row.cap.name(),
        );
    }
}
