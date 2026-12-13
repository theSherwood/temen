//! **The runners both parity matrices run on** (#2545, D3a): one way to run a guest in each
//! configuration of `run_modes::RUNNERS`, used by the run-mode matrix's feature probes
//! (`run_mode_conformance.rs`) and by the frontier matrix's capability probes
//! (`axis_conformance.rs`). All 10 runners drive native `temen-runtime`.

#![allow(dead_code)]

use std::sync::{mpsc, Arc};
use std::time::Duration;

use crate::probes::{self, Embedder, Outside, Stopper};
use crate::support::capability_probe::ProbeBox;
use temen_ir::Module;
use temen_kernel::ContextExit;
use temen_parity::run_modes::{Config, Executor, Property, Props};
use temen_runtime::debug::{DebugStop, RuntimeDebugSession};
use temen_runtime::driver::{CoopPump, DomainSession, PumpStep};
use temen_runtime::tierup::TierUpConfig;
use temen_runtime::{
    compile_bytecode, compile_cranelift, module_digest, run, thaw_with_args, Engine, GrantKind,
    RunMode, StdPowerbox,
};

/// Cooperative vs parallel held pump mode.
#[derive(Clone, Copy, Debug)]
pub enum Pumped {
    Pump,
    Threads,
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

/// The fuel every run gets.
pub const FUEL: u64 = 50_000_000;

/// How long one run may take before the harness calls it hung. A harness must fail, never hang.
pub const BOUND: Duration = Duration::from_secs(30);

/// How long a runner waits before resuming a run idle on an answer the probe gives itself.
const ANSWER_POLL: Duration = Duration::from_millis(1);

/// How one run ended, whatever engine ran it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum End {
    Value(i64),
    Trap(String),
    Declined,
    Stuck(String),
}

/// How the harness runs a configuration.
#[derive(Clone, Copy, Debug)]
pub enum Way {
    OneShot(Executor),
    DebugScheduler,
    Held(Pumped),
    Durable(Executor),
    Reactor { held: bool },
}

impl Way {
    pub fn unheld(self) -> bool {
        matches!(
            self,
            Way::OneShot(_) | Way::Durable(_) | Way::Reactor { held: false }
        )
    }
}

/// The harness's runner for `c`, if it has one. `RUNNERS` lists the same configurations.
pub fn way(c: Config) -> Option<Way> {
    use Executor::*;
    use Property::*;
    Some(if c.props.is_empty() {
        Way::OneShot(c.executor)
    } else if c == Config::new(Pump, &[Debugger, Held]) {
        Way::DebugScheduler
    } else if c == Config::new(Pump, &[Held]) {
        Way::Held(Pumped::Pump)
    } else if c == Config::new(Parallel, &[Held]) {
        Way::Held(Pumped::Threads)
    } else if c.props == Props::of(&[Durable]) && c.executor != Parallel {
        Way::Durable(c.executor)
    } else if c == Config::new(Pump, &[Reactor]) {
        Way::Reactor { held: false }
    } else if c == Config::new(Pump, &[Reactor, Held]) {
        Way::Reactor { held: true }
    } else {
        return None;
    })
}

/// Run `f` on a thread of its own, for at most [`BOUND`].
pub fn bounded<T: Send + 'static>(what: String, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(BOUND)
        .unwrap_or_else(|_| panic!("{what}: no end within {BOUND:?}"))
}

/// How an embedder builds a run's powerbox and entry arguments, from the module the run runs.
pub type Setup<'a> = dyn Fn(&Module, &Embedder) -> (ProbeBox, Vec<i64>) + 'a;

/// A guest as a runner runs it: its module, the powerbox its embedder builds for each run, and what
/// the embedder does from outside the run.
pub struct Guest<'a> {
    pub module: &'a Module,
    pub setup: &'a Setup<'a>,
    pub outside: Outside,
}

fn compile_for(e: Executor, m: &Module) -> Option<Engine> {
    match e {
        Executor::Pump | Executor::Parallel => compile_bytecode(m).ok(),
        Executor::Cranelift => compile_cranelift(m).ok(),
    }
}

/// Run `g` once on `way`, over a fresh embedder.
pub fn once(way: Way, g: &Guest, armed: bool, want: Option<&End>) -> End {
    match way {
        Way::Durable(x) => {
            let want = want.expect("a durable run is held to the reference answer");
            return durable(x, g, armed, want);
        }
        Way::Reactor { held } => return reactor(g, held, armed),
        _ => {}
    }
    let m = g.module;
    let e = Embedder::default();
    let end = match way {
        Way::OneShot(exec) => {
            let Some(engine) = compile_for(exec, m) else {
                return End::Declined;
            };
            let (mut pb, args) = unheld(m, g, &e, armed);
            pb.reserved_size_log2 = Some(temen_ir::default_reserved_log2());
            let mode = match exec {
                Executor::Pump => RunMode::Cooperative,
                Executor::Parallel | Executor::Cranelift => RunMode::Parallel,
            };
            let (cfg, _std_pb, _keep) = pb.into_run_config(mode);
            end_of_exit(run(engine, 0, &args, cfg).exit)
        }
        Way::DebugScheduler => debugged(m, (g.setup)(m, &e), g.outside, &e.stopper),
        Way::Held(exec) => held(exec, m, (g.setup)(m, &e), g.outside, &e.stopper),
        Way::Durable(_) | Way::Reactor { .. } => unreachable!("driven above"),
    };
    e.stopper.close();
    end
}

fn unheld(m: &Module, g: &Guest, e: &Embedder, armed: bool) -> (ProbeBox, Vec<i64>) {
    let (mut pb, args) = (g.setup)(m, e);
    if e.durable {
        pb.durable_run = Some(true);
        if temen_ir::spawns_detached(m) {
            pb.push_grant("freeze_authority", GrantKind::FreezeAuthority);
        }
    }
    if let Outside::Feed(bytes) = g.outside {
        feed_later(&pb.std_pb, bytes);
    }
    if armed {
        pb.external_wake = true;
        let s = Arc::clone(&e.stopper);
        std::thread::spawn(move || s.continue_each_stop());
    }
    (pb, args)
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

fn debugged(
    m: &Module,
    (mut pb, args): (ProbeBox, Vec<i64>),
    outside: Outside,
    stopper: &Stopper,
) -> End {
    let mut feed = match outside {
        Outside::Feed(bytes) => Some(bytes),
        Outside::Nothing | Outside::Continue => None,
    };
    pb.std_pb.set_stdin_blocking(feed.is_some());
    pb.reserved_size_log2 = Some(temen_ir::default_reserved_log2());
    let Ok(engine) = compile_bytecode(m) else {
        return End::Declined;
    };
    let (cfg, std_pb, _keep) = pb.into_run_config(RunMode::Cooperative);
    let Ok(mut d) = RuntimeDebugSession::new(engine, 0, &args, cfg) else {
        return End::Declined;
    };
    loop {
        match d.run_until_stop() {
            DebugStop::Exited(exit) => return end_of_exit(exit),
            DebugStop::Breakpoint(_)
            | DebugStop::Step
            | DebugStop::MemWatch { .. }
            | DebugStop::ValueWatch { .. } => {}
            DebugStop::Idle if stopper.is_stopped() => stopper.set(false),
            DebugStop::Idle if !std_pb.is_stdin_parked() => std::thread::sleep(ANSWER_POLL),
            DebugStop::Idle if feed.is_some() => {
                let bytes = feed.take().unwrap_or_default();
                std_pb.provide_stdin(bytes, Some(d.wait_index()));
            }
            DebugStop::Idle => return End::Stuck("Idle".into()),
        }
    }
}

fn held(
    exec: Pumped,
    m: &Module,
    (mut pb, args): (ProbeBox, Vec<i64>),
    outside: Outside,
    stopper: &Stopper,
) -> End {
    pb.std_pb
        .set_stdin_blocking(matches!(outside, Outside::Feed(_)));
    pb.reserved_size_log2 = Some(temen_ir::default_reserved_log2());
    let Ok(engine) = compile_bytecode(m) else {
        return End::Declined;
    };
    let mode = match exec {
        Pumped::Pump => RunMode::Cooperative,
        Pumped::Threads => RunMode::Parallel,
    };
    let (cfg, std_pb, _keep) = pb.into_run_config(mode);
    match CoopPump::new(engine, 0, &args, cfg) {
        Err(t) => End::Stuck(format!("{t:?} at the start")),
        Ok(mut run) => pump(&mut run, &std_pb, outside, stopper),
    }
}

fn pump(run: &mut CoopPump, std_pb: &StdPowerbox, outside: Outside, stopper: &Stopper) -> End {
    let mut feed = match outside {
        Outside::Feed(bytes) => Some(bytes),
        Outside::Nothing | Outside::Continue => None,
    };
    loop {
        match run.pump() {
            PumpStep::Done(out) => return end_of_exit(out.exit),
            PumpStep::CapPark { .. } | PumpStep::Paused => {}
            PumpStep::Idle { .. } if stopper.is_stopped() => stopper.set(false),
            PumpStep::Idle { .. } => match feed.take() {
                Some(bytes) => std_pb.provide_stdin(bytes, Some(&run.waits())),
                None => {
                    std::thread::sleep(ANSWER_POLL);
                    run.pass_time(ANSWER_POLL.as_nanos() as u64);
                }
            },
            _ => return End::Stuck("a round-trip only the browser's tier makes".into()),
        }
    }
}

/// How many frames a reactor run calls its entry for: one, and one more over what it left.
const FRAMES: usize = 2;

/// Run `g` on `DomainSession` as [`FRAMES`] frames: its entry called again over the window and
/// powerbox the frame before it left, each frame run to its end (or held with `begin_pump`).
fn reactor(g: &Guest, held: bool, armed: bool) -> End {
    let m = g.module;
    let Ok(engine) = compile_bytecode(m) else {
        return End::Declined;
    };
    let e = Embedder::default();
    let (mut pb, args) = if held {
        let (pb, args) = (g.setup)(m, &e);
        pb.std_pb
            .set_stdin_blocking(matches!(g.outside, Outside::Feed(_)));
        (pb, args)
    } else {
        unheld(m, g, &e, armed)
    };
    pb.reserved_size_log2 = Some(temen_ir::default_reserved_log2());
    let (cfg, std_pb, _keep) = pb.into_run_config(RunMode::Cooperative);
    let Ok(mut session) = DomainSession::new(engine, cfg) else {
        e.stopper.close();
        return End::Declined;
    };
    let mut first = None;
    for frame in 0..FRAMES {
        let got = if held {
            match session.begin_pump(0, &args, TierUpConfig::default()) {
                Err(t) => End::Stuck(format!("{t:?} at the start of frame {frame}")),
                Ok(mut run) => pump(&mut run, &std_pb, g.outside, &e.stopper),
            }
        } else {
            if frame > 0 {
                if let Outside::Feed(bytes) = g.outside {
                    std_pb.provide_stdin(bytes, None);
                }
            }
            end_of_exit(session.call_func(0, &args).exit)
        };
        if frame == 0 {
            if !matches!(got, End::Value(_)) {
                e.stopper.close();
                return got;
            }
            first = Some(got);
        } else if !matches!(got, End::Value(_)) {
            e.stopper.close();
            return End::Stuck(format!("frame {frame} gave {got:?}"));
        }
    }
    e.stopper.close();
    first.unwrap_or(End::Stuck("no frames ran".into()))
}

/// The reservation a durable run's window sits in: room for a probe that grows its window.
const DURABLE_RESERVED_LOG2: u8 = 18;

/// Run `g` durably on `x`: uninterrupted, then frozen at its first safepoint (`ctl.trigger_freeze()`),
/// serialized by the snapshot codec, and thawed via `temen_runtime::thaw_with_args`.
fn durable(x: Executor, g: &Guest, armed: bool, want: &End) -> End {
    let inst = match probes::instrumented(g.module) {
        Ok(inst) => inst,
        Err(why) => return End::Stuck(why),
    };
    let digest = module_digest(&inst);
    let Some(whole_eng) = compile_for(x, &inst) else {
        return End::Declined;
    };
    let mode = match x {
        Executor::Pump => RunMode::Cooperative,
        Executor::Cranelift => RunMode::Parallel,
        Executor::Parallel => unreachable!("executor 2 has no durable runner (#2541)"),
    };

    let dur_res_log2 = temen_ir::default_reserved_log2().max(DURABLE_RESERVED_LOG2);

    // 1. Uninterrupted durable run.
    let e = Embedder::durable();
    let continued = g.outside == Outside::Continue;
    let (mut pb, args) = unheld(&inst, g, &e, continued);
    pb.reserved_size_log2 = Some(dur_res_log2);
    pb.durable_run = Some(true);
    pb.module_digest = Some(digest);
    let (cfg, _std_pb, _keep) = pb.into_run_config(mode);
    let whole = end_of_exit(run(whole_eng, 0, &args, cfg).exit);
    e.stopper.close();
    if whole != *want || !matches!(want, End::Value(_)) {
        return whole;
    }

    // 2. Frozen run (`ctl.trigger_freeze()` armed on domain creation).
    let Some(freeze_eng) = compile_for(x, &inst) else {
        return End::Declined;
    };
    let e = Embedder::durable();
    let (mut pb, args) = unheld(&inst, g, &e, false);
    pb.reserved_size_log2 = Some(dur_res_log2);
    pb.durable_run = Some(true);
    pb.module_digest = Some(digest);
    let (mut cfg, _std_pb, _keep) = pb.into_run_config(mode);
    let prev_cb = cfg.on_domain_created.take();
    cfg.on_domain_created = Some(Arc::new(move |id, ctl| {
        if let Some(ref prev) = prev_cb {
            prev(id, ctl.clone());
        }
        if id == temen_kernel::DomainId(0) {
            ctl.trigger_freeze();
        }
    }));
    let out = run(freeze_eng, 0, &args, cfg);
    let frozen_clean = matches!(out.exit, ContextExit::Returned(ref v) if v.is_empty());
    let froze = end_of_exit(out.exit);
    let snap = out.snapshot;
    let refused_note = out
        .notes
        .iter()
        .find(|n| n.starts_with("snapshot-refused:"))
        .cloned();
    // Drop `_keep` only after `run` finished (so `validate_durable_cut` saw any external holders!).
    drop(_keep);

    let thawed = match (frozen_clean, froze, snap, refused_note) {
        (true, _, Some(snap_bytes), _) => {
            let Some(thaw_eng) = compile_for(x, &inst) else {
                e.stopper.close();
                return End::Declined;
            };
            let (mut tpb, targs) = unheld(&inst, g, &e, armed);
            tpb.reserved_size_log2 = Some(dur_res_log2);
            tpb.durable_run = Some(true);
            let (tcfg, _tstd, _tkeep) = tpb.into_run_config(mode);
            match thaw_with_args(thaw_eng, digest, 0, &targs, &snap_bytes, tcfg) {
                Ok(tout) => end_of_exit(tout.exit),
                Err(why) => End::Stuck(format!("thaw failed: {why}")),
            }
        }
        (true, _, None, Some(note)) if note.contains("non-durable") => End::Declined,
        (true, _, None, Some(note)) => End::Stuck(note),
        (true, _, None, None) => End::Stuck("the run ended before its freeze landed".into()),
        (_, End::Declined, _, _) => End::Declined,
        (_, other, _, _) => End::Stuck(format!("the freeze did not unwind the root: {other:?}")),
    };
    e.stopper.close();
    match thawed {
        _ if thawed == *want => thawed,
        End::Trap(t) if t == "ThreadFault" && !armed && continued => End::Trap(t),
        End::Declined => End::Declined,
        other => End::Stuck(format!("frozen and thawed: {other:?}")),
    }
}
