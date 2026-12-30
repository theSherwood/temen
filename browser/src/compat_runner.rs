//! **Browser / `wasm32` portable compatibility runner (`#3357`).**
//!
//! Runs the exact same `wasm32`-clean probes defined in `temen_parity::probes` against the exact
//! same exception table (`temen_parity::compat::browser_mechanic_exception`) inside the real
//! `temen_browser` crate — compiled to `wasm32-unknown-unknown` (executed by Node in
//! `wasm32 differential` and by Chromium in `real-browser`) as well as natively in
//! `browser host guests`.
//!
//! Zero OS threads or syscalls: async host calls (`HostAsyncPlus100`) run through
//! `DeclaredCapHub` (`PumpStep::CapPark`), `SharedRegion` uses `RuntimeSharedRegion::from_bytes`,
//! and every pump loop is strictly iteration-bounded so a regression fails fast instead of hanging.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use temen_ir::{cap_id, handles, Memory, Module};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Limits, MemSpaceId,
    TrustSet,
};
use temen_parity::compat::{browser_mechanic_exception, BrowserRunner};
use temen_parity::probes::{
    mechanic_probes, offer_live_impl_probe_ir, parse_ir, parse_link_unit, AuthorityCheck,
    GrantRecipe, Mechanic, MechanicProbe, OutsideEvent, POST_CAP_PROBE_IR,
};
use temen_parity::Status;
use temen_runtime::driver::{CoopPump, DomainSession, PumpStep};
use temen_runtime::tierup::{Hotness, ProgramEmit, TierUpConfig};
use temen_runtime::{
    compile_bytecode, compile_library_bytecode, module_digest, CapHandler, CapRouter,
    DeclaredCapHub, GrantKind, InitialGrant, InitialSvcRequest, JitDurableMode, JitGrantConfig,
    RunConfig, RunMode, RuntimeSharedRegion, StdPowerbox, STD_HANDLE_CLOCK, STD_HANDLE_EXIT,
    STD_HANDLE_STDIN, STD_HANDLE_STDOUT,
};
use temen_snapshot::runtime::decode_runtime_artifact;

const MAX_PUMP_ITERS: usize = 4096;
const DURABLE_RESERVED_LOG2: u8 = 18;
const REACTOR_FRAMES: usize = 2;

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

fn verified(src: &str) -> Module {
    let m = parse_ir(src);
    temen_verify::verify_module(&m).expect("portable probe IR must verify");
    m
}

fn ensure_durable_mem(m: &Module) -> Module {
    let mut m = m.clone();
    let size_log2 = m.memory.map_or(16, |w| w.size_log2.max(16));
    m.memory = Some(Memory { size_log2 });
    temen_verify::verify_module(&m).expect("durable probe module must verify");
    m
}

// ---- Single-threaded wasm32-clean job-control stopper --------------------------------------------

#[derive(Default)]
struct BrowserStopper {
    ctl: Mutex<Option<DomainControl>>,
    stopped: AtomicBool,
    continued: AtomicBool,
}

impl BrowserStopper {
    fn attach(&self, ctl: DomainControl) {
        let mut slot = self.ctl.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_stopped() {
            ctl.set_paused(true);
        }
        *slot = Some(ctl);
    }

    fn set(&self, stopped: bool) {
        if !stopped {
            self.continued.store(true, Ordering::SeqCst);
        }
        let slot = self.ctl.lock().unwrap_or_else(|e| e.into_inner());
        self.stopped.store(stopped, Ordering::SeqCst);
        if let Some(ref ctl) = *slot {
            ctl.set_paused(stopped);
        }
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }
}

struct StopCap(Arc<BrowserStopper>);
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

struct ContinuedCap(Arc<BrowserStopper>);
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

// ---- Declarative GrantRecipe materializer (wasm32-clean) -----------------------------------------

struct BuiltRun {
    cfg: RunConfig,
    args: Vec<i64>,
    std_pb: Arc<StdPowerbox>,
    hub: Arc<DeclaredCapHub>,
    stopper: Arc<BrowserStopper>,
}

fn materialize_browser_run(
    root: &Module,
    grants: &[GrantRecipe],
    pass_args: bool,
    outside: OutsideEvent,
    durable: bool,
    digest: Option<[u8; 32]>,
) -> Result<BuiltRun, End> {
    let std_pb = StdPowerbox::new(Vec::new());
    std_pb.set_stdin_blocking(matches!(outside, OutsideEvent::FeedStdin(_)));
    std_pb.set_stepping_clock_ns(0, 1);

    let hub = DeclaredCapHub::new();
    let stopper = Arc::new(BrowserStopper::default());

    let mut router = CapRouter::new();
    router.with_fallback(Arc::clone(&std_pb) as Arc<dyn CapHandler>);

    let mut initial_grants: Vec<InitialGrant> = Vec::new();
    let mut initial_svc_requests: Vec<InitialSvcRequest> = Vec::new();
    let mut args = Vec::new();
    let mut next_inner: i32 = 100;
    let mut has_stop = false;

    let mut push_grant = |name: &str, kind: GrantKind| -> i32 {
        let slot = initial_grants.len() as u32;
        initial_grants.push(InitialGrant {
            name: name.to_string(),
            kind,
        });
        handles::pack(slot, 1)
    };

    for &g in grants {
        let handle: Option<i32> = match g {
            GrantRecipe::Stdout => Some(push_grant(
                "stdout",
                GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDOUT,
                },
            )),
            GrantRecipe::Stdin => Some(push_grant(
                "stdin",
                GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDIN,
                },
            )),
            GrantRecipe::Clock => Some(push_grant(
                "clock",
                GrantKind::Host {
                    type_id: cap_id::CLOCK,
                    inner_handle: STD_HANDLE_CLOCK,
                },
            )),
            GrantRecipe::Exit => Some(push_grant(
                "exit",
                GrantKind::Host {
                    type_id: cap_id::EXIT,
                    inner_handle: STD_HANDLE_EXIT,
                },
            )),
            GrantRecipe::AddressSpace => Some(push_grant(
                "memory",
                GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            )),
            GrantRecipe::SharedRegion => {
                let reg = RuntimeSharedRegion::from_bytes(
                    &vec![0u8; 1 << 16],
                    1,
                    MemSpaceId(1u64 << 48),
                    false,
                )
                .map_err(|_| End::Declined)?;
                Some(push_grant("region", GrantKind::SharedRegion(reg)))
            }
            GrantRecipe::Instantiator => Some(push_grant("instantiator", GrantKind::Instantiator)),
            GrantRecipe::Budget { fuel, mem } => Some(push_grant(
                "budget",
                GrantKind::BudgetLimits(Limits {
                    fuel: if fuel == 0 {
                        Limits::default().fuel
                    } else {
                        fuel
                    },
                    mem: if mem == 0 { Limits::default().mem } else { mem },
                    ..Limits::default()
                }),
            )),
            GrantRecipe::ChildModule { src } => {
                let cm = if durable {
                    ensure_durable_mem(&verified(src))
                } else {
                    verified(src)
                };
                let eng = compile_bytecode(&cm).map_err(|_| End::Declined)?;
                let kind = if durable {
                    GrantKind::Module(eng)
                } else {
                    GrantKind::NonDurableModule(eng)
                };
                Some(push_grant("module", kind))
            }
            GrantRecipe::RootChildAt { func_idx } => {
                let cm = temen_ir::child_image_at(root, func_idx).map_err(|_| End::Declined)?;
                let eng = compile_bytecode(&cm).map_err(|_| End::Declined)?;
                let kind = if durable {
                    GrantKind::Module(eng)
                } else {
                    GrantKind::NonDurableModule(eng)
                };
                Some(push_grant("module", kind))
            }
            GrantRecipe::Jit { table_log2 } => {
                let mut cfg = JitGrantConfig::new(table_log2);
                cfg.durable_mode = if durable {
                    JitDurableMode::Strict
                } else {
                    JitDurableMode::Disabled
                };
                Some(push_grant("jit", GrantKind::Jit(cfg)))
            }
            GrantRecipe::PicLibrary { src } => {
                let unit = parse_link_unit(src);
                let lib = compile_library_bytecode(&unit).map_err(|_| End::Declined)?;
                Some(push_grant("mylib", GrantKind::CompiledLibrary(lib)))
            }
            GrantRecipe::HostAsyncPlus100 => {
                let inner = next_inner;
                next_inner += 1;
                router.route_handle(cap_id::GUEST_IMPL_BASE, inner, hub.handler("plus100"));
                Some(push_grant(
                    "plus100",
                    GrantKind::Host {
                        type_id: cap_id::GUEST_IMPL_BASE,
                        inner_handle: inner,
                    },
                ))
            }
            // Single-threaded wasm32 has no OS thread pool inside the wasm instance.
            GrantRecipe::HostOffloadPlus100 => return Err(End::Declined),
            GrantRecipe::HostStop => {
                has_stop = true;
                let inner = next_inner;
                next_inner += 1;
                router.route_handle(
                    cap_id::GUEST_IMPL_BASE,
                    inner,
                    Arc::new(StopCap(Arc::clone(&stopper))),
                );
                Some(push_grant(
                    "stop",
                    GrantKind::Host {
                        type_id: cap_id::GUEST_IMPL_BASE,
                        inner_handle: inner,
                    },
                ))
            }
            GrantRecipe::HostContinued => {
                let inner = next_inner;
                next_inner += 1;
                router.route_handle(
                    cap_id::GUEST_IMPL_BASE,
                    inner,
                    Arc::new(ContinuedCap(Arc::clone(&stopper))),
                );
                Some(push_grant(
                    "continued",
                    GrantKind::Host {
                        type_id: cap_id::GUEST_IMPL_BASE,
                        inner_handle: inner,
                    },
                ))
            }
            GrantRecipe::InitialSvcBumpPair => {
                for x in [5, 30] {
                    initial_svc_requests.push(InitialSvcRequest {
                        export_idx: 0,
                        op: 0,
                        args: vec![x],
                        reply_slot: Arc::new(Mutex::new(None)),
                    });
                }
                None
            }
            GrantRecipe::FreezeAuthority => {
                let _ = push_grant("freeze_authority", GrantKind::FreezeAuthority);
                None
            }
        };
        if pass_args {
            if let Some(h) = handle {
                args.push(i64::from(h));
            }
        }
    }

    if durable && temen_ir::spawns_detached(root) {
        let _ = push_grant("freeze_authority", GrantKind::FreezeAuthority);
    }

    let on_domain_created: Option<Arc<dyn Fn(DomainId, DomainControl) + Send + Sync>> = if has_stop
    {
        let s = Arc::clone(&stopper);
        Some(Arc::new(move |_id, ctl| s.attach(ctl)))
    } else {
        None
    };

    let mut cfg = RunConfig {
        mode: RunMode::Cooperative,
        limits: Limits {
            fuel: 50_000_000,
            ..Limits::default()
        },
        caps: Arc::new(router),
        initial_grants,
        initial_svc_requests,
        declared_caps: Some(Arc::clone(&hub)),
        on_domain_created,
        durable_run: durable.then_some(true),
        reserved_size_log2: Some(if durable {
            temen_ir::default_reserved_log2().max(DURABLE_RESERVED_LOG2)
        } else {
            temen_ir::default_reserved_log2()
        }),
        module_digest: digest,
        ..RunConfig::default()
    };
    std_pb.attach_domain_control(&mut cfg);

    Ok(BuiltRun {
        cfg,
        args,
        std_pb,
        hub,
        stopper,
    })
}

fn arm_tierup(m: &Module) -> TierUpConfig {
    // Compile with the real `temen-wasm-jit` unified SoftMMU tier-up emitter (#3446, #3508) so
    // eligibility matches production browser execution (`page_checked: true`, `tierup_eligible`
    // requires all-i64 signature on emitted funcs).
    let page_log2 = temen_mem::host_page_size().trailing_zeros() as u8;
    let root = match temen_wasm_jit::compile_module_tierup_paged(m, false, page_log2) {
        Ok((_wasm, emit)) => {
            let all_i64 =
                |ts: &[temen_ir::ValType]| ts.iter().all(|t| *t == temen_ir::ValType::I64);
            let eligible: Vec<bool> = m
                .funcs
                .iter()
                .zip(emit)
                .map(|(f, e)| e && all_i64(&f.params) && all_i64(&f.results))
                .collect();
            ProgramEmit {
                eligible: eligible.into_boxed_slice().into(),
                page_checked: true,
                parks: false,
                hot: Hotness {
                    per_call: 0,
                    window: 0,
                },
            }
        }
        Err(_) => ProgramEmit::default(),
    };
    TierUpConfig {
        root,
        root_fallback: None,
        leaf: None,
        modules: None,
        linked: None,
    }
}

fn drive_pump(
    pump: &mut CoopPump,
    std_pb: &StdPowerbox,
    hub: &DeclaredCapHub,
    outside: OutsideEvent,
    stopper: &BrowserStopper,
    emitted_tier_seen: Option<&mut usize>,
) -> End {
    let mut feed = match outside {
        OutsideEvent::FeedStdin(b) => Some(b),
        _ => None,
    };
    let mut tier_hits = 0usize;
    for _ in 0..MAX_PUMP_ITERS {
        match pump.pump() {
            PumpStep::Done(out) => {
                if let Some(slot) = emitted_tier_seen {
                    *slot += tier_hits;
                }
                return end_of_exit(out.exit);
            }
            PumpStep::CapPark { id } => {
                if let Some(req) = hub.get(id) {
                    let arg = req.args.first().copied().unwrap_or(0);
                    hub.provide_cap(id, arg + 100, Some(&pump.waits()));
                } else {
                    return End::Stuck(format!("CapPark {id} missing from hub"));
                }
            }
            PumpStep::Paused => {}
            PumpStep::Idle { .. } if stopper.is_stopped() => stopper.set(false),
            PumpStep::Idle { .. } => match feed.take() {
                Some(bytes) => std_pb.provide_stdin(bytes, Some(&pump.waits())),
                None => return End::Stuck("browser CoopPump stuck Idle".into()),
            },
            PumpStep::TierUp { func, argv, .. } => {
                tier_hits += 1;
                // Execute the tiered function in the paused task's exact context via `bounce`
                // (emitted-wasm execution in V8/wasmi is pinned alongside this in
                // `browser/tests/coop_tierup_driver.rs` and `browser/browser-coop-grow-test.mjs`).
                let mut io = vec![0i64; argv.len().max(16)];
                io[..argv.len()].copy_from_slice(&argv);
                match pump.bounce(func, &mut io, None) {
                    Ok(Some(n)) => pump.deliver_tierup(&io[..n]),
                    Ok(None) => {
                        return End::Stuck("unexpected suspending bounce during TierUp".into());
                    }
                    Err(trap) => pump.deliver_tierup_trap(trap),
                }
            }
            PumpStep::JitInvoke { .. } | PumpStep::Resume { .. } => {
                return End::Stuck("unexpected browser JitInvoke/Resume step".into());
            }
        }
    }
    End::Stuck(format!("exceeded {MAX_PUMP_ITERS} pump iterations"))
}

fn run_browser_mechanic(runner: BrowserRunner, probe: &MechanicProbe) -> End {
    let m = verified(&(probe.src)());
    match runner {
        BrowserRunner::BrowserCoop => {
            let built = match materialize_browser_run(
                &m,
                probe.grants,
                probe.pass_grants_as_args,
                probe.outside,
                false,
                None,
            ) {
                Ok(b) => b,
                Err(e) => return e,
            };
            let Ok(eng) = compile_bytecode(&m) else {
                return End::Declined;
            };
            let mut pump = match CoopPump::new(eng, 0, &built.args, built.cfg) {
                Ok(p) => p,
                Err(t) => return End::Stuck(format!("CoopPump::new: {t:?}")),
            };
            drive_pump(
                &mut pump,
                &built.std_pb,
                &built.hub,
                probe.outside,
                &built.stopper,
                None,
            )
        }
        BrowserRunner::BrowserWasmJit => {
            let built = match materialize_browser_run(
                &m,
                probe.grants,
                probe.pass_grants_as_args,
                probe.outside,
                false,
                None,
            ) {
                Ok(b) => b,
                Err(e) => return e,
            };
            let Ok(eng) = compile_bytecode(&m) else {
                return End::Declined;
            };
            let mut pump =
                match CoopPump::new_with_tierup(eng, 0, &built.args, built.cfg, arm_tierup(&m)) {
                    Ok(p) => p,
                    Err(t) => return End::Stuck(format!("CoopPump::new_with_tierup: {t:?}")),
                };
            drive_pump(
                &mut pump,
                &built.std_pb,
                &built.hub,
                probe.outside,
                &built.stopper,
                None,
            )
        }
        BrowserRunner::BrowserFreezeWasmJit => {
            let dm = ensure_durable_mem(&m);
            let digest = module_digest(&dm);
            let built = match materialize_browser_run(
                &dm,
                probe.grants,
                probe.pass_grants_as_args,
                probe.outside,
                true,
                Some(digest),
            ) {
                Ok(b) => b,
                Err(e) => return e,
            };
            let Ok(eng) = compile_bytecode(&dm) else {
                return End::Declined;
            };
            let mut pump = match CoopPump::new_with_tierup(
                eng.clone(),
                0,
                &built.args,
                built.cfg,
                arm_tierup(&dm),
            ) {
                Ok(p) => p,
                Err(t) => return End::Stuck(format!("durable CoopPump::new_with_tierup: {t:?}")),
            };
            let snap_bytes = match pump.freeze_now() {
                Ok(b) => b,
                Err(e) => return End::Stuck(format!("CoopPump::freeze_now: {e}")),
            };
            drop(pump);

            let mut tbuilt = match materialize_browser_run(
                &dm,
                probe.grants,
                probe.pass_grants_as_args,
                probe.outside,
                true,
                Some(digest),
            ) {
                Ok(b) => b,
                Err(e) => return e,
            };
            // Unread `ServeQueue` requests are preserved durably in the snapshot (#3374);
            // do not re-inject `initial_svc_requests` on mid-execution thaw.
            tbuilt.cfg.initial_svc_requests.clear();
            let art = match decode_runtime_artifact(&snap_bytes) {
                Ok(a) => a,
                Err(e) => return End::Stuck(format!("decode_runtime_artifact: {e}")),
            };
            let mut tpump = match CoopPump::from_artifact(
                eng,
                0,
                &tbuilt.args,
                &art,
                tbuilt.cfg,
                arm_tierup(&dm),
            ) {
                Ok(p) => p,
                Err(e) => return End::Stuck(format!("CoopPump::from_artifact: {e}")),
            };
            drive_pump(
                &mut tpump,
                &tbuilt.std_pb,
                &tbuilt.hub,
                probe.outside,
                &tbuilt.stopper,
                None,
            )
        }
        BrowserRunner::BrowserWarm => {
            let dm = ensure_durable_mem(&m);
            let digest = module_digest(&dm);
            let built = match materialize_browser_run(
                &dm,
                probe.grants,
                probe.pass_grants_as_args,
                probe.outside,
                true,
                Some(digest),
            ) {
                Ok(b) => b,
                Err(e) => return e,
            };
            let Ok(eng) = compile_bytecode(&dm) else {
                return End::Declined;
            };
            let Ok(mut sess) = DomainSession::new(eng.clone(), built.cfg) else {
                return End::Declined;
            };
            let f0 = match sess.begin_pump(0, &built.args, arm_tierup(&dm)) {
                Ok(mut p) => drive_pump(
                    &mut p,
                    &built.std_pb,
                    &built.hub,
                    probe.outside,
                    &built.stopper,
                    None,
                ),
                Err(t) => return End::Stuck(format!("warm frame 0 begin_pump: {t:?}")),
            };
            if f0 != End::Value(probe.want) {
                return f0;
            }
            let idle_bytes = match sess.freeze_idle() {
                Ok(b) => b,
                Err(e) => return End::Stuck(format!("warm DomainSession::freeze_idle: {e}")),
            };
            drop(sess);

            let art = match decode_runtime_artifact(&idle_bytes) {
                Ok(a) => a,
                Err(e) => return End::Stuck(format!("decode warm artifact: {e}")),
            };
            let built2 = match materialize_browser_run(
                &dm,
                probe.grants,
                probe.pass_grants_as_args,
                probe.outside,
                true,
                Some(digest),
            ) {
                Ok(b) => b,
                Err(e) => return e,
            };
            let mut restored = match DomainSession::from_artifact(eng, &art, built2.cfg) {
                Ok(s) => s,
                Err(e) => return End::Stuck(format!("warm DomainSession::from_artifact: {e}")),
            };
            let mut last = End::Stuck("no frame 1".into());
            for _ in 1..REACTOR_FRAMES {
                last = match restored.begin_pump(0, &built2.args, arm_tierup(&dm)) {
                    Ok(mut p) => drive_pump(
                        &mut p,
                        &built2.std_pb,
                        &built2.hub,
                        probe.outside,
                        &built2.stopper,
                        None,
                    ),
                    Err(t) => End::Stuck(format!("warm frame 1 begin_pump: {t:?}")),
                };
            }
            last
        }
    }
}

/// Run the full browser / `wasm32` portable compatibility suite and enforce
/// `temen_parity::compat::browser_mechanic_exception` bidirectionally (`#3357`).
pub fn run_browser_compat_suite() -> Result<String, String> {
    let mut wrong: Vec<String> = Vec::new();
    let probes = mechanic_probes();
    let mut ran = 0usize;

    // 1. All 14 portable Mechanics × all 4 BrowserRunners (56 matrix runs).
    for probe in &probes {
        for &br in &BrowserRunner::ALL {
            ran += 1;
            let got = run_browser_mechanic(br, probe);
            let matched = got == End::Value(probe.want);
            let exc = browser_mechanic_exception(probe.mechanic, br);
            let ok = match exc.map(|c| c.status) {
                None => matched,
                Some(Status::Conditional) => matched,
                Some(Status::Declines) => !matched,
                Some(Status::NotYet) => !matched,
                Some(s) => {
                    wrong.push(format!("invalid browser exception status {s:?}"));
                    false
                }
            };
            if !ok {
                let msg = match exc {
                    None
                    | Some(temen_parity::Cell {
                        status: Status::Conditional,
                        ..
                    }) => format!(
                        "{} × {}: expected {}, got {got:?}",
                        probe.mechanic.label(),
                        br.label(),
                        probe.want,
                    ),
                    Some(c) if c.status == Status::NotYet => format!(
                        "{} × {}: now passes ({got:?}), stale NotYet ({})",
                        probe.mechanic.label(),
                        br.label(),
                        c.note,
                    ),
                    Some(c) => format!(
                        "{} × {}: manifest says {:?} ({}), got {got:?}",
                        probe.mechanic.label(),
                        br.label(),
                        c.status,
                        c.note,
                    ),
                };
                wrong.push(msg);
            }
        }
    }

    // 2. Browser capability probes: `Post`, `Offer`/`LiveImpl`, `Attester`, `ModuleLoader`,
    //    `FreezeAuthority`, `AuthorityCheck::ALL` (#1743), and `#3343` wasm-JIT freeze preemption.
    let post_probe = MechanicProbe {
        mechanic: Mechanic::SharedRegion,
        src: || POST_CAP_PROBE_IR.into(),
        grants: &[GrantRecipe::SharedRegion],
        pass_grants_as_args: true,
        outside: OutsideEvent::Nothing,
        want: 0,
    };
    let post_got = run_browser_mechanic(BrowserRunner::BrowserCoop, &post_probe);
    if post_got != End::Value(0) {
        wrong.push(format!("Browser Post cap probe failed: {post_got:?}"));
    }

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
    let offer_got = run_browser_mechanic(BrowserRunner::BrowserCoop, &offer_probe);
    if offer_got != End::Value(123) {
        wrong.push(format!(
            "Browser Offer/LiveImpl cap probe failed: {offer_got:?}"
        ));
    }

    // Attester + ModuleLoader smoke inside wasm32.
    {
        let att_m = verified(
            "memory 16\ndata 16384 \"foo\"\nfunc (i32) -> (i64) {\nblock 0 (va: i32) {\n  vp = i64.const 16384\n  vl = i64.const 3\n  vc = call.cap 12 3 (i64, i64) -> (i64) va (vp, vl)\n  return vc\n}\n}\n",
        );
        let eng = compile_bytecode(&att_m).map_err(|e| format!("attester compile: {e:?}"))?;
        let cfg = RunConfig {
            initial_grants: vec![InitialGrant {
                name: "att".into(),
                kind: GrantKind::Attester(TrustSet::parse_lines(b"*").unwrap()),
            }],
            ..RunConfig::default()
        };
        let mut pump = CoopPump::new(eng, 0, &[i64::from(handles::pack(0, 1))], cfg)
            .map_err(|t| format!("attester pump: {t:?}"))?;
        match pump.pump() {
            PumpStep::Done(out) if out.exit == ContextExit::Returned(vec![1]) => {}
            other => wrong.push(format!(
                "Browser Attester probe failed: {:?}",
                std::mem::discriminant(&other)
            )),
        }
    }

    // Authority & handle-liveness checks (#1743): verify exact expected refusals inside wasm32.
    for &check in &AuthorityCheck::ALL {
        let p = MechanicProbe {
            mechanic: Mechanic::SharedRegion,
            src: check.src_fn(),
            grants: check.grants(),
            pass_grants_as_args: !check.grants().is_empty(),
            outside: OutsideEvent::Nothing,
            want: 0,
        };
        let coop_got = run_browser_mechanic(BrowserRunner::BrowserCoop, &p);
        let jit_got = run_browser_mechanic(BrowserRunner::BrowserWasmJit, &p);
        if coop_got != jit_got {
            wrong.push(format!(
                "Browser Authority {} diverged between Coop ({coop_got:?}) and wasm-JIT ({jit_got:?})",
                check.id()
            ));
        }
        match check {
            AuthorityCheck::UngrantedHandle => {
                if !matches!(coop_got, End::Trap(ref t) if t == "CapFault") {
                    wrong.push(format!(
                        "UngrantedHandle expected CapFault, got {coop_got:?}"
                    ));
                }
            }
            AuthorityCheck::ClosedHandleReuse => {
                if !matches!(coop_got, End::Value(v) if v < 0)
                    && !matches!(coop_got, End::Trap(ref t) if t == "CapFault")
                {
                    wrong.push(format!(
                        "ClosedHandleReuse expected EBADF (<0) or CapFault, got {coop_got:?}"
                    ));
                }
            }
            AuthorityCheck::ReadonlyRegionAttenuation => {
                if !matches!(coop_got, End::Value(v) if v < 0) {
                    wrong.push(format!(
                        "ReadonlyRegionAttenuation expected negative errno, got {coop_got:?}"
                    ));
                }
            }
        }
    }

    // #3343 infinite-loop wasm-JIT freeze preemption inside wasm32.
    {
        let loop_m = verified(
            "func () -> (i64) {\nblock 0 () {\n  r = call 1 ()\n  return r\n}\n}\nfunc () -> (i64) {\nblock 0 () {\n  z = i64.const 0\n  br 1 (z)\n}\nblock 1 (i: i64) {\n  one = i64.const 1\n  n = i64.add i one\n  br 1 (n)\n}\n}\n",
        );
        let eng = compile_bytecode(&loop_m).map_err(|e| format!("loop compile: {e:?}"))?;
        let mut cfg = RunConfig {
            durable_run: Some(true),
            ..RunConfig::default()
        };
        cfg.limits.fuel = u64::MAX;
        let mut pump = CoopPump::new_with_tierup(eng, 0, &[], cfg, arm_tierup(&loop_m))
            .map_err(|t| format!("loop pump: {t:?}"))?;
        match pump.pump_for(32) {
            PumpStep::Paused => {}
            _ => wrong.push("#3343 durable infinite loop did not pause on Bytecode".into()),
        }
        pump.domain_ctl().trigger_freeze();
        match pump.pump_for(64) {
            PumpStep::Done(out) if out.snapshot.is_some() => {}
            _ => wrong.push("#3343 trigger_freeze did not preempt infinite loop".into()),
        }
    }

    // #3508: non-vacuous SoftMMU tier-up over a grown window containing a PROT_RO page (which
    // legacy `page_checked: false` / `scalar_extent()` declined to 0 tier-up hits).
    {
        let grow_ro_m = verified(
            "memory 16
func (i32) -> (i64) {
block 0 (vas: i32) {
  voff = i64.const 65536
  vlen = i64.const 65536
  vprot = i32.const 3
  vr0 = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)
  vro_off = i64.const 32768
  vro_len = i64.const 16384
  vro = i32.const 1
  vr1 = call.cap 3 2 (i64, i64, i32) -> (i64) vas (vro_off, vro_len, vro)
  vaddr = i64.const 65552
  vmark = i64.const 424242
  vgot = call 1 (vaddr, vmark)
  vs = i64.add vr0 vr1
  vout = i64.add vs vgot
  return vout
}
}
func (i64, i64) -> (i64) {
block 0 (vaddr: i64, vval: i64) {
  i64.store vaddr vval
  vl = i64.load vaddr
  return vl
}
}
",
        );
        let built = materialize_browser_run(
            &grow_ro_m,
            &[GrantRecipe::AddressSpace],
            true,
            OutsideEvent::Nothing,
            false,
            None,
        )
        .map_err(|e| format!("SoftMMU grow+RO materialize: {e:?}"))?;
        let eng = compile_bytecode(&grow_ro_m).map_err(|e| format!("grow+RO compile: {e:?}"))?;
        let mut pump =
            CoopPump::new_with_tierup(eng, 0, &built.args, built.cfg, arm_tierup(&grow_ro_m))
                .map_err(|t| format!("SoftMMU grow+RO pump: {t:?}"))?;
        let mut tier_hits = 0usize;
        let got = drive_pump(
            &mut pump,
            &built.std_pb,
            &built.hub,
            OutsideEvent::Nothing,
            &built.stopper,
            Some(&mut tier_hits),
        );
        if got != End::Value(424242) {
            wrong.push(format!("SoftMMU grow+RO expected 424242, got {got:?}"));
        }
        if tier_hits != 1 {
            wrong.push(format!(
                "SoftMMU grow+RO expected tier_hits == 1 (non-vacuous), got {tier_hits}"
            ));
        }
    }

    // #3508: non-vacuous SoftMMU tier-up over an aliased SharedRegion (on wasm32 FramePool,
    // `has_untranslatable_alias()` is false so the aliased helper tiers up natively; on 64-bit
    // native hosts, verify identical results).
    {
        let reg_m = verified(
            "memory 18
func (i32) -> (i64) {
block 0 (vrh: i32) {
  vlen = call.cap 4 3 () -> (i64) vrh ()
  vro = i64.const 0
  vprot = i32.const 3
  va = i64.const 65536
  vm0 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (va, vro, vlen, vprot)
  vb = i64.add va vlen
  vm1 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (vb, vro, vlen, vprot)
  vval = i64.const 41
  vgot = call 1 (va, vb, vval)
  vs = i64.add vm0 vm1
  vout = i64.add vs vgot
  return vout
}
}
func (i64, i64, i64) -> (i64) {
block 0 (va: i64, vb: i64, vval: i64) {
  i64.store va vval
  vr = i64.load vb
  return vr
}
}
",
        );
        let built = materialize_browser_run(
            &reg_m,
            &[GrantRecipe::SharedRegion],
            true,
            OutsideEvent::Nothing,
            false,
            None,
        )
        .map_err(|e| format!("SoftMMU SharedRegion materialize: {e:?}"))?;
        let eng = compile_bytecode(&reg_m).map_err(|e| format!("SharedRegion compile: {e:?}"))?;
        let mut pump =
            CoopPump::new_with_tierup(eng, 0, &built.args, built.cfg, arm_tierup(&reg_m))
                .map_err(|t| format!("SoftMMU SharedRegion pump: {t:?}"))?;
        let mut tier_hits = 0usize;
        let got = drive_pump(
            &mut pump,
            &built.std_pb,
            &built.hub,
            OutsideEvent::Nothing,
            &built.stopper,
            Some(&mut tier_hits),
        );
        if got != End::Value(41) {
            wrong.push(format!("SoftMMU SharedRegion expected 41, got {got:?}"));
        }
        if cfg!(target_arch = "wasm32") && tier_hits != 1 {
            wrong.push(format!(
                "SoftMMU SharedRegion on wasm32 expected tier_hits == 1, got {tier_hits}"
            ));
        }
    }

    // Pure-compute leaf compiles cleanly with `temen-wasm-jit` inside wasm32.
    {
        let leaf_m = verified(
            "func (i64) -> (i64) {\nblock 0 (x: i64) {\n  c = i64.const 10\n  r = i64.add x c\n  return r\n}\n}\n",
        );
        if let Err(e) = temen_wasm_jit::compile_module(&leaf_m) {
            wrong.push(format!("temen_wasm_jit::compile_module leaf failed: {e:?}"));
        }
    }

    if wrong.is_empty() {
        Ok(format!(
            "ok — {ran} browser mechanic runs + capability/authority/#3343/#3508 checks matched COMPATIBILITY.md"
        ))
    } else {
        Err(format!(
            "browser COMPATIBILITY.md mismatches ({}):\n{}",
            wrong.len(),
            wrong.join("\n")
        ))
    }
}
