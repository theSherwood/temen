//! Stage 2e embedder cutover bridge (`#3204`): routes `temen-run` execution onto `temen-runtime`
//! (`Engine::Bytecode` cooperative/parallel and `Engine::Cranelift`).
//!
//! Pure safe Rust (`unsafe` is never needed here). Adapts `temen_interp::Host` + `temen_kernel::GuestMem`
//! so every `HostCap` (`fs`, `exec`, `temen-capi` callbacks, `MemHooks`, custom `HostProc`s, §3e
//! streams/exit/clock, `call.import`) executes through `temen-runtime` while preserving 100%
//! behavioral parity with legacy callers until Stage 3 removes `temen-interp::Host`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use temen_interp::{Host, Value};
use temen_ir::{cap_id, Inst, Module, ValType};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Limits as KernelLimits,
    PageProt, Trap as KernelTrap,
};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run as runtime_run, CapHandler, DomainSession, Engine,
    RunConfig as RuntimeConfig, RunMode,
};

use crate::{Backend, Limits, Outcome};

/// Monotonic diagnostic counter incremented each time `temen-run` executes on `temen-runtime`.
/// Used by `tests/runtime_cutover.rs` to assert cutover paths actually run on `temen-runtime`.
static RUNTIME_CUTOVER_COUNT: AtomicU64 = AtomicU64::new(0);

#[doc(hidden)]
pub fn runtime_cutover_count() -> u64 {
    RUNTIME_CUTOVER_COUNT.load(Ordering::Acquire)
}

fn note_cutover() {
    RUNTIME_CUTOVER_COUNT.fetch_add(1, Ordering::AcqRel);
}

/// Safe adapter from `temen_kernel::GuestMem` to `temen_interp::GuestMem`.
struct KernelMemAdapter<'a>(&'a dyn GuestMem);

fn decode_prot(prot: i32) -> Option<PageProt> {
    match prot {
        0 => Some(PageProt::None),
        1 => Some(PageProt::Ro),
        3 => Some(PageProt::Rw),
        _ => None,
    }
}

impl temen_interp::GuestMem for KernelMemAdapter<'_> {
    fn read_bytes(&self, ptr: u64, len: u64) -> Option<Vec<u8>> {
        let len_usize = usize::try_from(len).ok()?;
        let end = ptr.checked_add(len)?;
        if end > self.0.window_size() {
            return None;
        }
        let mut buf = vec![0u8; len_usize];
        self.0.read_bytes(ptr, &mut buf).ok()?;
        Some(buf)
    }

    fn write_bytes(&mut self, ptr: u64, data: &[u8]) -> Option<()> {
        self.0.write_bytes(ptr, data).ok()
    }

    fn window_size(&self) -> u64 {
        self.0.window_size()
    }

    fn page_size(&self) -> i64 {
        self.0.page_size() as i64
    }

    fn map(&mut self, offset: u64, len: u64, prot: i32) -> i64 {
        let Some(p) = decode_prot(prot) else {
            return temen_ir::errno::EINVAL;
        };
        let Some(end) = offset.checked_add(len) else {
            return temen_ir::errno::EINVAL;
        };
        if end > self.0.window_size() && self.0.grow(end).is_err() {
            return temen_ir::errno::ENOMEM;
        }
        if len > 0 && self.0.protect(offset, len, p).is_err() {
            return temen_ir::errno::EINVAL;
        }
        0
    }

    fn unmap(&mut self, offset: u64, len: u64) -> i64 {
        if len > 0 && self.0.protect(offset, len, PageProt::None).is_err() {
            return temen_ir::errno::EINVAL;
        }
        0
    }

    fn protect(&mut self, offset: u64, len: u64, prot: i32) -> i64 {
        let Some(p) = decode_prot(prot) else {
            return temen_ir::errno::EINVAL;
        };
        if len > 0 && self.0.protect(offset, len, p).is_err() {
            return temen_ir::errno::EINVAL;
        }
        0
    }
}

fn map_interp_trap(t: temen_interp::Trap) -> KernelTrap {
    match t {
        temen_interp::Trap::OutOfFuel => KernelTrap::OutOfFuel,
        temen_interp::Trap::DivByZero => KernelTrap::DivByZero,
        temen_interp::Trap::IntOverflow => KernelTrap::IntOverflow,
        temen_interp::Trap::MemoryFault => KernelTrap::MemoryFault,
        temen_interp::Trap::StackOverflow => KernelTrap::StackOverflow,
        temen_interp::Trap::IndirectCallType => KernelTrap::IndirectCallType,
        temen_interp::Trap::Unreachable => KernelTrap::Unreachable,
        temen_interp::Trap::BadConversion => KernelTrap::BadConversion,
        temen_interp::Trap::CapFault => KernelTrap::CapFault,
        temen_interp::Trap::Exit(code) => KernelTrap::Exit(code),
        temen_interp::Trap::FiberFault => KernelTrap::FiberFault,
        temen_interp::Trap::ThreadFault => KernelTrap::ThreadFault,
        temen_interp::Trap::Malformed => KernelTrap::Malformed,
    }
}

/// Bridges `temen_interp::Host` into `temen_runtime::CapHandler` so `temen-run`'s existing
/// `HostCap` ecosystem (`fs`, `exec`, `temen-capi` callbacks, `MemHooks`, custom `HostProc`s,
/// §3e streams/exit/clock, `call.import`) executes natively on `temen-runtime`.
pub(crate) struct RuntimeHostBridge {
    host: Arc<Mutex<Host>>,
    ctl: Mutex<Option<Arc<DomainControl>>>,
}

impl RuntimeHostBridge {
    fn new(host: Arc<Mutex<Host>>) -> Arc<Self> {
        Arc::new(Self {
            host,
            ctl: Mutex::new(None),
        })
    }

    fn attach_domain(self: &Arc<Self>, cfg: &mut RuntimeConfig) {
        let bridge = Arc::clone(self);
        cfg.on_domain_created = Some(Arc::new(move |_id, ctl| {
            *bridge.ctl.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(ctl));
        }));
    }
}

impl CapHandler for RuntimeHostBridge {
    fn handles_external_powerbox(&self) -> bool {
        true
    }

    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let mut host = self.host.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = [0i64; 8];
        let mut adapter = mem.map(KernelMemAdapter);
        let mem_arg: Option<&mut dyn temen_interp::GuestMem> = adapter
            .as_mut()
            .map(|a| a as &mut dyn temen_interp::GuestMem);
        match host.cap_dispatch_slots_deferring(
            type_id, op, handle, args, &mut out, mem_arg, None, None, None,
        ) {
            Ok(()) => CapOutcome::Ready(out.to_vec()),
            Err(temen_interp::Trap::Exit(code)) => {
                drop(host);
                let ctl = self.ctl.lock().unwrap_or_else(|e| e.into_inner()).clone();
                if let Some(ctl) = ctl {
                    ctl.end(ContextExit::Exited(code));
                }
                CapOutcome::Trap(KernelTrap::Killed)
            }
            Err(t) => CapOutcome::Trap(map_interp_trap(t)),
        }
    }
}

/// Whether `m` uses legacy `temen-interp::Host`-coupled features not yet migrated off `Host`
/// (remains on legacy path until Stage 3 deletes `temen-interp::Host`).
fn module_uses_legacy_host_features(m: &Module) -> bool {
    if !m.impl_exports.is_empty() || m.debug_info.is_some() {
        return true;
    }
    if m.memory.is_some_and(|mem| mem.shadow.is_some()) {
        return true;
    }
    for imp in &m.imports {
        if matches!(
            imp.name.as_str(),
            "vm_map"
                | "vm_unmap"
                | "vm_protect"
                | "vm_page_size"
                | "vm_jit_compile"
                | "vm_jit_compile_linked"
                | "vm_jit_invoke2"
                | "vm_jit_release"
                | "vm_jit_install"
                | "vm_jit_uninstall"
                | "vm_jit_unit_info"
        ) {
            return true;
        }
    }
    for f in &m.funcs {
        for b in &f.blocks {
            for inst in &b.insts {
                match inst {
                    Inst::ExportHandle { .. }
                    | Inst::ImportAttach { .. }
                    | Inst::CallImportDyn { .. } => return true,
                    Inst::CapCall(c) => match c.type_id {
                        cap_id::JIT
                        | cap_id::JIT_CODE
                        | cap_id::INSTANTIATOR
                        | cap_id::MODULE_LOADER
                        | cap_id::MODULE
                        | cap_id::SHARED_REGION
                        | cap_id::BUDGET
                        | cap_id::ADDRESS_SPACE
                        | cap_id::BLOCKING
                        | cap_id::FREEZE_AUTHORITY => return true,
                        temen_ir::CAP_SELF_TYPE_ID
                            if !matches!(c.op, 0 | 1 | 2 | 3 | 4 | 5 | 13 | 17 | 18 | 19) =>
                        {
                            return true;
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
    }
    false
}

/// Whether a run of `m` under `host` and `limits` routes onto `temen-runtime`.
pub(crate) fn can_route_to_runtime(
    m: &Module,
    host: &Host,
    limits: &Limits,
    has_offers: bool,
) -> bool {
    if has_offers || host.is_durable() || host.signal_arm_pair().is_some() {
        return false;
    }
    if limits.mem.is_some()
        || limits.channel.is_some()
        || limits.spawn.is_some()
        || limits.maps.is_some()
    {
        return false;
    }
    !module_uses_legacy_host_features(m)
}

fn kernel_limits(limits: &Limits) -> KernelLimits {
    KernelLimits {
        fuel: limits.fuel(),
        ..KernelLimits::default()
    }
}

fn outcome_from_runtime(
    results: &[ValType],
    exit: ContextExit,
    has_deadline: bool,
    window_refused: bool,
) -> Result<Outcome, String> {
    if window_refused {
        return Err(crate::no_room_for_run());
    }
    match exit {
        ContextExit::Returned(raw) => Ok(Outcome::Returned(
            results
                .iter()
                .zip(raw.iter())
                .map(|(t, &v)| crate::typed(*t, v))
                .collect(),
        )),
        ContextExit::Exited(code) => Ok(Outcome::Exited(code)),
        ContextExit::Trapped(KernelTrap::Exit(code)) => Ok(Outcome::Exited(code)),
        ContextExit::Trapped(KernelTrap::Killed) if has_deadline => {
            Err("guest trapped (OutOfFuel) — detect-and-kill (§5)".into())
        }
        ContextExit::Trapped(t) => Err(format!("guest trapped ({t:?}) — detect-and-kill (§5)")),
    }
}

fn is_window_refused(module: &Module, out: &temen_runtime::RunOutput) -> bool {
    module.memory.is_some()
        && out.memory.is_none()
        && out.fuel_used == 0
        && out.exit == ContextExit::Trapped(KernelTrap::MemoryFault)
}

/// Read the low `min(reserved, max(mapped, cap))` bytes of guest memory from a
/// `temen_kernel::GuestMem`, skipping `PageProt::None` pages (including the NULL guard page) and
/// zero-filling any unmapped tail up to `cap` — matching `temen_interp::Mem::snapshot_window`.
fn snapshot_low_window(mem: Option<&dyn GuestMem>, cap: usize) -> Vec<u8> {
    let Some(mem) = mem else {
        return Vec::new();
    };
    let len = mem.reserved_size().min(mem.window_size().max(cap as u64)) as usize;
    let mut snap = vec![0u8; len];
    for run in mem.page_runs() {
        if run.prot == PageProt::None {
            continue;
        }
        let start = run.start as usize;
        if start >= len {
            continue;
        }
        let end = (run.start.saturating_add(run.len) as usize).min(len);
        if end > start {
            let _ = mem.read_bytes(start as u64, &mut snap[start..end]);
        }
    }
    snap
}

/// Compile `m` for `backend` (`Bytecode` or `Jit`) on `temen-runtime`, returning `None` if the
/// target engine declines this module (letting caller fall back cleanly).
fn compile_for_backend(backend: Backend, m: &Module) -> Option<Engine> {
    match backend {
        Backend::TreeWalk => None,
        Backend::Bytecode => compile_bytecode(m).ok(),
        Backend::Jit => compile_cranelift(m).ok(),
    }
}

/// Run a bare (non-powerbox) kernel on `temen-runtime` (`Engine::Cranelift`).
pub(crate) fn try_run_kernel(
    module: &Module,
    args: &[i64],
    limits: &Limits,
) -> Option<Result<Vec<Value>, String>> {
    if limits.mem.is_some()
        || limits.channel.is_some()
        || limits.spawn.is_some()
        || limits.maps.is_some()
        || module_uses_legacy_host_features(module)
    {
        return None;
    }
    let engine = compile_cranelift(module).ok()?;
    let mut admission_host = Host::new();
    limits.grant(&mut admission_host);
    let window = temen_interp::RootWindow::fresh(module, temen_ir::default_reserved_log2());
    let Some(_activation) = admission_host.begin_activation(limits.fuel(), window) else {
        return Some(Err(crate::no_room_for_run()));
    };
    note_cutover();
    let has_deadline = limits.deadline.is_some_and(|d| !d.is_zero());
    let cfg = RuntimeConfig {
        limits: kernel_limits(limits),
        mode: RunMode::Parallel,
        reserved_size_log2: Some(temen_ir::default_reserved_log2()),
        deadline: limits.deadline,
        ..RuntimeConfig::default()
    };
    let out = runtime_run(engine, 0, args, cfg);
    let window_refused = is_window_refused(module, &out);
    let results = &module.funcs[0].results;
    Some(
        match outcome_from_runtime(results, out.exit, has_deadline, window_refused) {
            Ok(Outcome::Returned(vals)) => Ok(vals),
            Ok(Outcome::Exited(code)) => Err(format!("kernel called Exit({code})")),
            Err(e) => Err(e),
        },
    )
}

pub(crate) enum TryRunOutcome {
    Ran(Result<(Outcome, Box<Host>), (String, Box<Host>)>),
    Declined(Box<Host>),
}

/// Run an `Instance` powerbox entry (func 0) on `temen-runtime` (`Bytecode` Coop/Parallel or
/// `Cranelift`), bridging `host` via [`RuntimeHostBridge`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_run_instance(
    backend: Backend,
    module: &Module,
    mut host: Host,
    limits: &Limits,
    args_blob: Option<Vec<u8>>,
    has_offers: bool,
    parallel: bool,
) -> TryRunOutcome {
    if !can_route_to_runtime(module, &host, limits, has_offers) {
        return TryRunOutcome::Declined(Box::new(host));
    }
    let Some(engine) = compile_for_backend(backend, module) else {
        return TryRunOutcome::Declined(Box::new(host));
    };
    let window = temen_interp::RootWindow::fresh(module, temen_ir::default_reserved_log2());
    let Some(_activation) = host.begin_activation(limits.fuel(), window) else {
        return TryRunOutcome::Ran(Err((crate::no_room_for_run(), Box::new(host))));
    };
    note_cutover();
    let has_deadline = limits.deadline.is_some_and(|d| !d.is_zero());
    let shared_host = Arc::new(Mutex::new(host));
    let bridge = RuntimeHostBridge::new(Arc::clone(&shared_host));
    let mode = if parallel || matches!(backend, Backend::Jit) {
        RunMode::Parallel
    } else {
        RunMode::Cooperative
    };
    let mut cfg = RuntimeConfig {
        limits: kernel_limits(limits),
        mode,
        reserved_size_log2: Some(temen_ir::default_reserved_log2()),
        args_blob,
        deadline: limits.deadline,
        caps: Arc::clone(&bridge) as Arc<dyn CapHandler>,
        ..RuntimeConfig::default()
    };
    bridge.attach_domain(&mut cfg);
    let out = runtime_run(engine, 0, &[], cfg);
    let window_refused = is_window_refused(module, &out);
    drop(bridge);
    let host = Box::new(
        Arc::try_unwrap(shared_host)
            .ok()
            .expect("runtime finished; host refcount is 1")
            .into_inner()
            .unwrap_or_else(|e| e.into_inner()),
    );
    let results = &module.funcs[0].results;
    TryRunOutcome::Ran(
        match outcome_from_runtime(results, out.exit, has_deadline, window_refused) {
            Ok(o) => Ok((o, host)),
            Err(e) => Err((e, host)),
        },
    )
}

/// Reusable build-once/run-many powerbox program backed by `temen-runtime` (`Engine::Cranelift`).
pub(crate) struct RuntimePowerboxProgram {
    inst: crate::Instance,
    win: u64,
    engine: Engine,
}

impl RuntimePowerboxProgram {
    pub(crate) fn try_compile(inst: &crate::Instance, win: u64) -> Option<Self> {
        if module_uses_legacy_host_features(&inst.module) {
            return None;
        }
        let engine = compile_cranelift(&inst.module).ok()?;
        Some(Self {
            inst: crate::Instance {
                module: Arc::clone(&inst.module),
                binding: None,
                hooks: None,
            },
            win,
            engine,
        })
    }

    pub(crate) fn run(&mut self, stdin: &[u8]) -> Result<crate::Run, String> {
        let mut host = Host::new();
        host.stdin = stdin.to_vec();
        self.inst.grant_caps(&mut host, self.win);
        let window =
            temen_interp::RootWindow::fresh(&self.inst.module, temen_ir::default_reserved_log2());
        let Some(_activation) = host.begin_activation(temen_interp::DEFAULT_FUEL, window) else {
            return Err(crate::no_room_for_run());
        };
        note_cutover();
        let shared_host = Arc::new(Mutex::new(host));
        let bridge = RuntimeHostBridge::new(Arc::clone(&shared_host));
        let mut cfg = RuntimeConfig {
            limits: kernel_limits(&Limits::default()),
            mode: RunMode::Parallel,
            reserved_size_log2: Some(temen_ir::default_reserved_log2()),
            caps: Arc::clone(&bridge) as Arc<dyn CapHandler>,
            ..RuntimeConfig::default()
        };
        bridge.attach_domain(&mut cfg);
        let out = runtime_run(self.engine.clone(), 0, &[], cfg);
        let window_refused = is_window_refused(&self.inst.module, &out);
        drop(bridge);
        let mut host = Arc::try_unwrap(shared_host)
            .ok()
            .expect("runtime finished; host refcount is 1")
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
        let outcome = match outcome_from_runtime(
            &self.inst.module.funcs[0].results,
            out.exit,
            false,
            window_refused,
        ) {
            Ok(o) => o,
            Err(e) => {
                return Err(crate::trap_err_with_output(
                    e,
                    &host.stdout_bytes(),
                    &host.stderr_bytes(),
                ))
            }
        };
        Ok(crate::Run {
            outcome,
            stdout: host.take_stdout(),
            stderr: host.take_stderr(),
            notes: host.take_notes(),
        })
    }
}

pub(crate) enum TryStartSession {
    Started(Result<Box<RuntimeSession>, String>),
    Declined(Box<Host>),
}

/// Persistent reactor session backed by `temen_runtime::DomainSession`.
pub(crate) struct RuntimeSession {
    session: DomainSession,
    host: Arc<Mutex<Host>>,
    module: Module,
    entry_sp: u64,
    snap: Vec<u8>,
    stderr_cache: Vec<u8>,
    has_deadline: bool,
    _activation: temen_interp::NodeRef,
}

impl RuntimeSession {
    pub(crate) fn try_start(
        backend: Backend,
        module: &Module,
        mut host: Host,
        limits: &Limits,
        entry_sp: u64,
        has_offers: bool,
    ) -> TryStartSession {
        if !can_route_to_runtime(module, &host, limits, has_offers) {
            return TryStartSession::Declined(Box::new(host));
        }
        let Some(engine) = compile_for_backend(backend, module) else {
            return TryStartSession::Declined(Box::new(host));
        };
        let window = temen_interp::RootWindow::fresh(module, temen_ir::default_reserved_log2());
        let Some(activation) = host.begin_activation(limits.fuel(), window) else {
            return TryStartSession::Started(Err(crate::no_room_for_run()));
        };
        note_cutover();
        let has_deadline = limits.deadline.is_some_and(|d| !d.is_zero());
        let shared_host = Arc::new(Mutex::new(host));
        let bridge = RuntimeHostBridge::new(Arc::clone(&shared_host));
        let mode = if matches!(backend, Backend::Jit) {
            RunMode::Parallel
        } else {
            RunMode::Cooperative
        };
        let mut cfg = RuntimeConfig {
            limits: kernel_limits(limits),
            mode,
            reserved_size_log2: Some(temen_ir::default_reserved_log2()),
            deadline: limits.deadline,
            caps: Arc::clone(&bridge) as Arc<dyn CapHandler>,
            ..RuntimeConfig::default()
        };
        bridge.attach_domain(&mut cfg);
        let mut session = match DomainSession::new(engine, cfg) {
            Ok(s) => s,
            Err(KernelTrap::MemoryFault) if module.memory.is_some() => {
                return TryStartSession::Started(Err(crate::no_room_for_run()))
            }
            Err(t) => {
                return TryStartSession::Started(Err(format!(
                    "guest trapped ({t:?}) — detect-and-kill (§5)"
                )))
            }
        };
        let out = session.call_func(0, &[]);
        let window_refused = is_window_refused(module, &out);
        if let Err(e) = outcome_from_runtime(
            &module.funcs[0].results,
            out.exit,
            has_deadline,
            window_refused,
        ) {
            return TryStartSession::Started(Err(e));
        }
        let snap = snapshot_low_window(out.memory.as_deref(), crate::REACTOR_SNAP_CAP);
        let stderr_cache = shared_host
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stderr_bytes();
        TryStartSession::Started(Ok(Box::new(Self {
            session,
            host: shared_host,
            module: module.clone(),
            entry_sp,
            snap,
            stderr_cache,
            has_deadline,
            _activation: activation,
        })))
    }

    pub(crate) fn call_export(&mut self, name: &str, args: &[Value]) -> Result<Vec<Value>, String> {
        let fidx = self
            .module
            .resolve_export(name)
            .ok_or_else(|| format!("no export named `{name}`"))?;
        note_cutover();
        let mut slots = Vec::with_capacity(args.len() + 1);
        slots.push(self.entry_sp as i64);
        for &v in args {
            slots.push(crate::value_slot(v));
        }
        let out = self.session.call_func(fidx, &slots);
        let window_refused = is_window_refused(&self.module, &out);
        self.snap = snapshot_low_window(out.memory.as_deref(), crate::REACTOR_SNAP_CAP);
        self.stderr_cache = self
            .host
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stderr_bytes();
        match outcome_from_runtime(
            &self.module.funcs[fidx as usize].results,
            out.exit,
            self.has_deadline,
            window_refused,
        )? {
            Outcome::Returned(v) => Ok(v),
            Outcome::Exited(code) => Err(format!("export `{name}` called Exit({code})")),
        }
    }

    pub(crate) fn snap(&self) -> &[u8] {
        &self.snap
    }

    pub(crate) fn stdout(&self) -> Vec<u8> {
        self.host
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stdout_bytes()
    }

    pub(crate) fn stderr(&self) -> &[u8] {
        &self.stderr_cache
    }
}
