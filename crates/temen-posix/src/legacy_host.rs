//! Legacy `temen-interp::Host` compatibility shim for `temen-posix` (`legacy-host` feature).
//!
//! Quarantined here so zero production crates depend on `temen-interp`; retired completely in
//! Stage 3c-B4 once legacy `Host` tests are migrated or retired.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use temen_interp::{
    put_results, CapState, ForkedProc, GuestMem as InterpGuestMem, Host,
    HostBuffer as InterpBuffer, HostProc, HostProcFork, HostProcGrant, NamedCapGrant, NodeRef,
    OpParks, ProcHandler, SignalSource, Trap as InterpTrap,
};
use temen_kernel::Trap as KernelTrap;

use crate::{
    classify_import_parks, new_posix, px_trace, px_vtable, resolve, runtime, state, Command,
    CorePipeToken, Ctx, ExecCmd, FdEntry, Posix, PosixMem, PosixPark, Proc, ProcEntry, StdoutSink,
    Terminal, World, OP_READ, OP_WRITE, SIGCHLD, SIG_DFL, SIG_IGN, UNMASKABLE,
};

struct InterpMem<'a>(&'a mut dyn InterpGuestMem);

impl PosixMem for InterpMem<'_> {
    fn read_bytes(&self, ptr: u64, len: u64) -> Option<Vec<u8>> {
        self.0.read_bytes(ptr, len)
    }

    fn write_bytes(&mut self, ptr: u64, data: &[u8]) -> Option<()> {
        self.0.write_bytes(ptr, data)
    }

    fn window_size(&self) -> u64 {
        self.0.window_size()
    }
}

impl PosixMem for temen_interp::WindowMem<'_> {
    fn read_bytes(&self, ptr: u64, len: u64) -> Option<Vec<u8>> {
        InterpGuestMem::read_bytes(self, ptr, len)
    }

    fn write_bytes(&mut self, ptr: u64, data: &[u8]) -> Option<()> {
        InterpGuestMem::write_bytes(self, ptr, data)
    }

    fn window_size(&self) -> u64 {
        InterpGuestMem::window_size(self)
    }
}

struct InterpStdoutSink(Arc<Mutex<InterpBuffer>>);

impl StdoutSink for InterpStdoutSink {
    fn push(&self, data: &[u8]) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(data)
    }

    fn read_all(&self) -> Vec<u8> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).to_vec()
    }
}

fn map_kernel_trap(t: KernelTrap) -> InterpTrap {
    match t {
        KernelTrap::Exit(c) => InterpTrap::Exit(c),
        KernelTrap::CapFault => InterpTrap::CapFault,
        KernelTrap::OutOfFuel => InterpTrap::OutOfFuel,
        KernelTrap::MemoryFault => InterpTrap::Malformed,
        KernelTrap::DivByZero => InterpTrap::DivByZero,
        KernelTrap::IntOverflow => InterpTrap::IntOverflow,
        KernelTrap::IndirectCallType => InterpTrap::IndirectCallType,
        KernelTrap::StackOverflow => InterpTrap::StackOverflow,
        KernelTrap::Unreachable => InterpTrap::Unreachable,
        _ => InterpTrap::CapFault,
    }
}

fn map_exec_cmd(cmd: ExecCmd) -> temen_interp::ExecCmd {
    match cmd {
        ExecCmd::Granted(h) => temen_interp::ExecCmd::Granted(h),
        ExecCmd::Staged => temen_interp::ExecCmd::Staged,
    }
}

fn map_park_event(ev: PosixPark) -> temen_interp::ParkEvent {
    match ev {
        PosixPark::TaskExit(pid) => temen_interp::ParkEvent::TaskExit(pid),
        PosixPark::TaskExitAny => temen_interp::ParkEvent::TaskExitAny,
        PosixPark::ForkSelf => temen_interp::ParkEvent::ForkSelf,
        PosixPark::ExecSelf { cmd } => temen_interp::ParkEvent::ExecSelf {
            cmd: map_exec_cmd(cmd),
        },
        PosixPark::SpawnSelf { cmd } => temen_interp::ParkEvent::SpawnSelf {
            cmd: map_exec_cmd(cmd),
        },
    }
}

impl Posix {
    /// Wire the controlling terminal on a legacy [`Host`].
    pub fn enable_terminal(&self, host: &mut Host) {
        let (h, backing, writers, pipe) = host.grant_terminal_input();
        let (lflag, cc) = Terminal::default_termios();
        let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        w.terminal = Some(Terminal {
            lflag,
            cc,
            vmin: 1,
            vtime: 0,
            rows: 24,
            cols: 80,
            input_handle: h,
            input_backing: backing,
            input_writers: writers,
            input_pipe: pipe,
            canon_buf: Vec::new(),
            rt_mode: false,
            rt_waitable: runtime::alloc_posix_waitable(),
        });
        drop(w);
        self.root.lock().unwrap_or_else(|e| e.into_inner()).term_in = Some(CorePipeToken::new(h));
    }

    /// Route fd-1 writes into a legacy `temen_interp::Host::shared_stdout` sink.
    pub fn set_interp_stdout_sink(&self, sink: Arc<Mutex<InterpBuffer>>) {
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stdout_sink = Some(Arc::new(InterpStdoutSink(sink)));
    }

    /// Grant `module` on `host` and register it as a filesystem executable at each of `paths`
    /// ([`Self::register_executable`]): one command of a run's command registry. It is granted once,
    /// however many paths name it, so every path runs the one copy of its code (#1883).
    pub fn grant_executable<S: AsRef<str>>(
        &self,
        host: &mut temen_interp::Host,
        module: &temen_interp::PreparedModule,
        paths: &[S],
    ) {
        let handle = host.grant_prepared(module);
        let win_log2 = module.module().memory.map_or(0, |mc| mc.size_log2);
        for path in paths {
            self.register_executable(path.as_ref(), handle, win_log2);
        }
    }

    /// Grant every IR module registered via [`Self::register_executable_module`] onto a legacy
    /// `TreeWalk` [`temen_interp::Host`], caching its handle alongside the module so `execve` /
    /// `pspawn` / `exec_resolve` work identically across `TreeWalk`, `Bytecode`, and `Jit` without
    /// a `Host`-coupled setup closure.
    pub fn grant_registered_modules(&self, host: &mut temen_interp::Host) {
        let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        for (_, cmd) in &mut w.commands {
            if let Command::IrModule {
                module,
                host_handle,
                ..
            } = cmd
            {
                *host_handle = Some(host.grant_module(module));
            }
        }
    }
}

/// Bind every named import of `m` to the POSIX personality granted at `handle`. Returns `false`
/// (nothing installed, fail-closed) on a non-POSIX import name. Call **after** [`grant`].
pub fn bind(m: &temen_ir::Module, host: &mut Host, handle: i32) -> bool {
    bind_with_fork(m, host, handle, None)
}

/// FORK.md PR 5 — [`bind`] plus the **`fork` endpoint**.
pub fn bind_with_fork(
    m: &temen_ir::Module,
    host: &mut Host,
    handle: i32,
    fork: Option<(u32, i32)>,
) -> bool {
    let mut binds = Vec::with_capacity(m.imports.len());
    for i in &m.imports {
        let bare = i.name.strip_prefix("posix.").unwrap_or(&i.name);
        if bare == "fork" {
            let Some((tid, fh)) = fork else { return false };
            binds.push(temen_interp::BoundImport::required(tid, 0, fh));
        } else {
            let Some(c) = resolve(&i.name) else {
                return false;
            };
            binds.push(temen_interp::BoundImport::required(c.type_id, c.op, handle));
        }
    }
    host.set_import_bindings(binds);
    true
}

struct SignalDoor(Arc<Mutex<Proc>>, Arc<Mutex<World>>);

impl SignalSource for SignalDoor {
    fn take_deliverable(&self) -> Option<(i32, i32, u64)> {
        let mut st = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if st.stopped_sig.is_some() {
            st.sig_armed.store(false, Ordering::Relaxed);
            return None;
        }
        if st.sig_stack_base == 0 {
            st.sig_armed.store(false, Ordering::Relaxed);
            return None;
        }
        let sp = st.sig_stack_base;
        loop {
            let deliverable = st.sig_pending & !st.sig_mask;
            if deliverable == 0 {
                st.sig_armed.store(false, Ordering::Relaxed);
                return None;
            }
            let s = deliverable.trailing_zeros() as i32;
            st.sig_pending &= !(1u64 << s);
            let handler = st.sig_handler.get(&s).copied().unwrap_or(SIG_DFL);
            if handler > SIG_IGN {
                st.note_delivery_flags(s);
                let saved = st.sig_mask;
                st.handler_mask_stack.push(saved);
                let sa = st.sig_action_mask.get(&s).copied().unwrap_or(0);
                st.sig_mask = (saved | (1u64 << s) | sa) & !UNMASKABLE;
                let more = (st.sig_pending & !st.sig_mask) != 0;
                st.sig_armed.store(more, Ordering::Relaxed);
                return Some((handler as i32, s, sp));
            }
        }
    }

    fn set_pipe_wake(&self, wake: Arc<dyn Fn(u32) + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).pipe_wake = Some(wake);
    }

    fn set_wake(&self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).wake = Some(wake);
    }

    fn set_chld_wake(&self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).chld_wake = Some(wake);
    }

    fn set_stop(&self, stop: Arc<dyn Fn(bool) + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).stop = Some(stop);
    }

    fn set_stop_apply(&self, apply: Arc<dyn Fn(bool) + Send + Sync>) {
        let mut p = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if p.stopped_sig.is_some() {
            apply(true);
        }
        p.stop_apply = Some(apply);
    }

    fn set_kill(&self, kill: Arc<dyn Fn() + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).kill = Some(kill);
    }

    fn set_kill_apply(&self, apply: Arc<dyn Fn() + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).kill_apply = Some(apply);
    }

    fn set_park_request(&self, req: Arc<dyn Fn(temen_interp::ParkEvent) + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).park_req =
            Some(Arc::new(move |ev: PosixPark| req(map_park_event(ev))));
    }

    fn exec_commit(&self) -> Option<Vec<u8>> {
        let mut p = self.0.lock().unwrap_or_else(|e| e.into_inner());
        p.pending_exec_image = None;
        let (blob, argv) = p.pending_exec.take()?;
        p.args = argv;
        p.recharge_tables();
        Some(blob)
    }

    fn exec_image(&self) -> Option<Arc<[u8]>> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending_exec_image
            .clone()
    }

    fn spawn_take(&self) -> Option<temen_interp::SpawnPlan> {
        let staged = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending_spawn
            .take()?;
        Some(temen_interp::SpawnPlan(staged))
    }

    fn spawn_commit(&self, plan: temen_interp::SpawnPlan) {
        let Ok(staged) = plan.0.downcast::<Proc>() else {
            return;
        };
        let staged = *staged;
        let mut p = self.0.lock().unwrap_or_else(|e| e.into_inner());
        p.fds = staged.fds;
        p.cwd = staged.cwd;
        p.pending_exec = staged.pending_exec;
        p.pending_exec_image = staged.pending_exec_image;
        p.pending_exec_heap = staged.pending_exec_heap;
        p.recharge_tables();
    }

    fn exec_keeps(&self) -> Option<Vec<i32>> {
        let p = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let fds = p.fds.iter().flatten().filter_map(|e| match e {
            FdEntry::CorePipe(t) => Some(t.get()),
            _ => None,
        });
        Some(fds.chain(p.term_in.as_ref().map(|t| t.get())).collect())
    }

    fn import_parks(&self, import: &str) -> Option<OpParks> {
        Some(match classify_import_parks(&self.1, &self.0, import)? {
            temen_runtime::OpParks::Never => OpParks::Never,
            temen_runtime::OpParks::OnChildren => OpParks::OnChildren,
            temen_runtime::OpParks::OnHost => OpParks::OnHost,
            temen_runtime::OpParks::Otherwise => OpParks::Otherwise,
        })
    }

    fn syscall_restart(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).restart_ok
    }

    fn interrupt_pending(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .deliverable_now()
    }

    fn reap_pending(&self) -> bool {
        let mut p = self.0.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut p.reap_wake)
    }

    fn stopped(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stopped_sig
            .is_some()
    }

    fn killed(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .term_sig
            .is_some()
    }

    fn handler_returned(&self) {
        let kill_fire = {
            let mut st = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(saved) = st.handler_mask_stack.pop() {
                st.sig_mask = saved & !UNMASKABLE;
            }
            st.arm_signals();
            st.dispatch_default_actions()
        };
        if let Some(f) = kill_fire {
            f();
        }
    }
}

/// Grant a POSIX personality on a legacy [`Host`].
pub fn grant(host: &mut Host, heap_base: u64, heap_end: u64, stdin: Vec<u8>) -> (i32, Posix) {
    let posix = new_posix(heap_base, heap_end, stdin);
    let handle = host.grant_host_proc(named_grant(&posix).grant);
    install(host, &posix, handle);
    (handle, posix)
}

/// #1894 — the personality as a legacy `Host` capability grant.
pub fn named_grant(posix: &Posix) -> NamedCapGrant {
    NamedCapGrant {
        grant: HostProcGrant::new(
            ProcHandler::Sync(handler(Arc::clone(&posix.world), Arc::clone(&posix.root))),
            captured(posix),
        )
        .forkable(fork_factory(
            Arc::clone(&posix.world),
            Arc::clone(&posix.root),
        )),
        process: None,
    }
}

/// #1688 — a thaw's registrar for the personality on a legacy [`Host`].
#[derive(Default)]
pub struct Thaw {
    posix: Option<Posix>,
}

impl Thaw {
    pub fn grant(&mut self, state: &[u8], _payer: &NodeRef) -> Option<NamedCapGrant> {
        if let Some(pid) = state::twin_of(state) {
            return twin_grant(self.posix.as_ref()?, pid);
        }
        let posix = Posix::from_state(state).ok()?;
        let g = named_grant(&posix);
        self.posix = Some(posix);
        Some(g)
    }

    pub fn posix(&self) -> Option<Posix> {
        self.posix.clone()
    }
}

fn twin_grant(posix: &Posix, pid: i32) -> Option<NamedCapGrant> {
    let proc_ = match posix
        .world
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .procs
        .get(&pid)
    {
        Some(ProcEntry::Live(p)) => Arc::clone(p),
        _ => return None,
    };
    let (signal, exit, exec_remap) = process_doors(&posix.world, &proc_, pid);
    Some(NamedCapGrant {
        grant: HostProcGrant::new(
            ProcHandler::Sync(handler(Arc::clone(&posix.world), Arc::clone(&proc_))),
            twin_state(pid),
        )
        .forkable(fork_factory(Arc::clone(&posix.world), Arc::clone(&proc_))),
        process: Some(temen_interp::ProcessDoors {
            signal: Some(signal),
            exit: Some(exit),
            exec_remap: Some(exec_remap),
            vtable: Some(px_vtable()),
        }),
    })
}

fn twin_state(pid: i32) -> CapState {
    CapState::Captured {
        capture: Box::new(move || state::twin_marker(pid)),
        restore: Box::new(|_| {}),
    }
}

#[allow(clippy::type_complexity)]
fn process_doors(
    world: &Arc<Mutex<World>>,
    child: &Arc<Mutex<Proc>>,
    pid: i32,
) -> (
    (Arc<dyn SignalSource + Send + Sync>, Arc<AtomicBool>),
    Arc<dyn Fn(i64) + Send + Sync>,
    temen_interp::ExecRemapHook,
) {
    let armed = child
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .sig_armed
        .clone();
    let exit_world = Arc::clone(world);
    let exit_child = Arc::clone(child);
    let exit = Arc::new(move |status: i64| {
        let (term, pgid, ppid) = {
            let c = exit_child.lock().unwrap_or_else(|e| e.into_inner());
            (c.term_sig, c.pgid, c.ppid)
        };
        let encoded = match term {
            Some(sig) => sig & 0x7f,
            None => ((status & 0xff) << 8) as i32,
        };
        let mut w = exit_world.lock().unwrap_or_else(|e| e.into_inner());
        w.procs.insert(
            pid,
            ProcEntry::Zombie {
                status: encoded,
                pgid,
                ppid,
            },
        );
        if let Some(ProcEntry::Live(t)) = w.procs.get(&ppid) {
            let _ = t
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .deliver_signal(SIGCHLD);
        }
    });
    let signal: Arc<dyn SignalSource + Send + Sync> =
        Arc::new(SignalDoor(Arc::clone(child), Arc::clone(world)));
    ((signal, armed), exit, exec_remap_hook(Arc::clone(child)))
}

fn captured(posix: &Posix) -> CapState {
    let (c, r) = (posix.clone(), posix.clone());
    CapState::Captured {
        capture: Box::new(move || c.capture_state()),
        restore: Box::new(move |bytes| {
            let _ = r.restore_state(bytes);
        }),
    }
}

/// Wire the personality granted at `handle` into a legacy [`Host`].
pub fn install(host: &mut Host, posix: &Posix, handle: i32) {
    let (source, armed) = cap_signal_source(posix);
    host.set_signal_source(source, armed);
    let (names, sigs) = px_vtable();
    host.set_host_proc_vtable(handle, names, sigs);
    host.push_exec_remap_hook(exec_remap_hook(Arc::clone(&posix.root)));
}

fn exec_remap_hook(proc_: Arc<Mutex<Proc>>) -> temen_interp::ExecRemapHook {
    Arc::new(move |pairs: &[(i32, i32)]| {
        let mut p = proc_.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((base, end)) = p.pending_exec_heap.take() {
            p.heap_next = base;
            p.heap_end = end;
            p.free_list.clear();
            p.allocated.clear();
            p.env_ptrs.clear();
            p.recharge_tables();
        }
        p.handler_mask_stack.clear();
        let tokens = p
            .fds
            .iter()
            .flatten()
            .filter_map(|e| match e {
                FdEntry::CorePipe(t) => Some(t.as_ref()),
                _ => None,
            })
            .chain(p.term_in.as_ref());
        let moves: Vec<(&CorePipeToken, i32)> = tokens
            .filter_map(|t| {
                let cur = t.get();
                let (_, nh) = pairs.iter().find(|(o, _)| *o == cur)?;
                Some((t, *nh))
            })
            .collect();
        for (t, nh) in moves {
            t.handle.store(nh, Ordering::Relaxed);
        }
    })
}

pub(crate) fn fork_factory(world: Arc<Mutex<World>>, proc_: Arc<Mutex<Proc>>) -> HostProcFork {
    Arc::new(move |pid: u64| {
        let asked = pid;
        let mut w = world.lock().unwrap_or_else(|e| e.into_inner());
        if pid != 0 {
            if let Some(existing) = w
                .last_fork_mint
                .as_ref()
                .filter(|(p, _)| *p == pid as i32)
                .map(|(_, c)| Arc::clone(c))
            {
                drop(w);
                return Some(ForkedProc {
                    handler: ProcHandler::Sync(handler(Arc::clone(&world), Arc::clone(&existing))),
                    signal: None,
                    refork: Some(fork_factory(Arc::clone(&world), existing)),
                    exit: None,
                    exec_remap: None,
                    state: twin_state(pid as i32),
                    abandon: None,
                });
            }
        }
        let mut child = proc_.lock().unwrap_or_else(|e| e.into_inner()).fork()?;
        child.core_task = pid != 0;
        let pid = if pid != 0 { pid as i32 } else { w.mint_pid() };
        child.pid = pid;
        let child = Arc::new(Mutex::new(child));
        w.procs.insert(pid, ProcEntry::Live(Arc::clone(&child)));
        if asked != 0 {
            w.last_fork_mint = Some((pid, Arc::clone(&child)));
        }
        drop(w);
        let (signal, exit, exec_remap) = process_doors(&world, &child, pid);
        let abandon_world = Arc::clone(&world);
        let abandon: Box<dyn FnOnce() + Send> = Box::new(move || {
            let mut w = abandon_world.lock().unwrap_or_else(|e| e.into_inner());
            w.procs.remove(&pid);
            if w.last_fork_mint.as_ref().is_some_and(|(p, _)| *p == pid) {
                w.last_fork_mint = None;
            }
        });
        Some(ForkedProc {
            handler: ProcHandler::Sync(handler(Arc::clone(&world), Arc::clone(&child))),
            signal: Some(signal),
            refork: Some(fork_factory(Arc::clone(&world), Arc::clone(&child))),
            exit: Some(exit),
            exec_remap: Some(exec_remap),
            state: if asked != 0 {
                twin_state(pid)
            } else {
                CapState::Uncaptured
            },
            abandon: Some(abandon),
        })
    })
}

/// Build the personality as a re-grantable legacy `HostProc` capability factory.
pub fn cap(
    heap_base: u64,
    heap_end: u64,
    stdin: Vec<u8>,
) -> (
    Posix,
    impl Fn() -> (HostProc, CapState) + Send + Sync + 'static,
) {
    let posix = new_posix(heap_base, heap_end, stdin);
    let p = posix.clone();
    let make = move || {
        (
            handler(Arc::clone(&p.world), Arc::clone(&p.root)),
            captured(&p),
        )
    };
    (posix, make)
}

/// Build a legacy `HostProc` factory over an existing [`Posix`] personality.
pub fn cap_handler_factory(
    posix: &Posix,
) -> impl Fn() -> (HostProc, CapState) + Send + Sync + 'static {
    let p = posix.clone();
    move || {
        (
            handler(Arc::clone(&p.world), Arc::clone(&p.root)),
            captured(&p),
        )
    }
}

/// Legacy `HostProcFork` over an existing [`Posix`]'s root process.
pub fn cap_fork_factory(posix: &Posix) -> HostProcFork {
    fork_factory(Arc::clone(&posix.world), Arc::clone(&posix.root))
}

/// Legacy `SignalSource` + armed flag over an existing [`Posix`]'s root process.
pub fn cap_signal_source(
    posix: &Posix,
) -> (
    Arc<dyn SignalSource + Send + Sync>,
    Arc<std::sync::atomic::AtomicBool>,
) {
    let armed = posix
        .root
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .sig_armed
        .clone();
    (
        Arc::new(SignalDoor(
            Arc::clone(&posix.root),
            Arc::clone(&posix.world),
        )),
        armed,
    )
}

/// Legacy `ExecRemapHook` over an existing [`Posix`]'s root process.
pub fn cap_exec_remap_hook(posix: &Posix) -> temen_interp::ExecRemapHook {
    exec_remap_hook(Arc::clone(&posix.root))
}

/// Legacy `net` capability factory over an existing [`Posix`] personality.
pub fn net_cap_factory(posix: &Posix) -> impl Fn() -> (HostProc, CapState) + Send + Sync + 'static {
    let world = Arc::clone(&posix.world);
    let root = Arc::clone(&posix.root);
    move || {
        (
            net_handler(Arc::clone(&world), Arc::clone(&root)),
            CapState::Uncaptured,
        )
    }
}

fn net_handler(world: Arc<Mutex<World>>, proc_: Arc<Mutex<Proc>>) -> HostProc {
    Box::new(
        move |op, args, out, mem, _minter: Option<&mut dyn temen_interp::RegionMinter>| {
            let mut adapter = mem.map(InterpMem);
            let mem_dyn: Option<&mut dyn PosixMem> =
                adapter.as_mut().map(|a| a as &mut dyn PosixMem);
            let r =
                crate::net_dispatch(&world, &proc_, op, args, mem_dyn).map_err(map_kernel_trap)?;
            put_results(out, &[r])
        },
    )
}

pub(crate) fn handler(world: Arc<Mutex<World>>, proc_: Arc<Mutex<Proc>>) -> HostProc {
    Box::new(
        move |op, args, out, mem, _minter: Option<&mut dyn temen_interp::RegionMinter>| {
            let mut adapter = mem.map(InterpMem);
            let mem_dyn: Option<&mut dyn PosixMem> =
                adapter.as_mut().map(|a| a as &mut dyn PosixMem);
            let mut w = world.lock().unwrap_or_else(|e| e.into_inner());
            let mut p = proc_.lock().unwrap_or_else(|e| e.into_inner());
            let mut st = Ctx {
                w: &mut w,
                p: &mut p,
                wake_after: Vec::new(),
            };
            if px_trace() {
                if op == OP_WRITE {
                    let txt = mem_dyn
                        .as_ref()
                        .and_then(|m| {
                            m.read_bytes(
                                args.get(1).copied().unwrap_or(0) as u64,
                                args.get(2).copied().unwrap_or(0).max(0) as u64,
                            )
                        })
                        .map(|b| String::from_utf8_lossy(&b).into_owned())
                        .unwrap_or_default();
                    eprintln!(
                        "[px] op=0 fd={} {:?}",
                        args.first().copied().unwrap_or(-1),
                        txt
                    );
                } else {
                    eprintln!("[px] op={op} args={args:?}");
                }
            }
            let res = st.dispatch_common(op, args, mem_dyn);
            if px_trace() && op == OP_READ {
                eprintln!("[px] read -> {res:?}");
            }
            let wakes = std::mem::take(&mut st.wake_after);
            drop(p);
            drop(w);
            if !wakes.is_empty() {
                #[cfg(target_arch = "wasm32")]
                for wk in wakes {
                    wk();
                }
                #[cfg(not(target_arch = "wasm32"))]
                std::thread::spawn(move || {
                    for wk in wakes {
                        wk();
                    }
                });
            }
            put_results(out, &[res.map_err(map_kernel_trap)?])
        },
    )
}
