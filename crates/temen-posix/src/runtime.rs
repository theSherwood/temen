//! Stage 2c (`#3202`): Native `temen-runtime` integration for `temen-posix` via the 4-hook
//! [`LifecycleHooks`] trait, [`DomainControl`], [`WaitIndex`], and [`CapHandler::call_ex`].
//!
//! Shares ONE [`World`] / [`Proc`] / [`Ctx::dispatch_common`] implementation with the legacy
//! `temen-interp` compatibility shim (Invariant 15) while using ZERO `SignalSource` closures on
//! the `temen-runtime` path.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use temen_ir::cap_id;
use temen_kernel::{
    CapOutcome, CapPool, ContextExit, ContextId, DomainControl, DomainId,
    GuestMem as KernelGuestMem, LifecycleHooks, Trap as KernelTrap, WaitIndex, WaitKey, WaitableId,
    WakeReason,
};
use temen_runtime::{
    CapHandler, CapResult, CloneDomainPlan, Engine, ExecImageSource, ForkedTwin, GrantKind,
    InitialGrant, ReplaceImagePlan, RunConfig, SpawnProcessPlan, TwinFactory,
};

use crate::{
    new_posix, px_vtable, read_guest_path, read_guest_words, rooted, waitpid_matches_child,
    Command, CorePipeToken, Ctx, ExecCmd, FdEntry, Posix, PosixMem, Proc, ProcEntry, ProcessFiles,
    Staged, Terminal, World, EAGAIN, ECHILD, EFAULT, EINVAL, ENOMEM, OP_DUP2, OP_EXECVE, OP_FORK,
    OP_PSPAWN, OP_READ, OP_WAIT, OP_WAIT4, OP_WAITPID, PID_MAX, PSPAWN_CHDIR, PSPAWN_CLOSE,
    PSPAWN_DUP2, PSPAWN_MAX_ACTIONS, SIGCHLD, SIGKILL, SIGTTIN, SIG_DFL, SIG_IGN, UNMASKABLE,
    WCONTINUED, WNOHANG, WUNTRACED,
};

/// Distinct namespace for `temen-posix`-owned `WaitableId`s (well below `temen-runtime`'s
/// `1 << 62` internal waitables).
static NEXT_POSIX_WAITABLE: AtomicU64 = AtomicU64::new(1u64 << 48);

pub(crate) fn alloc_posix_waitable() -> WaitableId {
    WaitableId(NEXT_POSIX_WAITABLE.fetch_add(1, Ordering::Relaxed))
}

fn apply_exec_commit(
    proc_: &Arc<Mutex<Proc>>,
    new_argv: Option<Vec<String>>,
    new_heap: Option<(u64, u64)>,
    remap_pairs: &[(i32, i32)],
) {
    let mut p = proc_.lock().unwrap_or_else(|e| e.into_inner());
    p.pending_exec = None;
    p.pending_exec_image = None;
    p.pending_exec_heap = None;
    if let Some(argv) = new_argv {
        p.args = argv;
    }
    if let Some((base, end)) = new_heap {
        p.heap_next = base;
        p.heap_end = end;
        p.free_list.clear();
        p.allocated.clear();
        p.env_ptrs.clear();
    }
    // Old image's signal-handler frames are gone with it; mask itself survives exec (POSIX).
    p.handler_mask_stack.clear();
    p.rt_term_read_authorized = false;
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
            let (_, nh) = remap_pairs.iter().find(|(o, _)| *o == cur)?;
            Some((t, *nh))
        })
        .collect();
    for (t, nh) in moves {
        t.handle.store(nh, Ordering::Relaxed);
    }
    p.recharge_tables();
    p.arm_signals();
}

/// 4-hook [`LifecycleHooks`] implementation for one POSIX process running on `temen-runtime`.
pub struct PosixHooks {
    world: Arc<Mutex<World>>,
    proc_: Arc<Mutex<Proc>>,
    pid: i32,
    /// The `DomainId` of the POSIX process that owns this [`PosixHooks`]. Detached §14 child
    /// domains (`Instantiator.spawn`) inherit their parent's `hooks` Arc, so their exits arrive
    /// here with a different `DomainId` and must be ignored.
    owner_domain: AtomicU32,
}

impl PosixHooks {
    fn new(world: Arc<Mutex<World>>, proc_: Arc<Mutex<Proc>>, pid: i32) -> Arc<PosixHooks> {
        Self::for_domain(world, proc_, pid, DomainId(0))
    }

    fn for_domain(
        world: Arc<Mutex<World>>,
        proc_: Arc<Mutex<Proc>>,
        pid: i32,
        owner: DomainId,
    ) -> Arc<PosixHooks> {
        Arc::new(PosixHooks {
            world,
            proc_,
            pid,
            owner_domain: AtomicU32::new(owner.0),
        })
    }
}

impl LifecycleHooks for PosixHooks {
    fn take_upcall(&self, _domain: DomainId) -> Option<(u32, i64, u64)> {
        let mut st = self.proc_.lock().unwrap_or_else(|e| e.into_inner());
        if st.stopped_sig.is_some() || st.sig_stack_base == 0 {
            st.arm_signals();
            return None;
        }
        let sp = st.sig_stack_base;
        let mut cand = st.sig_pending & !st.sig_mask;
        while cand != 0 {
            let s = cand.trailing_zeros() as i32;
            cand &= !(1u64 << s);
            let handler = st.sig_handler.get(&s).copied().unwrap_or(SIG_DFL);
            if handler > SIG_IGN {
                st.sig_pending &= !(1u64 << s);
                st.note_delivery_flags(s);
                if !st.restart_ok {
                    st.rt_term_read_authorized = false;
                }
                let saved = st.sig_mask;
                st.handler_mask_stack.push(saved);
                let sa = st.sig_action_mask.get(&s).copied().unwrap_or(0);
                st.sig_mask = (saved | (1u64 << s) | sa) & !UNMASKABLE;
                st.arm_signals();
                return Some((handler as u32, i64::from(s), sp));
            }
            // Discard ignored / continue-default pending bits, but never drop a pending
            // `SIG_DFL` Terminate/Stop signal before `dispatch_default_actions()` handles it.
            if handler == SIG_IGN
                || matches!(
                    crate::default_action(s),
                    crate::DefaultAction::Ignore | crate::DefaultAction::Continue
                )
            {
                st.sig_pending &= !(1u64 << s);
            }
        }
        st.arm_signals();
        None
    }

    fn upcall_finished(&self, _domain: DomainId) {
        let fire = {
            let mut st = self.proc_.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(saved) = st.handler_mask_stack.pop() {
                st.sig_mask = saved & !UNMASKABLE;
            }
            let kill = st.dispatch_default_actions();
            st.arm_signals();
            kill
        };
        if let Some(f) = fire {
            f();
        }
    }

    fn should_restart_park(&self, _domain: DomainId) -> bool {
        self.proc_
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .restart_ok
    }

    fn on_domain_exit(&self, domain: DomainId, exit: &ContextExit) {
        if domain.0 != self.owner_domain.load(Ordering::Acquire) {
            return;
        }
        let (dropped_fds, dropped_dirs) = {
            let mut c = self.proc_.lock().unwrap_or_else(|e| e.into_inner());
            // Only non-root child processes transitioning `Live -> Zombie` drop their open
            // descriptors here (`#2885`, `#2894`); the root process (`pid == 1`) keeps `fds`
            // intact until the embedder drops `Posix` so durable freeze (`Posix::capture_state`)
            // can snapshot open descriptors after `run()` returns.
            if self.pid != 1 {
                (std::mem::take(&mut c.fds), std::mem::take(&mut c.dirs))
            } else {
                (Vec::new(), Vec::new())
            }
        };
        drop(dropped_fds);
        drop(dropped_dirs);
        let mut chld_wakes: Vec<(DomainControl, WaitableId)> = Vec::new();
        let mut fn_wakes: Vec<Arc<dyn Fn() + Send + Sync>> = Vec::new();
        {
            let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
            // `#3563`: snapshot `(term_sig, pgid, ppid)` strictly under `World::lock` (matching
            // the global `World -> Proc` lock order) so concurrent parent exit reparenting
            // (`cp.ppid = 1`), `setpgid`, or `kill` can never race with `Live -> Zombie`.
            let (term_sig, pgid, ppid) = {
                let c = self.proc_.lock().unwrap_or_else(|e| e.into_inner());
                (c.term_sig, c.pgid, c.ppid)
            };
            let encoded: i32 = match term_sig {
                Some(sig) => sig & 0x7f,
                None => match exit {
                    ContextExit::Exited(code) => (code & 0xff) << 8,
                    ContextExit::Returned(vals) => {
                        ((vals.first().copied().unwrap_or(0) & 0xff) << 8) as i32
                    }
                    ContextExit::Trapped(KernelTrap::Exit(code)) => (code & 0xff) << 8,
                    ContextExit::Trapped(KernelTrap::Killed) => SIGKILL & 0x7f,
                    ContextExit::Trapped(_) => (128 & 0xff) << 8,
                },
            };
            // `#2891`: only transition `Live -> Zombie` when `w.procs[&self.pid]` still holds
            // *this* process, so a stale/colliding exit hook can never overwrite another entry.
            if self.pid != 1 {
                let owns_slot = matches!(
                    w.procs.get(&self.pid),
                    Some(ProcEntry::Live(cur)) if Arc::ptr_eq(cur, &self.proc_)
                );
                debug_assert!(
                    owns_slot,
                    "exit hook pid {} does not match live ProcEntry",
                    self.pid
                );
                if owns_slot {
                    w.procs.insert(
                        self.pid,
                        ProcEntry::Zombie {
                            status: encoded,
                            pgid,
                            ppid,
                        },
                    );
                }
            }
            // `#2887`: POSIX orphan reparenting — reparent both live children AND unreaped
            // zombie children to PID 1 (init), and notify PID 1 if any reparented child is
            // already waitable (zombie or fresh stop/continue).
            let self_pid = self.pid;
            let mut notify_init = false;
            if self_pid != 1 {
                for (&other_pid, entry) in w.procs.iter_mut() {
                    if other_pid == self_pid {
                        continue;
                    }
                    match entry {
                        ProcEntry::Live(child) => {
                            let mut cp = child.lock().unwrap_or_else(|e| e.into_inner());
                            if cp.ppid == self_pid {
                                cp.ppid = 1;
                                if cp.stop_fresh || cp.cont_fresh {
                                    notify_init = true;
                                }
                            }
                        }
                        ProcEntry::Zombie { ppid: z_ppid, .. } => {
                            if *z_ppid == self_pid {
                                *z_ppid = 1;
                                notify_init = true;
                            }
                        }
                    }
                }
            }
            let mut notify_target = |target_pid: i32| {
                if let Some(ProcEntry::Live(parent)) = w.procs.get(&target_pid) {
                    let mut pp = parent.lock().unwrap_or_else(|e| e.into_inner());
                    pp.reap_wake = true;
                    if let Some(f) = pp.deliver_signal(SIGCHLD) {
                        fn_wakes.push(f);
                    }
                    if let Some(cw) = pp.chld_wake.clone() {
                        fn_wakes.push(cw);
                    }
                    if let Some(ctl) = pp.rt_ctl.clone() {
                        chld_wakes.push((ctl, pp.chld_waitable));
                    }
                }
            };
            if ppid != self_pid {
                notify_target(ppid);
            }
            if notify_init && ppid != 1 && self_pid != 1 {
                notify_target(1);
            }
        }
        for (ctl, waitable) in chld_wakes {
            ctl.notify_object_all(waitable, WakeReason::Ready);
        }
        for f in fn_wakes {
            f();
        }
    }
}

/// [`CapHandler`] implementation for one POSIX process running on `temen-runtime`.
pub struct PosixCapHandler {
    world: Arc<Mutex<World>>,
    proc_: Arc<Mutex<Proc>>,
    /// Parent router fallback (e.g. `StdPowerbox` for `exit`/`stdout`/`stdin`/`clock`, `fs`,
    /// `net`) carried into forked twins and `pspawn` children so non-POSIX host capabilities keep
    /// working across process boundaries.
    fallback: Option<Arc<dyn CapHandler>>,
}

impl PosixCapHandler {
    fn new(world: Arc<Mutex<World>>, proc_: Arc<Mutex<Proc>>) -> Arc<PosixCapHandler> {
        Self::with_fallback(world, proc_, None)
    }

    fn with_fallback(
        world: Arc<Mutex<World>>,
        proc_: Arc<Mutex<Proc>>,
        fallback: Option<Arc<dyn CapHandler>>,
    ) -> Arc<PosixCapHandler> {
        Arc::new(PosixCapHandler {
            world,
            proc_,
            fallback,
        })
    }
}

fn wrap_with_fallback(
    handler: Arc<PosixCapHandler>,
    fallback: Option<Arc<dyn CapHandler>>,
) -> Arc<dyn CapHandler> {
    match fallback {
        Some(fb) => {
            let mut router = temen_runtime::CapRouter::new();
            router.route_handle(cap_id::GUEST_IMPL_BASE, 0, handler);
            router.with_fallback(fb);
            Arc::new(router)
        }
        None => handler,
    }
}

fn has_matching_live_child(w: &World, self_pid: i32, self_pgid: i32, pid_filter: i64) -> bool {
    w.procs.iter().any(|(&tpid, e)| {
        let ProcEntry::Live(t) = e else {
            return false;
        };
        if tpid == self_pid {
            return false;
        }
        let tp = t.lock().unwrap_or_else(|e| e.into_inner());
        waitpid_matches_child(self_pid, self_pgid, pid_filter, tpid, tp.ppid, tp.pgid)
    })
}

fn has_matching_waitpid_event(
    w: &World,
    self_pid: i32,
    self_pgid: i32,
    pid_filter: i64,
    opts: i64,
) -> bool {
    for (&tpid, e) in w.procs.iter() {
        if tpid == self_pid {
            continue;
        }
        match e {
            ProcEntry::Zombie { pgid, ppid, .. } => {
                if waitpid_matches_child(self_pid, self_pgid, pid_filter, tpid, *ppid, *pgid) {
                    return true;
                }
            }
            ProcEntry::Live(t) if (opts & (WUNTRACED | WCONTINUED)) != 0 => {
                let tp = t.lock().unwrap_or_else(|e| e.into_inner());
                if tp.term_sig.is_some() {
                    continue;
                }
                if waitpid_matches_child(self_pid, self_pgid, pid_filter, tpid, tp.ppid, tp.pgid)
                    && (((opts & WUNTRACED) != 0 && tp.stop_fresh)
                        || ((opts & WCONTINUED) != 0 && tp.cont_fresh))
                {
                    return true;
                }
            }
            ProcEntry::Live(_) => {}
        }
    }
    false
}

fn make_rt_fork_factory(
    world: Arc<Mutex<World>>,
    parent: Arc<Mutex<Proc>>,
    fallback: Option<Arc<dyn CapHandler>>,
) -> TwinFactory {
    Box::new(
        move |pid: i32, dom: DomainId, ctl: DomainControl, _waits: Arc<WaitIndex>| {
            let mut w = world.lock().unwrap_or_else(|e| e.into_inner());
            if w.procs.len() >= PID_MAX || w.procs.contains_key(&pid) {
                return None;
            }
            let mut child = parent.lock().unwrap_or_else(|e| e.into_inner()).fork()?;
            child.pid = pid;
            child.core_task = true;
            child.rt_ctl = Some(ctl);
            let child_arc = Arc::new(Mutex::new(child));
            w.register_proc(pid, ProcEntry::Live(Arc::clone(&child_arc)))
                .ok()?;
            drop(w);

            let hooks =
                PosixHooks::for_domain(Arc::clone(&world), Arc::clone(&child_arc), pid, dom);
            let posix_caps = PosixCapHandler::with_fallback(
                Arc::clone(&world),
                Arc::clone(&child_arc),
                fallback.clone(),
            );
            let caps = wrap_with_fallback(posix_caps, fallback.clone());
            let abandon_world = Arc::clone(&world);
            let abandon_proc = Arc::clone(&child_arc);
            let abandon: Box<dyn FnOnce() + Send> = Box::new(move || {
                let mut w = abandon_world.lock().unwrap_or_else(|e| e.into_inner());
                if matches!(w.procs.get(&pid), Some(ProcEntry::Live(cur)) if Arc::ptr_eq(cur, &abandon_proc))
                {
                    w.procs.remove(&pid);
                }
            });
            Some(ForkedTwin {
                hooks,
                caps,
                abandon: Some(abandon),
            })
        },
    )
}

struct PreparedExec {
    source: ExecImageSource,
    args_blob: Vec<u8>,
    new_argv: Vec<String>,
    new_heap: Option<(u64, u64)>,
}

fn staged_to_exec_source(staged: Staged, proc_: &mut Proc) -> Result<PreparedExec, Staged> {
    let source = match staged {
        Staged::Image(ExecCmd::Granted(h)) => ExecImageSource::GrantedHandle(h),
        Staged::Image(ExecCmd::Staged) => {
            let Some(bytes) = proc_.pending_exec_image.take() else {
                return Err(Staged::Image(ExecCmd::Staged));
            };
            ExecImageSource::EncodedBytes(bytes)
        }
        Staged::Compiled(eng) => ExecImageSource::Compiled(eng),
        Staged::IrModule(m, _) => ExecImageSource::Module(m),
        other @ Staged::Host(_, _) => return Err(other),
    };
    let (args_blob, new_argv) = proc_.pending_exec.take().unwrap_or_default();
    let new_heap = proc_.pending_exec_heap.take();
    proc_.recharge_tables();
    Ok(PreparedExec {
        source,
        args_blob,
        new_argv,
        new_heap,
    })
}

impl CapHandler for PosixCapHandler {
    fn call(
        &self,
        domain: DomainId,
        ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn KernelGuestMem>,
    ) -> CapOutcome {
        match self.call_ex(domain, ctx, handle, type_id, op, args, mem) {
            CapResult::Ready0 => CapOutcome::Ready(Vec::new()),
            CapResult::Ready1(v) => CapOutcome::Ready(vec![v]),
            CapResult::Ready2(a, b) => CapOutcome::Ready(vec![a, b]),
            CapResult::Kernel(o) => o,
            CapResult::CloseHandleAndReturn { result, .. } => CapOutcome::Ready(vec![result]),
            CapResult::ReplaceImage(_)
            | CapResult::CloneDomain(_)
            | CapResult::SpawnProcess(_)
            | CapResult::MintSharedRegion { .. }
            | CapResult::MintHostCap(_)
            | CapResult::FusedFutexWait(_) => CapOutcome::Ready(vec![crate::ENOSYS]),
        }
    }

    fn call_ex(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn KernelGuestMem>,
    ) -> CapResult {
        if !temen_ir::is_non_builtin_iface(type_id) {
            return CapResult::Kernel(CapOutcome::Trap(KernelTrap::CapFault));
        }

        let mut mem_ref = mem;
        let mem_dyn: Option<&mut dyn PosixMem> = mem_ref.as_mut().map(|m| m as &mut dyn PosixMem);

        let (result, wakes) = {
            let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
            let mut p = self.proc_.lock().unwrap_or_else(|e| e.into_inner());
            p.waiting_waitpid = None;
            let mut st = Ctx {
                w: &mut w,
                p: &mut p,
                wake_after: Vec::new(),
            };

            let out = match op {
                OP_FORK => {
                    if st.w.procs.len() >= PID_MAX {
                        CapResult::Kernel(CapOutcome::Ready(vec![EAGAIN]))
                    } else {
                        CapResult::CloneDomain(Box::new(CloneDomainPlan {
                            fork_factory: make_rt_fork_factory(
                                Arc::clone(&self.world),
                                Arc::clone(&self.proc_),
                                self.fallback.clone(),
                            ),
                            child_pid: None,
                        }))
                    }
                }
                OP_EXECVE => match mem_dyn {
                    None => CapResult::Kernel(CapOutcome::Trap(KernelTrap::MemoryFault)),
                    Some(m) => {
                        let path_ptr = *args.first().unwrap_or(&0) as u64;
                        let argv_ptr = *args.get(1).unwrap_or(&0) as u64;
                        let envp_ptr = *args.get(2).unwrap_or(&0) as u64;
                        match read_guest_path(m, path_ptr) {
                            Err(e) => CapResult::Kernel(CapOutcome::Ready(vec![e])),
                            Ok(path) => match st.stage_exec(&path, argv_ptr, envp_ptr, m) {
                                Err(e) => CapResult::Kernel(CapOutcome::Ready(vec![e])),
                                Ok(Staged::Host(run, argv)) => {
                                    let code = run(&argv, &mut ProcessFiles(&mut st));
                                    CapResult::Kernel(CapOutcome::Trap(KernelTrap::Exit(code)))
                                }
                                Ok(staged) => match staged_to_exec_source(staged, st.p) {
                                    Ok(PreparedExec {
                                        source,
                                        args_blob,
                                        new_argv,
                                        new_heap,
                                    }) => {
                                        let proc_for_commit = Arc::clone(&self.proc_);
                                        let proc_for_rb = Arc::clone(&self.proc_);
                                        let keeps = proc_exec_keeps(st.p);
                                        CapResult::ReplaceImage(Box::new(ReplaceImagePlan {
                                            source,
                                            args_blob: Some(args_blob),
                                            keep_handles: Some(keeps),
                                            named_grants: None,
                                            on_commit: Box::new(move |remap| {
                                                apply_exec_commit(
                                                    &proc_for_commit,
                                                    Some(new_argv),
                                                    new_heap,
                                                    remap,
                                                );
                                            }),
                                            on_rollback: Some(Box::new(move || {
                                                let mut p = proc_for_rb
                                                    .lock()
                                                    .unwrap_or_else(|e| e.into_inner());
                                                p.pending_exec = None;
                                                p.pending_exec_image = None;
                                                p.pending_exec_heap = None;
                                                p.recharge_tables();
                                            })),
                                        }))
                                    }
                                    Err(_) => CapResult::Kernel(CapOutcome::Ready(vec![EINVAL])),
                                },
                            },
                        }
                    }
                },
                OP_PSPAWN => match mem_dyn {
                    None => CapResult::Kernel(CapOutcome::Trap(KernelTrap::MemoryFault)),
                    Some(m) => self.handle_rt_pspawn(&mut st, args, m),
                },
                OP_READ
                    if st.w.terminal.as_ref().is_some_and(|t| t.rt_mode)
                        && matches!(st.fd(*args.first().unwrap_or(&-1)), Some(FdEntry::Stdin)) =>
                {
                    self.handle_rt_terminal_read(&mut st, args, mem_dyn)
                }
                OP_WAITPID | OP_WAIT | OP_WAIT4 => {
                    st.p.rt_term_read_authorized = false;
                    let (pid_filter, opts, res) = match op {
                        OP_WAIT => (
                            -1i64,
                            0i64,
                            st.waitpid(&[-1, *args.first().unwrap_or(&0), 0], mem_dyn),
                        ),
                        OP_WAIT4 => (
                            *args.first().unwrap_or(&-1),
                            *args.get(2).unwrap_or(&0),
                            st.wait4(args, mem_dyn),
                        ),
                        _ => (
                            *args.first().unwrap_or(&-1),
                            *args.get(2).unwrap_or(&0),
                            st.waitpid(args, mem_dyn),
                        ),
                    };
                    match res {
                        Ok(val)
                            if val == ECHILD
                                && (opts & WNOHANG) == 0
                                && has_matching_live_child(
                                    st.w, st.p.pid, st.p.pgid, pid_filter,
                                ) =>
                        {
                            st.p.waiting_waitpid = Some((pid_filter, opts));
                            CapResult::Kernel(CapOutcome::Park {
                                key: WaitKey::Object(st.p.chld_waitable),
                                deadline: None,
                                interruptible: true,
                            })
                        }
                        Ok(val) => CapResult::ready1(val),
                        Err(t) => CapResult::Kernel(CapOutcome::Trap(t)),
                    }
                }
                OP_DUP2 => {
                    st.p.rt_term_read_authorized = false;
                    let (val, closed_pipe) = st.dup2_with_displaced(args);
                    match closed_pipe {
                        Some(handle) => CapResult::CloseHandleAndReturn {
                            handle,
                            result: val,
                        },
                        None => CapResult::ready1(val),
                    }
                }
                _ => {
                    st.p.rt_term_read_authorized = false;
                    match st.dispatch_common(op, args, mem_dyn) {
                        Ok(v) => CapResult::ready1(v),
                        Err(t) => CapResult::Kernel(CapOutcome::Trap(t)),
                    }
                }
            };

            let wakes = std::mem::take(&mut st.wake_after);
            (out, wakes)
        };

        // `temen-runtime` holds no engine locks across `CapHandler::call_ex` and `DomainControl`
        // never acquires `World`/`Proc`, so deferred signal/pause/kill actions run inline in
        // exact program order (zero detached-thread race, #1259).
        for wk in wakes {
            wk();
        }
        result
    }

    fn still_waiting(&self, key: WaitKey) -> bool {
        let w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        let p = self.proc_.lock().unwrap_or_else(|e| e.into_inner());
        if key == WaitKey::Object(p.chld_waitable) {
            let Some((pid_filter, opts)) = p.waiting_waitpid else {
                return false;
            };
            if has_matching_waitpid_event(&w, p.pid, p.pgid, pid_filter, opts) {
                return false;
            }
            return has_matching_live_child(&w, p.pid, p.pgid, pid_filter);
        }
        if let Some(ref term) = w.terminal {
            if term.rt_mode && key == WaitKey::Object(term.rt_waitable) {
                if p.stopped_sig.is_some() {
                    return true;
                }
                let empty = term
                    .input_backing
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_empty();
                return empty && term.input_writers.load(Ordering::SeqCst) > 0;
            }
        }
        // Foreign waitable (e.g. `StdPowerbox::stdin_waitable` or `DeclaredCapHub`): do not
        // veto `CapRouter::still_waiting`.
        true
    }

    fn on_exec_commit(&self, remap_pairs: &[(i32, i32)]) {
        let new_heap = self
            .proc_
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending_exec_heap
            .take();
        apply_exec_commit(&self.proc_, None, new_heap, remap_pairs);
    }

    fn import_parks(
        &self,
        _handle: i32,
        _type_id: u32,
        name: &str,
    ) -> Option<temen_runtime::OpParks> {
        crate::classify_import_parks(&self.world, &self.proc_, name)
    }

    fn cap_op_parks(&self, type_id: u32, op: u32) -> Option<temen_runtime::OpParks> {
        (type_id == cap_id::GUEST_IMPL_BASE)
            .then(|| crate::classify_op_parks(&self.world, &self.proc_, op))
    }

    fn handler_parks(&self, _handle: i32, _type_id: u32) -> temen_runtime::OpParks {
        temen_runtime::OpParks::Otherwise
    }

    fn host_procs_park(&self) -> temen_runtime::OpParks {
        temen_runtime::OpParks::Otherwise
    }

    fn bind_pool(&self, pool: CapPool) -> Result<(), i64> {
        Posix::bind_parts(&self.world, &self.proc_, &pool);
        Ok(())
    }
}

impl PosixCapHandler {
    fn handle_rt_terminal_read(
        &self,
        st: &mut Ctx<'_>,
        args: &[i64],
        mem: Option<&mut dyn PosixMem>,
    ) -> CapResult {
        let Some(mem) = mem else {
            st.p.rt_term_read_authorized = false;
            return CapResult::Kernel(CapOutcome::Trap(KernelTrap::MemoryFault));
        };
        let buf = *args.get(1).unwrap_or(&0) as u64;
        let len = (*args.get(2).unwrap_or(&0)).max(0) as usize;
        if !st.p.rt_term_read_authorized {
            st.tty_background_check(SIGTTIN);
        }
        let term = st.w.terminal.as_ref().expect("checked rt_mode");
        let waitable = term.rt_waitable;
        if st.p.stopped_sig.is_some() {
            // Stopped by SIGTTIN (or already stopped): park on `waitable` so `WaitIndex`
            // immediately observes `paused_domains` (`RegisteredPark::Paused`) and parks at the
            // pause gate without consuming any terminal bytes.
            return CapResult::Kernel(CapOutcome::Park {
                key: WaitKey::Object(waitable),
                deadline: None,
                interruptible: true,
            });
        }
        let mut backing = term.input_backing.lock().unwrap_or_else(|e| e.into_inner());
        if !backing.is_empty() {
            let n = len.min(backing.len());
            let mut chunk = Vec::with_capacity(n);
            for _ in 0..n {
                if let Some(b) = backing.pop_front() {
                    chunk.push(b);
                }
            }
            drop(backing);
            st.p.rt_term_read_authorized = false;
            if mem.write_bytes(buf, &chunk).is_none() {
                return CapResult::Kernel(CapOutcome::Trap(KernelTrap::MemoryFault));
            }
            return CapResult::Kernel(CapOutcome::Ready(vec![chunk.len() as i64]));
        }
        drop(backing);
        if term.input_writers.load(Ordering::SeqCst) == 0 {
            // One-shot `^D` EOF (#1926): restore writer count so subsequent prompt reads block.
            term.input_writers.store(1, Ordering::SeqCst);
            st.p.rt_term_read_authorized = false;
            return CapResult::Kernel(CapOutcome::Ready(vec![0]));
        }
        st.p.rt_term_read_authorized = true;
        CapResult::Kernel(CapOutcome::Park {
            key: WaitKey::Object(waitable),
            deadline: None,
            interruptible: true,
        })
    }

    fn handle_rt_pspawn(
        &self,
        st: &mut Ctx<'_>,
        args: &[i64],
        mem: &mut dyn PosixMem,
    ) -> CapResult {
        if st.w.procs.len() >= PID_MAX {
            return CapResult::Kernel(CapOutcome::Ready(vec![EAGAIN]));
        }
        let at = *args.first().unwrap_or(&0) as u64;
        let Some(&[path_ptr, argv_ptr, envp_ptr, acts_ptr, nacts]) =
            read_guest_words(mem, at, 5).as_deref()
        else {
            return CapResult::Kernel(CapOutcome::Ready(vec![EFAULT]));
        };
        if nacts > PSPAWN_MAX_ACTIONS {
            return CapResult::Kernel(CapOutcome::Ready(vec![EINVAL]));
        }
        let Some(acts) = read_guest_words(mem, acts_ptr, nacts * 4) else {
            return CapResult::Kernel(CapOutcome::Ready(vec![EFAULT]));
        };
        let path = match read_guest_path(mem, path_ptr) {
            Ok(p) => p,
            Err(e) => return CapResult::Kernel(CapOutcome::Ready(vec![e])),
        };
        let Some(mut child) = st.p.fork() else {
            return CapResult::Kernel(CapOutcome::Ready(vec![EAGAIN]));
        };
        let mut cx = Ctx {
            w: &mut *st.w,
            p: &mut child,
            wake_after: Vec::new(),
        };
        for a in acts.chunks_exact(4) {
            let (fd, arg) = (a[1] as i64, a[2] as i64);
            match a[0] {
                PSPAWN_CLOSE => {
                    cx.close(&[fd]);
                }
                PSPAWN_DUP2 => {
                    let r = cx.dup2(&[fd, arg]);
                    if r < 0 {
                        return CapResult::Kernel(CapOutcome::Ready(vec![r]));
                    }
                }
                PSPAWN_CHDIR => match read_guest_path(mem, a[3]) {
                    Ok(dir) => {
                        let cwd = cx.join_cwd(&dir);
                        if !cx.p.chdir(cwd) {
                            return CapResult::Kernel(CapOutcome::Ready(vec![ENOMEM]));
                        }
                    }
                    Err(e) => return CapResult::Kernel(CapOutcome::Ready(vec![e])),
                },
                _ => return CapResult::Kernel(CapOutcome::Ready(vec![EINVAL])),
            }
        }
        let staged = match cx.stage_exec(&path, argv_ptr, envp_ptr, mem) {
            Ok(s) => s,
            Err(e) => return CapResult::Kernel(CapOutcome::Ready(vec![e])),
        };
        if let Staged::Host(run, argv) = staged {
            let status = run(&argv, &mut ProcessFiles(&mut cx));
            let pgid = child.pgid;
            let pid = st.w.mint_pid();
            if st
                .w
                .register_proc(
                    pid,
                    ProcEntry::Zombie {
                        status: (status & 0xff) << 8,
                        pgid,
                        ppid: st.p.pid,
                    },
                )
                .is_err()
            {
                return CapResult::Kernel(CapOutcome::Ready(vec![EAGAIN]));
            }
            if let Some(f) = st.p.deliver_signal(SIGCHLD) {
                st.wake_after.push(f);
            }
            return CapResult::Kernel(CapOutcome::Ready(vec![i64::from(pid)]));
        }

        let Ok(PreparedExec {
            source,
            args_blob,
            new_argv,
            new_heap,
        }) = staged_to_exec_source(staged, &mut child)
        else {
            return CapResult::Kernel(CapOutcome::Ready(vec![EINVAL]));
        };

        let keeps = proc_exec_keeps(&child);
        let staged_child = Arc::new(Mutex::new(Some(child)));
        let minted_slot: Arc<Mutex<Option<Arc<Mutex<Proc>>>>> = Arc::new(Mutex::new(None));
        let world_for_factory = Arc::clone(&self.world);
        let minted_for_factory = Arc::clone(&minted_slot);
        let fallback_for_factory = self.fallback.clone();
        let fork_factory: TwinFactory = Box::new(
            move |pid: i32, dom: DomainId, ctl: DomainControl, _waits: Arc<WaitIndex>| {
                let mut child = staged_child
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()?;
                child.pid = pid;
                child.core_task = true;
                child.rt_ctl = Some(ctl);
                let child_arc = Arc::new(Mutex::new(child));
                {
                    let mut w = world_for_factory.lock().unwrap_or_else(|e| e.into_inner());
                    w.register_proc(pid, ProcEntry::Live(Arc::clone(&child_arc)))
                        .ok()?;
                }
                *minted_for_factory.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(Arc::clone(&child_arc));
                let hooks = PosixHooks::for_domain(
                    Arc::clone(&world_for_factory),
                    Arc::clone(&child_arc),
                    pid,
                    dom,
                );
                let posix_caps = PosixCapHandler::with_fallback(
                    Arc::clone(&world_for_factory),
                    Arc::clone(&child_arc),
                    fallback_for_factory.clone(),
                );
                let caps = wrap_with_fallback(posix_caps, fallback_for_factory.clone());
                let abandon_world = Arc::clone(&world_for_factory);
                let abandon_proc = Arc::clone(&child_arc);
                let abandon: Box<dyn FnOnce() + Send> = Box::new(move || {
                    let mut w = abandon_world.lock().unwrap_or_else(|e| e.into_inner());
                    if matches!(w.procs.get(&pid), Some(ProcEntry::Live(cur)) if Arc::ptr_eq(cur, &abandon_proc))
                    {
                        w.procs.remove(&pid);
                    }
                });
                Some(ForkedTwin {
                    hooks,
                    caps,
                    abandon: Some(abandon),
                })
            },
        );
        let minted_for_commit = Arc::clone(&minted_slot);
        CapResult::SpawnProcess(Box::new(SpawnProcessPlan {
            fork_factory,
            image: ReplaceImagePlan {
                source,
                args_blob: Some(args_blob),
                keep_handles: Some(keeps),
                named_grants: None,
                on_commit: Box::new(move |remap| {
                    if let Some(child_proc) = minted_for_commit
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take()
                    {
                        apply_exec_commit(&child_proc, Some(new_argv), new_heap, remap);
                    }
                }),
                on_rollback: None,
            },
            child_pid: None,
        }))
    }
}

/// Core pipe handles still reachable by `p` (via open `CorePipe` fds or controlling terminal
/// input), passed as `ReplaceImagePlan::keep_handles` so pipe ends closed before `execve` /
/// `pspawn` are not leaked into the new image.
fn proc_exec_keeps(p: &Proc) -> Vec<i32> {
    let fds = p.fds.iter().flatten().filter_map(|e| match e {
        FdEntry::CorePipe(t) => Some(t.get()),
        _ => None,
    });
    fds.chain(p.term_in.as_ref().map(|t| t.get())).collect()
}

impl Posix {
    /// Construct a fresh [`Posix`] personality ready to wire onto `temen-runtime` via
    /// [`Posix::configure_run`] (zero `temen-interp::Host` or `SignalSource` required).
    pub fn new_runtime(heap_base: u64, heap_end: u64, stdin: Vec<u8>) -> Posix {
        new_posix(heap_base, heap_end, stdin)
    }

    /// Enable the interactive controlling terminal directly on `temen-runtime` (`WaitIndex`-backed
    /// blocking `read(0)`, line discipline, `^C`/`^Z`/`^D`, and `#1171` stopped-reader withholding).
    pub fn enable_terminal_runtime(&self) {
        let (lflag, cc) = Terminal::default_termios();
        let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        w.terminal = Some(Terminal {
            lflag,
            cc,
            vmin: 1,
            vtime: 0,
            rows: 24,
            cols: 80,
            input_handle: 0,
            input_backing: Arc::new(Mutex::new(VecDeque::new())),
            input_writers: Arc::new(AtomicUsize::new(1)),
            input_pipe: 0,
            canon_buf: Vec::new(),
            rt_mode: true,
            rt_waitable: alloc_posix_waitable(),
        });
    }

    /// Register a pre-compiled `temen-runtime` [`Engine`] at `path` as an executable for
    /// `execve` and `pspawn` (also visible to `stat` with mode `0o755`).
    pub fn register_runtime_executable(&self, path: &str, engine: Engine) {
        let win_log2 = engine.memory_size_log2().unwrap_or(0);
        let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        let file = rooted(path);
        w.register_executable(&file, Command::Compiled { engine, win_log2 });
    }

    /// Register an IR [`temen_ir::Module`] at `path` as an executable for `temen-runtime` `execve`
    /// and `pspawn`, compiled on demand into the run's `CodeCache` matching the caller's backend
    /// flavor.
    pub fn register_executable_module(&self, path: &str, module: Arc<temen_ir::Module>) {
        let win_log2 = module.memory.map_or(0, |m| m.size_log2);
        let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        let file = rooted(path);
        w.register_executable(
            &file,
            Command::IrModule {
                module,
                win_log2,
                host_handle: None,
            },
        );
    }

    /// Build the root process's 4-hook [`PosixHooks`] for `temen-runtime`.
    pub fn runtime_hooks(&self) -> Arc<PosixHooks> {
        PosixHooks::new(Arc::clone(&self.world), Arc::clone(&self.root), 1)
    }

    /// Build the root process's [`PosixCapHandler`] for `temen-runtime`.
    pub fn runtime_cap_handler(&self) -> Arc<PosixCapHandler> {
        PosixCapHandler::new(Arc::clone(&self.world), Arc::clone(&self.root))
    }

    /// Configure `cfg` to run a guest under this POSIX personality on `temen-runtime`:
    /// installs [`PosixHooks`], [`PosixCapHandler`], the `"posix"` [`GrantKind::HostVtable`]
    /// capability (binding `__px_*` imports automatically across root, `execve`, and `pspawn`),
    /// the root domain's [`DomainControl`] wiring, and `external_wake` when a terminal is active.
    pub fn configure_run(&self, cfg: &mut RunConfig) {
        let root_hooks = self.runtime_hooks();
        cfg.hooks = Arc::clone(&root_hooks) as Arc<dyn LifecycleHooks>;
        let prev_caps = Arc::clone(&cfg.caps);
        let posix_caps = PosixCapHandler::with_fallback(
            Arc::clone(&self.world),
            Arc::clone(&self.root),
            Some(Arc::clone(&prev_caps)),
        );
        cfg.caps = wrap_with_fallback(posix_caps, Some(prev_caps));
        let vtable = Arc::new(px_vtable());
        cfg.initial_grants.push(InitialGrant {
            name: "posix".to_string(),
            kind: GrantKind::HostVtable {
                type_id: cap_id::GUEST_IMPL_BASE,
                inner_handle: 0,
                vtable,
            },
        });
        // Grant every registered `Command::IrModule` so guest-side `execve` (`__px_exec_resolve` +
        // `__vm_exec_module`, `demos/posix_libc/exec.c`) gets real `temen-runtime` `Module`
        // handles that survive `fork` and `exec_module` (#801).
        {
            let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
            let mut idx = 0usize;
            for (_, cmd) in &mut w.commands {
                if let Command::IrModule {
                    module,
                    host_handle,
                    ..
                } = cmd
                {
                    if let Ok(eng) = temen_runtime::compile_bytecode(module) {
                        let slot = cfg.initial_grants.len() as u32;
                        cfg.initial_grants.push(InitialGrant {
                            name: format!("__px_exec_mod_{idx}"),
                            kind: GrantKind::Module(eng),
                        });
                        *host_handle = Some(temen_ir::handles::pack(slot, 1));
                        idx += 1;
                    }
                }
            }
        }
        let root = Arc::clone(&self.root);
        let prev_cb = cfg.on_domain_created.take();
        cfg.on_domain_created = Some(Arc::new(move |dom_id, ctl| {
            root_hooks.owner_domain.store(dom_id.0, Ordering::Release);
            {
                let mut p = root.lock().unwrap_or_else(|e| e.into_inner());
                p.core_task = true;
                p.rt_ctl = Some(ctl.clone());
                if p.stopped_sig.is_some() {
                    ctl.set_paused(true);
                }
                p.arm_signals();
            }
            if let Some(ref prev) = prev_cb {
                prev(dom_id, ctl);
            }
        }));
        if self
            .world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .terminal
            .is_some()
        {
            cfg.external_wake = true;
        }
    }

    /// Return the root process's [`DomainControl`] once attached to a `temen-runtime` run
    /// (useful for external host control / tests).
    pub fn root_domain_control(&self) -> Option<DomainControl> {
        self.root
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .rt_ctl
            .clone()
    }
}

struct NetCapHandler {
    world: Arc<Mutex<World>>,
    root: Arc<Mutex<Proc>>,
}

impl CapHandler for NetCapHandler {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn KernelGuestMem>,
    ) -> CapOutcome {
        let mut mem_ref = mem;
        let mem_arg: Option<&mut dyn PosixMem> = mem_ref.as_mut().map(|m| m as &mut dyn PosixMem);
        match crate::net_dispatch(&self.world, &self.root, op, args, mem_arg) {
            Ok(r) => CapOutcome::Ready(vec![r]),
            Err(t) => CapOutcome::Trap(t),
        }
    }

    fn bind_pool(&self, pool: CapPool) -> Result<(), i64> {
        Posix::bind_parts(&self.world, &self.root, &pool);
        Ok(())
    }
}

/// Native `temen-runtime` [`CapHandler`] for the `net` capability over an existing [`Posix`]
/// personality (POSIX.md §5a).
pub fn net_cap_handler(posix: &Posix) -> Arc<dyn CapHandler> {
    Arc::new(NetCapHandler {
        world: Arc::clone(&posix.world),
        root: Arc::clone(&posix.root),
    })
}
