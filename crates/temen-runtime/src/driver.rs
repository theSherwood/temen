//! Unified `DomainWorld` + Cooperative & Parallel `Carrier` drivers (`#3187` / `#3196`).
//!
//! One state machine (`DomainWorld` over `temen-kernel`'s `Domain`, `WaitIndex`, and `BudgetTree`)
//! drives BOTH [`crate::RunMode::Cooperative`] and [`crate::RunMode::Parallel`] Carriers with
//! identical semantics for threads, futexes, migratable guest fibers (`FIBER_PARKED` = 3),
//! Carrier-owned fuel metering (Decision 30), and domain-wide termination (Invariant 6).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use crate::mem::BytecodeMem;
use crate::powerbox::{
    dispatch_cap_call, materialize_grant, CapEntry, CoopSpawn, PendingAnimatedCall,
    PendingLiveCall, Powerbox, Runtime, WaitCheck,
};
use crate::{CapHandler, Engine, RunConfig, RunMode};
use temen_bytecode::{step as bc_step, Code, ExecState, MemView, StepConfig};
use temen_kernel::wait::RegisteredPark;
use temen_kernel::{
    BudgetId, BudgetTree, CapOutcome, CarrierId, ContextExit, ContextId, ContextKind, Domain,
    DomainControl, FiberResumeClaim, FuelCell, GuestMem, LaneGuard, LifecycleHooks, MemSpaceId,
    ParkDecision, PollAction, PollFlags, ServeQueue, Step, Trap, TypeId, WaitIndex, WaitKey,
    WaitSlot, WaitableId, WaiterSpec, WakeReason, YieldReason, ERRNO_EBADF, FIBER_PARKED,
    FIBER_RETURNED, FIBER_SUSPENDED, WAIT_NOT_EQUAL, WAIT_OK, WAIT_TIMED_OUT,
};

/// Result of running a domain entry to completion.
pub struct RunOutput {
    pub exit: ContextExit,
    pub fuel_used: u64,
    pub memory: Option<Arc<dyn GuestMem>>,
}

/// Generational 32-bit thread handle packing (`[gen:16][slot:16]`, generation >= 1).
#[inline]
const fn pack_thread_handle(slot: u16, gen: u16) -> i32 {
    (((gen as u32) << 16) | (slot as u32)) as i32
}

#[inline]
const fn unpack_thread_handle(handle: i32) -> (u16, u16) {
    let raw = handle as u32;
    ((raw & 0xFFFF) as u16, (raw >> 16) as u16)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) type Deadline = Instant;
#[cfg(target_arch = "wasm32")]
pub(crate) type Deadline = u64;

pub(crate) struct FiberRecord {
    pub(crate) handle: i64,
    pub(crate) exec: Option<ExecState>,
    #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
    pub(crate) kfiber: Option<temen_jit::kernel_engine::KernelFiber>,
    pub(crate) started: bool,
    pub(crate) parked: Option<FiberParkInfo>,
}

pub(crate) struct FiberParkInfo {
    pub(crate) key: WaitKey,
    pub(crate) slot: Arc<WaitSlot>,
    pub(crate) deadline: Option<Deadline>,
    pub(crate) ctx: ContextId,
    pub(crate) reexec_on_wake: bool,
}

struct ThreadRecord {
    gen: u16,
    waitable: WaitableId,
    exit: Option<ContextExit>,
    joined: bool,
}

pub(crate) struct ThreadTable {
    slots: Vec<ThreadRecord>,
    issued_gen: Vec<u16>,
    next_gen: u16,
}

impl ThreadTable {
    fn new() -> ThreadTable {
        ThreadTable {
            slots: Vec::new(),
            issued_gen: Vec::new(),
            next_gen: 1,
        }
    }

    pub(crate) fn alloc(&mut self, waitable: WaitableId) -> (i32, u16) {
        let gen = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let slot = self.slots.len() as u16;
        self.slots.push(ThreadRecord {
            gen,
            waitable,
            exit: None,
            joined: false,
        });
        self.issued_gen.push(gen);
        (pack_thread_handle(slot, gen), slot)
    }
}

pub(crate) enum ThreadJoinLookup {
    Finished(ContextExit),
    Running(WaitableId),
    Spent,
    Fault,
}

/// Live runtime state of one domain (shared across all Carriers executing contexts in it).
pub struct DomainWorld {
    pub runtime: Arc<Runtime>,
    pub domain: Arc<Domain>,
    pub waits: Arc<WaitIndex>,
    pub budgets: Arc<BudgetTree>,
    pub ctl: DomainControl,
    pub serve: Arc<ServeQueue>,
    pub(crate) engine: Engine,
    pub(crate) bytecode_mem: Option<Arc<BytecodeMem>>,
    #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
    pub(crate) kernel_mem: Option<Arc<temen_jit::kernel_engine::KernelMemory>>,
    has_guest_mem: bool,
    pub(crate) mem_space: MemSpaceId,
    pub(crate) caps: Arc<dyn CapHandler>,
    pub(crate) powerbox: Mutex<Powerbox>,
    pub(crate) pending_live_calls: Mutex<HashMap<ContextId, PendingLiveCall>>,
    pub(crate) pending_animated: Mutex<HashMap<ContextId, PendingAnimatedCall>>,
    join_waitable: Mutex<Option<WaitableId>>,
    initial_mem_bytes: u64,
    cleaned: AtomicBool,
    pub(crate) fuel_chunk: u64,
    pub(crate) quantum: u32,
    pub(crate) reserved_size_log2: Option<u8>,
    pub(crate) metered: bool,
    pub(crate) next_carrier: AtomicU32,
    pub(crate) fibers: Mutex<HashMap<ContextId, FiberRecord>>,
    pub(crate) threads: Mutex<ThreadTable>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) os_threads: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl DomainWorld {
    /// Instantiate a fresh root [`DomainWorld`] for `engine` under `cfg`.
    pub fn new(engine: Engine, cfg: RunConfig) -> Result<Arc<DomainWorld>, Trap> {
        let runtime = Runtime::new(cfg.limits, cfg.mode);
        let mut grants = Vec::with_capacity(cfg.initial_grants.len());
        for g in &cfg.initial_grants {
            let entry = materialize_grant(&runtime, BudgetId::ROOT, g, &cfg)?;
            grants.push((g.name.clone(), entry));
        }
        Self::new_in_runtime(
            runtime,
            engine,
            BudgetId::ROOT,
            None,
            cfg.fuel_chunk,
            cfg.quantum,
            cfg.reserved_size_log2,
            cfg.hooks,
            cfg.caps,
            grants,
        )
    }

    /// Instantiate a [`DomainWorld`] inside an existing multi-domain [`Runtime`] (used for root,
    /// §14 children, animated providers, and pure offers).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_in_runtime(
        runtime: Arc<Runtime>,
        engine: Engine,
        budget: BudgetId,
        size_override: Option<u8>,
        fuel_chunk: u64,
        quantum: u32,
        reserved_size_log2: Option<u8>,
        hooks: Arc<dyn LifecycleHooks>,
        caps: Arc<dyn CapHandler>,
        grants: Vec<(String, CapEntry)>,
    ) -> Result<Arc<DomainWorld>, Trap> {
        let metered = runtime
            .budgets
            .remaining(budget)
            .is_some_and(|l| l.fuel != u64::MAX);

        // Build & validate powerbox imports BEFORE allocating memory/tasks so unbound required
        // imports fail cleanly without leaking budget charges.
        let mut powerbox = Powerbox::new(engine.imports().len());
        for (name, entry) in grants {
            powerbox
                .insert(entry, Some(&name))
                .map_err(|_| Trap::CapFault)?;
        }
        if powerbox.bind_imports(&engine).is_err() {
            return Err(Trap::CapFault);
        }

        let mut bytecode_mem = None;
        #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
        let mut kernel_mem = None;
        let mut has_guest_mem = false;
        let mut initial_mem_bytes = 0u64;

        match &engine {
            Engine::Bytecode(code) => {
                if let Some(size_log2) = size_override.or(code.memory_size_log2) {
                    let bytes = 1u64
                        .checked_shl(u32::from(size_log2))
                        .ok_or(Trap::MemoryFault)?;
                    if !runtime.budgets.charge_mem(budget, bytes) {
                        return Err(Trap::MemoryFault);
                    }
                    initial_mem_bytes = bytes;
                    let res_log2 = reserved_size_log2.unwrap_or(size_log2).max(size_log2);
                    match BytecodeMem::new(size_log2, res_log2, &code.initial_data) {
                        Ok(m) => {
                            bytecode_mem = Some(m);
                            has_guest_mem = true;
                        }
                        Err(t) => {
                            runtime.budgets.refund_mem(budget, bytes);
                            return Err(t);
                        }
                    }
                }
            }
            #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
            Engine::Cranelift(compiled) => {
                if let Some(size_log2) = size_override.or(compiled.memory_size_log2) {
                    let bytes = 1u64
                        .checked_shl(u32::from(size_log2))
                        .ok_or(Trap::MemoryFault)?;
                    if !runtime.budgets.charge_mem(budget, bytes) {
                        return Err(Trap::MemoryFault);
                    }
                    initial_mem_bytes = bytes;
                    let res_log2 = reserved_size_log2.unwrap_or(size_log2).max(size_log2);
                    let Some(kmem) = temen_jit::kernel_engine::KernelMemory::try_new_growable(
                        size_log2,
                        res_log2,
                        &compiled.initial_data,
                    ) else {
                        runtime.budgets.refund_mem(budget, bytes);
                        return Err(Trap::MemoryFault);
                    };
                    kernel_mem = Some(kmem);
                    has_guest_mem = true;
                } else {
                    kernel_mem = Some(temen_jit::kernel_engine::KernelMemory::empty());
                }
            }
        }

        if !runtime.budgets.charge_tasks(budget, 1) {
            runtime.budgets.refund_mem(budget, initial_mem_bytes);
            return Err(Trap::ThreadFault);
        }

        let domain_id = runtime.alloc_domain_id();
        let domain = Domain::new(domain_id, budget, hooks);
        runtime.register_domain(&domain);
        let waits = Arc::clone(&runtime.waits);
        let budgets = Arc::clone(&runtime.budgets);
        let ctl = DomainControl::new(Arc::clone(&domain), Arc::clone(&waits));
        let serve = ServeQueue::new(runtime.alloc_waitable());
        let mem_space = runtime.alloc_mem_space();

        Ok(Arc::new(DomainWorld {
            runtime,
            domain,
            waits,
            budgets,
            ctl,
            serve,
            engine,
            bytecode_mem,
            #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
            kernel_mem,
            has_guest_mem,
            mem_space,
            caps,
            powerbox: Mutex::new(powerbox),
            pending_live_calls: Mutex::new(HashMap::new()),
            pending_animated: Mutex::new(HashMap::new()),
            join_waitable: Mutex::new(None),
            initial_mem_bytes,
            cleaned: AtomicBool::new(false),
            fuel_chunk: fuel_chunk.max(1),
            quantum: quantum.max(1),
            reserved_size_log2,
            metered,
            next_carrier: AtomicU32::new(1),
            fibers: Mutex::new(HashMap::new()),
            threads: Mutex::new(ThreadTable::new()),
            #[cfg(not(target_arch = "wasm32"))]
            os_threads: Mutex::new(Vec::new()),
        }))
    }

    pub(crate) fn set_join_waitable(&self, w: WaitableId) {
        *self.join_waitable.lock().unwrap_or_else(|e| e.into_inner()) = Some(w);
    }

    /// Domain-wide teardown (Invariant 6): record terminal exit, revoke domain waiters, close the
    /// live-callee `ServeQueue` (`-EPIPE`), notify any parent `join`, kill non-detached children,
    /// and refund this domain's initial memory & root task charges once.
    pub(crate) fn finish_domain(&self, exit: ContextExit) {
        self.ctl.end(exit);
        self.serve.close(&self.waits);
        self.runtime
            .unregister_wait_check(WaitKey::Object(self.serve.inbox_waitable()));
        if let Some(jw) = *self.join_waitable.lock().unwrap_or_else(|e| e.into_inner()) {
            self.runtime.unregister_wait_check(WaitKey::Object(jw));
            self.waits
                .notify_all(WaitKey::Object(jw), WakeReason::Ready);
        }
        let owned: Vec<Arc<DomainWorld>> = {
            let mut pb = self.powerbox.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut pb.owned_children)
        };
        for child in owned {
            child.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
        }
        if !self.cleaned.swap(true, Ordering::AcqRel) {
            self.runtime.unregister_domain(self.domain.id);
            self.budgets
                .refund_mem(self.domain.budget, self.initial_mem_bytes);
            self.budgets.refund_tasks(self.domain.budget, 1);
        }
    }

    /// Unified `still_waiting` check for `WaitIndex::register_object`: checks runtime-owned
    /// waitables (`ChildExit`, `ServeInbox`, `ServeReply`, `FutexEq`) before falling back to
    /// embedder `CapHandler::still_waiting`.
    pub(crate) fn still_waiting(&self, key: WaitKey) -> bool {
        self.runtime
            .still_waiting(key)
            .unwrap_or_else(|| self.caps.still_waiting(key))
    }

    #[inline]
    pub(crate) fn code(&self) -> &Arc<Code> {
        match self.engine {
            Engine::Bytecode(ref code) => code,
            #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
            Engine::Cranelift(_) => unreachable!("code() called on Engine::Cranelift"),
        }
    }

    /// Borrow the domain's safe [`GuestMem`] handle uniformly across `Engine::Bytecode` and
    /// `Engine::Cranelift` (`None` for memoryless modules).
    #[inline]
    pub fn guest_mem(&self) -> Option<&dyn GuestMem> {
        if !self.has_guest_mem {
            return None;
        }
        if let Some(ref bmem) = self.bytecode_mem {
            return Some(bmem.as_ref());
        }
        #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
        if let Some(ref kmem) = self.kernel_mem {
            return Some(kmem.as_ref());
        }
        None
    }

    /// Clone an owned `Arc<dyn GuestMem>` handle for the domain's memory (`None` if memoryless).
    pub fn guest_mem_arc(&self) -> Option<Arc<dyn GuestMem>> {
        if !self.has_guest_mem {
            return None;
        }
        if let Some(ref bmem) = self.bytecode_mem {
            return Some(Arc::clone(bmem) as Arc<dyn GuestMem>);
        }
        #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
        if let Some(ref kmem) = self.kernel_mem {
            return Some(Arc::clone(kmem) as Arc<dyn GuestMem>);
        }
        None
    }

    pub(crate) fn alloc_waitable(&self) -> WaitableId {
        self.runtime.alloc_waitable()
    }

    pub(crate) fn draw_fuel(&self, cell: &mut FuelCell) -> bool {
        if !self.metered {
            return true;
        }
        let got = self.budgets.draw_fuel(self.domain.budget, self.fuel_chunk);
        if got == 0 {
            return false;
        }
        cell.remaining = cell.remaining.saturating_add(got);
        true
    }

    pub(crate) fn refund_fuel(&self, cell: &mut FuelCell) {
        if self.metered {
            let left = cell.take_remaining();
            self.budgets.refund_fuel(self.domain.budget, left);
        }
    }

    pub(crate) fn make_fuel_cell(&self) -> FuelCell {
        if self.metered {
            let got = self.budgets.draw_fuel(self.domain.budget, self.fuel_chunk);
            FuelCell::metered(got)
        } else {
            FuelCell::unlimited()
        }
    }

    pub(crate) fn check_futex_eq(&self, addr: u64, expected: i64, width64: bool) -> bool {
        if !self.domain.poll_flags().is_empty() {
            return false;
        }
        if let Some(ref bmem) = self.bytecode_mem {
            let Some(got) = bmem.atomic_load(addr, width64) else {
                return false;
            };
            return if width64 {
                got == expected as u64
            } else {
                (got as u32) == (expected as u32)
            };
        }
        #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
        if let Some(ref kmem) = self.kernel_mem {
            let Some(got) = kmem.atomic_load(addr, width64) else {
                return false;
            };
            return if width64 {
                got == expected as u64
            } else {
                (got as u32) == (expected as u32)
            };
        }
        false
    }

    pub(crate) fn lookup_thread_join(&self, handle: i32) -> ThreadJoinLookup {
        let (slot, gen) = unpack_thread_handle(handle);
        if gen == 0 {
            return ThreadJoinLookup::Fault;
        }
        let mut tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&issued) = tbl.issued_gen.get(slot as usize) else {
            return ThreadJoinLookup::Fault;
        };
        if gen > issued {
            return ThreadJoinLookup::Fault;
        }
        let rec = &mut tbl.slots[slot as usize];
        if rec.gen != gen || rec.joined {
            return ThreadJoinLookup::Spent;
        }
        if let Some(ref exit) = rec.exit {
            rec.joined = true;
            ThreadJoinLookup::Finished(exit.clone())
        } else {
            ThreadJoinLookup::Running(rec.waitable)
        }
    }

    pub(crate) fn finish_thread(&self, slot: u16, exit: ContextExit) {
        let waitable = {
            let mut tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
            let rec = &mut tbl.slots[slot as usize];
            rec.exit = Some(exit.clone());
            rec.waitable
        };
        self.budgets.refund_tasks(self.domain.budget, 1);
        if exit.is_domain_terminal() {
            self.ctl.end(exit);
        } else {
            self.waits
                .notify_all(WaitKey::Object(waitable), WakeReason::Ready);
        }
    }

    pub(crate) fn expire_fiber_if_timed_out(&self, handle: i64) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let info = {
                let fibers = self.fibers.lock().unwrap_or_else(|e| e.into_inner());
                let (slot, _) = temen_kernel::unpack_fiber_handle(handle);
                let _ = slot;
                // Check all parked fibers whose deadline elapsed.
                let now = Instant::now();
                let mut expired = Vec::new();
                for rec in fibers.values() {
                    if let Some(ref p) = rec.parked {
                        if p.deadline.is_some_and(|dl| now >= dl) {
                            expired.push((p.key, p.ctx));
                        }
                    }
                }
                expired
            };
            for (key, ctx) in info {
                self.waits.cancel(key, ctx, WakeReason::Timeout);
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = handle;
    }

    pub(crate) fn fiber_park_slot(
        &self,
        handle: i64,
    ) -> Option<(WaitKey, Arc<WaitSlot>, Option<Deadline>, ContextId)> {
        let target = temen_kernel::unpack_fiber_handle(handle);
        let fibers = self.fibers.lock().unwrap_or_else(|e| e.into_inner());
        for rec in fibers.values() {
            if temen_kernel::unpack_fiber_handle(rec.handle) == target {
                if let Some(ref p) = rec.parked {
                    return Some((p.key, Arc::clone(&p.slot), p.deadline, p.ctx));
                }
            }
        }
        None
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn join_all_os_threads(&self) {
        let handles: Vec<_> = {
            let mut g = self.os_threads.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        };
        for h in handles {
            let _ = h.join();
        }
    }
}

/// Active nested fiber frame pushed onto a Carrier when `cont.resume` runs a `GuestFiber` inline.
struct ActiveFiber {
    handle: i64,
    ctx: ContextId,
    resumer_ctx: ContextId,
    resumer_kind: ContextKind,
    resumer_exec: ExecState,
    block: bool,
}

/// Action returned by [`step_carrier_once`] to tell either the Cooperative or Parallel loop
/// whether the context finished, yielded, or needs to block on a [`WaitSlot`].
enum CarrierPause {
    Finished(ContextExit),
    Yielded,
    BlockOn {
        key: WaitKey,
        slot: Arc<WaitSlot>,
        deadline: Option<Deadline>,
        kind: ParkKind,
    },
    SpawnCoop {
        ctx: ContextId,
        slot: u16,
        exec: ExecState,
        tls: i64,
    },
}

#[derive(Clone, Copy)]
enum ParkKind {
    Futex,
    Reexec,
}

/// Per-Carrier execution bundle (owned exclusively by one Cooperative task or one Parallel OS
/// thread).
struct CarrierTask {
    ctx: ContextId,
    kind: ContextKind,
    exec: ExecState,
    fiber_stack: Vec<ActiveFiber>,
    tls: i64,
    thread_slot: Option<u16>,
}

impl CarrierTask {
    fn new_root(exec: ExecState) -> CarrierTask {
        CarrierTask {
            ctx: ContextId(0),
            kind: ContextKind::Root,
            exec,
            fiber_stack: Vec::new(),
            tls: 0,
            thread_slot: None,
        }
    }

    fn new_thread(ctx: ContextId, slot: u16, exec: ExecState, tls: i64) -> CarrierTask {
        CarrierTask {
            ctx,
            kind: ContextKind::Thread,
            exec,
            fiber_stack: Vec::new(),
            tls,
            thread_slot: Some(slot),
        }
    }
}

pub(crate) fn wake_to_futex_status(reason: WakeReason) -> Result<i32, Trap> {
    match reason {
        WakeReason::Ready => Ok(WAIT_OK),
        WakeReason::Timeout => Ok(WAIT_TIMED_OUT),
        WakeReason::Interrupted => Ok(WAIT_OK),
        WakeReason::Revoked | WakeReason::Freeze | WakeReason::Paused => Err(Trap::OutOfFuel),
    }
}

/// Advance `task` on `carrier_id` using ONE shared state-transition loop for both Cooperative and
/// Parallel modes.
fn step_carrier_once(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    task: &mut CarrierTask,
    fuel: &mut FuelCell,
    parallel: bool,
) -> CarrierPause {
    let code = world.code();
    let cfg = StepConfig {
        quantum: if parallel { u32::MAX } else { world.quantum },
        max_call_depth: temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
    };

    loop {
        let s = if let Some(ref bmem) = world.bytecode_mem {
            bmem.with_mem_view(|mem| {
                bc_step(
                    code,
                    &mut task.exec,
                    mem,
                    fuel,
                    world.domain.poll_word(),
                    &mut task.tls,
                    cfg,
                )
            })
        } else {
            bc_step(
                code,
                &mut task.exec,
                &MemView::NONE,
                fuel,
                world.domain.poll_word(),
                &mut task.tls,
                cfg,
            )
        };

        match s {
            Step::Finished(exit) => {
                if let Some(active) = task.fiber_stack.pop() {
                    // A running GuestFiber finished!
                    if exit.is_domain_terminal() {
                        world.ctl.end(exit.clone());
                        return CarrierPause::Finished(exit);
                    }
                    let ret_val = match exit {
                        ContextExit::Returned(ref v) => v.first().copied().unwrap_or(0),
                        _ => 0,
                    };
                    world.domain.finish_fiber(active.handle);
                    world
                        .fibers
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&active.ctx);
                    task.ctx = active.resumer_ctx;
                    task.kind = active.resumer_kind;
                    task.exec = active.resumer_exec;
                    task.exec.deliver_fiber_resume(FIBER_RETURNED, ret_val);
                    continue;
                }
                return CarrierPause::Finished(exit);
            }

            Step::Yield(YieldReason::Quantum) => {
                return CarrierPause::Yielded;
            }

            Step::Yield(YieldReason::FuelRefill) => {
                if world.draw_fuel(fuel) {
                    continue;
                }
                let exit = ContextExit::Trapped(Trap::OutOfFuel);
                world.ctl.end(exit.clone());
                return CarrierPause::Finished(exit);
            }

            Step::Yield(YieldReason::Poll(flags)) => match world.domain.evaluate_poll(flags) {
                PollAction::Continue => continue,
                PollAction::Terminate(trap) => {
                    return CarrierPause::Finished(ContextExit::Trapped(trap));
                }
                PollAction::Pause => {
                    return CarrierPause::Yielded;
                }
                PollAction::Freeze => {
                    return CarrierPause::Finished(ContextExit::Trapped(Trap::OutOfFuel));
                }
                PollAction::Upcall { .. } => {
                    world.domain.hooks().upcall_finished(world.domain.id);
                    continue;
                }
            },

            Step::FutexNotify { addr, count } => {
                let key = WaitKey::Futex {
                    space: world.mem_space,
                    offset: addr,
                };
                let woken = world.waits.notify(key, count, WakeReason::Ready);
                task.exec.deliver_i32(woken as i32);
            }

            Step::FutexWait {
                addr,
                expected,
                width64,
                timeout_ns,
            } => {
                let key = WaitKey::Futex {
                    space: world.mem_space,
                    offset: addr,
                };
                if timeout_ns == 0 {
                    let eq = world.check_futex_eq(addr, expected, width64);
                    task.exec
                        .deliver_i32(if eq { WAIT_TIMED_OUT } else { WAIT_NOT_EQUAL });
                    continue;
                }
                #[cfg(not(target_arch = "wasm32"))]
                let deadline = (timeout_ns > 0)
                    .then(|| Instant::now() + Duration::from_nanos(timeout_ns as u64));
                #[cfg(target_arch = "wasm32")]
                let deadline = (timeout_ns > 0).then_some(timeout_ns as u64);

                let spec = WaiterSpec {
                    domain: world.domain.id,
                    ctx: task.ctx,
                    kind: task.kind,
                    interruptible: true,
                };
                match world
                    .waits
                    .register_futex(key, spec, || world.check_futex_eq(addr, expected, width64))
                {
                    RegisteredPark::Immediate(_) => {
                        if !world.domain.poll_flags().is_empty() {
                            continue; // poll safepoint will handle ENDED / PAUSED
                        }
                        task.exec.deliver_i32(WAIT_NOT_EQUAL);
                    }
                    RegisteredPark::Parked { slot, decision } => {
                        if decision == ParkDecision::YieldFiber {
                            // Red-team refinement #3: GuestFiber parks non-blockingly!
                            let active = task.fiber_stack.pop().expect("GuestFiber has resumer");
                            let fiber_exec = std::mem::replace(&mut task.exec, active.resumer_exec);
                            {
                                let mut fibers =
                                    world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                                if let Some(rec) = fibers.get_mut(&active.ctx) {
                                    rec.exec = Some(fiber_exec);
                                    rec.parked = Some(FiberParkInfo {
                                        key,
                                        slot: Arc::clone(&slot),
                                        deadline,
                                        ctx: active.ctx,
                                        reexec_on_wake: false,
                                    });
                                }
                            }
                            let parked = world.domain.mark_fiber_parked(active.handle, key);
                            task.ctx = active.resumer_ctx;
                            task.kind = active.resumer_kind;
                            if !parked {
                                // Concurrent wake already promoted the fiber to WakeReady!
                                task.exec.rewind_for_reexec();
                                continue;
                            }
                            if active.block {
                                task.exec.rewind_for_reexec();
                                return CarrierPause::BlockOn {
                                    key,
                                    slot,
                                    deadline,
                                    kind: ParkKind::Reexec,
                                };
                            }
                            task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                            continue;
                        }
                        return CarrierPause::BlockOn {
                            key,
                            slot,
                            deadline,
                            kind: ParkKind::Futex,
                        };
                    }
                }
            }

            Step::FiberNew { func_idx, arg0 } => {
                // Mask func_idx into the function table (§3c); signature is checked at first resume
                // (or right here if out of range / wrong type -> FiberFault on resume).
                let slot_idx = func_idx & code.fn_table_mask;
                let fiber_exec = ExecState::new_fiber_entry(code, slot_idx, arg0);
                let (ctx, handle) = world.domain.create_fiber(None);
                world
                    .fibers
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(
                        ctx,
                        FiberRecord {
                            handle,
                            exec: fiber_exec.ok(),
                            #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
                            kfiber: None,
                            started: false,
                            parked: None,
                        },
                    );
                task.exec.deliver_results(&[handle]);
            }

            Step::FiberResume { handle, val, block } => {
                world.expire_fiber_if_timed_out(handle);
                match world.domain.claim_fiber_resume(handle, carrier_id) {
                    FiberResumeClaim::Claimed { ctx, wake } => {
                        let (mut fiber_exec, started, reexec_on_wake) = {
                            let mut fibers = world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                            let Some(rec) = fibers.get_mut(&ctx) else {
                                let exit = ContextExit::Trapped(Trap::FiberFault);
                                world.ctl.end(exit.clone());
                                return CarrierPause::Finished(exit);
                            };
                            let reexec = rec.parked.take().is_some_and(|p| p.reexec_on_wake);
                            let Some(exec) = rec.exec.take() else {
                                // Invalid funcref / wrong entry signature checked at first resume.
                                let exit = ContextExit::Trapped(Trap::IndirectCallType);
                                world.ctl.end(exit.clone());
                                return CarrierPause::Finished(exit);
                            };
                            let was_started = rec.started;
                            rec.started = true;
                            (exec, was_started, reexec)
                        };
                        if !started {
                            fiber_exec.set_entry_arg1(val);
                        } else if let Some(reason) = wake {
                            if !reexec_on_wake {
                                match wake_to_futex_status(reason) {
                                    Ok(code) => fiber_exec.deliver_i32(code),
                                    Err(t) => {
                                        let exit = ContextExit::Trapped(t);
                                        world.ctl.end(exit.clone());
                                        return CarrierPause::Finished(exit);
                                    }
                                }
                            } else if matches!(reason, WakeReason::Revoked)
                                && world.domain.poll_flags().contains(PollFlags::ENDED)
                            {
                                let exit = world
                                    .domain
                                    .terminal_exit()
                                    .unwrap_or(ContextExit::Trapped(Trap::OutOfFuel));
                                return CarrierPause::Finished(exit);
                            }
                        } else {
                            fiber_exec.deliver_results(&[val]);
                        }
                        let resumer_exec = std::mem::replace(&mut task.exec, fiber_exec);
                        task.fiber_stack.push(ActiveFiber {
                            handle,
                            ctx,
                            resumer_ctx: task.ctx,
                            resumer_kind: task.kind,
                            resumer_exec,
                            block,
                        });
                        task.ctx = ctx;
                        task.kind = ContextKind::GuestFiber;
                    }
                    FiberResumeClaim::StillParked => {
                        if block {
                            if let Some((key, slot, deadline, _)) = world.fiber_park_slot(handle) {
                                task.exec.rewind_for_reexec();
                                return CarrierPause::BlockOn {
                                    key,
                                    slot,
                                    deadline,
                                    kind: ParkKind::Reexec,
                                };
                            }
                        }
                        task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                    }
                    FiberResumeClaim::Spent => {
                        task.exec.deliver_fiber_resume(ERRNO_EBADF, 0);
                    }
                    FiberResumeClaim::Fault => {
                        let exit = ContextExit::Trapped(Trap::FiberFault);
                        world.ctl.end(exit.clone());
                        return CarrierPause::Finished(exit);
                    }
                }
            }

            Step::FiberSuspend { val } => {
                let Some(active) = task.fiber_stack.pop() else {
                    // Suspending from Root or Thread traps FiberFault.
                    let exit = ContextExit::Trapped(Trap::FiberFault);
                    world.ctl.end(exit.clone());
                    return CarrierPause::Finished(exit);
                };
                let fiber_exec = std::mem::replace(&mut task.exec, active.resumer_exec);
                {
                    let mut fibers = world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(rec) = fibers.get_mut(&active.ctx) {
                        rec.exec = Some(fiber_exec);
                    }
                }
                world.domain.suspend_fiber(active.handle);
                task.ctx = active.resumer_ctx;
                task.kind = active.resumer_kind;
                task.exec.deliver_fiber_resume(FIBER_SUSPENDED, val);
            }

            Step::ThreadSpawn {
                func_idx,
                arg0,
                arg1,
            } => {
                let Some(f) = code.funcs.get(func_idx as usize) else {
                    let exit = ContextExit::Trapped(Trap::ThreadFault);
                    world.ctl.end(exit.clone());
                    return CarrierPause::Finished(exit);
                };
                if f.type_id != TypeId::fiber_entry() {
                    let exit = ContextExit::Trapped(Trap::IndirectCallType);
                    world.ctl.end(exit.clone());
                    return CarrierPause::Finished(exit);
                }
                #[cfg(not(target_arch = "wasm32"))]
                let lane_guard = if parallel {
                    match LaneGuard::acquire(&world.budgets, world.domain.budget) {
                        Some(g) => Some(g),
                        None => {
                            let exit = ContextExit::Trapped(Trap::ThreadFault);
                            world.ctl.end(exit.clone());
                            return CarrierPause::Finished(exit);
                        }
                    }
                } else {
                    None
                };
                if !world.budgets.charge_tasks(world.domain.budget, 1) {
                    let exit = ContextExit::Trapped(Trap::ThreadFault);
                    world.ctl.end(exit.clone());
                    return CarrierPause::Finished(exit);
                }
                let exec = match ExecState::new_entry(code, func_idx, &[arg0, arg1]) {
                    Ok(e) => e,
                    Err(t) => {
                        world.budgets.refund_tasks(world.domain.budget, 1);
                        let exit = ContextExit::Trapped(t);
                        world.ctl.end(exit.clone());
                        return CarrierPause::Finished(exit);
                    }
                };
                let ctx = world.domain.register_context(ContextKind::Thread, None);
                let waitable = world.alloc_waitable();
                let (handle, slot) = world
                    .threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .alloc(waitable);
                let dense_tls = world.next_carrier.fetch_add(1, Ordering::Relaxed) as i64;
                task.exec.deliver_i32(handle);

                #[cfg(not(target_arch = "wasm32"))]
                if parallel {
                    let w = Arc::clone(world);
                    let cid = CarrierId(dense_tls as u32);
                    let jh = std::thread::spawn(move || {
                        let _lane = lane_guard;
                        let child_task = CarrierTask::new_thread(ctx, slot, exec, dense_tls);
                        drive_parallel_task(&w, cid, child_task);
                    });
                    world
                        .os_threads
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(jh);
                    continue;
                }

                return CarrierPause::SpawnCoop {
                    ctx,
                    slot,
                    exec,
                    tls: dense_tls,
                };
            }

            Step::ThreadJoin { handle } => match world.lookup_thread_join(handle) {
                ThreadJoinLookup::Finished(exit) => match exit {
                    ContextExit::Returned(v) => {
                        task.exec
                            .deliver_results(&[0, v.first().copied().unwrap_or(0)]);
                    }
                    other => {
                        world.ctl.end(other.clone());
                        return CarrierPause::Finished(other);
                    }
                },
                ThreadJoinLookup::Spent => {
                    task.exec.deliver_results(&[i64::from(ERRNO_EBADF), 0]);
                }
                ThreadJoinLookup::Fault => {
                    let exit = ContextExit::Trapped(Trap::ThreadFault);
                    world.ctl.end(exit.clone());
                    return CarrierPause::Finished(exit);
                }
                ThreadJoinLookup::Running(waitable) => {
                    let key = WaitKey::Object(waitable);
                    let spec = WaiterSpec {
                        domain: world.domain.id,
                        ctx: task.ctx,
                        kind: task.kind,
                        interruptible: false,
                    };
                    let still_waiting = || {
                        if !world.domain.poll_flags().is_empty() {
                            return false;
                        }
                        let (slot, gen) = unpack_thread_handle(handle);
                        let tbl = world.threads.lock().unwrap_or_else(|e| e.into_inner());
                        tbl.slots
                            .get(slot as usize)
                            .is_some_and(|r| r.gen == gen && r.exit.is_none())
                    };
                    match world.waits.register_object(key, spec, still_waiting) {
                        RegisteredPark::Immediate(_) => {
                            task.exec.rewind_for_reexec();
                        }
                        RegisteredPark::Parked { slot, decision } => {
                            if decision == ParkDecision::YieldFiber {
                                let active =
                                    task.fiber_stack.pop().expect("GuestFiber has resumer");
                                let fiber_exec =
                                    std::mem::replace(&mut task.exec, active.resumer_exec);
                                {
                                    let mut fibers =
                                        world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                                    if let Some(rec) = fibers.get_mut(&active.ctx) {
                                        let mut fe = fiber_exec;
                                        fe.rewind_for_reexec();
                                        rec.exec = Some(fe);
                                        rec.parked = Some(FiberParkInfo {
                                            key,
                                            slot: Arc::clone(&slot),
                                            deadline: None,
                                            ctx: active.ctx,
                                            reexec_on_wake: true,
                                        });
                                    }
                                }
                                let parked = world.domain.mark_fiber_parked(active.handle, key);
                                task.ctx = active.resumer_ctx;
                                task.kind = active.resumer_kind;
                                if !parked {
                                    task.exec.rewind_for_reexec();
                                    continue;
                                }
                                task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                                continue;
                            }
                            task.exec.rewind_for_reexec();
                            return CarrierPause::BlockOn {
                                key,
                                slot,
                                deadline: None,
                                kind: ParkKind::Reexec,
                            };
                        }
                    }
                }
            },

            Step::CallCap {
                handle,
                type_id,
                op,
                args,
                nargs,
                nresults: _,
            } => {
                match dispatch_cap_call(
                    world,
                    carrier_id,
                    task.ctx,
                    task.kind,
                    handle,
                    type_id,
                    op,
                    &args[..nargs as usize],
                    fuel,
                    &mut task.tls,
                    parallel,
                ) {
                    CapOutcome::Ready(vals) => task.exec.deliver_results(&vals),
                    CapOutcome::Trap(t) => {
                        let exit = ContextExit::Trapped(t);
                        world.ctl.end(exit.clone());
                        return CarrierPause::Finished(exit);
                    }
                    CapOutcome::Park {
                        key,
                        deadline: dl_ns,
                        interruptible,
                    } => {
                        if world.domain.poll_flags().contains(PollFlags::ENDED) {
                            let exit = world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(Trap::OutOfFuel));
                            return CarrierPause::Finished(exit);
                        }
                        let spec = WaiterSpec {
                            domain: world.domain.id,
                            ctx: task.ctx,
                            kind: task.kind,
                            interruptible,
                        };
                        #[cfg(not(target_arch = "wasm32"))]
                        let deadline = dl_ns.map(|ns| Instant::now() + Duration::from_nanos(ns));
                        #[cfg(target_arch = "wasm32")]
                        let deadline = dl_ns;

                        match world.waits.register_object(key, spec, || {
                            world.domain.poll_flags().is_empty() && world.still_waiting(key)
                        }) {
                            RegisteredPark::Immediate(_) => {
                                task.exec.rewind_for_reexec();
                            }
                            RegisteredPark::Parked { slot, decision } => {
                                if decision == ParkDecision::YieldFiber {
                                    let active =
                                        task.fiber_stack.pop().expect("GuestFiber has resumer");
                                    let mut fiber_exec =
                                        std::mem::replace(&mut task.exec, active.resumer_exec);
                                    fiber_exec.rewind_for_reexec();
                                    {
                                        let mut fibers =
                                            world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                                        if let Some(rec) = fibers.get_mut(&active.ctx) {
                                            rec.exec = Some(fiber_exec);
                                            rec.parked = Some(FiberParkInfo {
                                                key,
                                                slot: Arc::clone(&slot),
                                                deadline,
                                                ctx: active.ctx,
                                                reexec_on_wake: true,
                                            });
                                        }
                                    }
                                    let parked = world.domain.mark_fiber_parked(active.handle, key);
                                    task.ctx = active.resumer_ctx;
                                    task.kind = active.resumer_kind;
                                    if !parked {
                                        task.exec.rewind_for_reexec();
                                        continue;
                                    }
                                    if active.block {
                                        task.exec.rewind_for_reexec();
                                        return CarrierPause::BlockOn {
                                            key,
                                            slot,
                                            deadline,
                                            kind: ParkKind::Reexec,
                                        };
                                    }
                                    task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                                    continue;
                                }
                                task.exec.rewind_for_reexec();
                                return CarrierPause::BlockOn {
                                    key,
                                    slot,
                                    deadline,
                                    kind: ParkKind::Reexec,
                                };
                            }
                        }
                    }
                }
            }

            Step::Park {
                key,
                deadline: dl_ns,
                interruptible,
            } => {
                let spec = WaiterSpec {
                    domain: world.domain.id,
                    ctx: task.ctx,
                    kind: task.kind,
                    interruptible,
                };
                #[cfg(not(target_arch = "wasm32"))]
                let deadline = dl_ns.map(|ns| Instant::now() + Duration::from_nanos(ns));
                #[cfg(target_arch = "wasm32")]
                let deadline = dl_ns;
                if let RegisteredPark::Parked { slot, .. } =
                    world.waits.register_object(key, spec, || true)
                {
                    return CarrierPause::BlockOn {
                        key,
                        slot,
                        deadline,
                        kind: ParkKind::Reexec,
                    };
                }
            }
        }
    }
}

/// Parallel Carrier OS-thread driver (runs `Root` on the caller's thread and each spawned `Thread`
/// on its own OS thread, sharing ONE `DomainWorld`).
#[cfg(not(target_arch = "wasm32"))]
fn drive_parallel_task(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    mut task: CarrierTask,
) -> ContextExit {
    let mut fuel = world.make_fuel_cell();
    let exit = loop {
        match step_carrier_once(world, carrier_id, &mut task, &mut fuel, true) {
            CarrierPause::Finished(exit) => break exit,
            CarrierPause::Yielded => {
                world.refund_fuel(&mut fuel);
                while world
                    .domain
                    .poll_flags()
                    .contains(temen_kernel::PollFlags::PAUSED)
                    && !world
                        .domain
                        .poll_flags()
                        .contains(temen_kernel::PollFlags::ENDED)
                {
                    std::thread::yield_now();
                }
                if world
                    .domain
                    .poll_flags()
                    .contains(temen_kernel::PollFlags::ENDED)
                {
                    let t = world
                        .domain
                        .terminal_exit()
                        .unwrap_or(ContextExit::Trapped(Trap::OutOfFuel));
                    break t;
                }
                let _ = world.draw_fuel(&mut fuel);
            }
            CarrierPause::BlockOn {
                key,
                slot,
                deadline,
                kind,
            } => {
                // Refund unburned Carrier fuel while blocked so sibling Carriers aren't starved.
                world.refund_fuel(&mut fuel);
                let reason = match deadline {
                    Some(dl) => {
                        let now = Instant::now();
                        let rem = dl.saturating_duration_since(now);
                        match slot.wait_timeout_blocking(rem) {
                            Some(r) => r,
                            None => {
                                if world.waits.cancel(key, task.ctx, WakeReason::Timeout) {
                                    WakeReason::Timeout
                                } else {
                                    slot.poll().unwrap_or(WakeReason::Timeout)
                                }
                            }
                        }
                    }
                    None => slot.wait_blocking(),
                };
                if !world.draw_fuel(&mut fuel) && world.metered {
                    let exit = ContextExit::Trapped(Trap::OutOfFuel);
                    world.ctl.end(exit.clone());
                    break exit;
                }
                match kind {
                    ParkKind::Futex => match wake_to_futex_status(reason) {
                        Ok(st) => task.exec.deliver_i32(st),
                        Err(t) => {
                            let exit = world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(t));
                            break exit;
                        }
                    },
                    ParkKind::Reexec => {
                        // Already rewound to re-execute cleanly on wake. Only treat `Revoked` as
                        // fatal when *our own* domain ended (a remote live-offer server dying wakes
                        // us with `Revoked` so re-execution observes `-EPIPE` cleanly!).
                        if matches!(reason, WakeReason::Revoked)
                            && world.domain.poll_flags().contains(PollFlags::ENDED)
                        {
                            let exit = world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(Trap::OutOfFuel));
                            break exit;
                        }
                    }
                }
            }
            CarrierPause::SpawnCoop { .. } => unreachable!("parallel carrier spawns OS threads"),
        }
    };
    world.refund_fuel(&mut fuel);
    if let Some(slot) = task.thread_slot {
        world.finish_thread(slot, exit.clone());
    }
    exit
}

/// Multi-domain cooperative single-Carrier round-robin driver (native + wasm32/wasm64 clean, with
/// `#2967` last-sleeper deadlock settle and Stage 2b child-domain + live-serve scheduling).
fn drive_cooperative(root_world: &Arc<DomainWorld>, root_exec: ExecState) -> ContextExit {
    struct CoopEntry {
        world: Arc<DomainWorld>,
        task: CarrierTask,
        fuel: FuelCell,
    }

    struct ParkedCoop {
        entry: CoopEntry,
        key: WaitKey,
        slot: Arc<WaitSlot>,
        deadline: Option<Deadline>,
        kind: ParkKind,
    }

    let root_id = root_world.domain.id;
    let runtime = Arc::clone(&root_world.runtime);
    let mut runnable: VecDeque<CoopEntry> = VecDeque::new();
    let mut parked: Vec<ParkedCoop> = Vec::new();
    runnable.push_back(CoopEntry {
        world: Arc::clone(root_world),
        task: CarrierTask::new_root(root_exec),
        fuel: root_world.make_fuel_cell(),
    });

    let carrier_id = CarrierId(0);

    let root_exit = loop {
        // 0. Drain any §14 child domains newly spawned in Cooperative mode.
        {
            let mut inbox = runtime.coop_inbox.lock().unwrap_or_else(|e| e.into_inner());
            while let Some(spawn) = inbox.pop_front() {
                let fuel = spawn.world.make_fuel_cell();
                runnable.push_back(CoopEntry {
                    world: spawn.world,
                    task: CarrierTask::new_root(spawn.exec),
                    fuel,
                });
            }
        }

        // 1. Poll any parked cooperative tasks whose WaitSlot became ready or deadline elapsed.
        let mut i = 0;
        while i < parked.len() {
            let mut ready_reason = parked[i].slot.poll();
            #[cfg(not(target_arch = "wasm32"))]
            if ready_reason.is_none() {
                if let Some(dl) = parked[i].deadline {
                    if Instant::now() >= dl {
                        let p = &parked[i];
                        if runtime
                            .waits
                            .cancel(p.key, p.entry.task.ctx, WakeReason::Timeout)
                        {
                            ready_reason = Some(WakeReason::Timeout);
                        } else {
                            ready_reason = p.slot.poll().or(Some(WakeReason::Timeout));
                        }
                    }
                }
            }
            if let Some(reason) = ready_reason {
                let mut p = parked.remove(i);
                match p.kind {
                    ParkKind::Futex => match wake_to_futex_status(reason) {
                        Ok(st) => {
                            p.entry.task.exec.deliver_i32(st);
                            runnable.push_back(p.entry);
                        }
                        Err(t) => {
                            let exit = p
                                .entry
                                .world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(t));
                            p.entry.world.refund_fuel(&mut p.entry.fuel);
                            p.entry.world.finish_domain(exit);
                            if p.entry.world.domain.id == root_id
                                && p.entry.task.kind == ContextKind::Root
                            {
                                break;
                            }
                        }
                    },
                    ParkKind::Reexec => {
                        if matches!(reason, WakeReason::Revoked)
                            && p.entry.world.domain.poll_flags().contains(PollFlags::ENDED)
                        {
                            let exit = p
                                .entry
                                .world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(Trap::OutOfFuel));
                            p.entry.world.refund_fuel(&mut p.entry.fuel);
                            p.entry.world.finish_domain(exit);
                        } else {
                            runnable.push_back(p.entry);
                        }
                    }
                }
            } else {
                i += 1;
            }
        }

        if let Some(exit) = root_world.domain.terminal_exit() {
            break exit;
        }

        // 2. If no task is runnable, either sleep until earliest deadline or settle deadlock (#2967).
        let Some(mut entry) = runnable.pop_front() else {
            if parked.is_empty() {
                break ContextExit::Trapped(Trap::ThreadFault);
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                let earliest = parked.iter().filter_map(|p| p.deadline).min();
                if let Some(dl) = earliest {
                    let now = Instant::now();
                    if dl > now {
                        std::thread::sleep((dl - now).min(Duration::from_millis(5)));
                    }
                    continue;
                }
            }
            // #2967: every live context across all domains is parked with no finite timeout ->
            // deterministic deadlock settle (`Trap::ThreadFault`).
            let exit = ContextExit::Trapped(Trap::ThreadFault);
            root_world.finish_domain(exit.clone());
            break exit;
        };

        // Drop tasks belonging to a child domain that was already killed/terminated.
        if entry.world.domain.poll_flags().contains(PollFlags::ENDED)
            && entry.world.domain.id != root_id
        {
            entry.world.refund_fuel(&mut entry.fuel);
            if let Some(slot) = entry.task.thread_slot {
                let exit = entry
                    .world
                    .domain
                    .terminal_exit()
                    .unwrap_or(ContextExit::Trapped(Trap::ThreadFault));
                entry.world.finish_thread(slot, exit);
            }
            continue;
        }

        // 3. Step the selected task for one cooperative quantum.
        match step_carrier_once(
            &entry.world,
            carrier_id,
            &mut entry.task,
            &mut entry.fuel,
            false,
        ) {
            CarrierPause::Finished(exit) => {
                if let Some(slot) = entry.task.thread_slot {
                    entry.world.refund_fuel(&mut entry.fuel);
                    entry.world.finish_thread(slot, exit);
                } else {
                    entry.world.refund_fuel(&mut entry.fuel);
                    entry.world.finish_domain(exit.clone());
                    if entry.world.domain.id == root_id {
                        break exit;
                    }
                }
            }
            CarrierPause::Yielded => {
                runnable.push_back(entry);
            }
            CarrierPause::SpawnCoop {
                ctx,
                slot,
                exec,
                tls,
            } => {
                let child_fuel = entry.world.make_fuel_cell();
                let child_world = Arc::clone(&entry.world);
                runnable.push_back(entry);
                runnable.push_back(CoopEntry {
                    world: child_world,
                    task: CarrierTask::new_thread(ctx, slot, exec, tls),
                    fuel: child_fuel,
                });
            }
            CarrierPause::BlockOn {
                key,
                slot,
                deadline,
                kind,
            } => {
                parked.push(ParkedCoop {
                    entry,
                    key,
                    slot,
                    deadline,
                    kind,
                });
            }
        }
    };

    // Refund unburned fuel on any remaining tasks and finish root domain cleanly.
    for mut e in runnable {
        e.world.refund_fuel(&mut e.fuel);
    }
    for mut p in parked {
        p.entry.world.refund_fuel(&mut p.entry.fuel);
    }
    root_world.finish_domain(root_exit.clone());
    root_exit
}

// ---- Inline function execution (PureOffer, AnimatedOffer, LiveOffer self-call, ServeHandler) ---

#[derive(Clone, Copy)]
pub(crate) enum InlineParkKind {
    Futex,
    Reexec,
}

pub(crate) enum InlineOutcome {
    Returned(Vec<i64>),
    Trapped(Trap),
    Parked {
        exec: ExecState,
        key: WaitKey,
        deadline: Option<u64>,
        interruptible: bool,
        park_kind: InlineParkKind,
    },
}

/// Run `func_idx(args)` inline on the calling Carrier against `target_world` while charging fuel
/// against `fuel_world` (caller-pays for pure/animated offers; server-pays for `ServeHandler`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_inline_func(
    target_world: &Arc<DomainWorld>,
    fuel_world: &Arc<DomainWorld>,
    func_idx: u32,
    args: &[i64],
    fuel: &mut FuelCell,
    tls: &mut i64,
    carrier_id: CarrierId,
    parallel: bool,
    single_busy: Option<&Arc<AtomicBool>>,
    ctx_kind: ContextKind,
    allow_park_handback: bool,
) -> InlineOutcome {
    match &target_world.engine {
        Engine::Bytecode(code) => {
            let exec = match ExecState::new_entry(code, func_idx, args) {
                Ok(e) => e,
                Err(t) => return InlineOutcome::Trapped(t),
            };
            resume_inline_bytecode(
                target_world,
                fuel_world,
                exec,
                fuel,
                tls,
                carrier_id,
                parallel,
                single_busy,
                ctx_kind,
                allow_park_handback,
            )
        }
        #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
        Engine::Cranelift(_) => match crate::cranelift::run_cranelift_inline(
            target_world,
            fuel_world,
            func_idx,
            args,
            fuel,
            tls,
            single_busy,
            ctx_kind,
        ) {
            Ok(vals) => InlineOutcome::Returned(vals),
            Err(t) => InlineOutcome::Trapped(t),
        },
    }
}

/// Execute (or resume after `OfferParked`) a Bytecode `ExecState` inline on the calling Carrier.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resume_inline_bytecode(
    target_world: &Arc<DomainWorld>,
    fuel_world: &Arc<DomainWorld>,
    mut exec: ExecState,
    fuel: &mut FuelCell,
    tls: &mut i64,
    carrier_id: CarrierId,
    parallel: bool,
    single_busy: Option<&Arc<AtomicBool>>,
    ctx_kind: ContextKind,
    allow_park_handback: bool,
) -> InlineOutcome {
    let code = target_world.code();
    let cfg = StepConfig {
        quantum: u32::MAX,
        max_call_depth: temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
    };
    let inline_ctx = ContextId(0);

    loop {
        let s = if let Some(ref bmem) = target_world.bytecode_mem {
            bmem.with_mem_view(|mem| {
                bc_step(
                    code,
                    &mut exec,
                    mem,
                    fuel,
                    target_world.domain.poll_word(),
                    tls,
                    cfg,
                )
            })
        } else {
            bc_step(
                code,
                &mut exec,
                &MemView::NONE,
                fuel,
                target_world.domain.poll_word(),
                tls,
                cfg,
            )
        };

        match s {
            Step::Finished(ContextExit::Returned(vals)) => return InlineOutcome::Returned(vals),
            Step::Finished(ContextExit::Trapped(t)) => return InlineOutcome::Trapped(t),
            Step::Finished(ContextExit::Exited(code)) => {
                return InlineOutcome::Trapped(Trap::Exit(code));
            }
            Step::Yield(YieldReason::Quantum) => continue,
            Step::Yield(YieldReason::FuelRefill) => {
                if !fuel_world.draw_fuel(fuel) {
                    return InlineOutcome::Trapped(Trap::OutOfFuel);
                }
            }
            Step::Yield(YieldReason::Poll(flags)) => {
                match target_world.domain.evaluate_poll(flags) {
                    PollAction::Continue => continue,
                    PollAction::Terminate(t) => return InlineOutcome::Trapped(t),
                    PollAction::Pause | PollAction::Freeze => {
                        return InlineOutcome::Trapped(Trap::OutOfFuel);
                    }
                    PollAction::Upcall { .. } => {
                        target_world
                            .domain
                            .hooks()
                            .upcall_finished(target_world.domain.id);
                    }
                }
            }
            Step::FutexNotify { addr, count } => {
                let key = WaitKey::Futex {
                    space: target_world.mem_space,
                    offset: addr,
                };
                let woken = target_world.waits.notify(key, count, WakeReason::Ready);
                exec.deliver_i32(woken as i32);
            }
            Step::FutexWait {
                addr,
                expected,
                width64,
                timeout_ns,
            } => {
                let key = WaitKey::Futex {
                    space: target_world.mem_space,
                    offset: addr,
                };
                if timeout_ns == 0 {
                    let eq = target_world.check_futex_eq(addr, expected, width64);
                    exec.deliver_i32(if eq { WAIT_TIMED_OUT } else { WAIT_NOT_EQUAL });
                    continue;
                }
                if allow_park_handback {
                    // Mid-run `OfferParked` handback: register `FutexEq` check so the caller's
                    // outer `WaitIndex::register_object` checks Dekker-safely without lost wakes!
                    if !target_world.check_futex_eq(addr, expected, width64) {
                        exec.deliver_i32(WAIT_NOT_EQUAL);
                        continue;
                    }
                    target_world.runtime.register_wait_check(
                        key,
                        WaitCheck::FutexEq {
                            world: Arc::clone(target_world),
                            addr,
                            expected,
                            width64,
                        },
                    );
                    let deadline = (timeout_ns > 0).then_some(timeout_ns as u64);
                    return InlineOutcome::Parked {
                        exec,
                        key,
                        deadline,
                        interruptible: true,
                        park_kind: InlineParkKind::Futex,
                    };
                }
                let spec = WaiterSpec {
                    domain: target_world.domain.id,
                    ctx: inline_ctx,
                    kind: ContextKind::Root,
                    interruptible: true,
                };
                match target_world.waits.register_futex(key, spec, || {
                    target_world.check_futex_eq(addr, expected, width64)
                }) {
                    RegisteredPark::Immediate(_) => {
                        exec.deliver_i32(WAIT_NOT_EQUAL);
                    }
                    RegisteredPark::Parked { slot, .. } => {
                        fuel_world.refund_fuel(fuel);
                        if let Some(busy) = single_busy {
                            busy.store(false, Ordering::Release);
                        }
                        #[cfg(not(target_arch = "wasm32"))]
                        let reason = if timeout_ns > 0 {
                            match slot
                                .wait_timeout_blocking(Duration::from_nanos(timeout_ns as u64))
                            {
                                Some(r) => r,
                                None => {
                                    if target_world.waits.cancel(
                                        key,
                                        inline_ctx,
                                        WakeReason::Timeout,
                                    ) {
                                        WakeReason::Timeout
                                    } else {
                                        slot.poll().unwrap_or(WakeReason::Timeout)
                                    }
                                }
                            }
                        } else {
                            slot.wait_blocking()
                        };
                        #[cfg(target_arch = "wasm32")]
                        let reason = slot.wait_blocking();

                        if let Some(busy) = single_busy {
                            while busy
                                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                                .is_err()
                            {
                                #[cfg(not(target_arch = "wasm32"))]
                                std::thread::yield_now();
                            }
                        }
                        if !fuel_world.draw_fuel(fuel) && fuel_world.metered {
                            return InlineOutcome::Trapped(Trap::OutOfFuel);
                        }
                        match wake_to_futex_status(reason) {
                            Ok(st) => exec.deliver_i32(st),
                            Err(t) => return InlineOutcome::Trapped(t),
                        }
                    }
                }
            }
            Step::CallCap {
                handle,
                type_id,
                op,
                args,
                nargs,
                ..
            } => {
                match dispatch_cap_call(
                    target_world,
                    carrier_id,
                    inline_ctx,
                    ctx_kind,
                    handle,
                    type_id,
                    op,
                    &args[..nargs as usize],
                    fuel,
                    tls,
                    parallel,
                ) {
                    CapOutcome::Ready(vals) => exec.deliver_results(&vals),
                    CapOutcome::Trap(t) => return InlineOutcome::Trapped(t),
                    CapOutcome::Park {
                        key,
                        deadline,
                        interruptible,
                    } => {
                        if allow_park_handback {
                            exec.rewind_for_reexec();
                            return InlineOutcome::Parked {
                                exec,
                                key,
                                deadline,
                                interruptible,
                                park_kind: InlineParkKind::Reexec,
                            };
                        }
                        let spec = WaiterSpec {
                            domain: target_world.domain.id,
                            ctx: inline_ctx,
                            kind: ContextKind::Root,
                            interruptible,
                        };
                        match target_world.waits.register_object(key, spec, || {
                            target_world.domain.poll_flags().is_empty()
                                && target_world.still_waiting(key)
                        }) {
                            RegisteredPark::Immediate(_) => {
                                exec.rewind_for_reexec();
                            }
                            RegisteredPark::Parked { slot, .. } => {
                                fuel_world.refund_fuel(fuel);
                                if let Some(busy) = single_busy {
                                    busy.store(false, Ordering::Release);
                                }
                                let _ = slot.wait_blocking();
                                if let Some(busy) = single_busy {
                                    while busy
                                        .compare_exchange(
                                            false,
                                            true,
                                            Ordering::AcqRel,
                                            Ordering::Acquire,
                                        )
                                        .is_err()
                                    {
                                        #[cfg(not(target_arch = "wasm32"))]
                                        std::thread::yield_now();
                                    }
                                }
                                if !fuel_world.draw_fuel(fuel) && fuel_world.metered {
                                    return InlineOutcome::Trapped(Trap::OutOfFuel);
                                }
                                exec.rewind_for_reexec();
                            }
                        }
                    }
                }
            }
            Step::FiberNew { .. }
            | Step::FiberResume { .. }
            | Step::FiberSuspend { .. }
            | Step::ThreadSpawn { .. }
            | Step::ThreadJoin { .. }
            | Step::Park { .. } => {
                return InlineOutcome::Trapped(Trap::FiberFault);
            }
        }
    }
}

/// Launch a newly instantiated §14 child domain (in Cooperative mode via `runtime.coop_inbox`, or
/// in Parallel / Cranelift mode on its own OS thread holding its D66 [`LaneGuard`]).
pub(crate) fn spawn_child_domain(
    parent: &Arc<DomainWorld>,
    child: Arc<DomainWorld>,
    lane_guard: Option<LaneGuard>,
) {
    let entry_func = child.engine.child_entry_func();
    match &child.engine {
        Engine::Bytecode(code) => {
            let child_exec = match ExecState::new_entry(code, entry_func, &[]) {
                Ok(e) => e,
                Err(t) => {
                    child.finish_domain(ContextExit::Trapped(t));
                    return;
                }
            };
            match parent.runtime.mode {
                RunMode::Cooperative => {
                    let _ = lane_guard;
                    parent
                        .runtime
                        .coop_inbox
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push_back(CoopSpawn {
                            world: child,
                            exec: child_exec,
                        });
                }
                #[cfg(not(target_arch = "wasm32"))]
                RunMode::Parallel => {
                    let jh = std::thread::spawn(move || {
                        let _lane = lane_guard;
                        let exit = drive_parallel_task(
                            &child,
                            CarrierId(0),
                            CarrierTask::new_root(child_exec),
                        );
                        child.finish_domain(exit);
                        child.join_all_os_threads();
                    });
                    parent
                        .os_threads
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(jh);
                }
            }
        }
        #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
        Engine::Cranelift(_) => {
            let jh = std::thread::spawn(move || {
                let _lane = lane_guard;
                let _ = crate::cranelift::run_cranelift_entry(&child, entry_func, &[]);
            });
            parent
                .os_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(jh);
        }
    }
}

/// Top-level entry point called by [`crate::run`].
pub fn run_entry(engine: Engine, entry_func: u32, args: &[i64], cfg: RunConfig) -> RunOutput {
    let mode = cfg.mode;
    let world = match DomainWorld::new(engine, cfg) {
        Ok(w) => w,
        Err(t) => {
            return RunOutput {
                exit: ContextExit::Trapped(t),
                fuel_used: 0,
                memory: None,
            };
        }
    };

    // Reserve the root Carrier's D66 execution lane for the duration of the run.
    let _root_lane = match LaneGuard::acquire(&world.budgets, world.domain.budget) {
        Some(g) => g,
        None => {
            world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
            return RunOutput {
                exit: ContextExit::Trapped(Trap::ThreadFault),
                fuel_used: 0,
                memory: world.guest_mem_arc(),
            };
        }
    };

    let exit = match &world.engine {
        Engine::Bytecode(_) => {
            let root_exec = match ExecState::new_entry(world.code(), entry_func, args) {
                Ok(e) => e,
                Err(t) => {
                    world.finish_domain(ContextExit::Trapped(t));
                    return RunOutput {
                        exit: ContextExit::Trapped(t),
                        fuel_used: 0,
                        memory: world.guest_mem_arc(),
                    };
                }
            };
            match mode {
                RunMode::Cooperative => drive_cooperative(&world, root_exec),
                #[cfg(not(target_arch = "wasm32"))]
                RunMode::Parallel => {
                    let root_exit =
                        drive_parallel_task(&world, CarrierId(0), CarrierTask::new_root(root_exec));
                    // Invariant 6: root completion ends the domain, closes its ServeQueue, kills
                    // non-detached children, and joins all spawned OS threads before returning.
                    world.finish_domain(root_exit.clone());
                    world.join_all_os_threads();
                    world.domain.terminal_exit().unwrap_or(root_exit)
                }
            }
        }
        #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
        Engine::Cranelift(_) => crate::cranelift::run_cranelift_entry(&world, entry_func, args),
    };

    let fuel_used = world
        .budgets
        .snapshot()
        .first()
        .map(|s| s.used_fuel)
        .unwrap_or(0);

    RunOutput {
        exit,
        fuel_used,
        memory: world.guest_mem_arc(),
    }
}
