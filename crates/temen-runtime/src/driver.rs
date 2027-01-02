//! Unified `DomainWorld` + Cooperative & Parallel `Carrier` drivers (`#3187` / `#3196`).
//!
//! One state machine (`DomainWorld` over `temen-kernel`'s `Domain`, `WaitIndex`, and `BudgetTree`)
//! drives BOTH [`crate::RunMode::Cooperative`] and [`crate::RunMode::Parallel`] Carriers with
//! identical semantics for threads, futexes, migratable guest fibers (`FIBER_PARKED` = 3),
//! Carrier-owned fuel metering (Decision 30), and domain-wide termination (Invariant 6).

use std::collections::{HashMap, HashSet, VecDeque};
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use std::sync::atomic::AtomicI64;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
#[cfg(not(target_family = "wasm"))]
use std::time::{Duration, Instant};

use crate::jit::{DomainJitState, JitGrantConfig, RuntimeJitTable};
use crate::mem::BytecodeMem;
use crate::powerbox::{
    dispatch_cap_call, execute_fork_bytecode, execute_replace_image, execute_spawn_process,
    materialize_grant, CapEntry, CapKind, CoopSpawn, DispatchOutcome, PassiveServeState,
    PendingLiveCall, PendingPassiveCall, Powerbox, Runtime, SlowDispatchOutcome, WaitCheck,
};
use crate::{CapHandler, CapResult, Engine, RunConfig, RunMode};
use temen_bytecode::{
    step_one_with_table as bc_step_one_with_table, step_with_table as bc_step_with_table,
    BytecodeFnTable, Code, ExecState, MemView, StepConfig,
};
use temen_kernel::wait::RegisteredPark;
use temen_kernel::{
    BudgetId, BudgetRef, BudgetTree, CapOutcome, CarrierId, ContextExit, ContextId, ContextKind,
    Domain, DomainControl, EpochLock, FiberResumeClaim, FuelCell, GuestMem, LaneGuard,
    LifecycleHooks, MemSpaceId, ParkDecision, PollAction, PollFlags, ServeQueue, Step, Trap,
    TypeId, WaitIndex, WaitKey, WaitSlot, WaitableId, WaiterSpec, WakeReason, YieldReason,
    ERRNO_EBADF, FIBER_PARKED, FIBER_RETURNED, FIBER_SUSPENDED, WAIT_NOT_EQUAL, WAIT_OK,
    WAIT_TIMED_OUT,
};

/// One symbolized source frame captured at a guest trap (`-g` debug info, §5 W3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrapFrameLoc {
    pub func: u32,
    pub func_name: Option<String>,
    pub file: String,
    pub line: u32,
    pub col: u32,
}

/// Durable slot summary captured from a domain's live `Powerbox` for legacy `Host` reconstruction
/// (`#3235`).
pub enum PowerboxSlotKind {
    Instantiator,
    AddressSpace {
        base: u64,
        size: u64,
    },
    Budget {
        rt_id: u32,
        parent_rt_id: Option<u32>,
        mem: u64,
        fuel: u64,
        tasks: u64,
        lanes: u32,
        used_mem: u64,
    },
    Stream {
        role: u8,
    },
    Exit,
    Clock,
    FreezeAuthority,
    Module {
        digest: [u8; 32],
    },
    PipeEnd {
        pipe_group: u64,
        is_write: bool,
    },
    JitTable {
        table_idx: u32,
    },
    JitCode {
        table_idx: u32,
        unit_idx: u32,
    },
    SharedRegion(Arc<crate::region::RuntimeSharedRegion>),
    RegionPost {
        region: Arc<crate::region::RuntimeSharedRegion>,
        off: u32,
        badge: u64,
    },
}

/// Final root-domain powerbox slot state (generations, live slots, minted `SharedRegion` /
/// `RegionPost` / `JitCode` handles, and budget usage), exposed on [`RunOutput`] so embedders
/// can synchronize legacy handle tables after a run (`#2360`, `#2025`, `#1971`).
#[derive(Default)]
pub struct PowerboxSummary {
    /// Generation counter per slot up to the last slot ever issued (`#2360`).
    pub slot_generations: Vec<u32>,
    /// Currently live slot indices.
    pub live_slots: Vec<u32>,
    /// Live `SharedRegion` handles: `(slot, generation, region)`.
    pub shared_regions: Vec<(u32, u32, Arc<crate::region::RuntimeSharedRegion>)>,
    /// Live `RegionPost` handles: `(slot, generation, region, off, badge)`.
    pub region_posts: Vec<(u32, u32, Arc<crate::region::RuntimeSharedRegion>, u32, u64)>,
    /// Live §22 `JitCode` handles: `(slot, generation, table_idx, unit_idx)`.
    pub jit_codes: Vec<(u32, u32, u32, u32)>,
    /// Live `Budget` handles' current `(slot, used_mem, used_tasks)` in `BudgetTree`.
    pub budget_usage: Vec<(u32, u64, u64)>,
    /// Full live durable slot breakdown: `(slot, generation, kind)`.
    pub slots: Vec<(u32, u32, PowerboxSlotKind)>,
    /// Optional domain end-notification post (`#1936`).
    pub end_post: Option<(Arc<crate::region::RuntimeSharedRegion>, u32, u64)>,
}

/// Result of running a domain entry to completion (or freezing into a durable snapshot).
pub struct RunOutput {
    pub exit: ContextExit,
    pub fuel_used: u64,
    pub memory: Option<Arc<dyn GuestMem>>,
    /// Canonical `temen-snapshot` `FORMAT_VERSION = 61` bytes when the domain froze (`#3203`).
    pub snapshot: Option<Vec<u8>>,
    /// Symbolized guest source backtrace (innermost frame first) when the domain trapped and
    /// carried `-g` debug info (§5 W3). Empty on normal return/exit or without `-g`.
    pub trap_backtrace: Vec<TrapFrameLoc>,
    /// Guest fiber handle (`Some(handle)`) when the domain trapped inside a resumed guest fiber,
    /// or `None` when the trap originated in the root / a thread outside any fiber (`#3161`).
    pub trap_fiber: Option<i64>,
    /// Window-relative faulting guest address when the run (or a detached child) trapped with
    /// `Trap::MemoryFault`.
    pub fault_addr: Option<u64>,
    /// Human-readable refusal notes recorded during the run (e.g. a detached child rejected for an
    /// unsatisfied manifest import).
    pub notes: Vec<String>,
    /// `(pid, trap)` records for forked twins that ended in a non-`Exit` trap.
    pub twin_traps: Vec<(i32, Trap)>,
    /// Total vCPUs that ran in this domain (root plus every `thread.spawn` carrier).
    pub vcpus_spawned: u64,
    /// Declared result types of the active entry function when the domain finished (updated on
    /// committed `execve` so embedders reconstruct typed `Value`s from the final image).
    pub result_types: Vec<temen_ir::ValType>,
    /// Final §22 guest-JIT unit tables and installed slots for the root domain (empty when no
    /// `GrantKind::Jit` capability was granted).
    pub jit_tables: Box<[temen_snapshot::runtime::JitTableSnap]>,
    /// Final root-domain powerbox slot generations, live slots, and `SharedRegion`/`RegionPost`s.
    pub powerbox: Box<PowerboxSummary>,
    /// Opt-in domain-tree and telemetry report when `RunConfig::observe_domains == true` (`#3407`).
    pub domain_tree: Option<Box<crate::observe::DomainTreeReport>>,
}

/// Monotonic deadline used for timed futex/cap/fiber parks on both native and `wasm32`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum Deadline {
    #[cfg(not(target_family = "wasm"))]
    Instant(Instant),
    ClockNs(u64),
}

/// RAII budget charge for a live guest fiber's stack (`temen_ir::FIBER_STACK`, `#2112`).
/// Refunds `Budget.mem` automatically when the fiber completes or is cleared at domain end.
pub(crate) struct FiberMemCharge {
    budgets: Arc<BudgetTree>,
    budget: BudgetId,
    bytes: u64,
}

impl FiberMemCharge {
    pub(crate) fn charge(budgets: &Arc<BudgetTree>, budget: BudgetId) -> Option<Self> {
        let bytes = temen_ir::FIBER_STACK;
        if !budgets.charge_mem(budget, bytes) {
            return None;
        }
        Some(Self {
            budgets: Arc::clone(budgets),
            budget,
            bytes,
        })
    }

    pub(crate) fn from_existing(budgets: Arc<BudgetTree>, budget: BudgetId) -> Self {
        Self {
            budgets,
            budget,
            bytes: temen_ir::FIBER_STACK,
        }
    }
}

impl Drop for FiberMemCharge {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.budgets.refund_mem(self.budget, self.bytes);
        }
    }
}

pub(crate) struct FiberRecord {
    pub(crate) handle: i64,
    pub(crate) func_idx: u32,
    pub(crate) arg0: i64,
    pub(crate) exec: Option<ExecState>,
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) kfiber: Option<temen_jit::kernel_engine::KernelFiber>,
    pub(crate) started: bool,
    pub(crate) parked: Option<FiberParkInfo>,
    pub(crate) mem_charge: Option<FiberMemCharge>,
    /// #1538 — whether the fiber's last `suspend` value was already consumed by its resumer.
    pub(crate) consumed: bool,
}

impl FiberRecord {
    pub(crate) fn clone_for_bytecode_debug(&self) -> FiberRecord {
        FiberRecord {
            handle: self.handle,
            func_idx: self.func_idx,
            arg0: self.arg0,
            exec: self.exec.clone(),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            kfiber: None,
            started: self.started,
            parked: self.parked.clone(),
            mem_charge: None,
            consumed: self.consumed,
        }
    }
}

#[derive(Clone)]
pub(crate) struct FiberParkInfo {
    pub(crate) key: WaitKey,
    pub(crate) slot: Arc<WaitSlot>,
    pub(crate) deadline: Option<Deadline>,
    pub(crate) ctx: ContextId,
    pub(crate) reexec_on_wake: bool,
}

const FIBER_RECORD_CHUNK: usize = 64;
const FIBER_RECORD_CHUNKS: usize = 1024; // 65,536 fibers max (matches MAX_FIBER_SLOTS)

#[repr(align(64))]
pub(crate) struct FiberRecordSlot(Mutex<Option<(ContextId, FiberRecord)>>);

/// Cache-line-isolated per-slot [`FiberRecord`] slab (`#3126`).
///
/// Replaces the domain-wide `Mutex<FastIdMap<ContextId, FiberRecord>>` so concurrent vCPUs
/// resuming distinct fibers contend on zero shared locks or cache lines.
type FiberRecordChunkDir = std::sync::OnceLock<Box<[std::sync::OnceLock<Box<[FiberRecordSlot]>>]>>;

pub(crate) struct FiberRecordSlab {
    first: std::sync::OnceLock<Box<[FiberRecordSlot]>>,
    chunks: FiberRecordChunkDir,
    high_water: AtomicU32,
}

impl FiberRecordSlab {
    pub(crate) fn new() -> Self {
        Self {
            first: std::sync::OnceLock::new(),
            chunks: std::sync::OnceLock::new(),
            high_water: AtomicU32::new(0),
        }
    }

    #[inline]
    fn slot_ref(&self, slot: u32) -> Option<&FiberRecordSlot> {
        let idx = slot as usize;
        if idx < FIBER_RECORD_CHUNK {
            return Some(&self.first.get()?[idx]);
        }
        let ci = idx / FIBER_RECORD_CHUNK;
        if ci >= FIBER_RECORD_CHUNKS {
            return None;
        }
        let dir = self.chunks.get()?;
        let chunk = dir[ci].get()?;
        Some(&chunk[idx % FIBER_RECORD_CHUNK])
    }

    fn slot_or_alloc(&self, slot: u32) -> &FiberRecordSlot {
        let idx = slot as usize;
        if idx < FIBER_RECORD_CHUNK {
            let chunk = self.first.get_or_init(|| {
                (0..FIBER_RECORD_CHUNK)
                    .map(|_| FiberRecordSlot(Mutex::new(None)))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            return &chunk[idx];
        }
        let ci = idx / FIBER_RECORD_CHUNK;
        assert!(ci < FIBER_RECORD_CHUNKS, "fiber slot out of slab range");
        let dir = self.chunks.get_or_init(|| {
            (0..FIBER_RECORD_CHUNKS)
                .map(|_| std::sync::OnceLock::new())
                .collect::<Vec<_>>()
                .into_boxed_slice()
        });
        let chunk = dir[ci].get_or_init(|| {
            (0..FIBER_RECORD_CHUNK)
                .map(|_| FiberRecordSlot(Mutex::new(None)))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        });
        &chunk[idx % FIBER_RECORD_CHUNK]
    }

    pub(crate) fn insert(&self, handle: i64, ctx: ContextId, rec: FiberRecord) {
        let (slot, _) = temen_kernel::unpack_fiber_handle(handle);
        let cell = self.slot_or_alloc(slot);
        *cell.0.lock().unwrap_or_else(|e| e.into_inner()) = Some((ctx, rec));
        self.high_water.fetch_max(slot + 1, Ordering::Release);
    }

    #[inline]
    pub(crate) fn with_slot_ctx_mut<R>(
        &self,
        slot: u32,
        ctx: ContextId,
        f: impl FnOnce(&mut FiberRecord) -> R,
    ) -> Option<R> {
        let cell = self.slot_ref(slot)?;
        let mut g = cell.0.lock().unwrap_or_else(|e| e.into_inner());
        let (c, rec) = g.as_mut()?;
        if *c != ctx {
            return None;
        }
        Some(f(rec))
    }

    #[inline]
    pub(crate) fn with_handle_ctx_mut<R>(
        &self,
        handle: i64,
        ctx: ContextId,
        f: impl FnOnce(&mut FiberRecord) -> R,
    ) -> Option<R> {
        let (slot, _) = temen_kernel::unpack_fiber_handle(handle);
        self.with_slot_ctx_mut(slot, ctx, f)
    }

    #[inline]
    pub(crate) fn with_handle_mut<R>(
        &self,
        handle: i64,
        f: impl FnOnce(&mut FiberRecord) -> R,
    ) -> Option<R> {
        let target = temen_kernel::unpack_fiber_handle(handle);
        let cell = self.slot_ref(target.0)?;
        let mut g = cell.0.lock().unwrap_or_else(|e| e.into_inner());
        let (_, rec) = g.as_mut()?;
        if temen_kernel::unpack_fiber_handle(rec.handle) != target {
            return None;
        }
        Some(f(rec))
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    #[inline]
    pub(crate) fn with_ctx_mut<R>(
        &self,
        domain: &Domain,
        ctx: ContextId,
        f: impl FnOnce(&mut FiberRecord) -> R,
    ) -> Option<R> {
        let slot = domain.fiber_slot_for_ctx(ctx)?;
        self.with_slot_ctx_mut(slot, ctx, f)
    }

    #[inline]
    pub(crate) fn remove_by_handle_ctx(&self, handle: i64, ctx: ContextId) -> Option<FiberRecord> {
        let (slot, _) = temen_kernel::unpack_fiber_handle(handle);
        let cell = self.slot_ref(slot)?;
        let mut g = cell.0.lock().unwrap_or_else(|e| e.into_inner());
        if g.as_ref().is_some_and(|(c, _)| *c == ctx) {
            g.take().map(|(_, rec)| rec)
        } else {
            None
        }
    }

    pub(crate) fn for_each_mut(&self, mut f: impl FnMut(ContextId, &mut FiberRecord)) {
        let len = self.high_water.load(Ordering::Acquire);
        for slot in 0..len {
            let Some(cell) = self.slot_ref(slot) else {
                continue;
            };
            let mut g = cell.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((ctx, ref mut rec)) = *g {
                f(ctx, rec);
            }
        }
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) fn with_all_slots<R>(
        &self,
        f: impl FnOnce(&[std::sync::MutexGuard<'_, Option<(ContextId, FiberRecord)>>]) -> R,
    ) -> R {
        let len = self.high_water.load(Ordering::Acquire);
        let mut guards = Vec::new();
        for slot in 0..len {
            if let Some(cell) = self.slot_ref(slot) {
                guards.push(cell.0.lock().unwrap_or_else(|e| e.into_inner()));
            }
        }
        f(&guards)
    }

    pub(crate) fn clear(&self) {
        let len = self.high_water.load(Ordering::Acquire);
        for slot in 0..len {
            if let Some(cell) = self.slot_ref(slot) {
                *cell.0.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct LiveDurableThread {
    #[allow(dead_code)]
    pub(crate) task: usize,
    pub(crate) handle: i32,
    pub(crate) joinable: bool,
    pub(crate) ctx: ContextId,
    #[allow(dead_code)]
    pub(crate) thread_slot: u16,
    pub(crate) func_idx: u32,
    pub(crate) arg0: i64,
    #[allow(dead_code)]
    pub(crate) arg1: i64,
    pub(crate) tls: i64,
}

#[derive(Clone)]
struct ThreadRecord {
    task: usize,
    waitable: WaitableId,
    exit: Option<ContextExit>,
    unwound: bool,
    ctx: Option<ContextId>,
}

/// Unified slot in a domain's handle table (`#2043`): either an intra-domain thread (`thread.spawn`),
/// a live §14 detached child domain (`Instantiator.instantiate_rec`), or a thawed completed child.
#[derive(Clone)]
enum ChildSlot {
    Thread(ThreadRecord),
    Domain(crate::powerbox::ChildEntry),
    CompletedChild(ContextExit),
}

/// Caller-supplied per-domain execution frames for non-destructive snapshot capture
/// (`RuntimeDebugSession::freeze_artifact`, `#2658`, `#3318`).
#[derive(Default)]
pub(crate) struct ExtraDomainFrames {
    pub(crate) root_tls: Option<i64>,
    pub(crate) thread_tls: HashMap<i32, i64>,
    pub(crate) frames: Vec<temen_snapshot::runtime::ContextFramesSnap>,
}

#[derive(Clone)]
pub(crate) struct ThreadTable {
    table: temen_ir::handles::Table<ChildSlot>,
    next_task: usize,
}

impl ThreadTable {
    fn new() -> ThreadTable {
        ThreadTable {
            table: temen_ir::handles::Table::new(),
            next_task: 1,
        }
    }

    pub(crate) fn alloc_task_id(&mut self, requested: usize) -> usize {
        if requested > 0 {
            self.next_task = self.next_task.max(requested + 1);
            requested
        } else {
            let id = self.next_task;
            self.next_task += 1;
            id
        }
    }

    pub(crate) fn alloc(&mut self, waitable: WaitableId) -> Result<(i32, u16), Trap> {
        let task = self.next_task;
        let handle = self
            .table
            .issue(ChildSlot::Thread(ThreadRecord {
                task,
                waitable,
                exit: None,
                unwound: false,
                ctx: None,
            }))
            .map_err(|_| Trap::ThreadFault)?;
        self.next_task += 1;
        let slot = temen_ir::handles::slot_of(handle) as u16;
        Ok((handle, slot))
    }

    pub(crate) fn task_of_slot(&self, slot: u16) -> usize {
        match self.table.get(slot as usize) {
            Some(ChildSlot::Thread(rec)) => rec.task,
            _ => 0,
        }
    }

    pub(crate) fn alloc_child(
        &mut self,
        world: Arc<DomainWorld>,
        join_waitable: WaitableId,
    ) -> Result<i32, ()> {
        self.table
            .issue(ChildSlot::Domain(crate::powerbox::ChildEntry {
                world,
                join_waitable,
            }))
            .map_err(|_| ())
    }

    pub(crate) fn set_ctx(&mut self, slot: u16, ctx: ContextId) {
        if let Some(ChildSlot::Thread(rec)) = self.table.get_mut(slot as usize) {
            rec.ctx = Some(ctx);
        }
    }

    pub(crate) fn handle_of_slot(&self, slot: u16) -> Option<i32> {
        let h = self.table.handle(slot as usize);
        (h >= 0).then_some(h)
    }

    pub(crate) fn ctx_of(&self, handle: i32) -> Option<ContextId> {
        let slot = self.table.get_live(handle).map(|(s, _)| s)?;
        match self.table.get(slot)? {
            ChildSlot::Thread(rec) => rec.ctx,
            ChildSlot::Domain(_) | ChildSlot::CompletedChild(_) => None,
        }
    }

    /// Restore a live thread slot preserving its original generational `handle` across thaw
    /// (`#2919`: fail-closed via `Table::pin_with_gen`).
    pub(crate) fn restore_running(
        &mut self,
        handle: i32,
        waitable: WaitableId,
        ctx: Option<ContextId>,
        task: usize,
    ) -> u16 {
        let task = self.alloc_task_id(task);
        let slot = temen_ir::handles::slot_of(handle);
        let gen = temen_ir::handles::generation_of(handle).max(1);
        let entry = ChildSlot::Thread(ThreadRecord {
            task,
            waitable,
            exit: None,
            unwound: false,
            ctx,
        });
        let _ = self.table.pin_with_gen(slot, gen, entry);
        slot as u16
    }

    /// Restore an already-completed unjoined thread outcome at `(slot, gen)` across thaw (`#2919`).
    pub(crate) fn restore_completed_thread(
        &mut self,
        slot: u32,
        gen: u32,
        waitable: WaitableId,
        exit: ContextExit,
        task: usize,
    ) {
        let task = self.alloc_task_id(task);
        let entry = ChildSlot::Thread(ThreadRecord {
            task,
            waitable,
            exit: Some(exit),
            unwound: false,
            ctx: None,
        });
        let _ = self.table.pin_with_gen(slot as usize, gen.max(1), entry);
    }

    /// Restore an already-completed unjoined detached child outcome at `(slot, gen)` across thaw
    /// (`#2919`).
    pub(crate) fn restore_completed_child(&mut self, slot: u32, gen: u32, exit: ContextExit) {
        let _ = self
            .table
            .pin_with_gen(slot as usize, gen.max(1), ChildSlot::CompletedChild(exit));
    }

    /// Restore a live thawed detached child domain at `(slot, gen)` across thaw (`#2919`).
    pub(crate) fn restore_child_domain(
        &mut self,
        slot: u32,
        gen: u32,
        world: Arc<DomainWorld>,
        join_waitable: WaitableId,
    ) {
        let entry = ChildSlot::Domain(crate::powerbox::ChildEntry {
            world,
            join_waitable,
        });
        let _ = self.table.pin_with_gen(slot as usize, gen.max(1), entry);
    }
}

pub(crate) enum ThreadJoinLookup {
    FinishedThread(ContextExit),
    FinishedChild(ContextExit),
    Running(WaitableId, Option<Arc<DomainWorld>>),
    Spent,
    Fault,
}

/// Format a completed §14 child's [`ContextExit`] into the `(status, value)` pair returned by
/// `Instantiator.join` / `thread.join` (`#2755`, Invariant 15).
///
/// Both normal return (`Returned`) and clean exit (`Exited` / `Trapped(Trap::Exit(code))`) report
/// `status = 0` with `value = return_val / exit_code`; all other traps report `(trap.code(), 0)`.
pub(crate) fn child_exit_join_pair(exit: &ContextExit) -> (i64, i64) {
    match exit {
        ContextExit::Returned(v) => (0i64, v.first().copied().unwrap_or(0)),
        ContextExit::Exited(code) | ContextExit::Trapped(Trap::Exit(code)) => {
            (0i64, i64::from(*code))
        }
        ContextExit::Trapped(t) => (t.code(), 0),
    }
}

/// Precompute `(bitmask for func_idx < 64, sorted overflow vec for func_idx >= 64)` of export
/// handlers statically proven never to park (for §10.2 direct handoff, `#2490` / `#2852`).
fn compute_never_park_exports(engine: &Engine) -> (u64, Vec<u32>) {
    let Some(m) = engine.source_module() else {
        return (0, Vec::new());
    };
    let mut mask = 0u64;
    let mut overflow = Vec::new();
    for exp in &m.impl_exports {
        for &fidx in &exp.ops {
            if !temen_ir::seams::handler_never_parks(&m.funcs, fidx) {
                continue;
            }
            // Guard against bounded-pipe `STREAM.write` (op 1), which can park on a full pipe.
            let Ok(reach) = temen_ir::reachable_in(&m.funcs, [fidx]) else {
                continue;
            };
            let has_stream_write = m
                .funcs
                .iter()
                .zip(reach)
                .filter_map(|(f, r)| r.then_some(f))
                .any(|f| {
                    f.blocks.iter().any(|b| {
                        f.insts_of(b).iter().any(|i| {
                            matches!(
                                i,
                                temen_ir::Inst::CapCall { idx, .. }
                                    if {
                                        let c = f.cap_call(*idx);
                                        (c.type_id, c.op) == (temen_ir::cap_id::STREAM, 1)
                                    }
                            )
                        })
                    })
                });
            if has_stream_write {
                continue;
            }
            if fidx < 64 {
                mask |= 1u64 << fidx;
            } else {
                overflow.push(fidx);
            }
        }
    }
    overflow.sort_unstable();
    overflow.dedup();
    (mask, overflow)
}

/// Swappable executable image + linear memory owned by a [`DomainWorld`] (replaced atomically
/// on a committed `execve` while preserving the domain's `DomainId`, `DomainControl`, `ServeQueue`,
/// and `LifecycleHooks`).
pub(crate) struct DomainImage {
    pub(crate) engine: Engine,
    pub(crate) bytecode_mem: Option<Arc<BytecodeMem>>,
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) kernel_mem: Option<Arc<temen_jit::kernel_engine::KernelMemory>>,
    pub(crate) initial_mem_bytes: u64,
    /// Merged powerbox manifest imports for Stage 4 multi-library PIC domains (`None` for single
    /// modules, falling back to `engine.imports()`).
    pub(crate) override_imports: Option<Arc<[temen_ir::Import]>>,
    /// Merged type section for Stage 4 multi-library PIC domains (`None` for single modules,
    /// falling back to `engine.types()`).
    pub(crate) override_types: Option<Arc<[temen_ir::TypeEntry]>>,
    /// Precomputed bitmask of export handlers (`func_idx < 64`) proven never to park.
    pub(crate) never_park_mask: u64,
    /// Sorted list of export handlers (`func_idx >= 64`) proven never to park.
    pub(crate) never_park_overflow: Vec<u32>,
    /// Lazily-compiled bytecode representation of `Engine::Cranelift`'s verified `source_module`
    /// for canonical `FrameSnap` thaw/resume (`#3319`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) thaw_bytecode: std::sync::OnceLock<Arc<temen_bytecode::Code>>,
}

impl DomainImage {
    pub(crate) fn new(
        engine: Engine,
        bytecode_mem: Option<Arc<BytecodeMem>>,
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))] kernel_mem: Option<
            Arc<temen_jit::kernel_engine::KernelMemory>,
        >,
        initial_mem_bytes: u64,
        override_imports: Option<Arc<[temen_ir::Import]>>,
        override_types: Option<Arc<[temen_ir::TypeEntry]>>,
    ) -> DomainImage {
        let (never_park_mask, never_park_overflow) = compute_never_park_exports(&engine);
        DomainImage {
            engine,
            bytecode_mem,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            kernel_mem,
            initial_mem_bytes,
            override_imports,
            override_types,
            never_park_mask,
            never_park_overflow,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            thaw_bytecode: std::sync::OnceLock::new(),
        }
    }

    /// Return the bytecode `Code` for this image: directly for `Engine::Bytecode`, or lazily
    /// compiled once from `Engine::Cranelift`'s verified `source_module` (`#3319`, `#3374`).
    pub(crate) fn thaw_bytecode_code(&self) -> Option<&Arc<temen_bytecode::Code>> {
        match &self.engine {
            Engine::Bytecode(c) => Some(c),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(compiled) => {
                if let Some(c) = self.thaw_bytecode.get() {
                    return Some(c);
                }
                let m = compiled.source_module.as_ref()?;
                let c = Arc::new(temen_bytecode::compile_module(m).ok()?);
                let _ = self.thaw_bytecode.set(c);
                self.thaw_bytecode.get()
            }
        }
    }

    /// Borrow this domain's guest linear memory as a bytecode [`MemView`] regardless of whether
    /// the domain runs on `Engine::Bytecode` or `Engine::Cranelift` (`#3374`).
    pub(crate) fn with_bytecode_mem_view<R>(&self, f: impl FnOnce(&MemView<'_>) -> R) -> R {
        if let Some(ref bmem) = self.bytecode_mem {
            return bmem.with_mem_view(f);
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some(ref kmem) = self.kernel_mem {
            return kmem.with_borrowed_region(|opt| {
                let view = match opt {
                    Some((region, window, prots, null_guard, page_size, demand_limit)) => MemView {
                        region: Some(region),
                        window: Some(window),
                        readonly_ranges: &[],
                        page_prots: Some(prots),
                        null_guard,
                        page_size,
                        backed_pages: None,
                        backed_base_page: 0,
                        backed_flat: &[],
                        demand_limit,
                    },
                    None => MemView::NONE,
                };
                f(&view)
            });
        }
        f(&MemView::NONE)
    }

    #[inline]
    pub(crate) fn imports(&self) -> &[temen_ir::Import] {
        self.override_imports
            .as_deref()
            .unwrap_or_else(|| self.engine.imports())
    }

    #[inline]
    pub(crate) fn types(&self) -> &[temen_ir::TypeEntry] {
        self.override_types
            .as_deref()
            .unwrap_or_else(|| self.engine.types())
    }

    pub(crate) fn interface_named_ops(
        &self,
        ty_idx: u32,
    ) -> Option<Vec<(String, temen_ir::FuncType)>> {
        crate::powerbox::interface_named_ops_from_types(self.types(), ty_idx)
    }

    pub(crate) fn import_named_ops(
        &self,
        import_idx: u32,
    ) -> Option<Vec<(String, temen_ir::FuncType)>> {
        let im = self.imports().get(import_idx as usize)?;
        crate::powerbox::import_named_ops_from_types(im, self.types())
    }

    #[inline]
    pub(crate) fn has_guest_mem(&self) -> bool {
        if self.bytecode_mem.is_some() {
            return true;
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some(ref km) = self.kernel_mem {
            return km.window_size() > 0;
        }
        false
    }

    pub(crate) fn guest_mem_arc(&self) -> Option<Arc<dyn GuestMem>> {
        if !self.has_guest_mem() {
            return None;
        }
        if let Some(ref bmem) = self.bytecode_mem {
            return Some(Arc::clone(bmem) as Arc<dyn GuestMem>);
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some(ref kmem) = self.kernel_mem {
            return Some(Arc::clone(kmem) as Arc<dyn GuestMem>);
        }
        None
    }

    #[inline]
    pub(crate) fn code(&self) -> &Arc<Code> {
        match self.engine {
            Engine::Bytecode(ref code) => code,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(_) => unreachable!("code() called on Engine::Cranelift"),
        }
    }
}

/// Shared `Single` activation gate for a held domain (`#2695`, `RunConfig::held = true`).
///
/// External [`DomainSession::call_held`] callers and internal child `CapKind::LiveOffer` callers
/// synchronize on this one gate so activations run one at a time until an activation parks or
/// returns, releasing `busy` across parks and waking cleanly on domain end.
pub(crate) struct HeldGate {
    /// Set `true` once the held domain's entry function returns cleanly.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) rested: AtomicBool,
    /// `OfferPolicy::Single` admission flag (`false` = idle / parked, `true` = running).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) busy: Arc<AtomicBool>,
    /// Number of threads currently waiting on `wait_cv` (in `acquire_busy` or
    /// `wait_for_zero_active`), so uncontended `release_busy` / `HeldActiveGuard::drop` skips
    /// both `wait_lock` and `wait_cv.notify_all()` (`#2933`).
    pub(crate) waiters: AtomicUsize,
    /// Reusable pre-registered `ContextId` (`0` = empty, `ctx.0 + 1` = available) so uncontended
    /// `call_held` avoids locking `Domain::table` twice per call (`#2933`).
    pub(crate) cached_ctx: std::sync::atomic::AtomicU32,
    /// Condition variable notified whenever `rested` becomes `true`, `busy` becomes `false`,
    /// `active_calls` reaches 0, or the held domain (or a calling child domain) ends.
    wait_lock: Mutex<()>,
    wait_cv: Condvar,
    /// Count of in-flight (running or parked) held activations.
    pub(crate) active_calls: AtomicUsize,
    /// The main thread's `vcpu.tls` word captured when the held domain's entry returned.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) root_tls: AtomicI64,
}

struct HeldWaiterGuard<'a>(&'a AtomicUsize);

impl Drop for HeldWaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

impl HeldGate {
    pub(crate) fn new() -> HeldGate {
        HeldGate {
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            rested: AtomicBool::new(false),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            busy: Arc::new(AtomicBool::new(false)),
            waiters: AtomicUsize::new(0),
            cached_ctx: std::sync::atomic::AtomicU32::new(0),
            wait_lock: Mutex::new(()),
            wait_cv: Condvar::new(),
            active_calls: AtomicUsize::new(0),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            root_tls: AtomicI64::new(0),
        }
    }

    pub(crate) fn notify_all(&self) {
        let _g = self.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.wait_cv.notify_all();
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    #[inline]
    pub(crate) fn notify_if_waiters(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.waiters.load(Ordering::Acquire) > 0 {
            self.notify_all();
        }
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) fn mark_rested(&self, tls: i64) {
        self.root_tls.store(tls, Ordering::Release);
        let _g = self.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.rested.store(true, Ordering::Release);
        self.wait_cv.notify_all();
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    #[inline]
    pub(crate) fn release_busy(&self) {
        self.busy.store(false, Ordering::Release);
        self.notify_if_waiters();
    }

    /// Block until this held domain is rested and `busy` transitions `false -> true`, or return
    /// `false` if `world` (or `caller`, if present) has already ended.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    #[inline]
    pub(crate) fn acquire_busy(&self, world: &DomainWorld, caller: Option<&DomainWorld>) -> bool {
        // Uncontended fast path (`#2933`): zero mutex locks when rested, live, and idle.
        if self.rested.load(Ordering::Acquire)
            && !world.domain.poll_flags().contains(PollFlags::ENDED)
            && caller.is_none_or(|c| !c.domain.poll_flags().contains(PollFlags::ENDED))
            && self
                .busy
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            return true;
        }
        self.acquire_busy_slow(world, caller)
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    #[cold]
    fn acquire_busy_slow(&self, world: &DomainWorld, caller: Option<&DomainWorld>) -> bool {
        let mut g = self.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let _wg = HeldWaiterGuard(&self.waiters);
        loop {
            if world.domain.terminal_exit().is_some()
                || caller.is_some_and(|c| c.domain.terminal_exit().is_some())
            {
                return false;
            }
            if self.rested.load(Ordering::Acquire)
                && self
                    .busy
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                return true;
            }
            g = self.wait_cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Wait until all in-flight held activations have unwound after domain end.
    pub(crate) fn wait_for_zero_active(&self) {
        if self.active_calls.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut g = self.wait_lock.lock().unwrap_or_else(|e| e.into_inner());
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let _wg = HeldWaiterGuard(&self.waiters);
        while self.active_calls.load(Ordering::Acquire) > 0 {
            g = self.wait_cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Staged `self.clone_caller` plan on `Engine::Cranelift` while the caller unwinds (`#2855`, `#3319`).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) struct PendingCloneCaller {
    pub(crate) server: temen_kernel::DomainId,
    pub(crate) twin_domain: temen_kernel::DomainId,
    pub(crate) reply_orig: Option<i64>,
    pub(crate) reply_twin: i64,
}

/// Child end-post doorbell plus optional write lease held until the child finishes (`#1936`, `#3272`).
pub(crate) type EndPost = (
    Arc<crate::region::RuntimeSharedRegion>,
    u32,
    u64,
    Option<crate::region::RegionPostLease>,
);

/// Captured live `ServeHandler` metadata recorded during freeze unwind before
/// `capture_world_artifact_with_frames` resolves `caller_domain` into a cut-wide index (`#3374`).
#[derive(Clone, Debug)]
pub(crate) struct FrozenServeHandler {
    pub ticket: u64,
    pub func_idx: u32,
    pub tls: i64,
    pub export_idx: u32,
    pub op: u32,
    pub caller_domain: Option<temen_kernel::DomainId>,
    pub replied: bool,
}

/// Live runtime state of one domain (shared across all Carriers executing contexts in it).
pub struct DomainWorld {
    pub runtime: Arc<Runtime>,
    pub domain: Arc<Domain>,
    pub waits: Arc<WaitIndex>,
    pub budgets: Arc<BudgetTree>,
    /// Strong RAII ref pinning `domain.budget` until `finish_domain` completes (`#2391`).
    budget_ref: Mutex<Option<BudgetRef>>,
    pub ctl: DomainControl,
    pub serve: Arc<ServeQueue>,
    pub(crate) image: RwLock<Arc<DomainImage>>,
    /// Monotonic counter bumped on `replace_image` (`execve`) so `CraneliftBridge` caches its
    /// `KernelMemory` handle without taking `image.read()` or cloning `Arc` on every `call.cap`.
    pub(crate) image_epoch: AtomicU64,
    /// Lock-free mirror of `image.never_park_mask` (`func_idx < 64`) for §10.2 direct handoff.
    pub(crate) never_park_mask: AtomicU64,
    pub(crate) active_entry_func: AtomicU32,
    pub(crate) module_digest: Option<[u8; 32]>,
    /// Staged `(entry_func, entry_args)` set when `execve` commits on `Engine::Cranelift` so
    /// `run_cranelift_entry` loops directly into the new image after `HOST_UNWIND`.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) pending_exec_entry: Mutex<Option<(u32, Vec<i64>)>>,
    /// Staged durable `fork()` plan on `Engine::Cranelift` while the parent unwinds (`#3203`, `#3319`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) pending_fork: Mutex<Option<crate::CloneDomainPlan>>,
    /// Staged `self.clone_caller` plan on `Engine::Cranelift` while the caller unwinds (`#2855`, `#3319`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) pending_clone_caller: Mutex<Option<PendingCloneCaller>>,
    /// Cached `Arc<dyn KernelBridge>` shared by all `KernelFiber`s and inline/handoff calls in
    /// this domain (cleared in `finish_domain` to break the `Arc` cycle), avoiding per-call heap
    /// allocation (`#2486`, `#2490`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) cached_kernel_bridge: Mutex<Option<Arc<dyn temen_jit::kernel_engine::KernelBridge>>>,
    pub(crate) mem_space: MemSpaceId,
    pub(crate) caps: Arc<dyn CapHandler>,
    /// Cached result of `caps.handles_external_powerbox()` (immutable per `DomainWorld`).
    pub(crate) has_external_powerbox: bool,
    pub(crate) powerbox: EpochLock<Powerbox>,
    pub(crate) jit: RwLock<DomainJitState>,
    /// Lock-free mirror of `jit.bytecode_fn_table.is_some()` so non-JIT/non-PIC bytecode steps
    /// skip locking `self.jit` on every host boundary.
    pub(crate) has_bytecode_fn_table: AtomicBool,
    /// Lock-free mirror of `jit.kernel_fn_table.is_some()` so non-JIT/non-PIC Cranelift calls
    /// skip locking `self.jit` on every inline/handoff entry.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) has_kernel_fn_table: AtomicBool,
    pub(crate) pending_live_calls: Mutex<HashMap<ContextId, PendingLiveCall>>,
    pub(crate) pending_passive: Mutex<HashMap<ContextId, PendingPassiveCall>>,
    /// Present for caller-driven passive library domains (`GrantKind::PassiveOffer`, `#3375`).
    pub(crate) passive: std::sync::OnceLock<PassiveServeState>,
    join_waitable: Mutex<Option<WaitableId>>,
    /// #1936 — optional child end post (`grant name == "end"`), held outside the child's powerbox
    /// and signalled once when the child domain finishes.
    end_post: Mutex<Option<EndPost>>,
    /// Root exit published when a §14 child's root returns while child threads are still live
    /// (`#3166`): parent's `join` observes this exit while the child domain stays alive for its
    /// remaining threads until the last thread exits or the root tears down.
    root_exit: Mutex<Option<ContextExit>>,
    /// Join-visible exit published strictly *after* budget refunds and D66 lane release (or, for
    /// `#3166` live-thread root returns, strictly *after* pager/lane release). `child_join_exit()`
    /// reads only this field so a parent's non-parking `join`/`poll` never observes a child as
    /// finished while its `finish_domain` is still refunding memory/tasks or holding its lane.
    join_exit: Mutex<Option<ContextExit>>,
    /// True only for §14 detached child domains (`spawn_child_domain`): returning from the root
    /// entry leaves live child threads running (`#3166`). POSIX child processes (`pspawn` / `fork`)
    /// keep this `false` so returning from `_start` immediately tears down daemon threads (e.g.
    /// `std/parfor`'s background worker pool) in Cooperative mode just as in Parallel mode.
    keep_alive_on_root_return: AtomicBool,
    /// §2.2 demand-pager binding when spawned with `SpawnRec.pager != u32::MAX`.
    pager: Mutex<Option<crate::powerbox::PagerBinding>>,
    /// Lock-free mirror of `pager.is_some()` for §10.2 direct-handoff gating.
    has_pager: AtomicBool,
    /// §2.2 pending page-supply sinks keyed by `reply_waitable.0` for faults served by this
    /// domain's pager export.
    page_sinks: Mutex<HashMap<u64, crate::powerbox::PageSink>>,
    /// Guards one-time domain cleanup (`unregister_domain`, `refund_mem`, `refund_tasks`,
    /// `va_pool::give`) with mutual exclusion so a concurrent `finish_domain` cannot advance past
    /// cleanup and publish `join_exit` before the first caller finishes refunding budgets.
    cleaned: Mutex<bool>,
    va_pool_charge: u64,
    pub(crate) fuel_chunk: u64,
    pub(crate) quantum: u32,
    pub(crate) reserved_size_log2: Option<u8>,
    pub(crate) metered: bool,
    /// Explicit durable-run mode: `0` = infer from freeze authorization, `1` = false, `2` = true.
    durable_run: std::sync::atomic::AtomicU8,
    /// `#3547`: true when the driving host supports `temen-wasm-jit` cooperative freeze unwind,
    /// lifting the `#3343` decline while `FreezeAuthority` is held.
    wasm_freeze_unwind: AtomicBool,
    /// Host-side authorization for durable freeze verdicts (`#2940`): `true` when the host
    /// requested/armed a freeze or initiated a durable run.
    freeze_authorized: AtomicBool,
    /// Latched once a host-captured `FrameSnap` freeze is active on this domain (`#3318`).
    frame_freezing: AtomicBool,
    pub(crate) next_carrier: AtomicU32,
    pub(crate) fibers: FiberRecordSlab,
    /// Count of fibers currently parked with a finite deadline (`rec.parked.deadline.is_some()`),
    /// letting `expire_fiber_if_timed_out` skip locking and scanning `fibers` when zero.
    pub(crate) timed_parked_fibers: AtomicUsize,
    pub(crate) fiber_exec_pool: Mutex<Vec<ExecState>>,
    pub(crate) threads: Mutex<ThreadTable>,
    pub(crate) backed_mappings: Mutex<Vec<crate::durable::BackedMapping>>,
    pub(crate) cut_regions: Mutex<Vec<temen_snapshot::runtime::RegionSnap>>,
    pub(crate) cut_pipes: Mutex<Vec<temen_snapshot::runtime::PipeSnap>>,
    pub(crate) durable_threads: Mutex<Vec<LiveDurableThread>>,
    pub(crate) durable_handlers: Mutex<Vec<FrozenServeHandler>>,
    /// Cut-internal `self.svc_notify` doorbell currently armed on `self.serve`, if any (`#3374`).
    pub(crate) svc_notify_post: Mutex<Option<Arc<crate::powerbox::RegionPostNotifier>>>,
    /// Cut-internal `self.fiber_notify` doorbell currently armed on `self.domain`, if any (`#2497`).
    pub(crate) fiber_notify_post: Mutex<Option<Arc<crate::powerbox::RegionPostNotifier>>>,
    /// Thawed `ServeHandler` bytecode continuations awaiting service by any carrier's `svc.wait`
    /// loop (shared across Bytecode Cooperative, Bytecode Parallel, and Cranelift, `#3374`).
    pub(crate) restored_serves: Mutex<Vec<ParkedBytecodeServe>>,
    /// Canonical host-captured IR execution frames accumulated during a `FrameSnap` freeze (`#3318`).
    pub(crate) captured_frames: Mutex<Vec<temen_snapshot::runtime::ContextFramesSnap>>,
    /// Captured root vCPU TLS word when this domain froze via `FrameSnap`.
    pub(crate) frozen_root_tls: Mutex<Option<i64>>,
    pub(crate) detached_children: Mutex<Vec<Arc<DomainWorld>>>,
    pub(crate) fork_twins: Mutex<Vec<(i32, Arc<DomainWorld>)>>,
    /// Active `ServeHandler` requests keyed by `CallId` (for `self.clone_caller` / `self.reap`).
    pub(crate) active_serve_reqs:
        Mutex<HashMap<temen_kernel::CallId, crate::powerbox::ActiveServeReq>>,
    /// Twins minted by this server domain's `self.clone_caller` (reaped by `self.reap`).
    pub(crate) serve_twins: Mutex<HashMap<i32, crate::powerbox::ServeTwin>>,
    pub(crate) captured_snapshot: Mutex<Option<Vec<u8>>>,
    /// Root powerbox summary captured right before `finish_domain` retires `PipeEnd`/`LiveOffer`
    /// slots on teardown so freeze/thaw preserves open root pipes (`park_freeze_matrix`).
    pub(crate) pre_finish_powerbox: Mutex<Option<PowerboxSummary>>,
    /// Live child domains still running when this domain trapped during a durable freeze unwind
    /// (`#3034`: parent freeze must see them as unreached and refuse the cut).
    orphan_children_at_freeze: Mutex<Vec<Arc<DomainWorld>>>,
    pub(crate) trap_backtrace: Mutex<Vec<TrapFrameLoc>>,
    pub(crate) trap_fiber: Mutex<Option<i64>>,
    pub(crate) fault_addr: Mutex<Option<u64>>,
    /// Bytes of private anonymous pages currently charged to `Budget.mem` above `initial_mem_bytes`
    /// (serialized with `AddressSpace` `map`/`unmap`/`protect` ops).
    pub(crate) grown_mem_bytes: Mutex<u64>,
    /// Tracked OS carrier threads with an explicit `closed` phase (`#2881`): once teardown drains
    /// and closes the pool, no concurrent `thread.spawn` can start an unjoined straggler thread.
    pub(crate) os_threads: OsThreadPool,
    /// Present when this domain is **held** (`RunConfig::held = true`, `#2695`).
    pub(crate) held: Option<Arc<HeldGate>>,
    /// Held targets this domain currently has an in-flight call into, so killing this domain wakes
    /// its parked calls inside those held parents cleanly.
    pub(crate) active_held_targets: Mutex<Vec<(temen_kernel::DomainId, ContextId, Arc<HeldGate>)>>,
    /// Bitmask of occupied emitted-tier context slots in this domain's foreign window header
    /// (`#2443`; bit 0 is reserved for the root task, bits `1..child_window_contexts` are claimed
    /// by spawned child threads).
    foreign_ctx_slots: AtomicU64,
    /// Active `(module_id, ProgramEmit)` attached to this domain in `ParallelRun`, consulted by
    /// `thread.spawn` even when called from an outlined bounce (`#2443`).
    parallel_tier_info: Mutex<Option<(u32, crate::tierup::ProgramEmit)>>,
    /// Lock-free per-domain telemetry counters allocated only when `RunConfig::observe_domains` is
    /// enabled (`#3407`).
    pub(crate) observe_stats: Option<Arc<crate::observe::DomainStats>>,
    /// Parent-initiated `Instantiator` op 7 (`freeze_child`) coordination state (`#3548`).
    pub(crate) child_freeze: Mutex<ChildFreezeState>,
    /// Condvar parked on by Parallel / Cranelift child carriers awaiting parent capture completion
    /// during `Instantiator.freeze_child` (`#3548`).
    pub(crate) child_freeze_cv: Condvar,
    /// §12a parked `ServeHandler` fibers owned by each serving Carrier (`CarrierId`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) parked_serve_handlers:
        Mutex<HashMap<CarrierId, Vec<crate::cranelift::ParkedServeHandler>>>,
}

/// Cached previous checkpoint state for incremental `FREEZE_FLAG_DELTA` (`TAG_DELTA_BASE`)
/// captures via `Instantiator` op 7 (`#3548`).
pub(crate) struct ChildCheckpointBase {
    pub(crate) digest: [u8; 32],
    pub(crate) chain_depth: u32,
    pub(crate) mapped_bytes: u64,
    pub(crate) pages: Vec<temen_snapshot::runtime::PageSnap>,
}

/// Coordination state for a parent-initiated `Instantiator` op 7 (`freeze_child`) on this child
/// domain (`#3548`).
pub(crate) struct ChildFreezeState {
    pub(crate) waitable: WaitableId,
    pub(crate) freeze_epoch: u64,
    pub(crate) in_progress: bool,
    pub(crate) quiesced: bool,
    pub(crate) live_checkpoint: bool,
    pub(crate) resume_after_wait: bool,
    pub(crate) revoke_external_regions: bool,
    pub(crate) was_paused: bool,
    pub(crate) held_coop_entries: Vec<CoopEntry>,
    pub(crate) pending_artifact: Option<Vec<u8>>,
    pub(crate) pending_checkpoint_base: Option<ChildCheckpointBase>,
    pub(crate) last_checkpoint: Option<ChildCheckpointBase>,
    pub(crate) live_resume_root: Option<(temen_snapshot::runtime::ContextFramesSnap, i64)>,
}

impl ChildFreezeState {
    pub(crate) fn new(waitable: WaitableId) -> Self {
        Self {
            waitable,
            freeze_epoch: 0,
            in_progress: false,
            quiesced: false,
            live_checkpoint: false,
            resume_after_wait: false,
            revoke_external_regions: false,
            was_paused: false,
            held_coop_entries: Vec::new(),
            pending_artifact: None,
            pending_checkpoint_base: None,
            last_checkpoint: None,
            live_resume_root: None,
        }
    }
}

struct OsThreadPoolState {
    handles: Vec<crate::parallel::CarrierJoinHandle>,
    spawning: usize,
    closed: bool,
}

/// Synchronized OS carrier thread pool with an explicit `closed` teardown phase (`#2881`).
pub(crate) struct OsThreadPool {
    state: Mutex<OsThreadPoolState>,
    cv: Condvar,
}

impl OsThreadPool {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(OsThreadPoolState {
                handles: Vec::new(),
                spawning: 0,
                closed: false,
            }),
            cv: Condvar::new(),
        }
    }

    /// Reserve a spawn slot if the pool has not been closed by teardown.
    pub(crate) fn try_begin_spawn(&self) -> Option<OsSpawnGuard<'_>> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.closed {
            return None;
        }
        st.spawning += 1;
        Some(OsSpawnGuard {
            pool: self,
            committed: false,
        })
    }

    /// Drain all currently queued and in-flight spawns; if `close` is `true`, marks the pool
    /// `closed` under the same lock once empty so no further OS threads can start (`#2881`).
    pub(crate) fn drain(&self, close: bool) -> bool {
        let mut any = false;
        loop {
            let handles = {
                let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if !st.handles.is_empty() {
                    std::mem::take(&mut st.handles)
                } else if st.spawning > 0 {
                    while st.handles.is_empty() && st.spawning > 0 {
                        st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    if !st.handles.is_empty() {
                        std::mem::take(&mut st.handles)
                    } else {
                        if close {
                            st.closed = true;
                        }
                        return any;
                    }
                } else {
                    if close {
                        st.closed = true;
                    }
                    return any;
                }
            };
            any = true;
            for h in handles {
                h.join();
            }
        }
    }
}

/// RAII reservation ensuring a spawn that fails or panics before `commit` never stalls `drain`.
pub(crate) struct OsSpawnGuard<'a> {
    pool: &'a OsThreadPool,
    committed: bool,
}

impl<'a> OsSpawnGuard<'a> {
    pub(crate) fn commit(mut self, handle: crate::parallel::CarrierJoinHandle) {
        self.committed = true;
        let mut st = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
        st.handles.retain(|h| !h.is_finished());
        st.handles.push(handle);
        st.spawning -= 1;
        if st.spawning == 0 {
            self.pool.cv.notify_all();
        }
    }
}

impl Drop for OsSpawnGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let mut st = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
            st.spawning -= 1;
            if st.spawning == 0 {
                self.pool.cv.notify_all();
            }
        }
    }
}

fn grants_have_live_offer(grants: &[crate::InitialGrant]) -> bool {
    grants.iter().any(|g| {
        let mut k = &g.kind;
        while let crate::powerbox::GrantKind::WithTrust { inner, .. } = k {
            k = inner;
        }
        matches!(k, crate::powerbox::GrantKind::LiveOffer(_))
    })
}

/// Pre-validate that `engine`'s manifest imports are satisfied by `cfg`'s `initial_grants`,
/// `grant_aliases`, and `import_slot_rules`, returning `Err(import_name)` for the first
/// unsatisfied required import. Reuses the single `Powerbox::bind_imports_with_rules_from` binder
/// (Invariant 15).
pub fn validate_imports(engine: &Engine, cfg: &RunConfig) -> Result<(), String> {
    validate_imports_from(engine.imports(), engine.types(), cfg)
}

/// Like [`validate_imports`], over a Stage 4 PIC [`crate::LinkedProgram`]'s merged imports
/// (`#3515`, Invariant 15).
pub fn validate_linked_imports(
    prog: &crate::pic_link::LinkedProgram,
    cfg: &RunConfig,
) -> Result<(), String> {
    validate_imports_from(prog.merged_imports(), prog.merged_types(), cfg)
}

fn validate_imports_from(
    imports: &[temen_ir::Import],
    types: &[temen_ir::TypeEntry],
    cfg: &RunConfig,
) -> Result<(), String> {
    if imports.is_empty() {
        return Ok(());
    }
    let runtime = Runtime::new_with_external_wake(cfg.limits, cfg.mode, cfg.external_wake);
    let mut pb = Powerbox::new(imports.len());
    let mut pipes = HashMap::new();
    let mut entries = Vec::with_capacity(cfg.initial_grants.len());
    for g in &cfg.initial_grants {
        materialize_grant(&runtime, BudgetId::ROOT, g, cfg, &mut pipes, &mut entries)
            .map_err(|_| g.name.clone())?;
    }
    for (g_name, entry) in entries {
        let name = (!g_name.is_empty()).then_some(g_name.as_str());
        let _ = pb.insert(entry, name);
    }
    pb.apply_aliases(&cfg.grant_aliases);
    pb.bind_imports_with_rules_from(imports, types, &cfg.import_slot_rules)
}

/// Probe which manifest imports of raw IR module `m` are satisfied by `cfg`, returning one `bool`
/// per import in declaration order (`true` = bound by `cfg`). Shares the single
/// [`Powerbox::probe_imports`] binder with [`validate_imports`] (Invariant 15).
pub fn probe_module_imports(m: &temen_ir::Module, cfg: &RunConfig) -> Vec<bool> {
    if m.imports.is_empty() {
        return Vec::new();
    }
    let runtime = Runtime::new_with_external_wake(cfg.limits, cfg.mode, cfg.external_wake);
    let mut pb = Powerbox::new(m.imports.len());
    let mut pipes = HashMap::new();
    let mut entries = Vec::with_capacity(cfg.initial_grants.len());
    for g in &cfg.initial_grants {
        let _ = materialize_grant(&runtime, BudgetId::ROOT, g, cfg, &mut pipes, &mut entries);
    }
    for (g_name, entry) in entries {
        let name = (!g_name.is_empty()).then_some(g_name.as_str());
        let _ = pb.insert(entry, name);
    }
    pb.apply_aliases(&cfg.grant_aliases);
    pb.probe_imports(&m.imports, &m.types, &cfg.import_slot_rules)
}

impl DomainWorld {
    /// Check durability across both the router (`self.caps`) and any per-handle Universal B
    /// `CapKind::Host { msg: Some(_) }` handlers in `self.powerbox`.
    pub(crate) fn check_host_caps_durable(&self) -> Result<(), &'static str> {
        self.caps.check_durable()?;
        let mut seen = std::collections::HashSet::new();
        let pb = self.powerbox.lock_read();
        for (_, entry) in pb.caps.live() {
            if let crate::powerbox::CapKind::Host { msg: Some(b), .. } = &entry.kind {
                if seen.insert(Arc::as_ptr(b) as usize) {
                    b.handler.check_durable()?;
                }
            }
        }
        Ok(())
    }

    /// Snapshot `TAG_HOST_CAPS` state from both `self.caps` and any Universal B `HostMsgBinding`
    /// handlers in `self.powerbox` (deduplicated by state name).
    pub(crate) fn snapshot_all_host_caps(&self) -> Vec<(String, Vec<u8>)> {
        let mut out = self.caps.snapshot_host_caps();
        let mut seen_bindings = std::collections::HashSet::new();
        let mut seen_names: std::collections::HashSet<String> =
            out.iter().map(|(n, _)| n.clone()).collect();
        let pb = self.powerbox.lock_read();
        for (_, entry) in pb.caps.live() {
            if let crate::powerbox::CapKind::Host { msg: Some(b), .. } = &entry.kind {
                if seen_bindings.insert(Arc::as_ptr(b) as usize) {
                    for (name, bytes) in b.handler.snapshot_host_caps() {
                        if seen_names.insert(name.clone()) {
                            out.push((name, bytes));
                        }
                    }
                }
            }
        }
        out
    }

    /// Restore `TAG_HOST_CAPS` state onto both `self.caps` and any Universal B `HostMsgBinding`
    /// handlers in `self.powerbox`.
    pub(crate) fn restore_all_host_caps(
        &self,
        caps: &[(String, Vec<u8>)],
    ) -> Result<(), &'static str> {
        self.caps.restore_host_caps(caps)?;
        let mut seen = std::collections::HashSet::new();
        let pb = self.powerbox.lock_read();
        for (_, entry) in pb.caps.live() {
            if let crate::powerbox::CapKind::Host { msg: Some(b), .. } = &entry.kind {
                if seen.insert(Arc::as_ptr(b) as usize) {
                    b.handler.restore_host_caps(caps)?;
                }
            }
        }
        Ok(())
    }

    /// Instantiate a fresh root [`DomainWorld`] for `engine` under `cfg`.
    pub fn new(engine: Engine, cfg: RunConfig) -> Result<Arc<DomainWorld>, Trap> {
        Self::new_with_linked_seed(engine, None, cfg)
    }

    /// Instantiate a fresh root [`DomainWorld`] from a Stage 4 compile-once PIC [`crate::LinkedProgram`]
    /// targeting `(entry_lib, entry_func)` under `cfg` without recompiling any library code.
    pub fn new_linked(
        prog: &crate::pic_link::LinkedProgram,
        entry_lib: usize,
        entry_func: u32,
        mut cfg: RunConfig,
    ) -> Result<Arc<DomainWorld>, Trap> {
        let mut table_log2 = cfg.jit_table_log2;
        for g in &cfg.initial_grants {
            if let crate::GrantKind::Jit(jc) = &g.kind {
                table_log2 = table_log2.max(jc.table_log2);
            }
        }
        if cfg.module_digest.is_none() {
            cfg.module_digest = Some(prog.digest());
        }
        let seed = prog
            .materialize_domain_seed(entry_lib, entry_func, table_log2)
            .map_err(|_| Trap::Malformed)?;
        let engine = seed.engine.clone();
        Self::new_with_linked_seed(engine, Some(seed), cfg)
    }

    fn new_with_linked_seed(
        engine: Engine,
        linked: Option<crate::pic_link::LinkedDomainSeed>,
        cfg: RunConfig,
    ) -> Result<Arc<DomainWorld>, Trap> {
        let external_wake =
            cfg.external_wake || cfg.held || grants_have_live_offer(&cfg.initial_grants);
        let runtime =
            Runtime::new_with_options(cfg.limits, cfg.mode, external_wake, cfg.max_mappings);
        runtime.set_handoff(cfg.handoff && cfg.parallel_tier.is_none());
        #[cfg(not(target_family = "wasm"))]
        if let Some(d) = cfg.freeze_drain_timeout {
            runtime.set_freeze_drain_timeout_ms(d.as_millis().min(u128::from(u64::MAX)) as u64);
        }
        if let Some(f) = cfg.child_window.clone() {
            runtime.set_child_window(f);
        }
        runtime.set_child_window_contexts(cfg.child_window_contexts);
        if let Some(f) = cfg.region_factory.clone() {
            runtime.set_region_factory(f);
        }
        if let Some(c) = cfg.code_cache.clone() {
            runtime.set_code_cache(c);
        }
        if let Some(emit) = cfg.jit_wasm_emitter.clone() {
            runtime.set_jit_wasm_emitter(emit);
        }
        if let Some(hub) = cfg.declared_caps.clone() {
            runtime.set_declared_caps(hub);
        }
        if let Some(vc) = cfg.virtual_clock.clone() {
            runtime.set_virtual_clock(vc);
        }
        if let Some(wc) = cfg.wall_clock {
            runtime.set_wall_clock(wc);
        }
        if cfg.observe_domains {
            runtime.enable_observer();
        }
        if let Some(p) = cfg.parallel_platform {
            runtime.set_parallel_platform(p);
        }
        if let Some(t) = cfg.parallel_tier.clone() {
            runtime.set_parallel_tier(t);
        }
        if let Some(w) = cfg.workers {
            runtime.set_workers(w);
        }
        Self::new_from_cfg_in_runtime_inner(runtime, engine, linked, BudgetId::ROOT, cfg)
    }

    fn new_from_cfg_in_runtime_inner(
        runtime: Arc<Runtime>,
        engine: Engine,
        linked: Option<crate::pic_link::LinkedDomainSeed>,
        budget: BudgetId,
        cfg: RunConfig,
    ) -> Result<Arc<DomainWorld>, Trap> {
        // Reserve the domain's own `DomainId` BEFORE `materialize_grant` so internal provider
        // worlds (e.g. `GrantKind::AnimatedOffer`) never steal `DomainId(0)` from the root domain.
        let prealloc_domain_id = runtime.alloc_domain_id();
        let mut grants = Vec::with_capacity(cfg.initial_grants.len());
        let mut pipes = HashMap::new();
        for g in &cfg.initial_grants {
            materialize_grant(&runtime, budget, g, &cfg, &mut pipes, &mut grants)?;
        }
        let on_created = cfg.on_domain_created.clone();
        let init_mem = cfg.init_mem;
        let init_pages = cfg.init_pages;
        let args_blob = cfg.args_blob;
        let grant_aliases = cfg.grant_aliases;
        let import_slot_rules = cfg.import_slot_rules;
        let initial_slot_generations = cfg.initial_slot_generations;
        let initial_grant_slots = cfg.initial_grant_slots;
        let initial_svc_requests = cfg.initial_svc_requests;
        let initial_jit_tables = cfg.initial_jit_tables;
        let initial_end_post = cfg.initial_end_post;
        let empty_grants = cfg.empty_grants;
        let durable_run = cfg.durable_run;
        let wasm_freeze_unwind = cfg.wasm_freeze_unwind;
        let jit_table_log2 = cfg.jit_table_log2;
        #[cfg(not(target_family = "wasm"))]
        let has_deadline = cfg.deadline.is_some_and(|d| !d.is_zero());
        #[cfg(target_family = "wasm")]
        let has_deadline = false;
        if budget == BudgetId::ROOT {
            runtime.has_deadline.store(has_deadline, Ordering::Relaxed);
        }
        let attestation = cfg.attestation;
        let cap_pool = temen_kernel::CapPool::new(Arc::clone(&runtime.budgets), budget);
        cfg.caps.bind_pool(cap_pool).map_err(|_| Trap::CapFault)?;
        let world = Self::new_in_runtime_inner(
            runtime,
            Some(prealloc_domain_id),
            engine,
            budget,
            cfg.memory_size_log2,
            cfg.fuel_chunk,
            cfg.quantum,
            cfg.reserved_size_log2,
            cfg.module_digest,
            cfg.external_region,
            cfg.external_region_seed,
            cfg.external_region_page_map.as_deref(),
            jit_table_log2,
            &initial_jit_tables,
            cfg.hooks,
            cfg.caps,
            grants,
            &grant_aliases,
            &import_slot_rules,
            &empty_grants,
            &initial_slot_generations,
            &initial_grant_slots,
            cfg.held,
            linked,
        )?;
        world.set_durable_run(durable_run);
        world.set_wasm_freeze_unwind(wasm_freeze_unwind);
        if cfg.strict_powerbox {
            let mut pb = world.powerbox.lock_mut();
            pb.active = true;
            pb.strict = true;
        }
        if let Some(att) = attestation {
            world.domain.set_attestation(att);
        }
        if let Some(mem) = world.guest_mem_arc() {
            if let Some(ref pages) = init_pages {
                if !pages.dense_prots.is_empty() {
                    let page = mem.page_size();
                    let guard = temen_ir::module_null_guard();
                    for (idx, &prot) in pages.dense_prots.iter().enumerate() {
                        if prot == temen_kernel::PageProt::Rw {
                            let off = (idx as u64) * page;
                            if off >= guard && off < mem.window_size() {
                                let _ = mem.protect(off, page, temen_kernel::PageProt::Rw);
                            }
                        }
                    }
                }
            }
            if let Some(bytes) = init_mem {
                if !bytes.is_empty() {
                    let guard = temen_ir::module_null_guard();
                    let start = if guard > 0 && guard <= mem.window_size() {
                        guard as usize
                    } else {
                        0
                    };
                    if start < bytes.len() {
                        let end = bytes.len().min(mem.window_size() as usize);
                        if end > start {
                            // Best-effort seed of writable non-guard pages (skips RO data pages).
                            seed_writable_bytes(mem.as_ref(), start as u64, &bytes[start..end]);
                        }
                    }
                }
            }
            if let Some(pages) = init_pages {
                let page = mem.page_size();
                let guard = temen_ir::module_null_guard();
                for (off, prot, data) in pages.tail_pages {
                    if prot == temen_kernel::PageProt::None {
                        continue;
                    }
                    let _ = mem.map_anon(off, page, temen_kernel::PageProt::Rw);
                    if let Some(buf) = data {
                        let _ = mem.write_bytes(off, &buf);
                    }
                    if prot != temen_kernel::PageProt::Rw {
                        let _ = mem.protect(off, page, prot);
                    }
                }
                for (idx, prot) in pages.dense_prots.into_iter().enumerate() {
                    let off = (idx as u64) * page;
                    if off < guard || off >= mem.window_size() {
                        continue;
                    }
                    if prot != temen_kernel::PageProt::Rw {
                        let _ = mem.protect(off, page, prot);
                    }
                }
                for (win_off, region_off, len, writable, region) in pages.premap_regions {
                    let backing: Arc<dyn temen_kernel::SharedBacking> = region;
                    let _ = mem.map_region(win_off, region_off, len, writable, backing);
                }
                let declared = world.image().initial_mem_bytes;
                let grown = mem.tail_anon_bytes(declared);
                if grown > 0 {
                    let _ = world.budgets.charge_mem(world.domain.budget, grown);
                    *world
                        .grown_mem_bytes
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = grown;
                }
            }
            if let Some(ref blob) = args_blob {
                if !blob.is_empty() {
                    let base = temen_ir::module_args_base();
                    mem.write_bytes(base, blob).map_err(|_| Trap::MemoryFault)?;
                }
            }
            let initial_runs = mem.page_runs().len() as u64;
            if initial_runs > 0 {
                let _ = world.runtime.host_caps.try_charge_maps(initial_runs);
            }
        }
        if let Some(ref blob) = args_blob {
            if let Some(obs) = world.runtime.observer() {
                obs.register_domain(&world, None, Some(blob));
            }
        }
        if let Some((reg, off, badge)) = initial_end_post {
            let lease = reg.acquire_post_lease().ok();
            world.set_end_post(Some((reg, off, badge, lease)));
        }
        for req in initial_svc_requests {
            let reply_w = world.runtime.alloc_waitable();
            if let Ok((_, slot)) =
                world
                    .serve
                    .enqueue(&world.waits, req.export_idx, req.op, req.args, reply_w)
            {
                *req.reply_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(slot);
            }
        }
        world.caps.bind_control(world.domain.id, world.ctl.clone());
        if let Some(cb) = on_created {
            cb(world.domain.id, world.ctl.clone());
        }
        Ok(world)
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
        Self::new_in_runtime_ex(
            runtime,
            engine,
            budget,
            size_override,
            fuel_chunk,
            quantum,
            reserved_size_log2,
            None,
            hooks,
            caps,
            grants,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_in_runtime_ex(
        runtime: Arc<Runtime>,
        engine: Engine,
        budget: BudgetId,
        size_override: Option<u8>,
        fuel_chunk: u64,
        quantum: u32,
        reserved_size_log2: Option<u8>,
        module_digest: Option<[u8; 32]>,
        hooks: Arc<dyn LifecycleHooks>,
        caps: Arc<dyn CapHandler>,
        grants: Vec<(String, CapEntry)>,
    ) -> Result<Arc<DomainWorld>, Trap> {
        Self::new_in_runtime_with_region(
            runtime,
            engine,
            budget,
            size_override,
            fuel_chunk,
            quantum,
            reserved_size_log2,
            module_digest,
            None,
            hooks,
            caps,
            grants,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_in_runtime_with_region(
        runtime: Arc<Runtime>,
        engine: Engine,
        budget: BudgetId,
        size_override: Option<u8>,
        fuel_chunk: u64,
        quantum: u32,
        reserved_size_log2: Option<u8>,
        module_digest: Option<[u8; 32]>,
        external_region: Option<Arc<temen_mem::Region>>,
        hooks: Arc<dyn LifecycleHooks>,
        caps: Arc<dyn CapHandler>,
        grants: Vec<(String, CapEntry)>,
    ) -> Result<Arc<DomainWorld>, Trap> {
        Self::new_in_runtime_full(
            runtime,
            engine,
            budget,
            size_override,
            fuel_chunk,
            quantum,
            reserved_size_log2,
            module_digest,
            external_region,
            hooks,
            caps,
            grants,
            &[],
            &[],
            &[],
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_in_runtime_full(
        runtime: Arc<Runtime>,
        engine: Engine,
        budget: BudgetId,
        size_override: Option<u8>,
        fuel_chunk: u64,
        quantum: u32,
        reserved_size_log2: Option<u8>,
        module_digest: Option<[u8; 32]>,
        external_region: Option<Arc<temen_mem::Region>>,
        hooks: Arc<dyn LifecycleHooks>,
        caps: Arc<dyn CapHandler>,
        grants: Vec<(String, CapEntry)>,
        grant_aliases: &[(String, String)],
        import_slot_rules: &[Option<crate::ImportSlotRule>],
        empty_grants: &[String],
        linked: Option<crate::pic_link::LinkedDomainSeed>,
    ) -> Result<Arc<DomainWorld>, Trap> {
        Self::new_in_runtime_inner(
            runtime,
            None,
            engine,
            budget,
            size_override,
            fuel_chunk,
            quantum,
            reserved_size_log2,
            module_digest,
            external_region,
            true,
            None,
            0,
            &[],
            hooks,
            caps,
            grants,
            grant_aliases,
            import_slot_rules,
            empty_grants,
            &[],
            &[],
            false,
            linked,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_in_runtime_inner(
        runtime: Arc<Runtime>,
        prealloc_domain_id: Option<temen_kernel::DomainId>,
        engine: Engine,
        budget: BudgetId,
        size_override: Option<u8>,
        fuel_chunk: u64,
        quantum: u32,
        reserved_size_log2: Option<u8>,
        module_digest: Option<[u8; 32]>,
        external_region: Option<Arc<temen_mem::Region>>,
        external_region_seed: bool,
        external_region_page_map: Option<&[(u64, u8)]>,
        jit_table_log2: u8,
        initial_jit_tables: &[temen_snapshot::runtime::JitTableSnap],
        hooks: Arc<dyn LifecycleHooks>,
        caps: Arc<dyn CapHandler>,
        grants: Vec<(String, CapEntry)>,
        grant_aliases: &[(String, String)],
        import_slot_rules: &[Option<crate::ImportSlotRule>],
        empty_grants: &[String],
        initial_slot_generations: &[u32],
        initial_grant_slots: &[u32],
        held: bool,
        mut linked: Option<crate::pic_link::LinkedDomainSeed>,
    ) -> Result<Arc<DomainWorld>, Trap> {
        let metered = runtime
            .budgets
            .remaining(budget)
            .is_some_and(|l| l.fuel != u64::MAX);

        let effective_imports_len = linked
            .as_ref()
            .map_or_else(|| engine.imports().len(), |s| s.merged_imports.len());
        let mut powerbox = if initial_slot_generations.is_empty() {
            Powerbox::new(effective_imports_len)
        } else {
            Powerbox::from_generations(effective_imports_len, initial_slot_generations)
        };
        if !initial_slot_generations.is_empty() && initial_grant_slots.len() == grants.len() {
            for ((name, entry), &slot) in grants.into_iter().zip(initial_grant_slots.iter()) {
                powerbox
                    .pin_at(slot as usize, entry, Some(&name))
                    .map_err(|_| Trap::CapFault)?;
            }
        } else {
            for (name, entry) in grants {
                powerbox
                    .insert(entry, Some(&name))
                    .map_err(|_| Trap::CapFault)?;
            }
        }
        powerbox.apply_aliases(grant_aliases);
        powerbox.empty_grants.extend(empty_grants.iter().cloned());

        let mut bytecode_mem = None;
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        let mut kernel_mem = None;
        let mut initial_mem_bytes = 0u64;
        let mut va_pool_charge = 0u64;
        let is_child = match prealloc_domain_id {
            Some(id) => id != temen_kernel::DomainId(0),
            None => runtime.has_domains(),
        };
        let charge_child_va = is_child || held;

        let linked_mem_log2 = linked.as_ref().and_then(|s| s.memory_size_log2);
        match &engine {
            Engine::Bytecode(code) => {
                let effective_log2 = size_override.or_else(|| {
                    if linked.is_some() {
                        linked_mem_log2
                    } else {
                        code.memory_size_log2
                    }
                });
                if let Some(size_log2) = effective_log2 {
                    let bytes = 1u64
                        .checked_shl(u32::from(size_log2))
                        .ok_or(Trap::MemoryFault)?;
                    if !runtime.budgets.charge_mem(budget, bytes) {
                        return Err(Trap::MemoryFault);
                    }
                    initial_mem_bytes = bytes;
                    let res_log2 = reserved_size_log2.unwrap_or(size_log2).max(size_log2);
                    if charge_child_va {
                        let reserved = 1u64.checked_shl(u32::from(res_log2)).ok_or_else(|| {
                            runtime.budgets.refund_mem(budget, bytes);
                            Trap::MemoryFault
                        })?;
                        if !temen_mem::va_pool::try_take(reserved, true) {
                            runtime.budgets.refund_mem(budget, bytes);
                            return Err(Trap::MemoryFault);
                        }
                        va_pool_charge = reserved;
                    }
                    let is_root_ext = external_region.is_some();
                    let region = match external_region {
                        Some(r) => Some(r),
                        None if is_child => match runtime.child_window() {
                            Some(make) => match make(size_log2) {
                                Some(r) => Some(r),
                                None => {
                                    temen_mem::va_pool::give(va_pool_charge);
                                    runtime.budgets.refund_mem(budget, bytes);
                                    return Err(Trap::MemoryFault);
                                }
                            },
                            None => None,
                        },
                        None => None,
                    };
                    let linked_bc_data: Option<Vec<temen_bytecode::compile::InitialData>> =
                        linked.as_ref().map(|s| {
                            s.initial_data
                                .iter()
                                .map(|d| temen_bytecode::compile::InitialData {
                                    offset: d.offset,
                                    readonly: d.readonly,
                                    bytes: d.bytes.clone(),
                                })
                                .collect()
                        });
                    let seed_data: &[temen_bytecode::compile::InitialData] =
                        linked_bc_data.as_deref().unwrap_or(&code.initial_data);
                    let mem_res = match region {
                        Some(region) => BytecodeMem::new_over_region_with_opts(
                            region,
                            size_log2,
                            res_log2,
                            seed_data,
                            if is_root_ext {
                                external_region_seed
                            } else {
                                true
                            },
                            if is_root_ext {
                                external_region_page_map
                            } else {
                                None
                            },
                        ),
                        None => BytecodeMem::new(size_log2, res_log2, seed_data),
                    };
                    match mem_res {
                        Ok(m) => {
                            bytecode_mem = Some(m);
                        }
                        Err(t) => {
                            temen_mem::va_pool::give(va_pool_charge);
                            runtime.budgets.refund_mem(budget, bytes);
                            return Err(t);
                        }
                    }
                }
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(compiled) => {
                let _ = (
                    external_region,
                    external_region_seed,
                    external_region_page_map,
                );
                let effective_log2 = size_override.or_else(|| {
                    if linked.is_some() {
                        linked_mem_log2
                    } else {
                        compiled.memory_size_log2
                    }
                });
                if let Some(size_log2) = effective_log2 {
                    let bytes = 1u64
                        .checked_shl(u32::from(size_log2))
                        .ok_or(Trap::MemoryFault)?;
                    if !runtime.budgets.charge_mem(budget, bytes) {
                        return Err(Trap::MemoryFault);
                    }
                    initial_mem_bytes = bytes;
                    let min_res_log2 = if compiled.min_reserved > 0 {
                        compiled.min_reserved.trailing_zeros() as u8
                    } else {
                        0
                    };
                    let res_log2 = reserved_size_log2
                        .unwrap_or(size_log2)
                        .max(size_log2)
                        .max(min_res_log2);
                    if charge_child_va {
                        let reserved = 1u64.checked_shl(u32::from(res_log2)).ok_or_else(|| {
                            runtime.budgets.refund_mem(budget, bytes);
                            Trap::MemoryFault
                        })?;
                        if !temen_mem::va_pool::try_take(reserved, true) {
                            runtime.budgets.refund_mem(budget, bytes);
                            return Err(Trap::MemoryFault);
                        }
                        va_pool_charge = reserved;
                    }
                    let linked_k_data: Option<Vec<temen_jit::kernel_engine::KernelInitialData>> =
                        linked.as_ref().map(|s| {
                            s.initial_data
                                .iter()
                                .map(|d| temen_jit::kernel_engine::KernelInitialData {
                                    offset: d.offset,
                                    readonly: d.readonly,
                                    bytes: d.bytes.clone(),
                                })
                                .collect()
                        });
                    let seed_data: &[temen_jit::kernel_engine::KernelInitialData] =
                        linked_k_data.as_deref().unwrap_or(&compiled.initial_data);
                    let Some(kmem) = temen_jit::kernel_engine::KernelMemory::try_new_growable(
                        size_log2, res_log2, seed_data,
                    ) else {
                        temen_mem::va_pool::give(va_pool_charge);
                        runtime.budgets.refund_mem(budget, bytes);
                        return Err(Trap::MemoryFault);
                    };
                    kernel_mem = Some(kmem);
                } else {
                    kernel_mem = Some(temen_jit::kernel_engine::KernelMemory::empty());
                }
            }
        }

        if !runtime.budgets.charge_tasks(budget, 1) {
            temen_mem::va_pool::give(va_pool_charge);
            runtime.budgets.refund_mem(budget, initial_mem_bytes);
            return Err(Trap::ThreadFault);
        }

        // Bind imports after budget admission so `-ENOMEM` precedes `-ENOENT` (#2864),
        // refunding all budget charges on refusal.
        if !caps.handles_external_powerbox() {
            let bind_res = if let Some(ref s) = linked {
                powerbox.bind_imports_with_rules_from(
                    &s.merged_imports,
                    &s.merged_types,
                    import_slot_rules,
                )
            } else {
                powerbox.bind_imports_with_rules(&engine, import_slot_rules)
            };
            if let Err(missing) = bind_res {
                temen_mem::va_pool::give(va_pool_charge);
                runtime.budgets.refund_tasks(budget, 1);
                runtime.budgets.refund_mem(budget, initial_mem_bytes);
                let target = if is_child { "a child" } else { "the run" };
                runtime.record_note(format!(
                    "refused {target}: no grant satisfies its import `{missing}`"
                ));
                return Err(Trap::CapFault);
            }
        }

        let domain_id = prealloc_domain_id.unwrap_or_else(|| runtime.alloc_domain_id());
        let domain = Domain::new(domain_id, budget, hooks);
        runtime.register_domain(&domain);
        let waits = Arc::clone(&runtime.waits);
        let budgets = Arc::clone(&runtime.budgets);
        let ctl = DomainControl::new(Arc::clone(&domain), Arc::clone(&waits));
        let serve = ServeQueue::new(runtime.alloc_waitable());
        let mem_space = runtime.alloc_mem_space();
        let domain_mem_log2 = size_override.or_else(|| {
            if linked.is_some() {
                linked_mem_log2
            } else {
                engine.memory_size_log2()
            }
        });
        let mut jit_state = if !initial_jit_tables.is_empty() {
            match DomainJitState::restore_from_snapshot(
                &engine,
                jit_table_log2,
                initial_jit_tables,
                None,
            ) {
                Ok(s) => s,
                Err(_) => {
                    runtime.unregister_domain(domain_id);
                    runtime.budgets.refund_tasks(budget, 1);
                    runtime.budgets.refund_mem(budget, initial_mem_bytes);
                    return Err(Trap::Malformed);
                }
            }
        } else {
            let mut s = DomainJitState::empty();
            if jit_table_log2 > 0 {
                s.table_log2 = jit_table_log2.min(temen_ir::MAX_TABLE_LOG2);
            }
            s
        };
        if let Some(ref mut s) = linked {
            if let Some(tbl) = s.bytecode_fn_table.take() {
                jit_state.base_unit_count = tbl.linked_count().max(1) as u32;
                jit_state.bytecode_fn_table = Some(tbl);
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            if let Some(tbl) = s.kernel_fn_table.take() {
                jit_state.base_unit_count = tbl.linked_count().max(1) as u32;
                jit_state.kernel_fn_table = Some(tbl);
            }
        }
        if let Err(t) = bind_staged_jit_grants(
            &mut powerbox,
            &engine,
            domain_mem_log2,
            &mut jit_state,
            runtime.jit_wasm_emitter(),
        ) {
            runtime.unregister_domain(domain_id);
            runtime.budgets.refund_tasks(budget, 1);
            runtime.budgets.refund_mem(budget, initial_mem_bytes);
            return Err(t);
        }
        if jit_state.table_log2 > 0 || !jit_state.tables.is_empty() {
            jit_state.ensure_fn_table(&engine);
        }

        let (override_imports, override_types) = match linked {
            Some(s) => (Some(s.merged_imports), Some(s.merged_types)),
            None => (None, None),
        };
        let image = DomainImage::new(
            engine,
            bytecode_mem,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            kernel_mem,
            initial_mem_bytes,
            override_imports,
            override_types,
        );

        let has_external_powerbox = caps.handles_external_powerbox();
        let has_bytecode_fn_table = jit_state.bytecode_fn_table.is_some();
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        let has_kernel_fn_table = jit_state.kernel_fn_table.is_some();
        let never_park_mask = image.never_park_mask;
        let observe_stats = runtime
            .observer()
            .map(|_| Arc::new(crate::observe::DomainStats::default()));
        let child_freeze_waitable = runtime.alloc_waitable();
        let budget_ref = BudgetTree::hold(&budgets, domain.budget);
        let world = Arc::new(DomainWorld {
            runtime,
            domain,
            waits,
            budgets,
            budget_ref: Mutex::new(budget_ref),
            ctl,
            serve,
            image: RwLock::new(Arc::new(image)),
            image_epoch: AtomicU64::new(0),
            never_park_mask: AtomicU64::new(never_park_mask),
            active_entry_func: AtomicU32::new(0),
            module_digest,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            pending_exec_entry: Mutex::new(None),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            pending_fork: Mutex::new(None),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            pending_clone_caller: Mutex::new(None),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            cached_kernel_bridge: Mutex::new(None),
            mem_space,
            caps,
            has_external_powerbox,
            powerbox: EpochLock::new(powerbox),
            jit: RwLock::new(jit_state),
            has_bytecode_fn_table: AtomicBool::new(has_bytecode_fn_table),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            has_kernel_fn_table: AtomicBool::new(has_kernel_fn_table),
            pending_live_calls: Mutex::new(HashMap::new()),
            pending_passive: Mutex::new(HashMap::new()),
            passive: std::sync::OnceLock::new(),
            join_waitable: Mutex::new(None),
            end_post: Mutex::new(None),
            root_exit: Mutex::new(None),
            join_exit: Mutex::new(None),
            keep_alive_on_root_return: AtomicBool::new(false),
            pager: Mutex::new(None),
            has_pager: AtomicBool::new(false),
            page_sinks: Mutex::new(HashMap::new()),
            cleaned: Mutex::new(false),
            va_pool_charge,
            fuel_chunk: fuel_chunk.max(1),
            quantum: quantum.max(1),
            reserved_size_log2,
            metered,
            durable_run: std::sync::atomic::AtomicU8::new(0),
            wasm_freeze_unwind: AtomicBool::new(false),
            freeze_authorized: AtomicBool::new(false),
            frame_freezing: AtomicBool::new(false),
            next_carrier: AtomicU32::new(1),
            fibers: FiberRecordSlab::new(),
            timed_parked_fibers: AtomicUsize::new(0),
            fiber_exec_pool: Mutex::new(Vec::new()),
            threads: Mutex::new(ThreadTable::new()),
            backed_mappings: Mutex::new(Vec::new()),
            cut_regions: Mutex::new(Vec::new()),
            cut_pipes: Mutex::new(Vec::new()),
            durable_threads: Mutex::new(Vec::new()),
            durable_handlers: Mutex::new(Vec::new()),
            svc_notify_post: Mutex::new(None),
            fiber_notify_post: Mutex::new(None),
            restored_serves: Mutex::new(Vec::new()),
            captured_frames: Mutex::new(Vec::new()),
            frozen_root_tls: Mutex::new(None),
            detached_children: Mutex::new(Vec::new()),
            fork_twins: Mutex::new(Vec::new()),
            active_serve_reqs: Mutex::new(HashMap::new()),
            serve_twins: Mutex::new(HashMap::new()),
            captured_snapshot: Mutex::new(None),
            pre_finish_powerbox: Mutex::new(None),
            orphan_children_at_freeze: Mutex::new(Vec::new()),
            trap_backtrace: Mutex::new(Vec::new()),
            trap_fiber: Mutex::new(None),
            fault_addr: Mutex::new(None),
            grown_mem_bytes: Mutex::new(0),
            os_threads: OsThreadPool::new(),
            held: held.then(|| Arc::new(HeldGate::new())),
            active_held_targets: Mutex::new(Vec::new()),
            foreign_ctx_slots: AtomicU64::new(0),
            parallel_tier_info: Mutex::new(None),
            observe_stats,
            child_freeze: Mutex::new(ChildFreezeState::new(child_freeze_waitable)),
            child_freeze_cv: Condvar::new(),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            parked_serve_handlers: Mutex::new(HashMap::new()),
        });
        world.runtime.register_world(&world);
        if let Some(obs) = world.runtime.observer() {
            obs.register_domain(&world, None, None);
        }
        Ok(world)
    }

    /// Construct a [`DomainWorld`] from a pre-minted `Domain`, `DomainImage`, and `Powerbox`
    /// (used by `fork`, `pspawn`, and `thaw` after task/mem budgets were already charged).
    #[allow(clippy::too_many_arguments, unused_mut)]
    pub(crate) fn from_prepared(
        runtime: Arc<Runtime>,
        domain: Arc<Domain>,
        ctl: DomainControl,
        mut image: DomainImage,
        mut powerbox: Powerbox,
        fuel_chunk: u64,
        quantum: u32,
        reserved_size_log2: Option<u8>,
        caps: Arc<dyn CapHandler>,
        module_digest_override: Option<[u8; 32]>,
    ) -> Arc<DomainWorld> {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if matches!(image.engine, Engine::Cranelift(_)) && image.kernel_mem.is_none() {
            image.kernel_mem = Some(temen_jit::kernel_engine::KernelMemory::empty());
        }
        let domain_mem_log2 = image.engine.memory_size_log2();
        let mut jit_state = DomainJitState::empty();
        let _ = bind_staged_jit_grants(
            &mut powerbox,
            &image.engine,
            domain_mem_log2,
            &mut jit_state,
            runtime.jit_wasm_emitter(),
        );
        let metered = runtime
            .budgets
            .remaining(domain.budget)
            .is_some_and(|l| l.fuel != u64::MAX);
        let waits = Arc::clone(&runtime.waits);
        let budgets = Arc::clone(&runtime.budgets);
        let serve = ServeQueue::new(runtime.alloc_waitable());
        let mem_space = runtime.alloc_mem_space();
        let has_external_powerbox = caps.handles_external_powerbox();
        let has_bytecode_fn_table = jit_state.bytecode_fn_table.is_some();
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        let has_kernel_fn_table = jit_state.kernel_fn_table.is_some();
        let never_park_mask = image.never_park_mask;
        let module_digest = module_digest_override.or_else(|| {
            image
                .engine
                .source_module()
                .map(crate::durable::module_digest)
        });
        let observe_stats = runtime
            .observer()
            .map(|_| Arc::new(crate::observe::DomainStats::default()));
        let child_freeze_waitable = runtime.alloc_waitable();
        let budget_ref = BudgetTree::hold(&budgets, domain.budget);
        let world = Arc::new(DomainWorld {
            runtime,
            domain,
            waits,
            budgets,
            budget_ref: Mutex::new(budget_ref),
            ctl,
            serve,
            image: RwLock::new(Arc::new(image)),
            image_epoch: AtomicU64::new(0),
            never_park_mask: AtomicU64::new(never_park_mask),
            active_entry_func: AtomicU32::new(0),
            module_digest,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            pending_exec_entry: Mutex::new(None),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            pending_fork: Mutex::new(None),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            pending_clone_caller: Mutex::new(None),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            cached_kernel_bridge: Mutex::new(None),
            mem_space,
            caps,
            has_external_powerbox,
            powerbox: EpochLock::new(powerbox),
            jit: RwLock::new(jit_state),
            has_bytecode_fn_table: AtomicBool::new(has_bytecode_fn_table),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            has_kernel_fn_table: AtomicBool::new(has_kernel_fn_table),
            pending_live_calls: Mutex::new(HashMap::new()),
            pending_passive: Mutex::new(HashMap::new()),
            passive: std::sync::OnceLock::new(),
            join_waitable: Mutex::new(None),
            end_post: Mutex::new(None),
            root_exit: Mutex::new(None),
            join_exit: Mutex::new(None),
            keep_alive_on_root_return: AtomicBool::new(false),
            pager: Mutex::new(None),
            has_pager: AtomicBool::new(false),
            page_sinks: Mutex::new(HashMap::new()),
            cleaned: Mutex::new(false),
            va_pool_charge: 0,
            fuel_chunk: fuel_chunk.max(1),
            quantum: quantum.max(1),
            reserved_size_log2,
            metered,
            durable_run: std::sync::atomic::AtomicU8::new(0),
            wasm_freeze_unwind: AtomicBool::new(false),
            freeze_authorized: AtomicBool::new(false),
            frame_freezing: AtomicBool::new(false),
            next_carrier: AtomicU32::new(1),
            fibers: FiberRecordSlab::new(),
            timed_parked_fibers: AtomicUsize::new(0),
            fiber_exec_pool: Mutex::new(Vec::new()),
            threads: Mutex::new(ThreadTable::new()),
            backed_mappings: Mutex::new(Vec::new()),
            cut_regions: Mutex::new(Vec::new()),
            cut_pipes: Mutex::new(Vec::new()),
            durable_threads: Mutex::new(Vec::new()),
            durable_handlers: Mutex::new(Vec::new()),
            svc_notify_post: Mutex::new(None),
            fiber_notify_post: Mutex::new(None),
            restored_serves: Mutex::new(Vec::new()),
            captured_frames: Mutex::new(Vec::new()),
            frozen_root_tls: Mutex::new(None),
            detached_children: Mutex::new(Vec::new()),
            fork_twins: Mutex::new(Vec::new()),
            active_serve_reqs: Mutex::new(HashMap::new()),
            serve_twins: Mutex::new(HashMap::new()),
            captured_snapshot: Mutex::new(None),
            pre_finish_powerbox: Mutex::new(None),
            orphan_children_at_freeze: Mutex::new(Vec::new()),
            trap_backtrace: Mutex::new(Vec::new()),
            trap_fiber: Mutex::new(None),
            fault_addr: Mutex::new(None),
            grown_mem_bytes: Mutex::new(0),
            os_threads: OsThreadPool::new(),
            held: None,
            active_held_targets: Mutex::new(Vec::new()),
            foreign_ctx_slots: AtomicU64::new(0),
            parallel_tier_info: Mutex::new(None),
            observe_stats,
            child_freeze: Mutex::new(ChildFreezeState::new(child_freeze_waitable)),
            child_freeze_cv: Condvar::new(),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            parked_serve_handlers: Mutex::new(HashMap::new()),
        });
        world.runtime.register_world(&world);
        if let Some(obs) = world.runtime.observer() {
            obs.register_domain(&world, None, None);
        }
        world
    }

    /// Mark this newly constructed domain as a caller-driven passive library domain (`#3375`).
    pub(crate) fn set_passive(&self, policy: crate::powerbox::OfferPolicy) {
        let _ = self.passive.set(PassiveServeState {
            policy,
            busy: Arc::new(AtomicBool::new(false)),
        });
    }

    #[inline]
    pub(crate) fn is_freeze_authorized(&self) -> bool {
        self.freeze_authorized.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn latch_freeze_triggered(&self) {
        self.freeze_authorized.store(true, Ordering::Release);
    }

    /// Reserve a tracked OS thread slot if domain teardown has not closed `os_threads` (`#2881`).
    pub(crate) fn try_begin_os_spawn(&self) -> Option<OsSpawnGuard<'_>> {
        self.os_threads.try_begin_spawn()
    }

    pub(crate) fn set_durable_run(&self, durable: Option<bool>) {
        let v = match durable {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        };
        self.durable_run.store(v, Ordering::Release);
    }

    pub(crate) fn is_durable_run(&self) -> bool {
        match self.durable_run.load(Ordering::Acquire) {
            1 => false,
            2 => true,
            _ => self.is_freeze_authorized(),
        }
    }

    pub(crate) fn set_wasm_freeze_unwind(&self, enabled: bool) {
        self.wasm_freeze_unwind.store(enabled, Ordering::Release);
    }

    #[inline]
    pub(crate) fn wasm_freeze_unwind(&self) -> bool {
        self.wasm_freeze_unwind.load(Ordering::Acquire)
    }

    pub(crate) fn register_serve_twin(
        &self,
        pid: i32,
        twin: Arc<DomainWorld>,
        join_waitable: WaitableId,
    ) {
        let mut map = self.serve_twins.lock().unwrap_or_else(|e| e.into_inner());
        let parent = map.get(&pid).and_then(|st| st.parent());
        map.insert(
            pid,
            crate::powerbox::ServeTwin::Live {
                parent,
                world: twin,
                join_waitable,
            },
        );
    }

    pub(crate) fn abandon_serve_twin(&self, pid: i32) {
        self.serve_twins
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&pid);
    }

    pub(crate) fn try_reap_serve_twin(&self, pid: i32) -> Option<i64> {
        let mut map = self.serve_twins.lock().unwrap_or_else(|e| e.into_inner());
        let exit = match map.get(&pid) {
            Some(crate::powerbox::ServeTwin::Live { world, .. }) => world.child_join_exit()?,
            _ => return None,
        };
        map.remove(&pid);
        Some(crate::powerbox::reap_exit_status(&exit))
    }

    pub(crate) fn record_fault_addr(&self, addr: u64) {
        let mut g = self.fault_addr.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            *g = Some(addr);
        }
    }

    pub(crate) fn take_fault_addr(&self) -> Option<u64> {
        self.fault_addr
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    /// Record the first trap's symbolized backtrace for this domain (`-g` debug info, §5 W3).
    pub(crate) fn record_trap_backtrace(&self, frames: Vec<TrapFrameLoc>) {
        if frames.is_empty() {
            return;
        }
        let mut guard = self
            .trap_backtrace
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if guard.is_empty() {
            *guard = frames;
        }
    }

    /// Take any recorded trap backtrace for [`RunOutput`].
    pub(crate) fn take_trap_backtrace(&self) -> Vec<TrapFrameLoc> {
        std::mem::take(
            &mut *self
                .trap_backtrace
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        )
    }

    /// Record the first trapping guest fiber handle (`#3161`).
    pub(crate) fn record_trap_fiber(&self, fiber: i64) {
        let mut guard = self.trap_fiber.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(fiber);
        }
    }

    /// Take any recorded trapping guest fiber handle for [`RunOutput`].
    pub(crate) fn take_trap_fiber(&self) -> Option<i64> {
        self.trap_fiber
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    /// Capture the root domain's §22 guest-JIT unit tables and installed slots for [`RunOutput`].
    pub(crate) fn capture_jit_tables(&self) -> Box<[temen_snapshot::runtime::JitTableSnap]> {
        self.jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .capture_snapshot()
            .1
            .into_boxed_slice()
    }

    /// Symbolize `exec`'s call stack into [`TrapFrameLoc`] frames when `code` carries `-g` debug info.
    pub(crate) fn record_bytecode_trap_backtrace(&self, code: &Code, exec: &ExecState) {
        let Some(di) = code.debug_info.as_deref() else {
            return;
        };
        let pcs = exec.frames_ir(code);
        let mut frames = Vec::with_capacity(pcs.len());
        for pc in pcs {
            let func_name = di
                .func_names
                .iter()
                .find(|fn_info| fn_info.func == pc.func)
                .map(|fn_info| fn_info.name.clone());
            if let Some((file, line, col)) = temen_bytecode::debug::source_loc(di, pc) {
                frames.push(TrapFrameLoc {
                    func: pc.func,
                    func_name,
                    file: file.to_string(),
                    line,
                    col,
                });
            } else if func_name.is_some() {
                frames.push(TrapFrameLoc {
                    func: pc.func,
                    func_name,
                    file: String::new(),
                    line: 0,
                    col: 0,
                });
            }
        }
        self.record_trap_backtrace(frames);
    }

    /// Return this domain's mutable [`BytecodeFnTable`] if §22 Guest-JIT dispatch slots were
    /// reserved (`table_log2 > 0`) or PIC libraries were linked.
    #[inline]
    pub(crate) fn bytecode_fn_table(&self) -> Option<Arc<BytecodeFnTable>> {
        if !self.has_bytecode_fn_table.load(Ordering::Acquire) {
            return None;
        }
        self.jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .bytecode_fn_table
            .clone()
    }

    /// Replace `self.jit` and synchronize lock-free fn-table mirrors.
    pub(crate) fn replace_jit_state(&self, new_jit: DomainJitState) {
        let has_tbl = new_jit.bytecode_fn_table.is_some();
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        let has_ktbl = new_jit.kernel_fn_table.is_some();
        *self.jit.write().unwrap_or_else(|e| e.into_inner()) = new_jit;
        let _ = self.powerbox.lock_mut();
        self.has_bytecode_fn_table.store(has_tbl, Ordering::Release);
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        self.has_kernel_fn_table.store(has_ktbl, Ordering::Release);
    }

    /// Look up a compiled bytecode §22 unit by `unit_id >= 1`.
    pub(crate) fn bytecode_jit_unit(&self, unit_id: u32) -> Option<Arc<Code>> {
        let jit = self.jit.read().unwrap_or_else(|e| e.into_inner());
        jit.get_unit_by_id(unit_id)
            .and_then(|u| u.code.as_bytecode().cloned())
    }

    /// Resolve a compiled guest-JIT unit's `(unit_id, func_idx)` to its canonical dispatch-table
    /// slot for durable thread freeze/thaw (`#3108`).
    pub(crate) fn jit_unit_func_slot(&self, unit_id: u32, func_idx: u32) -> Option<u32> {
        self.jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .unit_func_slot(unit_id, func_idx)
    }

    /// Return this domain's mutable [`KernelFnTable`] if §22 Guest-JIT dispatch slots were
    /// reserved (`table_log2 > 0`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    #[inline]
    pub(crate) fn kernel_fn_table(&self) -> Option<Arc<temen_jit::kernel_engine::KernelFnTable>> {
        if !self.has_kernel_fn_table.load(Ordering::Acquire) {
            return None;
        }
        self.jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .kernel_fn_table
            .clone()
    }

    /// Return this domain's cached default [`KernelBridge`] (allocating once per domain and
    /// clearing on `finish_domain` to break the `Arc` cycle). Shared by `KernelFiber`, queued
    /// `run_cranelift_serve`, and §10.2 direct-handoff inline calls (`#2486`, `#2490`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    #[inline]
    pub(crate) fn cached_kernel_bridge(
        self: &Arc<Self>,
    ) -> Arc<dyn temen_jit::kernel_engine::KernelBridge> {
        let mut slot = self
            .cached_kernel_bridge
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Arc::clone(slot.get_or_insert_with(|| {
            Arc::new(crate::cranelift::CraneliftBridge::new(Arc::clone(self)))
        }))
    }

    /// True if export handler `func_idx` in this domain's current image is statically proven
    /// never to park (for §10.2 direct handoff, `#2490` / `#2852`).
    #[inline]
    pub(crate) fn handler_never_parks(&self, func_idx: u32) -> bool {
        if func_idx < 64 {
            (self.never_park_mask.load(Ordering::Acquire) & (1u64 << func_idx)) != 0
        } else {
            self.image()
                .never_park_overflow
                .binary_search(&func_idx)
                .is_ok()
        }
    }

    /// True if this domain has a §2.2 demand pager attached.
    #[inline]
    pub(crate) fn has_pager(&self) -> bool {
        self.has_pager.load(Ordering::Acquire)
    }

    /// Look up a compiled Cranelift §22 unit by `unit_id >= 1`.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) fn cranelift_jit_unit(
        &self,
        unit_id: u32,
    ) -> Option<Arc<temen_jit::kernel_engine::CompiledKernelModule>> {
        let jit = self.jit.read().unwrap_or_else(|e| e.into_inner());
        jit.get_unit_by_id(unit_id)
            .and_then(|u| u.code.as_cranelift().cloned())
    }

    /// Allocate a fresh §22 [`RuntimeJitTable`] inside this domain bound to its own linear memory
    /// size (used when re-granting `cap_id::JIT` into a live §14 child via `Instantiator.grant`).
    pub(crate) fn alloc_jit_table(&self, config: JitGrantConfig) -> u32 {
        let eng = self.engine();
        let mem_log2 = self
            .guest_mem_arc()
            .map(|m| m.window_size().trailing_zeros() as u8)
            .or_else(|| eng.memory_size_log2());
        let mut jit = self.jit.write().unwrap_or_else(|e| e.into_inner());
        // Do not lazily allocate a new dispatch table on an already-running domain:
        // Cranelift entries bind `(fn_table_ptr, fn_table_mask)` in `KernelVmCtx` at startup,
        // so creating a late table would diverge between Bytecode and Cranelift (Invariant 9).
        // `compile`/`invoke`/`release`/`unit_info` work regardless; `install` uses any table
        // provisioned at spawn and returns `-ENOSPC` uniformly on every engine if none was.
        let idx = jit.tables.len() as u32;
        jit.tables.push(RuntimeJitTable::new(mem_log2, config));
        idx
    }

    /// Resolve guest linear address `addr` to its canonical `WaitKey::Futex` (routing through
    /// any aliased §13 `SharedRegion`'s canonical `MemSpaceId` + region offset).
    #[inline]
    pub(crate) fn futex_key(&self, addr: u64) -> WaitKey {
        let (space, offset) = match self.guest_mem_arc() {
            Some(mem) => mem.futex_key(addr, self.mem_space),
            None => (self.mem_space, addr),
        };
        WaitKey::Futex { space, offset }
    }

    /// True if root context has captured canonical `FrameSnap` frames (distinguishing an unwound
    /// child from one that returned normally under a freeze, `#2001`, `#3319`).
    #[cfg(feature = "cranelift")]
    pub(crate) fn has_unwound_root(&self) -> bool {
        self.captured_frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|cf| cf.kind == temen_snapshot::runtime::ContextFramesKind::Root)
    }

    /// Collect all live §14 child domains (`owned_children` union `detached_children`, deduped by
    /// `DomainId`) for freeze propagation and consistent-cut capture.
    pub(crate) fn live_child_domains(&self) -> Vec<Arc<DomainWorld>> {
        let mut out: Vec<Arc<DomainWorld>> = Vec::new();
        {
            let pb = self.powerbox.lock_read();
            for ch in &pb.owned_children {
                if !out.iter().any(|e| e.domain.id == ch.domain.id) {
                    out.push(Arc::clone(ch));
                }
            }
        }
        {
            let dc = self
                .detached_children
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for ch in dc.iter() {
                if !out.iter().any(|e| e.domain.id == ch.domain.id) {
                    out.push(Arc::clone(ch));
                }
            }
        }
        out
    }

    /// Return all live child domains and fork twins in the exact deterministic DFS pre-order used
    /// by both [`crate::durable::validate_durable_cut_with_internal_powerboxes`] and
    /// [`Self::capture_world_artifact_with_frames`] (`#3373`, Invariant #15):
    /// 1. Live joinable §14 children in ascending `ThreadTable` slot order;
    /// 2. Remaining live detached §14 children in `live_child_domains()` order;
    /// 3. Live fork twins in ascending `pid` order.
    pub(crate) fn ordered_live_cut_children(&self) -> Vec<Arc<DomainWorld>> {
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        {
            let tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
            for (_slot, entry) in tbl.table.live() {
                if let ChildSlot::Domain(ch) = entry {
                    seen.insert(ch.world.domain.id);
                    if ch.world.child_join_exit().is_none() {
                        out.push(Arc::clone(&ch.world));
                    }
                }
            }
        }
        for ch in self.live_child_domains() {
            if seen.insert(ch.domain.id) && ch.domain.terminal_exit().is_none() {
                out.push(ch);
            }
        }
        let mut live_twins: Vec<(i32, Arc<DomainWorld>)> = self
            .fork_twins
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(_, tw)| tw.domain.terminal_exit().is_none())
            .map(|(pid, tw)| (*pid, Arc::clone(tw)))
            .collect();
        live_twins.sort_by_key(|(pid, _)| *pid);
        for (_, tw) in live_twins {
            if seen.insert(tw.domain.id) {
                out.push(tw);
            }
        }
        out
    }

    /// If `ctx` has an in-flight outbound `PendingLiveCall::AwaitingReply` targeting a domain
    /// outside the freezing cut (`!target.is_frame_freezing() && !target.domain.is_freezing()`),
    /// return its `(reply_waitable, reply_slot)` for the `DrainingExternal` freeze barrier
    /// (`#3373`).
    pub(crate) fn in_flight_external_call(
        &self,
        ctx: ContextId,
    ) -> Option<(WaitableId, Arc<temen_kernel::SvcReplySlot>)> {
        let pending = self
            .pending_live_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match pending.get(&ctx) {
            Some(PendingLiveCall::AwaitingReply {
                target_world,
                reply_waitable,
                reply_slot,
                ..
            }) => {
                let same_runtime = Arc::ptr_eq(&target_world.runtime, &self.runtime);
                let target_freezing = same_runtime
                    && (target_world.is_frame_freezing()
                        || target_world.domain.poll_flags().contains(PollFlags::FREEZE));
                if !target_freezing {
                    Some((*reply_waitable, Arc::clone(reply_slot)))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Bounded two-phase `DrainingExternal` wait (`#3373`): wait up to
    /// `runtime.freeze_drain_timeout_ms()` for an already-in-flight external `LiveOffer` reply to
    /// arrive so the caller can consume `Ready`, advance PC past the call, and freeze cleanly.
    /// Returns `true` iff `reply_slot` is ready; `false` if the bound expired (caller freezes with
    /// the call still pending, causing `validate_durable_cut` to fail closed with `NonDurable`).
    pub(crate) fn drain_external_reply(
        &self,
        ctx: ContextId,
        reply_w: WaitableId,
        reply_slot: &Arc<temen_kernel::SvcReplySlot>,
    ) -> bool {
        if !reply_slot.is_pending() {
            return true;
        }
        let timeout_ms = self.runtime.freeze_drain_timeout_ms();
        if timeout_ms == 0 {
            return false;
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms);
            let key = WaitKey::Object(reply_w);
            let spec = WaiterSpec {
                domain: self.domain.id,
                ctx,
                kind: ContextKind::Root,
                interruptible: false,
            };
            while reply_slot.is_pending() {
                let pf = self.domain.poll_flags();
                if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                    return false;
                }
                let now = std::time::Instant::now();
                if now >= deadline {
                    return !reply_slot.is_pending();
                }
                match self.waits.register_object_checked(
                    key,
                    spec,
                    || {
                        let pf = self.domain.poll_flags();
                        reply_slot.is_pending()
                            && !pf.contains(PollFlags::ENDED)
                            && !pf.contains(PollFlags::KILL)
                    },
                    || false,
                ) {
                    RegisteredPark::Parked { slot, .. } => {
                        let _ = slot.wait_timeout_blocking(deadline.saturating_duration_since(now));
                        let _ = self.waits.cancel(key, ctx, WakeReason::Timeout);
                    }
                    RegisteredPark::Immediate(_) => {}
                    RegisteredPark::Paused
                    | RegisteredPark::Revoked
                    | RegisteredPark::Interrupted => return !reply_slot.is_pending(),
                }
            }
            !reply_slot.is_pending()
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = (ctx, reply_w);
            !reply_slot.is_pending()
        }
    }

    /// True if a host-captured `FrameSnap` freeze is active on this domain (`#3318`).
    #[inline]
    pub(crate) fn is_frame_freezing(&self) -> bool {
        self.frame_freezing.load(Ordering::Acquire)
    }

    /// Recursively propagate a `FrameSnap` freeze to all live child domains and fork twins,
    /// latching `frame_freezing` and waking any parked carriers/waiters.
    pub(crate) fn propagate_freeze_to_children(&self) {
        let mut children = self.live_child_domains();
        {
            let twins = self.fork_twins.lock().unwrap_or_else(|e| e.into_inner());
            for (_, tw) in twins.iter() {
                if !children.iter().any(|e| e.domain.id == tw.domain.id) {
                    children.push(Arc::clone(tw));
                }
            }
        }
        for ch in children {
            if ch.domain.terminal_exit().is_none() {
                ch.ctl.trigger_freeze();
                let _ = ch.trigger_frame_freeze();
                ch.waits
                    .wake_domain(ch.domain.id, WakeReason::Freeze, false);
            }
        }
    }

    /// Activate a host-captured `FrameSnap` freeze on an `Engine::Bytecode` or `Engine::Cranelift`
    /// domain. Keeps `PollFlags::FREEZE` set so sibling carriers stop at their very next
    /// safepoint, wakes all parked waiters, and propagates recursively to live children and fork
    /// twins (`#3318`, `#3319`).
    pub(crate) fn trigger_frame_freeze(&self) -> bool {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Engine::Cranelift(ref compiled) = self.image().engine {
            if compiled.source_module.is_none() {
                return false;
            }
        }
        let first = !self.frame_freezing.swap(true, Ordering::AcqRel);
        self.latch_freeze_triggered();
        self.ctl.trigger_freeze();
        self.waits
            .wake_domain(self.domain.id, WakeReason::Freeze, false);
        self.runtime.notify_pump();
        if first {
            self.propagate_freeze_to_children();
        }
        true
    }

    /// Return `(base_code, optional_fn_table)` for thawing or resuming a `FrameSnap`
    /// continuation (`#3319`, `#3374`), lazily compiling `source_module` and any §22 guest-JIT
    /// units once on `Engine::Cranelift`, or returning the direct bytecode image on `Engine::Bytecode`.
    pub(crate) fn thaw_bytecode_code_and_table(
        &self,
    ) -> Option<(Arc<temen_bytecode::Code>, Option<Arc<BytecodeFnTable>>)> {
        let base_code = Arc::clone(self.image().thaw_bytecode_code()?);
        let fn_table = {
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            {
                if matches!(self.image().engine, Engine::Cranelift(_)) {
                    if self.has_kernel_fn_table.load(Ordering::Acquire) {
                        self.jit
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .ensure_thaw_bytecode_fn_table(&base_code)
                    } else {
                        None
                    }
                } else {
                    self.bytecode_fn_table()
                }
            }
            #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
            {
                self.bytecode_fn_table()
            }
        };
        Some((base_code, fn_table))
    }

    /// Map a live [`ContextId`] in this domain to its canonical snapshot [`ContextFramesKind`]
    /// (`#3374`).
    pub(crate) fn ctx_to_frames_kind(
        &self,
        ctx: ContextId,
    ) -> Option<temen_snapshot::runtime::ContextFramesKind> {
        use temen_snapshot::runtime::ContextFramesKind;
        match self.domain.context_kind(ctx)? {
            ContextKind::Root => Some(ContextFramesKind::Root),
            ContextKind::Thread => {
                let dts = self
                    .durable_threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                dts.iter()
                    .find(|t| t.ctx == ctx)
                    .map(|t| ContextFramesKind::Thread(t.handle as u32))
            }
            ContextKind::GuestFiber => self
                .domain
                .fiber_slot_for_ctx(ctx)
                .map(ContextFramesKind::Fiber),
            ContextKind::ServeHandler(cid) => Some(ContextFramesKind::ServeHandler(cid.0)),
        }
    }

    /// Drain any thawed `ServeHandler` continuations staged in `self.restored_serves` (`#3374`).
    pub(crate) fn take_restored_serves(&self) -> Vec<ParkedBytecodeServe> {
        let mut g = self
            .restored_serves
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if g.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut *g)
        }
    }

    /// Resolve a §22 `Jit.invoke` unit's compiled Cranelift module from `(jit_handle, args)` for
    /// resumed hybrid-bytecode execution (`#3319`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) fn resolve_jit_code_unit(
        &self,
        _jit_handle: i32,
        args: &[i64],
    ) -> Option<Arc<temen_jit::kernel_engine::CompiledKernelModule>> {
        let code_h = (*args.first()?) as i32;
        let (table_idx, unit_idx) = {
            let pb = self.powerbox.lock_read();
            match pb.caps.get_live(code_h) {
                Some((
                    _,
                    crate::powerbox::CapEntry {
                        kind:
                            crate::powerbox::CapKind::Code(crate::powerbox::CodeCap::JitUnit {
                                table_idx,
                                unit_idx,
                            }),
                        ..
                    },
                )) => (*table_idx as usize, *unit_idx),
                _ => return None,
            }
        };
        let jit = self.jit.read().unwrap_or_else(|e| e.into_inner());
        let unit = jit
            .tables
            .get(table_idx)
            .and_then(|t| t.units.get(unit_idx as usize))
            .and_then(|u| u.as_ref())?;
        unit.code.as_cranelift().cloned()
    }

    /// Finalize host-captured Cranelift `TRAP_FREEZE` frames into a canonical
    /// [`temen_snapshot::runtime::ContextFramesSnap`] (`#3319`), resolving `unit_id` modules for
    /// completed `CapCall` / `fork` / `clone_caller` result injection.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) fn finalize_cranelift_frames(
        &self,
        captured: temen_jit::kernel_engine::KernelCapturedFrames,
        kind: temen_snapshot::runtime::ContextFramesKind,
        is_fiber: bool,
        cap_result_override: Option<&[i64]>,
    ) -> Result<temen_snapshot::runtime::ContextFramesSnap, &'static str> {
        let img = self.image();
        let compiled = match img.engine {
            Engine::Cranelift(ref c) => c,
            Engine::Bytecode(_) => return Err("not a Cranelift domain"),
        };
        let jit = self.jit.read().unwrap_or_else(|e| e.into_inner());
        captured.into_context_frames_snap(kind, is_fiber, cap_result_override, |uid| {
            if uid == 0 {
                compiled.source_module.as_deref()
            } else {
                let idx = uid.checked_sub(jit.base_unit_count)? as usize;
                let unit = jit.unit_registry.get(idx)?.as_ref()?;
                unit.code
                    .as_cranelift()
                    .and_then(|c| c.source_module.as_deref())
            }
        })
    }

    /// If `PollFlags::FREEZE` is pending on this domain (e.g. triggered from inside a `CapHandler`
    /// call or concurrently from a host thread), latch `frame_freezing` immediately so sibling
    /// carriers quiesce at their next safepoint.
    pub(crate) fn maybe_activate_pending_freeze(&self) -> bool {
        if self.domain.poll_flags().contains(PollFlags::FREEZE) {
            self.trigger_frame_freeze()
        } else {
            false
        }
    }

    pub(crate) fn record_durable_thread(&self, rec: LiveDurableThread) {
        self.durable_threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(rec);
    }

    pub(crate) fn remove_durable_thread(&self, ctx: ContextId) {
        self.durable_threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|t| t.ctx != ctx);
    }

    pub(crate) fn record_frozen_serve_handler_full(&self, rec: FrozenServeHandler) {
        let mut handlers = self
            .durable_handlers
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !handlers.iter().any(|h| h.ticket == rec.ticket) {
            handlers.push(rec);
        }
    }

    pub(crate) fn record_frozen_serve_handler_from_req(
        &self,
        req: &temen_kernel::SvcRequest,
        func_idx: u32,
        tls: i64,
    ) {
        let replied = self
            .active_serve_reqs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&req.call_id)
            .is_some_and(|r| r.replied);
        self.record_frozen_serve_handler_full(FrozenServeHandler {
            ticket: req.call_id.0,
            func_idx,
            tls,
            export_idx: req.export_idx,
            op: req.op,
            caller_domain: req.caller_domain,
            replied,
        });
    }

    pub(crate) fn record_frozen_serve_handler_from_active(
        &self,
        call_id: temen_kernel::CallId,
        func_idx: u32,
        tls: i64,
    ) {
        let (export_idx, op, caller_domain, replied) = {
            let active = self
                .active_serve_reqs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(r) = active.get(&call_id) {
                (r.export_idx, r.op, r.caller_domain, r.replied)
            } else {
                (0, 0, None, false)
            }
        };
        self.record_frozen_serve_handler_full(FrozenServeHandler {
            ticket: call_id.0,
            func_idx,
            tls,
            export_idx,
            op,
            caller_domain,
            replied,
        });
    }

    pub(crate) fn record_detached_child(&self, child: Arc<DomainWorld>) {
        let mut g = self
            .detached_children
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        g.retain(|c| c.domain.terminal_exit().is_none());
        if child.domain.terminal_exit().is_none() {
            g.push(child);
        }
    }

    pub(crate) fn record_fork_twin(&self, pid: i32, twin: Arc<DomainWorld>) {
        self.fork_twins
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((pid, twin));
    }

    pub(crate) fn collect_twin_traps(&self) -> Vec<(i32, Trap)> {
        fn walk(world: &DomainWorld, out: &mut Vec<(i32, Trap)>) {
            let twins: Vec<(i32, Arc<DomainWorld>)> = world
                .fork_twins
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            for (pid, tw) in twins {
                if let Some(ContextExit::Trapped(t)) = tw.domain.terminal_exit() {
                    if !matches!(t, Trap::Exit(_)) {
                        out.push((pid, t));
                    }
                }
                walk(&tw, out);
            }
        }
        let mut out = Vec::new();
        walk(self, &mut out);
        out
    }

    /// Register a cut-internal `SharedRegion` for durable snapshot capture (`#2533` / `#2628`).
    pub fn register_cut_region(&self, region: temen_snapshot::runtime::RegionSnap) -> u32 {
        let mut regs = self.cut_regions.lock().unwrap_or_else(|e| e.into_inner());
        let idx = regs.len() as u32;
        regs.push(region);
        idx
    }

    /// Record a `BackedMapping` associating guest window pages with a cut `SharedRegion` (`#2628`).
    pub fn map_backed_region(&self, mapping: crate::durable::BackedMapping) {
        self.backed_mappings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(mapping);
    }

    /// Register a cut-internal pipe buffer for durable snapshot capture (`#2533`).
    pub fn register_cut_pipe(&self, pipe: temen_snapshot::runtime::PipeSnap) {
        self.cut_pipes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(pipe);
    }

    /// Snapshot the current backed-page mapping table (`#2628`).
    pub fn backed_mappings_snapshot(&self) -> Vec<crate::durable::BackedMapping> {
        self.backed_mappings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Snapshot cut-internal `SharedRegion`s and `Pipe` buffers (`#2533`).
    pub fn snapshot_cut_resources(
        &self,
    ) -> (
        Vec<temen_snapshot::runtime::RegionSnap>,
        Vec<temen_snapshot::runtime::PipeSnap>,
    ) {
        let regs = self
            .cut_regions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let pipes = self
            .cut_pipes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        (regs, pipes)
    }

    pub(crate) fn take_captured_snapshot(&self) -> Option<Vec<u8>> {
        self.captured_snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    pub(crate) fn take_final_powerbox_summary(&self) -> PowerboxSummary {
        let mut summary = self
            .pre_finish_powerbox
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_else(|| self.capture_powerbox_summary());
        for (slot, _, kind) in &mut summary.slots {
            if let PowerboxSlotKind::Budget {
                rt_id, used_mem, ..
            } = kind
            {
                if let Some(b) = self.budgets.node_snapshot_entry(BudgetId(*rt_id)) {
                    *used_mem = b.used_mem;
                    if let Some(entry) = summary.budget_usage.iter_mut().find(|(s, _, _)| s == slot)
                    {
                        entry.1 = b.used_mem;
                        entry.2 = b.used_tasks;
                    }
                }
            }
        }
        summary
    }

    pub(crate) fn capture_powerbox_summary(&self) -> PowerboxSummary {
        self.capture_powerbox_summary_inner(true)
    }

    pub(crate) fn capture_powerbox_summary_inner(&self, retain_regions: bool) -> PowerboxSummary {
        let pb = self.powerbox.lock_read();
        let slot_generations = pb.caps.generations();
        let mut live_slots = Vec::new();
        let mut shared_regions = Vec::new();
        let mut region_posts = Vec::new();
        let mut jit_codes = Vec::new();
        let mut budget_usage = Vec::new();
        let mut slots = Vec::new();
        for (slot, entry) in pb.caps.live() {
            let slot_u32 = slot as u32;
            let gen = slot_generations.get(slot).copied().unwrap_or(1);
            live_slots.push(slot_u32);
            match &entry.kind {
                CapKind::Instantiator => {
                    slots.push((slot_u32, gen, PowerboxSlotKind::Instantiator));
                }
                CapKind::DomainExit => {
                    slots.push((slot_u32, gen, PowerboxSlotKind::Exit));
                }
                CapKind::AddressSpace { base, size } => {
                    slots.push((
                        slot_u32,
                        gen,
                        PowerboxSlotKind::AddressSpace {
                            base: *base,
                            size: *size,
                        },
                    ));
                }
                CapKind::FreezeAuthority => {
                    slots.push((slot_u32, gen, PowerboxSlotKind::FreezeAuthority));
                }
                CapKind::Host { inner_handle, .. } => {
                    if entry.type_id == temen_ir::cap_id::STREAM {
                        let role = match *inner_handle {
                            crate::STD_HANDLE_STDIN => 0u8,
                            crate::STD_HANDLE_STDOUT => 1u8,
                            _ => 2u8,
                        };
                        slots.push((slot_u32, gen, PowerboxSlotKind::Stream { role }));
                    } else if entry.type_id == temen_ir::cap_id::EXIT {
                        slots.push((slot_u32, gen, PowerboxSlotKind::Exit));
                    } else if entry.type_id == temen_ir::cap_id::CLOCK {
                        slots.push((slot_u32, gen, PowerboxSlotKind::Clock));
                    }
                }
                CapKind::Code(crate::powerbox::CodeCap::Module { engine: eng, .. }) => {
                    if let Some(m) = eng.source_module() {
                        slots.push((
                            slot_u32,
                            gen,
                            PowerboxSlotKind::Module {
                                digest: crate::durable::module_digest(m),
                            },
                        ));
                    }
                }
                CapKind::PipeEnd(end) => {
                    slots.push((
                        slot_u32,
                        gen,
                        PowerboxSlotKind::PipeEnd {
                            pipe_group: 0,
                            is_write: end.is_write(),
                        },
                    ));
                }
                CapKind::Jit { table_idx, .. } => {
                    slots.push((
                        slot_u32,
                        gen,
                        PowerboxSlotKind::JitTable {
                            table_idx: *table_idx,
                        },
                    ));
                }
                CapKind::SharedRegion { region: reg, .. } => {
                    if retain_regions {
                        shared_regions.push((slot_u32, gen, Arc::clone(reg)));
                        slots.push((
                            slot_u32,
                            gen,
                            PowerboxSlotKind::SharedRegion(Arc::clone(reg)),
                        ));
                    }
                }
                CapKind::RegionPost {
                    region, off, badge, ..
                } => {
                    if retain_regions {
                        region_posts.push((slot_u32, gen, Arc::clone(region), *off, *badge));
                        slots.push((
                            slot_u32,
                            gen,
                            PowerboxSlotKind::RegionPost {
                                region: Arc::clone(region),
                                off: *off,
                                badge: *badge,
                            },
                        ));
                    }
                }
                CapKind::Code(crate::powerbox::CodeCap::JitUnit {
                    table_idx,
                    unit_idx,
                }) => {
                    jit_codes.push((slot_u32, gen, *table_idx, *unit_idx));
                    slots.push((
                        slot_u32,
                        gen,
                        PowerboxSlotKind::JitCode {
                            table_idx: *table_idx,
                            unit_idx: *unit_idx,
                        },
                    ));
                }
                CapKind::Budget(bref) => {
                    let bid = bref.id();
                    if let Some(b) = self.budgets.node_snapshot_entry(bid) {
                        budget_usage.push((slot_u32, b.used_mem, b.used_tasks));
                        slots.push((
                            slot_u32,
                            gen,
                            PowerboxSlotKind::Budget {
                                rt_id: bid.0,
                                parent_rt_id: b.parent.map(|p| p.0),
                                mem: b.limits.mem,
                                fuel: b.limits.fuel,
                                tasks: b.limits.tasks,
                                lanes: b.limits.lanes,
                                used_mem: b.used_mem,
                            },
                        ));
                    } else {
                        budget_usage.push((slot_u32, 0, 0));
                    }
                }
                _ => {}
            }
        }
        let end_post = if retain_regions {
            self.end_post
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .map(|(r, off, badge, _)| (Arc::clone(r), *off, *badge))
        } else {
            None
        };
        PowerboxSummary {
            slot_generations,
            live_slots,
            shared_regions,
            region_posts,
            jit_codes,
            budget_usage,
            slots,
            end_post,
        }
    }

    /// Push one [`temen_snapshot::runtime::ContextFramesSnap`] into `self.captured_frames`,
    /// replacing any earlier entry with the same `kind`.
    pub(crate) fn push_captured_frame(&self, snap: temen_snapshot::runtime::ContextFramesSnap) {
        let mut frames = self
            .captured_frames
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = frames.iter_mut().find(|f| f.kind == snap.kind) {
            *slot = snap;
        } else {
            frames.push(snap);
        }
    }

    /// Capture one quiesced `Engine::Bytecode` [`CarrierTask`] (including any active nested
    /// `fiber_stack`, `serve_stack`, and `parked_serves`) into `self.captured_frames` (`#3318`).
    pub(crate) fn record_frozen_carrier_task(&self, task: &mut CarrierTask) {
        let img = self.image();
        #[allow(irrefutable_let_patterns)]
        let Engine::Bytecode(ref code) = img.engine
        else {
            return;
        };

        // 1. Unwind any running GuestFiber frames back into `self.fibers` (captured in
        //    `capture_world_artifact_with_frames`) and rewind each resumer's `cont.resume` per
        //    Invariant 7.
        while let Some(active) = task.fiber_stack.pop() {
            let fiber_exec = std::mem::replace(&mut task.exec, active.resumer_exec);
            self.fibers
                .with_handle_ctx_mut(active.handle, active.ctx, |rec| {
                    rec.exec = Some(fiber_exec);
                    rec.consumed = false;
                    let _ = self.take_fiber_parked(rec);
                });
            let _ = self.domain.suspend_fiber(active.handle);
            task.ctx = active.resumer_ctx;
            task.kind = active.resumer_kind;
            task.exec.rewind_for_reexec();
        }

        // 2. Unwind any active `ServeHandler` frames on `serve_stack` and capture them cleanly.
        while let Some(active) = task.serve_stack.pop() {
            let handler_exec = std::mem::replace(&mut task.exec, active.resumer_exec);
            let ticket = active.req.call_id.0;
            if let Ok(cf) = handler_exec.capture_frames(
                code,
                temen_snapshot::runtime::ContextFramesKind::ServeHandler(ticket),
            ) {
                self.push_captured_frame(cf);
                self.record_frozen_serve_handler_from_req(&active.req, active.func_idx, task.tls);
            }
            task.ctx = active.resumer_ctx;
            task.kind = active.resumer_kind;
            task.exec.rewind_for_reexec();
        }

        // 3. Capture any parked `ServeHandler`s owned by this serving carrier.
        for ps in &mut task.parked_serves {
            let ticket = ps
                .req
                .as_ref()
                .map_or(ps.handler_ctx.0 as u64, |r| r.call_id.0);
            if let Some(ref mut hexec) = ps.exec {
                match ps.park_kind {
                    ParkKind::Futex | ParkKind::CapCall => hexec.rewind_for_reexec(),
                    ParkKind::CapFutex { .. } => {
                        hexec.deliver_results(&[i64::from(WAIT_OK)]);
                    }
                    ParkKind::Reexec | ParkKind::ServeWait | ParkKind::PageFault { .. } => {}
                }
                if let Ok(cf) = hexec.capture_frames(
                    code,
                    temen_snapshot::runtime::ContextFramesKind::ServeHandler(ticket),
                ) {
                    self.push_captured_frame(cf);
                    if let Some(ref req) = ps.req {
                        self.record_frozen_serve_handler_from_req(req, ps.func_idx, task.tls);
                    } else {
                        self.record_frozen_serve_handler_from_active(
                            temen_kernel::CallId(ticket),
                            ps.func_idx,
                            task.tls,
                        );
                    }
                }
            }
        }

        // 4. Capture the host-level Root or Thread context.
        if !task.exec.has_frames() {
            return;
        }
        if let Some(slot) = task.thread_slot {
            let handle = {
                let mut dts = self
                    .durable_threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(rec) = dts.iter_mut().find(|t| t.ctx == task.ctx) {
                    rec.tls = task.tls;
                    Some(rec.handle)
                } else {
                    let tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
                    let h = tbl.table.handle(slot as usize);
                    (h >= 0).then_some(h)
                }
            };
            if let Some(h) = handle {
                if let Ok(cf) = task.exec.capture_frames(
                    code,
                    temen_snapshot::runtime::ContextFramesKind::Thread(h as u32),
                ) {
                    self.push_captured_frame(cf);
                }
            }
        } else {
            *self
                .frozen_root_tls
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(task.tls);
            if let Ok(cf) = task
                .exec
                .capture_frames(code, temen_snapshot::runtime::ContextFramesKind::Root)
            {
                self.push_captured_frame(cf);
            }
        }
    }

    /// Canonical single quiesced capture + encode entry point shared by all 5 runtime drivers
    /// (`run_entry`, `CoopPump`, `ParallelRun`, `DomainSession`, `RuntimeDebugSession`) (`#3318`).
    pub(crate) fn quiesce_and_capture(
        &self,
        root_tls: i64,
    ) -> Result<Vec<u8>, temen_snapshot::runtime::RuntimeSnapshotError> {
        self.quiesce_and_capture_with_frames(root_tls, &HashMap::new(), &[])
    }

    /// Non-destructive twin of [`Self::quiesce_and_capture`] accepting caller-supplied per-domain
    /// `ContextFramesSnap`s and optional internal checkpoint [`Powerbox`] references (used by
    /// [`crate::debug::RuntimeDebugSession::freeze_artifact`] so live debug state is never mutated).
    pub(crate) fn quiesce_and_capture_with_frames(
        &self,
        root_tls: i64,
        extra: &HashMap<temen_kernel::DomainId, ExtraDomainFrames>,
        extra_pbs: &[&crate::powerbox::Powerbox],
    ) -> Result<Vec<u8>, temen_snapshot::runtime::RuntimeSnapshotError> {
        let art = self.quiesce_and_capture_artifact_with_options(
            root_tls,
            extra,
            extra_pbs,
            crate::durable::CutValidateOptions::default(),
        )?;
        Ok(crate::durable::encode_captured(&art))
    }

    /// Canonical quiesced capture returning the structured [`RuntimeArtifact`] with configurable
    /// cut-validation options (`#3548`).
    pub(crate) fn quiesce_and_capture_artifact_with_options(
        &self,
        root_tls: i64,
        extra: &HashMap<temen_kernel::DomainId, ExtraDomainFrames>,
        extra_pbs: &[&crate::powerbox::Powerbox],
        opts: crate::durable::CutValidateOptions,
    ) -> Result<
        temen_snapshot::runtime::RuntimeArtifact,
        temen_snapshot::runtime::RuntimeSnapshotError,
    > {
        let cut_plan = crate::durable::validate_durable_cut_with_options(self, extra_pbs, opts)?;
        let effective_tls = extra
            .get(&self.domain.id)
            .and_then(|e| e.root_tls)
            .or_else(|| {
                *self
                    .frozen_root_tls
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
            })
            .unwrap_or(root_tls);
        let mut cut_regions = Vec::new();
        let mut region_id_to_idx = std::collections::BTreeMap::new();
        for (pw_world, _) in &cut_plan.passive_domains {
            crate::durable::collect_world_regions(
                pw_world,
                &mut cut_regions,
                &mut region_id_to_idx,
                &cut_plan.revoked_region_ids,
            );
        }
        let mut art = self.capture_world_artifact_with_frames(
            effective_tls,
            extra,
            &mut cut_regions,
            &mut region_id_to_idx,
            &cut_plan,
            true,
        );
        let remapped_root = BudgetId(cut_plan.remap_budget(self.domain.budget));
        if remapped_root != BudgetId::ROOT {
            crate::durable::reroot_artifact_budgets(&mut art, remapped_root);
        }
        Ok(art)
    }

    /// Pause or unpause this domain and every live descendant child / fork twin (`#3548`).
    pub(crate) fn set_paused_subtree(&self, paused: bool) {
        self.ctl.set_paused(paused);
        for ch in self.ordered_live_cut_children() {
            if ch.domain.terminal_exit().is_none() {
                ch.set_paused_subtree(paused);
            }
        }
        self.runtime.notify_pump();
    }

    /// Clear `frame_freezing`, `PollFlags::FREEZE`, and captured frame buffers across this domain
    /// and its live descendants after a `FREEZE_LIVE_CHECKPOINT` (`#3548`).
    pub(crate) fn clear_frame_freeze_subtree(&self) {
        self.frame_freezing.store(false, Ordering::Release);
        self.ctl.clear_freeze();
        self.captured_frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        *self
            .frozen_root_tls
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        for ch in self.ordered_live_cut_children() {
            if ch.domain.terminal_exit().is_none() {
                ch.clear_frame_freeze_subtree();
            }
        }
    }

    /// True if a parent-initiated `Instantiator.freeze_child` is currently active on this domain.
    pub(crate) fn is_parent_child_freeze_in_progress(&self) -> bool {
        self.child_freeze
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .in_progress
    }

    /// Collect the `DomainId`s of `self` and all live descendants in its cut subtree (`#3548`).
    pub(crate) fn collect_subtree_domain_ids(&self, out: &mut HashSet<temen_kernel::DomainId>) {
        if out.insert(self.domain.id) {
            for ch in self.ordered_live_cut_children() {
                ch.collect_subtree_domain_ids(out);
            }
        }
    }

    /// Called by a Parallel Bytecode or Cranelift child carrier after it has quiesced for a
    /// parent-initiated `Instantiator.freeze_child`: signals the parent's waitable and parks on
    /// `child_freeze_cv` until the parent completes capture. Returns `true` if the child should
    /// resume (`FREEZE_LIVE_CHECKPOINT`), or `false` if this was a terminal `FREEZE_STOP`.
    pub(crate) fn quiesce_for_parent_freeze_and_wait(&self) -> bool {
        let (waitable, my_epoch) = {
            let mut cf = self.child_freeze.lock().unwrap_or_else(|e| e.into_inner());
            if !cf.in_progress {
                return false;
            }
            cf.quiesced = true;
            (cf.waitable, cf.freeze_epoch)
        };
        let _ = self
            .waits
            .notify_all(WaitKey::Object(waitable), WakeReason::Ready);
        let mut cf = self.child_freeze.lock().unwrap_or_else(|e| e.into_inner());
        while cf.in_progress && cf.freeze_epoch == my_epoch && self.domain.terminal_exit().is_none()
        {
            cf = self
                .child_freeze_cv
                .wait(cf)
                .unwrap_or_else(|e| e.into_inner());
        }
        if self.domain.terminal_exit().is_some() {
            return false;
        }
        cf.freeze_epoch != my_epoch || cf.resume_after_wait
    }

    /// True when a `WaitKey::Futex` woken by `WakeReason::Freeze` during parent `freeze_child`
    /// with `REVOKE_EXTERNAL_REGIONS` targets a cut-external `SharedRegion`
    /// (`space != self.mem_space`), so the waiter must complete with spurious `WAIT_OK` rather
    /// than rewinding to re-execute `memory.wait` on a page that will be unmapped on thaw (`#3548`).
    pub(crate) fn should_spurious_wake_futex_on_freeze(&self, key: WaitKey) -> bool {
        matches!(key, WaitKey::Futex { space, .. } if space != self.mem_space)
            && self
                .child_freeze
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .revoke_external_regions
    }

    /// Capture canonical `v66` (or incremental `TAG_DELTA_BASE` delta) artifact bytes for a
    /// quiesced child domain during `Instantiator.freeze_child` (`#3548`).
    pub(crate) fn capture_parent_child_freeze_bytes(
        &self,
        flags: u64,
        base_digest: Option<[u8; 32]>,
    ) -> Result<Vec<u8>, i64> {
        use temen_ir::errno;
        use temen_ir::instantiator_freeze_flags as ff;
        use temen_snapshot::runtime::{
            artifact_digest, diff_page_snaps, encode_runtime_artifact, DeltaBaseSnap,
            MAX_DELTA_CHAIN_DEPTH,
        };

        // If a previous retry returned `-ENOSPC`, serve the exact cached artifact bytes.
        {
            let cf = self.child_freeze.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref cached) = cf.pending_artifact {
                return Ok(cached.clone());
            }
        }

        let revoke_ext = (flags & ff::REVOKE_EXTERNAL_REGIONS) != 0;
        let opts = crate::durable::CutValidateOptions {
            revoke_external_regions: revoke_ext,
        };
        let art = self
            .quiesce_and_capture_artifact_with_options(0, &HashMap::new(), &[], opts)
            .map_err(|e| match e {
                temen_snapshot::runtime::RuntimeSnapshotError::NonDurable(_) => errno::EACCES,
                temen_snapshot::runtime::RuntimeSnapshotError::BudgetRefused(_) => errno::ENOMEM,
                _ => errno::EINVAL,
            })?;

        let (bytes, new_chain_depth) = if let Some(req_base) = base_digest {
            let cf = self.child_freeze.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref prev) = cf.last_checkpoint else {
                return Err(errno::ENOENT);
            };
            if prev.digest != req_base {
                return Err(errno::ENOENT);
            }
            let next_depth = prev
                .chain_depth
                .checked_add(1)
                .filter(|&d| d <= MAX_DELTA_CHAIN_DEPTH)
                .ok_or(errno::EINVAL)?;
            let delta_pages =
                diff_page_snaps(prev.mapped_bytes, &prev.pages, art.mapped_bytes, &art.pages);
            let mut delta_art = art.clone();
            delta_art.pages = delta_pages;
            delta_art.delta_base = Some(DeltaBaseSnap {
                parent_digest: prev.digest,
                chain_depth: next_depth,
            });
            (encode_runtime_artifact(&delta_art), next_depth)
        } else {
            (crate::durable::encode_captured(&art), 0)
        };

        let digest = artifact_digest(&bytes);
        let mut cf = self.child_freeze.lock().unwrap_or_else(|e| e.into_inner());
        cf.pending_checkpoint_base = Some(ChildCheckpointBase {
            digest,
            chain_depth: new_chain_depth,
            mapped_bytes: art.mapped_bytes,
            pages: art.pages,
        });
        cf.pending_artifact = Some(bytes.clone());
        Ok(bytes)
    }

    /// Finalize a parent-initiated `Instantiator.freeze_child` after the artifact bytes have been
    /// written into the parent's output buffer (or aborted on error / `-ENOSPC`) (`#3548`).
    pub(crate) fn complete_parent_child_freeze(&self, stop: bool, commit_base: bool) {
        if stop {
            let held = {
                let mut cf = self.child_freeze.lock().unwrap_or_else(|e| e.into_inner());
                cf.in_progress = false;
                cf.quiesced = false;
                cf.live_checkpoint = false;
                cf.resume_after_wait = false;
                cf.pending_artifact = None;
                let base = cf.pending_checkpoint_base.take();
                if commit_base {
                    if let Some(b) = base {
                        cf.last_checkpoint = Some(b);
                    }
                }
                cf.live_resume_root = None;
                std::mem::take(&mut cf.held_coop_entries)
            };
            for mut e in held {
                e.world.refund_fuel(&mut e.fuel);
            }
            self.child_freeze_cv.notify_all();
            self.complete_child_root(ContextExit::Returned(Vec::new()));
            self.join_all_os_threads();
            self.clear_fibers();
        } else {
            let (held, was_paused) = {
                let mut cf = self.child_freeze.lock().unwrap_or_else(|e| e.into_inner());
                cf.pending_artifact = None;
                let base = cf.pending_checkpoint_base.take();
                if commit_base {
                    if let Some(b) = base {
                        cf.last_checkpoint = Some(b);
                    }
                }
                let h = std::mem::take(&mut cf.held_coop_entries);
                let wp = cf.was_paused;
                (h, wp)
            };
            self.clear_frame_freeze_subtree();
            if was_paused {
                self.set_paused_subtree(true);
            }
            if !held.is_empty() {
                let mut inbox = self
                    .runtime
                    .coop_inbox
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for entry in held {
                    let thread_info = entry.task.thread_slot.map(|s| (entry.task.ctx, s));
                    inbox.push_back(CoopSpawn {
                        world: entry.world,
                        exec: entry.task.exec,
                        tls: entry.task.tls,
                        entry: None,
                        is_child_spawn: thread_info.is_none(),
                        thread_info,
                    });
                }
            }
            {
                let mut cf = self.child_freeze.lock().unwrap_or_else(|e| e.into_inner());
                cf.resume_after_wait = true;
                cf.in_progress = false;
                cf.quiesced = false;
            }
            self.child_freeze_cv.notify_all();
        }
    }

    /// Capture this quiesced durable domain (and any live threads, fibers, `ServeHandler`s,
    /// §14 detached children, fork twins, cut pipes/regions, host caps, and 3-dim `BudgetTree`)
    /// into a [`temen_snapshot::runtime::RuntimeArtifact`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture_world_artifact_with_frames(
        &self,
        root_tls: i64,
        extra: &HashMap<temen_kernel::DomainId, ExtraDomainFrames>,
        cut_regions: &mut Vec<temen_snapshot::runtime::RegionSnap>,
        region_id_to_idx: &mut std::collections::BTreeMap<u64, u32>,
        cut_plan: &crate::durable::CutPlan,
        is_root: bool,
    ) -> temen_snapshot::runtime::RuntimeArtifact {
        crate::durable::collect_world_regions(
            self,
            cut_regions,
            region_id_to_idx,
            &cut_plan.revoked_region_ids,
        );
        let extra_dom = extra.get(&self.domain.id);
        let mut context_frames = self
            .captured_frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(ed) = extra_dom {
            for cf in &ed.frames {
                if let Some(pos) = context_frames.iter().position(|f| f.kind == cf.kind) {
                    context_frames[pos] = cf.clone();
                } else {
                    context_frames.push(cf.clone());
                }
            }
        }
        // Snapshot any live Bytecode `GuestFiber`s not already in `context_frames`.
        {
            let img = self.image();
            #[allow(irrefutable_let_patterns)]
            if let Engine::Bytecode(ref code) = img.engine {
                self.fibers.for_each_mut(|_ctx, rec| {
                    let (slot, _gen) = temen_kernel::unpack_fiber_handle(rec.handle);
                    let kind = temen_snapshot::runtime::ContextFramesKind::Fiber(slot);
                    if context_frames.iter().any(|f| f.kind == kind) {
                        return;
                    }
                    if let Some(ref exec) = rec.exec {
                        if let Ok(cf) = exec.capture_frames(code, kind) {
                            context_frames.push(cf);
                        }
                    }
                });
            }
        }
        // Snapshot any thawed `ServeHandler`s still waiting in `self.restored_serves` (e.g. a
        // second freeze before any carrier resumed them, `#3374`).
        {
            let img = self.image();
            if let Some(code) = img.thaw_bytecode_code() {
                let mut rs = self
                    .restored_serves
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for ps in rs.iter_mut() {
                    let ticket = ps
                        .req
                        .as_ref()
                        .map_or(ps.handler_ctx.0 as u64, |r| r.call_id.0);
                    let kind = temen_snapshot::runtime::ContextFramesKind::ServeHandler(ticket);
                    if context_frames.iter().any(|f| f.kind == kind) {
                        continue;
                    }
                    if let Some(ref exec) = ps.exec {
                        let mut ec = exec.clone();
                        match ps.park_kind {
                            ParkKind::Futex | ParkKind::CapCall => ec.rewind_for_reexec(),
                            ParkKind::CapFutex { .. } => {
                                ec.deliver_results(&[i64::from(WAIT_OK)]);
                            }
                            ParkKind::Reexec | ParkKind::ServeWait | ParkKind::PageFault { .. } => {
                            }
                        }
                        if let Ok(cf) = ec.capture_frames(code, kind) {
                            context_frames.push(cf);
                            if let Some(ref req) = ps.req {
                                self.record_frozen_serve_handler_from_req(req, ps.func_idx, ps.tls);
                            } else {
                                self.record_frozen_serve_handler_from_active(
                                    temen_kernel::CallId(ticket),
                                    ps.func_idx,
                                    ps.tls,
                                );
                            }
                        }
                    }
                }
            }
        }
        context_frames.sort_by_key(|c| c.kind);

        let mut live_thread_handles = std::collections::HashSet::new();
        let mut threads: Vec<temen_snapshot::runtime::ThreadSnap> = self
            .durable_threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|t| {
                live_thread_handles.insert(t.handle);
                let tls = extra_dom
                    .and_then(|ed| ed.thread_tls.get(&t.handle).copied())
                    .unwrap_or(t.tls);
                temen_snapshot::runtime::ThreadSnap {
                    ctx_id: t.handle as u32,
                    entry_func: t.func_idx,
                    arg: t.arg0,
                    arg1: t.arg1,
                    tls,
                    completed: None,
                }
            })
            .collect();
        for cf in &context_frames {
            if let temen_snapshot::runtime::ContextFramesKind::Thread(h_u32) = cf.kind {
                let h = h_u32 as i32;
                if live_thread_handles.insert(h) {
                    let entry_func = cf.frames.first().map_or(0, |f| f.func);
                    let tls = extra_dom
                        .and_then(|ed| ed.thread_tls.get(&h).copied())
                        .unwrap_or(0);
                    threads.push(temen_snapshot::runtime::ThreadSnap {
                        ctx_id: h_u32,
                        entry_func,
                        arg: 0,
                        arg1: 0,
                        tls,
                        completed: None,
                    });
                }
            }
        }

        let mut fibers: Vec<temen_snapshot::runtime::FiberSnap> = Vec::new();
        self.fibers.for_each_mut(|_ctx, rec| {
            let (slot, gen) = temen_kernel::unpack_fiber_handle(rec.handle);
            let consumed = context_frames
                .iter()
                .find(|cf| cf.kind == temen_snapshot::runtime::ContextFramesKind::Fiber(slot))
                .map_or(rec.consumed, |cf| cf.pending_resume);
            fibers.push(temen_snapshot::runtime::FiberSnap {
                slot,
                gen,
                entry_func: rec.func_idx,
                arg0: rec.arg0,
                tls: 0,
                consumed,
            });
        });

        let self_rt = Arc::as_ptr(&self.runtime) as usize;
        let serve_handlers: Vec<temen_snapshot::runtime::ServeHandlerSnap> = self
            .durable_handlers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|h| temen_snapshot::runtime::ServeHandlerSnap {
                ticket: h.ticket,
                func_idx: h.func_idx,
                tls: h.tls,
                export_idx: h.export_idx,
                op: h.op,
                caller_domain_idx: h
                    .caller_domain
                    .and_then(|cid| cut_plan.domain_indices.get(&(self_rt, cid)).copied()),
                replied: h.replied,
            })
            .collect();

        // Capture completed-but-unjoined threads and both completed and live §14 detached children
        // preserving their exact generational `ThreadTable` handles across v62 freeze/thaw.
        let mut detached_children: Vec<temen_snapshot::runtime::DetachedChildSnap> = Vec::new();
        let mut seen_child_ids = std::collections::HashSet::new();
        let mut live_joinable_children: Vec<(i32, Arc<DomainWorld>)> = Vec::new();
        {
            let tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
            for (slot, entry) in tbl.table.live() {
                let handle = tbl.table.handle(slot);
                match entry {
                    ChildSlot::Thread(rec) => {
                        if !live_thread_handles.contains(&handle) {
                            if let Some(ref exit) = rec.exit {
                                threads.push(temen_snapshot::runtime::ThreadSnap {
                                    ctx_id: handle as u32,
                                    entry_func: 0,
                                    arg: 0,
                                    arg1: 0,
                                    tls: 0,
                                    completed: Some(ctx_exit_to_completed_snap(exit)),
                                });
                            }
                        }
                    }
                    ChildSlot::CompletedChild(exit) => {
                        detached_children.push(temen_snapshot::runtime::DetachedChildSnap {
                            child_handle: handle,
                            budget_id: 0,
                            entry_func: 0,
                            completed: Some(ctx_exit_to_completed_snap(exit)),
                            artifact: None,
                            module_ir: None,
                        });
                    }
                    ChildSlot::Domain(ch) => {
                        seen_child_ids.insert(ch.world.domain.id);
                        if let Some(exit) = ch.world.child_join_exit() {
                            detached_children.push(temen_snapshot::runtime::DetachedChildSnap {
                                child_handle: handle,
                                budget_id: cut_plan.remap_budget(ch.world.domain.budget),
                                entry_func: 0,
                                completed: Some(ctx_exit_to_completed_snap(&exit)),
                                artifact: None,
                                module_ir: None,
                            });
                        } else {
                            live_joinable_children.push((handle, Arc::clone(&ch.world)));
                        }
                    }
                }
            }
        }
        let parent_digest = self
            .module_digest
            .or_else(|| {
                self.image()
                    .engine
                    .source_module()
                    .map(crate::durable::module_digest)
            })
            .unwrap_or([0u8; 32]);
        let child_module_ir = |ch: &DomainWorld, ch_digest: [u8; 32]| -> Option<Vec<u8>> {
            if ch_digest != parent_digest {
                ch.image()
                    .engine
                    .source_module()
                    .map(temen_encode::encode_module)
            } else {
                None
            }
        };
        let child_tls_of = |ch: &DomainWorld| -> i64 {
            extra
                .get(&ch.domain.id)
                .and_then(|e| e.root_tls)
                .or_else(|| *ch.frozen_root_tls.lock().unwrap_or_else(|e| e.into_inner()))
                .unwrap_or(0)
        };
        for (handle, ch) in live_joinable_children {
            let entry_func = ch.image().engine.child_entry_func();
            let ch_art = ch.capture_world_artifact_with_frames(
                child_tls_of(&ch),
                extra,
                cut_regions,
                region_id_to_idx,
                cut_plan,
                false,
            );
            let module_ir = child_module_ir(&ch, ch_art.module_digest);
            detached_children.push(temen_snapshot::runtime::DetachedChildSnap {
                child_handle: handle,
                budget_id: cut_plan.remap_budget(ch.domain.budget),
                entry_func,
                completed: None,
                artifact: Some(Box::new(ch_art)),
                module_ir,
            });
        }
        for ch in self.live_child_domains() {
            if seen_child_ids.insert(ch.domain.id) && ch.domain.terminal_exit().is_none() {
                let entry_func = ch.image().engine.child_entry_func();
                let ch_art = ch.capture_world_artifact_with_frames(
                    child_tls_of(&ch),
                    extra,
                    cut_regions,
                    region_id_to_idx,
                    cut_plan,
                    false,
                );
                let module_ir = child_module_ir(&ch, ch_art.module_digest);
                detached_children.push(temen_snapshot::runtime::DetachedChildSnap {
                    child_handle: ch.domain.id.0 as i32,
                    budget_id: cut_plan.remap_budget(ch.domain.budget),
                    entry_func,
                    completed: None,
                    artifact: Some(Box::new(ch_art)),
                    module_ir,
                });
            }
        }

        let mut live_twins: Vec<(i32, Arc<DomainWorld>)> = self
            .fork_twins
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(_, tw)| tw.domain.terminal_exit().is_none())
            .map(|(pid, tw)| (*pid, Arc::clone(tw)))
            .collect();
        live_twins.sort_by_key(|(pid, _)| *pid);
        let mut twins: Vec<temen_snapshot::runtime::TwinSnap> =
            Vec::with_capacity(live_twins.len());
        for (pid, tw) in live_twins {
            let entry_func = tw.image().engine.child_entry_func();
            let tw_art = tw.capture_world_artifact_with_frames(
                child_tls_of(&tw),
                extra,
                cut_regions,
                region_id_to_idx,
                cut_plan,
                false,
            );
            let module_ir = child_module_ir(&tw, tw_art.module_digest);
            twins.push(temen_snapshot::runtime::TwinSnap {
                pid,
                entry_func,
                artifact: Box::new(tw_art),
                module_ir,
            });
        }

        crate::durable::capture_domain_artifact(
            self,
            root_tls,
            threads,
            fibers,
            serve_handlers,
            detached_children,
            twins,
            context_frames,
            cut_regions,
            region_id_to_idx,
            cut_plan,
            is_root,
        )
    }

    /// Capture this quiesced durable domain (and any live threads, fibers, `ServeHandler`s,
    /// §14 detached children, fork twins, cut pipes/regions, host caps, and 3-dim `BudgetTree`)
    /// into canonical wire bytes stored in `self.captured_snapshot`.
    pub(crate) fn capture_and_store_snapshot(&self, root_tls: i64) -> bool {
        match self.quiesce_and_capture(root_tls) {
            Ok(bytes) => {
                *self
                    .captured_snapshot
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = Some(bytes);
                true
            }
            Err(err) => {
                self.runtime.record_note(format!("snapshot-refused: {err}"));
                false
            }
        }
    }

    pub(crate) fn set_active_entry_func(&self, fidx: u32) {
        self.active_entry_func.store(fidx, Ordering::Release);
    }

    pub(crate) fn active_result_types(&self) -> Vec<temen_ir::ValType> {
        let fidx = self.active_entry_func.load(Ordering::Acquire);
        self.image().engine.func_result_types(fidx)
    }

    /// Phase 2 of transactional `execve`: swap the domain's `DomainImage` and `Powerbox`, refund
    /// any positive memory reduction, and clear per-image fiber/thread tables.
    #[allow(unused_mut)]
    pub(crate) fn commit_exec_image(
        &self,
        mut new_image: DomainImage,
        new_powerbox: Powerbox,
        old_bytes: u64,
        new_bytes: u64,
        entry_func: u32,
    ) {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if matches!(new_image.engine, Engine::Cranelift(_)) && new_image.kernel_mem.is_none() {
            new_image.kernel_mem = Some(temen_jit::kernel_engine::KernelMemory::empty());
        }
        let new_mem_log2 = new_image.engine.memory_size_log2();
        let mut new_powerbox = new_powerbox;
        let mut new_jit = DomainJitState::empty();
        let _ = bind_staged_jit_grants(
            &mut new_powerbox,
            &new_image.engine,
            new_mem_log2,
            &mut new_jit,
            self.runtime.jit_wasm_emitter(),
        );
        {
            let mut pb = self.powerbox.lock_mut();
            let owned = std::mem::take(&mut pb.owned_children);
            *pb = new_powerbox;
            pb.owned_children = owned;
        }
        self.replace_jit_state(new_jit);
        {
            let mut img = self.image.write().unwrap_or_else(|e| e.into_inner());
            let np_mask = new_image.never_park_mask;
            *img = Arc::new(new_image);
            self.never_park_mask.store(np_mask, Ordering::Release);
            self.image_epoch.fetch_add(1, Ordering::Release);
        }
        self.active_entry_func.store(entry_func, Ordering::Release);
        let old_grown = std::mem::take(
            &mut *self
                .grown_mem_bytes
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        let refund = old_grown.saturating_add(old_bytes.saturating_sub(new_bytes));
        if refund > 0 {
            self.budgets.refund_mem(self.domain.budget, refund);
        }
        self.fibers.clear();
        self.durable_threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.durable_handlers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        *self.threads.lock().unwrap_or_else(|e| e.into_inner()) = ThreadTable::new();
    }

    #[inline]
    pub(crate) fn image(&self) -> Arc<DomainImage> {
        Arc::clone(&self.image.read().unwrap_or_else(|e| e.into_inner()))
    }

    /// The domain's live [`BytecodeMem`] window, if running on `Engine::Bytecode` with memory.
    #[inline]
    pub fn bytecode_mem(&self) -> Option<Arc<BytecodeMem>> {
        self.image().bytecode_mem.clone()
    }

    #[inline]
    pub(crate) fn engine(&self) -> Engine {
        self.image().engine.clone()
    }

    pub(crate) fn set_join_waitable(&self, w: WaitableId) {
        *self.join_waitable.lock().unwrap_or_else(|e| e.into_inner()) = Some(w);
    }

    pub(crate) fn set_end_post(&self, post: Option<EndPost>) {
        *self.end_post.lock().unwrap_or_else(|e| e.into_inner()) = post;
    }

    /// Exit visible to a parent's `join`/`poll`: published strictly *after* cleanup and D66 lane
    /// release (or, for a `#3166` live-thread root return, strictly *after* pager/lane release) so
    /// a non-parking `join` never observes a child as finished before its budget and lane are back.
    pub(crate) fn child_join_exit(&self) -> Option<ContextExit> {
        self.join_exit
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Complete a §14 child domain's root context (`#3166`): if the root returned normally while
    /// child threads are still live, publish `root_exit`, release the pager client refcount (so
    /// `svc.wait` returns `0` if nothing faults, `#1217`), and wake any parent joiner while
    /// keeping the child domain alive for its threads; otherwise tear down immediately via
    /// [`Self::finish_domain_with_release`].
    pub(crate) fn complete_child_root(&self, exit: ContextExit) {
        self.complete_child_root_with_release(exit, || {});
    }

    pub(crate) fn complete_child_root_with_release(
        &self,
        exit: ContextExit,
        release_lane: impl FnOnce(),
    ) {
        crate::powerbox::flush_carrier_deferred_handoffs(&self.waits);
        if self.keep_alive_on_root_return.load(Ordering::Acquire)
            && matches!(exit, ContextExit::Returned(_))
            && self.domain.has_live_threads()
        {
            *self.root_exit.lock().unwrap_or_else(|e| e.into_inner()) = Some(exit.clone());
            // Re-check after publishing `root_exit` to close the race where the last thread
            // exited just before `root_exit` became visible in `finish_thread`.
            if !self.domain.has_live_threads() {
                self.finish_domain_with_release(exit, release_lane);
                return;
            }
            self.release_pager_client();
            release_lane();
            {
                let mut je = self.join_exit.lock().unwrap_or_else(|e| e.into_inner());
                if je.is_none() {
                    *je = Some(exit);
                }
            }
            if let Some(jw) = *self.join_waitable.lock().unwrap_or_else(|e| e.into_inner()) {
                self.runtime.unregister_wait_check(WaitKey::Object(jw));
                self.waits
                    .notify_all(WaitKey::Object(jw), WakeReason::Ready);
            }
        } else {
            self.finish_domain_with_release(exit, release_lane);
        }
    }

    /// Enable §2.2 demand paging on this domain's linear memory window.
    pub(crate) fn enable_demand_paging(&self) -> bool {
        let img = self.image();
        if let Some(ref bmem) = img.bytecode_mem {
            bmem.enable_demand_paging();
            return true;
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some(ref kmem) = img.kernel_mem {
            return kmem.enable_demand_paging();
        }
        false
    }

    /// Declared byte limit for §2.2 demand paging (`0` when not demand-paged).
    pub(crate) fn demand_limit(&self) -> u64 {
        let img = self.image();
        if let Some(ref bmem) = img.bytecode_mem {
            return bmem.demand_limit();
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some(ref kmem) = img.kernel_mem {
            return kmem.demand_limit();
        }
        0
    }

    /// Write a pager-supplied page into this domain's demand-paged window and mark it `Rw`.
    /// Returns `false` if this domain has already ended or the page cannot be supplied.
    pub(crate) fn supply_demand_page(&self, page_base: u64, bytes: &[u8]) -> bool {
        if self.domain.terminal_exit().is_some() {
            return false;
        }
        let img = self.image();
        if let Some(ref bmem) = img.bytecode_mem {
            return bmem.supply_page(page_base, bytes);
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some(ref kmem) = img.kernel_mem {
            return kmem.supply_page(page_base, bytes);
        }
        false
    }

    pub(crate) fn attach_pager(&self, binding: crate::powerbox::PagerBinding) {
        *self.pager.lock().unwrap_or_else(|e| e.into_inner()) = Some(binding);
        self.has_pager.store(true, Ordering::Release);
    }

    pub(crate) fn pager_target(&self) -> Option<(Arc<DomainWorld>, u32)> {
        let g = self.pager.lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref()
            .map(|b| (Arc::clone(&b.pager_world), b.export_idx))
    }

    pub(crate) fn release_pager_client(&self) {
        let g = self.pager.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref b) = *g {
            b.release_client();
        }
    }

    pub(crate) fn register_page_sink(&self, id: u64, sink: crate::powerbox::PageSink) {
        self.page_sinks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, sink);
    }

    pub(crate) fn take_page_sink(&self, id: u64) -> Option<crate::powerbox::PageSink> {
        self.page_sinks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id)
    }

    /// Register a §14 child domain in this domain's unified child/thread handle table (`#2043`).
    pub(crate) fn alloc_child_handle(
        &self,
        child_world: Arc<DomainWorld>,
        join_waitable: WaitableId,
    ) -> Result<i32, ()> {
        self.threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc_child(child_world, join_waitable)
    }

    /// `Instantiator.poll(handle)` over the unified child/thread table (`#2043`).
    pub(crate) fn poll_child_or_thread(&self, handle: i32) -> CapOutcome {
        let tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        match tbl.table.name(handle) {
            temen_ir::handles::Named::Forged => CapOutcome::Trap(Trap::ThreadFault),
            temen_ir::handles::Named::Spent => CapOutcome::Ready(vec![temen_ir::errno::EBADF]),
            temen_ir::handles::Named::Live(slot) => {
                let exit = match tbl.table.get(slot).unwrap() {
                    ChildSlot::Domain(c) => c.world.child_join_exit(),
                    ChildSlot::Thread(t) => t.exit.clone(),
                    ChildSlot::CompletedChild(e) => Some(e.clone()),
                };
                let status = match exit {
                    None => 0,
                    Some(
                        ContextExit::Returned(_)
                        | ContextExit::Exited(_)
                        | ContextExit::Trapped(Trap::Exit(_)),
                    ) => 1,
                    Some(ContextExit::Trapped(_)) => 2,
                };
                CapOutcome::Ready(vec![status])
            }
        }
    }

    /// `Instantiator.detach(handle)` over the unified child/thread table (`#2043`).
    pub(crate) fn detach_child_or_thread(&self, handle: i32) -> CapOutcome {
        let retired = {
            let mut tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
            match tbl.table.name(handle) {
                temen_ir::handles::Named::Forged => return CapOutcome::Trap(Trap::ThreadFault),
                temen_ir::handles::Named::Spent => {
                    return CapOutcome::Ready(vec![temen_ir::errno::EBADF])
                }
                temen_ir::handles::Named::Live(slot) => tbl.table.retire(slot),
            }
        };
        match retired {
            Some(ChildSlot::Domain(c)) => {
                {
                    let mut pb = self.powerbox.lock_mut();
                    pb.owned_children
                        .retain(|ch| ch.domain.id != c.world.domain.id);
                }
                self.record_detached_child(c.world);
            }
            Some(ChildSlot::Thread(rec)) => {
                if let Some(ctx) = rec.ctx {
                    let mut live = self
                        .durable_threads
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    for t in live.iter_mut() {
                        if t.ctx == ctx {
                            t.joinable = false;
                        }
                    }
                }
            }
            _ => {}
        }
        CapOutcome::Ready(vec![0])
    }

    /// Look up a live §14 child domain handle (for `kill`, `child_offer`, `grant`).
    pub(crate) fn lookup_child_domain(&self, handle: i32) -> Result<Arc<DomainWorld>, CapOutcome> {
        let tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        match tbl.table.name(handle) {
            temen_ir::handles::Named::Forged => Err(CapOutcome::Trap(Trap::ThreadFault)),
            temen_ir::handles::Named::Spent => Err(CapOutcome::Ready(vec![temen_ir::errno::EBADF])),
            temen_ir::handles::Named::Live(slot) => match tbl.table.get(slot).unwrap() {
                ChildSlot::Domain(c) => Ok(Arc::clone(&c.world)),
                ChildSlot::Thread(_) | ChildSlot::CompletedChild(_) => {
                    Err(CapOutcome::Ready(vec![temen_ir::errno::EINVAL]))
                }
            },
        }
    }

    /// Domain-wide teardown (Invariant 6, `#3240`): record terminal exit, revoke domain waiters,
    /// close the live-callee `ServeQueue` (`-EPIPE`), release pager binding, retire pipes/offers/
    /// child shared regions, recursively tear down **every** §14 child this domain owns (both
    /// joinable and `detach`ed — strict structured lifetimes: `detach` drops the join claim while
    /// the parent lives, never escapes the parent's lifetime), refund this domain's memory & root
    /// task charges once, and **then** notify any parent `join` so a joining parent immediately
    /// observes refunded budgets (`#3223`).
    pub(crate) fn finish_domain(&self, exit: ContextExit) {
        self.finish_domain_with_release(exit, || {});
    }

    /// Like [`Self::finish_domain`], invoking `before_notify` (typically dropping the exiting
    /// Carrier's D66 [`LaneGuard`]) strictly *after* killing all children and refunding budgets
    /// and strictly *before* waking any parent `join` / `end_post` (`#3214`, `#3240`).
    pub(crate) fn finish_domain_with_release(
        &self,
        exit: ContextExit,
        before_notify: impl FnOnce(),
    ) {
        crate::powerbox::flush_carrier_deferred_handoffs(&self.waits);
        crate::powerbox::clear_host_msg_cache();
        if let Some(obs) = self.runtime.observer() {
            obs.record_domain_finish(self, &exit);
        }
        self.ctl.end(exit);
        self.budgets.notify_lane_waiters();
        {
            let cf = self.child_freeze.lock().unwrap_or_else(|e| e.into_inner());
            if cf.in_progress {
                let _ = self
                    .waits
                    .notify_all(WaitKey::Object(cf.waitable), WakeReason::Ready);
            }
        }
        self.child_freeze_cv.notify_all();
        if let Some(ref held) = self.held {
            held.notify_all();
        }
        let held_targets: Vec<(temen_kernel::DomainId, ContextId, Arc<HeldGate>)> = self
            .active_held_targets
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for (parent_dom, ctx, gate) in held_targets {
            self.waits
                .wake_context(parent_dom, ctx, WakeReason::Revoked);
            gate.notify_all();
        }
        self.serve.close(&self.waits);
        self.runtime
            .unregister_wait_check(WaitKey::Object(self.serve.inbox_waitable()));
        self.release_pager_client();
        self.page_sinks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let is_non_root = self.domain.id != temen_kernel::DomainId(0);
        if !is_non_root {
            let mut slot = self
                .pre_finish_powerbox
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(self.capture_powerbox_summary());
            }
        }
        let (mut children, _retired_caps): (Vec<Arc<DomainWorld>>, Vec<CapEntry>) = {
            let mut pb = self.powerbox.lock_mut();
            let owned = std::mem::take(&mut pb.owned_children);
            let retire_slots: Vec<usize> = pb
                .caps
                .live()
                .filter_map(|(slot, e)| {
                    let retire = matches!(
                        e.kind,
                        crate::powerbox::CapKind::PipeEnd(_)
                            | crate::powerbox::CapKind::LiveOffer(_)
                    ) || (is_non_root
                        && matches!(
                            e.kind,
                            crate::powerbox::CapKind::SharedRegion { .. }
                                | crate::powerbox::CapKind::RegionPost { .. }
                                | crate::powerbox::CapKind::Budget(_)
                                | crate::powerbox::CapKind::Code(
                                    crate::powerbox::CodeCap::Module { .. }
                                )
                        ));
                    retire.then_some(slot)
                })
                .collect();
            let retired = retire_slots
                .into_iter()
                .filter_map(|slot| pb.caps.retire(slot))
                .collect();
            (owned, retired)
        };
        {
            let detached = std::mem::take(
                &mut *self
                    .detached_children
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            for ch in detached {
                if !children.iter().any(|c| c.domain.id == ch.domain.id) {
                    children.push(ch);
                }
            }
        }
        if self.is_frame_freezing() && !children.is_empty() {
            let live_owned: Vec<Arc<DomainWorld>> = children
                .iter()
                .filter(|c| c.child_join_exit().is_none())
                .cloned()
                .collect();
            if !live_owned.is_empty() {
                self.orphan_children_at_freeze
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(live_owned);
            }
        }
        if is_non_root {
            let img = self.image();
            if let Some(ref bmem) = img.bytecode_mem {
                bmem.clear_backed();
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            if let Some(ref kmem) = img.kernel_mem {
                kmem.clear_backed();
            }
            self.backed_mappings
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            *self
                .fiber_notify_post
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
            self.domain.set_fiber_notifier(&self.waits, None);
        }
        if is_non_root {
            for cap in &_retired_caps {
                if let crate::powerbox::CapKind::LiveOffer(ref offer) = cap.kind {
                    offer.target.serve.notify_client_gone(&offer.target.waits);
                }
            }
        }
        drop(_retired_caps);
        for child in children {
            child.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
        }
        {
            let mut cleaned = self.cleaned.lock().unwrap_or_else(|e| e.into_inner());
            if !*cleaned {
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                {
                    self.cached_kernel_bridge
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take();
                }
                self.runtime.unregister_domain(self.domain.id);
                self.fibers.for_each_mut(|_ctx, rec| {
                    rec.mem_charge.take();
                });
                let grown = std::mem::take(
                    &mut *self
                        .grown_mem_bytes
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()),
                );
                let mem_bytes = self.image().initial_mem_bytes.saturating_add(grown);
                self.budgets.refund_mem(self.domain.budget, mem_bytes);
                self.budgets.refund_tasks(self.domain.budget, 1);
                if is_non_root {
                    self.jit
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .release_code_leases();
                }
                temen_mem::va_pool::give(self.va_pool_charge);
                self.budget_ref
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                *cleaned = true;
            }
        }
        before_notify();
        // Publish `join_exit` and wake any parent joiner strictly *after* tearing down children,
        // refunding mem/tasks, and releasing our D66 lane so an immediate `Budget.read` or
        // re-spawn after `join` (whether parking or non-parking) always sees the released budget
        // and lane.
        {
            let mut je = self.join_exit.lock().unwrap_or_else(|e| e.into_inner());
            if je.is_none() {
                *je = self.domain.terminal_exit();
            }
        }
        if let Some(jw) = *self.join_waitable.lock().unwrap_or_else(|e| e.into_inner()) {
            self.runtime.unregister_wait_check(WaitKey::Object(jw));
            self.waits
                .notify_all(WaitKey::Object(jw), WakeReason::Ready);
        }
        // #1936, #2800: signal the child's end post once, strictly *after* `self.ctl.end(exit)`
        // has recorded the child's end so a woken parent's `poll` never reads it as running.
        if let Some((region, off, badge, _lease)) = self
            .end_post
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            use temen_kernel::SharedBacking as _;
            region.atomic_rmw(u64::from(off), 8, 3 /* Or */, badge);
            region.atomic_rmw(u64::from(off) + 8, 4, 0 /* Add */, 1);
            self.waits.notify(
                WaitKey::Futex {
                    space: region.mem_space(),
                    offset: u64::from(off) + 8,
                },
                u32::MAX,
                WakeReason::Ready,
            );
        }
    }

    /// Unified `still_waiting` check for `WaitIndex::register_object`: checks runtime-owned
    /// waitables (`ChildExit`, `ChildJoinExit`, `ThreadExit`, `ServeInbox`, `ServeReply`,
    /// `FutexEq`) before falling back to embedder `CapHandler::still_waiting`.
    pub(crate) fn still_waiting(&self, key: WaitKey) -> bool {
        self.runtime
            .still_waiting(key)
            .unwrap_or_else(|| self.caps.still_waiting(key))
    }

    /// Current image replacement epoch (bumped on `replace_image`).
    #[inline]
    pub(crate) fn image_epoch(&self) -> u64 {
        self.image_epoch.load(Ordering::Acquire)
    }

    /// Module digest of the domain's **currently running** image: uses the precomputed
    /// `self.module_digest` fast path only while `image_epoch() == 0`, and hashes `m` after any
    /// `execve` / `self.exec_module` image replacement so exec'd binaries never collide with their
    /// pre-exec program ID (`#2376`).
    pub(crate) fn current_module_digest(
        &self,
        code_digest: Option<[u8; 32]>,
        m: &temen_ir::Module,
    ) -> [u8; 32] {
        if self.image_epoch() == 0 {
            if let Some(d) = self.module_digest {
                return d;
            }
        }
        if let Some(d) = code_digest {
            return d;
        }
        crate::durable::module_digest(m)
    }

    /// Snapshot `(image_epoch, kernel_mem)` atomically under `image.read()` so `CraneliftBridge`
    /// can resolve `GuestMem` on every `call.cap` without locking `image` or cloning `Arc` (`#2954`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) fn kernel_mem_with_epoch(
        &self,
    ) -> (u64, Option<Arc<temen_jit::kernel_engine::KernelMemory>>) {
        let guard = self.image.read().unwrap_or_else(|e| e.into_inner());
        let epoch = self.image_epoch.load(Ordering::Acquire);
        (
            epoch,
            guard
                .has_guest_mem()
                .then(|| guard.kernel_mem.clone())
                .flatten(),
        )
    }

    /// Disable unguarded flat `read_bytes`/`write_bytes` before starting any concurrent carrier on
    /// this domain so sibling `vm.unmap`/`vm.protect` can never race with a host copy (`#3577`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) fn disable_flat_mem_access(&self) {
        if let Some(km) = self.kernel_mem_with_epoch().1 {
            km.disable_flat_access();
        }
    }

    /// Clone an owned `Arc<dyn GuestMem>` handle for the domain's memory (`None` if memoryless).
    pub fn guest_mem_arc(&self) -> Option<Arc<dyn GuestMem>> {
        self.image().guest_mem_arc()
    }

    pub(crate) fn alloc_waitable(&self) -> WaitableId {
        self.runtime.alloc_waitable()
    }

    pub(crate) fn draw_fuel(&self, cell: &mut FuelCell) -> bool {
        if !self.metered {
            return true;
        }
        let got = self
            .budgets
            .draw_fuel_chunk(self.domain.budget, self.fuel_chunk);
        if got == 0 {
            return false;
        }
        if let Some(ref s) = self.observe_stats {
            s.add_fuel(got);
        }
        cell.remaining = cell.remaining.saturating_add(got);
        true
    }

    pub(crate) fn refund_fuel(&self, cell: &mut FuelCell) {
        if self.metered {
            let left = cell.take_remaining();
            if let Some(ref s) = self.observe_stats {
                let mut cur = s.fuel_burned.load(Ordering::Relaxed);
                while let Err(next) = s.fuel_burned.compare_exchange_weak(
                    cur,
                    cur.saturating_sub(left),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    cur = next;
                }
            }
            self.budgets.refund_fuel(self.domain.budget, left);
        }
    }

    pub(crate) fn make_fuel_cell(&self) -> FuelCell {
        if self.metered {
            let got = self
                .budgets
                .draw_fuel_chunk(self.domain.budget, self.fuel_chunk);
            if let Some(ref s) = self.observe_stats {
                s.add_fuel(got);
            }
            FuelCell::metered(got)
        } else {
            FuelCell::unlimited()
        }
    }

    /// `#1997` / `#2280` — draw up to `max_slice` fuel units from `cell` (refilling from this
    /// domain's `BudgetTree` chunk when `cell.remaining == 0`) for an emitted wasm-JIT slice.
    /// Returns `Ok(0)` when a metered budget is currently empty (caller arms `$fuel = 0` so the
    /// next safepoint traps `OutOfFuel` while an immediate return succeeds, matching the oracle),
    /// or `Err(Trap::Killed)` / `Err(Trap::OutOfFuel)` if the domain has already been killed/ended.
    pub(crate) fn draw_emitted_fuel(
        &self,
        cell: &mut FuelCell,
        max_slice: u64,
    ) -> Result<u64, Trap> {
        let flags = self.domain.poll_flags();
        if flags.contains(PollFlags::ENDED) {
            return Err(Trap::OutOfFuel);
        }
        if flags.contains(PollFlags::KILL) {
            return Err(Trap::Killed);
        }
        let cap = max_slice.min(i64::MAX as u64);
        if !cell.metered {
            return Ok(cap);
        }
        if cell.remaining == 0 && !self.draw_fuel(cell) {
            return Ok(0);
        }
        let take = cell.remaining.min(cap);
        cell.remaining -= take;
        Ok(take)
    }

    /// `#1997` — refund `remaining` unburned fuel units from an emitted wasm-JIT slice back into
    /// `cell` (before a cross-tier bounce, on return, or on trap).
    pub(crate) fn refund_emitted_fuel(&self, cell: &mut FuelCell, remaining: u64) {
        if cell.metered && remaining > 0 {
            cell.remaining = cell.remaining.saturating_add(remaining);
        }
    }

    /// `#1997` / `#2280` — handle an emitted wasm-JIT `env.trap(OUT_OF_FUEL)` refill checkpoint
    /// (where `$fuel` decremented from `0` to `-1`, so the triggering safepoint needs 1 unit).
    /// Deducts any `extra_burned` units spent by secondary instances on the same tier, draws
    /// `M` (`1..=max_slice`) units from `cell` / `BudgetTree`, and returns `Ok(Some(M - 1))` to
    /// refill `$fuel`, `Ok(None)` when the budget chain is exhausted, or `Err(trap)` on kill/end.
    pub(crate) fn refill_emitted_fuel(
        &self,
        cell: &mut FuelCell,
        max_slice: u64,
        extra_burned: u64,
    ) -> Result<Option<u64>, Trap> {
        let flags = self.domain.poll_flags();
        if flags.contains(PollFlags::ENDED) {
            return Err(Trap::OutOfFuel);
        }
        if flags.contains(PollFlags::KILL) {
            return Err(Trap::Killed);
        }
        let cap = max_slice.min(i64::MAX as u64).max(1);
        if !cell.metered {
            return Ok(Some(cap - 1));
        }
        let mut debt = extra_burned;
        while debt > 0 {
            if cell.remaining == 0 && !self.draw_fuel(cell) {
                return Ok(None);
            }
            let pay = cell.remaining.min(debt);
            cell.remaining -= pay;
            debt -= pay;
        }
        if cell.remaining == 0 && !self.draw_fuel(cell) {
            return Ok(None);
        }
        let take = cell.remaining.min(cap);
        cell.remaining -= take;
        if take == 0 {
            Ok(None)
        } else {
            Ok(Some(take - 1))
        }
    }

    pub(crate) fn check_futex_eq(&self, addr: u64, expected: i64, width64: bool) -> bool {
        if !self.domain.poll_flags().is_empty() {
            return false;
        }
        let img = self.image();
        if let Some(ref bmem) = img.bytecode_mem {
            let Some(got) = bmem.atomic_load(addr, width64) else {
                return false;
            };
            return if width64 {
                got == expected as u64
            } else {
                (got as u32) == (expected as u32)
            };
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some(ref kmem) = img.kernel_mem {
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

    pub(crate) fn check_fused_wait_eq(&self, src: &crate::FusedWaitSource, expected: i32) -> bool {
        if !self.domain.poll_flags().is_empty() {
            return false;
        }
        match src {
            crate::FusedWaitSource::GuestAddr(addr) => {
                self.check_futex_eq(*addr, i64::from(expected), false)
            }
            crate::FusedWaitSource::SharedRegion { region, offset } => {
                (temen_kernel::SharedBacking::atomic_load(region.as_ref(), *offset, 4) as u32)
                    == (expected as u32)
            }
        }
    }

    /// Unified `thread.join` / `Instantiator.join` lookup over [`Self::threads`] (`#2043`).
    pub(crate) fn lookup_thread_join(&self, handle: i32) -> ThreadJoinLookup {
        let finished_child: Option<(Arc<DomainWorld>, ContextExit)> = {
            let mut tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
            match tbl.table.name(handle) {
                temen_ir::handles::Named::Forged => return ThreadJoinLookup::Fault,
                temen_ir::handles::Named::Spent => return ThreadJoinLookup::Spent,
                temen_ir::handles::Named::Live(slot) => match tbl.table.get(slot).cloned() {
                    Some(ChildSlot::Thread(rec)) => {
                        if let Some(exit) = rec.exit {
                            tbl.table.retire(slot);
                            return ThreadJoinLookup::FinishedThread(exit);
                        }
                        return ThreadJoinLookup::Running(rec.waitable, None);
                    }
                    Some(ChildSlot::Domain(child)) => {
                        if let Some(exit) = child.world.child_join_exit() {
                            tbl.table.retire(slot);
                            Some((child.world, exit))
                        } else {
                            return ThreadJoinLookup::Running(
                                child.join_waitable,
                                Some(child.world),
                            );
                        }
                    }
                    Some(ChildSlot::CompletedChild(exit)) => {
                        tbl.table.retire(slot);
                        return ThreadJoinLookup::FinishedChild(exit);
                    }
                    None => return ThreadJoinLookup::Spent,
                },
            }
        };
        if let Some((child_world, exit)) = finished_child {
            {
                let mut pb = self.powerbox.lock_mut();
                pb.owned_children
                    .retain(|c| c.domain.id != child_world.domain.id);
            }
            // #3166: if the child's root returned while its threads are still live, keep the
            // child alive in `detached_children` so its threads continue running/faulting until
            // they finish or the root domain tears down.
            if child_world.domain.terminal_exit().is_none() {
                self.record_detached_child(child_world);
            }
            return ThreadJoinLookup::FinishedChild(exit);
        }
        ThreadJoinLookup::Spent
    }

    /// Pure read-only check for whether `handle` still refers to a running (unexited, unjoined)
    /// thread or §14 child. Used inside `WaitIndex::register_object_checked` predicates so a
    /// thread/child exiting concurrently between initial `lookup_thread_join` and park
    /// registration never has its handle prematurely retired and its exit value discarded.
    pub(crate) fn is_thread_running(&self, handle: i32) -> bool {
        let tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        match tbl.table.get_live(handle) {
            Some((_, ChildSlot::Thread(rec))) => rec.exit.is_none() && !rec.unwound,
            Some((_, ChildSlot::Domain(child))) => child.world.child_join_exit().is_none(),
            Some((_, ChildSlot::CompletedChild(_))) | None => false,
        }
    }

    fn has_unwound_thread(&self, ctx: ContextId) -> bool {
        let handle = {
            let live = self
                .durable_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            live.iter().find(|t| t.ctx == ctx).map(|t| t.handle as u32)
        };
        let Some(h) = handle else {
            return false;
        };
        self.captured_frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|cf| cf.kind == temen_snapshot::runtime::ContextFramesKind::Thread(h))
    }

    pub(crate) fn finish_thread(&self, ctx: ContextId, slot: u16, exit: ContextExit) {
        if self.is_frame_freezing() && !exit.is_domain_terminal() && self.has_unwound_thread(ctx) {
            // Thread captured canonical `FrameSnap` frames for a freeze snapshot: preserve its
            // `durable_threads` entry until capture, mark `unwound`, and wake any joiner so
            // `thread.join` can quiesce cleanly.
            let waitable = {
                let mut tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ChildSlot::Thread(rec)) = tbl.table.get_mut(slot as usize) {
                    if rec.exit.is_none() && (rec.ctx.is_none() || rec.ctx == Some(ctx)) {
                        rec.unwound = true;
                        Some(rec.waitable)
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some(waitable) = waitable {
                self.waits
                    .notify_all(WaitKey::Object(waitable), WakeReason::Freeze);
            }
            return;
        }
        self.remove_durable_thread(ctx);
        self.domain.finish_context(ctx);
        // Refund the task budget strictly *before* publishing `rec.exit = Some(...)` under
        // `self.threads` so any joiner that observes completion via `thread.join` (acquire on
        // `self.threads`) is guaranteed to see the refunded slot if it immediately re-spawns (#3214).
        self.budgets.refund_tasks(self.domain.budget, 1);
        let waitable = {
            let mut tbl = self.threads.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ChildSlot::Thread(rec)) = tbl.table.get_mut(slot as usize) {
                if rec.exit.is_none() && (rec.ctx.is_none() || rec.ctx == Some(ctx)) {
                    rec.exit = Some(exit.clone());
                    Some(rec.waitable)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if exit.is_domain_terminal() {
            self.finish_domain(exit);
        } else {
            if let Some(waitable) = waitable {
                self.waits
                    .notify_all(WaitKey::Object(waitable), WakeReason::Ready);
            }
            // #3166: if this domain's root already returned while threads were alive, finalize the
            // domain once the last thread finishes.
            let pending_root = self
                .root_exit
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(re) = pending_root {
                if !self.domain.has_live_threads() {
                    self.finish_domain(re);
                }
            }
        }
    }

    /// Record `info` as `rec.parked`, keeping `timed_parked_fibers` synchronized with the count of
    /// fibers currently parked with a finite deadline.
    #[inline]
    pub(crate) fn set_fiber_parked(&self, rec: &mut FiberRecord, info: FiberParkInfo) {
        let had_deadline = rec.parked.as_ref().is_some_and(|p| p.deadline.is_some());
        let has_deadline = info.deadline.is_some();
        rec.parked = Some(info);
        match (had_deadline, has_deadline) {
            (false, true) => {
                self.timed_parked_fibers.fetch_add(1, Ordering::Release);
            }
            (true, false) => {
                self.timed_parked_fibers.fetch_sub(1, Ordering::Release);
            }
            _ => {}
        }
    }

    /// Take `rec.parked`, decrementing `timed_parked_fibers` if the cleared park had a deadline.
    #[inline]
    pub(crate) fn take_fiber_parked(&self, rec: &mut FiberRecord) -> Option<FiberParkInfo> {
        let taken = rec.parked.take();
        if taken.as_ref().is_some_and(|p| p.deadline.is_some()) {
            self.timed_parked_fibers.fetch_sub(1, Ordering::Release);
        }
        taken
    }

    #[inline]
    pub(crate) fn expire_fiber_if_timed_out(&self, _handle: i64) {
        if self.timed_parked_fibers.load(Ordering::Acquire) == 0 {
            return;
        }
        self.expire_fiber_if_timed_out_slow();
    }

    #[cold]
    #[inline(never)]
    fn expire_fiber_if_timed_out_slow(&self) {
        let mut expired = Vec::new();
        self.fibers.for_each_mut(|_ctx, rec| {
            if let Some(ref p) = rec.parked {
                if p.deadline
                    .is_some_and(|dl| self.runtime.deadline_expired(dl))
                {
                    expired.push((p.key, p.ctx));
                }
            }
        });
        for (key, ctx) in expired {
            self.waits.cancel(key, ctx, WakeReason::Timeout);
        }
    }

    pub(crate) fn earliest_fiber_deadline(&self) -> Option<Deadline> {
        let mut earliest: Option<Deadline> = None;
        self.fibers.for_each_mut(|_ctx, rec| {
            if let Some(dl) = rec.parked.as_ref().and_then(|p| p.deadline) {
                earliest = Some(match earliest {
                    Some(prev) => prev.min(dl),
                    None => dl,
                });
            }
        });
        earliest
    }

    pub(crate) fn fiber_park_slot(
        &self,
        handle: i64,
    ) -> Option<(WaitKey, Arc<WaitSlot>, Option<Deadline>, ContextId)> {
        self.fibers
            .with_handle_mut(handle, |rec| {
                rec.parked
                    .as_ref()
                    .map(|p| (p.key, Arc::clone(&p.slot), p.deadline, p.ctx))
            })
            .flatten()
    }

    /// Revoke every §12a parked `ServeHandler` owned by `carrier_id` immediately when that serving
    /// vCPU finishes (`#2742`), failing their parked callers with `CAP_REVOKED` (`-EBADF`).
    /// During a durable freeze (`is_frame_freezing()`), handlers are captured rather than revoked.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) fn revoke_carrier_serve_handlers(&self, carrier_id: CarrierId) {
        if self.is_frame_freezing() {
            return;
        }
        let handlers = self
            .parked_serve_handlers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&carrier_id);
        if let Some(list) = handlers {
            for h in list {
                self.domain.finish_context(h.handler_ctx);
                let already = self
                    .active_serve_reqs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&h.req.call_id)
                    .is_some_and(|r| r.replied);
                if !already {
                    self.serve.complete(
                        &self.waits,
                        &h.req,
                        temen_kernel::SvcReply::Err(temen_ir::errno::EBADF),
                    );
                }
            }
        }
    }

    /// Drop all live/abandoned fibers in this domain (must be called only after all OS threads
    /// in the domain have joined, breaking any `DomainWorld -> FiberRecord -> KernelFiber ->
    /// CraneliftBridge -> Arc<DomainWorld>` reference cycle).
    pub(crate) fn clear_fibers(&self) {
        self.fibers.clear();
        self.restored_serves
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        {
            let freezing = self.is_frame_freezing();
            let all: Vec<_> = self
                .parked_serve_handlers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .drain()
                .flat_map(|(_, v)| v)
                .collect();
            if !freezing {
                for h in all {
                    self.domain.finish_context(h.handler_ctx);
                    let already = self
                        .active_serve_reqs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&h.req.call_id)
                        .is_some_and(|r| r.replied);
                    if !already {
                        self.serve.complete(
                            &self.waits,
                            &h.req,
                            temen_kernel::SvcReply::Err(temen_ir::errno::EBADF),
                        );
                    }
                }
            }
        }
    }

    pub(crate) fn join_all_os_threads(&self) {
        let _ = self.os_threads.drain(true);
    }

    pub(crate) fn join_all_os_threads_nonempty(&self) -> bool {
        self.os_threads.drain(false)
    }

    /// Recursively join all OS threads belonging to this domain and every live/orphan child
    /// domain so detached children's unwinds, traps, and budget refunds settle completely before
    /// a durable freeze snapshot captures `budget_usage` and child memory (`#3034`, `#3038`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) fn join_all_subtree_os_threads(&self) {
        loop {
            let mut progressed = self.join_all_os_threads_nonempty();
            let mut children = self.live_child_domains();
            {
                let orphans = self
                    .orphan_children_at_freeze
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                for o in orphans.iter() {
                    if !children.iter().any(|c| c.domain.id == o.domain.id) {
                        children.push(Arc::clone(o));
                    }
                }
            }
            for ch in children {
                if self.runtime.join_domain_thread(ch.domain.id) {
                    progressed = true;
                }
                if ch.join_all_subtree_os_threads_once() {
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
        self.join_all_os_threads();
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    fn join_all_subtree_os_threads_once(&self) -> bool {
        let mut progressed = self.join_all_os_threads_nonempty();
        let mut children = self.live_child_domains();
        {
            let orphans = self
                .orphan_children_at_freeze
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for o in orphans.iter() {
                if !children.iter().any(|c| c.domain.id == o.domain.id) {
                    children.push(Arc::clone(o));
                }
            }
        }
        for ch in children {
            if self.runtime.join_domain_thread(ch.domain.id) {
                progressed = true;
            }
            if ch.join_all_subtree_os_threads_once() {
                progressed = true;
            }
        }
        progressed
    }

    pub(crate) fn can_detect_parallel_deadlock(&self) -> bool {
        !self.runtime.is_external_wake()
            && !self.runtime.has_in_flight_offloads()
            && !self.runtime.has_deadline.load(Ordering::Relaxed)
            && !self.waits.has_pending_wakes()
            && !self.domain.poll_flags().contains(PollFlags::FREEZE)
            && !self.is_frame_freezing()
    }

    pub(crate) fn enter_spawned_carrier(self: &Arc<Self>) -> SpawnedCarrierGuard {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        self.disable_flat_mem_access();
        self.runtime.carrier_wake_seq.fetch_add(1, Ordering::SeqCst);
        self.runtime
            .carrier_state
            .fetch_add(1u64 << 32, Ordering::SeqCst);
        SpawnedCarrierGuard {
            world: Arc::clone(self),
        }
    }

    /// Confirm a candidate all-carriers-blocked parallel deadlock without TOCTOU against
    /// concurrent offload completions or carrier wakes (`#3214`).
    pub(crate) fn confirm_parallel_deadlock(
        &self,
        mut still_blocked: impl FnMut() -> bool,
    ) -> bool {
        loop {
            let seq1 = self.runtime.carrier_wake_seq.load(Ordering::SeqCst);
            let cur = self.runtime.carrier_state.load(Ordering::SeqCst);
            let live = (cur >> 32) as u32;
            let blocked = cur as u32;
            if live == 0 || blocked < live || !still_blocked() {
                return false;
            }
            if !self.can_detect_parallel_deadlock() {
                self.runtime.notify_pump();
                return false;
            }
            let seq2 = self.runtime.carrier_wake_seq.load(Ordering::SeqCst);
            let cur2 = self.runtime.carrier_state.load(Ordering::SeqCst);
            if seq2 == seq1 && cur2 == cur && still_blocked() {
                return true;
            }
        }
    }

    fn leave_spawned_carrier(&self) {
        crate::powerbox::flush_carrier_deferred_handoffs(&self.waits);
        self.runtime.carrier_wake_seq.fetch_add(1, Ordering::SeqCst);
        let prev = self
            .runtime
            .carrier_state
            .fetch_sub(1u64 << 32, Ordering::SeqCst);
        let remaining = ((prev >> 32) as u32).saturating_sub(1);
        let blocked = prev as u32;
        if remaining > 0 && blocked >= remaining && self.confirm_parallel_deadlock(|| true) {
            self.runtime.abort_all_domains_deadlock();
        }
    }

    /// Block a carrier on an untimed [`WaitSlot`], settling every live domain with
    /// [`Trap::ThreadFault`] immediately if every live carrier across the entire runtime is
    /// blocked untimed with no external wake and no deadline watchdog (`#1639` / `#3204` / `#3214`
    /// / `#3223`), or notifying [`crate::ParallelRun`]'s pump signal when `external_wake` is armed.
    pub(crate) fn wait_slot_untimed(&self, slot: &Arc<WaitSlot>) -> Result<WakeReason, Trap> {
        crate::powerbox::flush_carrier_deferred_handoffs(&self.waits);
        if let Some(packed) =
            slot.attach_untimed_carrier(&self.runtime.carrier_state, &self.runtime.carrier_wake_seq)
        {
            let live = (packed >> 32) as u32;
            let blocked = packed as u32;
            if live > 0
                && blocked >= live
                && self.confirm_parallel_deadlock(|| slot.poll().is_none())
            {
                slot.detach_untimed_carrier();
                self.runtime.abort_all_domains_deadlock();
                return Err(Trap::ThreadFault);
            }
        }
        let reason = slot.wait_blocking();
        slot.detach_untimed_carrier();
        Ok(reason)
    }

    /// Block a parallel carrier while its domain is paused (`SIGSTOP`/`SIGTSTP`), participating in
    /// the global `carrier_state` deadlock detector via `wait_doorbell_untimed_checked` so
    /// `SIGCONT` (`set_paused(false)` -> `on_wake` -> `notify_pump`) drains this carrier's blocked
    /// count synchronously before the waker returns, eliminating any race with the waker parking
    /// immediately afterward (e.g. `kill(cpid, SIGCONT); waitpid(cpid, 0);`).
    pub(crate) fn wait_while_paused_with_deadlock_check(&self) -> Result<bool, Trap> {
        #[cfg(not(target_family = "wasm"))]
        {
            loop {
                let epoch = self.runtime.doorbell_epoch();
                let pf = self.domain.poll_flags();
                if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                    return Ok(false);
                }
                if !self.domain.is_paused() || pf.contains(PollFlags::FREEZE) {
                    return Ok(true);
                }
                self.runtime.wait_doorbell_untimed_checked(epoch, || {
                    if self.runtime.is_external_wake() || self.runtime.has_in_flight_offloads() {
                        return false;
                    }
                    if self.waits.has_pending_wakes() {
                        return false;
                    }
                    let pf = self.domain.poll_flags();
                    self.domain.is_paused()
                        && !pf.contains(PollFlags::FREEZE)
                        && !pf.contains(PollFlags::ENDED)
                        && !pf.contains(PollFlags::KILL)
                })?;
            }
        }
        #[cfg(target_family = "wasm")]
        {
            Ok(self.domain.wait_while_paused())
        }
    }

    /// Foreign memory id of this domain's window (`Some(id)` for a browser `Region::Foreign`).
    pub(crate) fn foreign_window_id(&self) -> Option<u32> {
        self.image()
            .bytecode_mem
            .as_ref()
            .and_then(|m| m.foreign_id())
    }

    /// Record the active parallel tier-up `(module_id, ProgramEmit)` for this domain (`#2443`).
    pub(crate) fn set_parallel_tier_info(&self, module: u32, emit: crate::tierup::ProgramEmit) {
        *self
            .parallel_tier_info
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some((module, emit));
    }

    /// Retrieve the active parallel tier-up `(module_id, ProgramEmit)` for this domain (`#2443`).
    pub(crate) fn parallel_tier_info(&self) -> Option<(u32, crate::tierup::ProgramEmit)> {
        self.parallel_tier_info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Claim an emitted-tier context slot `1..child_window_contexts` in this domain's foreign
    /// window header for a spawned thread (`#2443`). Slot `0` is permanently reserved for the
    /// domain's root task. Returns `None` when all slots are busy (the thread runs interpreted).
    pub(crate) fn try_acquire_foreign_ctx_slot(self: &Arc<Self>) -> Option<ForeignContextGuard> {
        let cap = self.runtime.child_window_contexts().min(64);
        if cap <= 1 {
            return None;
        }
        let mut cur = self.foreign_ctx_slots.load(Ordering::Acquire);
        loop {
            let mut found = None;
            for slot in 1..cap {
                if cur & (1u64 << slot) == 0 {
                    found = Some(slot);
                    break;
                }
            }
            let slot = found?;
            match self.foreign_ctx_slots.compare_exchange_weak(
                cur,
                cur | (1u64 << slot),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(ForeignContextGuard {
                        world: Arc::clone(self),
                        slot,
                    });
                }
                Err(next) => cur = next,
            }
        }
    }

    fn release_foreign_ctx_slot(&self, slot: u32) {
        if slot > 0 && slot < 64 {
            self.foreign_ctx_slots
                .fetch_and(!(1u64 << slot), Ordering::Release);
        }
    }
}

/// RAII guard owning a non-zero emitted-tier context slot in a foreign detached child window
/// header (`#2443`). Dropping releases the slot for subsequent threads.
pub(crate) struct ForeignContextGuard {
    world: Arc<DomainWorld>,
    slot: u32,
}

impl Drop for ForeignContextGuard {
    fn drop(&mut self) {
        self.world.release_foreign_ctx_slot(self.slot);
    }
}

/// RAII guard tracking a spawned parallel carrier thread for linearizable last-sleeper
/// deadlock detection and pump idle detection.
pub(crate) struct SpawnedCarrierGuard {
    world: Arc<DomainWorld>,
}

impl Drop for SpawnedCarrierGuard {
    fn drop(&mut self) {
        self.world.leave_spawned_carrier();
    }
}

/// Active nested fiber frame pushed onto a Carrier when `cont.resume` runs a `GuestFiber` inline.
#[derive(Clone)]
pub(crate) struct ActiveFiber {
    pub(crate) handle: i64,
    ctx: ContextId,
    resumer_ctx: ContextId,
    resumer_kind: ContextKind,
    pub(crate) resumer_exec: ExecState,
    block: bool,
}

/// Active nested `ServeHandler` frame pushed onto a Carrier (`#744`/`#2742`) so the handler runs
/// in the same step loop, shares `task.tls`, lends tier-up state, and can park into
/// `task.parked_serves` without blocking the serving vCPU.
struct ActiveServe {
    req: temen_kernel::SvcRequest,
    func_idx: u32,
    handler_ctx: ContextId,
    resumer_ctx: ContextId,
    resumer_kind: ContextKind,
    resumer_exec: ExecState,
    served: i64,
    wait: bool,
    timeout_ns: Option<i64>,
}

/// A §12a Bytecode `ServeHandler` that parked mid-call (e.g. on a self-call, parent live offer,
/// futex, or pipe) and is owned by the serving [`CarrierTask`] (or staged on `world.restored_serves`
/// across thaw). Dropping it revokes the pending wait and completes any unreplied caller with
/// `CAP_REVOKED` (`-EBADF`, `#2742`), unless the domain is mid-freeze (`#3374`).
pub(crate) struct ParkedBytecodeServe {
    pub(crate) world: Arc<DomainWorld>,
    pub(crate) req: Option<temen_kernel::SvcRequest>,
    pub(crate) func_idx: u32,
    pub(crate) tls: i64,
    pub(crate) handler_ctx: ContextId,
    pub(crate) exec: Option<ExecState>,
    pub(crate) key: WaitKey,
    pub(crate) slot: Arc<WaitSlot>,
    pub(crate) deadline: Option<Deadline>,
    pub(crate) park_kind: ParkKind,
}

impl Drop for ParkedBytecodeServe {
    fn drop(&mut self) {
        if let Some(req) = self.req.take() {
            if self.world.is_frame_freezing() {
                return;
            }
            let _ = self
                .world
                .waits
                .cancel(self.key, self.handler_ctx, WakeReason::Revoked);
            self.world
                .pending_live_calls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&self.handler_ctx);
            self.world.domain.finish_context(self.handler_ctx);
            let already = self
                .world
                .active_serve_reqs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&req.call_id)
                .is_some_and(|r| r.replied);
            if !already {
                self.world.serve.complete(
                    &self.world.waits,
                    &req,
                    temen_kernel::SvcReply::Err(temen_ir::errno::EBADF),
                );
            }
        }
    }
}

enum NextServeAction {
    /// Pushed the next `ActiveServe` handler frame onto `task`; continue stepping.
    Pushed,
    /// Delivered a final result (`served` count or errno) into `task.exec`; continue stepping.
    Delivered,
    /// Queue was empty with `served == 0` and no parked handlers; fall through to `dispatch_cap_call`.
    Empty,
    /// Serving carrier must pause/block waiting on either inbox arrival or a parked handler's wake.
    WaitServe(Box<CarrierPause>),
    /// Terminal trap while starting/finishing a serve handler.
    Trap(Trap),
}

#[allow(clippy::too_many_arguments)]
fn push_serve_frame(
    task: &mut CarrierTask,
    req: temen_kernel::SvcRequest,
    func_idx: u32,
    handler_ctx: ContextId,
    mut handler_exec: ExecState,
    served: i64,
    wait: bool,
    timeout_ns: Option<i64>,
) {
    let lent = task.exec.take_tierup();
    handler_exec.restore_tierup(lent);
    let resumer_exec = std::mem::replace(&mut task.exec, handler_exec);
    let call_id = req.call_id;
    task.serve_stack.push(ActiveServe {
        req,
        func_idx,
        handler_ctx,
        resumer_ctx: task.ctx,
        resumer_kind: task.kind,
        resumer_exec,
        served,
        wait,
        timeout_ns,
    });
    task.ctx = handler_ctx;
    task.kind = ContextKind::ServeHandler(call_id);
}

/// Advance the §12a Bytecode serve loop (`svc.poll` / `svc.wait`) for `task`:
/// 0. Claim any thawed `ServeHandler` continuations staged in `world.restored_serves` (`#3374`).
/// 1. Resume any ready handler in `task.parked_serves`.
/// 2. Pop and start the next queued `SvcRequest` from `world.serve`.
/// 3. Return `served` when `!wait || served > 0`, fall through to `dispatch_cap_call` when
///    `parked_serves` is empty, or park the serving carrier on `ParkKind::ServeWait` waiting for
///    either a new inbox request or any parked handler's wake (`#2742`).
fn advance_serve_loop(
    world: &Arc<DomainWorld>,
    code: &Code,
    task: &mut CarrierTask,
    mut served: i64,
    wait: bool,
    timeout_ns: Option<i64>,
) -> NextServeAction {
    loop {
        let restored = world.take_restored_serves();
        if !restored.is_empty() {
            task.parked_serves.extend(restored);
        }
        let handoff_n = world.serve.take_handoff_served();
        if handoff_n > 0 {
            served = served.saturating_add(handoff_n.min(i64::MAX as u64) as i64);
        }
        // 1. Resume any ready parked `ServeHandler` owned by this carrier.
        let mut ready_idx: Option<(usize, WakeReason)> = None;
        for i in 0..task.parked_serves.len() {
            let reason = if let Some(r) = task.parked_serves[i].slot.poll() {
                Some(r)
            } else if task.parked_serves[i]
                .deadline
                .is_some_and(|dl| world.runtime.deadline_expired(dl))
            {
                let h = &task.parked_serves[i];
                if world
                    .waits
                    .cancel(h.key, h.handler_ctx, WakeReason::Timeout)
                {
                    Some(WakeReason::Timeout)
                } else {
                    Some(h.slot.poll().unwrap_or(WakeReason::Timeout))
                }
            } else {
                None
            };
            if let Some(r) = reason {
                ready_idx = Some((i, r));
                break;
            }
        }
        if let Some((idx, reason)) = ready_idx {
            let mut h = task.parked_serves.remove(idx);
            let req = h.req.take().expect("parked serve has req");
            let mut exec = h.exec.take().expect("parked serve has exec");
            if matches!(reason, WakeReason::Freeze) {
                if world.trigger_frame_freeze() {
                    match h.park_kind {
                        ParkKind::Futex | ParkKind::CapCall => exec.rewind_for_reexec(),
                        ParkKind::CapFutex { .. } => {
                            exec.deliver_results(&[i64::from(WAIT_OK)]);
                        }
                        ParkKind::Reexec | ParkKind::ServeWait | ParkKind::PageFault { .. } => {}
                    }
                    h.req = Some(req);
                    h.exec = Some(exec);
                    task.parked_serves.push(h);
                    task.serve_wait_deadline = None;
                    task.exec.rewind_for_reexec();
                    return NextServeAction::WaitServe(Box::new(CarrierPause::Frozen));
                }
                let outcome = crate::powerbox::finish_serve_request(
                    world,
                    &req,
                    h.func_idx,
                    h.handler_ctx,
                    InlineOutcome::Trapped(Trap::OutOfFuel),
                );
                return match outcome {
                    CapOutcome::Ready(vals) => {
                        task.serve_wait_deadline = None;
                        if served > 0 {
                            task.exec.deliver_results(&[served]);
                        } else {
                            task.exec.deliver_results(&vals);
                        }
                        NextServeAction::Delivered
                    }
                    CapOutcome::Trap(tr) => NextServeAction::Trap(tr),
                    CapOutcome::Park { .. } => unreachable!(),
                };
            }
            let mut trap_err: Option<Trap> = None;
            match h.park_kind.clone() {
                ParkKind::Futex => match wake_to_futex_status(reason) {
                    Ok(st) => exec.deliver_i32(st),
                    Err(t) => trap_err = Some(t),
                },
                ParkKind::CapFutex { .. } => match wake_to_futex_status(reason) {
                    Ok(st) => exec.deliver_results(&[i64::from(st)]),
                    Err(t) => trap_err = Some(t),
                },
                ParkKind::Reexec | ParkKind::ServeWait => {
                    let pf = world.domain.poll_flags();
                    if matches!(reason, WakeReason::Revoked)
                        && (pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL))
                    {
                        let fallback = if pf.contains(PollFlags::KILL) {
                            Trap::Killed
                        } else {
                            Trap::OutOfFuel
                        };
                        trap_err = Some(
                            world
                                .domain
                                .terminal_exit()
                                .and_then(|e| match e {
                                    ContextExit::Trapped(t) => Some(t),
                                    ContextExit::Exited(c) => Some(Trap::Exit(c)),
                                    ContextExit::Returned(_) => None,
                                })
                                .unwrap_or(fallback),
                        );
                    }
                }
                ParkKind::CapCall => match reason {
                    WakeReason::Freeze => unreachable!("handled above"),
                    WakeReason::Revoked => {
                        let pf = world.domain.poll_flags();
                        if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                            let fallback = if pf.contains(PollFlags::KILL) {
                                Trap::Killed
                            } else {
                                Trap::OutOfFuel
                            };
                            trap_err = Some(
                                world
                                    .domain
                                    .terminal_exit()
                                    .and_then(|e| match e {
                                        ContextExit::Trapped(t) => Some(t),
                                        ContextExit::Exited(c) => Some(Trap::Exit(c)),
                                        ContextExit::Returned(_) => None,
                                    })
                                    .unwrap_or(fallback),
                            );
                        } else {
                            exec.rewind_for_reexec();
                        }
                    }
                    WakeReason::Timeout
                        if h.key == WaitKey::Object(world.serve.inbox_waitable()) =>
                    {
                        exec.deliver_results(&[0]);
                    }
                    WakeReason::Ready
                    | WakeReason::NotEqual
                    | WakeReason::Timeout
                    | WakeReason::Interrupted
                    | WakeReason::Paused => {
                        exec.rewind_for_reexec();
                    }
                },
                ParkKind::PageFault { reply, addr } => {
                    let pf = world.domain.poll_flags();
                    if matches!(reason, WakeReason::Revoked)
                        && (pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL))
                    {
                        let fallback = if pf.contains(PollFlags::KILL) {
                            Trap::Killed
                        } else {
                            Trap::OutOfFuel
                        };
                        trap_err = Some(
                            world
                                .domain
                                .terminal_exit()
                                .and_then(|e| match e {
                                    ContextExit::Trapped(t) => Some(t),
                                    ContextExit::Exited(c) => Some(Trap::Exit(c)),
                                    ContextExit::Returned(_) => None,
                                })
                                .unwrap_or(fallback),
                        );
                    } else if !matches!(reply.take(), Some(temen_kernel::SvcReply::Ok(_))) {
                        world.record_fault_addr(addr);
                        trap_err = Some(Trap::MemoryFault);
                    }
                }
            }
            if let Some(t) = trap_err {
                let outcome = crate::powerbox::finish_serve_request(
                    world,
                    &req,
                    h.func_idx,
                    h.handler_ctx,
                    InlineOutcome::Trapped(t),
                );
                match outcome {
                    CapOutcome::Ready(vals) => {
                        task.serve_wait_deadline = None;
                        if served > 0 {
                            task.exec.deliver_results(&[served]);
                        } else {
                            task.exec.deliver_results(&vals);
                        }
                        return NextServeAction::Delivered;
                    }
                    CapOutcome::Trap(tr) => return NextServeAction::Trap(tr),
                    CapOutcome::Park { .. } => unreachable!(),
                }
            }
            push_serve_frame(
                task,
                req,
                h.func_idx,
                h.handler_ctx,
                exec,
                served,
                wait,
                timeout_ns,
            );
            return NextServeAction::Pushed;
        }

        // 2. Pop the next queued `SvcRequest` from the inbox (unless a freeze is active).
        if world.is_frame_freezing()
            || (world.domain.poll_flags().contains(PollFlags::FREEZE)
                && world.trigger_frame_freeze())
        {
            task.serve_wait_deadline = None;
            task.exec.rewind_for_reexec();
            return NextServeAction::WaitServe(Box::new(CarrierPause::Frozen));
        }
        match world.serve.try_pop() {
            Ok(Some(req)) => match crate::powerbox::start_serve_request(world, req) {
                Ok((req, func_idx, handler_ctx)) => {
                    let handler_exec = match ExecState::new_entry(code, func_idx, &req.args) {
                        Ok(e) => e,
                        Err(t) => {
                            let outcome = crate::powerbox::finish_serve_request(
                                world,
                                &req,
                                func_idx,
                                handler_ctx,
                                InlineOutcome::Trapped(t),
                            );
                            match outcome {
                                CapOutcome::Ready(vals) => {
                                    task.serve_wait_deadline = None;
                                    if served > 0 {
                                        task.exec.deliver_results(&[served]);
                                    } else {
                                        task.exec.deliver_results(&vals);
                                    }
                                    return NextServeAction::Delivered;
                                }
                                CapOutcome::Trap(tr) => return NextServeAction::Trap(tr),
                                CapOutcome::Park { .. } => unreachable!(),
                            }
                        }
                    };
                    push_serve_frame(
                        task,
                        req,
                        func_idx,
                        handler_ctx,
                        handler_exec,
                        served,
                        wait,
                        timeout_ns,
                    );
                    return NextServeAction::Pushed;
                }
                Err(crate::powerbox::StartServeErr::Skipped) => continue,
            },
            Err(e) => {
                task.serve_wait_deadline = None;
                task.exec
                    .deliver_results(&[if served > 0 { served } else { e }]);
                return NextServeAction::Delivered;
            }
            Ok(None) => {
                if !wait || served > 0 {
                    task.serve_wait_deadline = None;
                    task.exec.deliver_results(&[served]);
                    return NextServeAction::Delivered;
                }
                if timeout_ns == Some(0)
                    || task
                        .serve_wait_deadline
                        .is_some_and(|dl| world.runtime.deadline_remaining(dl).is_zero())
                    || world.serve.take_client_gone()
                {
                    task.serve_wait_deadline = None;
                    task.exec.deliver_results(&[0]);
                    return NextServeAction::Delivered;
                }
                if task.parked_serves.is_empty() {
                    task.serve_wait_deadline = None;
                    return NextServeAction::Empty;
                }
                let inbox_key = WaitKey::Object(world.serve.inbox_waitable());
                let spec = WaiterSpec {
                    domain: world.domain.id,
                    ctx: task.ctx,
                    kind: task.kind,
                    interruptible: true,
                };
                match world.waits.register_object_checked(
                    inbox_key,
                    spec,
                    || {
                        world.domain.poll_flags().is_empty()
                            && !world.is_frame_freezing()
                            && world.serve.should_wait_inbox()
                            && !task.has_ready_parked_serve(&world.runtime)
                    },
                    || world.domain.is_interrupt_pending(),
                ) {
                    RegisteredPark::Immediate(_) => continue,
                    RegisteredPark::Paused => {
                        task.exec.rewind_for_reexec();
                        return NextServeAction::WaitServe(Box::new(CarrierPause::Paused));
                    }
                    RegisteredPark::Interrupted => {
                        if let Some(pause) = handle_cap_interrupted(world, task) {
                            return NextServeAction::WaitServe(Box::new(pause));
                        }
                        continue;
                    }
                    RegisteredPark::Revoked => {
                        let fallback = if world.domain.poll_flags().contains(PollFlags::KILL) {
                            Trap::Killed
                        } else {
                            Trap::OutOfFuel
                        };
                        let exit = world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(fallback));
                        return NextServeAction::WaitServe(Box::new(CarrierPause::Finished(exit)));
                    }
                    RegisteredPark::Parked { slot, .. } => {
                        let earliest = task.earliest_serve_deadline(&world.runtime);
                        let earliest_ns = earliest.map(|dl| {
                            world
                                .runtime
                                .deadline_remaining(dl)
                                .as_nanos()
                                .min(u64::MAX as u128) as u64
                        });
                        task.exec.rewind_for_reexec();
                        return NextServeAction::WaitServe(Box::new(CarrierPause::BlockOn {
                            key: inbox_key,
                            slot,
                            deadline: earliest,
                            timeout_ns: earliest_ns,
                            kind: ParkKind::ServeWait,
                        }));
                    }
                }
            }
        }
    }
}

/// Suspend the active `ServeHandler` on top of `task.serve_stack` into `task.parked_serves` and
/// immediately advance the serve loop so the serving vCPU can handle other requests (including
/// self-calls, `#2742`) or return from `svc.poll`.
#[allow(clippy::too_many_arguments)]
fn park_active_serve(
    world: &Arc<DomainWorld>,
    code: &Code,
    task: &mut CarrierTask,
    key: WaitKey,
    slot: Arc<WaitSlot>,
    deadline: Option<Deadline>,
    park_kind: ParkKind,
) -> Option<CarrierPause> {
    let serve = task.serve_stack.pop().expect("ServeHandler on serve_stack");
    let lent = task.exec.take_tierup();
    let handler_exec = std::mem::replace(&mut task.exec, serve.resumer_exec);
    task.exec.restore_tierup(lent);
    task.ctx = serve.resumer_ctx;
    task.kind = serve.resumer_kind;
    task.parked_serves.push(ParkedBytecodeServe {
        world: Arc::clone(world),
        req: Some(serve.req),
        func_idx: serve.func_idx,
        tls: task.tls,
        handler_ctx: serve.handler_ctx,
        exec: Some(handler_exec),
        key,
        slot,
        deadline,
        park_kind,
    });
    match advance_serve_loop(
        world,
        code,
        task,
        serve.served,
        serve.wait,
        serve.timeout_ns,
    ) {
        NextServeAction::Pushed | NextServeAction::Delivered => None,
        NextServeAction::WaitServe(pause) => Some(*pause),
        NextServeAction::Trap(t) => Some(CarrierPause::Finished(ContextExit::Trapped(t))),
        NextServeAction::Empty => {
            task.exec.rewind_for_reexec();
            None
        }
    }
}

/// Action returned by [`step_carrier_once`] to tell either the Cooperative or Parallel loop
/// whether the context finished, yielded, paused, or needs to block on a [`WaitSlot`].
pub(crate) enum CarrierPause {
    Finished(ContextExit),
    Yielded,
    Paused,
    /// Host-captured `FrameSnap` freeze fired at a safepoint or cap boundary (`#3318`).
    Frozen,
    BlockOn {
        key: WaitKey,
        slot: Arc<WaitSlot>,
        deadline: Option<Deadline>,
        timeout_ns: Option<u64>,
        kind: ParkKind,
    },
    SpawnCoop {
        ctx: ContextId,
        slot: u16,
        exec: ExecState,
        tls: i64,
        entry: Option<(u32, Vec<i64>)>,
    },
    TierUp {
        module: u32,
        func: u32,
        argv: Box<[i64]>,
        mapped: u64,
        memory: Option<u32>,
    },
    JitInvoke {
        unit_id: u32,
        wasm: Arc<[u8]>,
        argv: Box<[i64]>,
        params: Box<[temen_ir::ValType]>,
        results: Box<[temen_ir::ValType]>,
        mapped: u64,
        memory: Option<u32>,
    },
    ExecCommitted {
        entry_func: u32,
        entry_args: Vec<i64>,
    },
}

#[derive(Clone)]
pub(crate) enum ParkKind {
    Futex,
    /// Fused `call.cap` doorbell `notify+wait` / `signal+wait` (`#3312`): delivers the futex
    /// status (`WAIT_OK` / `WAIT_NOT_EQUAL` / `WAIT_TIMED_OUT`) as an `i64` cap result without
    /// re-executing the notify side, and carries an optional single-woken-peer carrier hint.
    CapFutex {
        handoff_hint: Option<(temen_kernel::DomainId, ContextId)>,
    },
    Reexec,
    CapCall,
    ServeWait,
    PageFault {
        reply: Arc<temen_kernel::SvcReplySlot>,
        addr: u64,
    },
}

/// Per-Carrier execution bundle (owned exclusively by one Cooperative task or one Parallel OS
/// thread).
pub(crate) struct CarrierTask {
    pub(crate) ctx: ContextId,
    pub(crate) kind: ContextKind,
    pub(crate) exec: ExecState,
    pub(crate) fiber_stack: Vec<ActiveFiber>,
    serve_stack: Vec<ActiveServe>,
    parked_serves: Vec<ParkedBytecodeServe>,
    serve_wait_deadline: Option<Deadline>,
    handoff_wait: Option<temen_kernel::HandoffWaitToken>,
    pub(crate) tls: i64,
    pub(crate) thread_slot: Option<u16>,
    /// Context slot inside a foreign window header (`0` for root/single-context, `1..n` for
    /// spawned child threads, `#2443`).
    foreign_ctx_slot: u32,
    /// Owning RAII guard for `foreign_ctx_slot` on a spawned parallel child thread (`#3352`).
    /// Dropped strictly before `finish_thread` publishes `rec.exit` so a joiner waking from
    /// `thread.join` can immediately re-acquire the released slot.
    foreign_ctx_guard: Option<ForeignContextGuard>,
    /// When a `ParkKind::Futex` waiter is woken by `WakeReason::Paused`, defer rewinding the
    /// `atomic.wait` PC until the task actually resumes execution; if a freeze arrives while
    /// paused (or before the resumed task runs), we still have the `WaitKey` to decide whether
    /// `REVOKE_EXTERNAL_REGIONS` requires a spurious `WAIT_OK` instead of rewinding onto a
    /// revoked region.
    paused_futex_key: Option<WaitKey>,
}

impl CarrierTask {
    pub(crate) fn new_root(_world: &DomainWorld, exec: ExecState) -> CarrierTask {
        CarrierTask {
            ctx: ContextId(0),
            kind: ContextKind::Root,
            exec,
            fiber_stack: Vec::new(),
            serve_stack: Vec::new(),
            parked_serves: Vec::new(),
            serve_wait_deadline: None,
            handoff_wait: None,
            tls: 0,
            thread_slot: None,
            foreign_ctx_slot: 0,
            foreign_ctx_guard: None,
            paused_futex_key: None,
        }
    }

    pub(crate) fn new_root_with_tls(world: &DomainWorld, exec: ExecState, tls: i64) -> CarrierTask {
        let mut t = Self::new_root(world, exec);
        t.tls = tls;
        t
    }

    pub(crate) fn new_thread(ctx: ContextId, slot: u16, exec: ExecState, tls: i64) -> CarrierTask {
        CarrierTask {
            ctx,
            kind: ContextKind::Thread,
            exec,
            fiber_stack: Vec::new(),
            serve_stack: Vec::new(),
            parked_serves: Vec::new(),
            serve_wait_deadline: None,
            handoff_wait: None,
            tls,
            thread_slot: Some(slot),
            foreign_ctx_slot: 0,
            foreign_ctx_guard: None,
            paused_futex_key: None,
        }
    }

    /// Snapshot this task's execution state for a time-travel debugger checkpoint (`#3320`).
    pub(crate) fn clone_for_checkpoint(&self) -> CarrierTask {
        debug_assert!(
            self.serve_stack.is_empty() && self.parked_serves.is_empty(),
            "checkpoint deferred while active/parked serve frames hold live SvcRequest slots (#3338)"
        );
        CarrierTask {
            ctx: self.ctx,
            kind: self.kind,
            exec: self.exec.clone(),
            fiber_stack: self.fiber_stack.clone(),
            serve_stack: Vec::new(),
            parked_serves: Vec::new(),
            serve_wait_deadline: self.serve_wait_deadline,
            handoff_wait: None,
            tls: self.tls,
            thread_slot: self.thread_slot,
            foreign_ctx_slot: self.foreign_ctx_slot,
            foreign_ctx_guard: None,
            paused_futex_key: self.paused_futex_key,
        }
    }

    /// True while this task holds an in-flight `ActiveServe` or `ParkedBytecodeServe` whose
    /// one-shot `SvcReplySlot` cannot be duplicated across checkpoints (`#3338`).
    #[inline]
    pub(crate) fn has_active_serves(&self) -> bool {
        !self.serve_stack.is_empty() || !self.parked_serves.is_empty()
    }

    fn has_ready_parked_serve(&self, runtime: &Runtime) -> bool {
        self.parked_serves.iter().any(|h| {
            h.slot.poll().is_some() || h.deadline.is_some_and(|dl| runtime.deadline_expired(dl))
        })
    }

    fn earliest_serve_deadline(&self, runtime: &Runtime) -> Option<Deadline> {
        let mut best = self.serve_wait_deadline;
        for h in &self.parked_serves {
            if let Some(dl) = h.deadline {
                best = Some(match best {
                    Some(cur)
                        if runtime.deadline_remaining(cur) <= runtime.deadline_remaining(dl) =>
                    {
                        cur
                    }
                    _ => dl,
                });
            }
        }
        best
    }
}

pub(crate) fn wake_to_futex_status(reason: WakeReason) -> Result<i32, Trap> {
    match reason {
        WakeReason::Ready => Ok(WAIT_OK),
        WakeReason::NotEqual => Ok(WAIT_NOT_EQUAL),
        WakeReason::Timeout => Ok(WAIT_TIMED_OUT),
        WakeReason::Interrupted => Ok(WAIT_OK),
        WakeReason::Freeze | WakeReason::Revoked | WakeReason::Paused => Err(Trap::OutOfFuel),
    }
}

/// Resolve an interrupted `Step::CallCap` park (`WakeReason::Interrupted` or
/// `RegisteredPark::Interrupted`) while `task.exec.pending` is still active:
/// 1. Check terminal/pause flags first.
/// 2. Evaluate `PollAction::Upcall` (which invokes `hooks.take_upcall` and arms restart state).
/// 3. Resolve the underlying `CallCap` frame via `hooks.should_restart_park` (`rewind_for_reexec`
///    if `SA_RESTART`, else deliver `-EINTR`).
/// 4. Inject the signal handler frame on top so normal return lands on restart or `-EINTR` and
///    `longjmp` unwinds cleanly past both.
fn handle_cap_interrupted(
    world: &Arc<DomainWorld>,
    task: &mut CarrierTask,
) -> Option<CarrierPause> {
    let flags = world.domain.poll_flags();
    if flags.contains(PollFlags::ENDED) {
        let exit = world
            .domain
            .terminal_exit()
            .unwrap_or(ContextExit::Trapped(Trap::OutOfFuel));
        return Some(CarrierPause::Finished(exit));
    }
    if flags.contains(PollFlags::KILL) {
        let exit = world
            .domain
            .terminal_exit()
            .unwrap_or(ContextExit::Trapped(Trap::Killed));
        return Some(CarrierPause::Finished(exit));
    }
    if flags.contains(PollFlags::PAUSED) {
        task.exec.rewind_for_reexec();
        return Some(CarrierPause::Paused);
    }

    match world.domain.evaluate_poll(flags, task.exec.upcall_depth()) {
        PollAction::Terminate(trap) => {
            let exit = world
                .domain
                .terminal_exit()
                .unwrap_or(ContextExit::Trapped(trap));
            Some(CarrierPause::Finished(exit))
        }
        PollAction::Pause => {
            task.exec.rewind_for_reexec();
            Some(CarrierPause::Paused)
        }
        PollAction::Freeze => {
            if world.trigger_frame_freeze() {
                task.exec.rewind_for_reexec();
                Some(CarrierPause::Frozen)
            } else {
                Some(CarrierPause::Finished(ContextExit::Trapped(
                    Trap::OutOfFuel,
                )))
            }
        }
        PollAction::Upcall {
            func_idx,
            arg,
            alt_data_sp,
        } => {
            if world.domain.hooks().should_restart_park(world.domain.id) {
                task.exec.rewind_for_reexec();
            } else {
                task.exec.deliver_results(&[temen_ir::errno::EINTR]);
            }
            let img = world.image();
            match task.exec.inject_upcall(
                img.code(),
                func_idx,
                arg,
                alt_data_sp,
                temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
            ) {
                Ok(true) => None,
                Ok(false) => {
                    world.domain.hooks().upcall_finished(world.domain.id);
                    None
                }
                Err(t) => {
                    let exit = ContextExit::Trapped(t);
                    world.ctl.end(exit.clone());
                    Some(CarrierPause::Finished(exit))
                }
            }
        }
        PollAction::Continue => {
            // A sibling context in this domain may already have consumed the deliverable upcall
            // that triggered `interrupt_parks()` (e.g. a sibling thread calling `kill(self)`).
            // Honor `should_restart_park` so non-`SA_RESTART` signals still surface `-EINTR`.
            if world.domain.hooks().should_restart_park(world.domain.id) {
                task.exec.rewind_for_reexec();
            } else {
                task.exec.deliver_results(&[temen_ir::errno::EINTR]);
            }
            None
        }
    }
}

/// Advance `task` on `carrier_id` using ONE shared state-transition loop for both Cooperative and
/// Bind every staged `CapKind::Jit { table_idx: u32::MAX, config }` in `powerbox` to a fresh
/// `RuntimeJitTable` inside `jit` bound to this domain's linear memory size (`mem_log2`), and
/// initialize the domain's mutable dispatch table when `config.table_log2 > 0`.
fn bind_staged_jit_grants(
    powerbox: &mut Powerbox,
    engine: &Engine,
    mem_log2: Option<u8>,
    jit: &mut DomainJitState,
    wasm_emitter: Option<&crate::JitWasmEmitter>,
) -> Result<(), Trap> {
    let staged: Vec<(usize, JitGrantConfig)> = powerbox
        .caps
        .live()
        .filter_map(|(slot, entry)| match entry.kind {
            CapKind::Jit {
                table_idx: u32::MAX,
                config,
            } => Some((slot, config)),
            _ => None,
        })
        .collect();
    let max_log2 = staged
        .iter()
        .map(|(_, cfg)| cfg.table_log2)
        .max()
        .unwrap_or(0);
    if max_log2 > 0 {
        jit.init_fn_table(engine, max_log2);
    }
    for (slot, config) in staged {
        let idx = jit.tables.len() as u32;
        jit.tables.push(RuntimeJitTable::new(mem_log2, config));
        if let Some(entry) = powerbox.caps.get_mut(slot) {
            if let CapKind::Jit {
                ref mut table_idx, ..
            } = entry.kind
            {
                *table_idx = idx;
            }
        }
    }

    struct StagedCode {
        slot: usize,
        jit_name: String,
        blob: Vec<u8>,
        symtab: Option<Vec<u8>>,
    }
    let staged_codes: Vec<StagedCode> = powerbox
        .caps
        .live()
        .filter_map(|(slot, entry)| match &entry.kind {
            CapKind::Code(crate::powerbox::CodeCap::StagedJit(staged)) => Some(StagedCode {
                slot,
                jit_name: staged.jit_name.clone(),
                blob: staged.blob.clone(),
                symtab: staged.symtab.clone(),
            }),
            _ => None,
        })
        .collect();
    if !staged_codes.is_empty() {
        let empty_symtab = temen_encode::encode_symbol_table(&temen_ir::SymbolTable::default());
        for StagedCode {
            slot,
            jit_name,
            blob,
            symtab,
        } in staged_codes
        {
            let jit_handle = *powerbox.names.get(&jit_name).ok_or(Trap::CapFault)?;
            let jit_slot = match powerbox.caps.name(jit_handle) {
                temen_ir::handles::Named::Live(s) => s,
                _ => return Err(Trap::CapFault),
            };
            let table_idx = match powerbox.caps.get(jit_slot).map(|e| &e.kind) {
                Some(CapKind::Jit { table_idx, .. }) => *table_idx as usize,
                _ => return Err(Trap::CapFault),
            };
            let sym = symtab.as_deref().unwrap_or(&empty_symtab);
            let (module, _data) = crate::jit::validate_and_link_unit(&blob, mem_log2, sym)
                .map_err(|_| Trap::CapFault)?;
            let uses_ref = crate::jit::unit_uses_ref_func(&module.funcs);
            let unit_ir = temen_encode::encode_module(&module);
            if jit.tables.get(table_idx).is_none_or(|t| t.units_left == 0) {
                return Err(Trap::CapFault);
            }
            let ref_slots = if uses_ref {
                Some(
                    jit.reserve_ref_slots(module.funcs.len())
                        .ok_or(Trap::CapFault)?,
                )
            } else {
                None
            };
            let unit_id = jit.next_unit_id();
            let code = match crate::jit::compile_unit_for_engine(
                engine,
                &module,
                unit_id,
                ref_slots.as_deref(),
            ) {
                Ok(c) => c,
                Err(_) => {
                    if let Some(ref slots) = ref_slots {
                        jit.cancel_ref_slots(slots);
                    }
                    return Err(Trap::CapFault);
                }
            };
            jit.tables[table_idx].units_left -= 1;
            let geom = crate::JitEmitGeometry {
                win_log2: mem_log2,
                table_log2: (jit.table_log2 > 0).then_some(jit.table_log2),
            };
            let unit = Arc::new(crate::jit::RuntimeJitUnit::new(
                unit_id,
                unit_ir,
                ref_slots,
                &module,
                code,
                wasm_emitter,
                geom,
            ));
            let unit_idx = jit.commit_unit(table_idx, unit);
            if let Some(entry) = powerbox.caps.get_mut(slot) {
                entry.kind = CapKind::Code(crate::powerbox::CodeCap::JitUnit {
                    table_idx: table_idx as u32,
                    unit_idx,
                });
            }
        }
    }
    Ok(())
}

/// Pre-dispatch action returned by [`StepObserver::on_cap_pre`] (`#3320`).
pub(crate) enum CapPreAction {
    Continue,
    Replayed(Vec<i64>),
    ReplayPark { wake_turn: u64 },
}

/// Zero-cost observer trait parameterizing [`step_carrier_once_inner`] so [`RuntimeDebugSession`]
/// shares the single cooperative stepper in `driver.rs` instead of maintaining a duplicate `Step`
/// match loop (`#3320`, `INVARIANTS.md` #15).
///
/// Production cooperative and parallel paths monomorphize with [`NoopObserver`] (a ZST with
/// `SINGLE_STEP = false` and empty `#[inline(always)]` hooks), producing zero runtime overhead.
pub(crate) trait StepObserver {
    /// When `true`, step one IR instruction via `step_one_with_table` and yield after a single
    /// host boundary instead of looping for a full quantum.
    const SINGLE_STEP: bool = false;

    #[inline(always)]
    fn on_post_bc_step(&mut self, _task: &CarrierTask, _is_mem_fault: bool) {}

    #[inline(always)]
    fn on_value_op_done(&mut self) {}

    #[inline(always)]
    fn on_fuel_refilled(&mut self) {}

    #[inline(always)]
    fn on_futex_notify(
        &mut self,
        _world: &Arc<DomainWorld>,
        _key: WaitKey,
        _count: u32,
        _woken: u32,
    ) {
    }

    #[inline(always)]
    fn on_park_wait(&mut self, _world: &Arc<DomainWorld>, _ctx: ContextId, _addr: u64) {}

    #[inline(always)]
    fn on_park_cap_futex(&mut self, _world: &Arc<DomainWorld>, _ctx: ContextId, _key: WaitKey) {}

    #[inline(always)]
    fn before_thread_join(&mut self, _world: &Arc<DomainWorld>, _handle: i32) -> usize {
        0
    }

    #[inline(always)]
    fn on_join(&mut self, _world: &Arc<DomainWorld>, _ctx: ContextId, _child_ctx: usize) {}

    #[inline(always)]
    fn on_park_join(&mut self, _world: &Arc<DomainWorld>, _ctx: ContextId, _child_ctx: usize) {}

    #[inline(always)]
    fn on_cap_pre(
        &mut self,
        _world: &Arc<DomainWorld>,
        _task: &mut CarrierTask,
        _handle: i32,
        _type_id: u32,
        _op: u32,
    ) -> CapPreAction {
        CapPreAction::Continue
    }

    #[inline(always)]
    fn on_cap_ready(
        &mut self,
        _world: &Arc<DomainWorld>,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        _results: &[i64],
    ) {
    }

    #[inline(always)]
    fn on_cap_parked(
        &mut self,
        _world: &Arc<DomainWorld>,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        _interruptible: bool,
    ) {
    }

    #[inline(always)]
    fn on_replay_park(&mut self, _wake_turn: u64) {}
}

struct NoopObserver;
impl StepObserver for NoopObserver {}

/// Advance `task` on `carrier_id` using ONE shared state-transition loop for both Cooperative and
/// Parallel modes.
fn step_carrier_once(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    task: &mut CarrierTask,
    fuel: &mut FuelCell,
    parallel: bool,
    allow_coop_yields: bool,
    quantum_override: Option<u32>,
) -> CarrierPause {
    let mut noop = NoopObserver;
    step_carrier_once_with_observer(
        world,
        carrier_id,
        task,
        fuel,
        parallel,
        allow_coop_yields,
        quantum_override,
        &mut noop,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn step_carrier_once_with_observer<O: StepObserver>(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    task: &mut CarrierTask,
    fuel: &mut FuelCell,
    parallel: bool,
    allow_coop_yields: bool,
    quantum_override: Option<u32>,
    obs: &mut O,
) -> CarrierPause {
    if let Some(tok) = task.handoff_wait.take() {
        tok.leave(&mut task.tls);
    }
    let pause = step_carrier_once_inner(
        world,
        carrier_id,
        task,
        fuel,
        parallel,
        allow_coop_yields,
        quantum_override,
        obs,
    );
    crate::powerbox::flush_carrier_deferred_handoffs(&world.waits);
    pause
}

#[allow(clippy::too_many_arguments)]
fn step_carrier_once_inner<O: StepObserver>(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    task: &mut CarrierTask,
    fuel: &mut FuelCell,
    parallel: bool,
    allow_coop_yields: bool,
    quantum_override: Option<u32>,
    obs: &mut O,
) -> CarrierPause {
    let mut img = world.image();
    let cfg = StepConfig {
        quantum: if O::SINGLE_STEP {
            1
        } else if parallel {
            u32::MAX
        } else {
            quantum_override.unwrap_or(world.quantum).max(1)
        },
        max_call_depth: temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
    };
    // Cap host-boundary round-trips per cooperative turn: each `bc_step` starts with a fresh
    // bytecode quantum, so a loop that exits `bc_step` every few ops (e.g. polling a non-blocking
    // cap call like `waitpid(WNOHANG)` or `open()`) would otherwise never hit `YieldReason::Quantum`
    // and would starve sibling threads and newly spawned child domains in `coop_inbox`.
    let max_host_steps: u32 = if O::SINGLE_STEP {
        1
    } else {
        quantum_override.map_or(64, |q| q.min(64)).max(1)
    };
    let mut host_steps: u32 = 0;

    if (world.is_frame_freezing()
        || (world.domain.poll_flags().contains(PollFlags::FREEZE) && world.trigger_frame_freeze()))
        && world.in_flight_external_call(task.ctx).is_none()
    {
        if let Some(key) = task.paused_futex_key.take() {
            if world.should_spurious_wake_futex_on_freeze(key) {
                task.exec.deliver_i32(WAIT_OK);
            } else {
                task.exec.rewind_for_reexec();
            }
        }
        return CarrierPause::Frozen;
    }
    if task.paused_futex_key.take().is_some() {
        task.exec.rewind_for_reexec();
    }

    loop {
        if !parallel {
            if host_steps >= max_host_steps {
                return CarrierPause::Yielded;
            }
            host_steps = host_steps.saturating_add(1);
        }
        let code = img.code();
        let fn_table = world.bytecode_fn_table();
        let poll_word = world.domain.poll_word();
        let s = if O::SINGLE_STEP {
            if let Some(ref bmem) = img.bytecode_mem {
                bmem.with_mem_view(|mem| {
                    bc_step_one_with_table(
                        code,
                        fn_table.as_deref(),
                        &mut task.exec,
                        mem,
                        fuel,
                        poll_word,
                        &mut task.tls,
                        cfg,
                    )
                })
            } else {
                bc_step_one_with_table(
                    code,
                    fn_table.as_deref(),
                    &mut task.exec,
                    &MemView::NONE,
                    fuel,
                    poll_word,
                    &mut task.tls,
                    cfg,
                )
            }
        } else if let Some(ref bmem) = img.bytecode_mem {
            bmem.with_mem_view(|mem| {
                bc_step_with_table(
                    code,
                    fn_table.as_deref(),
                    &mut task.exec,
                    mem,
                    fuel,
                    poll_word,
                    &mut task.tls,
                    cfg,
                )
            })
        } else {
            bc_step_with_table(
                code,
                fn_table.as_deref(),
                &mut task.exec,
                &MemView::NONE,
                fuel,
                poll_word,
                &mut task.tls,
                cfg,
            )
        };
        if O::SINGLE_STEP {
            obs.on_post_bc_step(
                task,
                matches!(s, Step::Finished(ContextExit::Trapped(Trap::MemoryFault))),
            );
        }

        match s {
            Step::FiberReturn { val } => {
                if task.kind == ContextKind::GuestFiber {
                    if let Some(active) = task.fiber_stack.pop() {
                        world.fibers.remove_by_handle_ctx(active.handle, active.ctx);
                        world.domain.finish_fiber(active.handle);
                        task.ctx = active.resumer_ctx;
                        task.kind = active.resumer_kind;
                        let mut finished = std::mem::replace(&mut task.exec, active.resumer_exec);
                        finished.clear_for_pool();
                        let mut pool = world
                            .fiber_exec_pool
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if pool.len() < 64 {
                            pool.push(finished);
                        }
                        drop(pool);
                        task.exec.deliver_fiber_resume(FIBER_RETURNED, val);
                        continue;
                    }
                }
                let exit = ContextExit::Returned(vec![val]);
                world.ctl.end(exit.clone());
                return CarrierPause::Finished(exit);
            }
            Step::Finished(exit) => {
                if let ContextExit::Trapped(ref t) = exit {
                    world.record_bytecode_trap_backtrace(code, &task.exec);
                    if task.kind == ContextKind::GuestFiber {
                        if let Some(active) = task.fiber_stack.last() {
                            world.record_trap_fiber(active.handle);
                        }
                    }
                    if matches!(t, Trap::MemoryFault) {
                        if let Some(ev) =
                            temen_bytecode::debug::inspect_mem_event_at(code, &task.exec, 1)
                        {
                            world.record_fault_addr(ev.fault_addr());
                        }
                    }
                }
                if task.kind == ContextKind::GuestFiber {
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
                        world.fibers.remove_by_handle_ctx(active.handle, active.ctx);
                        world.domain.finish_fiber(active.handle);
                        task.ctx = active.resumer_ctx;
                        task.kind = active.resumer_kind;
                        task.exec = active.resumer_exec;
                        task.exec.deliver_fiber_resume(FIBER_RETURNED, ret_val);
                        continue;
                    }
                }
                if matches!(task.kind, ContextKind::ServeHandler(_)) {
                    if let Some(serve) = task.serve_stack.pop() {
                        let lent = task.exec.take_tierup();
                        task.exec = serve.resumer_exec;
                        task.exec.restore_tierup(lent);
                        task.ctx = serve.resumer_ctx;
                        task.kind = serve.resumer_kind;
                        let inline_out = match exit {
                            ContextExit::Returned(vals) => InlineOutcome::Returned(vals),
                            ContextExit::Trapped(t) => InlineOutcome::Trapped(t),
                            ContextExit::Exited(code) => InlineOutcome::Trapped(Trap::Exit(code)),
                        };
                        match crate::powerbox::finish_serve_request(
                            world,
                            &serve.req,
                            serve.func_idx,
                            serve.handler_ctx,
                            inline_out,
                        ) {
                            CapOutcome::Ready(ref vals) if vals.as_slice() == [1] => {
                                let next_served = serve.served + 1;
                                match advance_serve_loop(
                                    world,
                                    code,
                                    task,
                                    next_served,
                                    serve.wait,
                                    serve.timeout_ns,
                                ) {
                                    NextServeAction::Pushed | NextServeAction::Delivered => {
                                        continue;
                                    }
                                    NextServeAction::Empty => {
                                        task.serve_wait_deadline = None;
                                        task.exec.deliver_results(&[next_served]);
                                        continue;
                                    }
                                    NextServeAction::WaitServe(pause) => return *pause,
                                    NextServeAction::Trap(t) => {
                                        return CarrierPause::Finished(ContextExit::Trapped(t));
                                    }
                                }
                            }
                            CapOutcome::Ready(vals) => {
                                task.serve_wait_deadline = None;
                                task.exec.deliver_results(&vals);
                                continue;
                            }
                            CapOutcome::Trap(t) => {
                                return CarrierPause::Finished(ContextExit::Trapped(t));
                            }
                            CapOutcome::Park { .. } => {
                                unreachable!("finish_serve_request never returns Park")
                            }
                        }
                    }
                }
                return CarrierPause::Finished(exit);
            }

            Step::UpcallFinished(count) => {
                for _ in 0..count {
                    world.domain.hooks().upcall_finished(world.domain.id);
                }
            }

            Step::Yield(YieldReason::Quantum) => {
                obs.on_value_op_done();
                return CarrierPause::Yielded;
            }

            Step::Yield(YieldReason::FuelRefill) => {
                if world.draw_fuel(fuel) {
                    obs.on_fuel_refilled();
                    continue;
                }
                let exit = ContextExit::Trapped(Trap::OutOfFuel);
                world.ctl.end(exit.clone());
                return CarrierPause::Finished(exit);
            }

            Step::Yield(YieldReason::Poll(flags)) => {
                match world.domain.evaluate_poll(flags, task.exec.upcall_depth()) {
                    PollAction::Continue => continue,
                    PollAction::Terminate(trap) => {
                        let exit = world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(trap));
                        return CarrierPause::Finished(exit);
                    }
                    PollAction::Pause => {
                        return CarrierPause::Paused;
                    }
                    PollAction::Freeze => {
                        if world.trigger_frame_freeze() {
                            return CarrierPause::Frozen;
                        }
                        return CarrierPause::Finished(ContextExit::Trapped(Trap::OutOfFuel));
                    }
                    PollAction::Upcall {
                        func_idx,
                        arg,
                        alt_data_sp,
                    } => {
                        match task.exec.inject_upcall(
                            code,
                            func_idx,
                            arg,
                            alt_data_sp,
                            cfg.max_call_depth,
                        ) {
                            Ok(true) => continue,
                            Ok(false) => {
                                world.domain.hooks().upcall_finished(world.domain.id);
                                continue;
                            }
                            Err(t) => {
                                let exit = ContextExit::Trapped(t);
                                world.ctl.end(exit.clone());
                                return CarrierPause::Finished(exit);
                            }
                        }
                    }
                }
            }

            Step::FutexNotify { addr, count } => {
                let key = world.futex_key(addr);
                let woken = world.waits.notify(key, count, WakeReason::Ready);
                obs.on_futex_notify(world, key, count, woken);
                task.exec.deliver_i32(woken as i32);
            }

            Step::FutexWait {
                addr,
                expected,
                width64,
                timeout_ns,
            } => {
                let key = world.futex_key(addr);
                if world.is_frame_freezing()
                    || (world.domain.poll_flags().contains(PollFlags::FREEZE)
                        && world.trigger_frame_freeze())
                {
                    if world.should_spurious_wake_futex_on_freeze(key) {
                        task.exec.deliver_i32(WAIT_OK);
                    } else {
                        task.exec.rewind_for_reexec();
                    }
                    return CarrierPause::Frozen;
                }
                if timeout_ns == 0 {
                    let eq = world.check_futex_eq(addr, expected, width64);
                    task.exec
                        .deliver_i32(if eq { WAIT_TIMED_OUT } else { WAIT_NOT_EQUAL });
                    continue;
                }
                let deadline =
                    (timeout_ns > 0).then(|| world.runtime.deadline_after(timeout_ns as u64));

                let spec = WaiterSpec {
                    domain: world.domain.id,
                    ctx: task.ctx,
                    kind: task.kind,
                    interruptible: true,
                };
                match world.waits.register_futex_checked(
                    key,
                    spec,
                    || {
                        !world.is_frame_freezing()
                            && !world.domain.poll_flags().contains(PollFlags::FREEZE)
                            && world.check_futex_eq(addr, expected, width64)
                    },
                    || world.domain.is_interrupt_pending(),
                ) {
                    RegisteredPark::Immediate(_) => {
                        world.maybe_activate_pending_freeze();
                        let pf = world.domain.poll_flags();
                        if world.is_frame_freezing()
                            || (pf.contains(PollFlags::FREEZE) && world.trigger_frame_freeze())
                        {
                            if world.should_spurious_wake_futex_on_freeze(key) {
                                task.exec.deliver_i32(WAIT_OK);
                            } else {
                                task.exec.rewind_for_reexec();
                            }
                            return CarrierPause::Frozen;
                        }
                        if pf.contains(PollFlags::PAUSED) {
                            task.paused_futex_key = Some(key);
                            return CarrierPause::Paused;
                        }
                        if !pf.is_empty() {
                            task.exec.rewind_for_reexec();
                            continue; // poll safepoint will handle ENDED / KILL / UPCALL
                        }
                        if task.kind == ContextKind::GuestFiber {
                            let active = task.fiber_stack.pop().expect("GuestFiber has resumer");
                            if active.block {
                                // `cont.resume.block`: deliver `WAIT_NOT_EQUAL` inline.
                                task.fiber_stack.push(active);
                                task.exec.deliver_i32(WAIT_NOT_EQUAL);
                                continue;
                            }
                            // Non-blocking `cont.resume`: yield one transient `FIBER_PARKED` with
                            // a pre-staged `WakeReason::NotEqual` so the next `cont.resume`
                            // delivers `WAIT_NOT_EQUAL` (matching the tree-walk oracle).
                            let slot = WaitSlot::new();
                            slot.wake(WakeReason::NotEqual);
                            let fiber_exec = std::mem::replace(&mut task.exec, active.resumer_exec);
                            world
                                .fibers
                                .with_handle_ctx_mut(active.handle, active.ctx, |rec| {
                                    rec.exec = Some(fiber_exec);
                                    world.set_fiber_parked(
                                        rec,
                                        FiberParkInfo {
                                            key,
                                            slot,
                                            deadline: None,
                                            ctx: active.ctx,
                                            reexec_on_wake: false,
                                        },
                                    );
                                });
                            let _ = world.domain.mark_fiber_parked(active.handle, key);
                            let _ = world.domain.wake_fiber_by_ctx_with_waits(
                                active.ctx,
                                WakeReason::NotEqual,
                                &world.waits,
                            );
                            task.ctx = active.resumer_ctx;
                            task.kind = active.resumer_kind;
                            task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                            continue;
                        }
                        task.exec.deliver_i32(WAIT_NOT_EQUAL);
                    }
                    RegisteredPark::Paused => {
                        task.paused_futex_key = Some(key);
                        return CarrierPause::Paused;
                    }
                    RegisteredPark::Revoked => {
                        let fallback = if world.domain.poll_flags().contains(PollFlags::KILL) {
                            Trap::Killed
                        } else {
                            Trap::OutOfFuel
                        };
                        return CarrierPause::Finished(
                            world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(fallback)),
                        );
                    }
                    RegisteredPark::Interrupted => {
                        task.exec.rewind_for_reexec();
                        continue;
                    }
                    RegisteredPark::Parked { slot, decision } => {
                        if decision == ParkDecision::YieldFiber {
                            // Red-team refinement #3: GuestFiber parks non-blockingly!
                            let active = task.fiber_stack.pop().expect("GuestFiber has resumer");
                            let fiber_exec = std::mem::replace(&mut task.exec, active.resumer_exec);
                            world
                                .fibers
                                .with_handle_ctx_mut(active.handle, active.ctx, |rec| {
                                    rec.exec = Some(fiber_exec);
                                    world.set_fiber_parked(
                                        rec,
                                        FiberParkInfo {
                                            key,
                                            slot: Arc::clone(&slot),
                                            deadline,
                                            ctx: active.ctx,
                                            reexec_on_wake: false,
                                        },
                                    );
                                });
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
                                if matches!(task.kind, ContextKind::ServeHandler(_))
                                    && !task.serve_stack.is_empty()
                                {
                                    if let Some(pause) = park_active_serve(
                                        world,
                                        code,
                                        task,
                                        key,
                                        slot,
                                        deadline,
                                        ParkKind::Reexec,
                                    ) {
                                        return pause;
                                    }
                                    continue;
                                }
                                obs.on_park_wait(world, task.ctx, addr);
                                return CarrierPause::BlockOn {
                                    key,
                                    slot,
                                    deadline,
                                    timeout_ns: (timeout_ns > 0).then_some(timeout_ns as u64),
                                    kind: ParkKind::Reexec,
                                };
                            }
                            task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                            continue;
                        }
                        if matches!(task.kind, ContextKind::ServeHandler(_))
                            && !task.serve_stack.is_empty()
                        {
                            if let Some(pause) = park_active_serve(
                                world,
                                code,
                                task,
                                key,
                                slot,
                                deadline,
                                ParkKind::Futex,
                            ) {
                                return pause;
                            }
                            continue;
                        }
                        obs.on_park_wait(world, task.ctx, addr);
                        return CarrierPause::BlockOn {
                            key,
                            slot,
                            deadline,
                            timeout_ns: (timeout_ns > 0).then_some(timeout_ns as u64),
                            kind: ParkKind::Futex,
                        };
                    }
                }
            }

            Step::FiberNew { func_idx, arg0 } => {
                // Mask func_idx into the function table (§3c); signature is checked at first resume
                // (or right here if out of range / wrong type -> IndirectCallType on resume).
                let pooled = world
                    .fiber_exec_pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .pop();
                let init_fiber_exec = |mut pooled: Option<ExecState>,
                                       unit: Option<(Arc<temen_bytecode::Code>, u32)>,
                                       fidx: u32|
                 -> Option<ExecState> {
                    if let Some(mut fe) = pooled.take() {
                        let res = match unit {
                            Some((uc, uid)) => fe.reset_unit_fiber_entry(uc, uid, fidx, arg0),
                            None => fe.reset_fiber_entry(code, fidx, arg0),
                        };
                        if res.is_ok() {
                            return Some(fe);
                        }
                        fe.clear_for_pool();
                        let mut pool = world
                            .fiber_exec_pool
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if pool.len() < 64 {
                            pool.push(fe);
                        }
                        return None;
                    }
                    match unit {
                        Some((uc, uid)) => {
                            ExecState::new_unit_fiber_entry(uc, uid, fidx, arg0).ok()
                        }
                        None => ExecState::new_fiber_entry(code, fidx, arg0).ok(),
                    }
                };
                let (slot_idx, fiber_exec) = if let Some(ref tbl) = fn_table {
                    let mask = (tbl.len() - 1) as u32;
                    let slot_idx = func_idx & mask;
                    let fe = match tbl.resolve_slot(slot_idx) {
                        Some((uc, uid, fidx)) => {
                            if uid == 0 && !tbl.is_linked() {
                                init_fiber_exec(pooled, None, fidx)
                            } else {
                                init_fiber_exec(pooled, Some((uc, uid)), fidx)
                            }
                        }
                        None => {
                            if let Some(fe) = pooled {
                                let mut pool = world
                                    .fiber_exec_pool
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                if pool.len() < 64 {
                                    pool.push(fe);
                                }
                            }
                            None
                        }
                    };
                    (slot_idx, fe)
                } else {
                    let slot_idx = func_idx & code.fn_table_mask;
                    (slot_idx, init_fiber_exec(pooled, None, slot_idx))
                };
                let Some(mem_charge) = FiberMemCharge::charge(&world.budgets, world.domain.budget)
                else {
                    let exit = ContextExit::Trapped(Trap::FiberFault);
                    world.ctl.end(exit.clone());
                    return CarrierPause::Finished(exit);
                };
                let (ctx, handle) = world.domain.create_fiber();
                world.fibers.insert(
                    handle,
                    ctx,
                    FiberRecord {
                        handle,
                        func_idx: slot_idx,
                        arg0,
                        exec: fiber_exec,
                        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                        kfiber: None,
                        started: false,
                        parked: None,
                        mem_charge: Some(mem_charge),
                        consumed: false,
                    },
                );
                if let Some(ref stats) = world.observe_stats {
                    stats.add_fiber();
                }
                task.exec.deliver_results(&[handle]);
            }

            Step::FiberResume { handle, val, block } => {
                world.expire_fiber_if_timed_out(handle);
                match world.domain.claim_fiber_resume(handle, carrier_id) {
                    FiberResumeClaim::Claimed { ctx, wake } => {
                        let Some((mut fiber_exec, started, was_parked, reexec_on_wake)) = world
                            .fibers
                            .with_handle_ctx_mut(handle, ctx, |rec| {
                                let parked = world.take_fiber_parked(rec);
                                let was_parked = parked.is_some();
                                let reexec = parked.is_some_and(|p| p.reexec_on_wake);
                                let exec = rec.exec.take();
                                let was_started = rec.started;
                                rec.started = true;
                                if was_started {
                                    rec.consumed = false;
                                }
                                exec.map(|e| (e, was_started, was_parked, reexec))
                            })
                            .flatten()
                        else {
                            let exit = ContextExit::Trapped(Trap::FiberFault);
                            world.ctl.end(exit.clone());
                            return CarrierPause::Finished(exit);
                        };
                        if !started {
                            fiber_exec.set_entry_arg1(val);
                        } else if let Some(reason) =
                            wake.filter(|r| was_parked || matches!(r, WakeReason::Freeze))
                        {
                            if matches!(reason, WakeReason::Freeze) {
                                if world.trigger_frame_freeze() {
                                    if !reexec_on_wake {
                                        fiber_exec.rewind_for_reexec();
                                    }
                                    world.fibers.with_handle_ctx_mut(handle, ctx, |rec| {
                                        rec.exec = Some(fiber_exec);
                                    });
                                    world.domain.suspend_fiber(handle);
                                    task.exec.rewind_for_reexec();
                                    return CarrierPause::Frozen;
                                }
                                let exit = ContextExit::Trapped(Trap::OutOfFuel);
                                world.ctl.end(exit.clone());
                                return CarrierPause::Finished(exit);
                            } else if !reexec_on_wake {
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
                        if world.is_frame_freezing()
                            || (world.domain.poll_flags().contains(PollFlags::FREEZE)
                                && world.trigger_frame_freeze())
                        {
                            task.exec.rewind_for_reexec();
                            return CarrierPause::Frozen;
                        }
                        if block {
                            if let Some((key, slot, deadline, _)) = world.fiber_park_slot(handle) {
                                task.exec.rewind_for_reexec();
                                if matches!(task.kind, ContextKind::ServeHandler(_))
                                    && !task.serve_stack.is_empty()
                                {
                                    if let Some(pause) = park_active_serve(
                                        world,
                                        code,
                                        task,
                                        key,
                                        slot,
                                        deadline,
                                        ParkKind::Reexec,
                                    ) {
                                        return pause;
                                    }
                                    continue;
                                }
                                let timeout_ns = deadline.map(|dl| {
                                    world
                                        .runtime
                                        .deadline_remaining(dl)
                                        .as_nanos()
                                        .min(u64::MAX as u128)
                                        as u64
                                });
                                return CarrierPause::BlockOn {
                                    key,
                                    slot,
                                    deadline,
                                    timeout_ns,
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
                let ActiveFiber {
                    handle,
                    ctx: active_ctx,
                    resumer_ctx,
                    resumer_kind,
                    resumer_exec,
                    ..
                } = active;
                let fiber_exec = std::mem::replace(&mut task.exec, resumer_exec);
                world.fibers.with_handle_ctx_mut(handle, active_ctx, |rec| {
                    rec.consumed = true;
                    rec.exec = Some(fiber_exec);
                });
                world.domain.suspend_fiber(handle);
                task.ctx = resumer_ctx;
                task.kind = resumer_kind;
                task.exec.deliver_fiber_resume(FIBER_SUSPENDED, val);
            }

            Step::ThreadSpawn {
                unit_id,
                func_idx,
                arg0,
                arg1,
            } => {
                let (unit_code, resolved_unit_id, resolved_func_idx) =
                    if unit_id == temen_bytecode::PIC_SLOT_UNIT_ID {
                        match world
                            .bytecode_fn_table()
                            .and_then(|tbl| tbl.resolve_slot(func_idx))
                        {
                            Some((uc, uid, fidx)) => (Some(uc), uid, fidx),
                            None => {
                                let exit = ContextExit::Trapped(Trap::ThreadFault);
                                world.ctl.end(exit.clone());
                                return CarrierPause::Finished(exit);
                            }
                        }
                    } else if unit_id == 0 {
                        (None, 0, func_idx)
                    } else {
                        match world.bytecode_jit_unit(unit_id) {
                            Some(uc) => (Some(uc), unit_id, func_idx),
                            None => {
                                let exit = ContextExit::Trapped(Trap::ThreadFault);
                                world.ctl.end(exit.clone());
                                return CarrierPause::Finished(exit);
                            }
                        }
                    };
                let target_code: &Code = unit_code.as_deref().unwrap_or(code);
                let Some(f) = target_code.funcs.get(resolved_func_idx as usize) else {
                    let exit = ContextExit::Trapped(Trap::ThreadFault);
                    world.ctl.end(exit.clone());
                    return CarrierPause::Finished(exit);
                };
                if f.type_id != TypeId::fiber_entry() {
                    let exit = ContextExit::Trapped(Trap::IndirectCallType);
                    world.ctl.end(exit.clone());
                    return CarrierPause::Finished(exit);
                }
                let lane_guard: Option<LaneGuard> = if parallel {
                    if world.budgets.lanes_cap(world.domain.budget) == 0 {
                        let exit = ContextExit::Trapped(Trap::ThreadFault);
                        world.ctl.end(exit.clone());
                        return CarrierPause::Finished(exit);
                    }
                    None
                } else {
                    None
                };
                if !world.budgets.charge_tasks(world.domain.budget, 1) {
                    let exit = ContextExit::Trapped(Trap::ThreadFault);
                    world.ctl.end(exit.clone());
                    return CarrierPause::Finished(exit);
                }
                if world.metered {
                    world.refund_fuel(fuel);
                    if !world.budgets.take_fuel_exact(world.domain.budget, 1) {
                        world.budgets.refund_tasks(world.domain.budget, 1);
                        let exit = ContextExit::Trapped(Trap::OutOfFuel);
                        world.ctl.end(exit.clone());
                        return CarrierPause::Finished(exit);
                    }
                }
                let exec = match unit_code {
                    Some(uc) => ExecState::new_unit_entry(
                        uc,
                        resolved_unit_id,
                        resolved_func_idx,
                        &[arg0, arg1],
                    ),
                    None => ExecState::new_entry(code, resolved_func_idx, &[arg0, arg1]),
                };
                let mut exec = match exec {
                    Ok(e) => e,
                    Err(t) => {
                        world.budgets.refund_tasks(world.domain.budget, 1);
                        let exit = ContextExit::Trapped(t);
                        world.ctl.end(exit.clone());
                        return CarrierPause::Finished(exit);
                    }
                };
                exec.clear_entry_pending_safepoint();
                let waitable = world.alloc_waitable();
                let (handle, slot) = match world
                    .threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .alloc(waitable)
                {
                    Ok(pair) => pair,
                    Err(t) => {
                        world.budgets.refund_tasks(world.domain.budget, 1);
                        let exit = ContextExit::Trapped(t);
                        world.ctl.end(exit.clone());
                        return CarrierPause::Finished(exit);
                    }
                };
                let ctx = world.domain.register_context(ContextKind::Thread);
                let task_id = {
                    let mut tbl = world.threads.lock().unwrap_or_else(|e| e.into_inner());
                    tbl.set_ctx(slot, ctx);
                    tbl.task_of_slot(slot)
                };
                let dense_tls = world.next_carrier.fetch_add(1, Ordering::Relaxed) as i64;
                let recorded_func = if unit_id == temen_bytecode::PIC_SLOT_UNIT_ID {
                    func_idx
                } else if resolved_unit_id == 0 {
                    resolved_func_idx
                } else {
                    world
                        .jit_unit_func_slot(resolved_unit_id, resolved_func_idx)
                        .unwrap_or(resolved_func_idx)
                };
                world.record_durable_thread(LiveDurableThread {
                    task: task_id,
                    handle,
                    joinable: true,
                    ctx,
                    thread_slot: slot,
                    func_idx: recorded_func,
                    arg0,
                    arg1,
                    tls: dense_tls,
                });
                task.exec.deliver_i32(handle);

                if parallel {
                    let w = Arc::clone(world);
                    let carrier_guard = world.enter_spawned_carrier();
                    let cid = CarrierId(dense_tls as u32);
                    let mut child_exec = exec;
                    let mut initial_leaf = None;
                    let win_id = world.foreign_window_id();
                    let foreign_ctx_guard = if win_id.is_some() {
                        world.try_acquire_foreign_ctx_slot()
                    } else {
                        None
                    };
                    let foreign_ctx_slot = foreign_ctx_guard.as_ref().map_or(0, |g| g.slot);
                    let can_inherit_tier = win_id.is_none() || foreign_ctx_guard.is_some();
                    if can_inherit_tier {
                        let tier_info = task
                            .exec
                            .tierup_info()
                            .or_else(|| world.parallel_tier_info())
                            .or_else(|| {
                                (world.domain.id == temen_kernel::DomainId(0))
                                    .then(|| world.runtime.parallel_root_emit().map(|e| (0u32, e)))
                                    .flatten()
                            });
                        if let Some((module, emit)) = tier_info {
                            if unit_id == 0
                                && emit
                                    .eligible
                                    .get(func_idx as usize)
                                    .copied()
                                    .unwrap_or(false)
                            {
                                initial_leaf = Some(PendingLeaf {
                                    module,
                                    entry_func: func_idx,
                                    entry_args: vec![arg0, arg1],
                                    paged: emit.page_checked,
                                    parks: false,
                                    is_leaf: false,
                                    resume: false,
                                    resume_frame: None,
                                });
                            }
                            child_exec.set_tierup(module, emit);
                        }
                    }
                    let Some(os_guard) = world.try_begin_os_spawn() else {
                        drop(foreign_ctx_guard);
                        let exit = world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(Trap::ThreadFault));
                        world.finish_thread(ctx, slot, exit.clone());
                        return CarrierPause::Finished(exit);
                    };
                    match world.runtime.spawn_carrier(
                        win_id.map(|id| crate::SpawnWindow {
                            id,
                            hand_off: false,
                        }),
                        move || {
                            let _carrier = carrier_guard;
                            let mut child_task =
                                CarrierTask::new_thread(ctx, slot, child_exec, dense_tls);
                            child_task.foreign_ctx_slot = foreign_ctx_slot;
                            child_task.foreign_ctx_guard = foreign_ctx_guard;
                            drive_parallel_task_with_leaf(
                                &w,
                                cid,
                                child_task,
                                lane_guard,
                                initial_leaf,
                            );
                        },
                    ) {
                        Ok(jh) => {
                            os_guard.commit(jh);
                        }
                        Err(()) => {
                            drop(os_guard);
                            let exit = ContextExit::Trapped(Trap::ThreadFault);
                            world.finish_thread(ctx, slot, exit.clone());
                            return CarrierPause::Finished(exit);
                        }
                    }
                    continue;
                }

                return CarrierPause::SpawnCoop {
                    ctx,
                    slot,
                    exec,
                    tls: dense_tls,
                    entry: (unit_id == 0).then(|| (func_idx, vec![arg0, arg1])),
                };
            }

            Step::ThreadJoin { handle } => {
                if world.is_frame_freezing()
                    || (world.domain.poll_flags().contains(PollFlags::FREEZE)
                        && world.trigger_frame_freeze())
                {
                    task.exec.rewind_for_reexec();
                    return CarrierPause::Frozen;
                }
                let child_ctx = obs.before_thread_join(world, handle);
                match world.lookup_thread_join(handle) {
                    ThreadJoinLookup::FinishedThread(exit) => match exit {
                        ContextExit::Returned(v) => {
                            obs.on_join(world, task.ctx, child_ctx);
                            task.exec
                                .deliver_results(&[0, v.first().copied().unwrap_or(0)]);
                        }
                        other => {
                            world.ctl.end(other.clone());
                            return CarrierPause::Finished(other);
                        }
                    },
                    ThreadJoinLookup::FinishedChild(exit) => {
                        let (status, val) = child_exit_join_pair(&exit);
                        obs.on_join(world, task.ctx, child_ctx);
                        task.exec.deliver_results(&[status, val]);
                    }
                    ThreadJoinLookup::Spent => {
                        task.exec.deliver_results(&[i64::from(ERRNO_EBADF), 0]);
                    }
                    ThreadJoinLookup::Fault => {
                        let exit = ContextExit::Trapped(Trap::ThreadFault);
                        world.ctl.end(exit.clone());
                        return CarrierPause::Finished(exit);
                    }
                    ThreadJoinLookup::Running(waitable, _opt_child) => {
                        let key = WaitKey::Object(waitable);
                        let spec = WaiterSpec {
                            domain: world.domain.id,
                            ctx: task.ctx,
                            kind: task.kind,
                            interruptible: false,
                        };
                        let still_waiting = || {
                            world.domain.poll_flags().is_empty()
                                && !world.is_frame_freezing()
                                && world.is_thread_running(handle)
                        };
                        match world
                            .waits
                            .register_object_checked(key, spec, still_waiting, || false)
                        {
                            RegisteredPark::Immediate(_) | RegisteredPark::Interrupted => {
                                task.exec.rewind_for_reexec();
                            }
                            RegisteredPark::Paused => {
                                task.exec.rewind_for_reexec();
                                return CarrierPause::Paused;
                            }
                            RegisteredPark::Revoked => {
                                let fallback =
                                    if world.domain.poll_flags().contains(PollFlags::KILL) {
                                        Trap::Killed
                                    } else {
                                        Trap::OutOfFuel
                                    };
                                return CarrierPause::Finished(
                                    world
                                        .domain
                                        .terminal_exit()
                                        .unwrap_or(ContextExit::Trapped(fallback)),
                                );
                            }
                            RegisteredPark::Parked { slot, decision } => {
                                if decision == ParkDecision::YieldFiber {
                                    let active =
                                        task.fiber_stack.pop().expect("GuestFiber has resumer");
                                    let fiber_exec =
                                        std::mem::replace(&mut task.exec, active.resumer_exec);
                                    world.fibers.with_handle_ctx_mut(
                                        active.handle,
                                        active.ctx,
                                        |rec| {
                                            let mut fe = fiber_exec;
                                            fe.rewind_for_reexec();
                                            rec.exec = Some(fe);
                                            world.set_fiber_parked(
                                                rec,
                                                FiberParkInfo {
                                                    key,
                                                    slot: Arc::clone(&slot),
                                                    deadline: None,
                                                    ctx: active.ctx,
                                                    reexec_on_wake: true,
                                                },
                                            );
                                        },
                                    );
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
                                if matches!(task.kind, ContextKind::ServeHandler(_))
                                    && !task.serve_stack.is_empty()
                                {
                                    if let Some(pause) = park_active_serve(
                                        world,
                                        code,
                                        task,
                                        key,
                                        slot,
                                        None,
                                        ParkKind::Reexec,
                                    ) {
                                        return pause;
                                    }
                                    continue;
                                }
                                obs.on_park_join(world, task.ctx, child_ctx);
                                return CarrierPause::BlockOn {
                                    key,
                                    slot,
                                    deadline: None,
                                    timeout_ns: None,
                                    kind: ParkKind::Reexec,
                                };
                            }
                        }
                    }
                }
            }

            Step::CallCap {
                handle,
                type_id,
                op,
                nargs,
                nresults,
            } => {
                if O::SINGLE_STEP {
                    match obs.on_cap_pre(world, task, handle, type_id, op) {
                        CapPreAction::Continue => {}
                        CapPreAction::Replayed(vals) => {
                            task.exec.deliver_results(&vals);
                            obs.on_value_op_done();
                            continue;
                        }
                        CapPreAction::ReplayPark { wake_turn } => {
                            task.exec.rewind_for_reexec();
                            obs.on_replay_park(wake_turn);
                            return CarrierPause::Yielded;
                        }
                    }
                }
                // #744/#2742: drive `svc.poll` / `svc.wait` directly in this step loop for every
                // Bytecode mode (Cooperative, Parallel, CoopPump) so handlers share `task.tls`,
                // lend tier-up state, and can park into `task.parked_serves` without blocking the
                // serving carrier.
                let mut serve_empty_park: Option<CapResult> = None;
                if type_id == temen_ir::CAP_SELF_TYPE_ID
                    && op == temen_ir::self_op::SVC_WAIT
                    && !world.has_external_powerbox
                {
                    if let Some((req_args, req_results)) = temen_ir::served_contract(type_id, op) {
                        if (nargs as usize) < req_args.len()
                            || usize::from(nresults) != req_results.len()
                        {
                            let exit = ContextExit::Trapped(Trap::CapFault);
                            world.ctl.end(exit.clone());
                            return CarrierPause::Finished(exit);
                        }
                    }
                    if matches!(task.kind, ContextKind::ServeHandler(_)) {
                        task.exec.deliver_results(&[temen_ir::errno::EINVAL]);
                        continue;
                    }
                    let timeout_ns = task.exec.cap_args(nargs).first().copied();
                    let wait = timeout_ns != Some(0);
                    if wait && task.serve_wait_deadline.is_none() {
                        if let Some(ns) = timeout_ns {
                            if ns > 0 {
                                task.serve_wait_deadline =
                                    Some(world.runtime.deadline_after(ns as u64));
                            }
                        }
                    }
                    match advance_serve_loop(world, code, task, 0, wait, timeout_ns) {
                        NextServeAction::Pushed | NextServeAction::Delivered => continue,
                        NextServeAction::WaitServe(pause) => return *pause,
                        NextServeAction::Trap(t) => {
                            return CarrierPause::Finished(ContextExit::Trapped(t));
                        }
                        NextServeAction::Empty => {
                            // #3250: never fall through to `dispatch_cap_call` here. A request
                            // arriving in the TOCTOU window between `advance_serve_loop`'s
                            // `try_pop()` and `dispatch_self`'s second `try_pop()` would run
                            // synchronously in `run_serve_request`/`run_inline_func` without
                            // `parked_serves`, hanging mutually-calling servers. Park directly on
                            // `inbox_waitable` with `WaitCheck::ServeInbox`; if a request arrived
                            // meanwhile, `register_object_checked` returns `Immediate`, rewinds,
                            // and re-executes `svc.wait` through `advance_serve_loop`.
                            let key = WaitKey::Object(world.serve.inbox_waitable());
                            world.runtime.register_wait_check(
                                key,
                                crate::powerbox::WaitCheck::ServeInbox(Arc::clone(&world.serve)),
                            );
                            let deadline = timeout_ns.and_then(|ns| (ns > 0).then_some(ns as u64));
                            serve_empty_park = Some(CapResult::Kernel(CapOutcome::Park {
                                key,
                                deadline,
                                interruptible: true,
                            }));
                        }
                    }
                }
                let cap_res = if let Some(res) = serve_empty_park {
                    res
                } else {
                    let mem = img
                        .bytecode_mem
                        .as_ref()
                        .map(|m| m.as_ref() as &dyn GuestMem);
                    let mut fast_out = [0i64; 8];
                    let nres_usize = usize::from(nresults);
                    let out_slice = if nres_usize <= fast_out.len() {
                        &mut fast_out[..nres_usize]
                    } else {
                        &mut []
                    };
                    match dispatch_cap_call(
                        world,
                        carrier_id,
                        task.ctx,
                        task.kind,
                        handle,
                        type_id,
                        op,
                        task.exec.cap_args(nargs),
                        nresults,
                        out_slice,
                        fuel,
                        &mut task.tls,
                        parallel,
                        mem,
                    ) {
                        DispatchOutcome::Ready => {
                            let pf = world.domain.poll_flags();
                            if pf.0 == 0 && !O::SINGLE_STEP {
                                task.exec.deliver_results(&fast_out[..nres_usize]);
                                continue;
                            }
                            CapResult::ready_slice(&fast_out[..nres_usize])
                        }
                        DispatchOutcome::Trap(t) => CapResult::Kernel(CapOutcome::Trap(t)),
                        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                        DispatchOutcome::InvokeJitFast { .. } => {
                            unreachable!("Engine::Bytecode never caches Cranelift trampolines")
                        }
                        DispatchOutcome::Slow(slow) => match *slow {
                            SlowDispatchOutcome::InvokeJitUnit { unit, .. } => {
                                let args_copy = task.exec.cap_args_copy();
                                let invoke_args = &args_copy[1..nargs as usize];
                                if allow_coop_yields && !tierup_blocked_by_freeze(world) {
                                    if let Some(ref wasm) = unit.wasm {
                                        if invoke_args.len() != unit.entry_params.len()
                                            || nresults as usize != unit.entry_results.len()
                                        {
                                            let exit = ContextExit::Trapped(Trap::CapFault);
                                            world.ctl.end(exit.clone());
                                            return CarrierPause::Finished(exit);
                                        }
                                        if let Some(mapped) = crate::tierup::tierup_extent(
                                            img.bytecode_mem.as_deref(),
                                            task.exec.tierup_page_checked(),
                                        ) {
                                            return CarrierPause::JitInvoke {
                                                unit_id: unit.unit_id,
                                                wasm: Arc::clone(wasm),
                                                argv: invoke_args.to_vec().into_boxed_slice(),
                                                params: unit.entry_params.clone(),
                                                results: unit.entry_results.clone(),
                                                mapped,
                                                memory: img
                                                    .bytecode_mem
                                                    .as_ref()
                                                    .and_then(|m| m.foreign_id()),
                                            };
                                        }
                                    }
                                }
                                let Some(unit_code) = unit.code.as_bytecode().cloned() else {
                                    let exit = ContextExit::Trapped(Trap::CapFault);
                                    world.ctl.end(exit.clone());
                                    return CarrierPause::Finished(exit);
                                };
                                if let Err(t) = task.exec.push_invoke_frame(
                                    unit_code,
                                    unit.unit_id,
                                    invoke_args,
                                    cfg.max_call_depth,
                                ) {
                                    let exit = ContextExit::Trapped(t);
                                    world.ctl.end(exit.clone());
                                    return CarrierPause::Finished(exit);
                                }
                                continue;
                            }
                            SlowDispatchOutcome::CloneCaller {
                                server,
                                twin_domain,
                                reply_orig,
                                reply_twin,
                            } => {
                                let reply = crate::powerbox::execute_clone_caller_bytecode(
                                    world,
                                    &task.exec,
                                    task.tls,
                                    server,
                                    twin_domain,
                                    reply_orig,
                                    reply_twin,
                                );
                                CapResult::Kernel(CapOutcome::Ready(vec![reply]))
                            }
                            SlowDispatchOutcome::Result(res) => res,
                        },
                    }
                };
                match cap_res {
                    CapResult::ReplaceImage(plan) => match execute_replace_image(world, *plan) {
                        Ok((entry_func, entry_args)) => {
                            img = world.image();
                            match ExecState::new_entry(img.code(), entry_func, &entry_args) {
                                Ok(new_exec) => {
                                    task.exec = new_exec;
                                    task.fiber_stack.clear();
                                    task.ctx = ContextId(0);
                                    task.kind = ContextKind::Root;
                                    if allow_coop_yields {
                                        return CarrierPause::ExecCommitted {
                                            entry_func,
                                            entry_args,
                                        };
                                    }
                                    continue;
                                }
                                Err(t) => {
                                    let exit = ContextExit::Trapped(t);
                                    world.ctl.end(exit.clone());
                                    return CarrierPause::Finished(exit);
                                }
                            }
                        }
                        Err(err_code) => {
                            task.exec.deliver_results(&[err_code]);
                        }
                    },
                    CapResult::CloneDomain(plan) => {
                        let pid_or_err = execute_fork_bytecode(world, &task.exec, task.tls, *plan);
                        obs.on_cap_ready(world, task.ctx, handle, type_id, op, &[pid_or_err]);
                        task.exec.deliver_results(&[pid_or_err]);
                    }
                    CapResult::SpawnProcess(plan) => {
                        let pid_or_err = execute_spawn_process(world, *plan);
                        obs.on_cap_ready(world, task.ctx, handle, type_id, op, &[pid_or_err]);
                        task.exec.deliver_results(&[pid_or_err]);
                    }
                    CapResult::MintSharedRegion { .. }
                    | CapResult::MintHostCap(_)
                    | CapResult::CloseHandleAndReturn { .. } => {
                        unreachable!("powerbox-resolved CapResult escaped dispatch")
                    }
                    CapResult::FusedFutexWait(plan) => {
                        if world.is_frame_freezing()
                            || (world.domain.poll_flags().contains(PollFlags::FREEZE)
                                && world.trigger_frame_freeze())
                        {
                            task.exec.rewind_for_reexec();
                            return CarrierPause::Frozen;
                        }
                        if plan.timeout_ns == 0 {
                            if plan.notify_count > 0 {
                                let _ = world.waits.notify(
                                    plan.notify_key,
                                    plan.notify_count,
                                    WakeReason::Ready,
                                );
                            }
                            let eq = world.check_fused_wait_eq(&plan.wait_source, plan.expected);
                            task.exec.deliver_results(&[i64::from(if eq {
                                WAIT_TIMED_OUT
                            } else {
                                WAIT_NOT_EQUAL
                            })]);
                            continue;
                        }
                        let deadline = (plan.timeout_ns > 0)
                            .then(|| world.runtime.deadline_after(plan.timeout_ns as u64));
                        let spec = WaiterSpec {
                            domain: world.domain.id,
                            ctx: task.ctx,
                            kind: task.kind,
                            interruptible: true,
                        };
                        crate::powerbox::flush_carrier_deferred_handoffs(&world.waits);
                        let out = world.waits.notify_and_register_futex_checked(
                            plan.notify_key,
                            plan.notify_count,
                            WakeReason::Ready,
                            plan.wait_key,
                            spec,
                            || {
                                !world.is_frame_freezing()
                                    && !world.domain.poll_flags().contains(PollFlags::FREEZE)
                                    && world.check_fused_wait_eq(&plan.wait_source, plan.expected)
                            },
                            || world.domain.is_interrupt_pending(),
                        );
                        match out.park {
                            RegisteredPark::Immediate(_) => {
                                world.maybe_activate_pending_freeze();
                                if world.is_frame_freezing() {
                                    // Deliver spurious WAIT_OK so resuming never re-executes notify.
                                    task.exec.deliver_results(&[i64::from(WAIT_OK)]);
                                    return CarrierPause::Frozen;
                                }
                                let pf = world.domain.poll_flags();
                                if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                                    let fallback = if pf.contains(PollFlags::KILL) {
                                        Trap::Killed
                                    } else {
                                        Trap::OutOfFuel
                                    };
                                    let exit = world
                                        .domain
                                        .terminal_exit()
                                        .unwrap_or(ContextExit::Trapped(fallback));
                                    return CarrierPause::Finished(exit);
                                }
                                task.exec.deliver_results(&[i64::from(WAIT_NOT_EQUAL)]);
                                continue;
                            }
                            RegisteredPark::Paused => {
                                // Deliver spurious WAIT_OK so resuming never re-executes notify.
                                task.exec.deliver_results(&[i64::from(WAIT_OK)]);
                                return CarrierPause::Paused;
                            }
                            RegisteredPark::Revoked => {
                                let exit = world
                                    .domain
                                    .terminal_exit()
                                    .unwrap_or(ContextExit::Trapped(Trap::Killed));
                                return CarrierPause::Finished(exit);
                            }
                            RegisteredPark::Interrupted => {
                                task.exec.deliver_results(&[i64::from(WAIT_OK)]);
                                continue;
                            }
                            RegisteredPark::Parked { slot, decision } => {
                                let key = plan.wait_key;
                                let timeout_ns = plan.timeout_ns;
                                if decision == ParkDecision::YieldFiber {
                                    let active =
                                        task.fiber_stack.pop().expect("GuestFiber has resumer");
                                    let fiber_exec =
                                        std::mem::replace(&mut task.exec, active.resumer_exec);
                                    world.fibers.with_handle_ctx_mut(
                                        active.handle,
                                        active.ctx,
                                        |rec| {
                                            rec.exec = Some(fiber_exec);
                                            world.set_fiber_parked(
                                                rec,
                                                FiberParkInfo {
                                                    key,
                                                    slot: Arc::clone(&slot),
                                                    deadline,
                                                    ctx: active.ctx,
                                                    reexec_on_wake: false,
                                                },
                                            );
                                        },
                                    );
                                    let parked = world.domain.mark_fiber_parked(active.handle, key);
                                    task.ctx = active.resumer_ctx;
                                    task.kind = active.resumer_kind;
                                    if active.block && parked {
                                        task.exec.rewind_for_reexec();
                                        if matches!(task.kind, ContextKind::ServeHandler(_))
                                            && !task.serve_stack.is_empty()
                                        {
                                            if let Some(pause) = park_active_serve(
                                                world,
                                                code,
                                                task,
                                                key,
                                                slot,
                                                deadline,
                                                ParkKind::Reexec,
                                            ) {
                                                return pause;
                                            }
                                            continue;
                                        }
                                        return CarrierPause::BlockOn {
                                            key,
                                            slot,
                                            deadline,
                                            timeout_ns: (timeout_ns > 0)
                                                .then_some(timeout_ns as u64),
                                            kind: ParkKind::Reexec,
                                        };
                                    }
                                    task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                                    continue;
                                }
                                if matches!(task.kind, ContextKind::ServeHandler(_))
                                    && !task.serve_stack.is_empty()
                                {
                                    if let Some(pause) = park_active_serve(
                                        world,
                                        code,
                                        task,
                                        key,
                                        slot,
                                        deadline,
                                        ParkKind::CapFutex {
                                            handoff_hint: out.handoff_hint,
                                        },
                                    ) {
                                        return pause;
                                    }
                                    continue;
                                }
                                obs.on_park_cap_futex(world, task.ctx, key);
                                return CarrierPause::BlockOn {
                                    key,
                                    slot,
                                    deadline,
                                    timeout_ns: (timeout_ns > 0).then_some(timeout_ns as u64),
                                    kind: ParkKind::CapFutex {
                                        handoff_hint: out.handoff_hint,
                                    },
                                };
                            }
                        }
                    }
                    CapResult::Ready0 | CapResult::Ready1(_) | CapResult::Ready2(_, _) => {
                        let tmp;
                        let slice: &[i64] = match cap_res {
                            CapResult::Ready0 => &[],
                            CapResult::Ready1(v) => {
                                tmp = [v, 0];
                                &tmp[..1]
                            }
                            CapResult::Ready2(a, b) => {
                                tmp = [a, b];
                                &tmp[..2]
                            }
                            _ => unreachable!(),
                        };
                        obs.on_cap_ready(world, task.ctx, handle, type_id, op, slice);
                        task.exec.deliver_results(slice);
                        obs.on_value_op_done();
                        let pf = world.domain.poll_flags();
                        if pf.0 != 0 {
                            if pf.contains(PollFlags::FREEZE) && world.trigger_frame_freeze() {
                                return CarrierPause::Frozen;
                            }
                            if pf.contains(PollFlags::PAUSED)
                                && !pf.contains(PollFlags::ENDED)
                                && !pf.contains(PollFlags::KILL)
                                && !pf.contains(PollFlags::FREEZE)
                            {
                                return CarrierPause::Paused;
                            }
                            if pf.contains(PollFlags::UPCALL)
                                && task.exec.upcall_depth() < temen_kernel::MAX_SIG_HANDLER_NEST
                            {
                                if let PollAction::Upcall {
                                    func_idx,
                                    arg,
                                    alt_data_sp,
                                } = world.domain.evaluate_poll(pf, task.exec.upcall_depth())
                                {
                                    match task.exec.inject_upcall(
                                        code,
                                        func_idx,
                                        arg,
                                        alt_data_sp,
                                        cfg.max_call_depth,
                                    ) {
                                        Ok(true) => {}
                                        Ok(false) => {
                                            world.domain.hooks().upcall_finished(world.domain.id);
                                        }
                                        Err(t) => {
                                            let exit = ContextExit::Trapped(t);
                                            world.ctl.end(exit.clone());
                                            return CarrierPause::Finished(exit);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    CapResult::Kernel(CapOutcome::Ready(vals)) => {
                        world.maybe_activate_pending_freeze();
                        obs.on_cap_ready(world, task.ctx, handle, type_id, op, &vals);
                        task.exec.deliver_results(&vals);
                        obs.on_value_op_done();
                        let pf = world.domain.poll_flags();
                        if world.is_frame_freezing()
                            || (pf.contains(PollFlags::FREEZE) && world.trigger_frame_freeze())
                        {
                            return CarrierPause::Frozen;
                        }
                        if world.domain.is_paused()
                            && !pf.contains(PollFlags::ENDED)
                            && !pf.contains(PollFlags::KILL)
                            && !pf.contains(PollFlags::FREEZE)
                        {
                            return CarrierPause::Paused;
                        }
                        if pf.contains(PollFlags::UPCALL)
                            && task.exec.upcall_depth() < temen_kernel::MAX_SIG_HANDLER_NEST
                        {
                            if let PollAction::Upcall {
                                func_idx,
                                arg,
                                alt_data_sp,
                            } = world.domain.evaluate_poll(pf, task.exec.upcall_depth())
                            {
                                match task.exec.inject_upcall(
                                    code,
                                    func_idx,
                                    arg,
                                    alt_data_sp,
                                    cfg.max_call_depth,
                                ) {
                                    Ok(true) => {}
                                    Ok(false) => {
                                        world.domain.hooks().upcall_finished(world.domain.id);
                                    }
                                    Err(t) => {
                                        let exit = ContextExit::Trapped(t);
                                        world.ctl.end(exit.clone());
                                        return CarrierPause::Finished(exit);
                                    }
                                }
                            }
                        }
                    }
                    CapResult::Kernel(CapOutcome::Trap(t)) => {
                        let exit = world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(t));
                        world.ctl.end(exit.clone());
                        return CarrierPause::Finished(exit);
                    }
                    CapResult::Kernel(CapOutcome::Park {
                        key,
                        deadline: dl_ns,
                        interruptible,
                    }) => {
                        world.maybe_activate_pending_freeze();
                        let pf = world.domain.poll_flags();
                        if world.is_frame_freezing()
                            || (pf.contains(PollFlags::FREEZE) && world.trigger_frame_freeze())
                        {
                            if let Some((rw, rslot)) = world.in_flight_external_call(task.ctx) {
                                if world.drain_external_reply(task.ctx, rw, &rslot) {
                                    task.exec.rewind_for_reexec();
                                    continue;
                                }
                            }
                            task.exec.rewind_for_reexec();
                            return CarrierPause::Frozen;
                        }
                        if pf.contains(PollFlags::ENDED) {
                            let exit = world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(Trap::OutOfFuel));
                            return CarrierPause::Finished(exit);
                        }
                        if pf.contains(PollFlags::KILL) {
                            let exit = world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(Trap::Killed));
                            return CarrierPause::Finished(exit);
                        }
                        let spec = WaiterSpec {
                            domain: world.domain.id,
                            ctx: task.ctx,
                            kind: task.kind,
                            interruptible,
                        };
                        let deadline = dl_ns.map(|ns| world.runtime.deadline_after(ns));
                        crate::powerbox::flush_carrier_deferred_handoffs(&world.waits);
                        let is_handoff_wait = !O::SINGLE_STEP
                            && key == WaitKey::Object(world.serve.inbox_waitable())
                            && dl_ns.is_none()
                            && !world.is_frame_freezing()
                            && task.parked_serves.is_empty()
                            && !matches!(
                                task.kind,
                                ContextKind::GuestFiber | ContextKind::ServeHandler(_)
                            );
                        let mut handoff_tok = is_handoff_wait
                            .then(|| temen_kernel::HandoffWaitToken::enter(&world.serve, task.tls));

                        match world.waits.register_object_checked(
                            key,
                            spec,
                            || {
                                let pf = world.domain.poll_flags();
                                !pf.contains(PollFlags::ENDED)
                                    && !pf.contains(PollFlags::KILL)
                                    && !pf.contains(PollFlags::FREEZE)
                                    && !world.is_frame_freezing()
                                    && world.still_waiting(key)
                            },
                            || world.domain.is_interrupt_pending(),
                        ) {
                            RegisteredPark::Immediate(_) => {
                                if let Some(tok) = handoff_tok.take() {
                                    tok.leave(&mut task.tls);
                                }
                                world.maybe_activate_pending_freeze();
                                if world.is_frame_freezing() {
                                    if let Some((rw, rslot)) =
                                        world.in_flight_external_call(task.ctx)
                                    {
                                        if world.drain_external_reply(task.ctx, rw, &rslot) {
                                            task.exec.rewind_for_reexec();
                                            continue;
                                        }
                                    }
                                    task.exec.rewind_for_reexec();
                                    return CarrierPause::Frozen;
                                }
                                let pf = world.domain.poll_flags();
                                if task.kind == ContextKind::GuestFiber
                                    && !(type_id == temen_ir::cap_id::INSTANTIATOR && op == 1)
                                    && !pf.contains(PollFlags::ENDED)
                                    && !pf.contains(PollFlags::KILL)
                                    && !pf.contains(PollFlags::PAUSED)
                                    && !pf.contains(PollFlags::FREEZE)
                                {
                                    let active =
                                        task.fiber_stack.pop().expect("GuestFiber has resumer");
                                    if !active.block {
                                        // #2742: non-blocking `cont.resume` observes one transient
                                        // `FIBER_PARKED` even if the async cap reply arrived before
                                        // `register_object_checked` ran.
                                        let slot = WaitSlot::new();
                                        slot.wake(WakeReason::Ready);
                                        let mut fiber_exec =
                                            std::mem::replace(&mut task.exec, active.resumer_exec);
                                        fiber_exec.rewind_for_reexec();
                                        world.fibers.with_handle_ctx_mut(
                                            active.handle,
                                            active.ctx,
                                            |rec| {
                                                rec.exec = Some(fiber_exec);
                                                world.set_fiber_parked(
                                                    rec,
                                                    FiberParkInfo {
                                                        key,
                                                        slot,
                                                        deadline: None,
                                                        ctx: active.ctx,
                                                        reexec_on_wake: true,
                                                    },
                                                );
                                            },
                                        );
                                        let _ = world.domain.mark_fiber_parked(active.handle, key);
                                        let _ = world.domain.wake_fiber_by_ctx_with_waits(
                                            active.ctx,
                                            WakeReason::Ready,
                                            &world.waits,
                                        );
                                        task.ctx = active.resumer_ctx;
                                        task.kind = active.resumer_kind;
                                        task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                                        continue;
                                    }
                                    task.fiber_stack.push(active);
                                }
                                task.exec.rewind_for_reexec();
                            }
                            RegisteredPark::Paused => {
                                if let Some(tok) = handoff_tok.take() {
                                    tok.leave(&mut task.tls);
                                }
                                task.exec.rewind_for_reexec();
                                return CarrierPause::Paused;
                            }
                            RegisteredPark::Revoked => {
                                if let Some(tok) = handoff_tok.take() {
                                    tok.leave(&mut task.tls);
                                }
                                let fallback =
                                    if world.domain.poll_flags().contains(PollFlags::KILL) {
                                        Trap::Killed
                                    } else {
                                        Trap::OutOfFuel
                                    };
                                return CarrierPause::Finished(
                                    world
                                        .domain
                                        .terminal_exit()
                                        .unwrap_or(ContextExit::Trapped(fallback)),
                                );
                            }
                            RegisteredPark::Interrupted => {
                                if let Some(tok) = handoff_tok.take() {
                                    tok.leave(&mut task.tls);
                                }
                                if let Some(pause) = handle_cap_interrupted(world, task) {
                                    return pause;
                                }
                            }
                            RegisteredPark::Parked { slot, decision } => {
                                if decision == ParkDecision::YieldFiber
                                    && !(type_id == temen_ir::cap_id::INSTANTIATOR && op == 1)
                                {
                                    if let Some(tok) = handoff_tok.take() {
                                        tok.leave(&mut task.tls);
                                    }
                                    let active =
                                        task.fiber_stack.pop().expect("GuestFiber has resumer");
                                    let mut fiber_exec =
                                        std::mem::replace(&mut task.exec, active.resumer_exec);
                                    fiber_exec.rewind_for_reexec();
                                    world.fibers.with_handle_ctx_mut(
                                        active.handle,
                                        active.ctx,
                                        |rec| {
                                            rec.exec = Some(fiber_exec);
                                            world.set_fiber_parked(
                                                rec,
                                                FiberParkInfo {
                                                    key,
                                                    slot: Arc::clone(&slot),
                                                    deadline,
                                                    ctx: active.ctx,
                                                    reexec_on_wake: true,
                                                },
                                            );
                                        },
                                    );
                                    let parked = world.domain.mark_fiber_parked(active.handle, key);
                                    task.ctx = active.resumer_ctx;
                                    task.kind = active.resumer_kind;
                                    if !parked {
                                        if active.block {
                                            task.exec.rewind_for_reexec();
                                            continue;
                                        }
                                        task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                                        continue;
                                    }
                                    if active.block {
                                        task.exec.rewind_for_reexec();
                                        if matches!(task.kind, ContextKind::ServeHandler(_))
                                            && !task.serve_stack.is_empty()
                                        {
                                            if let Some(pause) = park_active_serve(
                                                world,
                                                code,
                                                task,
                                                key,
                                                slot,
                                                deadline,
                                                ParkKind::Reexec,
                                            ) {
                                                return pause;
                                            }
                                            continue;
                                        }
                                        return CarrierPause::BlockOn {
                                            key,
                                            slot,
                                            deadline,
                                            timeout_ns: dl_ns,
                                            kind: ParkKind::Reexec,
                                        };
                                    }
                                    task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                                    continue;
                                }
                                if matches!(task.kind, ContextKind::ServeHandler(_))
                                    && !task.serve_stack.is_empty()
                                {
                                    if let Some(tok) = handoff_tok.take() {
                                        tok.leave(&mut task.tls);
                                    }
                                    if let Some(pause) = park_active_serve(
                                        world,
                                        code,
                                        task,
                                        key,
                                        slot,
                                        deadline,
                                        ParkKind::CapCall,
                                    ) {
                                        return pause;
                                    }
                                    continue;
                                }
                                // Keep `task.exec.pending` set while parked so `WakeReason::Interrupted`
                                // can either deliver `-EINTR` or `rewind_for_reexec` (`SA_RESTART`)
                                // before injecting the signal upcall!
                                task.handoff_wait = handoff_tok.take();
                                obs.on_cap_parked(
                                    world,
                                    task.ctx,
                                    handle,
                                    type_id,
                                    op,
                                    interruptible,
                                );
                                return CarrierPause::BlockOn {
                                    key,
                                    slot,
                                    deadline,
                                    timeout_ns: dl_ns,
                                    kind: ParkKind::CapCall,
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
                let deadline = dl_ns.map(|ns| world.runtime.deadline_after(ns));
                match world.waits.register_object_checked(
                    key,
                    spec,
                    || true,
                    || world.domain.is_interrupt_pending(),
                ) {
                    RegisteredPark::Parked { slot, .. } => {
                        if matches!(task.kind, ContextKind::ServeHandler(_))
                            && !task.serve_stack.is_empty()
                        {
                            if let Some(pause) = park_active_serve(
                                world,
                                code,
                                task,
                                key,
                                slot,
                                deadline,
                                ParkKind::Reexec,
                            ) {
                                return pause;
                            }
                            continue;
                        }
                        return CarrierPause::BlockOn {
                            key,
                            slot,
                            deadline,
                            timeout_ns: dl_ns,
                            kind: ParkKind::Reexec,
                        };
                    }
                    RegisteredPark::Paused => return CarrierPause::Paused,
                    RegisteredPark::Revoked => {
                        let fallback = if world.domain.poll_flags().contains(PollFlags::KILL) {
                            Trap::Killed
                        } else {
                            Trap::OutOfFuel
                        };
                        return CarrierPause::Finished(
                            world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(fallback)),
                        );
                    }
                    RegisteredPark::Immediate(_) | RegisteredPark::Interrupted => {}
                }
            }

            Step::PageFault { addr } => {
                // §2.2 / #3166: demand-page faults block the whole vCPU (never yielding
                // `FIBER_PARKED` even when a GuestFiber is active on `task.fiber_stack`).
                match crate::powerbox::enqueue_page_fault(
                    world,
                    addr,
                    (!O::SINGLE_STEP).then_some((carrier_id, parallel)),
                ) {
                    Err(t) => {
                        world.record_fault_addr(addr);
                        let exit = ContextExit::Trapped(t);
                        world.ctl.end(exit.clone());
                        return CarrierPause::Finished(exit);
                    }
                    Ok(crate::powerbox::PageFaultEnqueue::Supplied) => {
                        continue;
                    }
                    Ok(crate::powerbox::PageFaultEnqueue::Retry) => {
                        return CarrierPause::Yielded;
                    }
                    Ok(crate::powerbox::PageFaultEnqueue::Parked(key, reply)) => {
                        let waiter_kind = if task.kind == ContextKind::GuestFiber {
                            ContextKind::Thread
                        } else {
                            task.kind
                        };
                        let spec = WaiterSpec {
                            domain: world.domain.id,
                            ctx: task.ctx,
                            kind: waiter_kind,
                            interruptible: false,
                        };
                        let still_waiting =
                            || world.domain.poll_flags().is_empty() && reply.is_pending();
                        match world
                            .waits
                            .register_object_checked(key, spec, still_waiting, || false)
                        {
                            RegisteredPark::Parked { slot, .. } => {
                                if matches!(task.kind, ContextKind::ServeHandler(_))
                                    && !task.serve_stack.is_empty()
                                {
                                    if let Some(pause) = park_active_serve(
                                        world,
                                        code,
                                        task,
                                        key,
                                        slot,
                                        None,
                                        ParkKind::PageFault { reply, addr },
                                    ) {
                                        return pause;
                                    }
                                    continue;
                                }
                                return CarrierPause::BlockOn {
                                    key,
                                    slot,
                                    deadline: None,
                                    timeout_ns: None,
                                    kind: ParkKind::PageFault { reply, addr },
                                };
                            }
                            RegisteredPark::Paused => return CarrierPause::Paused,
                            RegisteredPark::Revoked => {
                                let fallback =
                                    if world.domain.poll_flags().contains(PollFlags::KILL) {
                                        Trap::Killed
                                    } else {
                                        Trap::OutOfFuel
                                    };
                                return CarrierPause::Finished(
                                    world
                                        .domain
                                        .terminal_exit()
                                        .unwrap_or(ContextExit::Trapped(fallback)),
                                );
                            }
                            RegisteredPark::Immediate(_) | RegisteredPark::Interrupted => {
                                if !matches!(reply.take(), Some(temen_kernel::SvcReply::Ok(_))) {
                                    world.record_fault_addr(addr);
                                    let exit = ContextExit::Trapped(Trap::MemoryFault);
                                    world.ctl.end(exit.clone());
                                    return CarrierPause::Finished(exit);
                                }
                            }
                        }
                    }
                }
            }

            Step::TierUp { module, func, args } => {
                // A `GuestFiber` cannot park across an emitted wasm frame (wasm has no stack
                // switching and bounce tasks run with an empty `fiber_stack`), and a durable
                // (`FreezeAuthority`) or actively freezing domain cannot preempt mid-wasm-loop to
                // capture canonical `FrameSnap` (`#3343`), so decline tier-up back to Bytecode
                // whenever freeze preemption is required.
                if allow_coop_yields
                    && !tierup_blocked_by_freeze(world)
                    && (task.kind != ContextKind::GuestFiber || !func_may_park_in_fiber(code, func))
                {
                    if let Some(mapped) = crate::tierup::tierup_extent(
                        img.bytecode_mem.as_deref(),
                        task.exec.tierup_page_checked(),
                    ) {
                        // `BcOp::Call`/`CallDyn` debited the callee-entry safepoint before
                        // pausing for `Step::TierUp`; hand that 1 unit back so the emitted
                        // callee's entry `emit_fuel_check` consumes it without double-charging
                        // (INVARIANTS.md #9, #1997).
                        world.refund_emitted_fuel(fuel, 1);
                        return CarrierPause::TierUp {
                            module,
                            func,
                            argv: args,
                            mapped,
                            memory: img.bytecode_mem.as_ref().and_then(|m| m.foreign_id()),
                        };
                    }
                }
                if let Err(t) =
                    task.exec
                        .decline_tierup(img.code(), func, &args, cfg.max_call_depth)
                {
                    let exit = ContextExit::Trapped(t);
                    world.ctl.end(exit.clone());
                    return CarrierPause::Finished(exit);
                }
            }
        }
    }
}

/// True when `world` must stay on preemptible Bytecode instead of entering an emitted wasm-JIT
/// frame (`#3343`, `#3547`): domains holding `FreezeAuthority` (`is_durable_run()`) stay on
/// Bytecode unless the host drives cooperative wasm-JIT freeze unwind (`wasm_freeze_unwind()`),
/// and any domain actively handling a `PollFlags::FREEZE` / frame-freeze request never launches a
/// new emitted frame during quiescence.
#[inline]
fn tierup_blocked_by_freeze(world: &DomainWorld) -> bool {
    (world.is_durable_run() && !world.wasm_freeze_unwind())
        || world.is_frame_freezing()
        || world.domain.poll_flags().contains(PollFlags::FREEZE)
}

/// Conservative reachability check used only when a `GuestFiber` is about to tier up: returns
/// `true` if `entry` can reach any op that may bounce-park or switch fibers/servers (so the call
/// stays interpreted on the fiber's real `ExecState` and `fiber_stack`).
fn func_may_park_in_fiber(code: &temen_bytecode::Code, entry: u32) -> bool {
    use temen_bytecode::compile::BcOp;
    let n = code.funcs.len();
    let Some(start) = (entry as usize).checked_sub(0).filter(|&i| i < n) else {
        return true;
    };
    let mut visited = vec![false; n];
    let mut stack = vec![start];
    visited[start] = true;
    while let Some(fi) = stack.pop() {
        for op in &code.funcs[fi].ops {
            match *op {
                BcOp::Call { func, .. } | BcOp::ReturnCall { func, .. } => {
                    let target = func as usize;
                    if target >= n {
                        return true;
                    }
                    if !visited[target] {
                        visited[target] = true;
                        stack.push(target);
                    }
                }
                BcOp::CallIndirect { .. }
                | BcOp::ReturnCallIndirect { .. }
                | BcOp::CapCall { .. }
                | BcOp::PicCallSym { .. }
                | BcOp::MemoryWait { .. }
                | BcOp::ThreadJoin { .. }
                | BcOp::ContResume { .. }
                | BcOp::Suspend { .. } => return true,
                _ => {}
            }
        }
    }
    false
}

/// High-bit tag matching `temen_wasm_jit::PIC_IMPORT_BOUNCE_BASE`: a synchronous bounce targeting a
/// retained domain powerbox import (`domain_import_slot = target & !PIC_IMPORT_BOUNCE_TAG`).
const PIC_IMPORT_BOUNCE_TAG: u32 = 0x8000_0000;

/// Look up `(nparams, nresults)` for a retained domain import `domain_import_slot`.
fn domain_import_arity(world: &DomainWorld, domain_import_slot: u32) -> Option<(usize, usize)> {
    let img = world.image();
    let imp = img.imports().get(domain_import_slot as usize)?;
    let temen_ir::ImportShape::Func(ty_idx) = imp.shape else {
        return None;
    };
    match img.types().get(ty_idx as usize) {
        Some(temen_ir::TypeEntry::Func(ft)) => Some((ft.params.len(), ft.results.len())),
        _ => None,
    }
}

/// Shared Stage 4 PIC synchronous host-import bounce dispatcher for both [`CoopPump::bounce`] and
/// [`run_parallel_bounce`] (`#3515`, `#3557`, Invariant 15).
#[allow(clippy::too_many_arguments)]
fn dispatch_pic_import_bounce(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    domain_import_slot: u32,
    io: &mut [i64],
    fuel: &mut FuelCell,
    tls: &mut i64,
) -> Result<usize, Trap> {
    let (nparams, nresults) =
        domain_import_arity(world, domain_import_slot).ok_or(Trap::CapFault)?;
    if nparams > io.len() || nresults > io.len() {
        return Err(Trap::CapFault);
    }
    let args: Vec<i64> = io[..nparams].to_vec();
    let mem_arc = world.guest_mem_arc();
    match crate::powerbox::dispatch_cap_call(
        world,
        carrier_id,
        ctx,
        kind,
        0,
        temen_ir::CAP_IMPORT_TYPE_ID,
        domain_import_slot,
        &args,
        nresults as u8,
        &mut io[..nresults],
        fuel,
        tls,
        false,
        mem_arc.as_deref(),
    ) {
        crate::powerbox::DispatchOutcome::Ready => Ok(nresults),
        crate::powerbox::DispatchOutcome::Trap(t) => Err(t),
        crate::powerbox::DispatchOutcome::Slow(slow) => match *slow {
            crate::powerbox::SlowDispatchOutcome::Result(res) => match res {
                crate::CapResult::Ready0 => Ok(0),
                crate::CapResult::Ready1(v) => {
                    if io.is_empty() {
                        Err(Trap::CapFault)
                    } else {
                        io[0] = v;
                        Ok(1)
                    }
                }
                crate::CapResult::Ready2(a, b) => {
                    if io.len() < 2 {
                        Err(Trap::CapFault)
                    } else {
                        io[0] = a;
                        io[1] = b;
                        Ok(2)
                    }
                }
                crate::CapResult::Kernel(CapOutcome::Ready(vals)) => {
                    if vals.len() > io.len() {
                        Err(Trap::CapFault)
                    } else {
                        io[..vals.len()].copy_from_slice(&vals);
                        Ok(vals.len())
                    }
                }
                crate::CapResult::Kernel(CapOutcome::Trap(t)) => Err(t),
                _ => Err(Trap::CapFault),
            },
            _ => Err(Trap::CapFault),
        },
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        crate::powerbox::DispatchOutcome::InvokeJitFast { .. } => Err(Trap::CapFault),
    }
}

/// Shared bounce target resolver for both [`CoopPump::bounce`] and [`run_parallel_bounce`]
/// (Invariant 15).
fn resolve_bounce_exec(world: &DomainWorld, target: u32, io: &[i64]) -> Result<ExecState, Trap> {
    let img = world.image();
    let code = img.code();
    if let Some(fn_table) = world.bytecode_fn_table() {
        let slot = target & ((fn_table.len().saturating_sub(1)) as u32);
        let (unit_code, unit_id, func_idx) =
            fn_table.resolve_slot(slot).ok_or(Trap::IndirectCallType)?;
        let f = unit_code
            .funcs
            .get(func_idx as usize)
            .ok_or(Trap::IndirectCallType)?;
        let nparams = f.num_params as usize;
        let args = io.get(..nparams).ok_or(Trap::CapFault)?;
        if unit_id == 0 && !fn_table.is_linked() {
            ExecState::new_entry(code, func_idx, args)
        } else {
            ExecState::new_unit_entry(unit_code, unit_id, func_idx, args)
        }
    } else {
        let mask = (code.funcs.len().next_power_of_two().saturating_sub(1)) as u32;
        let idx = target & mask;
        let f = code.funcs.get(idx as usize).ok_or(Trap::IndirectCallType)?;
        let nparams = f.num_params as usize;
        let args = io.get(..nparams).ok_or(Trap::CapFault)?;
        ExecState::new_entry(code, idx, args)
    }
}

/// Shared bounce signature slot-count resolver for [`CoopPump::bounce_slots`] and
/// [`crate::EmittedCall::bounce_slots`] (`#2688`, Invariant 15).
pub(crate) fn resolve_bounce_slots(world: &DomainWorld, target: u32) -> Option<(u32, u32)> {
    if target & PIC_IMPORT_BOUNCE_TAG != 0 {
        let (p, r) = domain_import_arity(world, target & !PIC_IMPORT_BOUNCE_TAG)?;
        return Some((p as u32, r as u32));
    }
    let img = world.image();
    let code = img.code();
    if let Some(fn_table) = world.bytecode_fn_table() {
        let slot = target & ((fn_table.len().saturating_sub(1)) as u32);
        let (unit_code, _unit_id, func_idx) = fn_table.resolve_slot(slot)?;
        let f = unit_code.funcs.get(func_idx as usize)?;
        Some((u32::from(f.num_params), u32::from(f.num_results)))
    } else {
        let mask = (code.funcs.len().next_power_of_two().saturating_sub(1)) as u32;
        let idx = target & mask;
        let f = code.funcs.get(idx as usize)?;
        Some((u32::from(f.num_params), u32::from(f.num_results)))
    }
}

/// #2412 — a granted child module's local-table emit (`compile_module_tierup_live`) masks
/// `call.dyn` to `m.funcs.len().next_power_of_two()`, whereas a child holding a `Jit` grant has a
/// larger dispatch table (`max(natural, 1 << jit_table_log2)`). Decline tier-up for that child so
/// out-of-range indices trap `IndirectCallType` identically to the oracle (Invariant #9).
fn child_table_exceeds_natural(world: &DomainWorld, m: &temen_ir::Module) -> bool {
    let natural = m.funcs.len().max(1).next_power_of_two();
    world.bytecode_fn_table().is_some_and(|t| t.len() > natural)
}

/// Attach parallel tier-up state (`offer_leaf` / root / child `ModuleOffer`) to a freshly created
/// parallel entry `ExecState`.
fn attach_parallel_tierup(
    world: &Arc<DomainWorld>,
    exec: &mut ExecState,
    entry: Option<(u32, Vec<i64>)>,
    is_root: bool,
    is_child_spawn: bool,
) -> Option<PendingLeaf> {
    let tier = world.runtime.parallel_tier()?;
    if world.is_durable_run() && !world.wasm_freeze_unwind() {
        return None;
    }
    // Stage 4 compile-once PIC `LinkedProgram` domain (root or §14 child, `#3557`, matching
    // `CoopPump::attach_program_with`).
    if let Some(fn_table) = world.bytecode_fn_table().filter(|t| t.is_linked()) {
        let digest = world.module_digest.unwrap_or([0u8; 32]);
        let mod_id = world
            .runtime
            .register_parallel_linked_program(world.domain.id, is_root);
        let mem_ok = {
            let img = world.image();
            img.bytecode_mem
                .as_ref()
                .is_some_and(|bm| bm.one_span() && bm.foreign_id().is_none())
        };
        if !mem_ok {
            return None;
        }
        let emit = world
            .runtime
            .parallel_linked_emit(mod_id, digest, &fn_table, world)?;
        if emit.is_empty() {
            return None;
        }
        let (entry_func, entry_args) = entry.unwrap_or((0, Vec::new()));
        let pending = (is_child_spawn
            && emit
                .eligible
                .get(entry_func as usize)
                .copied()
                .unwrap_or(false))
        .then_some(PendingLeaf {
            module: mod_id,
            entry_func,
            entry_args,
            paged: emit.page_checked,
            parks: false,
            is_leaf: false,
            resume: false,
            resume_frame: None,
        });
        world.set_parallel_tier_info(mod_id, emit.clone());
        exec.set_tierup(mod_id, emit);
        return pending;
    }
    let prog = world.runtime.register_parallel_program(world, is_root);
    if let Some((_, _, ref m)) = prog {
        let img = world.image();
        if crate::tierup::foreign_blocks_shared_region_emit(img.bytecode_mem.as_deref(), m) {
            return None;
        }
    }
    if let (false, Some((entry_func, entry_args))) = (is_child_spawn, entry.as_ref()) {
        if let (Some(ref leaf_emit), Some((mod_id, digest, ref m))) = (&tier.config.leaf, &prog) {
            if is_root || !child_table_exceeds_natural(world, m) {
                let img = world.image();
                let durable = world.is_durable_run() && !world.wasm_freeze_unwind();
                let pb = world.powerbox.lock_read();
                let offered = crate::tierup::offer_leaf(
                    leaf_emit,
                    &pb,
                    world.caps.as_ref(),
                    img.bytecode_mem.as_deref(),
                    durable,
                    m,
                    *mod_id as usize,
                    *digest,
                    *entry_func,
                );
                drop(pb);
                if let Some(leaf) = offered {
                    return Some(PendingLeaf {
                        module: *mod_id,
                        entry_func: *entry_func,
                        entry_args: entry_args.clone(),
                        paged: leaf.paged,
                        parks: leaf.parks,
                        is_leaf: true,
                        resume: false,
                        resume_frame: None,
                    });
                }
            }
        }
    }
    let (entry_func, entry_args) = entry.unwrap_or((0, Vec::new()));
    if is_root {
        let emit = if !tier.config.root.is_empty() {
            Some(tier.config.root.clone())
        } else if let Some((mod_id, digest, ref m)) = prog {
            world.runtime.parallel_module_emit(mod_id, digest, m)
        } else {
            None
        };
        if let Some(emit) = emit.filter(|e| !e.is_empty()) {
            world.set_parallel_tier_info(0, emit.clone());
            exec.set_tierup(0, emit);
        }
        return None;
    }
    if is_child_spawn || tier.config.modules.is_some() {
        if let Some((mod_id, digest, ref m)) = prog {
            if child_table_exceeds_natural(world, m) {
                return None;
            }
            if let Some(emit) = world.runtime.parallel_module_emit(mod_id, digest, m) {
                if !emit.is_empty() {
                    let pending = (is_child_spawn
                        && emit
                            .eligible
                            .get(entry_func as usize)
                            .copied()
                            .unwrap_or(false))
                    .then_some(PendingLeaf {
                        module: mod_id,
                        entry_func,
                        entry_args,
                        paged: emit.page_checked,
                        parks: false,
                        is_leaf: false,
                        resume: false,
                        resume_frame: None,
                    });
                    world.set_parallel_tier_info(mod_id, emit.clone());
                    exec.set_tierup(mod_id, emit);
                    return pending;
                }
            }
        }
    }
    None
}

/// Engine-parameterized root task for [`PreparedParallelRoot`] (`#2561`, `#2662`, `INVARIANTS.md` #15).
enum PreparedParallelTask {
    Bytecode {
        task: Box<CarrierTask>,
        leaf: Option<PendingLeaf>,
    },
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    Cranelift { entry_func: u32, args: Vec<i64> },
}

/// Prepared root state for [`crate::ParallelRun`] (either run inline on first `step()` when
/// `pump = false` or on a spawned carrier thread when `pump = true`).
pub(crate) struct PreparedParallelRoot {
    pub(crate) world: Arc<DomainWorld>,
    task: PreparedParallelTask,
    _root_lane: LaneGuard,
    persistent_root: bool,
    prev_external_wake: Option<bool>,
}

/// Build the root [`DomainWorld`] and [`PreparedParallelRoot`] for [`crate::ParallelRun`].
pub(crate) fn prepare_parallel_root(
    engine: Engine,
    entry_func: u32,
    args: &[i64],
    cfg: RunConfig,
    signal: Option<Arc<crate::parallel::PumpSignal>>,
) -> Result<PreparedParallelRoot, Trap> {
    let world = DomainWorld::new(engine, cfg)?;
    prepare_parallel_root_over_world(world, None, entry_func, args, false, signal)
}

/// Build the root [`DomainWorld`] and [`PreparedParallelRoot`] for a Stage 4 compile-once PIC
/// [`crate::LinkedProgram`] (`#3557`), sharing [`prepare_parallel_root_over_world`] (Invariant 15).
pub(crate) fn prepare_parallel_root_linked(
    prog: &crate::pic_link::LinkedProgram,
    args: &[i64],
    cfg: RunConfig,
    signal: Option<Arc<crate::parallel::PumpSignal>>,
) -> Result<PreparedParallelRoot, Trap> {
    let (entry_lib, entry_func) = prog.entry();
    let world = DomainWorld::new_linked(prog, entry_lib, entry_func, cfg)?;
    prepare_parallel_root_over_world(
        world,
        Some(entry_lib as u32),
        entry_func,
        args,
        false,
        signal,
    )
}

/// Prepare one parallel root call over an existing [`DomainWorld`] (shared by one-shot
/// `ParallelRun::new`, `ParallelRun::new_linked`, `CoopPump` on `Engine::Cranelift`, and
/// `DomainSession::begin_pump`).
pub(crate) fn prepare_parallel_root_over_world(
    world: Arc<DomainWorld>,
    linked_entry_lib: Option<u32>,
    entry_func: u32,
    args: &[i64],
    persistent_root: bool,
    signal: Option<Arc<crate::parallel::PumpSignal>>,
) -> Result<PreparedParallelRoot, Trap> {
    let prev_external_wake = if signal.is_some() {
        Some(world.runtime.set_external_wake(true))
    } else {
        None
    };
    if let Some(sig) = signal {
        world.runtime.set_pump_signal(sig);
    }
    let Some(root_lane) = LaneGuard::acquire(&world.budgets, world.domain.budget) else {
        if let Some(prev) = prev_external_wake {
            world.runtime.set_external_wake(prev);
        }
        world.runtime.clear_pump_signal();
        if !persistent_root {
            world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
        }
        return Err(Trap::ThreadFault);
    };
    let task = {
        let img = world.image();
        match &img.engine {
            Engine::Bytecode(code) => {
                let exec_res = match linked_entry_lib {
                    Some(uid) => ExecState::new_unit_entry(Arc::clone(code), uid, entry_func, args),
                    None => ExecState::new_entry(code, entry_func, args),
                };
                let mut root_exec = match exec_res {
                    Ok(e) => e,
                    Err(t) => {
                        drop(img);
                        drop(root_lane);
                        if let Some(prev) = prev_external_wake {
                            world.runtime.set_external_wake(prev);
                        }
                        world.runtime.clear_pump_signal();
                        if !persistent_root {
                            world.finish_domain(ContextExit::Trapped(t));
                        }
                        return Err(t);
                    }
                };
                drop(img);
                let leaf = attach_parallel_tierup(
                    &world,
                    &mut root_exec,
                    Some((entry_func, args.to_vec())),
                    true,
                    false,
                );
                PreparedParallelTask::Bytecode {
                    task: Box::new(CarrierTask::new_root(&world, root_exec)),
                    leaf,
                }
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(_) => {
                drop(img);
                PreparedParallelTask::Cranelift {
                    entry_func,
                    args: args.to_vec(),
                }
            }
        }
    };
    Ok(PreparedParallelRoot {
        world,
        task,
        _root_lane: root_lane,
        persistent_root,
        prev_external_wake,
    })
}

/// Single shared parallel-mode freeze quiesce + snapshot capture sequence (`#3318`, Invariant #15).
fn finish_parallel_freeze_capture(
    world: &Arc<DomainWorld>,
    root_tls: i64,
    root_exit: &mut ContextExit,
    _capture_harvest: bool,
) {
    if !world.is_frame_freezing() {
        return;
    }
    world.propagate_freeze_to_children();
    world
        .waits
        .wake_domain(world.domain.id, WakeReason::Freeze, false);
    world.join_all_os_threads();
    world.runtime.join_process_threads_preserve_fibers();
    let _ = world.capture_and_store_snapshot(root_tls);
    *root_exit = ContextExit::Returned(Vec::new());
}

/// Execute a prepared parallel root to completion, draining child/process threads and collecting
/// [`RunOutput`].
pub(crate) fn run_parallel_root(prepared: PreparedParallelRoot) -> RunOutput {
    let PreparedParallelRoot {
        world,
        task,
        _root_lane,
        persistent_root,
        prev_external_wake,
    } = prepared;
    let root_exit = match task {
        PreparedParallelTask::Bytecode { task, leaf } => {
            let (mut exit, root_tls) =
                drive_parallel_task_with_leaf(&world, CarrierId(0), *task, Some(_root_lane), leaf);
            finish_parallel_freeze_capture(&world, root_tls, &mut exit, false);
            exit
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        PreparedParallelTask::Cranelift { entry_func, args } => {
            if persistent_root {
                crate::cranelift::run_cranelift_session_call(
                    &world,
                    entry_func,
                    &args,
                    0,
                    Some(_root_lane),
                )
            } else {
                crate::cranelift::run_cranelift_entry(&world, entry_func, &args, Some(_root_lane))
            }
        }
    };
    if let Some(prev) = prev_external_wake {
        world.runtime.set_external_wake(prev);
    }
    world.runtime.clear_pump_signal();
    let tear_down_all =
        !persistent_root || root_exit.is_domain_terminal() || world.is_frame_freezing();
    if tear_down_all {
        world.finish_domain(root_exit.clone());
        world.runtime.shutdown_all_domains();
        world.join_all_os_threads();
        world.clear_fibers();
        world.runtime.join_process_threads();
    } else {
        world.runtime.shutdown_child_domains(world.domain.id);
        world.runtime.join_process_threads();
    }
    let exit = world.domain.terminal_exit().unwrap_or(root_exit);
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
        snapshot: world.take_captured_snapshot(),
        trap_backtrace: world.take_trap_backtrace(),
        trap_fiber: world.take_trap_fiber(),
        fault_addr: world.take_fault_addr(),
        notes: world.runtime.take_notes(),
        twin_traps: world.collect_twin_traps(),
        vcpus_spawned: u64::from(world.next_carrier.load(Ordering::Relaxed)),
        result_types: world.active_result_types(),
        jit_tables: world.capture_jit_tables(),
        powerbox: Box::new(world.capture_powerbox_summary()),
        domain_tree: world.runtime.domain_tree_report().map(Box::new),
    }
}

/// Build a terminal [`RunOutput`] for a [`crate::ParallelRun`] that failed or was already finished.
pub(crate) fn finish_parallel_root(world: &Arc<DomainWorld>, trap: Trap) -> RunOutput {
    let exit = world
        .domain
        .terminal_exit()
        .unwrap_or(ContextExit::Trapped(trap));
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
        snapshot: world.take_captured_snapshot(),
        trap_backtrace: world.take_trap_backtrace(),
        trap_fiber: world.take_trap_fiber(),
        fault_addr: world.take_fault_addr(),
        notes: world.runtime.take_notes(),
        twin_traps: world.collect_twin_traps(),
        vcpus_spawned: u64::from(world.next_carrier.load(Ordering::Relaxed)),
        result_types: world.active_result_types(),
        jit_tables: world.capture_jit_tables(),
        powerbox: Box::new(world.capture_powerbox_summary()),
        domain_tree: world.runtime.domain_tree_report().map(Box::new),
    }
}

/// Synchronous cross-tier bounce called from [`crate::EmittedCall::bounce`] on a parallel carrier
/// thread: runs `target` through the unified [`drive_parallel_loop`] so bounces may block on
/// futex/pipe/stdin/declared-cap waits or re-enter emitted code seamlessly (Invariant 15).
///
/// Borrowed per-carrier serve state preserved across [`run_parallel_bounce`] (`#3558`).
///
/// The caller's `serve_stack` stays untouched on the outer [`CarrierTask`] so a bounce from inside
/// an active serve handler never pops the outer `ActiveServe` on normal return, while
/// `parked_serves`, `serve_wait_deadline`, and `handoff_wait` persist across bounces so an emitted
/// server loop bouncing `svc.wait`/`svc.poll` retains parked handlers across calls.
pub(crate) struct BounceServeState<'a> {
    pub(crate) parked_serves: &'a mut Vec<ParkedBytecodeServe>,
    pub(crate) serve_wait_deadline: &'a mut Option<Deadline>,
    pub(crate) handoff_wait: &'a mut Option<temen_kernel::HandoffWaitToken>,
    pub(crate) tierup: &'a mut Option<Box<temen_bytecode::TierUpTracker>>,
}

/// `#3482`: Single-instruction outlined `MemoryNotify` wrappers fast-path directly into
/// `BytecodeMem::confine_for_notify` + `WaitIndex::notify` without allocating a `CarrierTask` or
/// `ExecState` when unmetered, unobserved, and no domain poll flags are pending.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_parallel_bounce(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    thread_slot: Option<u32>,
    context_slot: u32,
    tls: &mut i64,
    fuel: &mut FuelCell,
    spill: &mut Vec<u64>,
    serve_state: &mut BounceServeState<'_>,
    target: u32,
    io: &mut [i64],
) -> Result<usize, Trap> {
    if target & PIC_IMPORT_BOUNCE_TAG != 0 {
        return dispatch_pic_import_bounce(
            world,
            carrier_id,
            ctx,
            kind,
            target & !PIC_IMPORT_BOUNCE_TAG,
            io,
            fuel,
            tls,
        );
    }
    if !world.metered
        && kind != ContextKind::GuestFiber
        && world.domain.poll_flags().is_empty()
        && world.runtime.observer().is_none()
    {
        if let Some(n) = try_fast_parallel_bounce(world, target, io)? {
            return Ok(n);
        }
    }
    let mut bounce_exec = resolve_bounce_exec(world, target, io)?;
    bounce_exec.restore_tierup(serve_state.tierup.take());
    let mut bounce_task = CarrierTask {
        ctx,
        kind,
        exec: bounce_exec,
        fiber_stack: Vec::new(),
        serve_stack: Vec::new(),
        parked_serves: std::mem::take(serve_state.parked_serves),
        serve_wait_deadline: serve_state.serve_wait_deadline.take(),
        handoff_wait: serve_state.handoff_wait.take(),
        tls: *tls,
        thread_slot: thread_slot.map(|s| s as u16),
        foreign_ctx_slot: context_slot,
        foreign_ctx_guard: None,
        paused_futex_key: None,
    };
    let start_epoch = world.image_epoch();
    let exit = drive_parallel_loop(world, carrier_id, &mut bounce_task, fuel, spill, None, None);
    *tls = bounce_task.tls;
    *serve_state.parked_serves = bounce_task.parked_serves;
    *serve_state.serve_wait_deadline = bounce_task.serve_wait_deadline;
    *serve_state.handoff_wait = bounce_task.handoff_wait;
    *serve_state.tierup = bounce_task.exec.take_tierup();
    match exit {
        ContextExit::Returned(vals) => {
            if world.image_epoch() != start_epoch {
                // Image was replaced (`execve` / `self.exec_module`) inside the bounce and the
                // replacement program completed; never return into the defunct pre-exec caller.
                return Err(Trap::Exit(0));
            }
            if vals.len() > io.len() {
                return Err(Trap::CapFault);
            }
            io[..vals.len()].copy_from_slice(&vals);
            Ok(vals.len())
        }
        ContextExit::Exited(code) => Err(Trap::Exit(code)),
        ContextExit::Trapped(t) => Err(t),
    }
}

/// `#3482`: Zero-allocation fast-path for single-instruction outlined `MemoryNotify` bounce
/// wrappers (`outline_cap_calls`), executing the exact same confinement (`confine_for_notify`) and
/// `WaitIndex::notify` kernel path as `Step::FutexNotify` without constructing `ExecState` or
/// `CarrierTask`. Returns `Ok(None)` for any other bounce target.
fn try_fast_parallel_bounce(
    world: &DomainWorld,
    target: u32,
    io: &mut [i64],
) -> Result<Option<usize>, Trap> {
    let img = world.image();
    let code = img.code();
    let (unit_code, func_idx) = if let Some(fn_table) = world.bytecode_fn_table() {
        let slot = target & ((fn_table.len().saturating_sub(1)) as u32);
        let Some((uc, _uid, fidx)) = fn_table.resolve_slot(slot) else {
            return Ok(None);
        };
        (uc, fidx)
    } else {
        let mask = (code.funcs.len().next_power_of_two().saturating_sub(1)) as u32;
        (Arc::clone(code), target & mask)
    };
    let Some(f) = unit_code.funcs.get(func_idx as usize) else {
        return Ok(None);
    };
    if f.num_params != 2 || f.num_results != 1 {
        return Ok(None);
    }
    let [temen_bytecode::compile::BcOp::MemoryNotify {
        dst,
        addr: 0,
        count: 1,
    }, temen_bytecode::compile::BcOp::Return {
        vals_start,
        vals_len: 1,
    }] = f.ops.as_slice()
    else {
        return Ok(None);
    };
    if f.arg_regs.get(*vals_start as usize).copied() != Some(*dst) {
        return Ok(None);
    }
    if io.len() < 2 {
        return Err(Trap::CapFault);
    }
    let Some(mem) = img.bytecode_mem.as_deref() else {
        return Err(Trap::MemoryFault);
    };
    let eff = temen_mask::Window::with_mapped(mem.reserved_log2(), mem.mapped())
        .checked_reserved(io[0] as u64, 0, 1)
        .ok_or(Trap::MemoryFault)?;
    let key = world.futex_key(eff);
    let woken = world
        .waits
        .notify(key, io[1] as i32 as u32, WakeReason::Ready);
    io[0] = i64::from(woken as i32);
    Ok(Some(1))
}

/// Parallel Carrier driver (runs `Root` on the caller's thread and each spawned `Thread` on its
/// own OS thread or custom-platform Web Worker, sharing ONE `DomainWorld`).
fn drive_parallel_task(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    task: CarrierTask,
    lane_guard: Option<LaneGuard>,
) -> (ContextExit, i64) {
    drive_parallel_task_with_leaf(world, carrier_id, task, lane_guard, None)
}

fn drive_parallel_task_with_leaf(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    task: CarrierTask,
    lane_guard: Option<LaneGuard>,
    initial_leaf: Option<PendingLeaf>,
) -> (ContextExit, i64) {
    let (exit, tls, lane_guard) =
        drive_parallel_task_keep_lane(world, carrier_id, task, lane_guard, initial_leaf);
    drop(lane_guard);
    (exit, tls)
}

fn drive_parallel_task_keep_lane(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    mut task: CarrierTask,
    lane_guard: Option<LaneGuard>,
    initial_leaf: Option<PendingLeaf>,
) -> (ContextExit, i64, Option<LaneGuard>) {
    drive_parallel_task_keep_lane_ref(world, carrier_id, &mut task, lane_guard, initial_leaf)
}

fn drive_parallel_task_keep_lane_ref(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    task: &mut CarrierTask,
    mut lane_guard: Option<LaneGuard>,
    initial_leaf: Option<PendingLeaf>,
) -> (ContextExit, i64, Option<LaneGuard>) {
    if lane_guard.is_none() {
        lane_guard = LaneGuard::acquire_blocking(&world.budgets, world.domain.budget, || {
            world.domain.terminal_exit().is_some() || world.is_frame_freezing()
        });
        if lane_guard.is_none() {
            if world.is_frame_freezing() {
                world.record_frozen_carrier_task(task);
                let nres = world.active_result_types().len();
                let exit = ContextExit::Returned(vec![0; nres]);
                if let Some(slot) = task.thread_slot {
                    drop(task.foreign_ctx_guard.take());
                    world.finish_thread(task.ctx, slot, exit.clone());
                }
                return (exit, task.tls, None);
            }
            let exit = world
                .domain
                .terminal_exit()
                .unwrap_or(ContextExit::Trapped(Trap::ThreadFault));
            if let Some(slot) = task.thread_slot {
                drop(task.foreign_ctx_guard.take());
                world.finish_thread(task.ctx, slot, exit.clone());
            }
            return (exit, task.tls, None);
        }
    }
    let mut fuel = if task.thread_slot.is_some() && world.metered {
        FuelCell::metered(0)
    } else {
        world.make_fuel_cell()
    };
    let spill_words = world.runtime.parallel_tier().map_or(0, |t| t.spill_words);
    let mut spill = if spill_words > 0 {
        vec![0u64; spill_words]
    } else {
        Vec::new()
    };
    let exit = drive_parallel_loop(
        world,
        carrier_id,
        task,
        &mut fuel,
        &mut spill,
        initial_leaf,
        Some(&mut lane_guard),
    );
    world.refund_fuel(&mut fuel);
    if let Some(slot) = task.thread_slot {
        // Release the D66 lane and any foreign context slot *before* `finish_thread` publishes
        // `rec.exit = Some(...)` so a joiner waking from `thread.join` can immediately re-spawn
        // under an exact lane/context-slot ceiling (#3214, #3352). Call unconditionally:
        // `finish_thread` itself distinguishes an unwound thread (`has_unwound_thread(ctx)` ->
        // preserve `durable_threads`, mark `unwound`) from a thread that returned right before
        // freeze fired (publish `rec.exit` so snapshot sees it completed rather than a live thread
        // missing `context_frames`).
        drop(lane_guard.take());
        drop(task.foreign_ctx_guard.take());
        world.finish_thread(task.ctx, slot, exit.clone());
    }
    (exit, task.tls, lane_guard)
}

/// Shared parallel carrier execution loop used by both [`drive_parallel_task_with_leaf`] and
/// [`run_parallel_bounce`] (Invariant 15).
fn drive_parallel_loop(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    task: &mut CarrierTask,
    fuel: &mut FuelCell,
    spill: &mut Vec<u64>,
    mut pending_leaf: Option<PendingLeaf>,
    mut lane_guard: Option<&mut Option<LaneGuard>>,
) -> ContextExit {
    let has_tier = world.runtime.parallel_tier().is_some();
    loop {
        if let Some(leaf) = pending_leaf.take() {
            if !tierup_blocked_by_freeze(world) {
                if let Some(tier) = world.runtime.parallel_tier() {
                    let mut lent_tierup = task.exec.take_tierup();
                    let mut call = crate::parallel::EmittedCall::new(
                        crate::parallel::EmittedTarget::Region {
                            module: leaf.module,
                            func: leaf.entry_func,
                        },
                        &leaf.entry_args,
                        world,
                        carrier_id,
                        task.ctx,
                        task.kind,
                        task.thread_slot.map(u32::from),
                        task.foreign_ctx_slot,
                        task.tls,
                        fuel,
                        leaf.paged,
                        leaf.is_leaf,
                        spill,
                        BounceServeState {
                            parked_serves: &mut task.parked_serves,
                            serve_wait_deadline: &mut task.serve_wait_deadline,
                            handoff_wait: &mut task.handoff_wait,
                            tierup: &mut lent_tierup,
                        },
                    );
                    let res = (tier.run)(&mut call);
                    task.tls = call.tls;
                    let fault = call.fault;
                    let results = std::mem::take(&mut call.results);
                    drop(call);
                    task.exec.restore_tierup(lent_tierup);
                    if let Some(addr) = fault {
                        world.record_fault_addr(addr);
                    }
                    match res {
                        Ok(()) => return ContextExit::Returned(results),
                        Err(Trap::Exit(code)) => {
                            let exit = ContextExit::Exited(code);
                            world.ctl.end(exit.clone());
                            return exit;
                        }
                        Err(t) => {
                            let exit = world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(t));
                            world.ctl.end(exit.clone());
                            return exit;
                        }
                    }
                }
            }
        }
        match step_carrier_once(world, carrier_id, task, fuel, true, has_tier, None) {
            CarrierPause::Finished(exit) => break exit,
            CarrierPause::Frozen => {
                world.record_frozen_carrier_task(task);
                let nres = world.active_result_types().len();
                break ContextExit::Returned(vec![0; nres]);
            }
            CarrierPause::Yielded => {
                #[cfg(not(target_family = "wasm"))]
                std::thread::yield_now();
            }
            CarrierPause::Paused => {
                world.refund_fuel(fuel);
                if let Some(ref mut lg) = lane_guard {
                    let _ = lg.take();
                }
                match world.wait_while_paused_with_deadlock_check() {
                    Ok(true) => {}
                    Ok(false) => {
                        let fallback = if world.domain.poll_flags().contains(PollFlags::KILL) {
                            Trap::Killed
                        } else {
                            Trap::OutOfFuel
                        };
                        break world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(fallback));
                    }
                    Err(t) => {
                        let exit = world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(t));
                        world.ctl.end(exit.clone());
                        break exit;
                    }
                }
                if world.domain.poll_flags().contains(PollFlags::FREEZE)
                    && world.trigger_frame_freeze()
                {
                    if let Some(fkey) = task.paused_futex_key.take() {
                        if world.should_spurious_wake_futex_on_freeze(fkey) {
                            task.exec.deliver_i32(WAIT_OK);
                        } else {
                            task.exec.rewind_for_reexec();
                        }
                    }
                    world.record_frozen_carrier_task(task);
                    let nres = world.active_result_types().len();
                    break ContextExit::Returned(vec![0; nres]);
                }
                if let Some(ref mut lg) = lane_guard {
                    let Some(g) =
                        LaneGuard::acquire_blocking(&world.budgets, world.domain.budget, || {
                            world.domain.terminal_exit().is_some() || world.is_frame_freezing()
                        })
                    else {
                        if world.is_frame_freezing() {
                            if let Some(fkey) = task.paused_futex_key.take() {
                                if world.should_spurious_wake_futex_on_freeze(fkey) {
                                    task.exec.deliver_i32(WAIT_OK);
                                } else {
                                    task.exec.rewind_for_reexec();
                                }
                            }
                            world.record_frozen_carrier_task(task);
                            let nres = world.active_result_types().len();
                            break ContextExit::Returned(vec![0; nres]);
                        }
                        break world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(Trap::Killed));
                    };
                    **lg = Some(g);
                }
                let _ = world.draw_fuel(fuel);
            }
            CarrierPause::BlockOn {
                key,
                slot,
                deadline,
                timeout_ns,
                kind,
            } => {
                // Refund unburned Carrier fuel and release D66 lane while blocked so sibling
                // Carriers aren't starved (INVARIANTS #3 D66).
                world.refund_fuel(fuel);
                if let Some(ref mut lg) = lane_guard {
                    let _ = lg.take();
                }
                let timed_dl =
                    deadline.or_else(|| timeout_ns.map(|ns| world.runtime.deadline_after(ns)));
                let reason = if matches!(kind, ParkKind::ServeWait) {
                    loop {
                        if let Some(r) = slot.poll() {
                            break r;
                        }
                        if task.has_ready_parked_serve(&world.runtime) {
                            let _ = world.waits.cancel(key, task.ctx, WakeReason::Ready);
                            break WakeReason::Ready;
                        }
                        let epoch = world.runtime.doorbell_epoch();
                        if let Some(r) = slot.poll() {
                            break r;
                        }
                        if task.has_ready_parked_serve(&world.runtime) {
                            let _ = world.waits.cancel(key, task.ctx, WakeReason::Ready);
                            break WakeReason::Ready;
                        }
                        let rem = deadline.map(|dl| world.runtime.deadline_remaining(dl));
                        match rem {
                            Some(d) if d.is_zero() => {
                                let _ = world.waits.cancel(key, task.ctx, WakeReason::Timeout);
                                break WakeReason::Timeout;
                            }
                            Some(d) => {
                                world.runtime.wait_doorbell_timeout(epoch, d);
                            }
                            None => {
                                if let Err(t) =
                                    world.runtime.wait_doorbell_untimed_checked(epoch, || {
                                        world.can_detect_parallel_deadlock()
                                    })
                                {
                                    let _ = world.waits.cancel(key, task.ctx, WakeReason::Revoked);
                                    return ContextExit::Trapped(t);
                                }
                            }
                        }
                    }
                } else {
                    match timed_dl {
                        Some(dl) => match world.runtime.wait_slot_deadline(&slot, dl) {
                            Some(r) => r,
                            None => {
                                if world.waits.cancel(key, task.ctx, WakeReason::Timeout) {
                                    WakeReason::Timeout
                                } else {
                                    slot.poll().unwrap_or(WakeReason::Timeout)
                                }
                            }
                        },
                        None => match world.wait_slot_untimed(&slot) {
                            Ok(r) => r,
                            Err(t) => return ContextExit::Trapped(t),
                        },
                    }
                };
                if let Some(tok) = task.handoff_wait.take() {
                    tok.leave(&mut task.tls);
                }
                if matches!(reason, WakeReason::Freeze) && world.trigger_frame_freeze() {
                    if matches!(kind, ParkKind::CapCall) {
                        if let Some((rw, rslot)) = world.in_flight_external_call(task.ctx) {
                            if world.drain_external_reply(task.ctx, rw, &rslot) {
                                if let Some(ref mut lg) = lane_guard {
                                    if let Some(g) = LaneGuard::acquire_blocking(
                                        &world.budgets,
                                        world.domain.budget,
                                        || world.domain.terminal_exit().is_some(),
                                    ) {
                                        **lg = Some(g);
                                    }
                                }
                                let _ = world.draw_fuel(fuel);
                                task.exec.rewind_for_reexec();
                                continue;
                            }
                        }
                    }
                    match kind {
                        ParkKind::Futex => {
                            if world.should_spurious_wake_futex_on_freeze(key) {
                                task.exec.deliver_i32(WAIT_OK);
                            } else {
                                task.exec.rewind_for_reexec();
                            }
                        }
                        ParkKind::CapFutex { .. } => {
                            task.exec.deliver_results(&[i64::from(WAIT_OK)]);
                        }
                        ParkKind::CapCall => {
                            task.exec.rewind_for_reexec();
                        }
                        ParkKind::Reexec | ParkKind::ServeWait | ParkKind::PageFault { .. } => {}
                    }
                    world.record_frozen_carrier_task(task);
                    let nres = world.active_result_types().len();
                    break ContextExit::Returned(vec![0; nres]);
                }
                if matches!(reason, WakeReason::Paused) {
                    if matches!(kind, ParkKind::CapCall) {
                        task.exec.rewind_for_reexec();
                    } else if matches!(kind, ParkKind::CapFutex { .. }) {
                        // Never rewind fused notify+wait across pause — deliver spurious WAIT_OK.
                        task.exec.deliver_results(&[i64::from(WAIT_OK)]);
                    }
                    let paused_futex_key = matches!(kind, ParkKind::Futex).then_some(key);
                    if !world.domain.wait_while_paused() {
                        let fallback = if world.domain.poll_flags().contains(PollFlags::KILL) {
                            Trap::Killed
                        } else {
                            Trap::OutOfFuel
                        };
                        break world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(fallback));
                    }
                    if world.domain.poll_flags().contains(PollFlags::FREEZE)
                        && world.trigger_frame_freeze()
                    {
                        if let Some(fkey) = paused_futex_key {
                            if world.should_spurious_wake_futex_on_freeze(fkey) {
                                task.exec.deliver_i32(WAIT_OK);
                            } else {
                                task.exec.rewind_for_reexec();
                            }
                        }
                        world.record_frozen_carrier_task(task);
                        let nres = world.active_result_types().len();
                        break ContextExit::Returned(vec![0; nres]);
                    }
                    if let Some(ref mut lg) = lane_guard {
                        let Some(g) = LaneGuard::acquire_blocking(
                            &world.budgets,
                            world.domain.budget,
                            || world.domain.terminal_exit().is_some() || world.is_frame_freezing(),
                        ) else {
                            if world.is_frame_freezing() {
                                if let Some(fkey) = paused_futex_key {
                                    if world.should_spurious_wake_futex_on_freeze(fkey) {
                                        task.exec.deliver_i32(WAIT_OK);
                                    } else {
                                        task.exec.rewind_for_reexec();
                                    }
                                }
                                world.record_frozen_carrier_task(task);
                                let nres = world.active_result_types().len();
                                break ContextExit::Returned(vec![0; nres]);
                            }
                            break world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(Trap::Killed));
                        };
                        **lg = Some(g);
                    }
                    if paused_futex_key.is_some() {
                        task.exec.rewind_for_reexec();
                    }
                    let _ = world.draw_fuel(fuel);
                    continue;
                }
                if let Some(ref mut lg) = lane_guard {
                    let Some(g) =
                        LaneGuard::acquire_blocking(&world.budgets, world.domain.budget, || {
                            world.domain.terminal_exit().is_some() || world.is_frame_freezing()
                        })
                    else {
                        if world.is_frame_freezing() {
                            match kind {
                                ParkKind::Futex => {
                                    if world.should_spurious_wake_futex_on_freeze(key) {
                                        task.exec.deliver_i32(WAIT_OK);
                                    } else {
                                        task.exec.rewind_for_reexec();
                                    }
                                }
                                ParkKind::CapFutex { .. } => {
                                    task.exec.deliver_results(&[i64::from(WAIT_OK)]);
                                }
                                ParkKind::CapCall => {
                                    task.exec.rewind_for_reexec();
                                }
                                ParkKind::Reexec
                                | ParkKind::ServeWait
                                | ParkKind::PageFault { .. } => {}
                            }
                            world.record_frozen_carrier_task(task);
                            let nres = world.active_result_types().len();
                            break ContextExit::Returned(vec![0; nres]);
                        }
                        break world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(Trap::Killed));
                    };
                    **lg = Some(g);
                }
                let _ = world.draw_fuel(fuel);
                if matches!(reason, WakeReason::Freeze) {
                    if world.trigger_frame_freeze() {
                        match kind {
                            ParkKind::Futex => {
                                if world.should_spurious_wake_futex_on_freeze(key) {
                                    task.exec.deliver_i32(WAIT_OK);
                                } else {
                                    task.exec.rewind_for_reexec();
                                }
                            }
                            ParkKind::CapCall => {
                                task.exec.rewind_for_reexec();
                            }
                            ParkKind::CapFutex { .. } => {
                                task.exec.deliver_results(&[i64::from(WAIT_OK)]);
                            }
                            ParkKind::Reexec | ParkKind::ServeWait | ParkKind::PageFault { .. } => {
                            }
                        }
                        world.record_frozen_carrier_task(task);
                        let nres = world.active_result_types().len();
                        break ContextExit::Returned(vec![0; nres]);
                    }
                    break ContextExit::Trapped(Trap::OutOfFuel);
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
                    ParkKind::CapFutex { .. } => match wake_to_futex_status(reason) {
                        Ok(st) => task.exec.deliver_results(&[i64::from(st)]),
                        Err(t) => {
                            let exit = world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(t));
                            break exit;
                        }
                    },
                    ParkKind::Reexec | ParkKind::ServeWait => {
                        let pf = world.domain.poll_flags();
                        if matches!(reason, WakeReason::Revoked)
                            && (pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL))
                        {
                            let fallback = if pf.contains(PollFlags::KILL) {
                                Trap::Killed
                            } else {
                                Trap::OutOfFuel
                            };
                            let exit = world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(fallback));
                            break exit;
                        }
                    }
                    ParkKind::CapCall => match reason {
                        WakeReason::Freeze => unreachable!("handled above"),
                        WakeReason::Interrupted => {
                            if let Some(pause) = handle_cap_interrupted(world, task) {
                                match pause {
                                    CarrierPause::Finished(exit) => break exit,
                                    CarrierPause::Paused => {
                                        world.refund_fuel(fuel);
                                        if !world.domain.wait_while_paused() {
                                            let fallback = if world
                                                .domain
                                                .poll_flags()
                                                .contains(PollFlags::KILL)
                                            {
                                                Trap::Killed
                                            } else {
                                                Trap::OutOfFuel
                                            };
                                            break world
                                                .domain
                                                .terminal_exit()
                                                .unwrap_or(ContextExit::Trapped(fallback));
                                        }
                                        let _ = world.draw_fuel(fuel);
                                    }
                                    CarrierPause::Frozen => {
                                        world.record_frozen_carrier_task(task);
                                        break ContextExit::Returned(Vec::new());
                                    }
                                    CarrierPause::Yielded
                                    | CarrierPause::BlockOn { .. }
                                    | CarrierPause::SpawnCoop { .. }
                                    | CarrierPause::TierUp { .. }
                                    | CarrierPause::JitInvoke { .. }
                                    | CarrierPause::ExecCommitted { .. } => {}
                                }
                            }
                        }
                        WakeReason::Revoked => {
                            let pf = world.domain.poll_flags();
                            if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                                let fallback = if pf.contains(PollFlags::KILL) {
                                    Trap::Killed
                                } else {
                                    Trap::OutOfFuel
                                };
                                break world
                                    .domain
                                    .terminal_exit()
                                    .unwrap_or(ContextExit::Trapped(fallback));
                            }
                            task.exec.rewind_for_reexec();
                        }
                        WakeReason::Timeout
                            if key == WaitKey::Object(world.serve.inbox_waitable()) =>
                        {
                            task.exec.deliver_results(&[0]);
                        }
                        WakeReason::Ready
                        | WakeReason::NotEqual
                        | WakeReason::Timeout
                        | WakeReason::Paused => {
                            task.exec.rewind_for_reexec();
                        }
                    },
                    ParkKind::PageFault { reply, addr } => {
                        let pf = world.domain.poll_flags();
                        if matches!(reason, WakeReason::Revoked)
                            && (pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL))
                        {
                            let fallback = if pf.contains(PollFlags::KILL) {
                                Trap::Killed
                            } else {
                                Trap::OutOfFuel
                            };
                            break world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(fallback));
                        }
                        if !matches!(reply.take(), Some(temen_kernel::SvcReply::Ok(_))) {
                            world.record_fault_addr(addr);
                            let exit = ContextExit::Trapped(Trap::MemoryFault);
                            world.ctl.end(exit.clone());
                            break exit;
                        }
                    }
                }
            }
            CarrierPause::TierUp {
                module,
                func,
                argv,
                mapped: _,
                memory: _,
            } => {
                let Some(tier) = world.runtime.parallel_tier() else {
                    break ContextExit::Trapped(Trap::Malformed);
                };
                let paged = task.exec.tierup_page_checked();
                let start_epoch = world.image_epoch();
                let mut lent_tierup = task.exec.take_tierup();
                let mut call = crate::parallel::EmittedCall::new(
                    crate::parallel::EmittedTarget::Region { module, func },
                    &argv,
                    world,
                    carrier_id,
                    task.ctx,
                    task.kind,
                    task.thread_slot.map(u32::from),
                    task.foreign_ctx_slot,
                    task.tls,
                    fuel,
                    paged,
                    false,
                    spill,
                    BounceServeState {
                        parked_serves: &mut task.parked_serves,
                        serve_wait_deadline: &mut task.serve_wait_deadline,
                        handoff_wait: &mut task.handoff_wait,
                        tierup: &mut lent_tierup,
                    },
                );
                let res = (tier.run)(&mut call);
                task.tls = call.tls;
                let fault = call.fault;
                let work = call.work;
                let results = std::mem::take(&mut call.results);
                drop(call);
                task.exec.restore_tierup(lent_tierup);
                if let Some(addr) = fault {
                    world.record_fault_addr(addr);
                }
                match res {
                    Ok(()) => {
                        if world.image_epoch() != start_epoch {
                            let exit = world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Exited(0));
                            world.ctl.end(exit.clone());
                            break exit;
                        }
                        task.exec.deliver_results(&results);
                        task.exec.emitted_returned(module, func, work);
                    }
                    Err(Trap::Exit(code)) => {
                        let exit = ContextExit::Exited(code);
                        world.ctl.end(exit.clone());
                        break exit;
                    }
                    Err(t) => {
                        let exit = world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(t));
                        world.ctl.end(exit.clone());
                        break exit;
                    }
                }
            }
            CarrierPause::JitInvoke {
                unit_id,
                wasm,
                argv,
                params,
                results,
                mapped: _,
                memory: _,
            } => {
                let Some(tier) = world.runtime.parallel_tier() else {
                    break ContextExit::Trapped(Trap::Malformed);
                };
                let paged = task.exec.tierup_page_checked();
                let mut lent_tierup = task.exec.take_tierup();
                let mut call = crate::parallel::EmittedCall::new(
                    crate::parallel::EmittedTarget::Unit {
                        code: unit_id as i32,
                        wasm: &wasm,
                        params: &params,
                        results: &results,
                    },
                    &argv,
                    world,
                    carrier_id,
                    task.ctx,
                    task.kind,
                    task.thread_slot.map(u32::from),
                    task.foreign_ctx_slot,
                    task.tls,
                    fuel,
                    paged,
                    false,
                    spill,
                    BounceServeState {
                        parked_serves: &mut task.parked_serves,
                        serve_wait_deadline: &mut task.serve_wait_deadline,
                        handoff_wait: &mut task.handoff_wait,
                        tierup: &mut lent_tierup,
                    },
                );
                let res = (tier.run)(&mut call);
                task.tls = call.tls;
                let fault = call.fault;
                let results = std::mem::take(&mut call.results);
                drop(call);
                task.exec.restore_tierup(lent_tierup);
                if let Some(addr) = fault {
                    world.record_fault_addr(addr);
                }
                match res {
                    Ok(()) => {
                        task.exec.deliver_results(&results);
                    }
                    Err(Trap::Exit(code)) => {
                        let exit = ContextExit::Exited(code);
                        world.ctl.end(exit.clone());
                        break exit;
                    }
                    Err(t) => {
                        let exit = world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(t));
                        world.ctl.end(exit.clone());
                        break exit;
                    }
                }
            }
            CarrierPause::ExecCommitted {
                entry_func,
                entry_args,
            } => {
                pending_leaf = attach_parallel_tierup(
                    world,
                    &mut task.exec,
                    Some((entry_func, entry_args)),
                    false,
                    false,
                );
            }
            CarrierPause::SpawnCoop { .. } => {
                unreachable!("parallel carrier never surfaces SpawnCoop")
            }
        }
    }
}

struct PendingLeaf {
    module: u32,
    entry_func: u32,
    entry_args: Vec<i64>,
    paged: bool,
    parks: bool,
    is_leaf: bool,
    /// `#2280`: `true` when this leaf was preempted at a JSPI fuel checkpoint and should re-enter
    /// via `PumpStep::Resume` rather than a fresh `PumpStep::TierUp`.
    resume: bool,
    /// `#3534`: when `resume` is `true` for a frame-level tier-up (`TierUpDst::Frame`), the
    /// function index to resume into (`None` for `TierUpDst::Entry`).
    resume_frame: Option<u32>,
}

enum TierUpDst {
    Frame { module: u32, func: u32, parks: bool },
    Entry { module: u32, parks: bool },
}

struct SuspendedLeaf {
    leaf_entry: CoopEntry,
    dst: TierUpDst,
}

pub(crate) struct CoopEntry {
    pub(crate) world: Arc<DomainWorld>,
    pub(crate) task: CarrierTask,
    pub(crate) fuel: FuelCell,
    pending_leaf: Option<PendingLeaf>,
    bounce_resume: Option<Box<SuspendedLeaf>>,
}

impl CoopEntry {
    pub(crate) fn new(world: Arc<DomainWorld>, task: CarrierTask, fuel: FuelCell) -> Self {
        Self {
            world,
            task,
            fuel,
            pending_leaf: None,
            bounce_resume: None,
        }
    }

    pub(crate) fn clone_for_checkpoint(&self) -> Self {
        Self {
            world: Arc::clone(&self.world),
            task: self.task.clone_for_checkpoint(),
            fuel: self.fuel,
            pending_leaf: None,
            bounce_resume: None,
        }
    }
}

pub(crate) struct ParkedCoop {
    pub(crate) entry: CoopEntry,
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    pub(crate) key: WaitKey,
    pub(crate) slot: Arc<WaitSlot>,
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    pub(crate) deadline: Option<Deadline>,
    /// Virtual remaining timeout in nanoseconds for clockless/embedder-pumped `CoopPump` (`#3338`).
    pub(crate) deadline_ns: Option<u64>,
    pub(crate) kind: ParkKind,
}

/// Zero-cost observer for [`drain_coop_queues`] (`#3320`, `#3338`, `INVARIANTS.md` #15).
pub(crate) trait CoopQueueObserver {
    /// When `true`, also scan `runnable` for newly paused tasks (`DomainControl::set_paused(true)`,
    /// `#2615`) so interactive debugger pauses take effect before picking the next turn.
    const CHECK_RUNNABLE_PAUSED: bool = false;
    /// When `true`, poll wall-clock `Deadline`s during drain (`false` in `CoopPump`, which uses
    /// virtual deadlines advanced by `CoopPump::pass_time`).
    const POLL_DEADLINES: bool = true;

    #[inline(always)]
    fn on_domain_spawned(&mut self, _world: &Arc<DomainWorld>) {}

    /// Hook called on each newly spawned `CoopEntry` popped from `coop_inbox` before pushing it
    /// to `runnable` (used by `CoopPump` to attach browser wasm-JIT tier-up config).
    #[inline(always)]
    fn on_spawn_entry(
        &mut self,
        _entry: &mut CoopEntry,
        _entry_fn: Option<(u32, Vec<i64>)>,
        _is_child_spawn: bool,
    ) {
    }

    #[inline(always)]
    fn on_wake_timeout(&mut self, _dom: temen_kernel::DomainId, _ctx: ContextId) {}

    #[inline(always)]
    fn on_unparked(
        &mut self,
        _dom: temen_kernel::DomainId,
        _ctx: ContextId,
        _kind: &ParkKind,
        _reason: WakeReason,
    ) {
    }

    /// Handle a parked task that terminated during queue drain. Returns `true` to break out of
    /// the drain loop early (e.g., root finished or `CoopPump` surfaced a `PumpStep`).
    #[inline(always)]
    fn on_entry_finished(
        &mut self,
        mut entry: CoopEntry,
        exit: ContextExit,
        root_id: temen_kernel::DomainId,
    ) -> bool {
        let is_root = entry.world.domain.id == root_id && entry.task.kind == ContextKind::Root;
        entry.world.refund_fuel(&mut entry.fuel);
        if let Some(slot) = entry.task.thread_slot {
            entry.world.finish_thread(entry.task.ctx, slot, exit);
            false
        } else if is_root {
            entry.world.finish_domain(exit);
            true
        } else {
            entry.world.complete_child_root(exit);
            false
        }
    }
}

struct NoopQueueObserver;
impl CoopQueueObserver for NoopQueueObserver {}

/// Drain newly spawned cooperative tasks, re-admit unpaused tasks, and poll parked `WaitSlot`s /
/// deadlines into `runnable` / `paused`. Shared by [`drive_cooperative_ex`], [`CoopPump`], and
/// [`crate::debug::RuntimeDebugSession`] (`#3320`, `#3338`, `INVARIANTS.md` #15).
pub(crate) fn drain_coop_queues<O: CoopQueueObserver>(
    runtime: &Runtime,
    root_id: temen_kernel::DomainId,
    runnable: &mut VecDeque<CoopEntry>,
    paused: &mut Vec<CoopEntry>,
    parked: &mut Vec<ParkedCoop>,
    obs: &mut O,
) {
    // 0. Drain any newly spawned child/forked/pspawned domains in Cooperative mode.
    let spawns: Vec<_> = {
        let mut inbox = runtime.coop_inbox.lock().unwrap_or_else(|e| e.into_inner());
        inbox.drain(..).collect()
    };
    for spawn in spawns {
        obs.on_domain_spawned(&spawn.world);
        let fuel = spawn.world.make_fuel_cell();
        let task = if let Some((ctx, slot)) = spawn.thread_info {
            CarrierTask::new_thread(ctx, slot, spawn.exec, spawn.tls)
        } else {
            CarrierTask::new_root_with_tls(&spawn.world, spawn.exec, spawn.tls)
        };
        let mut entry = CoopEntry::new(spawn.world, task, fuel);
        obs.on_spawn_entry(&mut entry, spawn.entry, spawn.is_child_spawn);
        runnable.push_back(entry);
    }

    // 0b. Re-admit any paused tasks whose domain resumed (`SIGCONT`), froze, or terminated.
    let mut pi = 0;
    while pi < paused.len() {
        let dom = &paused[pi].world.domain;
        let pf = dom.poll_flags();
        if !dom.is_paused()
            || pf.contains(PollFlags::FREEZE)
            || pf.contains(PollFlags::ENDED)
            || pf.contains(PollFlags::KILL)
        {
            let entry = paused.remove(pi);
            runnable.push_back(entry);
        } else {
            pi += 1;
        }
    }

    // 0c. (Debugger) Move any newly paused tasks out of `runnable` (`#2615`).
    if O::CHECK_RUNNABLE_PAUSED {
        let mut ri = 0;
        while ri < runnable.len() {
            let dom = &runnable[ri].world.domain;
            let pf = dom.poll_flags();
            if dom.is_paused() && !pf.contains(PollFlags::ENDED) && !pf.contains(PollFlags::KILL) {
                let entry = runnable.remove(ri).unwrap();
                paused.push(entry);
            } else {
                ri += 1;
            }
        }
    }

    // 1. Poll any parked cooperative tasks whose WaitSlot became ready or deadline elapsed.
    let mut i = 0;
    while i < parked.len() {
        #[allow(unused_mut)]
        let mut ready_reason = parked[i].slot.poll();
        if ready_reason.is_none()
            && matches!(parked[i].kind, ParkKind::ServeWait)
            && parked[i].entry.task.has_ready_parked_serve(runtime)
        {
            let p = &parked[i];
            let _ = runtime
                .waits
                .cancel(p.key, p.entry.task.ctx, WakeReason::Ready);
            ready_reason = Some(WakeReason::Ready);
        }
        if O::POLL_DEADLINES && ready_reason.is_none() {
            if let Some(dl) = parked[i].deadline {
                if runtime.deadline_expired(dl) {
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
            let p_dom = p.entry.world.domain.id;
            let p_ctx = p.entry.task.ctx;
            if matches!(reason, WakeReason::Timeout) {
                obs.on_wake_timeout(p_dom, p_ctx);
            }
            obs.on_unparked(p_dom, p_ctx, &p.kind, reason);
            if matches!(reason, WakeReason::Paused) {
                if matches!(p.kind, ParkKind::Futex) {
                    p.entry.task.paused_futex_key = Some(p.key);
                } else if matches!(p.kind, ParkKind::CapCall) {
                    p.entry.task.exec.rewind_for_reexec();
                } else if matches!(p.kind, ParkKind::CapFutex { .. }) {
                    p.entry.task.exec.deliver_results(&[i64::from(WAIT_OK)]);
                }
                paused.push(p.entry);
                continue;
            }
            match p.kind {
                ParkKind::Futex => match reason {
                    WakeReason::Freeze => {
                        if p.entry.world.trigger_frame_freeze() {
                            if p.entry.world.should_spurious_wake_futex_on_freeze(p.key) {
                                p.entry.task.exec.deliver_i32(WAIT_OK);
                            } else {
                                p.entry.task.exec.rewind_for_reexec();
                            }
                            runnable.push_back(p.entry);
                        } else if obs.on_entry_finished(
                            p.entry,
                            ContextExit::Trapped(Trap::OutOfFuel),
                            root_id,
                        ) {
                            break;
                        }
                    }
                    _ => match wake_to_futex_status(reason) {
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
                            if obs.on_entry_finished(p.entry, exit, root_id) {
                                break;
                            }
                        }
                    },
                },
                ParkKind::CapFutex { .. } => match reason {
                    WakeReason::Freeze => {
                        if p.entry.world.trigger_frame_freeze() {
                            p.entry.task.exec.rewind_for_reexec();
                            runnable.push_back(p.entry);
                        } else if obs.on_entry_finished(
                            p.entry,
                            ContextExit::Trapped(Trap::OutOfFuel),
                            root_id,
                        ) {
                            break;
                        }
                    }
                    _ => match wake_to_futex_status(reason) {
                        Ok(st) => {
                            p.entry.task.exec.deliver_results(&[i64::from(st)]);
                            runnable.push_back(p.entry);
                        }
                        Err(t) => {
                            let exit = p
                                .entry
                                .world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(t));
                            if obs.on_entry_finished(p.entry, exit, root_id) {
                                break;
                            }
                        }
                    },
                },
                ParkKind::Reexec | ParkKind::ServeWait => {
                    if matches!(reason, WakeReason::Freeze) {
                        let _ = p.entry.world.trigger_frame_freeze();
                    }
                    let pf = p.entry.world.domain.poll_flags();
                    if matches!(reason, WakeReason::Revoked)
                        && (pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL))
                    {
                        let fallback = if pf.contains(PollFlags::KILL) {
                            Trap::Killed
                        } else {
                            Trap::OutOfFuel
                        };
                        let exit = p
                            .entry
                            .world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(fallback));
                        if obs.on_entry_finished(p.entry, exit, root_id) {
                            break;
                        }
                    } else {
                        runnable.push_back(p.entry);
                    }
                }
                ParkKind::CapCall => match reason {
                    WakeReason::Freeze => {
                        if p.entry.world.trigger_frame_freeze() {
                            p.entry.task.exec.rewind_for_reexec();
                            runnable.push_back(p.entry);
                        } else if obs.on_entry_finished(
                            p.entry,
                            ContextExit::Trapped(Trap::OutOfFuel),
                            root_id,
                        ) {
                            break;
                        }
                    }
                    WakeReason::Interrupted => {
                        match handle_cap_interrupted(&p.entry.world, &mut p.entry.task) {
                            None => runnable.push_back(p.entry),
                            Some(CarrierPause::Paused) => paused.push(p.entry),
                            Some(CarrierPause::Finished(exit)) => {
                                if obs.on_entry_finished(p.entry, exit, root_id) {
                                    break;
                                }
                            }
                            Some(_) => runnable.push_back(p.entry),
                        }
                    }
                    WakeReason::Revoked => {
                        let pf = p.entry.world.domain.poll_flags();
                        if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                            let fallback = if pf.contains(PollFlags::KILL) {
                                Trap::Killed
                            } else {
                                Trap::OutOfFuel
                            };
                            let exit = p
                                .entry
                                .world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(fallback));
                            if obs.on_entry_finished(p.entry, exit, root_id) {
                                break;
                            }
                        } else {
                            p.entry.task.exec.rewind_for_reexec();
                            runnable.push_back(p.entry);
                        }
                    }
                    WakeReason::Timeout
                        if p.key == WaitKey::Object(p.entry.world.serve.inbox_waitable()) =>
                    {
                        p.entry.task.exec.deliver_results(&[0]);
                        runnable.push_back(p.entry);
                    }
                    WakeReason::Ready
                    | WakeReason::NotEqual
                    | WakeReason::Timeout
                    | WakeReason::Paused => {
                        p.entry.task.exec.rewind_for_reexec();
                        runnable.push_back(p.entry);
                    }
                },
                ParkKind::PageFault { reply, addr } => {
                    let pf = p.entry.world.domain.poll_flags();
                    if matches!(reason, WakeReason::Revoked)
                        && (pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL))
                    {
                        let fallback = if pf.contains(PollFlags::KILL) {
                            Trap::Killed
                        } else {
                            Trap::OutOfFuel
                        };
                        let exit = p
                            .entry
                            .world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(fallback));
                        if obs.on_entry_finished(p.entry, exit, root_id) {
                            break;
                        }
                    } else if matches!(reply.take(), Some(temen_kernel::SvcReply::Ok(_))) {
                        runnable.push_back(p.entry);
                    } else {
                        p.entry.world.record_fault_addr(addr);
                        if obs.on_entry_finished(
                            p.entry,
                            ContextExit::Trapped(Trap::MemoryFault),
                            root_id,
                        ) {
                            break;
                        }
                    }
                }
            }
        } else {
            i += 1;
        }
    }
}

/// Quiesce a set of cooperative [`CoopEntry`] tasks for a `FrameSnap` freeze (`#3318`), capture
/// every domain's live IR frames + fibers + memory + handles into `root_world`'s snapshot slot,
/// and return the root freeze exit.
fn quiesce_coop_entries_and_capture(
    root_world: &Arc<DomainWorld>,
    mut entries: Vec<CoopEntry>,
) -> ContextExit {
    root_world.propagate_freeze_to_children();
    {
        let mut inbox = root_world
            .runtime
            .coop_inbox
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while let Some(spawn) = inbox.pop_front() {
            let fuel = spawn.world.make_fuel_cell();
            let task = if let Some((ctx, slot)) = spawn.thread_info {
                CarrierTask::new_thread(ctx, slot, spawn.exec, spawn.tls)
            } else {
                CarrierTask::new_root_with_tls(&spawn.world, spawn.exec, spawn.tls)
            };
            entries.push(CoopEntry::new(spawn.world, task, fuel));
        }
    }
    for mut entry in entries {
        if let Some(key) = entry.task.paused_futex_key.take() {
            if entry.world.should_spurious_wake_futex_on_freeze(key) {
                entry.task.exec.deliver_i32(WAIT_OK);
            } else {
                entry.task.exec.rewind_for_reexec();
            }
        }
        if let Some((rw, rslot)) = entry.world.in_flight_external_call(entry.task.ctx) {
            if entry.world.drain_external_reply(entry.task.ctx, rw, &rslot) {
                let _ = step_carrier_once(
                    &entry.world,
                    CarrierId(0),
                    &mut entry.task,
                    &mut entry.fuel,
                    false,
                    false,
                    None,
                );
            }
        }
        entry.world.refund_fuel(&mut entry.fuel);
        entry.world.record_frozen_carrier_task(&mut entry.task);
    }
    let _ = root_world.capture_and_store_snapshot(0);
    ContextExit::Returned(Vec::new())
}

/// Non-destructively snapshot `entry`'s live Bytecode call stack (including any nested active
/// `fiber_stack`) into `extra` for canonical `v61` `FrameSnap` encoding. Shared by
/// [`CoopPump::capture_artifact`] and [`crate::debug::RuntimeDebugSession::freeze_artifact`]
/// (`INVARIANTS.md` #15).
pub(crate) fn capture_coop_entry_frames(
    entry: &CoopEntry,
    rewind: bool,
    extra: &mut HashMap<temen_kernel::DomainId, ExtraDomainFrames>,
) {
    use temen_snapshot::runtime::ContextFramesKind;
    let img = entry.world.image();
    #[allow(irrefutable_let_patterns)]
    let Engine::Bytecode(ref code) = img.engine
    else {
        return;
    };
    let mut exec = entry.task.exec.clone();
    if rewind || entry.task.paused_futex_key.is_some() {
        exec.rewind_for_reexec();
    }
    let mut fstack = entry.task.fiber_stack.clone();
    while let Some(active) = fstack.pop() {
        let fiber_exec = std::mem::replace(&mut exec, active.resumer_exec);
        let (fslot, _) = temen_kernel::unpack_fiber_handle(active.handle);
        if let Ok(cf) = fiber_exec.capture_frames(code, ContextFramesKind::Fiber(fslot)) {
            extra
                .entry(entry.world.domain.id)
                .or_default()
                .frames
                .push(cf);
        }
        exec.rewind_for_reexec();
    }
    if !exec.has_frames() {
        return;
    }
    let ed = extra.entry(entry.world.domain.id).or_default();
    if let Some(slot) = entry.task.thread_slot {
        let handle = entry
            .world
            .threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .handle_of_slot(slot);
        if let Some(h) = handle {
            ed.thread_tls.insert(h, entry.task.tls);
            if let Ok(cf) = exec.capture_frames(code, ContextFramesKind::Thread(h as u32)) {
                ed.frames.push(cf);
            }
        }
    } else {
        ed.root_tls = Some(entry.task.tls);
        if let Ok(cf) = exec.capture_frames(code, ContextFramesKind::Root) {
            ed.frames.push(cf);
        }
    }
}

/// Multi-domain cooperative single-Carrier round-robin driver (native + wasm32/wasm64 clean, with
/// `#2967` last-sleeper deadlock settle, Stage 2b child-domain + live-serve scheduling,
/// Stage 2c wakeable pause queue + `external_wake` doorbell, and Stage 2d durable freeze/thaw).
fn drive_cooperative(
    root_world: &Arc<DomainWorld>,
    root_task: CarrierTask,
    extra_tasks: Vec<(Arc<DomainWorld>, CarrierTask)>,
) -> ContextExit {
    drive_cooperative_ex(root_world, root_task, extra_tasks, true)
}

fn drive_cooperative_ex(
    root_world: &Arc<DomainWorld>,
    root_task: CarrierTask,
    extra_tasks: Vec<(Arc<DomainWorld>, CarrierTask)>,
    finish_on_return: bool,
) -> ContextExit {
    let root_id = root_world.domain.id;
    let runtime = Arc::clone(&root_world.runtime);
    let mut runnable: VecDeque<CoopEntry> = VecDeque::new();
    let mut parked: Vec<ParkedCoop> = Vec::new();
    let mut paused: Vec<CoopEntry> = Vec::new();
    runnable.push_back(CoopEntry::new(
        Arc::clone(root_world),
        root_task,
        root_world.make_fuel_cell(),
    ));
    for (w, t) in extra_tasks {
        let fuel = w.make_fuel_cell();
        runnable.push_back(CoopEntry::new(w, t, fuel));
    }

    let carrier_id = CarrierId(0);
    let mut noop_q = NoopQueueObserver;

    let root_exit = loop {
        drain_coop_queues(
            &runtime,
            root_id,
            &mut runnable,
            &mut paused,
            &mut parked,
            &mut noop_q,
        );

        if let Some(exit) = root_world.domain.terminal_exit() {
            break exit;
        }

        if root_world.is_frame_freezing() {
            let mut entries: Vec<CoopEntry> = Vec::new();
            entries.extend(runnable.drain(..));
            for mut p in parked.drain(..) {
                if matches!(p.kind, ParkKind::Futex | ParkKind::CapCall) {
                    p.entry.task.exec.rewind_for_reexec();
                }
                entries.push(p.entry);
            }
            entries.append(&mut paused);
            let exit = quiesce_coop_entries_and_capture(root_world, entries);
            if finish_on_return || exit.is_domain_terminal() {
                root_world.finish_domain(exit.clone());
            }
            break exit;
        }

        // 2. If no task is runnable, wait on external doorbell / earliest deadline, or settle
        //    deadlock (#2967).
        let Some(mut entry) = runnable.pop_front() else {
            if parked.is_empty() && paused.is_empty() {
                break ContextExit::Trapped(Trap::ThreadFault);
            }
            let epoch = runtime.doorbell_epoch();
            // Dekker re-check after snapshotting `epoch` so an external wake cannot be missed.
            let has_inbox = !runtime
                .coop_inbox
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty();
            let any_unpaused = paused.iter().any(|e| {
                let pf = e.world.domain.poll_flags();
                !e.world.domain.is_paused()
                    || pf.contains(PollFlags::FREEZE)
                    || pf.contains(PollFlags::ENDED)
                    || pf.contains(PollFlags::KILL)
            });
            let any_ready = parked.iter().any(|p| {
                p.slot.poll().is_some()
                    || (matches!(p.kind, ParkKind::ServeWait)
                        && p.entry.task.has_ready_parked_serve(&runtime))
            });
            if has_inbox || any_unpaused || any_ready || root_world.domain.terminal_exit().is_some()
            {
                continue;
            }
            if let Some(vc) = runtime.virtual_clock() {
                let mut earliest: Option<u64> = None;
                for p in &parked {
                    if let Some(Deadline::ClockNs(abs)) = p.deadline {
                        earliest = Some(earliest.map_or(abs, |cur| cur.min(abs)));
                    }
                    if let Some(Deadline::ClockNs(abs)) = p.entry.world.earliest_fiber_deadline() {
                        earliest = Some(earliest.map_or(abs, |cur| cur.min(abs)));
                    }
                }
                if let Some(Deadline::ClockNs(abs)) = root_world.earliest_fiber_deadline() {
                    earliest = Some(earliest.map_or(abs, |cur| cur.min(abs)));
                }
                if let Some(abs) = earliest {
                    if vc.auto_advance() {
                        vc.advance_to(abs);
                        root_world.expire_fiber_if_timed_out(0);
                        for p in &parked {
                            p.entry.world.expire_fiber_if_timed_out(0);
                        }
                        continue;
                    }
                    #[cfg(not(target_family = "wasm"))]
                    {
                        vc.wait_until_or_poll(abs, std::time::Duration::from_millis(1));
                        continue;
                    }
                }
            }
            if runtime.has_blocking_wall_clock() {
                let mut earliest: Option<Deadline> = None;
                let mut consider = |dl: Deadline| {
                    earliest = Some(match earliest {
                        None => dl,
                        Some(cur) => cur.min(dl),
                    });
                };
                for p in &parked {
                    if let Some(dl) = p.deadline {
                        consider(dl);
                    }
                    if let Some(dl) = p.entry.world.earliest_fiber_deadline() {
                        consider(dl);
                    }
                }
                if let Some(dl) = root_world.earliest_fiber_deadline() {
                    consider(dl);
                }
                if let Some(dl) = earliest {
                    let rem = runtime.deadline_remaining(dl);
                    if !rem.is_zero() {
                        runtime.wait_doorbell_timeout(epoch, rem);
                    }
                    root_world.expire_fiber_if_timed_out(0);
                    for p in &parked {
                        p.entry.world.expire_fiber_if_timed_out(0);
                    }
                    continue;
                }
            }
            if runtime.is_external_wake() || runtime.has_in_flight_offloads() {
                runtime.wait_doorbell(epoch);
                continue;
            }
            // #3259: an offload that completed between `any_ready` above and
            // `has_in_flight_offloads()` already notified `WaitIndex` (waking `p.slot` and
            // advancing `doorbell_epoch`) before releasing its in-flight mark; re-check before
            // settling deadlock.
            if runtime.doorbell_epoch() != epoch || parked.iter().any(|p| p.slot.poll().is_some()) {
                continue;
            }
            // On synchronous clockless wasm32 (browser main thread / plain build without blocking
            // `Atomics.wait`), advance the virtual clock to the earliest finite deadline across
            // parked tasks and parked fibers (preserving relative timer order) rather than settling
            // deadlock (`Trap::ThreadFault`). Off-main-thread Workers with `RunConfig::wall_clock`
            // take the real blocking `wait_doorbell_timeout` branch above (#2576).
            #[cfg(target_family = "wasm")]
            if !runtime.has_blocking_wall_clock() && !runtime.has_parallel_clock() {
                let mut earliest: Option<u64> = None;
                for p in &parked {
                    if let Some(Deadline::ClockNs(abs)) = p.deadline {
                        earliest = Some(earliest.map_or(abs, |cur| cur.min(abs)));
                    }
                    if let Some(Deadline::ClockNs(abs)) = p.entry.world.earliest_fiber_deadline() {
                        earliest = Some(earliest.map_or(abs, |cur| cur.min(abs)));
                    }
                }
                if let Some(Deadline::ClockNs(abs)) = root_world.earliest_fiber_deadline() {
                    earliest = Some(earliest.map_or(abs, |cur| cur.min(abs)));
                }
                if let Some(abs) = earliest {
                    runtime.advance_wasm_clock_to(abs);
                    root_world.expire_fiber_if_timed_out(0);
                    for p in &parked {
                        p.entry.world.expire_fiber_if_timed_out(0);
                    }
                    continue;
                }
            }
            // #2967: every live context across all domains is parked/paused with no external wake
            // source and no finite timeout -> deterministic deadlock settle (`Trap::ThreadFault`).
            let exit = ContextExit::Trapped(Trap::ThreadFault);
            root_world.finish_domain(exit.clone());
            break exit;
        };

        // Drop tasks belonging to a child domain that was already killed/terminated.
        let entry_pf = entry.world.domain.poll_flags();
        if (entry_pf.contains(PollFlags::ENDED) || entry_pf.contains(PollFlags::KILL))
            && entry.world.domain.id != root_id
        {
            entry.world.refund_fuel(&mut entry.fuel);
            let fallback = if entry_pf.contains(PollFlags::KILL) {
                Trap::Killed
            } else {
                Trap::ThreadFault
            };
            let exit = entry
                .world
                .domain
                .terminal_exit()
                .unwrap_or(ContextExit::Trapped(fallback));
            if let Some(slot) = entry.task.thread_slot {
                entry.world.finish_thread(entry.task.ctx, slot, exit);
            } else {
                entry.world.finish_domain(exit);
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
            false,
            None,
        ) {
            CarrierPause::Finished(exit) => {
                if let Some(slot) = entry.task.thread_slot {
                    entry.world.refund_fuel(&mut entry.fuel);
                    entry.world.finish_thread(entry.task.ctx, slot, exit);
                } else {
                    entry.world.refund_fuel(&mut entry.fuel);
                    if entry.world.domain.id == root_id {
                        if finish_on_return || exit.is_domain_terminal() {
                            entry.world.finish_domain(exit.clone());
                        }
                        break exit;
                    }
                    entry.world.complete_child_root(exit);
                }
            }
            CarrierPause::Yielded => {
                runnable.push_back(entry);
            }
            CarrierPause::Paused => {
                entry.world.refund_fuel(&mut entry.fuel);
                paused.push(entry);
            }
            CarrierPause::SpawnCoop {
                ctx,
                slot,
                exec,
                tls,
                entry: _,
            } => {
                let child_fuel = entry.world.make_fuel_cell();
                let child_world = Arc::clone(&entry.world);
                runnable.push_back(entry);
                runnable.push_back(CoopEntry::new(
                    child_world,
                    CarrierTask::new_thread(ctx, slot, exec, tls),
                    child_fuel,
                ));
            }
            CarrierPause::BlockOn {
                key,
                slot,
                deadline,
                timeout_ns: _,
                kind,
            } => {
                let handoff_hint = match kind {
                    ParkKind::CapFutex { handoff_hint } => handoff_hint,
                    _ => None,
                };
                entry.world.refund_fuel(&mut entry.fuel);
                parked.push(ParkedCoop {
                    entry,
                    key,
                    slot,
                    deadline,
                    deadline_ns: None,
                    kind,
                });
                // Opportunistic direct carrier hand-off (#3312, Invariant 4): when the caller
                // just parked after waking a single peer and no other task is already runnable,
                // promote that woken peer directly onto the runnable queue without rescanning
                // every parked waiter. D66 lane ceilings are still enforced before stepping it.
                if runnable.is_empty() {
                    if let Some((peer_dom, peer_ctx)) = handoff_hint {
                        if let Some(pos) = parked.iter().position(|p| {
                            p.entry.world.domain.id == peer_dom
                                && p.entry.task.ctx == peer_ctx
                                && matches!(p.kind, ParkKind::Futex | ParkKind::CapFutex { .. })
                                && p.slot.poll() == Some(WakeReason::Ready)
                        }) {
                            let mut peer = parked.remove(pos);
                            match peer.kind {
                                ParkKind::Futex => peer.entry.task.exec.deliver_i32(WAIT_OK),
                                ParkKind::CapFutex { .. } => {
                                    peer.entry.task.exec.deliver_results(&[i64::from(WAIT_OK)])
                                }
                                _ => unreachable!(),
                            }
                            runnable.push_front(peer.entry);
                        }
                    }
                }
            }
            CarrierPause::Frozen => {
                if root_world.is_frame_freezing() {
                    let mut entries: Vec<CoopEntry> = Vec::new();
                    entries.push(entry);
                    entries.extend(runnable.drain(..));
                    for mut p in parked.drain(..) {
                        if matches!(p.kind, ParkKind::Futex | ParkKind::CapCall) {
                            p.entry.task.exec.rewind_for_reexec();
                        }
                        entries.push(p.entry);
                    }
                    entries.append(&mut paused);
                    let exit = quiesce_coop_entries_and_capture(root_world, entries);
                    if finish_on_return || exit.is_domain_terminal() {
                        root_world.finish_domain(exit.clone());
                    }
                    break exit;
                }
                quiesce_freezing_child_in_coop(
                    root_world,
                    entry,
                    &mut runnable,
                    &mut parked,
                    &mut paused,
                );
            }
            CarrierPause::TierUp { .. }
            | CarrierPause::JitInvoke { .. }
            | CarrierPause::ExecCommitted { .. } => {
                unreachable!("drive_cooperative_ex runs with allow_coop_yields = false")
            }
        }
    };

    // Refund unburned fuel on any remaining tasks and finish root domain + orphans cleanly.
    for mut e in runnable {
        e.world.refund_fuel(&mut e.fuel);
    }
    for mut p in parked {
        p.entry.world.refund_fuel(&mut p.entry.fuel);
    }
    for mut e in paused {
        e.world.refund_fuel(&mut e.fuel);
    }
    if finish_on_return || root_exit.is_domain_terminal() {
        root_world.finish_domain(root_exit.clone());
        root_world.runtime.shutdown_child_domains(root_id);
        root_world.runtime.shutdown_all_domains();
    } else {
        root_world.runtime.shutdown_child_domains(root_id);
    }
    root_exit
}

/// Find the live domain under `root` currently undergoing a parent-initiated
/// `Instantiator.freeze_child` whose subtree contains `target_id` (`#3548`).
fn find_freezing_child_root(
    cur: &Arc<DomainWorld>,
    target_id: temen_kernel::DomainId,
) -> Option<Arc<DomainWorld>> {
    if cur.is_parent_child_freeze_in_progress() {
        let mut ids = HashSet::new();
        cur.collect_subtree_domain_ids(&mut ids);
        if ids.contains(&target_id) {
            return Some(Arc::clone(cur));
        }
    }
    for ch in cur.ordered_live_cut_children() {
        if let Some(found) = find_freezing_child_root(&ch, target_id) {
            return Some(found);
        }
    }
    None
}

/// Quiesce a non-root child subtree undergoing a parent-initiated `Instantiator.freeze_child` in
/// Cooperative mode (`drive_cooperative_ex` and `CoopPump`, Invariant #15, `#3548`).
fn quiesce_freezing_child_in_coop(
    root_world: &Arc<DomainWorld>,
    mut entry: CoopEntry,
    runnable: &mut VecDeque<CoopEntry>,
    parked: &mut Vec<ParkedCoop>,
    paused: &mut Vec<CoopEntry>,
) {
    entry.world.refund_fuel(&mut entry.fuel);
    let Some(freeze_root) = find_freezing_child_root(root_world, entry.world.domain.id) else {
        entry.world.record_frozen_carrier_task(&mut entry.task);
        return;
    };
    let mut subtree_ids = HashSet::new();
    freeze_root.collect_subtree_domain_ids(&mut subtree_ids);

    let revoke_ext = freeze_root
        .child_freeze
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .revoke_external_regions;

    let mut drained: Vec<CoopEntry> = Vec::new();
    drained.push(entry);

    let mut i = 0;
    while i < runnable.len() {
        if subtree_ids.contains(&runnable[i].world.domain.id) {
            let mut e = runnable.remove(i).unwrap();
            e.world.refund_fuel(&mut e.fuel);
            drained.push(e);
        } else {
            i += 1;
        }
    }
    let mut i = 0;
    while i < paused.len() {
        if subtree_ids.contains(&paused[i].world.domain.id) {
            let mut e = paused.remove(i);
            e.world.refund_fuel(&mut e.fuel);
            drained.push(e);
        } else {
            i += 1;
        }
    }
    let mut i = 0;
    while i < parked.len() {
        if subtree_ids.contains(&parked[i].entry.world.domain.id) {
            let mut p = parked.remove(i);
            p.entry.world.refund_fuel(&mut p.entry.fuel);
            match p.kind {
                ParkKind::Futex => {
                    if p.entry.world.should_spurious_wake_futex_on_freeze(p.key)
                        || (revoke_ext
                            && matches!(p.key, WaitKey::Futex { space, .. } if space != p.entry.world.mem_space))
                    {
                        p.entry.task.exec.deliver_i32(WAIT_OK);
                    } else {
                        p.entry.task.exec.rewind_for_reexec();
                    }
                }
                ParkKind::CapCall | ParkKind::CapFutex { .. } | ParkKind::PageFault { .. } => {
                    p.entry.task.exec.rewind_for_reexec();
                }
                ParkKind::Reexec | ParkKind::ServeWait => {}
            }
            drained.push(p.entry);
        } else {
            i += 1;
        }
    }

    for e in &mut drained {
        if let Some(key) = e.task.paused_futex_key.take() {
            if e.world.should_spurious_wake_futex_on_freeze(key)
                || (revoke_ext
                    && matches!(key, WaitKey::Futex { space, .. } if space != e.world.mem_space))
            {
                e.task.exec.deliver_i32(WAIT_OK);
            } else {
                e.task.exec.rewind_for_reexec();
            }
        }
        e.world.record_frozen_carrier_task(&mut e.task);
    }

    let waitable = {
        let mut cf = freeze_root
            .child_freeze
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cf.held_coop_entries.extend(drained);
        cf.quiesced = true;
        cf.waitable
    };
    let _ = freeze_root
        .waits
        .notify_all(WaitKey::Object(waitable), WakeReason::Ready);
}

// ---- Inline function execution (PureOffer, AnimatedOffer, LiveOffer self-call, ServeHandler) ---

pub(crate) enum InlineParkKind {
    Futex,
    Reexec,
    PageFault {
        addr: u64,
        reply: Arc<temen_kernel::SvcReplySlot>,
    },
}

pub(crate) enum InlineOutcome {
    Returned(Vec<i64>),
    Trapped(Trap),
    Parked {
        exec: Box<ExecState>,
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
    inline_ctx: ContextId,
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
    let img = target_world.image();
    match &img.engine {
        Engine::Bytecode(code) => {
            let exec = match ExecState::new_entry(code, func_idx, args) {
                Ok(e) => e,
                Err(t) => return InlineOutcome::Trapped(t),
            };
            resume_inline_bytecode(
                target_world,
                fuel_world,
                inline_ctx,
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
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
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

/// Resolve the terminal trap when an inline wait registration is revoked (`#3340`).
#[cold]
#[inline(never)]
fn inline_revoked_trap(target_world: &DomainWorld) -> Trap {
    target_world
        .domain
        .terminal_exit()
        .and_then(|e| match e {
            ContextExit::Trapped(t) => Some(t),
            ContextExit::Exited(c) => Some(Trap::Exit(c)),
            ContextExit::Returned(_) => None,
        })
        .unwrap_or(Trap::ThreadFault)
}

/// Shared blocking wait helper for inline Bytecode execution (`FutexWait`, `FusedFutexWait`, and
/// `CapOutcome::Park` in [`resume_inline_bytecode`], `#3340`): refunds fuel and releases any
/// `OfferPolicy::Single` busy guard across the block, handles optional timeout cancellation, then
/// CAS-reacquires the busy guard and redraws fuel before returning the [`WakeReason`].
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn wait_inline_slot_blocking(
    target_world: &Arc<DomainWorld>,
    fuel_world: &Arc<DomainWorld>,
    fuel: &mut FuelCell,
    single_busy: Option<&Arc<AtomicBool>>,
    key: WaitKey,
    inline_ctx: ContextId,
    slot: &WaitSlot,
    timeout_ns: Option<u64>,
) -> WakeReason {
    fuel_world.refund_fuel(fuel);
    if let Some(busy) = single_busy {
        busy.store(false, Ordering::Release);
    }
    let reason = match timeout_ns {
        Some(ns) => {
            let dl = target_world.runtime.deadline_after(ns);
            match target_world.runtime.wait_slot_deadline(slot, dl) {
                Some(r) => r,
                None => {
                    if target_world
                        .waits
                        .cancel(key, inline_ctx, WakeReason::Timeout)
                    {
                        WakeReason::Timeout
                    } else {
                        slot.poll().unwrap_or(WakeReason::Timeout)
                    }
                }
            }
        }
        None => slot.wait_blocking(),
    };
    if let Some(busy) = single_busy {
        while busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            #[cfg(not(target_family = "wasm"))]
            std::thread::yield_now();
        }
    }
    let _ = fuel_world.draw_fuel(fuel);
    reason
}

/// Shared blocking §2.2 demand-page miss handler for inline parallel Bytecode execution (`#3340`).
#[cfg(not(target_family = "wasm"))]
#[cold]
#[inline(never)]
fn handle_inline_page_fault(
    target_world: &Arc<DomainWorld>,
    fuel_world: &Arc<DomainWorld>,
    addr: u64,
    carrier_id: CarrierId,
    fuel: &mut FuelCell,
) -> Result<(), Trap> {
    loop {
        match crate::powerbox::enqueue_page_fault(target_world, addr, Some((carrier_id, true))) {
            Err(t) => {
                target_world.record_fault_addr(addr);
                return Err(t);
            }
            Ok(crate::powerbox::PageFaultEnqueue::Supplied) => return Ok(()),
            Ok(crate::powerbox::PageFaultEnqueue::Retry) => {
                std::thread::yield_now();
            }
            Ok(crate::powerbox::PageFaultEnqueue::Parked(key, reply)) => {
                let spec = WaiterSpec {
                    domain: target_world.domain.id,
                    ctx: ContextId(0),
                    kind: ContextKind::Thread,
                    interruptible: false,
                };
                let still_waiting =
                    || target_world.domain.poll_flags().is_empty() && reply.is_pending();
                match target_world
                    .waits
                    .register_object_checked(key, spec, still_waiting, || false)
                {
                    RegisteredPark::Parked { slot, .. } => {
                        fuel_world.refund_fuel(fuel);
                        target_world.wait_slot_untimed(&slot)?;
                        let _ = fuel_world.draw_fuel(fuel);
                    }
                    RegisteredPark::Revoked => return Err(Trap::Killed),
                    RegisteredPark::Paused
                    | RegisteredPark::Immediate(_)
                    | RegisteredPark::Interrupted => {}
                }
                if matches!(reply.take(), Some(temen_kernel::SvcReply::Ok(_))) {
                    return Ok(());
                }
                target_world.record_fault_addr(addr);
                return Err(Trap::MemoryFault);
            }
        }
    }
}

/// Common freeze-handback helper for [`resume_inline_bytecode`] (`#3374`):
/// - Cross-domain inline calls (`AnimatedOffer`) hand paused frames back to `invoke_animated_offer`
///   so `caller_world.pending_animated` captures them cleanly.
/// - Same-domain `ServeHandler` calls capture canonical `FrameSnap` + `FrozenServeHandler` metadata.
fn freeze_inline_exec(
    target_world: &Arc<DomainWorld>,
    fuel_world: &Arc<DomainWorld>,
    code: &Code,
    exec: ExecState,
    ctx_kind: ContextKind,
    tls: i64,
    is_cross_domain_inline: bool,
) -> InlineOutcome {
    if is_cross_domain_inline {
        return InlineOutcome::Parked {
            exec: Box::new(exec),
            key: WaitKey::Object(fuel_world.serve.inbox_waitable()),
            deadline: None,
            interruptible: true,
            park_kind: InlineParkKind::Reexec,
        };
    }
    if let ContextKind::ServeHandler(call_id) = ctx_kind {
        if let Ok(snap) = exec.capture_frames(
            code,
            temen_snapshot::runtime::ContextFramesKind::ServeHandler(call_id.0),
        ) {
            let entry_fidx = snap.frames.first().map_or(0, |f| f.func);
            target_world.push_captured_frame(snap);
            target_world.record_frozen_serve_handler_from_active(call_id, entry_fidx, tls);
        }
    }
    InlineOutcome::Returned(Vec::new())
}

/// Execute (or resume after `OfferParked`) a Bytecode `ExecState` inline on the calling Carrier.
///
/// Serves synchronous inline offer calls (`PureOffer`, `AnimatedOffer`, direct-handoff /
/// `inline_self` `LiveOffer`, and Cranelift-triggered `run_serve_request` / thawed
/// `ServeHandler`s), sharing wait/park plumbing via [`wait_inline_slot_blocking`] and
/// [`handle_inline_page_fault`] (`#3340`, `#3374`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn resume_inline_bytecode(
    target_world: &Arc<DomainWorld>,
    fuel_world: &Arc<DomainWorld>,
    inline_ctx: ContextId,
    mut exec: ExecState,
    fuel: &mut FuelCell,
    tls: &mut i64,
    carrier_id: CarrierId,
    parallel: bool,
    single_busy: Option<&Arc<AtomicBool>>,
    ctx_kind: ContextKind,
    allow_park_handback: bool,
) -> InlineOutcome {
    let Some((code_arc, _)) = target_world.thaw_bytecode_code_and_table() else {
        return InlineOutcome::Trapped(Trap::OutOfFuel);
    };
    let code = code_arc.as_ref();
    let cfg = StepConfig {
        quantum: u32::MAX,
        max_call_depth: temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
    };
    let is_cross_domain_inline = !Arc::ptr_eq(target_world, fuel_world);
    let poll_world = if is_cross_domain_inline {
        fuel_world
    } else {
        target_world
    };

    loop {
        let img = target_world.image();
        let fn_table = target_world
            .thaw_bytecode_code_and_table()
            .and_then(|(_, t)| t);
        let s = img.with_bytecode_mem_view(|mem| {
            bc_step_with_table(
                code,
                fn_table.as_deref(),
                &mut exec,
                mem,
                fuel,
                poll_world.domain.poll_word(),
                tls,
                cfg,
            )
        });

        match s {
            Step::Finished(ContextExit::Returned(vals)) => return InlineOutcome::Returned(vals),
            Step::Finished(ContextExit::Trapped(t)) => return InlineOutcome::Trapped(t),
            Step::Finished(ContextExit::Exited(code)) => {
                return InlineOutcome::Trapped(Trap::Exit(code));
            }
            Step::UpcallFinished(count) => {
                for _ in 0..count {
                    target_world
                        .domain
                        .hooks()
                        .upcall_finished(target_world.domain.id);
                }
            }
            Step::Yield(YieldReason::Quantum) => continue,
            Step::Yield(YieldReason::FuelRefill) => {
                if !fuel_world.draw_fuel(fuel) {
                    return InlineOutcome::Trapped(Trap::OutOfFuel);
                }
            }
            Step::Yield(YieldReason::Poll(flags)) => {
                match poll_world.domain.evaluate_poll(flags, exec.upcall_depth()) {
                    PollAction::Continue => continue,
                    PollAction::Terminate(t) => return InlineOutcome::Trapped(t),
                    PollAction::Pause => return InlineOutcome::Trapped(Trap::OutOfFuel),
                    PollAction::Freeze => {
                        if poll_world.trigger_frame_freeze() {
                            return freeze_inline_exec(
                                target_world,
                                fuel_world,
                                code,
                                exec,
                                ctx_kind,
                                *tls,
                                is_cross_domain_inline,
                            );
                        }
                        return InlineOutcome::Trapped(Trap::OutOfFuel);
                    }
                    PollAction::Upcall { .. } => {
                        poll_world
                            .domain
                            .hooks()
                            .upcall_finished(poll_world.domain.id);
                    }
                }
            }
            Step::FutexNotify { addr, count } => {
                let key = target_world.futex_key(addr);
                let woken = target_world.waits.notify(key, count, WakeReason::Ready);
                exec.deliver_i32(woken as i32);
            }
            Step::FutexWait {
                addr,
                expected,
                width64,
                timeout_ns,
            } => {
                let key = target_world.futex_key(addr);
                if timeout_ns == 0 {
                    let eq = target_world.check_futex_eq(addr, expected, width64);
                    exec.deliver_i32(if eq { WAIT_TIMED_OUT } else { WAIT_NOT_EQUAL });
                    continue;
                }
                if allow_park_handback {
                    if !target_world.check_futex_eq(addr, expected, width64) {
                        exec.deliver_i32(WAIT_NOT_EQUAL);
                        continue;
                    }
                    target_world.runtime.register_wait_check(
                        key,
                        WaitCheck::FutexEq {
                            world: Arc::downgrade(target_world),
                            addr,
                            expected,
                            width64,
                        },
                    );
                    let deadline = (timeout_ns > 0).then_some(timeout_ns as u64);
                    return InlineOutcome::Parked {
                        exec: Box::new(exec),
                        key,
                        deadline,
                        interruptible: true,
                        park_kind: InlineParkKind::Futex,
                    };
                }
                let spec = WaiterSpec {
                    domain: poll_world.domain.id,
                    ctx: inline_ctx,
                    kind: ctx_kind,
                    interruptible: true,
                };
                match target_world.waits.register_futex(key, spec, || {
                    poll_world.domain.poll_flags().is_empty()
                        && !poll_world.is_frame_freezing()
                        && target_world.check_futex_eq(addr, expected, width64)
                }) {
                    RegisteredPark::Immediate(_)
                        if (poll_world.is_frame_freezing()
                            || poll_world
                                .domain
                                .poll_flags()
                                .contains(temen_kernel::PollFlags::FREEZE))
                            && poll_world.trigger_frame_freeze() =>
                    {
                        if poll_world.should_spurious_wake_futex_on_freeze(key) {
                            exec.deliver_i32(WAIT_OK);
                        } else {
                            exec.rewind_for_reexec();
                        }
                        return freeze_inline_exec(
                            target_world,
                            fuel_world,
                            code,
                            exec,
                            ctx_kind,
                            *tls,
                            is_cross_domain_inline,
                        );
                    }
                    RegisteredPark::Immediate(_)
                    | RegisteredPark::Interrupted
                    | RegisteredPark::Paused => exec.deliver_i32(WAIT_NOT_EQUAL),
                    RegisteredPark::Revoked => {
                        return InlineOutcome::Trapped(inline_revoked_trap(poll_world));
                    }
                    RegisteredPark::Parked { slot, .. } => {
                        let reason = wait_inline_slot_blocking(
                            target_world,
                            fuel_world,
                            fuel,
                            single_busy,
                            key,
                            inline_ctx,
                            &slot,
                            (timeout_ns > 0).then_some(timeout_ns as u64),
                        );
                        if matches!(reason, WakeReason::Freeze) && poll_world.trigger_frame_freeze()
                        {
                            if poll_world.should_spurious_wake_futex_on_freeze(key) {
                                exec.deliver_i32(WAIT_OK);
                            } else {
                                exec.rewind_for_reexec();
                            }
                            return freeze_inline_exec(
                                target_world,
                                fuel_world,
                                code,
                                exec,
                                ctx_kind,
                                *tls,
                                is_cross_domain_inline,
                            );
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
                nargs,
                nresults,
            } => {
                let mem_arc = img.guest_mem_arc();
                let mem = mem_arc.as_deref();
                let mut fast_out = [0i64; 8];
                let nres_usize = usize::from(nresults);
                let out_slice = if nres_usize <= fast_out.len() {
                    &mut fast_out[..nres_usize]
                } else {
                    &mut []
                };
                let cap_res = match dispatch_cap_call(
                    target_world,
                    carrier_id,
                    inline_ctx,
                    ctx_kind,
                    handle,
                    type_id,
                    op,
                    exec.cap_args(nargs),
                    nresults,
                    out_slice,
                    fuel,
                    tls,
                    parallel,
                    mem,
                ) {
                    DispatchOutcome::Ready => {
                        target_world.maybe_activate_pending_freeze();
                        exec.deliver_results(&fast_out[..nres_usize]);
                        continue;
                    }
                    DispatchOutcome::Trap(t) => return InlineOutcome::Trapped(t),
                    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                    DispatchOutcome::InvokeJitFast { .. } => {
                        unreachable!("Engine::Bytecode never caches Cranelift trampolines")
                    }
                    DispatchOutcome::Slow(slow) => match *slow {
                        SlowDispatchOutcome::InvokeJitUnit { unit, .. } => {
                            let Some(unit_code) = unit.code.as_bytecode().cloned() else {
                                return InlineOutcome::Trapped(Trap::CapFault);
                            };
                            let args_copy = exec.cap_args_copy();
                            if let Err(t) = exec.push_invoke_frame(
                                unit_code,
                                unit.unit_id,
                                &args_copy[1..nargs as usize],
                                cfg.max_call_depth,
                            ) {
                                return InlineOutcome::Trapped(t);
                            }
                            continue;
                        }
                        SlowDispatchOutcome::CloneCaller {
                            server,
                            twin_domain,
                            reply_orig,
                            ..
                        } => {
                            if let Some(srv) = target_world.runtime.world_of(server) {
                                srv.abandon_serve_twin(twin_domain.0 as i32);
                            }
                            CapResult::Ready1(reply_orig.unwrap_or(temen_ir::errno::EAGAIN))
                        }
                        SlowDispatchOutcome::Result(res) => res,
                    },
                };
                match cap_res {
                    CapResult::Ready0 => {
                        target_world.maybe_activate_pending_freeze();
                        exec.deliver_results(&[]);
                    }
                    CapResult::Ready1(v) => {
                        target_world.maybe_activate_pending_freeze();
                        exec.deliver_results(&[v]);
                    }
                    CapResult::Ready2(a, b) => {
                        target_world.maybe_activate_pending_freeze();
                        exec.deliver_results(&[a, b]);
                    }
                    CapResult::Kernel(CapOutcome::Ready(vals)) => {
                        target_world.maybe_activate_pending_freeze();
                        exec.deliver_results(&vals);
                    }
                    CapResult::Kernel(CapOutcome::Trap(t)) => return InlineOutcome::Trapped(t),
                    CapResult::ReplaceImage(_)
                    | CapResult::CloneDomain(_)
                    | CapResult::SpawnProcess(_)
                    | CapResult::MintSharedRegion { .. }
                    | CapResult::MintHostCap(_)
                    | CapResult::CloseHandleAndReturn { .. } => {
                        exec.deliver_results(&[temen_ir::errno::ENOSYS]);
                    }
                    CapResult::FusedFutexWait(plan) => {
                        if plan.timeout_ns == 0 {
                            if plan.notify_count > 0 {
                                let _ = target_world.waits.notify(
                                    plan.notify_key,
                                    plan.notify_count,
                                    WakeReason::Ready,
                                );
                            }
                            let eq =
                                target_world.check_fused_wait_eq(&plan.wait_source, plan.expected);
                            exec.deliver_results(&[i64::from(if eq {
                                WAIT_TIMED_OUT
                            } else {
                                WAIT_NOT_EQUAL
                            })]);
                            continue;
                        }
                        let spec = WaiterSpec {
                            domain: poll_world.domain.id,
                            ctx: inline_ctx,
                            kind: ContextKind::Root,
                            interruptible: true,
                        };
                        let out = target_world.waits.notify_and_register_futex_checked(
                            plan.notify_key,
                            plan.notify_count,
                            WakeReason::Ready,
                            plan.wait_key,
                            spec,
                            || {
                                poll_world.domain.poll_flags().is_empty()
                                    && target_world
                                        .check_fused_wait_eq(&plan.wait_source, plan.expected)
                            },
                            || poll_world.domain.is_interrupt_pending(),
                        );
                        match out.park {
                            RegisteredPark::Immediate(_) => {
                                exec.deliver_results(&[i64::from(WAIT_NOT_EQUAL)]);
                            }
                            RegisteredPark::Interrupted | RegisteredPark::Paused => {
                                exec.deliver_results(&[i64::from(WAIT_OK)]);
                            }
                            RegisteredPark::Revoked => {
                                return InlineOutcome::Trapped(inline_revoked_trap(poll_world));
                            }
                            RegisteredPark::Parked { slot, .. } => {
                                let reason = wait_inline_slot_blocking(
                                    target_world,
                                    fuel_world,
                                    fuel,
                                    single_busy,
                                    plan.wait_key,
                                    inline_ctx,
                                    &slot,
                                    (plan.timeout_ns > 0).then_some(plan.timeout_ns as u64),
                                );
                                if matches!(reason, WakeReason::Freeze)
                                    && poll_world.trigger_frame_freeze()
                                {
                                    exec.deliver_results(&[i64::from(WAIT_OK)]);
                                    if is_cross_domain_inline {
                                        return InlineOutcome::Parked {
                                            exec: Box::new(exec),
                                            key: WaitKey::Object(fuel_world.serve.inbox_waitable()),
                                            deadline: None,
                                            interruptible: true,
                                            park_kind: InlineParkKind::Reexec,
                                        };
                                    }
                                    if let ContextKind::ServeHandler(call_id) = ctx_kind {
                                        if let Ok(snap) = exec.capture_frames(
                                            code,
                                            temen_snapshot::runtime::ContextFramesKind::ServeHandler(
                                                call_id.0,
                                            ),
                                        ) {
                                            let entry_fidx =
                                                snap.frames.first().map_or(0, |f| f.func);
                                            target_world.push_captured_frame(snap);
                                            target_world.record_frozen_serve_handler_from_active(
                                                call_id, entry_fidx, *tls,
                                            );
                                        }
                                    }
                                    return InlineOutcome::Returned(Vec::new());
                                }
                                match wake_to_futex_status(reason) {
                                    Ok(st) => exec.deliver_results(&[i64::from(st)]),
                                    Err(t) => return InlineOutcome::Trapped(t),
                                }
                            }
                        }
                    }
                    CapResult::Kernel(CapOutcome::Park {
                        key,
                        deadline,
                        interruptible,
                    }) => {
                        if allow_park_handback {
                            exec.rewind_for_reexec();
                            return InlineOutcome::Parked {
                                exec: Box::new(exec),
                                key,
                                deadline,
                                interruptible,
                                park_kind: InlineParkKind::Reexec,
                            };
                        }
                        let spec = WaiterSpec {
                            domain: poll_world.domain.id,
                            ctx: inline_ctx,
                            kind: ContextKind::Root,
                            interruptible,
                        };
                        match target_world.waits.register_object(key, spec, || {
                            poll_world.domain.poll_flags().is_empty()
                                && target_world.still_waiting(key)
                        }) {
                            RegisteredPark::Immediate(_)
                            | RegisteredPark::Interrupted
                            | RegisteredPark::Paused => exec.rewind_for_reexec(),
                            RegisteredPark::Revoked => {
                                return InlineOutcome::Trapped(inline_revoked_trap(poll_world));
                            }
                            RegisteredPark::Parked { slot, .. } => {
                                let reason = wait_inline_slot_blocking(
                                    target_world,
                                    fuel_world,
                                    fuel,
                                    single_busy,
                                    key,
                                    inline_ctx,
                                    &slot,
                                    None,
                                );
                                exec.rewind_for_reexec();
                                if matches!(reason, WakeReason::Freeze)
                                    && poll_world.trigger_frame_freeze()
                                {
                                    if is_cross_domain_inline {
                                        return InlineOutcome::Parked {
                                            exec: Box::new(exec),
                                            key: WaitKey::Object(fuel_world.serve.inbox_waitable()),
                                            deadline: None,
                                            interruptible: true,
                                            park_kind: InlineParkKind::Reexec,
                                        };
                                    }
                                    if let ContextKind::ServeHandler(call_id) = ctx_kind {
                                        if let Ok(snap) = exec.capture_frames(
                                            code,
                                            temen_snapshot::runtime::ContextFramesKind::ServeHandler(
                                                call_id.0,
                                            ),
                                        ) {
                                            let entry_fidx =
                                                snap.frames.first().map_or(0, |f| f.func);
                                            target_world.push_captured_frame(snap);
                                            target_world.record_frozen_serve_handler_from_active(
                                                call_id, entry_fidx, *tls,
                                            );
                                        }
                                    }
                                    return InlineOutcome::Returned(Vec::new());
                                }
                            }
                        }
                    }
                }
            }
            Step::PageFault { addr } => {
                #[cfg(not(target_family = "wasm"))]
                if parallel {
                    match handle_inline_page_fault(target_world, fuel_world, addr, carrier_id, fuel)
                    {
                        Ok(()) => continue,
                        Err(t) => return InlineOutcome::Trapped(t),
                    }
                }
                // `#2472`: in Cooperative mode (and `wasm32`), ask the target domain's pager
                // before failing closed — direct-handoff pagers supply the page synchronously and
                // parked-in-`svc.wait` pagers suspend the inline call cleanly when
                // `allow_park_handback` is set.
                match crate::powerbox::enqueue_page_fault(
                    target_world,
                    addr,
                    Some((carrier_id, false)),
                ) {
                    Ok(crate::powerbox::PageFaultEnqueue::Supplied) => continue,
                    Ok(crate::powerbox::PageFaultEnqueue::Parked(key, reply))
                        if allow_park_handback =>
                    {
                        return InlineOutcome::Parked {
                            exec: Box::new(exec),
                            key,
                            deadline: None,
                            interruptible: false,
                            park_kind: InlineParkKind::PageFault { addr, reply },
                        };
                    }
                    Ok(crate::powerbox::PageFaultEnqueue::Retry)
                    | Ok(crate::powerbox::PageFaultEnqueue::Parked(_, _))
                    | Err(_) => {
                        target_world.record_fault_addr(addr);
                        return InlineOutcome::Trapped(Trap::MemoryFault);
                    }
                }
            }
            Step::FiberNew { .. }
            | Step::FiberResume { .. }
            | Step::FiberSuspend { .. }
            | Step::FiberReturn { .. }
            | Step::ThreadSpawn { .. }
            | Step::ThreadJoin { .. }
            | Step::Park { .. }
            | Step::TierUp { .. } => {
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
    starter_handles: (i32, i32),
    linked_entry: Option<(u32, u32)>,
) {
    child
        .keep_alive_on_root_return
        .store(true, Ordering::Release);
    let img = child.image();
    let (linked_entry_lib, entry_func) = match linked_entry {
        Some((uid, fidx)) => (Some(uid), fidx),
        None => (None, img.engine.child_entry_func()),
    };
    let arity = img.engine.func_num_params(entry_func);
    let entry_args: Vec<i64> =
        temen_ir::child_entry_handles(arity, starter_handles.0, starter_handles.1).collect();
    match &img.engine {
        Engine::Bytecode(code) => {
            let child_exec = match linked_entry_lib {
                Some(uid) => {
                    ExecState::new_unit_entry(Arc::clone(code), uid, entry_func, &entry_args)
                }
                None => ExecState::new_entry(code, entry_func, &entry_args),
            };
            let child_exec = match child_exec {
                Ok(e) => e,
                Err(t) => {
                    child.finish_domain(ContextExit::Trapped(t));
                    return;
                }
            };
            let entry_slot = match linked_entry_lib {
                Some(uid) => child
                    .bytecode_fn_table()
                    .and_then(|t| t.linked_got(uid).map(|g| g.ref_func_base + entry_func))
                    .unwrap_or(entry_func),
                None => entry_func,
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
                            tls: 0,
                            entry: Some((entry_slot, entry_args)),
                            is_child_spawn: true,
                            thread_info: None,
                        });
                }
                RunMode::Parallel => {
                    let carrier_guard = parent.enter_spawned_carrier();
                    let child_id = child.domain.id;
                    let child_for_err = Arc::clone(&child);
                    let win_id = child
                        .foreign_window_id()
                        .map(|id| crate::SpawnWindow { id, hand_off: true });
                    match parent.runtime.spawn_carrier(win_id, move || {
                        let _carrier = carrier_guard;
                        let mut child_exec = child_exec;
                        let leaf = attach_parallel_tierup(
                            &child,
                            &mut child_exec,
                            Some((entry_slot, entry_args)),
                            false,
                            true,
                        );
                        let mut task = CarrierTask::new_root(&child, child_exec);
                        let mut cur_lane = lane_guard;
                        let mut cur_leaf = leaf;
                        loop {
                            let (exit, _, held_lane) = drive_parallel_task_keep_lane_ref(
                                &child,
                                CarrierId(0),
                                &mut task,
                                cur_lane.take(),
                                cur_leaf.take(),
                            );
                            if child.is_frame_freezing() {
                                drop(held_lane);
                                child.propagate_freeze_to_children();
                                child
                                    .waits
                                    .wake_domain(child.domain.id, WakeReason::Freeze, false);
                                child.join_all_os_threads();
                                if child.quiesce_for_parent_freeze_and_wait() {
                                    cur_lane = LaneGuard::acquire_blocking(
                                        &child.budgets,
                                        child.domain.budget,
                                        || child.domain.terminal_exit().is_some(),
                                    );
                                    continue;
                                }
                                return;
                            }
                            child.complete_child_root_with_release(exit, || drop(held_lane));
                            if child.domain.terminal_exit().is_some() {
                                child.join_all_os_threads();
                                child.clear_fibers();
                            }
                            return;
                        }
                    }) {
                        Ok(jh) => {
                            parent.runtime.push_child_domain_thread(child_id, jh);
                        }
                        Err(()) => {
                            child_for_err
                                .complete_child_root(ContextExit::Trapped(Trap::ThreadFault));
                        }
                    }
                }
            }
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        Engine::Cranelift(_) => {
            let carrier_guard = parent.enter_spawned_carrier();
            let child_id = child.domain.id;
            let jh = std::thread::spawn(move || {
                let _carrier = carrier_guard;
                let mut unwind = DomainUnwindGuard::new(Arc::clone(&child));
                let _ = crate::cranelift::run_cranelift_child_entry(
                    &child,
                    entry_func,
                    &entry_args,
                    0,
                    lane_guard,
                );
                unwind.disarm();
            });
            parent
                .runtime
                .push_child_domain_thread(child_id, crate::parallel::CarrierJoinHandle::Os(jh));
        }
    }
}

/// Launch a newly spawned process domain (`pspawn`) running `entry_func(entry_args)` on either
/// `Engine::Bytecode` (Cooperative or Parallel) or `Engine::Cranelift`.
pub(crate) fn spawn_process_domain(
    parent: &Arc<DomainWorld>,
    child: Arc<DomainWorld>,
    entry_func: u32,
    entry_args: Vec<i64>,
    lane_guard: Option<LaneGuard>,
) {
    let img = child.image();
    match &img.engine {
        Engine::Bytecode(code) => {
            let child_exec = match ExecState::new_entry(code, entry_func, &entry_args) {
                Ok(e) => e,
                Err(t) => {
                    child.finish_domain(ContextExit::Trapped(t));
                    return;
                }
            };
            spawn_bytecode_domain_inner(
                parent,
                child,
                child_exec,
                0,
                lane_guard,
                Some((entry_func, entry_args)),
            );
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        Engine::Cranelift(_) => {
            let carrier_guard = parent.enter_spawned_carrier();
            let jh = std::thread::spawn(move || {
                let _carrier = carrier_guard;
                let mut unwind = DomainUnwindGuard::new(Arc::clone(&child));
                let _ = crate::cranelift::run_cranelift_entry(
                    &child,
                    entry_func,
                    &entry_args,
                    lane_guard,
                );
                unwind.disarm();
            });
            parent
                .runtime
                .push_process_thread(crate::parallel::CarrierJoinHandle::Os(jh));
        }
    }
}

/// Launch a forked or freshly created Bytecode process domain with an already-initialized
/// [`ExecState`].
pub(crate) fn spawn_forked_bytecode_domain(
    parent: &Arc<DomainWorld>,
    child: Arc<DomainWorld>,
    child_exec: ExecState,
    parent_tls: i64,
    lane_guard: Option<LaneGuard>,
) {
    spawn_bytecode_domain_inner(parent, child, child_exec, parent_tls, lane_guard, None);
}

/// RAII unwind guard for OS threads driving a forked/spawned domain (`#2388`): if host code
/// panics before the domain finishes normally, `Drop` retires the domain with `Trap::ThreadFault`
/// so any waiting parent (`waitpid` / `Instantiator.join`) wakes instead of hanging forever.
pub(crate) struct DomainUnwindGuard {
    world: Option<Arc<DomainWorld>>,
}

impl DomainUnwindGuard {
    pub(crate) fn new(world: Arc<DomainWorld>) -> Self {
        Self { world: Some(world) }
    }

    pub(crate) fn disarm(&mut self) {
        self.world = None;
    }
}

impl Drop for DomainUnwindGuard {
    fn drop(&mut self) {
        if let Some(world) = self.world.take() {
            world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
            world.join_all_os_threads();
        }
    }
}

fn spawn_bytecode_domain_inner(
    parent: &Arc<DomainWorld>,
    child: Arc<DomainWorld>,
    child_exec: ExecState,
    parent_tls: i64,
    lane_guard: Option<LaneGuard>,
    entry: Option<(u32, Vec<i64>)>,
) {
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
                    tls: parent_tls,
                    entry,
                    is_child_spawn: false,
                    thread_info: None,
                });
        }
        RunMode::Parallel => {
            let carrier_guard = parent.enter_spawned_carrier();
            let child_for_err = Arc::clone(&child);
            let win_id = child
                .foreign_window_id()
                .map(|id| crate::SpawnWindow { id, hand_off: true });
            match parent.runtime.spawn_carrier(win_id, move || {
                let _carrier = carrier_guard;
                let mut unwind_guard = DomainUnwindGuard::new(Arc::clone(&child));
                let mut child_exec = child_exec;
                let leaf = attach_parallel_tierup(&child, &mut child_exec, entry, false, false);
                let task = CarrierTask::new_root_with_tls(&child, child_exec, parent_tls);
                let (exit, _) =
                    drive_parallel_task_with_leaf(&child, CarrierId(0), task, lane_guard, leaf);
                if child.is_frame_freezing() {
                    child.propagate_freeze_to_children();
                    child
                        .waits
                        .wake_domain(child.domain.id, WakeReason::Freeze, false);
                    child.join_all_os_threads();
                    unwind_guard.disarm();
                    return;
                }
                child.finish_domain(exit);
                child.join_all_os_threads();
                unwind_guard.disarm();
            }) {
                Ok(jh) => {
                    parent.runtime.push_process_thread(jh);
                }
                Err(()) => {
                    child_for_err.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
                }
            }
        }
    }
}

/// Seed initial low-window bytes page-by-page, skipping any read-only or unmapped pages (e.g.,
/// `POWERBOX_NULL_GUARD` or readonly data segments) so `RunConfig::init_mem` works across both
/// `BytecodeMem` and `KernelMemory`.
fn seed_writable_bytes(mem: &dyn GuestMem, start: u64, bytes: &[u8]) {
    let page = mem.page_size().max(4096);
    let runs = mem.page_runs();
    let page_prot_at = |off: u64| -> temen_kernel::PageProt {
        for r in &runs {
            if off >= r.start && off < r.start.saturating_add(r.len) {
                return r.prot;
            }
        }
        temen_kernel::PageProt::None
    };
    let mut off = 0usize;
    while off < bytes.len() {
        let guest_off = start + off as u64;
        let next_boundary = ((guest_off / page) + 1) * page;
        let chunk = ((next_boundary - guest_off) as usize).min(bytes.len() - off);
        let slice = &bytes[off..off + chunk];
        let pg = guest_off / page;
        if slice.iter().any(|&b| b != 0)
            && mem.write_bytes(guest_off, slice).is_err()
            && page_prot_at(guest_off) == temen_kernel::PageProt::Ro
        {
            let pg_off = pg * page;
            if mem
                .protect(pg_off, page, temen_kernel::PageProt::Rw)
                .is_ok()
            {
                let _ = mem.write_bytes(guest_off, slice);
                let _ = mem.protect(pg_off, page, temen_kernel::PageProt::Ro);
            }
        }
        off += chunk;
    }
}

/// Native wall-clock deadline watchdog that invokes `DomainControl::kill()` if `deadline` elapses
/// before the guard is dropped (`#3204`).
#[cfg(not(target_family = "wasm"))]
struct DeadlineGuard {
    done: Arc<(Mutex<bool>, std::sync::Condvar)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(not(target_family = "wasm"))]
impl DeadlineGuard {
    fn arm(ctl: DomainControl, dur: Duration) -> Self {
        let done = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let done_bg = Arc::clone(&done);
        let thread = std::thread::spawn(move || {
            let (mu, cv) = &*done_bg;
            let mut g = mu.lock().unwrap_or_else(|e| e.into_inner());
            let start = Instant::now();
            while !*g {
                let elapsed = start.elapsed();
                if elapsed >= dur {
                    ctl.kill();
                    return;
                }
                let (ng, res) = cv
                    .wait_timeout(g, dur - elapsed)
                    .unwrap_or_else(|e| e.into_inner());
                g = ng;
                if res.timed_out() && !*g {
                    ctl.kill();
                    return;
                }
            }
        });
        Self {
            done,
            thread: Some(thread),
        }
    }
}

#[cfg(not(target_family = "wasm"))]
impl Drop for DeadlineGuard {
    fn drop(&mut self) {
        {
            let (mu, cv) = &*self.done;
            let mut g = mu.lock().unwrap_or_else(|e| e.into_inner());
            *g = true;
            cv.notify_all();
        }
        if let Some(jh) = self.thread.take() {
            let _ = jh.join();
        }
    }
}

/// Top-level entry point called by [`crate::run`].
pub fn run_entry(engine: Engine, entry_func: u32, args: &[i64], cfg: RunConfig) -> RunOutput {
    run_entry_with_ctl(engine, entry_func, args, cfg, |_| {})
}

/// Top-level entry point called by [`crate::run_with_ctl`]: invokes `on_ctl` with the domain's
/// [`DomainControl`] before guest execution starts and holds the returned guard until completion.
pub fn run_entry_with_ctl<G>(
    engine: Engine,
    entry_func: u32,
    args: &[i64],
    cfg: RunConfig,
    on_ctl: impl FnOnce(DomainControl) -> G,
) -> RunOutput {
    let mode = cfg.mode;
    #[cfg(not(target_family = "wasm"))]
    let deadline = cfg.deadline;
    let world = match DomainWorld::new(engine, cfg) {
        Ok(w) => w,
        Err(t) => return trapped_run_output(t),
    };
    run_world_entry(
        world,
        None,
        entry_func,
        args,
        mode,
        #[cfg(not(target_family = "wasm"))]
        deadline,
        on_ctl,
    )
}

/// Top-level entry point for Stage 4 compile-once PIC [`crate::LinkedProgram`] domains
/// (`#3192`), sharing the single run driver with [`run_entry_with_ctl`] (Invariant 15).
pub fn run_linked_with_ctl<G>(
    prog: &crate::pic_link::LinkedProgram,
    entry_lib: usize,
    entry_func: u32,
    args: &[i64],
    cfg: RunConfig,
    on_ctl: impl FnOnce(DomainControl) -> G,
) -> RunOutput {
    let mode = cfg.mode;
    #[cfg(not(target_family = "wasm"))]
    let deadline = cfg.deadline;
    let world = match DomainWorld::new_linked(prog, entry_lib, entry_func, cfg) {
        Ok(w) => w,
        Err(t) => return trapped_run_output(t),
    };
    run_world_entry(
        world,
        Some(entry_lib as u32),
        entry_func,
        args,
        mode,
        #[cfg(not(target_family = "wasm"))]
        deadline,
        on_ctl,
    )
}

fn trapped_run_output(t: Trap) -> RunOutput {
    RunOutput {
        exit: ContextExit::Trapped(t),
        fuel_used: 0,
        memory: None,
        snapshot: None,
        trap_backtrace: Vec::new(),
        trap_fiber: None,
        fault_addr: None,
        notes: Vec::new(),
        twin_traps: Vec::new(),
        vcpus_spawned: 0,
        result_types: Vec::new(),
        jit_tables: Box::new([]),
        powerbox: Box::new(PowerboxSummary::default()),
        domain_tree: None,
    }
}

fn run_world_entry<G>(
    world: Arc<DomainWorld>,
    linked_entry_lib: Option<u32>,
    entry_func: u32,
    args: &[i64],
    mode: RunMode,
    #[cfg(not(target_family = "wasm"))] deadline: Option<std::time::Duration>,
    on_ctl: impl FnOnce(DomainControl) -> G,
) -> RunOutput {
    world.set_active_entry_func(entry_func);

    let _ctl_guard = on_ctl(world.ctl.clone());

    #[cfg(not(target_family = "wasm"))]
    let _deadline_guard = deadline.map(|d| DeadlineGuard::arm(world.ctl.clone(), d));

    // Reserve the root Carrier's D66 execution lane.
    let root_lane = match LaneGuard::acquire(&world.budgets, world.domain.budget) {
        Some(g) => g,
        None => {
            world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
            return RunOutput {
                exit: ContextExit::Trapped(Trap::ThreadFault),
                fuel_used: 0,
                memory: world.guest_mem_arc(),
                snapshot: None,
                trap_backtrace: Vec::new(),
                trap_fiber: None,
                fault_addr: None,
                notes: world.runtime.take_notes(),
                twin_traps: Vec::new(),
                vcpus_spawned: 0,
                result_types: world.active_result_types(),
                jit_tables: Box::new([]),
                powerbox: Box::new(world.capture_powerbox_summary()),
                domain_tree: world.runtime.domain_tree_report().map(Box::new),
            };
        }
    };

    let root_img = world.image();
    let exit = match &root_img.engine {
        Engine::Bytecode(code) => {
            let root_exec = match linked_entry_lib {
                Some(uid) => ExecState::new_unit_entry(Arc::clone(code), uid, entry_func, args),
                None => ExecState::new_entry(code, entry_func, args),
            };
            let root_exec = match root_exec {
                Ok(e) => e,
                Err(t) => {
                    drop(root_lane);
                    world.finish_domain(ContextExit::Trapped(t));
                    return RunOutput {
                        exit: ContextExit::Trapped(t),
                        fuel_used: 0,
                        memory: world.guest_mem_arc(),
                        snapshot: None,
                        trap_backtrace: Vec::new(),
                        trap_fiber: None,
                        fault_addr: None,
                        notes: world.runtime.take_notes(),
                        twin_traps: Vec::new(),
                        vcpus_spawned: 0,
                        result_types: world.active_result_types(),
                        jit_tables: Box::new([]),
                        powerbox: Box::new(world.capture_powerbox_summary()),
                        domain_tree: world.runtime.domain_tree_report().map(Box::new),
                    };
                }
            };
            drop(root_img);
            let root_task = CarrierTask::new_root(&world, root_exec);
            match mode {
                RunMode::Cooperative => {
                    let _root_lane = root_lane;
                    let exit = drive_cooperative(&world, root_task, Vec::new());
                    world.clear_fibers();
                    exit
                }
                RunMode::Parallel => {
                    let mut root_task = root_task;
                    let leaf = attach_parallel_tierup(
                        &world,
                        &mut root_task.exec,
                        Some((entry_func, args.to_vec())),
                        true,
                        false,
                    );
                    let (mut root_exit, root_tls) = drive_parallel_task_with_leaf(
                        &world,
                        CarrierId(0),
                        root_task,
                        Some(root_lane),
                        leaf,
                    );
                    finish_parallel_freeze_capture(&world, root_tls, &mut root_exit, true);
                    // Invariant 6: root completion ends the domain, closes its ServeQueue, kills
                    // non-detached children and orphan processes, and joins all OS threads before
                    // returning.
                    world.finish_domain(root_exit.clone());
                    world.runtime.shutdown_all_domains();
                    world.join_all_os_threads();
                    world.clear_fibers();
                    world.runtime.join_process_threads();
                    world.domain.terminal_exit().unwrap_or(root_exit)
                }
            }
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        Engine::Cranelift(_) => {
            drop(root_img);
            let root_exit =
                crate::cranelift::run_cranelift_entry(&world, entry_func, args, Some(root_lane));
            world.runtime.shutdown_all_domains();
            world.runtime.join_process_threads();
            root_exit
        }
    };

    drop(_ctl_guard);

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
        snapshot: world.take_captured_snapshot(),
        trap_backtrace: world.take_trap_backtrace(),
        trap_fiber: world.take_trap_fiber(),
        fault_addr: world.take_fault_addr(),
        notes: world.runtime.take_notes(),
        twin_traps: world.collect_twin_traps(),
        vcpus_spawned: u64::from(world.next_carrier.load(Ordering::Relaxed)),
        result_types: world.active_result_types(),
        jit_tables: world.capture_jit_tables(),
        powerbox: Box::new(world.take_final_powerbox_summary()),
        domain_tree: world.runtime.domain_tree_report().map(Box::new),
    }
}

fn ctx_exit_to_completed_snap(exit: &ContextExit) -> temen_snapshot::runtime::CompletedExitSnap {
    match exit {
        ContextExit::Returned(v) => {
            temen_snapshot::runtime::CompletedExitSnap::Returned(v.first().copied().unwrap_or(0))
        }
        ContextExit::Trapped(t) => temen_snapshot::runtime::CompletedExitSnap::Trapped(t.code()),
        ContextExit::Exited(code) => temen_snapshot::runtime::CompletedExitSnap::Exited(*code),
    }
}

fn completed_snap_to_ctx_exit(snap: &temen_snapshot::runtime::CompletedExitSnap) -> ContextExit {
    match snap {
        temen_snapshot::runtime::CompletedExitSnap::Returned(v) => ContextExit::Returned(vec![*v]),
        temen_snapshot::runtime::CompletedExitSnap::Trapped(code) => {
            ContextExit::Trapped(Trap::from_code(*code).unwrap_or(Trap::ThreadFault))
        }
        temen_snapshot::runtime::CompletedExitSnap::Exited(code) => ContextExit::Exited(*code),
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
struct PendingClifThread {
    world: Arc<DomainWorld>,
    tctx: ContextId,
    tslot: u16,
    tls: i64,
    resumed_exec: ExecState,
}

struct DeferredLiveOffer {
    owner_world: Arc<DomainWorld>,
    owner_cut_idx: usize,
    handle: i32,
    name: Option<String>,
    target_domain_idx: u32,
    export_idx: u32,
    inline_self: bool,
}

struct DeferredServeHandler {
    server_idx: usize,
    snap: temen_snapshot::runtime::ServeHandlerSnap,
    handler_ctx: ContextId,
    exec: ExecState,
}

struct ThawCutContext {
    runtime: Arc<Runtime>,
    budgets: Arc<BudgetTree>,
    host_res_cap: u8,
    live_regions: Vec<Arc<crate::region::RuntimeSharedRegion>>,
    region_snaps: Vec<temen_snapshot::runtime::RegionSnap>,
    pipes_by_id: HashMap<u64, Arc<crate::region::PipeState>>,
    mode: RunMode,
    fuel_chunk: u64,
    quantum: u32,
    hooks: Arc<dyn LifecycleHooks>,
    caps: Arc<dyn CapHandler>,
    host_jit_grant: Option<JitGrantConfig>,
    host_has_module_loader: bool,
    host_modules: HashMap<[u8; 32], Engine>,
    host_pic_libs: HashMap<[u8; 32], crate::pic_link::CompiledLibrary>,
    host_pic_progs: HashMap<[u8; 32], Arc<crate::pic_link::LinkedProgram>>,
    /// Restoring host's materialized `initial_grants` (plus `grant_aliases`) keyed by name,
    /// used to re-bind `DurableHandleKind::ExternalOffer` via structural superset matching
    /// (`entry_covers_ops`, `#3373`).
    host_external_grants: HashMap<String, crate::powerbox::CapEntry>,
    /// Restored domains matching `CutPlan::domain_indices` (`0..active_count` in DFS pre-order,
    /// followed by `active_count..` passive domains from `TAG_PASSIVE_DOMAINS`, `#3373`, `#3375`).
    domains: Vec<Arc<DomainWorld>>,
    /// Per-domain mapping from snapshot `ContextFramesKind` to restored `ContextId` (`#3374`).
    domain_ctxs: Vec<HashMap<temen_snapshot::runtime::ContextFramesKind, ContextId>>,
    /// Deferred cut-internal `LiveOffer` handles wired in Phase 2 once `domains` is complete.
    deferred_live_offers: Vec<DeferredLiveOffer>,
    /// Deferred unread queued `ServeQueue` requests restored in Phase 2a (`#3374`).
    deferred_pending_svc_reqs: Vec<(usize, temen_snapshot::runtime::PendingSvcReqSnap)>,
    /// Deferred active `ServeHandler`s restored in Phase 2a (`#3374`).
    deferred_serve_handlers: Vec<DeferredServeHandler>,
    /// Deferred caller `PendingLiveCall` links wired in Phase 2b (`#3374`).
    deferred_pending_calls: Vec<(usize, temen_snapshot::runtime::PendingLiveCallSnap)>,
    /// Deferred caller `PendingPassiveCall` frames restored in Phase 2b (`#3374`, `#3375`).
    deferred_pending_passive: Vec<(usize, temen_snapshot::runtime::PendingPassiveCallSnap)>,
    /// Host-supplied `RunConfig::initial_svc_requests` enqueued after Phase 2a (`#3374`).
    deferred_initial_svc_requests: Vec<(Arc<DomainWorld>, crate::InitialSvcRequest)>,
    /// Domains awaiting Phase 2 `bind_imports_with_rules` after `deferred_live_offers` are wired.
    domains_to_bind: Vec<(Arc<DomainWorld>, Vec<Option<crate::ImportSlotRule>>, bool)>,
    /// Pre-reserved `DomainId(0)` for the thawed root domain so host-supplied initial grants
    /// (e.g. `GrantKind::PassiveOffer`) never steal `DomainId(0)` from root (`#3373`).
    root_domain_id: Option<temen_kernel::DomainId>,
    attestation: Option<temen_kernel::Attestation>,
    on_domain_created: Option<Arc<dyn Fn(temen_kernel::DomainId, DomainControl) + Send + Sync>>,
    external_region: Option<Arc<temen_mem::Region>>,
    /// Optional mapping from snapshot-local budget IDs (`0` = thawed root) to live `BudgetId`s
    /// inside an existing parent runtime (`Instantiator` op 8 `thaw_child`, `#3548`).
    budget_remap: Option<HashMap<u32, BudgetId>>,
}

impl ThawCutContext {
    fn map_budget_id(&self, snap_id: u32) -> Option<BudgetId> {
        let bid = match self.budget_remap {
            Some(ref m) => *m.get(&snap_id)?,
            None => BudgetId(snap_id),
        };
        self.budgets.has_node(bid).then_some(bid)
    }
}

/// Restored domain cut ready to execute (`run_thawed_entry`), serve persistent calls
/// (`DomainSession::from_artifact`), or single-step (`RuntimeDebugSession::from_artifact`).
pub(crate) struct RestoredCut {
    pub(crate) world: Arc<DomainWorld>,
    pub(crate) root_task: Option<CarrierTask>,
    pub(crate) coop_extra_tasks: Vec<(Arc<DomainWorld>, CarrierTask)>,
    pending_bc_threads: Vec<(Arc<DomainWorld>, CarrierTask)>,
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pending_clif_threads: Vec<PendingClifThread>,
    pending_live_children: Vec<(Arc<DomainWorld>, CarrierTask)>,
    pending_live_twins: Vec<(Arc<DomainWorld>, CarrierTask)>,
}

fn resolve_nested_engine(
    parent_engine: &Engine,
    parent_digest: [u8; 32],
    child_digest: [u8; 32],
    module_ir: Option<&[u8]>,
) -> Result<Engine, temen_snapshot::runtime::RuntimeSnapshotError> {
    use temen_snapshot::runtime::RuntimeSnapshotError;
    if let Some(ir_bytes) = module_ir {
        let m = temen_encode::decode_module(ir_bytes)
            .map_err(|_| RuntimeSnapshotError::Malformed("invalid nested module_ir"))?;
        temen_verify::verify_module(&m).map_err(|_| {
            RuntimeSnapshotError::Malformed("nested module_ir failed IR verification")
        })?;
        if child_digest != [0u8; 32] && crate::durable::module_digest(&m) != child_digest {
            return Err(RuntimeSnapshotError::DigestMismatch);
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if matches!(parent_engine, Engine::Cranelift(_)) {
            return crate::compile_cranelift(&m).map_err(|_| {
                RuntimeSnapshotError::Malformed("failed to compile nested Cranelift module_ir")
            });
        }
        crate::compile_bytecode(&m)
            .map_err(|_| RuntimeSnapshotError::Malformed("failed to compile nested module_ir"))
    } else {
        if child_digest != [0u8; 32] && parent_digest != [0u8; 32] && child_digest != parent_digest
        {
            return Err(RuntimeSnapshotError::DigestMismatch);
        }
        Ok(parent_engine.clone())
    }
}

/// Single shared cut restoration path for `run_thawed_entry`, `DomainSession::from_artifact`,
/// `RuntimeDebugSession::from_artifact`, and recursive live `detached_children` / `twins`
/// (`#3318`, `#3098`, `#3034`, `#3373`, Invariant #15).
pub(crate) fn restore_cut_from_artifact(
    engine: Engine,
    entry_func: u32,
    entry_args: &[i64],
    art: &temen_snapshot::runtime::RuntimeArtifact,
    cfg: RunConfig,
    allow_idle: bool,
) -> Result<RestoredCut, temen_snapshot::runtime::RuntimeSnapshotError> {
    use temen_snapshot::runtime::RuntimeSnapshotError;

    let declared_log2 = engine.memory_size_log2();
    let declared_bytes = declared_log2.map_or(0, |l| 1u64 << l);
    let init_log2 = declared_log2.unwrap_or_else(|| {
        art.mapped_bytes
            .max(4096)
            .next_power_of_two()
            .trailing_zeros() as u8
    });
    let host_res_cap = cfg
        .reserved_size_log2
        .unwrap_or_else(temen_ir::default_reserved_log2)
        .max(init_log2);

    // 1. Cut-wide multi-dimension budget validation & reconciliation (`#3100`, `#3149`, `#3160`,
    //    `#3373`): derive true cut `mem` (growth + nested windows + animated providers + regions +
    //    pipe capacities + fibers) and `tasks` (root + live threads + nested domains) without
    //    trusting `TAG_BUDGETS` `used_*`.
    let cut_account = crate::durable::account_snapshot_cut(art, declared_bytes)?;
    let budgets = if art.budgets.is_empty() {
        Arc::new(BudgetTree::new(cfg.limits))
    } else {
        crate::durable::restore_budget_tree(&art.budgets, cfg.limits)?
    };
    budgets
        .ensure_min_root_usage(cut_account.min_root_mem, cut_account.min_root_tasks)
        .map_err(RuntimeSnapshotError::BudgetRefused)?;

    let host_jit_grant: Option<JitGrantConfig> =
        cfg.initial_grants.iter().find_map(|g| match g.kind {
            crate::GrantKind::Jit(c) => Some(c),
            _ => None,
        });

    let mode = cfg.mode;
    let external_wake = cfg.external_wake || grants_have_live_offer(&cfg.initial_grants);
    let runtime = Runtime::new_with_budgets(Arc::clone(&budgets), mode, external_wake);
    if cfg.observe_domains {
        runtime.enable_observer();
    }
    let root_domain_id = runtime.alloc_domain_id();
    runtime.set_handoff(cfg.handoff);
    #[cfg(not(target_family = "wasm"))]
    if let Some(d) = cfg.freeze_drain_timeout {
        runtime.set_freeze_drain_timeout_ms(d.as_millis().min(u128::from(u64::MAX)) as u64);
    }
    if let Some(f) = cfg.child_window.clone() {
        runtime.set_child_window(f);
    }
    runtime.set_child_window_contexts(cfg.child_window_contexts);
    if let Some(f) = cfg.region_factory.clone() {
        runtime.set_region_factory(f);
    }
    if let Some(c) = cfg.code_cache.clone() {
        runtime.set_code_cache(c);
    }
    if let Some(hub) = cfg.declared_caps.clone() {
        runtime.set_declared_caps(hub);
    }
    if let Some(vc) = cfg.virtual_clock.clone() {
        runtime.set_virtual_clock(vc);
    }

    let mut host_has_module_loader = false;
    let mut host_modules: HashMap<[u8; 32], Engine> = HashMap::new();
    let mut host_pic_libs: HashMap<[u8; 32], crate::pic_link::CompiledLibrary> = HashMap::new();
    let mut host_pic_progs: HashMap<[u8; 32], Arc<crate::pic_link::LinkedProgram>> = HashMap::new();
    for g in &cfg.initial_grants {
        let mut kind = &g.kind;
        while let crate::powerbox::GrantKind::WithTrust { inner, .. } = kind {
            kind = inner;
        }
        match kind {
            crate::powerbox::GrantKind::ModuleLoader => {
                host_has_module_loader = true;
            }
            crate::powerbox::GrantKind::Module(mod_eng) => {
                if let Some(m) = mod_eng.source_module() {
                    host_modules.insert(crate::durable::module_digest(m), mod_eng.clone());
                }
            }
            crate::powerbox::GrantKind::CompiledLibrary(lib) => {
                host_pic_libs.insert(lib.digest(), lib.clone());
            }
            crate::powerbox::GrantKind::LinkedProgram(prog) => {
                host_pic_progs.insert(prog.digest(), Arc::clone(prog));
            }
            _ => {}
        }
    }

    // Materialize the restoring host's `initial_grants` once so both root powerbox seeding and
    // cut-wide `ExternalOffer` structural superset matching share the exact same live entries.
    let mut root_grants: Vec<(String, crate::powerbox::CapEntry)> =
        Vec::with_capacity(cfg.initial_grants.len());
    let mut host_external_grants: HashMap<String, crate::powerbox::CapEntry> = HashMap::new();
    {
        let mut pipes = HashMap::new();
        for g in &cfg.initial_grants {
            let start = root_grants.len();
            materialize_grant(
                &runtime,
                BudgetId::ROOT,
                g,
                &cfg,
                &mut pipes,
                &mut root_grants,
            )
            .map_err(|_| RuntimeSnapshotError::Malformed("failed to materialize thaw grant"))?;
            for (g_name, entry) in &root_grants[start..] {
                host_external_grants.insert(g_name.clone(), entry.clone());
            }
        }
        for (alias, target) in &cfg.grant_aliases {
            if !host_external_grants.contains_key(alias) {
                if let Some(ent) = host_external_grants.get(target).cloned() {
                    host_external_grants.insert(alias.clone(), ent);
                }
            }
        }
    }

    // Reconstruct cut-internal `RuntimeSharedRegion`s once at depth 0 before restoring any
    // `AnimatedProvider`s, root, children, or twins so all share the exact same live `Arc`s.
    let mut live_regions = Vec::with_capacity(art.regions.len());
    for r in &art.regions {
        let rid = runtime.alloc_region_id();
        let space = runtime.alloc_shared_mem_space();
        let created =
            crate::region::RuntimeSharedRegion::from_bytes(&r.bytes, rid, space, false)
                .map_err(|_| RuntimeSnapshotError::Malformed("failed to allocate thawed region"))?;
        if r.sealed_write {
            created.seal_write_for_restore();
        }
        live_regions.push(created);
    }

    let mut cut = ThawCutContext {
        runtime,
        budgets,
        host_res_cap,
        live_regions,
        region_snaps: art.regions.clone(),
        pipes_by_id: HashMap::new(),
        mode,
        fuel_chunk: cfg.fuel_chunk,
        quantum: cfg.quantum,
        hooks: cfg.hooks.clone(),
        caps: Arc::clone(&cfg.caps),
        host_jit_grant,
        host_has_module_loader,
        host_modules,
        host_pic_libs,
        host_pic_progs,
        host_external_grants,
        domains: Vec::new(),
        domain_ctxs: Vec::new(),
        deferred_live_offers: Vec::new(),
        deferred_pending_svc_reqs: Vec::new(),
        deferred_serve_handlers: Vec::new(),
        deferred_pending_calls: Vec::new(),
        deferred_pending_passive: Vec::new(),
        deferred_initial_svc_requests: Vec::new(),
        domains_to_bind: Vec::new(),
        root_domain_id: Some(root_domain_id),
        attestation: cfg.attestation,
        on_domain_created: cfg.on_domain_created.clone(),
        external_region: cfg.external_region.clone(),
        budget_remap: None,
    };

    let root_digest = cfg
        .module_digest
        .or_else(|| (art.module_digest != [0u8; 32]).then_some(art.module_digest))
        .unwrap_or([0u8; 32]);

    // Phase 1: Recursively build root + live detached children + live fork twins in DFS pre-order
    // (`cut.domains[0..active_domain_count]`).
    let restored = restore_domain_from_artifact(
        engine.clone(),
        entry_func,
        entry_args,
        art,
        BudgetId::ROOT,
        0,
        allow_idle,
        &mut cut,
        Some(cfg),
        Some(root_grants),
    )?;

    finalize_thaw_cut(&mut cut, &engine, root_digest, art)?;
    Ok(restored)
}

/// Thaw a canonical `v66` snapshot artifact as a new §14 child domain inside `parent`'s existing
/// `Runtime` and `BudgetTree` (`Instantiator` op 8 `thaw_child`, `#3548`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn restore_child_from_artifact(
    parent: &Arc<DomainWorld>,
    child_engine: Engine,
    child_digest: [u8; 32],
    child_budget: BudgetId,
    child_grants: Vec<(String, crate::powerbox::CapEntry)>,
    art: &temen_snapshot::runtime::RuntimeArtifact,
) -> Result<RestoredCut, temen_snapshot::runtime::RuntimeSnapshotError> {
    use temen_snapshot::runtime::RuntimeSnapshotError;

    if art.delta_base.is_some() {
        return Err(RuntimeSnapshotError::Malformed(
            "delta artifact must be materialized before thaw_child",
        ));
    }

    let declared_log2 = child_engine.memory_size_log2();
    let declared_bytes = declared_log2.map_or(0, |l| 1u64 << l);
    let init_log2 = declared_log2.unwrap_or_else(|| {
        art.mapped_bytes
            .max(4096)
            .next_power_of_two()
            .trailing_zeros() as u8
    });
    let host_res_cap = temen_ir::default_reserved_log2().max(init_log2);

    // Validate cut-wide resources against the child's allocated budget subtree fail-closed.
    let cut_account = crate::durable::account_snapshot_cut(art, declared_bytes)?;
    let mut budget_remap: HashMap<u32, BudgetId> = HashMap::new();
    budget_remap.insert(0, child_budget);
    // Split any child sub-budget nodes recorded inside the artifact beneath `child_budget`,
    // clamped to `child_budget`'s ceilings (Invariant #3).
    if !art.budgets.is_empty() {
        let mut sorted: Vec<&temen_snapshot::runtime::BudgetNodeSnap> =
            art.budgets.iter().collect();
        sorted.sort_by_key(|n| n.id);
        for node in sorted {
            if node.id == 0 {
                continue;
            }
            let Some(parent_snap_id) = node.parent else {
                return Err(RuntimeSnapshotError::Malformed(
                    "non-root budget node missing parent",
                ));
            };
            let Some(&live_parent) = budget_remap.get(&parent_snap_id) else {
                return Err(RuntimeSnapshotError::Malformed(
                    "budget parent node out of order",
                ));
            };
            let req_limits = temen_kernel::Limits {
                mem: node.mem_cap,
                fuel: node.fuel_cap,
                tasks: u64::from(node.spawn_cap),
                lanes: node.lane_cap,
            };
            let sub_id = parent.budgets.split(live_parent, req_limits).ok_or(
                RuntimeSnapshotError::BudgetRefused("sub-budget split refused"),
            )?;
            budget_remap.insert(node.id, sub_id);
        }
    }
    let charge_mem = cut_account.min_root_mem.saturating_add(declared_bytes);
    let charge_tasks = cut_account.min_root_tasks.max(1);
    if !parent.budgets.charge_mem(child_budget, charge_mem) {
        return Err(RuntimeSnapshotError::BudgetRefused(
            "child thaw exceeds memory budget",
        ));
    }
    if !parent.budgets.charge_tasks(child_budget, charge_tasks) {
        parent.budgets.refund_mem(child_budget, charge_mem);
        return Err(RuntimeSnapshotError::BudgetRefused(
            "child thaw exceeds tasks budget",
        ));
    }
    // Refund the pre-check immediately; `restore_domain_from_artifact` will charge the exact
    // real window/thread/region allocations as it builds them.
    parent.budgets.refund_mem(child_budget, charge_mem);
    parent.budgets.refund_tasks(child_budget, charge_tasks);

    let mut host_jit_grant: Option<JitGrantConfig> = None;
    let mut host_has_module_loader = false;
    let mut host_modules: HashMap<[u8; 32], Engine> = HashMap::new();
    let mut host_pic_libs: HashMap<[u8; 32], crate::pic_link::CompiledLibrary> = HashMap::new();
    let mut host_pic_progs: HashMap<[u8; 32], Arc<crate::pic_link::LinkedProgram>> = HashMap::new();
    let mut host_external_grants: HashMap<String, crate::powerbox::CapEntry> = HashMap::new();
    for (name, entry) in &child_grants {
        host_external_grants.insert(name.clone(), entry.clone());
        match &entry.kind {
            crate::powerbox::CapKind::Jit { config, .. } => {
                host_jit_grant = Some(*config);
            }
            crate::powerbox::CapKind::ModuleLoader => {
                host_has_module_loader = true;
            }
            crate::powerbox::CapKind::Code(crate::powerbox::CodeCap::Module { engine, .. }) => {
                if let Some(m) = engine.source_module() {
                    host_modules.insert(crate::durable::module_digest(m), engine.clone());
                }
            }
            crate::powerbox::CapKind::Code(crate::powerbox::CodeCap::CompiledLibrary(lib)) => {
                host_pic_libs.insert(lib.digest(), lib.clone());
            }
            crate::powerbox::CapKind::Code(crate::powerbox::CodeCap::LinkedProgram(prog)) => {
                host_pic_progs.insert(prog.digest(), Arc::clone(prog));
            }
            _ => {}
        }
    }

    let mut live_regions = Vec::with_capacity(art.regions.len());
    for r in &art.regions {
        let rid = parent.runtime.alloc_region_id();
        let space = parent.runtime.alloc_shared_mem_space();
        let created =
            crate::region::RuntimeSharedRegion::from_bytes(&r.bytes, rid, space, false)
                .map_err(|_| RuntimeSnapshotError::Malformed("failed to allocate thawed region"))?;
        if r.sealed_write {
            created.seal_write_for_restore();
        }
        live_regions.push(created);
    }

    let parent_att = parent.domain.attestation();
    let parent_freeze = parent.powerbox.lock_read().holds_freeze_authority();
    let child_att = temen_kernel::Attestation {
        tier: parent_att.tier,
        window_exposed: false,
        freeze_exposed: parent_freeze,
    };

    let mut cut = ThawCutContext {
        runtime: Arc::clone(&parent.runtime),
        budgets: Arc::clone(&parent.budgets),
        host_res_cap,
        live_regions,
        region_snaps: art.regions.clone(),
        pipes_by_id: HashMap::new(),
        mode: parent.runtime.mode,
        fuel_chunk: parent.fuel_chunk,
        quantum: parent.quantum,
        hooks: Arc::clone(parent.domain.hooks()),
        caps: Arc::clone(&parent.caps),
        host_jit_grant,
        host_has_module_loader,
        host_modules,
        host_pic_libs,
        host_pic_progs,
        host_external_grants,
        domains: Vec::new(),
        domain_ctxs: Vec::new(),
        deferred_live_offers: Vec::new(),
        deferred_pending_svc_reqs: Vec::new(),
        deferred_serve_handlers: Vec::new(),
        deferred_pending_calls: Vec::new(),
        deferred_pending_passive: Vec::new(),
        deferred_initial_svc_requests: Vec::new(),
        domains_to_bind: Vec::new(),
        root_domain_id: None,
        attestation: Some(child_att),
        on_domain_created: None,
        external_region: None,
        budget_remap: Some(budget_remap),
    };

    let entry_func = child_engine.child_entry_func();
    let entry_args = vec![0i64; child_engine.func_num_params(entry_func)];
    let restored = restore_domain_from_artifact(
        child_engine.clone(),
        entry_func,
        &entry_args,
        art,
        child_budget,
        1,
        false,
        &mut cut,
        None,
        Some(child_grants),
    )?;
    finalize_thaw_cut(&mut cut, &child_engine, child_digest, art)?;

    restored
        .world
        .keep_alive_on_root_return
        .store(true, Ordering::Release);
    restored
        .world
        .set_durable_run(Some(parent.is_durable_run()));
    restored
        .world
        .set_wasm_freeze_unwind(parent.wasm_freeze_unwind());

    Ok(restored)
}

/// Launch all restored root/thread/child/twin tasks of a child thawed via `Instantiator.thaw_child`
/// into `parent.runtime` (`#3548`).
pub(crate) fn launch_restored_child_cut(
    parent: &Arc<DomainWorld>,
    restored: RestoredCut,
) -> Result<(), temen_snapshot::runtime::RuntimeSnapshotError> {
    use temen_snapshot::runtime::RuntimeSnapshotError;
    let RestoredCut {
        world,
        root_task,
        coop_extra_tasks,
        pending_bc_threads,
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        pending_clif_threads,
        pending_live_children,
        pending_live_twins,
    } = restored;

    for (w, task) in pending_bc_threads {
        let os_guard = w
            .try_begin_os_spawn()
            .ok_or(RuntimeSnapshotError::Malformed(
                "os thread pool closed during child thaw",
            ))?;
        let carrier_guard = w.enter_spawned_carrier();
        let cid = CarrierId(w.next_carrier.fetch_add(1, Ordering::Relaxed));
        let win_id = w.foreign_window_id().map(|id| crate::SpawnWindow {
            id,
            hand_off: false,
        });
        let w_run = Arc::clone(&w);
        let jh = w
            .runtime
            .spawn_carrier(win_id, move || {
                let _carrier = carrier_guard;
                let _ = drive_parallel_task(&w_run, cid, task, None);
            })
            .map_err(|()| RuntimeSnapshotError::Malformed("failed to spawn thawed thread"))?;
        os_guard.commit(jh);
    }
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    for pt in pending_clif_threads {
        let os_guard = pt
            .world
            .try_begin_os_spawn()
            .ok_or(RuntimeSnapshotError::Malformed(
                "os thread pool closed during child thaw",
            ))?;
        let w = Arc::clone(&pt.world);
        let carrier_guard = pt.world.enter_spawned_carrier();
        let cid = CarrierId(pt.world.next_carrier.fetch_add(1, Ordering::Relaxed));
        let jh = std::thread::spawn(move || {
            let _carrier = carrier_guard;
            crate::cranelift::run_cranelift_resumed_thread(
                w,
                cid,
                pt.tctx,
                pt.tslot,
                pt.resumed_exec,
                pt.tls,
                None,
            );
        });
        os_guard.commit(crate::parallel::CarrierJoinHandle::Os(jh));
    }
    for (ch, task) in pending_live_children {
        launch_restored_single_child(parent, ch, task)?;
    }
    for (tw, task) in pending_live_twins {
        launch_restored_single_child(parent, tw, task)?;
    }

    // Launch the thawed child's own root task and any cooperative extra tasks.
    let is_clif = {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        {
            matches!(world.image().engine, Engine::Cranelift(_))
        }
        #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
        {
            false
        }
    };
    if let Some(rtask) = root_task {
        if is_clif || parent.runtime.mode == RunMode::Parallel {
            launch_restored_single_child(parent, Arc::clone(&world), rtask)?;
        } else {
            let mut inbox = parent
                .runtime
                .coop_inbox
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            inbox.push_back(CoopSpawn {
                world: Arc::clone(&world),
                exec: rtask.exec,
                tls: rtask.tls,
                entry: None,
                is_child_spawn: true,
                thread_info: None,
            });
            for (ew, et) in coop_extra_tasks {
                let thread_info = et.thread_slot.map(|s| (et.ctx, s));
                inbox.push_back(CoopSpawn {
                    world: ew,
                    exec: et.exec,
                    tls: et.tls,
                    entry: None,
                    is_child_spawn: thread_info.is_none(),
                    thread_info,
                });
            }
        }
    }
    Ok(())
}

fn launch_restored_single_child(
    parent: &Arc<DomainWorld>,
    ch: Arc<DomainWorld>,
    mut task: CarrierTask,
) -> Result<(), temen_snapshot::runtime::RuntimeSnapshotError> {
    use temen_snapshot::runtime::RuntimeSnapshotError;
    let child_lane = LaneGuard::acquire(&ch.budgets, ch.domain.budget).ok_or(
        RuntimeSnapshotError::BudgetRefused("no D66 lane available for thawed child"),
    )?;
    let carrier_guard = parent.enter_spawned_carrier();
    let child_id = ch.domain.id;
    let win_id = ch
        .foreign_window_id()
        .map(|id| crate::SpawnWindow { id, hand_off: true });
    let ch_run = Arc::clone(&ch);
    let jh = parent
        .runtime
        .spawn_carrier(win_id, move || {
            let _carrier = carrier_guard;
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            if matches!(ch_run.image().engine, Engine::Cranelift(_)) {
                let _ = crate::cranelift::run_cranelift_resumed_child_entry(
                    &ch_run,
                    task.exec,
                    task.tls,
                    Some(child_lane),
                );
                return;
            }
            let mut cur_lane = Some(child_lane);
            loop {
                let (exit, _, held_lane) = drive_parallel_task_keep_lane_ref(
                    &ch_run,
                    CarrierId(0),
                    &mut task,
                    cur_lane.take(),
                    None,
                );
                if ch_run.is_frame_freezing() {
                    drop(held_lane);
                    ch_run.propagate_freeze_to_children();
                    ch_run
                        .waits
                        .wake_domain(ch_run.domain.id, WakeReason::Freeze, false);
                    ch_run.join_all_os_threads();
                    if ch_run.quiesce_for_parent_freeze_and_wait() {
                        cur_lane = LaneGuard::acquire_blocking(
                            &ch_run.budgets,
                            ch_run.domain.budget,
                            || ch_run.domain.terminal_exit().is_some(),
                        );
                        continue;
                    }
                    return;
                }
                ch_run.complete_child_root_with_release(exit, || drop(held_lane));
                if ch_run.domain.terminal_exit().is_some() {
                    ch_run.join_all_os_threads();
                    ch_run.clear_fibers();
                }
                return;
            }
        })
        .map_err(|()| RuntimeSnapshotError::Malformed("failed to spawn thawed child carrier"))?;
    parent.runtime.push_child_domain_thread(child_id, jh);
    Ok(())
}

/// Shared Phase 1b + Phase 2 thaw wiring (passive domains, deferred `LiveOffer`s, import binding,
/// open `ServeQueue` RPCs, and parked `PendingPassiveCall`s), reused by both root
/// [`restore_cut_from_artifact`] and child [`restore_and_launch_child_from_artifact`] (Invariant 15).
fn finalize_thaw_cut(
    cut: &mut ThawCutContext,
    engine: &Engine,
    root_digest: [u8; 32],
    art: &temen_snapshot::runtime::RuntimeArtifact,
) -> Result<(), temen_snapshot::runtime::RuntimeSnapshotError> {
    use temen_snapshot::runtime::RuntimeSnapshotError;
    // Phase 1b: Restore cut-internal exclusive passive domains from `TAG_PASSIVE_DOMAINS` right
    // after active domains (`cut.domains[active_domain_count..]`, `#3375`).
    let passive_budget = cut.map_budget_id(0).unwrap_or(BudgetId::ROOT);
    for pd_snap in &art.passive_domains {
        let policy = crate::durable::offer_policy_from_u8(pd_snap.policy)?;
        let prov_engine = resolve_nested_engine(
            engine,
            root_digest,
            pd_snap.artifact.module_digest,
            pd_snap.module_ir.as_deref(),
        )?;
        let prov_restored = restore_domain_from_artifact(
            prov_engine,
            0,
            &[],
            &pd_snap.artifact,
            passive_budget,
            1,
            true,
            cut,
            None,
            None,
        )?;
        prov_restored.world.set_passive(policy);
    }

    // Phase 2: Wire all deferred cut-internal `LiveOffer` handles (active and passive) once
    // `cut.domains` is complete, then run `bind_imports_with_rules` on every domain (`#3373`, `#3375`).
    for def in std::mem::take(&mut cut.deferred_live_offers) {
        let target_world = cut.domains.get(def.target_domain_idx as usize).ok_or(
            RuntimeSnapshotError::Malformed("live offer target_domain_idx OOB"),
        )?;
        if def.inline_self
            && (def.owner_cut_idx != def.target_domain_idx as usize
                || target_world.passive.get().is_some())
        {
            return Err(RuntimeSnapshotError::Malformed(
                "inline_self live offer targets different or passive domain",
            ));
        }
        let entry = crate::powerbox::make_live_offer_entry_inner(
            &cut.runtime,
            target_world,
            def.export_idx,
            def.name.clone(),
            def.inline_self,
        )
        .map_err(|_| RuntimeSnapshotError::Malformed("live offer export_idx OOB"))?;
        let mut pb = def.owner_world.powerbox.lock_mut();
        pb.pin_exact(def.handle, entry, def.name.as_deref())
            .map_err(|_| RuntimeSnapshotError::Malformed("failed to pin live offer handle"))?;
        if def.inline_self {
            pb.self_export_handles.insert(def.export_idx, def.handle);
        }
    }
    for (w, rules, is_root) in std::mem::take(&mut cut.domains_to_bind) {
        let eng = w.engine();
        let mut pb = w.powerbox.lock_mut();
        if is_root {
            if pb.bind_imports_with_rules(&eng, &rules).is_err() {
                return Err(RuntimeSnapshotError::Malformed(
                    "failed to bind imports on thaw",
                ));
            }
        } else {
            let _ = pb.bind_imports_with_rules(&eng, &[]);
        }
    }

    // Phase 2a (`#3374`): Restore unread queued `ServeQueue` requests and active `ServeHandler`s
    // once all `cut.domains` exist with their restored `DomainId`s, recording every open
    // `(server_idx, call_id) -> (reply_waitable, SvcReplySlot)` for caller re-linking in Phase 2b.
    let mut restored_open_rpcs: HashMap<(u32, u64), (WaitableId, Arc<temen_kernel::SvcReplySlot>)> =
        HashMap::new();
    for (server_idx, req_snap) in std::mem::take(&mut cut.deferred_pending_svc_reqs) {
        let server_world = &cut.domains[server_idx];
        let caller_dom = match req_snap.caller_domain_idx {
            None => None,
            Some(c_idx) => Some(
                cut.domains
                    .get(c_idx as usize)
                    .ok_or(RuntimeSnapshotError::Malformed(
                        "pending_svc_req caller_domain_idx OOB",
                    ))?
                    .domain
                    .id,
            ),
        };
        let reply_w = cut.runtime.alloc_waitable();
        let reply_slot = server_world.serve.restore_queued(
            temen_kernel::CallId(req_snap.call_id),
            caller_dom,
            req_snap.export_idx,
            req_snap.op,
            req_snap.args,
            reply_w,
        );
        if req_snap.caller_domain_idx.is_some()
            && restored_open_rpcs
                .insert((server_idx as u32, req_snap.call_id), (reply_w, reply_slot))
                .is_some()
        {
            return Err(RuntimeSnapshotError::Malformed(
                "duplicate pending_svc_req call_id on thaw",
            ));
        }
    }
    for def in std::mem::take(&mut cut.deferred_serve_handlers) {
        let server_world = &cut.domains[def.server_idx];
        let caller_dom = match def.snap.caller_domain_idx {
            None => None,
            Some(c_idx) => Some(
                cut.domains
                    .get(c_idx as usize)
                    .ok_or(RuntimeSnapshotError::Malformed(
                        "serve_handler caller_domain_idx OOB",
                    ))?
                    .domain
                    .id,
            ),
        };
        let call_id = temen_kernel::CallId(def.snap.ticket);
        let reply_w = cut.runtime.alloc_waitable();
        let reply_slot = if !def.snap.replied {
            server_world
                .serve
                .restore_in_flight(call_id, caller_dom, reply_w)
        } else {
            temen_kernel::SvcReplySlot::new()
        };
        server_world
            .active_serve_reqs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                call_id,
                crate::powerbox::ActiveServeReq {
                    export_idx: def.snap.export_idx,
                    op: def.snap.op,
                    reply_waitable: reply_w,
                    reply_slot: Arc::clone(&reply_slot),
                    caller_domain: caller_dom,
                    replied: def.snap.replied,
                },
            );
        if !def.snap.replied
            && def.snap.caller_domain_idx.is_some()
            && restored_open_rpcs
                .insert(
                    (def.server_idx as u32, def.snap.ticket),
                    (reply_w, Arc::clone(&reply_slot)),
                )
                .is_some()
        {
            return Err(RuntimeSnapshotError::Malformed(
                "duplicate serve_handler call_id on thaw",
            ));
        }
        let ready_slot = WaitSlot::new();
        ready_slot.wake(WakeReason::Ready);
        let req = temen_kernel::SvcRequest {
            call_id,
            export_idx: def.snap.export_idx,
            op: def.snap.op,
            args: Vec::new(),
            reply_waitable: reply_w,
            reply_waits: None,
            reply: reply_slot,
            page_sink_id: None,
            caller_domain: caller_dom,
        };
        server_world
            .restored_serves
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(ParkedBytecodeServe {
                world: Arc::clone(server_world),
                req: Some(req),
                func_idx: def.snap.func_idx,
                tls: def.snap.tls,
                handler_ctx: def.handler_ctx,
                exec: Some(def.exec),
                key: WaitKey::Object(reply_w),
                slot: ready_slot,
                deadline: None,
                park_kind: ParkKind::Reexec,
            });
    }
    for (w, req) in std::mem::take(&mut cut.deferred_initial_svc_requests) {
        let reply_w = w.runtime.alloc_waitable();
        if let Ok((_, slot)) = w
            .serve
            .enqueue(&w.waits, req.export_idx, req.op, req.args, reply_w)
        {
            *req.reply_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(slot);
        }
    }

    // Phase 2b (`#3374`): Re-link caller-side `PendingLiveCall::AwaitingReply` onto the exact
    // restored server `SvcReplySlot`s (or pre-populated settled replies) and restore parked
    // `PendingAnimatedCall` frames against `cut.live_animated_providers`.
    for (caller_idx, pc) in std::mem::take(&mut cut.deferred_pending_calls) {
        let caller_world = &cut.domains[caller_idx];
        let caller_ctx = *cut.domain_ctxs[caller_idx].get(&pc.ctx_kind).ok_or(
            RuntimeSnapshotError::Malformed("pending_call ctx_kind missing restored context"),
        )?;
        let target_world = cut.domains.get(pc.target_domain_idx as usize).ok_or(
            RuntimeSnapshotError::Malformed("pending_call target_domain_idx OOB"),
        )?;
        let (reply_waitable, reply_slot) = match pc.settled_reply {
            None => restored_open_rpcs
                .remove(&(pc.target_domain_idx, pc.call_id))
                .ok_or(RuntimeSnapshotError::Malformed(
                    "pending_call target RPC missing on thaw",
                ))?,
            Some(settled) => {
                let rw = cut.runtime.alloc_waitable();
                let slot = temen_kernel::SvcReplySlot::new();
                let reply = match settled {
                    temen_snapshot::runtime::SettledSvcReplySnap::Ok(vals) => {
                        temen_kernel::SvcReply::Ok(vals)
                    }
                    temen_snapshot::runtime::SettledSvcReplySnap::Err(e) => {
                        temen_kernel::SvcReply::Err(e)
                    }
                    temen_snapshot::runtime::SettledSvcReplySnap::Trapped(code) => {
                        temen_kernel::SvcReply::Trapped(
                            Trap::from_code(code).unwrap_or(Trap::ThreadFault),
                        )
                    }
                };
                slot.set(reply);
                (rw, slot)
            }
        };
        caller_world
            .pending_live_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                caller_ctx,
                PendingLiveCall::AwaitingReply {
                    target_world: Arc::clone(target_world),
                    call_id: temen_kernel::CallId(pc.call_id),
                    reply_waitable,
                    reply_slot,
                },
            );
    }
    if !restored_open_rpcs.is_empty() {
        return Err(RuntimeSnapshotError::Malformed(
            "orphaned open serve request without caller pending_call on thaw",
        ));
    }
    for (caller_idx, pa) in std::mem::take(&mut cut.deferred_pending_passive) {
        let caller_world = &cut.domains[caller_idx];
        let caller_ctx = *cut.domain_ctxs[caller_idx].get(&pa.caller_ctx_kind).ok_or(
            RuntimeSnapshotError::Malformed(
                "pending_passive caller_ctx_kind missing restored context",
            ),
        )?;
        let target_world = cut.domains.get(pa.target_domain_idx as usize).ok_or(
            RuntimeSnapshotError::Malformed("pending_passive target_domain_idx OOB"),
        )?;
        if target_world.passive.get().is_none() {
            return Err(RuntimeSnapshotError::Malformed(
                "pending_passive target_domain_idx does not refer to a passive domain",
            ));
        }
        let Some((bc_code, bc_table)) = target_world.thaw_bytecode_code_and_table() else {
            return Err(RuntimeSnapshotError::Malformed(
                "passive domain lacks bytecode code for FrameSnap thaw",
            ));
        };
        let exec = ExecState::restore_frames(
            bc_code.as_ref(),
            bc_table.as_deref(),
            &pa.frames,
            temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
        )
        .map_err(|_| RuntimeSnapshotError::Malformed("invalid pending_passive frames"))?;
        caller_world
            .pending_passive
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                caller_ctx,
                PendingPassiveCall {
                    target: Arc::clone(target_world),
                    exec,
                    key: WaitKey::Object(caller_world.serve.inbox_waitable()),
                    park_kind: InlineParkKind::Reexec,
                },
            );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn restore_domain_from_artifact(
    engine: Engine,
    _entry_func: u32,
    _entry_args: &[i64],
    art: &temen_snapshot::runtime::RuntimeArtifact,
    budget_id: BudgetId,
    depth: usize,
    allow_idle: bool,
    cut: &mut ThawCutContext,
    root_cfg: Option<RunConfig>,
    root_grants: Option<Vec<(String, crate::powerbox::CapEntry)>>,
) -> Result<RestoredCut, temen_snapshot::runtime::RuntimeSnapshotError> {
    use temen_snapshot::runtime::{ContextFramesKind, PageSnapState, RuntimeSnapshotError};

    if depth > temen_snapshot::runtime::MAX_DETACHED_DEPTH {
        return Err(RuntimeSnapshotError::DepthExceeded);
    }

    let engine = if let Some(dp) = art.demand_pager {
        if depth == 0 || dp.demand_limit == 0 || dp.demand_limit > art.mapped_bytes {
            return Err(RuntimeSnapshotError::Malformed(
                "invalid demand_pager in snapshot",
            ));
        }
        engine
            .compile_demand_paged(Some(cut.runtime.code_cache().as_ref()), None)
            .map_err(|_| {
                RuntimeSnapshotError::Malformed("failed to compile demand-paged engine for thaw")
            })?
    } else {
        engine
    };

    let use_frames = art.has_frames();
    if !use_frames {
        // Without `TAG_FRAMES`: valid only for idle domains (e.g. `DomainSession::freeze_idle()`).
        if !allow_idle
            || !art.fibers.is_empty()
            || !art.serve_handlers.is_empty()
            || art.threads.iter().any(|t| t.completed.is_none())
        {
            return Err(RuntimeSnapshotError::Malformed(
                "snapshot missing TAG_FRAMES",
            ));
        }
    }

    // 0b. Bound window reservation against the restoring host's policy (`#3159`, `#3034`):
    //     never allow an untrusted artifact to widen `res_log2` past the host's reservation cap.
    let declared_log2 = engine.memory_size_log2();
    let init_log2 = declared_log2.unwrap_or_else(|| {
        art.mapped_bytes
            .max(4096)
            .next_power_of_two()
            .trailing_zeros() as u8
    });
    let host_res_cap = cut.host_res_cap.max(init_log2);
    let mapped_log2 = if art.mapped_bytes == 0 {
        init_log2
    } else {
        art.mapped_bytes
            .max(4096)
            .next_power_of_two()
            .trailing_zeros() as u8
    };
    if art.reserved_log2 > host_res_cap || mapped_log2 > host_res_cap {
        return Err(RuntimeSnapshotError::BudgetRefused(
            "snapshot reservation exceeds restoring host cap",
        ));
    }
    if art.mapped_bytes > 0 && art.mapped_bytes > (1u64 << host_res_cap) {
        return Err(RuntimeSnapshotError::BudgetRefused(
            "snapshot mapped_bytes exceeds restoring host reservation",
        ));
    }
    let res_log2 = art
        .reserved_log2
        .max(init_log2)
        .max(mapped_log2)
        .min(host_res_cap);

    // 1a. Validate §22 Guest-JIT authority against the restoring host's `GrantKind::Jit` (`#3096` A1).
    let art_has_jit = art.jit_table_log2 > 0
        || !art.jit_tables.is_empty()
        || art.handles.iter().any(|h| {
            matches!(
                h.kind,
                temen_snapshot::runtime::DurableHandleKind::Jit { .. }
                    | temen_snapshot::runtime::DurableHandleKind::JitCode { .. }
            )
        });
    #[cfg_attr(
        not(all(feature = "cranelift", not(target_family = "wasm"))),
        allow(unused_mut)
    )]
    let mut restored_jit = if art_has_jit {
        let grant = cut
            .host_jit_grant
            .ok_or(RuntimeSnapshotError::BudgetRefused(
                "snapshot carries guest-JIT state without host Jit grant",
            ))?;
        Some(DomainJitState::restore_from_snapshot(
            &engine,
            art.jit_table_log2,
            &art.jit_tables,
            Some(grant),
        )?)
    } else {
        None
    };

    // For `use_frames`, obtain the bytecode `Code` + optional §22 `BytecodeFnTable` used to
    // pre-validate and restore every `ContextFramesSnap` (directly for `Engine::Bytecode`, or
    // compiled once from `source_module` + mirrored JIT units for `Engine::Cranelift`, `#3319`).
    let (thaw_frame_code, thaw_frame_table): (
        Option<Arc<temen_bytecode::Code>>,
        Option<Arc<BytecodeFnTable>>,
    ) = if use_frames {
        match &engine {
            Engine::Bytecode(c) => (
                Some(Arc::clone(c)),
                restored_jit
                    .as_ref()
                    .and_then(|j| j.bytecode_fn_table.as_ref().map(Arc::clone)),
            ),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(compiled) => {
                let src =
                    compiled
                        .source_module
                        .as_ref()
                        .ok_or(RuntimeSnapshotError::Malformed(
                            "Cranelift module lacks verified source IR for FrameSnap thaw",
                        ))?;
                let bc = Arc::new(temen_bytecode::compile_module(src).map_err(|_| {
                    RuntimeSnapshotError::Malformed(
                        "failed to compile Cranelift source IR to bytecode for FrameSnap thaw",
                    )
                })?);
                let tbl = restored_jit
                    .as_mut()
                    .and_then(|j| j.ensure_thaw_bytecode_fn_table(&bc));
                (Some(bc), tbl)
            }
        }
    } else {
        (None, None)
    };

    // Index `TAG_FRAMES` by context kind and pre-validate EVERY context, `FrameSnap`, entry
    // signature, and handle slot BEFORE allocating memory or spawning threads (`#3034`, `#3342`).
    let mut frames_map: HashMap<ContextFramesKind, &temen_snapshot::runtime::ContextFramesSnap> =
        HashMap::with_capacity(art.context_frames.len());
    for cf in &art.context_frames {
        if frames_map.insert(cf.kind, cf).is_some() {
            return Err(RuntimeSnapshotError::Malformed(
                "duplicate ContextFramesKind entry",
            ));
        }
        let want_fiber = matches!(cf.kind, ContextFramesKind::Fiber(_));
        if cf.is_fiber != want_fiber {
            return Err(RuntimeSnapshotError::Malformed(
                "ContextFramesSnap is_fiber flag disagrees with kind",
            ));
        }
    }
    let mut matched_frames = 0usize;
    let mut prevalidated_root_exec: Option<ExecState> = None;
    let mut prevalidated_thread_execs: HashMap<u32, ExecState> = HashMap::new();
    let mut prevalidated_fiber_execs: HashMap<u32, ExecState> = HashMap::new();
    let mut prevalidated_serve_execs: HashMap<u64, ExecState> = HashMap::new();
    {
        let fiber_entry_valid = |entry: u32| -> bool {
            match &engine {
                Engine::Bytecode(code) => {
                    if let Some(tbl) = restored_jit
                        .as_ref()
                        .and_then(|j| j.bytecode_fn_table.as_ref())
                    {
                        tbl.resolve_slot(entry).is_some_and(|(uc, _, fidx)| {
                            uc.funcs
                                .get(fidx as usize)
                                .is_some_and(|f| f.type_id == TypeId::fiber_entry())
                        })
                    } else {
                        code.funcs
                            .get(entry as usize)
                            .is_some_and(|f| f.type_id == TypeId::fiber_entry())
                    }
                }
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                Engine::Cranelift(compiled) => {
                    if let Some(tbl) = restored_jit
                        .as_ref()
                        .and_then(|j| j.kernel_fn_table.as_ref())
                    {
                        tbl.resolve_slot_with_got(entry)
                            .and_then(|(c, fidx, _)| c.func_type_id(fidx))
                            .is_some_and(|tid| tid == TypeId::fiber_entry())
                    } else {
                        compiled
                            .func_type_id(entry)
                            .is_some_and(|tid| tid == TypeId::fiber_entry())
                    }
                }
            }
        };
        let restore_one_frame =
            |cf: &temen_snapshot::runtime::ContextFramesSnap| -> Result<ExecState, RuntimeSnapshotError> {
                let code = thaw_frame_code.as_deref().ok_or(RuntimeSnapshotError::Malformed(
                    "FrameSnap thaw missing bytecode code",
                ))?;
                ExecState::restore_frames(
                    code,
                    thaw_frame_table.as_deref(),
                    cf,
                    temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
                )
                .map_err(RuntimeSnapshotError::Malformed)
            };

        if use_frames {
            if let Some(&root_cf) = frames_map.get(&ContextFramesKind::Root) {
                matched_frames += 1;
                prevalidated_root_exec = Some(restore_one_frame(root_cf)?);
            } else if !allow_idle {
                return Err(RuntimeSnapshotError::Malformed(
                    "TAG_FRAMES snapshot missing Root frames",
                ));
            }
        }

        let mut seen_fiber_slots = std::collections::HashSet::new();
        for f in &art.fibers {
            if f.slot >= temen_snapshot::runtime::MAX_FIBER_SLOTS
                || !seen_fiber_slots.insert(f.slot)
            {
                return Err(RuntimeSnapshotError::Malformed(
                    "invalid or duplicate fiber slot",
                ));
            }
            if !fiber_entry_valid(f.entry_func) {
                return Err(RuntimeSnapshotError::Malformed(
                    "invalid thawed fiber entry function",
                ));
            }
            let cf = frames_map.get(&ContextFramesKind::Fiber(f.slot)).ok_or(
                RuntimeSnapshotError::Malformed("live fiber missing TAG_FRAMES entry"),
            )?;
            matched_frames += 1;
            prevalidated_fiber_execs.insert(f.slot, restore_one_frame(cf)?);
        }
        let mut seen_serve_tickets = std::collections::HashSet::new();
        for h in &art.serve_handlers {
            if !seen_serve_tickets.insert(h.ticket) {
                return Err(RuntimeSnapshotError::Malformed(
                    "duplicate serve handler ticket",
                ));
            }
            let handler_ok = match &engine {
                Engine::Bytecode(c) => c.funcs.get(h.func_idx as usize).is_some(),
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                Engine::Cranelift(c) => c.func_num_params(h.func_idx).is_some(),
            };
            if !handler_ok {
                return Err(RuntimeSnapshotError::Malformed(
                    "invalid thawed serve handler function",
                ));
            }
            let cf = frames_map
                .get(&ContextFramesKind::ServeHandler(h.ticket))
                .ok_or(RuntimeSnapshotError::Malformed(
                    "live serve_handler missing TAG_FRAMES entry",
                ))?;
            matched_frames += 1;
            prevalidated_serve_execs.insert(h.ticket, restore_one_frame(cf)?);
        }
        let mut seen_thread_slots = std::collections::HashSet::new();
        for t in &art.threads {
            let thandle = t.ctx_id as i32;
            if thandle < 0 {
                return Err(RuntimeSnapshotError::Malformed("negative thread handle"));
            }
            let tslot = temen_ir::handles::slot_of(thandle);
            if !seen_thread_slots.insert(tslot) {
                return Err(RuntimeSnapshotError::Malformed(
                    "duplicate thread table slot",
                ));
            }
            if t.completed.is_none() {
                if !fiber_entry_valid(t.entry_func) {
                    return Err(RuntimeSnapshotError::Malformed(
                        "invalid thawed thread entry function",
                    ));
                }
                let cf = frames_map.get(&ContextFramesKind::Thread(t.ctx_id)).ok_or(
                    RuntimeSnapshotError::Malformed("live thread missing TAG_FRAMES entry"),
                )?;
                matched_frames += 1;
                prevalidated_thread_execs.insert(t.ctx_id, restore_one_frame(cf)?);
            }
        }
        if matched_frames != frames_map.len() {
            return Err(RuntimeSnapshotError::Malformed(
                "orphaned ContextFramesKind entry in TAG_FRAMES",
            ));
        }
        for ch in &art.detached_children {
            let needs_thread_slot = ch.completed.is_some()
                || (ch.artifact.is_some() && temen_ir::handles::generation_of(ch.child_handle) > 0);
            if needs_thread_slot {
                if ch.child_handle < 0 {
                    return Err(RuntimeSnapshotError::Malformed("negative child handle"));
                }
                let cslot = temen_ir::handles::slot_of(ch.child_handle);
                if !seen_thread_slots.insert(cslot) {
                    return Err(RuntimeSnapshotError::Malformed(
                        "duplicate child/thread table slot",
                    ));
                }
            }
        }
        for dh in &art.handles {
            if let temen_snapshot::runtime::DurableHandleKind::Budget { budget_id } = dh.kind {
                if cut.map_budget_id(budget_id).is_none() {
                    return Err(RuntimeSnapshotError::Malformed("handle budget_id OOB"));
                }
            }
        }
    }

    // 1c. Reuse cut-wide `RuntimeSharedRegion`s built in Phase 0 and deduplicate `PipeState`s by
    //     non-zero `id` across the cut (`#3098`).
    let live_regions = &cut.live_regions;
    let mut live_pipes: Vec<Arc<crate::region::PipeState>> = Vec::with_capacity(art.pipes.len());
    for p in &art.pipes {
        if p.buffered.len() > p.cap as usize {
            return Err(RuntimeSnapshotError::Malformed(
                "pipe buffered bytes exceed capacity",
            ));
        }
        let pipe = if p.id != 0 {
            if let Some(existing) = cut.pipes_by_id.get(&p.id) {
                Arc::clone(existing)
            } else {
                let pid = cut.runtime.alloc_pipe_id();
                let created = crate::region::PipeState::new_for_restore(
                    pid,
                    p.cap as usize,
                    cut.runtime.alloc_waitable(),
                    cut.runtime.alloc_waitable(),
                    Arc::clone(&cut.runtime.waits),
                    &p.buffered,
                );
                cut.pipes_by_id.insert(p.id, Arc::clone(&created));
                created
            }
        } else {
            let pid = cut.runtime.alloc_pipe_id();
            crate::region::PipeState::new_for_restore(
                pid,
                p.cap as usize,
                cut.runtime.alloc_waitable(),
                cut.runtime.alloc_waitable(),
                Arc::clone(&cut.runtime.waits),
                &p.buffered,
            )
        };
        live_pipes.push(pipe);
    }

    // 2. Seed initial grants (for root), merge captured durable handles (pinning `ExternalOffer` /
    //    `AnimatedOffer` and deferring cut-internal `LiveOffer` to Phase 2).
    let mut initial_svc_requests = Vec::new();
    let mut import_slot_rules = Vec::new();
    let cfg_digest = root_cfg.as_ref().and_then(|c| c.module_digest);
    let seed_grants = |pb: &mut Powerbox,
                       grants: Vec<(String, crate::powerbox::CapEntry)>|
     -> Result<(), RuntimeSnapshotError> {
        let grant_names: HashSet<&str> = grants.iter().map(|(n, _)| n.as_str()).collect();
        let mut handled_offer_names: HashSet<&str> = HashSet::new();
        let mut reserved_slots: HashSet<usize> = HashSet::new();
        for dh in &art.handles {
            let is_offer = matches!(
                dh.kind,
                temen_snapshot::runtime::DurableHandleKind::ExternalOffer { .. }
                    | temen_snapshot::runtime::DurableHandleKind::LiveOffer { .. }
                    | temen_snapshot::runtime::DurableHandleKind::RevokedOffer { .. }
            );
            let is_spent = matches!(dh.kind, temen_snapshot::runtime::DurableHandleKind::Spent);
            if is_offer {
                if let Some(ref n) = dh.name {
                    handled_offer_names.insert(n.as_str());
                }
                if dh.handle >= 0 {
                    reserved_slots.insert(temen_ir::handles::slot_of(dh.handle));
                }
            } else if is_spent {
                if dh.handle >= 0 {
                    reserved_slots.insert(temen_ir::handles::slot_of(dh.handle));
                }
            } else if dh.handle >= 0 && dh.name.as_deref().is_none_or(|n| !grant_names.contains(n))
            {
                reserved_slots.insert(temen_ir::handles::slot_of(dh.handle));
            }
        }
        for (name, entry) in grants {
            if handled_offer_names.contains(name.as_str()) {
                continue;
            }
            pb.insert_avoiding(entry, Some(&name), &reserved_slots)
                .map_err(|_| RuntimeSnapshotError::Malformed("failed to insert thaw grant"))?;
        }
        Ok(())
    };
    let mut powerbox = if let Some(mut cfg) = root_cfg {
        initial_svc_requests = std::mem::take(&mut cfg.initial_svc_requests);
        import_slot_rules = cfg.import_slot_rules.clone();
        let grants = root_grants.unwrap_or_default();
        let mut pb = if cfg.initial_slot_generations.is_empty() {
            Powerbox::new(engine.imports().len())
        } else {
            Powerbox::from_generations(engine.imports().len(), &cfg.initial_slot_generations)
        };
        if !cfg.initial_slot_generations.is_empty() && cfg.initial_grant_slots.len() == grants.len()
        {
            for ((name, entry), &slot) in grants.into_iter().zip(cfg.initial_grant_slots.iter()) {
                pb.pin_at(slot as usize, entry, Some(&name))
                    .map_err(|_| RuntimeSnapshotError::Malformed("failed to pin thaw grant"))?;
            }
        } else {
            seed_grants(&mut pb, grants)?;
        }
        pb.apply_aliases(&cfg.grant_aliases);
        pb
    } else if let Some(grants) = root_grants {
        let mut pb = Powerbox::new(engine.imports().len());
        seed_grants(&mut pb, grants)?;
        pb.apply_aliases(&[("memory".to_string(), "addrspace".to_string())]);
        pb
    } else {
        Powerbox::new(engine.imports().len())
    };
    let mut local_deferred_live_offers: Vec<(i32, Option<String>, u32, u32, bool)> = Vec::new();
    for dh in &art.handles {
        match &dh.kind {
            temen_snapshot::runtime::DurableHandleKind::ExternalOffer { ops } => {
                let name = dh.name.as_deref().filter(|s| !s.is_empty()).ok_or(
                    RuntimeSnapshotError::Malformed("unnamed external offer handle"),
                )?;
                let host_entry =
                    cut.host_external_grants
                        .get(name)
                        .ok_or(RuntimeSnapshotError::Malformed(
                            "missing external offer grant on thaw",
                        ))?;
                if crate::powerbox::entry_covers_ops(host_entry, ops).is_none() {
                    return Err(RuntimeSnapshotError::Malformed(
                        "external offer interface mismatch on thaw",
                    ));
                }
                let mut cloned = host_entry.clone();
                cloned.label = Some(name.to_string());
                powerbox
                    .pin_exact(dh.handle, cloned, Some(name))
                    .map_err(|_| {
                        RuntimeSnapshotError::Malformed("failed to pin external offer handle")
                    })?;
                continue;
            }
            temen_snapshot::runtime::DurableHandleKind::LiveOffer {
                target_domain_idx,
                export_idx,
                inline_self,
            } => {
                local_deferred_live_offers.push((
                    dh.handle,
                    dh.name.clone(),
                    *target_domain_idx,
                    *export_idx,
                    *inline_self,
                ));
                continue;
            }
            temen_snapshot::runtime::DurableHandleKind::RevokedOffer { ops } => {
                let type_id = cut.runtime.intern_iface(ops);
                let entry = crate::powerbox::CapEntry {
                    type_id,
                    label: dh.name.clone(),
                    kind: crate::powerbox::CapKind::RevokedOffer(Arc::from(ops.as_slice())),
                    trust: temen_kernel::trust::TrustLabel::Untrusted,
                };
                powerbox
                    .pin_exact(dh.handle, entry, dh.name.as_deref())
                    .map_err(|_| {
                        RuntimeSnapshotError::Malformed("failed to pin revoked offer handle")
                    })?;
                continue;
            }
            temen_snapshot::runtime::DurableHandleKind::Spent => {
                powerbox.mark_spent(dh.handle);
                continue;
            }
            _ => {}
        }

        let (type_id, kind) = match &dh.kind {
            temen_snapshot::runtime::DurableHandleKind::AddressSpace { base, size } => (
                temen_ir::cap_id::ADDRESS_SPACE,
                crate::powerbox::CapKind::AddressSpace {
                    base: *base,
                    size: *size,
                },
            ),
            temen_snapshot::runtime::DurableHandleKind::SharedRegion {
                region_idx,
                writable,
            } => {
                let reg = live_regions
                    .get(*region_idx as usize)
                    .ok_or(RuntimeSnapshotError::Malformed("handle region_idx OOB"))?;
                (
                    temen_ir::cap_id::SHARED_REGION,
                    crate::powerbox::CapKind::SharedRegion {
                        region: Arc::clone(reg),
                        writable: *writable,
                    },
                )
            }
            temen_snapshot::runtime::DurableHandleKind::RegionPost {
                region_idx,
                off,
                badge,
            } => {
                let reg = live_regions
                    .get(*region_idx as usize)
                    .ok_or(RuntimeSnapshotError::Malformed("post region_idx OOB"))?;
                if !reg.post_fits(u64::from(*off)) {
                    return Err(RuntimeSnapshotError::Malformed("post out of region bounds"));
                }
                let lease = reg
                    .acquire_post_lease()
                    .map_err(|_| RuntimeSnapshotError::Malformed("region post on sealed region"))?;
                (
                    temen_ir::cap_id::POST,
                    crate::powerbox::CapKind::RegionPost {
                        region: Arc::clone(reg),
                        off: *off,
                        badge: *badge,
                        lease,
                    },
                )
            }
            temen_snapshot::runtime::DurableHandleKind::FreezeAuthority => (
                temen_ir::cap_id::FREEZE_AUTHORITY,
                crate::powerbox::CapKind::FreezeAuthority,
            ),
            temen_snapshot::runtime::DurableHandleKind::Budget { budget_id } => {
                let live_bid = cut
                    .map_budget_id(*budget_id)
                    .ok_or(RuntimeSnapshotError::Malformed("handle budget_id OOB"))?;
                let bref = BudgetTree::hold(&cut.budgets, live_bid)
                    .ok_or(RuntimeSnapshotError::Malformed("handle budget_id OOB"))?;
                (
                    temen_ir::cap_id::BUDGET,
                    crate::powerbox::CapKind::Budget(bref),
                )
            }
            temen_snapshot::runtime::DurableHandleKind::PipeEnd { pipe_idx, is_write } => {
                let pipe = live_pipes
                    .get(*pipe_idx as usize)
                    .ok_or(RuntimeSnapshotError::Malformed("handle pipe_idx OOB"))?;
                (
                    temen_ir::cap_id::STREAM,
                    crate::powerbox::CapKind::PipeEnd(crate::region::PipeEndHandle::new(
                        Arc::clone(pipe),
                        *is_write,
                    )),
                )
            }
            temen_snapshot::runtime::DurableHandleKind::Jit { table_idx } => {
                let rtbl = restored_jit
                    .as_ref()
                    .and_then(|j| j.tables.get(*table_idx as usize))
                    .ok_or(RuntimeSnapshotError::Malformed("jit handle table_idx OOB"))?;
                // Use the host-attenuated table config from `restored_jit`, never raw `art` (`#3096`).
                let config = JitGrantConfig::new(art.jit_table_log2)
                    .with_durable_mode(rtbl.durable_mode)
                    .with_quota(rtbl.units_left, rtbl.bytes_left)
                    .with_hosts_threads(rtbl.hosts_threads);
                (
                    temen_ir::cap_id::JIT,
                    crate::powerbox::CapKind::Jit {
                        table_idx: *table_idx,
                        config,
                    },
                )
            }
            temen_snapshot::runtime::DurableHandleKind::JitCode {
                table_idx,
                unit_idx,
            } => {
                let tsnap = art.jit_tables.get(*table_idx as usize).ok_or(
                    RuntimeSnapshotError::Malformed("jit_code handle table_idx OOB"),
                )?;
                if (*unit_idx as usize) >= tsnap.units.len() {
                    return Err(RuntimeSnapshotError::Malformed(
                        "jit_code handle unit_idx OOB",
                    ));
                }
                (
                    temen_ir::cap_id::CODE,
                    crate::powerbox::CapKind::Code(crate::powerbox::CodeCap::JitUnit {
                        table_idx: *table_idx,
                        unit_idx: *unit_idx,
                    }),
                )
            }
            temen_snapshot::runtime::DurableHandleKind::ModuleLoader => {
                if !cut.host_has_module_loader {
                    return Err(RuntimeSnapshotError::Malformed(
                        "missing ModuleLoader grant on thaw",
                    ));
                }
                (
                    temen_ir::cap_id::MODULE_LOADER,
                    crate::powerbox::CapKind::ModuleLoader,
                )
            }
            temen_snapshot::runtime::DurableHandleKind::Module { digest, module_ir } => {
                let (mod_eng, loader_minted) = if let Some(host_eng) = cut.host_modules.get(digest)
                {
                    let same_flavor =
                        if std::mem::discriminant(&engine) == std::mem::discriminant(host_eng) {
                            host_eng.clone()
                        } else if let Some(m) = host_eng.source_module() {
                            engine
                                .compile_same_for_runtime(m, &cut.runtime)
                                .map_err(|_| {
                                    RuntimeSnapshotError::Malformed(
                                        "failed to recompile host Module grant for thaw engine",
                                    )
                                })?
                        } else {
                            host_eng.clone()
                        };
                    (same_flavor, false)
                } else if *digest != [0u8; 32] && *digest == art.module_digest {
                    (engine.clone(), false)
                } else if let Some(ir_bytes) = module_ir.as_deref() {
                    if !cut.host_has_module_loader {
                        return Err(RuntimeSnapshotError::DigestMismatch);
                    }
                    let compiled =
                        resolve_nested_engine(&engine, art.module_digest, *digest, Some(ir_bytes))?;
                    (compiled, true)
                } else {
                    // Host-granted `GrantKind::Module` intentionally withheld by the restoring
                    // host (e.g. a bootstrap child image already spawned before freeze): attenuate
                    // by leaving the handle slot ungranted so any post-thaw use traps `CapFault`
                    // (INVARIANTS #3).
                    continue;
                };
                (
                    temen_ir::cap_id::CODE,
                    crate::powerbox::CapKind::Code(crate::powerbox::CodeCap::Module {
                        engine: mod_eng,
                        durable_attested: true,
                        loader_minted,
                        _code_lease: None,
                    }),
                )
            }
            temen_snapshot::runtime::DurableHandleKind::CompiledLibrary { digest } => {
                let lib = cut
                    .host_pic_libs
                    .get(digest)
                    .ok_or(RuntimeSnapshotError::DigestMismatch)?;
                (
                    temen_ir::cap_id::CODE,
                    crate::powerbox::CapKind::Code(crate::powerbox::CodeCap::CompiledLibrary(
                        lib.clone(),
                    )),
                )
            }
            temen_snapshot::runtime::DurableHandleKind::LinkedProgram { digest } => {
                let prog = cut
                    .host_pic_progs
                    .get(digest)
                    .ok_or(RuntimeSnapshotError::DigestMismatch)?;
                (
                    temen_ir::cap_id::CODE,
                    crate::powerbox::CapKind::Code(crate::powerbox::CodeCap::LinkedProgram(
                        Arc::clone(prog),
                    )),
                )
            }
            temen_snapshot::runtime::DurableHandleKind::ExternalOffer { .. }
            | temen_snapshot::runtime::DurableHandleKind::LiveOffer { .. }
            | temen_snapshot::runtime::DurableHandleKind::RevokedOffer { .. }
            | temen_snapshot::runtime::DurableHandleKind::Spent => unreachable!(),
        };
        if let Some(ref name) = dh.name {
            if let Some(&existing_h) = powerbox.names.get(name) {
                match &kind {
                    crate::powerbox::CapKind::Jit { table_idx, config } => {
                        if let Some((slot, _)) = powerbox.caps.get_live(existing_h) {
                            if let Some(entry) = powerbox.caps.get_mut(slot) {
                                entry.kind = crate::powerbox::CapKind::Jit {
                                    table_idx: *table_idx,
                                    config: *config,
                                };
                            }
                        }
                        continue;
                    }
                    crate::powerbox::CapKind::ModuleLoader => {
                        if powerbox.caps.get_live(dh.handle).is_some_and(|(_, e)| {
                            matches!(e.kind, crate::powerbox::CapKind::ModuleLoader)
                        }) {
                            continue;
                        }
                    }
                    crate::powerbox::CapKind::Code(crate::powerbox::CodeCap::Module {
                        engine: want_eng,
                        ..
                    }) => {
                        let want_digest = want_eng
                            .source_module()
                            .map(crate::durable::module_digest)
                            .unwrap_or([0u8; 32]);
                        if powerbox.caps.get_live(dh.handle).is_some_and(|(_, e)| {
                            matches!(
                                &e.kind,
                                crate::powerbox::CapKind::Code(
                                    crate::powerbox::CodeCap::Module { engine: got, .. }
                                ) if got
                                    .source_module()
                                    .map(crate::durable::module_digest)
                                    .unwrap_or([0u8; 32])
                                    == want_digest
                            )
                        }) {
                            continue;
                        }
                    }
                    crate::powerbox::CapKind::Code(crate::powerbox::CodeCap::CompiledLibrary(
                        want_lib,
                    )) => {
                        let matched = powerbox.caps.get_live(existing_h).is_some_and(|(_, e)| {
                            matches!(
                                &e.kind,
                                crate::powerbox::CapKind::Code(
                                    crate::powerbox::CodeCap::CompiledLibrary(got)
                                ) if got.digest() == want_lib.digest()
                            )
                        });
                        if !matched {
                            return Err(RuntimeSnapshotError::DigestMismatch);
                        }
                        if existing_h == dh.handle {
                            continue;
                        }
                    }
                    crate::powerbox::CapKind::Code(crate::powerbox::CodeCap::LinkedProgram(
                        want_prog,
                    )) => {
                        let matched = powerbox.caps.get_live(existing_h).is_some_and(|(_, e)| {
                            matches!(
                                &e.kind,
                                crate::powerbox::CapKind::Code(
                                    crate::powerbox::CodeCap::LinkedProgram(got)
                                ) if got.digest() == want_prog.digest()
                            )
                        });
                        if !matched {
                            return Err(RuntimeSnapshotError::DigestMismatch);
                        }
                        if existing_h == dh.handle {
                            continue;
                        }
                    }
                    crate::powerbox::CapKind::SharedRegion {
                        region: restored_reg,
                        writable,
                    } => {
                        use temen_kernel::SharedBacking as _;
                        if let Some((slot, _)) = powerbox.caps.get_live(existing_h) {
                            let old_reg_id = match powerbox.caps.get(slot).map(|e| &e.kind) {
                                Some(crate::powerbox::CapKind::SharedRegion { region, .. }) => {
                                    Some(region.region_id())
                                }
                                _ => None,
                            };
                            if let Some(old_id) = old_reg_id {
                                if let Some(entry) = powerbox.caps.get_mut(slot) {
                                    entry.kind = crate::powerbox::CapKind::SharedRegion {
                                        region: Arc::clone(restored_reg),
                                        writable: *writable,
                                    };
                                }
                                // Universal B (`#3568`): rebind any `CapKind::Host { msg: Some(b) }`
                                // whose companion region was `old_id` so the host handler and the
                                // guest's restored page mappings share `restored_reg`.
                                let host_slots: Vec<usize> =
                                    powerbox
                                        .caps
                                        .live()
                                        .filter_map(|(s, e)| match &e.kind {
                                            crate::powerbox::CapKind::Host {
                                                msg: Some(b), ..
                                            } if b.region.region_id() == old_id => Some(s),
                                            _ => None,
                                        })
                                        .collect();
                                for hs in host_slots {
                                    if let Some(entry) = powerbox.caps.get_mut(hs) {
                                        if let crate::powerbox::CapKind::Host {
                                            msg: Some(b), ..
                                        } = &mut entry.kind
                                        {
                                            let handler = (b.make)(Arc::clone(restored_reg)
                                                as Arc<dyn temen_kernel::SharedBacking>);
                                            let _ = handler.bind_pool(temen_kernel::CapPool::new(
                                                Arc::clone(&cut.runtime.budgets),
                                                budget_id,
                                            ));
                                            *b = Arc::new(crate::powerbox::HostMsgBinding {
                                                region: Arc::clone(restored_reg),
                                                make: Arc::clone(&b.make),
                                                handler,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    _ => continue,
                }
            }
        }
        let entry = crate::powerbox::CapEntry {
            type_id,
            label: dh.name.clone(),
            kind,
            // Handles restored from untrusted snapshot bytes are never implicitly trusted;
            // only handles explicitly re-granted by the restoring host carry host trust.
            trust: temen_kernel::trust::TrustLabel::Untrusted,
        };
        powerbox
            .pin_exact(dh.handle, entry, dh.name.as_deref())
            .map_err(|_| RuntimeSnapshotError::Malformed("failed to restore durable handle"))?;
    }
    if depth > 0 && !powerbox.names.contains_key("exit") {
        let _ = powerbox.insert(
            crate::powerbox::CapEntry {
                type_id: temen_ir::cap_id::EXIT,
                label: Some("exit".into()),
                kind: crate::powerbox::CapKind::DomainExit,
                trust: temen_kernel::trust::TrustLabel::for_host_name("exit"),
            },
            Some("exit"),
        );
    }

    // 3. Allocate a BLANK window (`&[]` — NO `initial_data` overlay, `#2511`/`#2628`) sized to
    //    hold the snapshot's `mapped_bytes` and host-bounded `res_log2`, then restore the full
    //    `PageMap` (re-aliasing live `SharedRegion`s via `map_region`)!
    let mut bytecode_mem = None;
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    let mut kernel_mem = None;

    let live_opt = (!live_regions.is_empty()).then_some(live_regions.as_slice());

    match &engine {
        Engine::Bytecode(_) => {
            if art.mapped_bytes > 0 || engine.memory_size_log2().is_some() {
                let m = if depth == 0 {
                    if let Some(ext) = cut.external_region.take() {
                        BytecodeMem::new_over_region_with_opts(
                            ext,
                            init_log2,
                            res_log2,
                            &[],
                            false,
                            None,
                        )
                    } else {
                        BytecodeMem::new(init_log2, res_log2, &[])
                    }
                } else {
                    BytecodeMem::new(init_log2, res_log2, &[])
                }
                .map_err(|_| {
                    RuntimeSnapshotError::Malformed("failed to allocate thawed BytecodeMem")
                })?;
                crate::durable::restore_guest_mem_with_regions(
                    m.as_ref(),
                    art.mapped_bytes,
                    &art.pages,
                    &cut.region_snaps,
                    live_opt,
                )?;
                if !art.va_reservations.is_empty() {
                    let res: Vec<temen_kernel::VaReservation> = art
                        .va_reservations
                        .iter()
                        .map(|r| temen_kernel::VaReservation {
                            start: r.start,
                            len: r.len,
                        })
                        .collect();
                    m.restore_va_reservations(&res).map_err(|_| {
                        RuntimeSnapshotError::Malformed("invalid va_reservations in snapshot")
                    })?;
                }
                if let Some(dp) = art.demand_pager {
                    if !m.restore_demand_paging(dp.demand_limit) {
                        return Err(RuntimeSnapshotError::Malformed(
                            "failed to restore demand paging on BytecodeMem",
                        ));
                    }
                }
                bytecode_mem = Some(m);
            }
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        Engine::Cranelift(_) => {
            if art.mapped_bytes > 0 || engine.memory_size_log2().is_some() {
                let km = temen_jit::kernel_engine::KernelMemory::try_new_growable(
                    init_log2,
                    res_log2,
                    &[],
                )
                .ok_or(RuntimeSnapshotError::Malformed(
                    "failed to allocate thawed KernelMemory",
                ))?;
                crate::durable::restore_guest_mem_with_regions(
                    km.as_ref(),
                    art.mapped_bytes,
                    &art.pages,
                    &cut.region_snaps,
                    live_opt,
                )?;
                if !art.va_reservations.is_empty() {
                    let res: Vec<temen_kernel::VaReservation> = art
                        .va_reservations
                        .iter()
                        .map(|r| temen_kernel::VaReservation {
                            start: r.start,
                            len: r.len,
                        })
                        .collect();
                    km.restore_va_reservations(&res).map_err(|_| {
                        RuntimeSnapshotError::Malformed("invalid va_reservations in snapshot")
                    })?;
                }
                if let Some(dp) = art.demand_pager {
                    if !km.restore_demand_paging(dp.demand_limit) {
                        return Err(RuntimeSnapshotError::Malformed(
                            "failed to restore demand paging on KernelMemory",
                        ));
                    }
                }
                kernel_mem = Some(km);
            } else {
                kernel_mem = Some(temen_jit::kernel_engine::KernelMemory::empty());
            }
        }
    }

    // 4. Construct thawed `DomainWorld` with host-recomputed `Attestation` (never trusting
    //    `art.attestation` — `#3263`, Invariant #3).
    let domain_id = if depth == 0 {
        cut.root_domain_id
            .take()
            .unwrap_or_else(|| cut.runtime.alloc_domain_id())
    } else {
        cut.runtime.alloc_domain_id()
    };
    let domain = Domain::new(domain_id, budget_id, Arc::clone(&cut.hooks));
    let thaw_attestation = cut
        .attestation
        .unwrap_or_else(|| temen_kernel::Attestation {
            tier: match &engine {
                Engine::Bytecode(_) => 1,
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                Engine::Cranelift(_) => 2,
            },
            window_exposed: art.demand_pager.is_some(),
            freeze_exposed: powerbox.holds_freeze_authority(),
        });
    domain.set_attestation(thaw_attestation);
    cut.runtime.register_domain(&domain);
    let ctl = DomainControl::new(Arc::clone(&domain), Arc::clone(&cut.runtime.waits));
    let image = DomainImage::new(
        engine.clone(),
        bytecode_mem,
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        kernel_mem,
        0,
        None,
        None,
    );
    let preserved_digest =
        cfg_digest.or_else(|| (art.module_digest != [0u8; 32]).then_some(art.module_digest));
    let world = DomainWorld::from_prepared(
        Arc::clone(&cut.runtime),
        Arc::clone(&domain),
        ctl.clone(),
        image,
        powerbox,
        cut.fuel_chunk,
        cut.quantum,
        Some(res_log2),
        Arc::clone(&cut.caps),
        preserved_digest,
    );
    if let Some(jit_state) = restored_jit {
        world.replace_jit_state(jit_state);
    }
    let owner_cut_idx = cut.domains.len();
    cut.domains.push(Arc::clone(&world));
    let mut init_ctxs = HashMap::new();
    init_ctxs.insert(ContextFramesKind::Root, ContextId(0));
    cut.domain_ctxs.push(init_ctxs);
    // Restore cut-internal `self.svc_notify` doorbell if present (`#3374`).
    if let Some(ref sn) = art.svc_notify {
        let region = cut
            .live_regions
            .get(sn.region_idx as usize)
            .ok_or(RuntimeSnapshotError::Malformed("svc_notify region_idx OOB"))?;
        if region.is_write_sealed() {
            return Err(RuntimeSnapshotError::Malformed(
                "svc_notify on sealed region",
            ));
        }
        let lease = region
            .acquire_post_lease()
            .map_err(|_| RuntimeSnapshotError::Malformed("svc_notify post lease failed"))?;
        let notifier = Arc::new(crate::powerbox::RegionPostNotifier {
            region: Arc::clone(region),
            off: sn.off,
            badge: sn.badge,
            _lease: lease,
        });
        *world
            .svc_notify_post
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&notifier));
        world.serve.set_notifier(
            &world.waits,
            Some(notifier as Arc<dyn temen_kernel::SvcNotifier>),
        );
    }
    for req in &art.pending_svc_reqs {
        cut.deferred_pending_svc_reqs
            .push((owner_cut_idx, req.clone()));
    }
    for pc in &art.pending_calls {
        cut.deferred_pending_calls.push((owner_cut_idx, pc.clone()));
    }
    for pa in &art.pending_passive {
        cut.deferred_pending_passive
            .push((owner_cut_idx, pa.clone()));
    }
    for (handle, name, target_domain_idx, export_idx, inline_self) in local_deferred_live_offers {
        cut.deferred_live_offers.push(DeferredLiveOffer {
            owner_world: Arc::clone(&world),
            owner_cut_idx,
            handle,
            name,
            target_domain_idx,
            export_idx,
            inline_self,
        });
    }
    cut.domains_to_bind
        .push((Arc::clone(&world), import_slot_rules, depth == 0));
    if depth == 0 {
        // Restore host-capability state blobs (`TAG_HOST_CAPS`) fail-closed before launching any
        // carrier (`#3318`).
        world
            .restore_all_host_caps(&art.host_caps)
            .map_err(RuntimeSnapshotError::Malformed)?;
        world.caps.bind_control(world.domain.id, world.ctl.clone());
        if let Some(ref cb) = cut.on_domain_created {
            cb(world.domain.id, world.ctl.clone());
        }
    }

    // Restore cut regions, pipes, and backed mappings so a subsequent freeze preserves them too.
    for reg in &art.regions {
        world.register_cut_region(reg.clone());
    }
    for pipe in &art.pipes {
        world.register_cut_pipe(pipe.clone());
    }
    for p in &art.pages {
        if let PageSnapState::Backed {
            region_idx,
            offset,
            writable,
        } = p.state
        {
            world.map_backed_region(crate::durable::BackedMapping {
                start_page: p.page_idx,
                num_pages: 1,
                region_idx,
                region_offset: offset,
                writable,
            });
        }
    }

    // 5. Restore all captured `GuestFiber`s.
    for f in &art.fibers {
        let mem_charge = Some(FiberMemCharge::from_existing(
            Arc::clone(&world.budgets),
            world.domain.budget,
        ));
        let Some((fctx, fhandle)) = domain.restore_fiber(f.slot, f.gen) else {
            return Err(RuntimeSnapshotError::Malformed(
                "duplicate or invalid fiber handle",
            ));
        };
        cut.domain_ctxs[owner_cut_idx].insert(ContextFramesKind::Fiber(f.slot), fctx);
        let fe =
            prevalidated_fiber_execs
                .remove(&f.slot)
                .ok_or(RuntimeSnapshotError::Malformed(
                    "missing prevalidated fiber ExecState",
                ))?;
        let cf = frames_map[&ContextFramesKind::Fiber(f.slot)];
        let started = cf.pending_resume
            || cf.frames.len() > 1
            || cf.frames[0].block != 0
            || cf.frames[0].inst != 0;
        let consumed = cf.pending_resume;
        world.fibers.insert(
            fhandle,
            fctx,
            FiberRecord {
                handle: fhandle,
                func_idx: f.entry_func,
                arg0: f.arg0,
                exec: Some(fe),
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                kfiber: None,
                started,
                parked: None,
                mem_charge,
                consumed,
            },
        );
        if started && !consumed {
            // #2497: Re-derive ready queue on thaw so a `self.fiber_ready_pop()` scheduler
            // discovers thawed parked/rewound fibers immediately.
            domain.mark_fiber_wake_ready_for_thaw(fhandle);
        }
    }
    // Restore cut-internal `self.fiber_notify` doorbell AFTER fibers are restored so any thawed
    // parked fiber marked `WakeReady` above immediately signals the doorbell (`#2497`).
    if let Some(ref fn_snap) = art.fiber_notify {
        let region = cut.live_regions.get(fn_snap.region_idx as usize).ok_or(
            RuntimeSnapshotError::Malformed("fiber_notify region_idx OOB"),
        )?;
        if region.is_write_sealed() {
            return Err(RuntimeSnapshotError::Malformed(
                "fiber_notify on sealed region",
            ));
        }
        let lease = region
            .acquire_post_lease()
            .map_err(|_| RuntimeSnapshotError::Malformed("fiber_notify post lease failed"))?;
        let notifier = Arc::new(crate::powerbox::RegionPostNotifier {
            region: Arc::clone(region),
            off: fn_snap.off,
            badge: fn_snap.badge,
            _lease: lease,
        });
        *world
            .fiber_notify_post
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&notifier));
        world.domain.set_fiber_notifier(
            &world.waits,
            Some(notifier as Arc<dyn temen_kernel::SvcNotifier>),
        );
    }

    for req in initial_svc_requests {
        cut.deferred_initial_svc_requests
            .push((Arc::clone(&world), req));
    }

    // 6. Register captured `ServeHandler` contexts and defer reply-slot wiring to Phase 2a so
    //    cross-domain caller `DomainId`s are resolved in any DFS order (`#3374`).
    for h in &art.serve_handlers {
        let hkind = ContextKind::ServeHandler(temen_kernel::CallId(h.ticket));
        let hctx = domain.register_context(hkind);
        let hexec =
            prevalidated_serve_execs
                .remove(&h.ticket)
                .ok_or(RuntimeSnapshotError::Malformed(
                    "missing prevalidated serve_handler ExecState",
                ))?;
        cut.domain_ctxs[owner_cut_idx].insert(ContextFramesKind::ServeHandler(h.ticket), hctx);
        cut.deferred_serve_handlers.push(DeferredServeHandler {
            server_idx: owner_cut_idx,
            snap: h.clone(),
            handler_ctx: hctx,
            exec: hexec,
        });
    }

    // 7. Restore all captured `Thread`s (completed-unjoined and live), §14 children, and fork twins.
    let mut coop_extra_tasks: Vec<(Arc<DomainWorld>, CarrierTask)> = Vec::new();
    let mut pending_bc_threads: Vec<(Arc<DomainWorld>, CarrierTask)> = Vec::new();
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    let mut pending_clif_threads: Vec<PendingClifThread> = Vec::new();
    let mut pending_live_children: Vec<(Arc<DomainWorld>, CarrierTask)> = Vec::new();
    let mut pending_live_twins: Vec<(Arc<DomainWorld>, CarrierTask)> = Vec::new();

    for t in &art.threads {
        if let Some(ref completed) = t.completed {
            let thandle = t.ctx_id as i32;
            let slot = temen_ir::handles::slot_of(thandle) as u32;
            let gen = temen_ir::handles::generation_of(thandle).max(1);
            let waitable = world.alloc_waitable();
            world
                .threads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .restore_completed_thread(
                    slot,
                    gen,
                    waitable,
                    completed_snap_to_ctx_exit(completed),
                    0,
                );
            continue;
        }
        let tctx = domain.register_context(ContextKind::Thread);
        cut.domain_ctxs[owner_cut_idx].insert(ContextFramesKind::Thread(t.ctx_id), tctx);
        let waitable = world.alloc_waitable();
        let thandle = t.ctx_id as i32;
        let (tslot, task_id) = {
            let mut tbl = world.threads.lock().unwrap_or_else(|e| e.into_inner());
            let s = tbl.restore_running(thandle, waitable, Some(tctx), 0);
            let tid = tbl.task_of_slot(s);
            (s, tid)
        };
        world.record_durable_thread(LiveDurableThread {
            task: task_id,
            handle: thandle,
            joinable: true,
            ctx: tctx,
            thread_slot: tslot,
            func_idx: t.entry_func,
            arg0: t.arg,
            arg1: t.arg1,
            tls: t.tls,
        });
        let texec =
            prevalidated_thread_execs
                .remove(&t.ctx_id)
                .ok_or(RuntimeSnapshotError::Malformed(
                    "missing prevalidated thread ExecState",
                ))?;
        match &engine {
            Engine::Bytecode(_) => {
                let task = CarrierTask::new_thread(tctx, tslot, texec, t.tls);
                match cut.mode {
                    RunMode::Cooperative => coop_extra_tasks.push((Arc::clone(&world), task)),
                    RunMode::Parallel => pending_bc_threads.push((Arc::clone(&world), task)),
                }
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(_) => {
                pending_clif_threads.push(PendingClifThread {
                    world: Arc::clone(&world),
                    tctx,
                    tslot,
                    tls: t.tls,
                    resumed_exec: texec,
                });
            }
        }
    }

    // 7b. Restore completed AND live §14 detached children (`#3098`).
    let parent_digest = world.module_digest.unwrap_or(art.module_digest);
    for ch in &art.detached_children {
        if let Some(ref completed) = ch.completed {
            let slot = temen_ir::handles::slot_of(ch.child_handle) as u32;
            let gen = temen_ir::handles::generation_of(ch.child_handle).max(1);
            world
                .threads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .restore_completed_child(slot, gen, completed_snap_to_ctx_exit(completed));
            continue;
        }
        let Some(ref ch_art) = ch.artifact else {
            continue;
        };
        let Some(ch_budget_id) = cut.map_budget_id(ch.budget_id) else {
            return Err(RuntimeSnapshotError::Malformed(
                "detached child budget_id OOB",
            ));
        };
        let child_engine = resolve_nested_engine(
            &engine,
            parent_digest,
            ch_art.module_digest,
            ch.module_ir.as_deref(),
        )?;
        let ch_entry_args = vec![0i64; child_engine.func_num_params(ch.entry_func)];
        let child_restored = restore_domain_from_artifact(
            child_engine,
            ch.entry_func,
            &ch_entry_args,
            ch_art,
            ch_budget_id,
            depth + 1,
            false,
            cut,
            None,
            None,
        )?;
        child_restored
            .world
            .keep_alive_on_root_return
            .store(true, Ordering::Release);
        if let Some(dp) = ch_art.demand_pager {
            if !world.engine().is_pager_export(dp.pager_export) {
                return Err(RuntimeSnapshotError::Malformed(
                    "detached child demand_pager export is not a pager export",
                ));
            }
            child_restored
                .world
                .attach_pager(crate::powerbox::PagerBinding::new(
                    Arc::clone(&world),
                    dp.pager_export,
                ));
        }
        if temen_ir::handles::generation_of(ch.child_handle) > 0 {
            let slot = temen_ir::handles::slot_of(ch.child_handle) as u32;
            let gen = temen_ir::handles::generation_of(ch.child_handle);
            let waitable = world.alloc_waitable();
            child_restored.world.set_join_waitable(waitable);
            world
                .threads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .restore_child_domain(slot, gen, Arc::clone(&child_restored.world), waitable);
            world
                .powerbox
                .lock_mut()
                .owned_children
                .push(Arc::clone(&child_restored.world));
        } else {
            world.record_detached_child(Arc::clone(&child_restored.world));
            world
                .powerbox
                .lock_mut()
                .owned_children
                .push(Arc::clone(&child_restored.world));
        }
        if let Some(child_root_task) = child_restored.root_task {
            let is_clif = {
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                {
                    matches!(child_restored.world.image().engine, Engine::Cranelift(_))
                }
                #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
                {
                    false
                }
            };
            if is_clif || cut.mode == RunMode::Parallel {
                pending_live_children.push((Arc::clone(&child_restored.world), child_root_task));
            } else {
                coop_extra_tasks.push((Arc::clone(&child_restored.world), child_root_task));
            }
        }
        coop_extra_tasks.extend(child_restored.coop_extra_tasks);
        pending_bc_threads.extend(child_restored.pending_bc_threads);
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        pending_clif_threads.extend(child_restored.pending_clif_threads);
        pending_live_children.extend(child_restored.pending_live_children);
        pending_live_twins.extend(child_restored.pending_live_twins);
    }

    // 7c. Restore live fork twins (`#3098`).
    for tw in &art.twins {
        let twin_engine = resolve_nested_engine(
            &engine,
            parent_digest,
            tw.artifact.module_digest,
            tw.module_ir.as_deref(),
        )?;
        let tw_entry_args = vec![0i64; twin_engine.func_num_params(tw.entry_func)];
        let twin_restored = restore_domain_from_artifact(
            twin_engine,
            tw.entry_func,
            &tw_entry_args,
            &tw.artifact,
            budget_id,
            depth + 1,
            false,
            cut,
            None,
            None,
        )?;
        world.record_fork_twin(tw.pid, Arc::clone(&twin_restored.world));
        if let Some(twin_root_task) = twin_restored.root_task {
            let is_clif = {
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                {
                    matches!(twin_restored.world.image().engine, Engine::Cranelift(_))
                }
                #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
                {
                    false
                }
            };
            if is_clif || cut.mode == RunMode::Parallel {
                pending_live_twins.push((Arc::clone(&twin_restored.world), twin_root_task));
            } else {
                coop_extra_tasks.push((Arc::clone(&twin_restored.world), twin_root_task));
            }
        }
        coop_extra_tasks.extend(twin_restored.coop_extra_tasks);
        pending_bc_threads.extend(twin_restored.pending_bc_threads);
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        pending_clif_threads.extend(twin_restored.pending_clif_threads);
        pending_live_children.extend(twin_restored.pending_live_children);
        pending_live_twins.extend(twin_restored.pending_live_twins);
    }

    // 8. Build root `CarrierTask` (for Bytecode and Cranelift `TAG_FRAMES` thaw `#3319`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    if let Some(bc) = thaw_frame_code {
        if matches!(engine, Engine::Cranelift(_)) {
            let _ = world.image().thaw_bytecode.set(bc);
        }
    }
    let root_task = prevalidated_root_exec
        .map(|rexec| CarrierTask::new_root_with_tls(&world, rexec, art.root_tls));

    Ok(RestoredCut {
        world,
        root_task,
        coop_extra_tasks,
        pending_bc_threads,
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        pending_clif_threads,
        pending_live_children,
        pending_live_twins,
    })
}

/// Thaw a decoded canonical `FORMAT_VERSION = 61` [`temen_snapshot::runtime::RuntimeArtifact`]
/// onto `engine` (`Engine::Bytecode` or `Engine::Cranelift`) and resume execution from
/// canonical host-captured `TAG_FRAMES` (`#3318`, `#3319`).
pub(crate) fn run_thawed_entry(
    engine: Engine,
    entry_func: u32,
    entry_args: &[i64],
    art: temen_snapshot::runtime::RuntimeArtifact,
    cfg: RunConfig,
) -> Result<RunOutput, temen_snapshot::runtime::RuntimeSnapshotError> {
    use temen_snapshot::runtime::RuntimeSnapshotError;

    let mode = cfg.mode;
    let restored =
        restore_cut_from_artifact(engine.clone(), entry_func, entry_args, &art, cfg, false)?;
    let RestoredCut {
        world,
        root_task,
        coop_extra_tasks,
        pending_bc_threads,
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        pending_clif_threads,
        pending_live_children,
        pending_live_twins,
    } = restored;

    // Launch all thawed parallel threads, live children, and fork twins after every domain's
    // thread/child table is fully populated.
    for (w, task) in pending_bc_threads {
        let os_guard = w
            .try_begin_os_spawn()
            .ok_or(RuntimeSnapshotError::Malformed(
                "os thread pool closed during thaw",
            ))?;
        let carrier_guard = w.enter_spawned_carrier();
        let cid = CarrierId(w.next_carrier.fetch_add(1, Ordering::Relaxed));
        let win_id = w.foreign_window_id().map(|id| crate::SpawnWindow {
            id,
            hand_off: false,
        });
        let w_run = Arc::clone(&w);
        let jh = w
            .runtime
            .spawn_carrier(win_id, move || {
                let _carrier = carrier_guard;
                let _ = drive_parallel_task(&w_run, cid, task, None);
            })
            .map_err(|()| RuntimeSnapshotError::Malformed("failed to spawn thawed carrier"))?;
        os_guard.commit(jh);
    }
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    for pt in pending_clif_threads {
        let os_guard = pt
            .world
            .try_begin_os_spawn()
            .ok_or(RuntimeSnapshotError::Malformed(
                "os thread pool closed during thaw",
            ))?;
        let w = Arc::clone(&pt.world);
        let carrier_guard = pt.world.enter_spawned_carrier();
        let cid = CarrierId(pt.world.next_carrier.fetch_add(1, Ordering::Relaxed));
        let jh = std::thread::spawn(move || {
            let _carrier = carrier_guard;
            crate::cranelift::run_cranelift_resumed_thread(
                w,
                cid,
                pt.tctx,
                pt.tslot,
                pt.resumed_exec,
                pt.tls,
                None,
            );
        });
        os_guard.commit(crate::parallel::CarrierJoinHandle::Os(jh));
    }
    for (ch, task) in pending_live_children {
        let child_lane = LaneGuard::acquire(&ch.budgets, ch.domain.budget).ok_or(
            RuntimeSnapshotError::Malformed("no D66 lane available for thawed child"),
        )?;
        let carrier_guard = world.enter_spawned_carrier();
        let child_id = ch.domain.id;
        let win_id = ch
            .foreign_window_id()
            .map(|id| crate::SpawnWindow { id, hand_off: true });
        let ch_run = Arc::clone(&ch);
        let jh = world
            .runtime
            .spawn_carrier(win_id, move || {
                let _carrier = carrier_guard;
                let mut unwind = DomainUnwindGuard::new(Arc::clone(&ch_run));
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                if matches!(ch_run.image().engine, Engine::Cranelift(_)) {
                    let _ = crate::cranelift::run_cranelift_resumed_child_entry(
                        &ch_run,
                        task.exec,
                        task.tls,
                        Some(child_lane),
                    );
                    unwind.disarm();
                    return;
                }
                let (exit, _, held_lane) = drive_parallel_task_keep_lane(
                    &ch_run,
                    CarrierId(0),
                    task,
                    Some(child_lane),
                    None,
                );
                if ch_run.is_frame_freezing() {
                    drop(held_lane);
                    ch_run.propagate_freeze_to_children();
                    ch_run
                        .waits
                        .wake_domain(ch_run.domain.id, WakeReason::Freeze, false);
                    ch_run.join_all_os_threads();
                    unwind.disarm();
                    return;
                }
                ch_run.complete_child_root_with_release(exit, || drop(held_lane));
                if ch_run.domain.terminal_exit().is_some() {
                    ch_run.join_all_os_threads();
                    ch_run.clear_fibers();
                }
                unwind.disarm();
            })
            .map_err(|()| RuntimeSnapshotError::Malformed("failed to spawn thawed child"))?;
        world.runtime.push_child_domain_thread(child_id, jh);
    }
    for (tw, task) in pending_live_twins {
        let twin_lane = LaneGuard::acquire(&tw.budgets, tw.domain.budget).ok_or(
            RuntimeSnapshotError::Malformed("no D66 lane available for thawed twin"),
        )?;
        let carrier_guard = world.enter_spawned_carrier();
        let win_id = tw
            .foreign_window_id()
            .map(|id| crate::SpawnWindow { id, hand_off: true });
        let tw_run = Arc::clone(&tw);
        let jh = world
            .runtime
            .spawn_carrier(win_id, move || {
                let _carrier = carrier_guard;
                let mut unwind = DomainUnwindGuard::new(Arc::clone(&tw_run));
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                if matches!(tw_run.image().engine, Engine::Cranelift(_)) {
                    let _ = crate::cranelift::run_cranelift_resumed_entry(
                        &tw_run,
                        task.exec,
                        task.tls,
                        Some(twin_lane),
                    );
                    unwind.disarm();
                    return;
                }
                let (exit, _) = drive_parallel_task(&tw_run, CarrierId(0), task, Some(twin_lane));
                if tw_run.is_frame_freezing() {
                    tw_run.propagate_freeze_to_children();
                    tw_run
                        .waits
                        .wake_domain(tw_run.domain.id, WakeReason::Freeze, false);
                    tw_run.join_all_os_threads();
                    unwind.disarm();
                    return;
                }
                tw_run.finish_domain(exit);
                tw_run.join_all_os_threads();
                unwind.disarm();
            })
            .map_err(|()| RuntimeSnapshotError::Malformed("failed to spawn thawed twin"))?;
        world.runtime.push_process_thread(jh);
    }

    // Reserve root D66 lane and resume root execution!
    let root_lane = LaneGuard::acquire(&world.budgets, world.domain.budget).ok_or(
        RuntimeSnapshotError::Malformed("no D66 lane available for thaw"),
    )?;

    let exit = match &engine {
        Engine::Bytecode(_) => {
            let root_task = root_task.ok_or(RuntimeSnapshotError::Malformed(
                "thawed Bytecode cut missing root task",
            ))?;
            match mode {
                RunMode::Cooperative => {
                    let _root_lane = root_lane;
                    let exit = drive_cooperative(&world, root_task, coop_extra_tasks);
                    world.clear_fibers();
                    exit
                }
                RunMode::Parallel => {
                    let (mut root_exit, root_tls) =
                        drive_parallel_task(&world, CarrierId(0), root_task, Some(root_lane));
                    finish_parallel_freeze_capture(&world, root_tls, &mut root_exit, true);
                    world.finish_domain(root_exit.clone());
                    world.runtime.shutdown_all_domains();
                    world.join_all_os_threads();
                    world.clear_fibers();
                    world.runtime.join_process_threads();
                    world.domain.terminal_exit().unwrap_or(root_exit)
                }
            }
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        Engine::Cranelift(_) => {
            let rt = root_task.ok_or(RuntimeSnapshotError::Malformed(
                "thawed Cranelift cut missing root task",
            ))?;
            let root_exit = crate::cranelift::run_cranelift_resumed_entry(
                &world,
                rt.exec,
                rt.tls,
                Some(root_lane),
            );
            world.runtime.shutdown_all_domains();
            world.runtime.join_process_threads();
            root_exit
        }
    };

    let fuel_used = world
        .budgets
        .snapshot()
        .first()
        .map(|s| s.used_fuel)
        .unwrap_or(0);

    Ok(RunOutput {
        exit,
        fuel_used,
        memory: world.guest_mem_arc(),
        snapshot: world.take_captured_snapshot(),
        trap_backtrace: world.take_trap_backtrace(),
        trap_fiber: world.take_trap_fiber(),
        fault_addr: world.take_fault_addr(),
        notes: world.runtime.take_notes(),
        twin_traps: world.collect_twin_traps(),
        vcpus_spawned: u64::from(world.next_carrier.load(Ordering::Relaxed)),
        result_types: world.active_result_types(),
        jit_tables: world.capture_jit_tables(),
        powerbox: Box::new(world.take_final_powerbox_summary()),
        domain_tree: world.runtime.domain_tree_report().map(Box::new),
    })
}

/// Canonical in-memory idle checkpoint of a [`DomainSession`] (`#3391`).
///
/// Shares the exact same 4 KiB page-deduped [`crate::PageImage`] substrate and
/// `CapHandler::{check_durable, snapshot_host_caps, restore_host_caps}` contract as
/// [`DomainSession::freeze_idle`] and `RuntimeDebugSession` (`INVARIANTS.md` #13/#15), while
/// restoring in-place in sub-millisecond time for 60 FPS interactive scrubbing.
///
#[derive(Clone)]
struct SubDomainCheckpoint {
    world: std::sync::Weak<DomainWorld>,
    mem: Option<crate::page_image::PageImage>,
    grown_mem_bytes: u64,
    host_caps: Vec<(String, Vec<u8>)>,
}

/// Stores `Weak` references for all subtree domains, `SharedRegion`s, and `PipeState`s so holding
/// checkpoints inside a [`crate::CheckpointLadder`] never inflates `Arc::strong_count` during
/// [`DomainSession::freeze_idle`] (`#3391`, `#3424`).
#[derive(Clone)]
pub struct SessionCheckpoint {
    mem: Option<crate::page_image::PageImage>,
    used_fuel: u64,
    grown_mem_bytes: u64,
    host_caps: Vec<(String, Vec<u8>)>,
    sub_domains: Vec<SubDomainCheckpoint>,
    shared_regions: Vec<(std::sync::Weak<crate::region::RuntimeSharedRegion>, Vec<u8>)>,
    pipes: Vec<(std::sync::Weak<crate::region::PipeState>, Vec<u8>)>,
    alive_domain_ids: Vec<u32>,
}

impl SessionCheckpoint {
    /// Standalone heap payload bytes held by this checkpoint's root, descendant domains,
    /// shared regions, and pipe buffers.
    pub fn held_bytes(&self) -> usize {
        let root = self.mem.as_ref().map_or(0, |m| m.held_bytes());
        let subs: usize = self
            .sub_domains
            .iter()
            .filter_map(|s| s.mem.as_ref())
            .map(|m| m.held_bytes())
            .sum();
        let regions: usize = self.shared_regions.iter().map(|(_, b)| b.len()).sum();
        let pipes: usize = self.pipes.iter().map(|(_, b)| b.len()).sum();
        root + subs + regions + pipes
    }

    /// Mapped root window byte extent `[0, mapped_bytes)` captured by this checkpoint.
    pub fn mapped_bytes(&self) -> u64 {
        self.mem.as_ref().map_or(0, |m| m.mapped_bytes())
    }

    /// Root [`crate::PageImage`] captured by this checkpoint, if the session has memory.
    pub fn page_image(&self) -> Option<&crate::page_image::PageImage> {
        self.mem.as_ref()
    }

    /// Named host-capability state blobs captured at this checkpoint.
    pub fn host_caps(&self) -> &[(String, Vec<u8>)] {
        &self.host_caps
    }

    /// Root `used_fuel` recorded at this checkpoint.
    pub fn used_fuel(&self) -> u64 {
        self.used_fuel
    }
}

impl crate::ladder::LadderRung for SessionCheckpoint {
    fn share_with(&mut self, below: &Self) {
        if let (Some(ref mut img), Some(ref prev)) = (&mut self.mem, &below.mem) {
            img.share_with(prev);
        }
        for sub in &mut self.sub_domains {
            if let Some(ref mut img) = sub.mem {
                if let Some(prev) = below
                    .sub_domains
                    .iter()
                    .find(|p| std::sync::Weak::ptr_eq(&sub.world, &p.world))
                    .and_then(|p| p.mem.as_ref())
                {
                    img.share_with(prev);
                }
            }
        }
    }

    fn unique_bytes_beyond(&self, below: Option<&Self>) -> usize {
        let mut total = match &self.mem {
            Some(img) => img.unique_bytes_beyond(below.and_then(|b| b.mem.as_ref())),
            None => 0,
        };
        for sub in &self.sub_domains {
            if let Some(ref img) = sub.mem {
                let prev = below.and_then(|b| {
                    b.sub_domains
                        .iter()
                        .find(|p| std::sync::Weak::ptr_eq(&sub.world, &p.world))
                        .and_then(|p| p.mem.as_ref())
                });
                total += img.unique_bytes_beyond(prev);
            }
        }
        total += self
            .shared_regions
            .iter()
            .map(|(_, b)| b.len())
            .sum::<usize>();
        total += self.pipes.iter().map(|(_, b)| b.len()).sum::<usize>();
        total
    }
}

fn capture_world_page_image(world: &DomainWorld) -> Option<crate::page_image::PageImage> {
    let img = world.image();
    if let Some(ref bm) = img.bytecode_mem {
        return Some(crate::page_image::PageImage::capture_bytecode_mem(bm, None));
    }
    drop(img);
    world
        .guest_mem_arc()
        .map(|m| crate::page_image::PageImage::capture_guest_mem(m.as_ref(), &[]))
}

fn restore_world_page_image(
    world: &DomainWorld,
    snap: Option<&crate::page_image::PageImage>,
) -> Result<(), temen_snapshot::runtime::RuntimeSnapshotError> {
    use temen_snapshot::runtime::RuntimeSnapshotError;
    let Some(page_img) = snap else {
        return Ok(());
    };
    let img = world.image();
    if let Some(ref bm) = img.bytecode_mem {
        if !page_img.restore_bytecode_mem(bm) {
            return Err(RuntimeSnapshotError::Malformed(
                "failed to restore SessionCheckpoint into BytecodeMem",
            ));
        }
        return Ok(());
    }
    drop(img);
    let Some(gm) = world.guest_mem_arc() else {
        return Err(RuntimeSnapshotError::Malformed(
            "SessionCheckpoint has memory image for memoryless domain",
        ));
    };
    page_img.restore_guest_mem_with_regions(gm.as_ref(), &[], None)
}

#[derive(Clone, Copy)]
struct HeldOpMeta {
    #[cfg_attr(
        not(all(feature = "cranelift", not(target_family = "wasm"))),
        allow(dead_code)
    )]
    func_idx: u32,
    arity: usize,
}

/// Persistent multi-call domain session over a single [`DomainWorld`] (`#3204`, `#3391`).
///
/// Preserves guest memory, powerbox capabilities, and budget accounting across repeated calls to
/// exported functions (`call_export` / `call_func` / `begin_pump` / `call_held`) on both
/// `Engine::Bytecode` and `Engine::Cranelift` — zero snapshot round-tripping between calls.
pub struct DomainSession {
    world: Arc<DomainWorld>,
    mode: RunMode,
    #[cfg(not(target_family = "wasm"))]
    deadline: Option<Duration>,
    closed: AtomicBool,
    /// Precomputed `(func_idx, expected_arity)` lookup table per `(export_idx, op)` so
    /// [`Self::call_held`] avoids per-call `RwLock` reads and `Vec<(String, FuncType)>`
    /// allocations (`#2933`).
    held_exports: Vec<Vec<HeldOpMeta>>,
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    held_cranelift: Option<(
        Arc<temen_jit::kernel_engine::CompiledKernelModule>,
        Arc<temen_jit::kernel_engine::KernelMemory>,
    )>,
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    held_bridge_cache: crate::cranelift::HeldBridgeCache,
}

impl DomainSession {
    fn build_held_exports(engine: &Engine) -> Vec<Vec<HeldOpMeta>> {
        engine
            .impl_exports()
            .iter()
            .map(|imp| {
                let ops = engine.interface_named_ops(imp.interface);
                imp.ops
                    .iter()
                    .enumerate()
                    .map(|(i, &func_idx)| {
                        let arity = ops
                            .as_ref()
                            .and_then(|v| v.get(i))
                            .map_or(usize::MAX, |(_, ft)| ft.params.len());
                        HeldOpMeta { func_idx, arity }
                    })
                    .collect()
            })
            .collect()
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    fn extract_held_cranelift(
        world: &DomainWorld,
    ) -> Option<(
        Arc<temen_jit::kernel_engine::CompiledKernelModule>,
        Arc<temen_jit::kernel_engine::KernelMemory>,
    )> {
        let img = world.image();
        match (&img.engine, &img.kernel_mem) {
            (Engine::Cranelift(c), Some(kmem)) => Some((Arc::clone(c), Arc::clone(kmem))),
            _ => None,
        }
    }

    /// Instantiate a persistent [`DomainSession`] for `engine` under `cfg`.
    pub fn new(engine: Engine, cfg: RunConfig) -> Result<DomainSession, Trap> {
        let mode = cfg.mode;
        #[cfg(not(target_family = "wasm"))]
        let deadline = cfg.deadline;
        let held_exports = Self::build_held_exports(&engine);
        let world = DomainWorld::new(engine, cfg)?;
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        let held_cranelift = Self::extract_held_cranelift(&world);
        Ok(DomainSession {
            world,
            mode,
            #[cfg(not(target_family = "wasm"))]
            deadline,
            closed: AtomicBool::new(false),
            held_exports,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            held_cranelift,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            held_bridge_cache: Mutex::new(None),
        })
    }

    /// Capture an in-memory [`SessionCheckpoint`] at an idle call boundary for fast page-deduped
    /// scrubbing inside a [`crate::CheckpointLadder`] (`#3391`).
    ///
    /// Uses the same `CapHandler::{check_durable, snapshot_host_caps}` contract as
    /// [`Self::freeze_idle`], recursively capturing every live descendant domain below the root
    /// (both spawned §14 children and live `LiveOffer` targets in this runtime), every referenced
    /// `SharedRegion` byte image, and every live `PipeState` buffer (`#3391`, `#3424`).
    pub fn capture_checkpoint(
        &self,
    ) -> Result<SessionCheckpoint, temen_snapshot::runtime::RuntimeSnapshotError> {
        use std::collections::{HashSet, VecDeque};
        use temen_kernel::SharedBacking;
        use temen_snapshot::runtime::RuntimeSnapshotError;

        if self.closed.load(Ordering::Acquire) || self.world.domain.terminal_exit().is_some() {
            return Err(RuntimeSnapshotError::Malformed(
                "cannot checkpoint a closed DomainSession",
            ));
        }
        self.world
            .check_host_caps_durable()
            .map_err(RuntimeSnapshotError::NonDurable)?;
        let mem = capture_world_page_image(&self.world);
        let used_fuel = self.fuel_used();
        let grown_mem_bytes = *self
            .world
            .grown_mem_bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let host_caps = self.world.snapshot_all_host_caps();

        let root_rt = Arc::as_ptr(&self.world.runtime) as usize;
        let mut seen_worlds: HashSet<crate::durable::WorldKey> = HashSet::new();
        let mut seen_regions: HashSet<u64> = HashSet::new();
        let mut seen_pipes: HashSet<u64> = HashSet::new();
        let mut queue: VecDeque<Arc<DomainWorld>> = VecDeque::new();
        let mut sub_domains = Vec::new();
        let mut shared_regions = Vec::new();
        let mut pipes = Vec::new();
        let mut alive_domain_ids = vec![self.world.domain.id.0];

        seen_worlds.insert(crate::durable::world_key(&self.world));
        queue.push_back(Arc::clone(&self.world));

        while let Some(w) = queue.pop_front() {
            // 1. Live §14 spawned children & fork twins owned by `w`.
            for ch in w.ordered_live_cut_children() {
                if ch.domain.terminal_exit().is_none()
                    && seen_worlds.insert(crate::durable::world_key(&ch))
                {
                    ch.check_host_caps_durable()
                        .map_err(RuntimeSnapshotError::NonDurable)?;
                    let ch_img = capture_world_page_image(&ch);
                    let ch_grown = *ch.grown_mem_bytes.lock().unwrap_or_else(|e| e.into_inner());
                    let ch_host_caps = ch.snapshot_all_host_caps();
                    alive_domain_ids.push(ch.domain.id.0);
                    sub_domains.push(SubDomainCheckpoint {
                        world: Arc::downgrade(&ch),
                        mem: ch_img,
                        grown_mem_bytes: ch_grown,
                        host_caps: ch_host_caps,
                    });
                    queue.push_back(ch);
                }
            }

            // 2. LiveOffer targets, SharedRegions, and PipeEnds referenced by `w`'s powerbox.
            let (discovered_worlds, discovered_regions, discovered_pipes) = {
                let pb = w.powerbox.lock_read();
                let mut dw = Vec::new();
                let mut dr = Vec::new();
                let mut dp = Vec::new();
                for (_, entry) in pb.caps.live() {
                    match &entry.kind {
                        CapKind::LiveOffer(lo) => {
                            if Arc::as_ptr(&lo.target.runtime) as usize == root_rt
                                && lo.target.domain.terminal_exit().is_none()
                            {
                                dw.push(Arc::clone(&lo.target));
                            }
                        }
                        CapKind::SharedRegion { region, .. } => {
                            dr.push(Arc::clone(region));
                        }
                        CapKind::PipeEnd(end) => {
                            dp.push(Arc::clone(end.pipe()));
                        }
                        _ => {}
                    }
                }
                (dw, dr, dp)
            };

            for target in discovered_worlds {
                if seen_worlds.insert(crate::durable::world_key(&target)) {
                    target
                        .check_host_caps_durable()
                        .map_err(RuntimeSnapshotError::NonDurable)?;
                    let t_img = capture_world_page_image(&target);
                    let t_grown = *target
                        .grown_mem_bytes
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let t_host_caps = target.snapshot_all_host_caps();
                    alive_domain_ids.push(target.domain.id.0);
                    sub_domains.push(SubDomainCheckpoint {
                        world: Arc::downgrade(&target),
                        mem: t_img,
                        grown_mem_bytes: t_grown,
                        host_caps: t_host_caps,
                    });
                    queue.push_back(target);
                }
            }

            for reg in discovered_regions {
                if seen_regions.insert(reg.region_id()) {
                    let bytes = reg.snapshot_bytes();
                    shared_regions.push((Arc::downgrade(&reg), bytes));
                }
            }

            for pipe in discovered_pipes {
                if seen_pipes.insert(pipe.id) {
                    let snap = pipe.snapshot();
                    pipes.push((Arc::downgrade(&pipe), snap.buffered));
                }
            }
        }

        Ok(SessionCheckpoint {
            mem,
            used_fuel,
            grown_mem_bytes,
            host_caps,
            sub_domains,
            shared_regions,
            pipes,
            alive_domain_ids,
        })
    }

    /// Rewind this idle [`DomainSession`] and its entire live subtree in-place to `cp`, restoring
    /// root & descendant domain memory, host-capability states, `SharedRegion` bytes, `PipeState`
    /// buffers, fuel accounting, and reconciling any opt-in [`crate::observe::DomainObserver`]
    /// (`#3391`, `#3424`).
    pub fn restore_checkpoint(
        &mut self,
        cp: &SessionCheckpoint,
    ) -> Result<(), temen_snapshot::runtime::RuntimeSnapshotError> {
        use std::collections::HashSet;
        use temen_kernel::SharedBacking;
        use temen_snapshot::runtime::RuntimeSnapshotError;

        if self.closed.load(Ordering::Acquire) || self.world.domain.terminal_exit().is_some() {
            return Err(RuntimeSnapshotError::Malformed(
                "cannot restore checkpoint into a closed DomainSession",
            ));
        }
        restore_world_page_image(&self.world, cp.mem.as_ref())?;
        for sub in &cp.sub_domains {
            let Some(sub_world) = sub.world.upgrade() else {
                return Err(RuntimeSnapshotError::Malformed(
                    "SessionCheckpoint descendant domain no longer alive",
                ));
            };
            restore_world_page_image(&sub_world, sub.mem.as_ref())?;
            sub_world
                .restore_all_host_caps(&sub.host_caps)
                .map_err(RuntimeSnapshotError::Malformed)?;
            *sub_world
                .grown_mem_bytes
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = sub.grown_mem_bytes;
        }
        for (weak_reg, bytes) in &cp.shared_regions {
            if let Some(reg) = weak_reg.upgrade() {
                if reg.len() as usize == bytes.len() {
                    reg.write_from(0, bytes);
                }
            }
        }
        for (weak_pipe, buffered) in &cp.pipes {
            if let Some(pipe) = weak_pipe.upgrade() {
                pipe.restore_buffered(buffered);
            }
        }
        // Terminate any child domains spawned after this checkpoint so the live subtree matches
        // the checkpoint causally.
        let alive_set: HashSet<u32> = cp.alive_domain_ids.iter().copied().collect();
        for ch in self.world.ordered_live_cut_children() {
            if !alive_set.contains(&ch.domain.id.0) {
                ch.finish_domain(ContextExit::Exited(0));
            }
        }
        if let Some(obs) = self.world.runtime.observer() {
            obs.rewind_to_domains(&cp.alive_domain_ids);
        }
        self.world
            .restore_all_host_caps(&cp.host_caps)
            .map_err(RuntimeSnapshotError::Malformed)?;
        *self
            .world
            .grown_mem_bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = cp.grown_mem_bytes;
        self.set_fuel_used(cp.used_fuel);
        Ok(())
    }

    /// Snapshot this idle [`DomainSession`]'s memory (`PageImage`), powerbox handles, budgets,
    /// §22 JIT tables, host capability blobs (`TAG_HOST_CAPS`), and any suspended fibers into
    /// canonical v60 wire bytes without closing or mutating the session (`#3318`).
    pub fn freeze_idle(&self) -> Result<Vec<u8>, temen_snapshot::runtime::RuntimeSnapshotError> {
        if self.closed.load(Ordering::Acquire) || self.world.domain.terminal_exit().is_some() {
            return Err(temen_snapshot::runtime::RuntimeSnapshotError::Malformed(
                "cannot freeze a closed DomainSession",
            ));
        }
        self.world.quiesce_and_capture(0)
    }

    /// Borrow a [`crate::LiveOfferHandle`] targeting `export_idx` of this session's root domain,
    /// suitable for passing to another domain or thawed cut via [`crate::GrantKind::LiveOffer`]
    /// (`#3373`).
    pub fn live_offer(&self, export_idx: u32) -> Result<crate::LiveOfferHandle, Trap> {
        let eng = self.world.engine();
        if (export_idx as usize) >= eng.impl_exports().len() {
            return Err(Trap::CapFault);
        }
        Ok(crate::LiveOfferHandle {
            target: Arc::clone(&self.world),
            export_idx,
        })
    }

    /// Restore an idle [`DomainSession`] from a decoded canonical v60
    /// [`temen_snapshot::runtime::RuntimeArtifact`] (e.g. produced by [`Self::freeze_idle`]),
    /// preserving guest memory, powerbox handles, budgets, §22 JIT tables, `TAG_HOST_CAPS`, and
    /// any suspended fibers (`#3318`).
    pub fn from_artifact(
        engine: Engine,
        art: &temen_snapshot::runtime::RuntimeArtifact,
        cfg: RunConfig,
    ) -> Result<DomainSession, temen_snapshot::runtime::RuntimeSnapshotError> {
        use temen_snapshot::runtime::RuntimeSnapshotError;
        if art.context_frames.iter().any(|cf| {
            !matches!(
                cf.kind,
                temen_snapshot::runtime::ContextFramesKind::Fiber(_)
            )
        }) || art.threads.iter().any(|t| t.completed.is_none())
            || !art.serve_handlers.is_empty()
            || art.detached_children.iter().any(|c| c.artifact.is_some())
            || !art.twins.is_empty()
        {
            return Err(RuntimeSnapshotError::Malformed(
                "DomainSession::from_artifact requires an idle snapshot without active threads/root",
            ));
        }
        let mode = cfg.mode;
        #[cfg(not(target_family = "wasm"))]
        let deadline = cfg.deadline;
        let held_exports = Self::build_held_exports(&engine);
        let restored = restore_cut_from_artifact(engine, 0, &[], art, cfg, true)?;
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        let held_cranelift = Self::extract_held_cranelift(&restored.world);
        Ok(DomainSession {
            world: restored.world,
            mode,
            #[cfg(not(target_family = "wasm"))]
            deadline,
            closed: AtomicBool::new(false),
            held_exports,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            held_cranelift,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            held_bridge_cache: Mutex::new(None),
        })
    }

    /// Invoke function `func_idx` with `args` against this session's live [`DomainWorld`].
    pub fn call_func(&mut self, func_idx: u32, args: &[i64]) -> RunOutput {
        self.world.set_active_entry_func(func_idx);
        if self.closed.load(Ordering::Acquire) || self.world.domain.terminal_exit().is_some() {
            let exit = self
                .world
                .domain
                .terminal_exit()
                .unwrap_or(ContextExit::Trapped(Trap::Killed));
            return RunOutput {
                exit,
                fuel_used: self.fuel_used(),
                memory: self.world.guest_mem_arc(),
                snapshot: None,
                trap_backtrace: Vec::new(),
                trap_fiber: None,
                fault_addr: None,
                notes: self.world.runtime.take_notes(),
                twin_traps: Vec::new(),
                vcpus_spawned: u64::from(self.world.next_carrier.load(Ordering::Relaxed)),
                result_types: self.world.active_result_types(),
                jit_tables: self.world.capture_jit_tables(),
                powerbox: Box::new(self.world.capture_powerbox_summary()),
                domain_tree: self.world.runtime.domain_tree_report().map(Box::new),
            };
        }

        #[cfg(not(target_family = "wasm"))]
        let _deadline_guard = self
            .deadline
            .map(|d| DeadlineGuard::arm(self.world.ctl.clone(), d));

        let root_lane = match LaneGuard::acquire(&self.world.budgets, self.world.domain.budget) {
            Some(g) => g,
            None => {
                self.close_with(ContextExit::Trapped(Trap::ThreadFault));
                return RunOutput {
                    exit: ContextExit::Trapped(Trap::ThreadFault),
                    fuel_used: self.fuel_used(),
                    memory: self.world.guest_mem_arc(),
                    snapshot: None,
                    trap_backtrace: Vec::new(),
                    trap_fiber: None,
                    fault_addr: None,
                    notes: self.world.runtime.take_notes(),
                    twin_traps: Vec::new(),
                    vcpus_spawned: u64::from(self.world.next_carrier.load(Ordering::Relaxed)),
                    result_types: self.world.active_result_types(),
                    jit_tables: self.world.capture_jit_tables(),
                    powerbox: Box::new(self.world.capture_powerbox_summary()),
                    domain_tree: self.world.runtime.domain_tree_report().map(Box::new),
                };
            }
        };

        let img = self.world.image();
        let exit = match &img.engine {
            Engine::Bytecode(code) => {
                let exec = match ExecState::new_entry(code, func_idx, args) {
                    Ok(e) => e,
                    Err(t) => {
                        drop(img);
                        drop(root_lane);
                        self.close_with(ContextExit::Trapped(t));
                        return RunOutput {
                            exit: ContextExit::Trapped(t),
                            fuel_used: self.fuel_used(),
                            memory: self.world.guest_mem_arc(),
                            snapshot: None,
                            trap_backtrace: Vec::new(),
                            trap_fiber: None,
                            fault_addr: None,
                            notes: self.world.runtime.take_notes(),
                            twin_traps: Vec::new(),
                            vcpus_spawned: u64::from(
                                self.world.next_carrier.load(Ordering::Relaxed),
                            ),
                            result_types: self.world.active_result_types(),
                            jit_tables: self.world.capture_jit_tables(),
                            powerbox: Box::new(self.world.capture_powerbox_summary()),
                            domain_tree: self.world.runtime.domain_tree_report().map(Box::new),
                        };
                    }
                };
                drop(img);
                let task = CarrierTask::new_root(&self.world, exec);
                match self.mode {
                    RunMode::Cooperative => {
                        let _root_lane = root_lane;
                        drive_cooperative_ex(&self.world, task, Vec::new(), false)
                    }
                    RunMode::Parallel => {
                        let (mut exit, root_tls) =
                            drive_parallel_task(&self.world, CarrierId(0), task, Some(root_lane));
                        finish_parallel_freeze_capture(&self.world, root_tls, &mut exit, false);
                        if exit.is_domain_terminal() || self.world.is_frame_freezing() {
                            self.world.finish_domain(exit.clone());
                            self.world.join_all_os_threads();
                        } else {
                            self.world
                                .runtime
                                .shutdown_child_domains(self.world.domain.id);
                            self.world.runtime.join_process_threads();
                        }
                        self.world.domain.terminal_exit().unwrap_or(exit)
                    }
                }
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(_) => {
                drop(img);
                crate::cranelift::run_cranelift_session_call(
                    &self.world,
                    func_idx,
                    args,
                    0,
                    Some(root_lane),
                )
            }
        };

        if exit.is_domain_terminal() || self.world.is_frame_freezing() {
            self.closed.store(true, Ordering::Release);
            self.world.runtime.shutdown_all_domains();
            self.world.join_all_os_threads();
            self.world.clear_fibers();
            self.world.runtime.join_process_threads();
        }

        RunOutput {
            exit,
            fuel_used: self.fuel_used(),
            memory: self.world.guest_mem_arc(),
            snapshot: self.world.take_captured_snapshot(),
            trap_backtrace: self.world.take_trap_backtrace(),
            trap_fiber: self.world.take_trap_fiber(),
            fault_addr: self.world.take_fault_addr(),
            notes: self.world.runtime.take_notes(),
            twin_traps: self.world.collect_twin_traps(),
            vcpus_spawned: u64::from(self.world.next_carrier.load(Ordering::Relaxed)),
            result_types: self.world.active_result_types(),
            jit_tables: self.world.capture_jit_tables(),
            powerbox: Box::new(
                self.world
                    .capture_powerbox_summary_inner(self.closed.load(Ordering::Acquire)),
            ),
            domain_tree: self.world.runtime.domain_tree_report().map(Box::new),
        }
    }

    /// Point-in-time domain-tree and telemetry report when `RunConfig::observe_domains` is enabled (`#3407`).
    pub fn domain_tree_report(&self) -> Option<crate::DomainTreeReport> {
        self.world.runtime.domain_tree_report()
    }

    /// Resolve exported function `name` and invoke it with `args`.
    pub fn call_export(&mut self, name: &str, args: &[i64]) -> Result<RunOutput, Trap> {
        let func_idx = self
            .world
            .image()
            .engine
            .export_func(name)
            .ok_or(Trap::IndirectCallType)?;
        Ok(self.call_func(func_idx, args))
    }

    /// Access this session's live [`GuestMem`] window (if the module declared memory).
    pub fn memory(&self) -> Option<Arc<dyn GuestMem>> {
        self.world.guest_mem_arc()
    }

    /// Access this session's shared [`BudgetTree`] (e.g. to inspect live node count / reclamation).
    pub fn budgets(&self) -> &Arc<BudgetTree> {
        &self.world.budgets
    }

    /// Access this session's live [`BytecodeMem`] window (if running `Engine::Bytecode` with memory).
    pub fn bytecode_mem(&self) -> Option<Arc<BytecodeMem>> {
        self.world.image().bytecode_mem.clone()
    }

    /// Log2 virtual reservation size of this session's window (`0` if memoryless).
    pub fn reserved_log2(&self) -> u8 {
        self.world
            .image()
            .bytecode_mem
            .as_ref()
            .map_or(0, |m| m.reserved_log2())
    }

    /// Start one embedder-pumped cooperative call (e.g. a reactor frame `tick`) over this
    /// persistent session's live [`DomainWorld`] with optional browser wasm-JIT tier-up.
    pub fn begin_pump(
        &mut self,
        func_idx: u32,
        args: &[i64],
        tierup: crate::tierup::TierUpConfig,
    ) -> Result<CoopPump, Trap> {
        CoopPump::over_persistent_world(Arc::clone(&self.world), func_idx, args, tierup)
    }

    /// Handle for out-of-band pause / interrupt / kill / freeze control of this session's domain.
    pub fn domain_ctl(&self) -> DomainControl {
        self.world.ctl.clone()
    }

    /// Total fuel consumed across all calls in this session so far.
    pub fn fuel_used(&self) -> u64 {
        self.world
            .budgets
            .snapshot()
            .first()
            .map(|s| s.used_fuel)
            .unwrap_or(0)
    }

    /// Restore root `used_fuel` when rewinding an in-memory checkpoint (`Moment`, `#3361`).
    pub fn set_fuel_used(&self, used_fuel: u64) {
        self.world.budgets.set_root_used_fuel(used_fuel);
    }

    /// Total compiled code bytes currently retained across all non-compacted §22 guest-JIT units.
    pub fn jit_code_bytes(&self) -> usize {
        self.world
            .jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .live_code_bytes()
    }

    /// Quiescent §22 compaction: drop every compiled unit neither held by a live `CapKind::JitCode`
    /// handle in this domain's powerbox nor occupying a live `Jit.install` dispatch slot. Returns
    /// the number of reclaimed units.
    pub fn compact_jit(&mut self) -> usize {
        crate::powerbox::compact_jit_world(&self.world, false)
    }

    /// Re-arm this session's root fuel ceiling for a fresh quiescent prompt activation (`#2113`),
    /// optionally clearing any suspended fibers left behind by the previous prompt (`#3020`).
    pub fn reset_prompt_activation(&mut self, fuel: u64, clear_fibers: bool) {
        self.world.budgets.reset_root_fuel(fuel);
        if clear_fibers {
            self.world.clear_fibers();
        }
    }

    /// Write `bytes` directly into this session's live guest window at `off` (clamped to window
    /// bounds), returning the number of bytes written.
    pub fn seed_window(&mut self, off: usize, bytes: &[u8]) -> usize {
        let Some(mem) = self.world.guest_mem_arc() else {
            return 0;
        };
        let win = mem.window_size() as usize;
        let end = off.saturating_add(bytes.len()).min(win);
        if off >= end {
            return 0;
        }
        let n = end - off;
        if mem.write_bytes(off as u64, &bytes[..n]).is_ok() {
            n
        } else {
            0
        }
    }

    /// Copy up to `len` bytes starting at `off` out of this session's live guest window (zero-padded
    /// if the window is smaller than `off + len` or if any page is unreadable).
    pub fn read_window(&self, off: usize, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let Some(mem) = self.world.guest_mem_arc() else {
            return out;
        };
        let win = mem.window_size() as usize;
        let end = off.saturating_add(len).min(win);
        if off >= end {
            return out;
        }
        let n = end - off;
        if mem.read_bytes(off as u64, &mut out[..n]).is_err() {
            // Fall back to page-by-page copy so unreadable guard pages (e.g. NULL guard [0..16384))
            // stay zero-filled instead of failing the entire prefix read.
            let page = 4096usize;
            let mut pos = 0usize;
            while pos < n {
                let addr = off + pos;
                let step = (page - (addr % page)).min(n - pos);
                let _ = mem.read_bytes(addr as u64, &mut out[pos..pos + step]);
                pos += step;
            }
        }
        out
    }

    /// Run the entry function of a **held** domain (`RunConfig::held = true`). Once `entry_func`
    /// returns cleanly, the domain transitions to resting (releasing any waiting child live-offer
    /// calls) and stays alive for concurrent [`Self::call_held`] activations until
    /// [`Self::finish_held`] or a terminal trap/exit.
    pub fn start_held(&mut self, entry_func: u32, args: &[i64]) -> Result<Vec<i64>, Trap> {
        let out = self.call_func(entry_func, args);
        match out.exit {
            ContextExit::Returned(vals) => Ok(vals),
            ContextExit::Trapped(t) => Err(t),
            ContextExit::Exited(code) => Err(Trap::Exit(code)),
        }
    }

    /// Invoke `(export_idx, op)` on this resting **held** domain on the calling thread, burning
    /// caller-lent `fuel` (`u64::MAX` = unlimited) and serializing through the domain's shared
    /// `Single` activation gate (which releases across parks).
    pub fn call_held(
        &self,
        export_idx: u32,
        op: u32,
        args: &[i64],
        fuel: &mut u64,
    ) -> crate::HeldCallOutcome {
        if self.is_held_closed() {
            return crate::HeldCallOutcome::Failed(temen_ir::errno::EBADF);
        }
        let Some(meta) = self
            .held_exports
            .get(export_idx as usize)
            .and_then(|ops| ops.get(op as usize))
            .filter(|m| m.arity != usize::MAX)
        else {
            return crate::HeldCallOutcome::Failed(if self.is_held_closed() {
                temen_ir::errno::EBADF
            } else {
                temen_ir::errno::EINVAL
            });
        };
        if args.len() != meta.arity {
            return crate::HeldCallOutcome::Failed(temen_ir::errno::EINVAL);
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some((ref compiled, ref kmem)) = self.held_cranelift {
            return crate::cranelift::run_cranelift_held_activation(
                &self.world,
                compiled,
                kmem,
                &self.held_bridge_cache,
                meta.func_idx,
                args,
                fuel,
            );
        }
        #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
        let _ = (meta, fuel);
        crate::HeldCallOutcome::Failed(temen_ir::errno::EINVAL)
    }

    /// Whether this held domain has ended (explicitly finished, or ended by a trap/exit).
    #[inline]
    pub fn is_held_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
            || self.world.domain.poll_flags().contains(PollFlags::ENDED)
    }

    /// End this held domain, wake and drain all in-flight activations, tear down background
    /// threads and child domains, and return the terminal `Option<Trap>` (`None` if ended cleanly).
    pub fn finish_held(&self) -> Option<Trap> {
        let already = self.world.domain.terminal_exit();
        self.close_with(
            already
                .clone()
                .unwrap_or_else(|| ContextExit::Returned(Vec::new())),
        );
        match self.world.domain.terminal_exit().or(already) {
            Some(ContextExit::Trapped(t)) => Some(t),
            Some(ContextExit::Exited(code)) => Some(Trap::Exit(code)),
            _ => None,
        }
    }

    fn close_with(&self, exit: ContextExit) {
        if !self.closed.swap(true, Ordering::AcqRel) {
            self.world.finish_domain(exit);
            self.world.runtime.shutdown_all_domains();
            if let Some(ref held) = self.world.held {
                held.wait_for_zero_active();
                let cached = held.cached_ctx.swap(0, Ordering::AcqRel);
                if cached != 0 {
                    self.world.domain.finish_context(ContextId(cached - 1));
                }
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            {
                *self
                    .held_bridge_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = None;
            }
            self.world.join_all_os_threads();
            self.world.clear_fibers();
            self.world.runtime.join_process_threads();
        }
    }
}

impl Drop for DomainSession {
    fn drop(&mut self) {
        self.close_with(ContextExit::Returned(Vec::new()));
    }
}

/// Outcome of one [`CoopPump::pump`] or [`CoopPump::pump_for`] pass (`#3204`, `#3191`).
pub enum PumpStep {
    /// No task is currently runnable (all remaining tasks are parked or paused); the embedder may
    /// deliver external input / unpause / advance virtual time and call `pump()` again.
    Idle {
        /// Earliest pending relative timeout in nanoseconds, if any parked task has a finite
        /// deadline.
        next_deadline_ns: Option<u64>,
    },
    /// Slice budget passed to [`CoopPump::pump_for`] was exhausted; runnable work remains.
    Paused,
    /// A guest parked on a host-completed [`crate::DeclaredCapHub`] call (`id`). Answer via
    /// [`crate::DeclaredCapHub::provide_cap`] and pump again.
    CapPark { id: u64 },
    /// A task hit an eligible tier-up call or whole-process leaf start (`#926`, `#1896`, `#2248`).
    /// Run `module`'s emitted `func(argv)` on the host, then call [`CoopPump::deliver_tierup`]
    /// (or [`CoopPump::deliver_tierup_trap`]).
    TierUp {
        module: u32,
        func: u32,
        argv: Box<[i64]>,
        mapped: u64,
        memory: Option<u32>,
    },
    /// A parked bounce inside a suspending leaf (`LeafOffer::parks`) completed; resume the
    /// suspended wasm frame with `results`.
    Resume { results: Box<[i64]> },
    /// A task invoked a §22 guest-JIT unit that has emitted wasm (`RunConfig::jit_wasm_emitter`).
    /// Run `wasm`'s entry with `argv`, then call [`CoopPump::deliver_jit_invoke_vals`] (or
    /// [`CoopPump::deliver_jit_invoke_trap`]).
    JitInvoke {
        code: i32,
        wasm: Arc<[u8]>,
        argv: Box<[i64]>,
        params: Box<[temen_ir::ValType]>,
        results: Box<[temen_ir::ValType]>,
        mapped: u64,
        memory: Option<u32>,
    },
    /// Root domain completed.
    Done(RunOutput),
}

struct ProgramSlot {
    digest: [u8; 32],
    /// `None` for unlinked monolithic modules (deduplicated by `digest`); `Some(domain_id)` for
    /// Stage 4 PIC linked domains so sibling domains with distinct capabilities (`holds_jit`,
    /// `import_sync`) or table sizes never alias each other's GOT / eligibility while threads
    /// inside the same domain share one slot (compiled library `WebAssembly.Module`s stay shared).
    domain_id: Option<temen_kernel::DomainId>,
    module_emit: Option<Option<crate::tierup::ProgramEmit>>,
}

struct PendingTierUp {
    entry: CoopEntry,
    dst: TierUpDst,
}

struct PendingJit {
    entry: CoopEntry,
}

/// Embedder-pumped single-threaded cooperative session over `Engine::Bytecode` + [`DomainWorld`]
/// (`#3204`, `#3191`). Works identically on native and wasm32/wasm64 without blocking a host
/// thread, with opt-in browser wasm-JIT tier-up, §22 `JitInvoke` surfacing, `DeclaredCapHub`
/// `CapPark` surfacing, and slice-bounded `pump_for`.
pub struct CoopPump {
    root_world: Arc<DomainWorld>,
    persistent_root: bool,
    runnable: VecDeque<CoopEntry>,
    parked: Vec<ParkedCoop>,
    paused: Vec<CoopEntry>,
    done: Option<ContextExit>,
    tierup: crate::tierup::TierUpConfig,
    programs: Vec<ProgramSlot>,
    pending_tierup: Option<PendingTierUp>,
    pending_jit: Option<PendingJit>,
    last_emitted_work: u64,
    /// When pumping `Engine::Cranelift` (or a `RunMode::Parallel` persistent `DomainSession` on
    /// native), delegates to [`crate::ParallelRun`] over the same [`DomainWorld`] (`#2561`,
    /// `#2662`, `INVARIANTS.md` #15).
    parallel_held: Option<crate::ParallelRun>,
}

impl CoopPump {
    /// Construct a fresh embedder-pumped session targeting `entry_func(args)` on
    /// `Engine::Bytecode` or `Engine::Cranelift` (`#2561`).
    pub fn new(
        engine: Engine,
        entry_func: u32,
        args: &[i64],
        cfg: RunConfig,
    ) -> Result<CoopPump, Trap> {
        Self::new_with_tierup(
            engine,
            entry_func,
            args,
            cfg,
            crate::tierup::TierUpConfig::default(),
        )
    }

    /// Construct a fresh embedder-pumped session with browser wasm-JIT tier-up
    /// configuration (`#926`, `#1896`, `#2248`, `#2561`).
    pub fn new_with_tierup(
        engine: Engine,
        entry_func: u32,
        args: &[i64],
        mut cfg: RunConfig,
        tierup: crate::tierup::TierUpConfig,
    ) -> Result<CoopPump, Trap> {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        let is_cranelift = matches!(engine, Engine::Cranelift(_));
        #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
        let is_cranelift = false;
        cfg.mode = if is_cranelift {
            RunMode::Parallel
        } else {
            RunMode::Cooperative
        };
        cfg.external_wake = true;
        let world = DomainWorld::new(engine, cfg)?;
        Self::build_over_world(world, None, entry_func, args, tierup, false)
    }

    /// Construct a fresh embedder-pumped cooperative session over a Stage 4 compile-once PIC
    /// [`crate::LinkedProgram`] (`#3515`), sharing [`Self::build_over_world`] (Invariant 15).
    pub fn new_linked(
        prog: &crate::pic_link::LinkedProgram,
        args: &[i64],
        cfg: RunConfig,
    ) -> Result<CoopPump, Trap> {
        Self::new_linked_with_tierup(prog, args, cfg, crate::tierup::TierUpConfig::default())
    }

    /// Construct a fresh embedder-pumped cooperative session over a Stage 4 compile-once PIC
    /// [`crate::LinkedProgram`] with browser wasm-JIT tier-up (`#3515` Slice 2).
    pub fn new_linked_with_tierup(
        prog: &crate::pic_link::LinkedProgram,
        args: &[i64],
        mut cfg: RunConfig,
        tierup: crate::tierup::TierUpConfig,
    ) -> Result<CoopPump, Trap> {
        cfg.mode = RunMode::Cooperative;
        cfg.external_wake = true;
        let (entry_lib, entry_func) = prog.entry();
        let world = DomainWorld::new_linked(prog, entry_lib, entry_func, cfg)?;
        Self::build_over_world(
            world,
            Some(entry_lib as u32),
            entry_func,
            args,
            tierup,
            false,
        )
    }

    /// Restore an embedder-pumped cooperative session from a decoded canonical v61
    /// [`temen_snapshot::runtime::RuntimeArtifact`] (e.g. produced by [`Self::freeze_now`]),
    /// preserving mid-flight frames, memory, powerbox handles, and tier-up configuration (`#3357`).
    pub fn from_artifact(
        engine: Engine,
        entry_func: u32,
        entry_args: &[i64],
        art: &temen_snapshot::runtime::RuntimeArtifact,
        mut cfg: RunConfig,
        tierup: crate::tierup::TierUpConfig,
    ) -> Result<CoopPump, temen_snapshot::runtime::RuntimeSnapshotError> {
        use temen_snapshot::runtime::RuntimeSnapshotError;
        if !matches!(engine, Engine::Bytecode(_)) {
            return Err(RuntimeSnapshotError::Malformed(
                "CoopPump::from_artifact requires Engine::Bytecode",
            ));
        }
        cfg.mode = RunMode::Cooperative;
        cfg.external_wake = true;
        let restored = restore_cut_from_artifact(engine, entry_func, entry_args, art, cfg, false)?;
        let root_task = restored.root_task.ok_or(RuntimeSnapshotError::Malformed(
            "thawed CoopPump cut missing root task",
        ))?;
        let world = restored.world;
        if !tierup.root.is_empty()
            || tierup.root_fallback.is_some()
            || tierup.leaf.is_some()
            || tierup.modules.is_some()
            || tierup.linked.is_some()
        {
            world.runtime.set_handoff(false);
        }
        let root_digest = {
            let img = world.image();
            world.module_digest.unwrap_or_else(|| {
                img.code()
                    .source_module
                    .as_deref()
                    .map(crate::durable::module_digest)
                    .unwrap_or([0u8; 32])
            })
        };
        let root_domain_id = world
            .bytecode_fn_table()
            .is_some_and(|t| t.is_linked())
            .then_some(world.domain.id);
        let mut root_entry = CoopEntry::new(Arc::clone(&world), root_task, world.make_fuel_cell());
        let mut pump = CoopPump {
            root_world: world,
            persistent_root: false,
            runnable: VecDeque::new(),
            parked: Vec::new(),
            paused: Vec::new(),
            done: None,
            tierup,
            programs: vec![ProgramSlot {
                digest: root_digest,
                domain_id: root_domain_id,
                module_emit: None,
            }],
            pending_tierup: None,
            pending_jit: None,
            last_emitted_work: 0,
            parallel_held: None,
        };
        // Mid-flight thawed tasks cannot be offered as fresh entry leaves; attach region tier-up
        // metadata only (`allow_leaf = false`).
        Self::attach_program_with(
            &pump.tierup,
            &mut pump.programs,
            &mut root_entry,
            entry_func,
            entry_args.to_vec(),
            true,
            false,
            false,
        );
        pump.runnable.push_back(root_entry);
        for (extra_world, extra_task) in restored.coop_extra_tasks {
            let mut extra_entry = CoopEntry::new(
                Arc::clone(&extra_world),
                extra_task,
                extra_world.make_fuel_cell(),
            );
            let is_root = extra_world.domain.id == pump.root_world.domain.id;
            Self::attach_program_with(
                &pump.tierup,
                &mut pump.programs,
                &mut extra_entry,
                0,
                Vec::new(),
                is_root,
                false,
                false,
            );
            pump.runnable.push_back(extra_entry);
        }
        Ok(pump)
    }

    /// Construct an embedder-pumped cooperative call over a persistent [`DomainWorld`] owned by a
    /// [`DomainSession`] (such as a browser reactor's per-frame `tick` call).
    pub(crate) fn over_persistent_world(
        world: Arc<DomainWorld>,
        entry_func: u32,
        args: &[i64],
        tierup: crate::tierup::TierUpConfig,
    ) -> Result<CoopPump, Trap> {
        Self::build_over_world(world, None, entry_func, args, tierup, true)
    }

    fn build_over_world(
        world: Arc<DomainWorld>,
        linked_entry_lib: Option<u32>,
        entry_func: u32,
        args: &[i64],
        tierup: crate::tierup::TierUpConfig,
        persistent_root: bool,
    ) -> Result<CoopPump, Trap> {
        let has_tierup = !tierup.root.is_empty()
            || tierup.root_fallback.is_some()
            || tierup.leaf.is_some()
            || tierup.modules.is_some()
            || tierup.linked.is_some();
        if has_tierup {
            // Serve handlers must run through `advance_serve_loop` so hot regions inside a
            // parent's handler surface `PumpStep::TierUp` on the parent's window (#744).
            world.runtime.set_handoff(false);
        }
        let use_parallel_held = {
            let img = world.image();
            match &img.engine {
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                Engine::Cranelift(_) => true,
                Engine::Bytecode(_) => {
                    #[cfg(not(target_family = "wasm"))]
                    {
                        persistent_root
                            && linked_entry_lib.is_none()
                            && !has_tierup
                            && world.runtime.mode == RunMode::Parallel
                    }
                    #[cfg(target_family = "wasm")]
                    {
                        false
                    }
                }
            }
        };
        if use_parallel_held {
            let par = crate::ParallelRun::over_world_held(
                Arc::clone(&world),
                entry_func,
                args,
                persistent_root,
            )?;
            return Ok(CoopPump {
                root_world: world,
                persistent_root,
                runnable: VecDeque::new(),
                parked: Vec::new(),
                paused: Vec::new(),
                done: None,
                tierup,
                programs: Vec::new(),
                pending_tierup: None,
                pending_jit: None,
                last_emitted_work: 0,
                parallel_held: Some(par),
            });
        }
        let img = world.image();
        let root_exec = match &img.engine {
            Engine::Bytecode(code) => match linked_entry_lib {
                Some(uid) => ExecState::new_unit_entry(Arc::clone(code), uid, entry_func, args)?,
                None => ExecState::new_entry(code, entry_func, args)?,
            },
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(_) => unreachable!("Cranelift handled via ParallelRun above"),
        };
        let root_digest = world.module_digest.unwrap_or_else(|| {
            img.code()
                .source_module
                .as_deref()
                .map(crate::durable::module_digest)
                .unwrap_or([0u8; 32])
        });
        drop(img);
        let root_domain_id = world
            .bytecode_fn_table()
            .is_some_and(|t| t.is_linked())
            .then_some(world.domain.id);
        let mut root_entry = CoopEntry::new(
            Arc::clone(&world),
            CarrierTask::new_root(&world, root_exec),
            world.make_fuel_cell(),
        );
        let mut pump = CoopPump {
            root_world: world,
            persistent_root,
            runnable: VecDeque::new(),
            parked: Vec::new(),
            paused: Vec::new(),
            done: None,
            tierup,
            programs: vec![ProgramSlot {
                digest: root_digest,
                domain_id: root_domain_id,
                module_emit: None,
            }],
            pending_tierup: None,
            pending_jit: None,
            last_emitted_work: 0,
            parallel_held: None,
        };
        pump.attach_program(&mut root_entry, entry_func, args.to_vec(), true, false);
        pump.runnable.push_back(root_entry);
        Ok(pump)
    }

    fn register_linked_program_in(
        programs: &mut Vec<ProgramSlot>,
        digest: [u8; 32],
        domain_id: temen_kernel::DomainId,
        is_root: bool,
    ) -> u32 {
        if is_root {
            if programs.is_empty() {
                programs.push(ProgramSlot {
                    digest,
                    domain_id: Some(domain_id),
                    module_emit: None,
                });
            } else {
                programs[0].digest = digest;
                programs[0].domain_id = Some(domain_id);
            }
            return 0;
        }
        if let Some(idx) = programs
            .iter()
            .enumerate()
            .find_map(|(i, p)| (p.domain_id == Some(domain_id)).then_some(i))
        {
            return idx as u32;
        }
        let idx = programs.len() as u32;
        programs.push(ProgramSlot {
            digest,
            domain_id: Some(domain_id),
            module_emit: None,
        });
        idx
    }

    fn register_program_in(
        programs: &mut Vec<ProgramSlot>,
        world: &DomainWorld,
        is_root: bool,
    ) -> Option<(u32, [u8; 32], Arc<temen_ir::Module>)> {
        let img = world.image();
        let code = img.code();
        let m = code.source_module.clone()?;
        let digest = world.current_module_digest(code.module_digest, &m);
        if is_root {
            if programs.is_empty() {
                programs.push(ProgramSlot {
                    digest,
                    domain_id: None,
                    module_emit: None,
                });
            } else {
                programs[0].digest = digest;
                programs[0].domain_id = None;
            }
            return Some((0, digest, m));
        }
        if let Some(idx) = programs
            .iter()
            .enumerate()
            .find_map(|(i, p)| (p.digest == digest && p.domain_id.is_none()).then_some(i))
        {
            return Some((idx as u32, digest, m));
        }
        let idx = programs.len() as u32;
        programs.push(ProgramSlot {
            digest,
            domain_id: None,
            module_emit: None,
        });
        Some((idx, digest, m))
    }

    fn attach_program(
        &mut self,
        entry: &mut CoopEntry,
        entry_func: u32,
        entry_args: Vec<i64>,
        is_root: bool,
        is_child_spawn: bool,
    ) {
        Self::attach_program_with(
            &self.tierup,
            &mut self.programs,
            entry,
            entry_func,
            entry_args,
            is_root,
            is_child_spawn,
            true,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attach_program_with(
        tierup: &crate::tierup::TierUpConfig,
        programs: &mut Vec<ProgramSlot>,
        entry: &mut CoopEntry,
        entry_func: u32,
        entry_args: Vec<i64>,
        is_root: bool,
        is_child_spawn: bool,
        allow_leaf: bool,
    ) {
        // Stage 4 compile-once PIC `LinkedProgram` domain (root or §14 child, `#3515` Slice 2).
        if let Some(fn_table) = entry.world.bytecode_fn_table().filter(|t| t.is_linked()) {
            let digest = entry.world.module_digest.unwrap_or([0u8; 32]);
            let mod_id =
                Self::register_linked_program_in(programs, digest, entry.world.domain.id, is_root);
            if entry.world.is_durable_run() && !entry.world.wasm_freeze_unwind() {
                return;
            }
            let Some(ref linked_emit) = tierup.linked else {
                return;
            };
            let img = entry.world.image();
            // Fail closed unless the domain's memory is directly addressable in engine linear
            // memory (`one_span() && foreign_id().is_none()`): emitted PIC code reads both its
            // SoftMMU PTE table and its linear-memory GOT from `env.memory`.
            let mem_ok = img
                .bytecode_mem
                .as_ref()
                .is_some_and(|bm| bm.one_span() && bm.foreign_id().is_none());
            if !mem_ok {
                return;
            }
            let slot = &mut programs[mod_id as usize];
            let emit = slot
                .module_emit
                .get_or_insert_with(|| {
                    let pb = entry.world.powerbox.lock_read();
                    let import_sync = crate::tierup::import_sync_flags(
                        &pb,
                        entry.world.caps.as_ref(),
                        img.imports(),
                    );
                    let holds_jit = pb
                        .caps
                        .live()
                        .any(|(_, e)| matches!(e.kind, crate::powerbox::CapKind::Jit { .. }));
                    drop(pb);
                    linked_emit(&crate::tierup::LinkedOffer {
                        module: mod_id,
                        digest,
                        fn_table: &fn_table,
                        merged_imports: img.imports(),
                        merged_types: img.types(),
                        holds_jit,
                        import_sync,
                    })
                })
                .clone();
            if let Some(emit) = emit.filter(|e| !e.is_empty()) {
                if is_child_spawn
                    && emit
                        .eligible
                        .get(entry_func as usize)
                        .copied()
                        .unwrap_or(false)
                {
                    entry.pending_leaf = Some(PendingLeaf {
                        module: mod_id,
                        entry_func,
                        entry_args,
                        paged: emit.page_checked,
                        parks: emit.parks,
                        is_leaf: emit.parks,
                        resume: false,
                        resume_frame: None,
                    });
                }
                entry.task.exec.set_tierup(mod_id, emit);
            }
            return;
        }
        let prog = Self::register_program_in(programs, &entry.world, is_root);
        if entry.world.is_durable_run() && !entry.world.wasm_freeze_unwind() {
            return;
        }
        if let Some((_, _, ref m)) = prog {
            let img = entry.world.image();
            if crate::tierup::foreign_blocks_shared_region_emit(img.bytecode_mem.as_deref(), m) {
                return;
            }
        }
        if tierup.root.is_empty()
            && tierup.root_fallback.is_none()
            && tierup.leaf.is_none()
            && tierup.modules.is_none()
        {
            return;
        }
        if allow_leaf {
            if let (Some(ref leaf_emit), Some((mod_id, digest, ref m))) = (&tierup.leaf, &prog) {
                if is_root || !child_table_exceeds_natural(&entry.world, m) {
                    let img = entry.world.image();
                    let durable = entry.world.is_durable_run() && !entry.world.wasm_freeze_unwind();
                    let pb = entry.world.powerbox.lock_read();
                    let offered = crate::tierup::offer_leaf(
                        leaf_emit,
                        &pb,
                        entry.world.caps.as_ref(),
                        img.bytecode_mem.as_deref(),
                        durable,
                        m,
                        *mod_id as usize,
                        *digest,
                        entry_func,
                    );
                    drop(pb);
                    if let Some(leaf) = offered {
                        entry.pending_leaf = Some(PendingLeaf {
                            module: *mod_id,
                            entry_func,
                            entry_args,
                            paged: leaf.paged,
                            parks: leaf.parks,
                            is_leaf: true,
                            resume: false,
                            resume_frame: None,
                        });
                        return;
                    }
                }
            }
        }
        if is_root {
            let emit = if !tierup.root.is_empty() {
                Some(tierup.root.clone())
            } else if let (Some(ref root_emit), Some((mod_id, digest, ref m))) =
                (&tierup.root_fallback, &prog)
            {
                programs[0]
                    .module_emit
                    .get_or_insert_with(|| {
                        root_emit(&crate::tierup::ModuleOffer {
                            module: *mod_id,
                            image: m,
                            digest: *digest,
                        })
                    })
                    .clone()
            } else {
                None
            };
            if let Some(emit) = emit.filter(|e| !e.is_empty()) {
                entry.task.exec.set_tierup(0, emit);
            }
            return;
        }
        if is_child_spawn || tierup.modules.is_some() {
            if let Some((mod_id, digest, ref m)) = prog {
                if child_table_exceeds_natural(&entry.world, m) {
                    return;
                }
                let emit = if mod_id == 0 {
                    if !tierup.root.is_empty() {
                        Some(tierup.root.clone())
                    } else if let Some(ref root_emit) = tierup.root_fallback {
                        let slot = &mut programs[0];
                        slot.module_emit
                            .get_or_insert_with(|| {
                                root_emit(&crate::tierup::ModuleOffer {
                                    module: 0,
                                    image: m,
                                    digest,
                                })
                            })
                            .clone()
                    } else {
                        None
                    }
                } else if let Some(ref mod_emit) = tierup.modules {
                    let slot = &mut programs[mod_id as usize];
                    slot.module_emit
                        .get_or_insert_with(|| {
                            mod_emit(&crate::tierup::ModuleOffer {
                                module: mod_id,
                                image: m,
                                digest,
                            })
                        })
                        .clone()
                } else {
                    None
                };
                if let Some(emit) = emit {
                    if !emit.is_empty() {
                        if is_child_spawn
                            && emit
                                .eligible
                                .get(entry_func as usize)
                                .copied()
                                .unwrap_or(false)
                        {
                            entry.pending_leaf = Some(PendingLeaf {
                                module: mod_id,
                                entry_func,
                                entry_args,
                                paged: emit.page_checked,
                                parks: emit.parks,
                                is_leaf: emit.parks,
                                resume: false,
                                resume_frame: None,
                            });
                        }
                        entry.task.exec.set_tierup(mod_id, emit);
                    }
                }
            }
        }
    }

    /// Build a spawned cooperative thread entry, inheriting the parent's tier-up configuration and
    /// arming entry-level tier-up when the thread's entry function is eligible (`#1414 ED-1`).
    #[allow(clippy::too_many_arguments)]
    fn spawn_thread_entry(
        parent_tierup: Option<(u32, crate::tierup::ProgramEmit)>,
        world: Arc<DomainWorld>,
        ctx: ContextId,
        slot: u16,
        mut exec: ExecState,
        tls: i64,
        entry: Option<(u32, Vec<i64>)>,
    ) -> CoopEntry {
        let fuel = world.make_fuel_cell();
        let mut pending_leaf = None;
        if let Some((module, emit)) = parent_tierup {
            if let Some((entry_func, entry_args)) = entry {
                if emit
                    .eligible
                    .get(entry_func as usize)
                    .copied()
                    .unwrap_or(false)
                {
                    pending_leaf = Some(PendingLeaf {
                        module,
                        entry_func,
                        entry_args,
                        paged: emit.page_checked,
                        parks: emit.parks,
                        is_leaf: emit.parks,
                        resume: false,
                        resume_frame: None,
                    });
                }
            }
            exec.set_tierup(module, emit);
        }
        let mut child = CoopEntry::new(world, CarrierTask::new_thread(ctx, slot, exec, tls), fuel);
        child.pending_leaf = pending_leaf;
        child
    }

    /// Handle for out-of-band pause / interrupt / kill / freeze control of the root domain.
    pub fn domain_ctl(&self) -> DomainControl {
        self.root_world.ctl.clone()
    }

    /// Shared [`WaitIndex`] for waking parked guest contexts from the embedder.
    pub fn waits(&self) -> Arc<WaitIndex> {
        Arc::clone(&self.root_world.waits)
    }

    /// Access the live [`GuestMem`] window of the root domain (if the module declared memory).
    pub fn memory(&self) -> Option<Arc<dyn GuestMem>> {
        self.root_world.guest_mem_arc()
    }

    fn active_world(&self) -> &Arc<DomainWorld> {
        if let Some(ref pj) = self.pending_jit {
            &pj.entry.world
        } else if let Some(ref pt) = self.pending_tierup {
            &pt.entry.world
        } else {
            &self.root_world
        }
    }

    /// Opaque identifier of the task currently paused in a `TierUp` or `JitInvoke` event (`None`
    /// when no emitted call is pending).
    pub fn pending_task(&self) -> Option<u32> {
        let e = self
            .pending_jit
            .as_ref()
            .map(|p| &p.entry)
            .or_else(|| self.pending_tierup.as_ref().map(|p| &p.entry))?;
        Some((e.world.domain.id.0 << 16) | (e.task.ctx.0 & 0xFFFF))
    }

    /// Program index of the task currently paused in a `TierUp` or `Resume` event (`None` when no
    /// tier-up call is pending).
    pub fn pending_module(&self) -> Option<u32> {
        self.pending_tierup.as_ref().map(|p| match p.dst {
            TierUpDst::Frame { module, .. } | TierUpDst::Entry { module, .. } => module,
        })
    }

    /// Domain identifier of the currently active (paused or root) window.
    pub fn active_domain_id(&self) -> u32 {
        self.active_world().domain.id.0
    }

    /// True if the currently active (paused or root) event belongs to the root domain rather than
    /// a §14 detached child domain.
    pub fn is_active_root(&self) -> bool {
        self.active_world().domain.id == self.root_world.domain.id
    }

    /// Page-map mutation version of the active (paused or root) domain's window (`0` if memoryless).
    pub fn mem_map_version(&self) -> u64 {
        let img = self.active_world().image();
        img.bytecode_mem.as_ref().map_or(0, |m| m.map_version())
    }

    /// Page-map descriptor `(page_size, initial_mapped, reserved, entries)` of the active domain's
    /// window (`0 = Ro, 1 = Rw, 2 = Unmapped, 3 = Backed`).
    pub fn mem_map_info(&self) -> Option<crate::PageMapInfo> {
        let img = self.active_world().image();
        img.bytecode_mem.as_ref().map(|m| m.map_info())
    }

    /// Build the active domain's 1-level SoftMMU `u32` PTE table `(ptes, va_limit_bytes)`
    /// (`#3446`), using real `FramePool` / `SharedRegion` physical addresses on `wasm32` or
    /// `fallback_base` for foreign / flat identity windows.
    pub fn mem_build_pte_table(&self, fallback_base: u32) -> Option<(Vec<u32>, u64)> {
        let img = self.active_world().image();
        img.bytecode_mem
            .as_ref()
            .map(|m| m.build_pte_table(fallback_base))
    }

    /// Live in-place-updated SoftMMU `u32` PTE table `(byte_ptr, byte_len, covered_va_bytes)` of
    /// the active domain (`#3499`). O(1) after first init, sharing the exact same backing table as
    /// Executor 2 (`BytecodeMem::live_pagestate`).
    pub fn mem_live_pagestate(&self) -> Option<(*const u8, usize, u64)> {
        let img = self.active_world().image();
        img.bytecode_mem.as_ref().map(|m| m.live_pagestate())
    }

    /// Contiguous flat Rw prefix of the active domain's window (`None` if RO/unmapped/aliased).
    pub fn window_scalar_extent(&self) -> Option<u64> {
        let img = self.active_world().image();
        img.bytecode_mem.as_ref()?.scalar_extent()
    }

    /// Read `len` bytes from the active domain's linear memory starting at `addr`.
    pub fn read_window(&self, addr: u64, len: usize) -> Option<Vec<u8>> {
        let mem = self.active_world().guest_mem_arc()?;
        let mut buf = vec![0u8; len];
        mem.read_bytes(addr, &mut buf).ok()?;
        Some(buf)
    }

    /// Underlying backing [`temen_mem::Region`] of the active (paused or root) domain's linear
    /// memory, so the browser wasm-JIT driver can re-read a growable buffer's live base/len after
    /// `vm_map` growth or inspect a paused child process's window.
    pub fn active_region(&self) -> Option<Arc<temen_mem::Region>> {
        let img = self.active_world().image();
        img.bytecode_mem.as_ref().map(|m| Arc::clone(m.region()))
    }

    /// Active (paused or root) domain's `GuestMem` window, for host harnesses inspecting backed
    /// `SharedRegion` runs.
    pub fn active_guest_mem(&self) -> Option<Arc<dyn GuestMem>> {
        self.active_world().guest_mem_arc()
    }

    /// Mapped virtual high-water byte length of the root domain's linear memory (`#3446`).
    pub fn root_mapped_len(&self) -> u64 {
        self.root_world
            .image()
            .bytecode_mem
            .as_ref()
            .map_or(0, |m| m.mapped())
    }

    /// Mapped virtual high-water byte length of the active (paused or root) domain's linear memory (`#3446`).
    pub fn active_mapped_len(&self) -> u64 {
        self.active_world()
            .image()
            .bytecode_mem
            .as_ref()
            .map_or(0, |m| m.mapped())
    }

    /// Record the guest-relative fault address observed by an emitted wasm `MemoryFault` guard on
    /// the active domain (`#2126`).
    pub fn record_fault_addr(&self, addr: u64) {
        self.active_world().record_fault_addr(addr);
    }

    /// §22 dispatch table `table_log2` of the active domain (`0` if no `Jit` grant reserved slots).
    pub fn jit_table_log2(&self) -> u8 {
        self.active_world()
            .jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .table_log2
    }

    /// Monotonic generation of the active domain's §22 dispatch table (bumped on every
    /// install/uninstall/ref_slots publish).
    pub fn table_gen(&self) -> u32 {
        self.active_world()
            .jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .table_gen
    }

    /// Installed or `ref.func`-reserved §22 unit `(domain_id, unit_id, func_idx)` at
    /// dispatch-table `slot` (`None` if empty or a base-module/library function).
    pub fn slot_unit_func(&self, slot: u32) -> Option<(u32, u32, u32)> {
        let w = self.active_world();
        let jit = w.jit.read().unwrap_or_else(|e| e.into_inner());
        let (unit_id, func_idx) = jit.slot_unit(slot)?;
        Some((w.domain.id.0, unit_id, func_idx))
    }

    /// Installed or `ref.func`-reserved §22 unit `(domain_id, unit_id)` at dispatch-table `slot`
    /// (`None` if empty or a base-module/library function).
    pub fn slot_unit(&self, slot: u32) -> Option<(u32, u32)> {
        let (dom, unit_id, _func_idx) = self.slot_unit_func(slot)?;
        Some((dom, unit_id))
    }

    /// Emitted browser wasm-JIT bytes for §22 unit `unit_id >= 1` on the active domain.
    pub fn jit_unit_wasm(&self, unit_id: u32) -> Option<Arc<[u8]>> {
        self.active_world()
            .jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .unit_wasm(unit_id)
    }

    /// Emitted browser wasm-JIT bytes for a live §22 `JitCode` handle on the active domain.
    pub fn jit_code_wasm(&self, code_handle: i32) -> Option<Arc<[u8]>> {
        let w = self.active_world();
        let (table_idx, unit_idx) = {
            let pb = w.powerbox.lock_read();
            let slot = match pb.caps.name(code_handle) {
                temen_ir::handles::Named::Live(slot) => slot,
                _ => return None,
            };
            match pb.caps.get(slot).map(|e| &e.kind) {
                Some(CapKind::Code(crate::powerbox::CodeCap::JitUnit {
                    table_idx,
                    unit_idx,
                })) => (*table_idx, *unit_idx),
                _ => return None,
            }
        };
        let jit = w.jit.read().unwrap_or_else(|e| e.into_inner());
        jit.tables
            .get(table_idx as usize)
            .and_then(|t| t.units.get(unit_idx as usize))
            .and_then(|u| u.as_ref())
            .and_then(|u| u.wasm.clone())
    }

    /// Entry signature `(params, results)` for §22 unit `unit_id >= 1` on the active domain.
    pub fn jit_unit_sig(&self, unit_id: u32) -> Option<crate::UnitSig> {
        self.jit_unit_func_sig(unit_id, 0)
    }

    /// Signature `(params, results)` for function `func_idx` of §22 unit `unit_id >= 1` on the
    /// active domain.
    pub fn jit_unit_func_sig(&self, unit_id: u32, func_idx: u32) -> Option<crate::UnitSig> {
        let jit = self
            .active_world()
            .jit
            .read()
            .unwrap_or_else(|e| e.into_inner());
        jit.get_unit_by_id(unit_id)?.func_sig(func_idx)
    }

    /// Current process-tree memory footprint (`windows` = live domains with linear memory;
    /// `units` = registered programs).
    pub fn footprint(&self) -> crate::tierup::Footprint {
        let mut seen = std::collections::HashSet::new();
        let mut add = |w: &Arc<DomainWorld>| {
            if w.guest_mem_arc().is_some() {
                seen.insert(w.domain.id.0);
            }
        };
        add(&self.root_world);
        for e in &self.runnable {
            add(&e.world);
        }
        for p in &self.parked {
            add(&p.entry.world);
        }
        for e in &self.paused {
            add(&e.world);
        }
        if let Some(ref pt) = self.pending_tierup {
            add(&pt.entry.world);
        }
        if let Some(ref pj) = self.pending_jit {
            add(&pj.entry.world);
        }
        crate::tierup::Footprint {
            windows: seen.len(),
            units: self.programs.len(),
        }
    }

    /// Record safepoint work reported by an emitted wasm frame before calling
    /// [`Self::deliver_tierup`].
    pub fn set_emitted_work(&mut self, work: u64) {
        self.last_emitted_work = work;
    }

    /// Active vCPU's `vcpu.tls` word for the pending emitted call (`TierUp`, `JitInvoke`, or
    /// `Resume`) (`#1773`). Returns `0` when no emitted call is active.
    pub fn active_tls(&self) -> i64 {
        if let Some(ref pj) = self.pending_jit {
            pj.entry.task.tls
        } else if let Some(ref pt) = self.pending_tierup {
            pt.entry.task.tls
        } else {
            0
        }
    }

    /// Update the active vCPU's `vcpu.tls` word for the pending emitted call (`#1773`). Called by
    /// the host before every `bounce` and when emitted code returns or traps.
    pub fn set_active_tls(&mut self, tls: i64) {
        if let Some(ref mut pj) = self.pending_jit {
            pj.entry.task.tls = tls;
        } else if let Some(ref mut pt) = self.pending_tierup {
            pt.entry.task.tls = tls;
        }
    }

    /// `#1997` — draw up to `max_slice` fuel units from the pending emitted call's task `FuelCell`
    /// / `BudgetTree`. Returns `Err(Trap::Killed)` / `Err(Trap::OutOfFuel)` if the domain ended.
    pub fn draw_emitted_fuel(&mut self, max_slice: u64) -> Result<u64, Trap> {
        if let Some(ref mut pj) = self.pending_jit {
            pj.entry
                .world
                .draw_emitted_fuel(&mut pj.entry.fuel, max_slice)
        } else if let Some(ref mut pt) = self.pending_tierup {
            pt.entry
                .world
                .draw_emitted_fuel(&mut pt.entry.fuel, max_slice)
        } else {
            Ok(max_slice.min(i64::MAX as u64))
        }
    }

    /// `#1997` — refund `remaining` unburned fuel units from the pending emitted call back to its
    /// task's `FuelCell` (before a cross-tier bounce, on normal return, or on trap).
    pub fn refund_emitted_fuel(&mut self, remaining: u64) {
        if let Some(ref mut pj) = self.pending_jit {
            pj.entry
                .world
                .refund_emitted_fuel(&mut pj.entry.fuel, remaining);
        } else if let Some(ref mut pt) = self.pending_tierup {
            pt.entry
                .world
                .refund_emitted_fuel(&mut pt.entry.fuel, remaining);
        }
    }

    /// `#1997` — handle an emitted wasm-JIT `env.trap(OUT_OF_FUEL)` refill checkpoint on the
    /// pending cooperative call. Returns `Ok(Some(M - 1))` to continue, `Ok(None)` when the budget
    /// chain is exhausted, or `Err(trap)` if the domain was killed/ended.
    pub fn refill_emitted_fuel(
        &mut self,
        max_slice: u64,
        extra_burned: u64,
    ) -> Result<Option<u64>, Trap> {
        if let Some(ref mut pj) = self.pending_jit {
            pj.entry
                .world
                .refill_emitted_fuel(&mut pj.entry.fuel, max_slice, extra_burned)
        } else if let Some(ref mut pt) = self.pending_tierup {
            pt.entry
                .world
                .refill_emitted_fuel(&mut pt.entry.fuel, max_slice, extra_burned)
        } else {
            Ok(Some(max_slice.min(i64::MAX as u64).saturating_sub(1)))
        }
    }

    /// `#2280` — cooperative preemption checkpoint for a JSPI-suspending emitted leaf:
    /// - returns `Err(Trap::Killed)` / `Err(Trap::OutOfFuel)` if the domain was killed or ended,
    /// - if the domain is `PAUSED` (`SIGSTOP`) or sibling tasks/parked waits exist in the pump,
    ///   parks/requeues the leaf (`PendingLeaf { resume: true, .. }`) and returns `Ok(true)` so
    ///   JS suspends the leaf via JSPI until `PumpStep::Resume`,
    /// - otherwise returns `Ok(false)` so the leaf continues inline with zero JSPI suspend cost.
    pub fn yield_emitted_leaf(&mut self) -> Result<bool, Trap> {
        let Some(ref pt) = self.pending_tierup else {
            return Ok(false);
        };
        let (module, resume_frame) = match pt.dst {
            TierUpDst::Entry {
                module,
                parks: true,
            } => (module, None),
            TierUpDst::Frame {
                module,
                func,
                parks: true,
            } => (module, Some(func)),
            _ => return Ok(false),
        };
        let flags = pt.entry.world.domain.poll_flags();
        if flags.contains(PollFlags::ENDED) {
            return Err(Trap::OutOfFuel);
        }
        if flags.contains(PollFlags::KILL) {
            return Err(Trap::Killed);
        }
        let is_paused = flags.contains(PollFlags::PAUSED);
        let has_peers =
            !self.runnable.is_empty() || !self.parked.is_empty() || !self.paused.is_empty();
        if !is_paused && !has_peers {
            return Ok(false);
        }
        let PendingTierUp { mut entry, .. } = self
            .pending_tierup
            .take()
            .expect("checked pending_tierup above");
        entry.pending_leaf = Some(PendingLeaf {
            module,
            entry_func: 0,
            entry_args: Vec::new(),
            paged: false,
            parks: true,
            is_leaf: true,
            resume: true,
            resume_frame,
        });
        if is_paused {
            self.paused.push(entry);
        } else {
            self.runnable.push_back(entry);
        }
        Ok(true)
    }

    /// Deliver raw i64 result slots from the emitted `TierUp` call and resume the paused task.
    pub fn deliver_tierup(&mut self, vals: &[i64]) {
        let Some(PendingTierUp { mut entry, dst }) = self.pending_tierup.take() else {
            return;
        };
        let work = std::mem::take(&mut self.last_emitted_work);
        match dst {
            TierUpDst::Frame { module, func, .. } => {
                entry.task.exec.deliver_results(vals);
                entry.task.exec.emitted_returned(module, func, work);
                self.runnable.push_front(entry);
            }
            TierUpDst::Entry { .. } => {
                let exit = ContextExit::Returned(vals.to_vec());
                entry.world.refund_fuel(&mut entry.fuel);
                if let Some(slot) = entry.task.thread_slot {
                    entry.world.finish_thread(entry.task.ctx, slot, exit);
                } else if entry.world.domain.id == self.root_world.domain.id {
                    let _ = self.finish(exit);
                } else {
                    entry.world.complete_child_root(exit);
                }
            }
        }
    }

    /// Deliver a trap raised by the emitted `TierUp` call.
    pub fn deliver_tierup_trap(&mut self, trap: Trap) {
        let Some(PendingTierUp { mut entry, dst: _ }) = self.pending_tierup.take() else {
            return;
        };
        self.last_emitted_work = 0;
        let exit = entry
            .world
            .domain
            .terminal_exit()
            .unwrap_or(ContextExit::Trapped(trap));
        entry.world.refund_fuel(&mut entry.fuel);
        if let Some(slot) = entry.task.thread_slot {
            entry.world.finish_thread(entry.task.ctx, slot, exit);
        } else if entry.world.domain.id == self.root_world.domain.id {
            let _ = self.finish(exit);
        } else {
            entry.world.complete_child_root(exit);
        }
    }

    /// True when the currently executing emitted `TierUp` / `JitInvoke` domain has a pending
    /// freeze request (`PollFlags::FREEZE` or `frame_freezing`), signaling the wasm-JIT host
    /// (`env.trap(TRAP_OUT_OF_FUEL)`) to arm `ENV_FREEZE_STATE_OFF = 1` instead of refilling fuel
    /// (`#3547`).
    pub fn freeze_requested(&self) -> bool {
        let world = self
            .pending_tierup
            .as_ref()
            .map(|p| &p.entry.world)
            .or_else(|| self.pending_jit.as_ref().map(|p| &p.entry.world))
            .unwrap_or(&self.root_world);
        world.is_frame_freezing() || world.domain.poll_flags().contains(PollFlags::FREEZE)
    }

    /// Deliver canonical bottom-to-top `FrameSnap` frames captured by cooperative `temen-wasm-jit`
    /// freeze unwind (`#3547`), restoring them onto the paused task's `ExecState` (merging above
    /// any outer Bytecode caller frames for `TierUpDst::Frame`) and re-queuing the task so the
    /// next `pump()` / `pump_for()` completes `quiesce_for_frame_freeze` cleanly.
    pub fn deliver_tierup_freeze(
        &mut self,
        frames: Vec<temen_snapshot::runtime::FrameSnap>,
    ) -> Result<(), &'static str> {
        use temen_snapshot::runtime::{ContextFramesKind, ContextFramesSnap};
        let Some(PendingTierUp { mut entry, dst }) = self.pending_tierup.take() else {
            return Err("deliver_tierup_freeze called without an active pending_tierup");
        };
        self.last_emitted_work = 0;
        let kind = match entry.task.thread_slot {
            Some(slot) => ContextFramesKind::Thread(u32::from(slot)),
            None => ContextFramesKind::Root,
        };
        let snap = {
            let img = entry.world.image();
            match dst {
                TierUpDst::Entry { .. } => ContextFramesSnap {
                    kind,
                    frames,
                    setjmps: Vec::new(),
                    next_setjmp_token: 1,
                    upcall_depths: Vec::new(),
                    pending_resume: false,
                    entry_pending_safepoint: false,
                    is_fiber: false,
                },
                TierUpDst::Frame { .. } => {
                    let mut base = entry.task.exec.capture_frames(img.code(), kind)?;
                    base.frames.extend(frames);
                    base
                }
            }
        };
        let restored = {
            let img = entry.world.image();
            let fn_table = entry.world.bytecode_fn_table();
            ExecState::restore_frames(
                img.code(),
                fn_table.as_deref(),
                &snap,
                temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
            )?
        };
        entry.task.exec = restored;
        let is_root = entry.world.domain.id == self.root_world.domain.id;
        Self::attach_program_with(
            &self.tierup,
            &mut self.programs,
            &mut entry,
            0,
            Vec::new(),
            is_root,
            false,
            false,
        );
        self.runnable.push_front(entry);
        Ok(())
    }

    /// Deliver raw i64 result slots from an emitted §22 `JitInvoke` call and resume the caller.
    pub fn deliver_jit_invoke_vals(&mut self, vals: &[i64]) {
        let Some(PendingJit { mut entry }) = self.pending_jit.take() else {
            return;
        };
        entry.task.exec.deliver_results(vals);
        self.runnable.push_front(entry);
    }

    /// Deliver a trap raised by an emitted §22 `JitInvoke` call.
    pub fn deliver_jit_invoke_trap(&mut self, trap: Trap) {
        let Some(PendingJit { mut entry }) = self.pending_jit.take() else {
            return;
        };
        let exit = entry
            .world
            .domain
            .terminal_exit()
            .unwrap_or(ContextExit::Trapped(trap));
        entry.world.refund_fuel(&mut entry.fuel);
        if let Some(slot) = entry.task.thread_slot {
            entry.world.finish_thread(entry.task.ctx, slot, exit);
        } else if entry.world.domain.id == self.root_world.domain.id {
            let _ = self.finish(exit);
        } else {
            entry.world.complete_child_root(exit);
        }
    }

    /// Parameter and result slot counts for cross-tier bounce `target` (`#2688`), so foreign-memory
    /// hosts copy only the live argument/result slots instead of the whole `XCALL_MAX_SLOTS` buffer.
    pub fn bounce_slots(&self, target: u32) -> Option<(u32, u32)> {
        let world = self
            .pending_jit
            .as_ref()
            .map(|p| &p.entry.world)
            .or_else(|| self.pending_tierup.as_ref().map(|p| &p.entry.world))?;
        resolve_bounce_slots(world, target)
    }

    /// Cross-tier bounce called synchronously from emitted wasm (`TierUp` or `JitInvoke`) to run
    /// interpreted function / dispatch-table slot `target` with arguments in `io` and results
    /// written back into `io[..n]`.
    ///
    /// - Returns `Ok(Some(n))` when `target` returned synchronously with `n` results in `io[..n]`.
    /// - Returns `Ok(None)` when a suspending leaf (`LeafOffer::parks`) parked inside the bounce:
    ///   the bounce continuation is queued in the cooperative scheduler and will later surface
    ///   [`PumpStep::Resume`] once ready.
    /// - Returns `Err(trap)` if `target` trapped (or parked inside a non-suspending call).
    pub fn bounce(
        &mut self,
        target: u32,
        io: &mut [i64],
        _spill: Option<&[u64]>,
    ) -> Result<Option<usize>, Trap> {
        let in_invoke = self.pending_jit.is_some();
        let parks = !in_invoke
            && matches!(
                self.pending_tierup.as_ref().map(|p| &p.dst),
                Some(TierUpDst::Entry { parks: true, .. } | TierUpDst::Frame { parks: true, .. })
            );
        let (
            world,
            ctx,
            kind,
            tls,
            thread_slot,
            mut fuel,
            serve_stack,
            parked_serves,
            serve_wait_deadline,
            handoff_wait,
        ) = if let Some(ref mut pj) = self.pending_jit {
            (
                Arc::clone(&pj.entry.world),
                pj.entry.task.ctx,
                pj.entry.task.kind,
                pj.entry.task.tls,
                pj.entry.task.thread_slot,
                std::mem::replace(&mut pj.entry.fuel, FuelCell::unlimited()),
                std::mem::take(&mut pj.entry.task.serve_stack),
                std::mem::take(&mut pj.entry.task.parked_serves),
                pj.entry.task.serve_wait_deadline.take(),
                pj.entry.task.handoff_wait.take(),
            )
        } else if let Some(ref mut pt) = self.pending_tierup {
            (
                Arc::clone(&pt.entry.world),
                pt.entry.task.ctx,
                pt.entry.task.kind,
                pt.entry.task.tls,
                pt.entry.task.thread_slot,
                std::mem::replace(&mut pt.entry.fuel, FuelCell::unlimited()),
                std::mem::take(&mut pt.entry.task.serve_stack),
                std::mem::take(&mut pt.entry.task.parked_serves),
                pt.entry.task.serve_wait_deadline.take(),
                pt.entry.task.handoff_wait.take(),
            )
        } else {
            return Err(Trap::CapFault);
        };

        if let Some(ref stats) = world.observe_stats {
            stats.add_bounce();
        }
        // Stage 4 PIC synchronous host-import bounce (`#3515` Slice 2, `#3557`): dispatch retained
        // domain import `domain_import_slot` via the shared `dispatch_pic_import_bounce` helper.
        if target & PIC_IMPORT_BOUNCE_TAG != 0 {
            let domain_import_slot = target & !PIC_IMPORT_BOUNCE_TAG;
            let mut tls_mut = tls;
            let outcome = dispatch_pic_import_bounce(
                &world,
                CarrierId(0),
                ctx,
                kind,
                domain_import_slot,
                io,
                &mut fuel,
                &mut tls_mut,
            )
            .map(Some);
            if let Some(ref mut pj) = self.pending_jit {
                pj.entry.fuel = fuel;
                pj.entry.task.tls = tls_mut;
                pj.entry.task.serve_stack = serve_stack;
                pj.entry.task.parked_serves = parked_serves;
                pj.entry.task.serve_wait_deadline = serve_wait_deadline;
                pj.entry.task.handoff_wait = handoff_wait;
            } else if let Some(ref mut pt) = self.pending_tierup {
                pt.entry.fuel = fuel;
                pt.entry.task.tls = tls_mut;
                pt.entry.task.serve_stack = serve_stack;
                pt.entry.task.parked_serves = parked_serves;
                pt.entry.task.serve_wait_deadline = serve_wait_deadline;
                pt.entry.task.handoff_wait = handoff_wait;
            }
            return outcome;
        }
        let bounce_exec = match resolve_bounce_exec(&world, target, io) {
            Ok(exec) => exec,
            Err(t) => {
                if let Some(ref mut pj) = self.pending_jit {
                    pj.entry.fuel = fuel;
                    pj.entry.task.serve_stack = serve_stack;
                    pj.entry.task.parked_serves = parked_serves;
                    pj.entry.task.serve_wait_deadline = serve_wait_deadline;
                    pj.entry.task.handoff_wait = handoff_wait;
                } else if let Some(ref mut pt) = self.pending_tierup {
                    pt.entry.fuel = fuel;
                    pt.entry.task.serve_stack = serve_stack;
                    pt.entry.task.parked_serves = parked_serves;
                    pt.entry.task.serve_wait_deadline = serve_wait_deadline;
                    pt.entry.task.handoff_wait = handoff_wait;
                }
                return Err(t);
            }
        };

        let mut bounce_task = CarrierTask {
            ctx,
            kind,
            exec: bounce_exec,
            fiber_stack: Vec::new(),
            serve_stack,
            parked_serves,
            serve_wait_deadline,
            handoff_wait,
            tls,
            thread_slot,
            foreign_ctx_slot: 0,
            foreign_ctx_guard: None,
            paused_futex_key: None,
        };
        let carrier_id = CarrierId(0);
        let outcome = loop {
            match step_carrier_once(
                &world,
                carrier_id,
                &mut bounce_task,
                &mut fuel,
                false,
                false,
                None,
            ) {
                CarrierPause::Yielded => continue,
                CarrierPause::Finished(ContextExit::Returned(vals)) => {
                    if vals.len() > io.len() {
                        break Err(Trap::CapFault);
                    }
                    io[..vals.len()].copy_from_slice(&vals);
                    break Ok(Some(vals.len()));
                }
                CarrierPause::Finished(ContextExit::Trapped(t)) => break Err(t),
                CarrierPause::Finished(ContextExit::Exited(code)) => break Err(Trap::Exit(code)),
                CarrierPause::SpawnCoop {
                    ctx: s_ctx,
                    slot,
                    exec,
                    tls: s_tls,
                    entry: spawn_entry,
                } => {
                    let parent_tierup = self
                        .pending_tierup
                        .as_ref()
                        .and_then(|pt| pt.entry.task.exec.tierup_info())
                        .or_else(|| {
                            self.pending_jit
                                .as_ref()
                                .and_then(|pj| pj.entry.task.exec.tierup_info())
                        });
                    self.runnable.push_back(Self::spawn_thread_entry(
                        parent_tierup,
                        Arc::clone(&world),
                        s_ctx,
                        slot,
                        exec,
                        s_tls,
                        spawn_entry,
                    ));
                    continue;
                }
                CarrierPause::BlockOn {
                    key,
                    slot,
                    deadline: _,
                    timeout_ns,
                    kind: pkind,
                } => {
                    if !parks {
                        break Err(Trap::CapFault);
                    }
                    let PendingTierUp { mut entry, dst } = self
                        .pending_tierup
                        .take()
                        .expect("parks implies pending_tierup");
                    entry.task.tls = bounce_task.tls;
                    let mut bounce_entry = CoopEntry::new(Arc::clone(&world), bounce_task, fuel);
                    bounce_entry.bounce_resume = Some(Box::new(SuspendedLeaf {
                        leaf_entry: entry,
                        dst,
                    }));
                    self.parked.push(ParkedCoop {
                        entry: bounce_entry,
                        key,
                        slot,
                        deadline: None,
                        deadline_ns: timeout_ns,
                        kind: pkind,
                    });
                    return Ok(None);
                }
                CarrierPause::Paused => {
                    if !parks {
                        break Err(Trap::CapFault);
                    }
                    let PendingTierUp { mut entry, dst } = self
                        .pending_tierup
                        .take()
                        .expect("parks implies pending_tierup");
                    entry.task.tls = bounce_task.tls;
                    let mut bounce_entry = CoopEntry::new(Arc::clone(&world), bounce_task, fuel);
                    bounce_entry.bounce_resume = Some(Box::new(SuspendedLeaf {
                        leaf_entry: entry,
                        dst,
                    }));
                    self.paused.push(bounce_entry);
                    return Ok(None);
                }
                CarrierPause::Frozen => {
                    break Err(Trap::OutOfFuel);
                }
                CarrierPause::TierUp { .. }
                | CarrierPause::JitInvoke { .. }
                | CarrierPause::ExecCommitted { .. } => {
                    unreachable!("bounce runs with allow_coop_yields = false")
                }
            }
        };

        // Restore updated fuel, tls & serve state to the paused caller entry.
        if let Some(ref mut pj) = self.pending_jit {
            pj.entry.fuel = fuel;
            pj.entry.task.tls = bounce_task.tls;
            pj.entry.task.serve_stack = bounce_task.serve_stack;
            pj.entry.task.parked_serves = bounce_task.parked_serves;
            pj.entry.task.serve_wait_deadline = bounce_task.serve_wait_deadline;
            pj.entry.task.handoff_wait = bounce_task.handoff_wait;
        } else if let Some(ref mut pt) = self.pending_tierup {
            pt.entry.fuel = fuel;
            pt.entry.task.tls = bounce_task.tls;
            pt.entry.task.serve_stack = bounce_task.serve_stack;
            pt.entry.task.parked_serves = bounce_task.parked_serves;
            pt.entry.task.serve_wait_deadline = bounce_task.serve_wait_deadline;
            pt.entry.task.handoff_wait = bounce_task.handoff_wait;
        }
        outcome
    }

    /// Advance virtual deadlines by `ns` nanoseconds, waking any parked tasks whose timeout has
    /// elapsed with [`WakeReason::Timeout`].
    pub fn pass_time(&mut self, ns: u64) {
        if ns == 0 {
            return;
        }
        let runtime = Arc::clone(&self.root_world.runtime);
        #[cfg(target_family = "wasm")]
        if !runtime.has_parallel_clock() {
            runtime.advance_wasm_clock_by(ns);
            self.root_world.expire_fiber_if_timed_out(0);
            for p in &self.parked {
                p.entry.world.expire_fiber_if_timed_out(0);
            }
        }
        for p in &mut self.parked {
            if let Some(rem) = p.deadline_ns {
                let left = rem.saturating_sub(ns);
                p.deadline_ns = Some(left);
                if left == 0 {
                    let _ = runtime
                        .waits
                        .cancel(p.key, p.entry.task.ctx, WakeReason::Timeout);
                }
            }
        }
    }

    /// Drive all currently runnable tasks until completion, idle, tier-up/JIT invoke/resume, or
    /// host-cap park. Never blocks the calling thread.
    pub fn pump(&mut self) -> PumpStep {
        self.pump_inner(None)
    }

    /// Drive runnable tasks for at most `ops` cooperative safepoint steps, returning
    /// [`PumpStep::Paused`] if the budget expires while work remains.
    pub fn pump_for(&mut self, ops: u64) -> PumpStep {
        self.pump_inner(Some(ops.max(1)))
    }

    /// Pump to completion, fast-forwarding virtual time immediately whenever every remaining task
    /// is sleeping on a finite deadline (`Idle { next_deadline_ns: Some(t) }`).
    pub fn run_clockless(&mut self) -> PumpStep {
        loop {
            match self.pump() {
                PumpStep::Idle {
                    next_deadline_ns: Some(ns),
                } => {
                    self.pass_time(ns.max(1));
                }
                other => return other,
            }
        }
    }

    fn handle_entry_finished(
        &mut self,
        mut entry: CoopEntry,
        exit: ContextExit,
    ) -> Option<PumpStep> {
        let root_id = self.root_world.domain.id;
        if let Some(suspended) = entry.bounce_resume.take() {
            let SuspendedLeaf {
                mut leaf_entry,
                dst,
            } = *suspended;
            leaf_entry.fuel = entry.fuel;
            leaf_entry.task.tls = entry.task.tls;
            leaf_entry.task.serve_stack = entry.task.serve_stack;
            leaf_entry.task.parked_serves = entry.task.parked_serves;
            leaf_entry.task.serve_wait_deadline = entry.task.serve_wait_deadline;
            leaf_entry.task.handoff_wait = entry.task.handoff_wait;
            return match exit {
                ContextExit::Returned(vals) => {
                    self.pending_tierup = Some(PendingTierUp {
                        entry: leaf_entry,
                        dst,
                    });
                    Some(PumpStep::Resume {
                        results: vals.into_boxed_slice(),
                    })
                }
                other => {
                    leaf_entry.world.refund_fuel(&mut leaf_entry.fuel);
                    if let Some(slot) = leaf_entry.task.thread_slot {
                        leaf_entry
                            .world
                            .finish_thread(leaf_entry.task.ctx, slot, other);
                        None
                    } else if leaf_entry.world.domain.id == root_id {
                        Some(self.finish(other))
                    } else {
                        leaf_entry.world.complete_child_root(other);
                        None
                    }
                }
            };
        }
        entry.world.refund_fuel(&mut entry.fuel);
        if let Some(slot) = entry.task.thread_slot {
            entry.world.finish_thread(entry.task.ctx, slot, exit);
            None
        } else if entry.world.domain.id == root_id {
            Some(self.finish(exit))
        } else {
            entry.world.complete_child_root(exit);
            None
        }
    }

    fn pump_inner(&mut self, mut slice_left: Option<u64>) -> PumpStep {
        if let Some(ref exit) = self.done {
            return PumpStep::Done(self.build_output(exit.clone()));
        }
        if let Some(ref mut par) = self.parallel_held {
            return match par.step() {
                crate::ParallelStep::Done(out) => {
                    self.done = Some(out.exit.clone());
                    PumpStep::Done(*out)
                }
                crate::ParallelStep::CapPark { id } => PumpStep::CapPark { id },
                crate::ParallelStep::Idle => PumpStep::Idle {
                    next_deadline_ns: None,
                },
                crate::ParallelStep::Paused => PumpStep::Paused,
            };
        }
        if self.pending_tierup.is_some() || self.pending_jit.is_some() {
            return self.finish(ContextExit::Trapped(Trap::Malformed));
        }
        let runtime = Arc::clone(&self.root_world.runtime);
        let carrier_id = CarrierId(0);

        loop {
            // Surface any newly parked host-completed capability request (`DeclaredCapHub`).
            if let Some(id) = runtime.declared_caps().and_then(|h| h.take_announced()) {
                return PumpStep::CapPark { id };
            }

            // Drain newly spawned cooperative domains, re-admit unpaused tasks, and poll parked
            // WaitSlots via the shared `drain_coop_queues` helper (`#3338`, `INVARIANTS.md` #15).
            struct PumpQueueObserver<'a> {
                tierup: &'a crate::tierup::TierUpConfig,
                programs: &'a mut Vec<ProgramSlot>,
                finished: Vec<(CoopEntry, ContextExit)>,
            }
            impl CoopQueueObserver for PumpQueueObserver<'_> {
                const POLL_DEADLINES: bool = false;

                fn on_spawn_entry(
                    &mut self,
                    entry: &mut CoopEntry,
                    entry_fn: Option<(u32, Vec<i64>)>,
                    is_child_spawn: bool,
                ) {
                    if let Some((ef, ea)) = entry_fn {
                        CoopPump::attach_program_with(
                            self.tierup,
                            self.programs,
                            entry,
                            ef,
                            ea,
                            false,
                            is_child_spawn,
                            true,
                        );
                    }
                }

                fn on_entry_finished(
                    &mut self,
                    entry: CoopEntry,
                    exit: ContextExit,
                    root_id: temen_kernel::DomainId,
                ) -> bool {
                    let stops_pump = entry.bounce_resume.is_some()
                        || (entry.task.thread_slot.is_none() && entry.world.domain.id == root_id);
                    self.finished.push((entry, exit));
                    stops_pump
                }
            }

            let root_id = self.root_world.domain.id;
            let mut obs = PumpQueueObserver {
                tierup: &self.tierup,
                programs: &mut self.programs,
                finished: Vec::new(),
            };
            drain_coop_queues(
                &runtime,
                root_id,
                &mut self.runnable,
                &mut self.paused,
                &mut self.parked,
                &mut obs,
            );
            let had_finished = !obs.finished.is_empty();
            for (entry, exit) in obs.finished {
                if let Some(step) = self.handle_entry_finished(entry, exit) {
                    return step;
                }
            }
            if had_finished {
                // Completing a child domain or thread (e.g. a parked child killed via
                // `DomainControl::kill`) runs lifecycle exit hooks that can wake a parked parent
                // (`waitpid`), unpause tasks, or enqueue work. Re-drain before declaring `Idle`.
                continue;
            }

            if let Some(exit) = self.root_world.domain.terminal_exit() {
                return self.finish(exit);
            }

            if self.root_world.is_frame_freezing() {
                let exit = self.quiesce_for_frame_freeze(None);
                return self.finish(exit);
            }

            let Some(mut entry) = self.runnable.pop_front() else {
                if self.parked.is_empty() && self.paused.is_empty() {
                    return self.finish(ContextExit::Trapped(Trap::ThreadFault));
                }
                let next_deadline_ns = self.parked.iter().filter_map(|p| p.deadline_ns).min();
                return PumpStep::Idle { next_deadline_ns };
            };

            // Whole-process leaf start (`#1896`) or resumed fuel-yielded leaf (`#2280`): if
            // accepted, not freezing (`#3343`), and window fits, surface `TierUp` or `Resume`.
            if let Some(leaf) = entry.pending_leaf.take() {
                if leaf.resume {
                    let flags = entry.world.domain.poll_flags();
                    if flags.contains(PollFlags::ENDED) || flags.contains(PollFlags::KILL) {
                        let exit = entry.world.domain.terminal_exit().unwrap_or_else(|| {
                            ContextExit::Trapped(if flags.contains(PollFlags::KILL) {
                                Trap::Killed
                            } else {
                                Trap::OutOfFuel
                            })
                        });
                        if let Some(step) = self.handle_entry_finished(entry, exit) {
                            return step;
                        }
                        continue;
                    }
                    if flags.contains(PollFlags::PAUSED) {
                        entry.pending_leaf = Some(leaf);
                        self.paused.push(entry);
                        continue;
                    }
                    let dst = match leaf.resume_frame {
                        Some(func) => TierUpDst::Frame {
                            module: leaf.module,
                            func,
                            parks: leaf.parks,
                        },
                        None => TierUpDst::Entry {
                            module: leaf.module,
                            parks: leaf.parks,
                        },
                    };
                    self.pending_tierup = Some(PendingTierUp { entry, dst });
                    return PumpStep::Resume {
                        results: Box::new([]),
                    };
                }
                if !tierup_blocked_by_freeze(&entry.world) {
                    let extent = {
                        let img = entry.world.image();
                        crate::tierup::tierup_extent(img.bytecode_mem.as_deref(), leaf.paged)
                            .map(|m| (m, img.bytecode_mem.as_ref().and_then(|b| b.foreign_id())))
                    };
                    if let Some((mapped, memory)) = extent {
                        if let Some(ref stats) = entry.world.observe_stats {
                            stats.add_tierup();
                        }
                        self.pending_tierup = Some(PendingTierUp {
                            entry,
                            dst: TierUpDst::Entry {
                                module: leaf.module,
                                parks: leaf.parks,
                            },
                        });
                        return PumpStep::TierUp {
                            module: leaf.module,
                            func: leaf.entry_func,
                            argv: leaf.entry_args.into_boxed_slice(),
                            mapped,
                            memory,
                        };
                    }
                }
            }

            let quantum_override = if entry.bounce_resume.is_some() {
                None
            } else {
                slice_left.map(|rem| rem.min(entry.world.quantum as u64).max(1) as u32)
            };
            let step_budget = quantum_override.unwrap_or(entry.world.quantum) as u64;
            let entry_allows_yield = entry.bounce_resume.is_none();

            match step_carrier_once(
                &entry.world,
                carrier_id,
                &mut entry.task,
                &mut entry.fuel,
                false,
                entry_allows_yield,
                quantum_override,
            ) {
                CarrierPause::Finished(exit) => {
                    if let Some(step) = self.handle_entry_finished(entry, exit) {
                        return step;
                    }
                }
                CarrierPause::Yielded => {
                    self.runnable.push_back(entry);
                    if let Some(ref mut rem) = slice_left {
                        *rem = rem.saturating_sub(step_budget);
                        if *rem == 0 {
                            return PumpStep::Paused;
                        }
                    }
                }
                CarrierPause::Paused => self.paused.push(entry),
                CarrierPause::SpawnCoop {
                    ctx,
                    slot,
                    exec,
                    tls,
                    entry: spawn_entry,
                } => {
                    let parent_tierup = entry.task.exec.tierup_info();
                    let child_world = Arc::clone(&entry.world);
                    self.runnable.push_back(entry);
                    self.runnable.push_back(Self::spawn_thread_entry(
                        parent_tierup,
                        child_world,
                        ctx,
                        slot,
                        exec,
                        tls,
                        spawn_entry,
                    ));
                }
                CarrierPause::BlockOn {
                    key,
                    slot,
                    deadline: _,
                    timeout_ns,
                    kind,
                } => {
                    self.parked.push(ParkedCoop {
                        entry,
                        key,
                        slot,
                        deadline: None,
                        deadline_ns: timeout_ns,
                        kind,
                    });
                    if let Some(id) = runtime.declared_caps().and_then(|h| h.take_announced()) {
                        return PumpStep::CapPark { id };
                    }
                }
                CarrierPause::TierUp {
                    module,
                    func,
                    argv,
                    mapped,
                    memory,
                } => {
                    if let Some(ref stats) = entry.world.observe_stats {
                        stats.add_tierup();
                    }
                    let parks = entry.task.exec.tierup_info().is_some_and(|(_, e)| e.parks);
                    self.pending_tierup = Some(PendingTierUp {
                        entry,
                        dst: TierUpDst::Frame {
                            module,
                            func,
                            parks,
                        },
                    });
                    return PumpStep::TierUp {
                        module,
                        func,
                        argv,
                        mapped,
                        memory,
                    };
                }
                CarrierPause::JitInvoke {
                    unit_id,
                    wasm,
                    argv,
                    params,
                    results,
                    mapped,
                    memory,
                } => {
                    self.pending_jit = Some(PendingJit { entry });
                    return PumpStep::JitInvoke {
                        code: unit_id as i32,
                        wasm,
                        argv,
                        params,
                        results,
                        mapped,
                        memory,
                    };
                }
                CarrierPause::Frozen => {
                    if self.root_world.is_frame_freezing() {
                        let exit = self.quiesce_for_frame_freeze(Some(entry));
                        return self.finish(exit);
                    }
                    quiesce_freezing_child_in_coop(
                        &self.root_world,
                        entry,
                        &mut self.runnable,
                        &mut self.parked,
                        &mut self.paused,
                    );
                }
                CarrierPause::ExecCommitted {
                    entry_func,
                    entry_args,
                } => {
                    self.attach_program(&mut entry, entry_func, entry_args, false, false);
                    self.runnable.push_front(entry);
                }
            }
        }
    }

    fn quiesce_for_frame_freeze(&mut self, active: Option<CoopEntry>) -> ContextExit {
        let mut entries: Vec<CoopEntry> = Vec::new();
        if let Some(e) = active {
            entries.push(e);
        }
        entries.extend(self.runnable.drain(..));
        for mut p in self.parked.drain(..) {
            if matches!(p.kind, ParkKind::Futex | ParkKind::CapCall) {
                p.entry.task.exec.rewind_for_reexec();
            }
            entries.push(p.entry);
        }
        entries.append(&mut self.paused);
        quiesce_coop_entries_and_capture(&self.root_world, entries)
    }

    /// Quiesce this live [`CoopPump`] immediately (at any `Idle` / `Paused` / `CapPark` boundary)
    /// and encode its full canonical v60 `FrameSnap` snapshot (`#2659`, `#3318`).
    ///
    /// Transitions the pump to its finished state; the returned bytes can be thawed via
    /// [`crate::durable::thaw`] / [`crate::durable::thaw_with_args`] or
    /// [`crate::debug::RuntimeDebugSession::from_artifact`].
    pub fn freeze_now(&mut self) -> Result<Vec<u8>, temen_snapshot::runtime::RuntimeSnapshotError> {
        use temen_snapshot::runtime::RuntimeSnapshotError;
        if self.done.is_some() {
            return Err(RuntimeSnapshotError::Malformed(
                "cannot freeze a finished CoopPump",
            ));
        }
        if let Some(ref mut par) = self.parallel_held {
            if !self.root_world.trigger_frame_freeze() {
                return Err(RuntimeSnapshotError::Malformed(
                    "CoopPump::freeze_now requires a freezable domain",
                ));
            }
            par.trigger_freeze();
            loop {
                match par.step() {
                    crate::ParallelStep::Done(out) => {
                        self.done = Some(out.exit.clone());
                        return out.snapshot.ok_or(RuntimeSnapshotError::Malformed(
                            "CoopPump snapshot capture refused",
                        ));
                    }
                    crate::ParallelStep::Idle => par.wait(),
                    crate::ParallelStep::CapPark { .. } | crate::ParallelStep::Paused => {}
                }
            }
        }
        if self.pending_tierup.is_some() || self.pending_jit.is_some() {
            return Err(RuntimeSnapshotError::Malformed(
                "cannot freeze CoopPump during an active emitted-tier call",
            ));
        }
        if !self.root_world.trigger_frame_freeze() {
            return Err(RuntimeSnapshotError::Malformed(
                "CoopPump::freeze_now requires an un-instrumented Bytecode domain",
            ));
        }
        let exit = self.quiesce_for_frame_freeze(None);
        match self.finish(exit) {
            PumpStep::Done(out) => out.snapshot.ok_or(RuntimeSnapshotError::Malformed(
                "CoopPump snapshot capture refused",
            )),
            _ => Err(RuntimeSnapshotError::Malformed(
                "CoopPump::finish did not return Done",
            )),
        }
    }

    /// Non-destructively encode this live [`CoopPump`]'s state at any `Idle` / `Paused` / `CapPark`
    /// boundary into canonical `v61` `FrameSnap` wire bytes (`#3361`), leaving the pump alive to
    /// continue running afterwards.
    ///
    /// Shares [`capture_coop_entry_frames`] with `RuntimeDebugSession::freeze_artifact`
    /// (`INVARIANTS.md` #15). Refuses if the pump is finished or currently inside an active emitted
    /// wasm-JIT call.
    pub fn capture_artifact(
        &self,
    ) -> Result<Vec<u8>, temen_snapshot::runtime::RuntimeSnapshotError> {
        use temen_snapshot::runtime::RuntimeSnapshotError;
        if self.done.is_some() {
            return Err(RuntimeSnapshotError::Malformed(
                "cannot capture a finished CoopPump",
            ));
        }
        if self.parallel_held.is_some() {
            return Err(RuntimeSnapshotError::Malformed(
                "CoopPump::capture_artifact requires cooperative mode; use freeze_now for parallel/Cranelift held runs",
            ));
        }
        if self.pending_tierup.is_some() || self.pending_jit.is_some() {
            return Err(RuntimeSnapshotError::Malformed(
                "cannot capture CoopPump during an active emitted-tier call",
            ));
        }
        let mut extra: HashMap<temen_kernel::DomainId, ExtraDomainFrames> = HashMap::new();
        for t in &self.runnable {
            capture_coop_entry_frames(t, false, &mut extra);
        }
        for t in &self.paused {
            capture_coop_entry_frames(t, false, &mut extra);
        }
        for p in &self.parked {
            let rewind = matches!(
                p.kind,
                ParkKind::Futex | ParkKind::CapFutex { .. } | ParkKind::CapCall
            );
            capture_coop_entry_frames(&p.entry, rewind, &mut extra);
        }
        self.root_world
            .quiesce_and_capture_with_frames(0, &extra, &[])
    }

    fn drain_fuel_cells(&mut self) {
        if let Some(mut pt) = self.pending_tierup.take() {
            pt.entry.world.refund_fuel(&mut pt.entry.fuel);
        }
        if let Some(mut pj) = self.pending_jit.take() {
            pj.entry.world.refund_fuel(&mut pj.entry.fuel);
        }
        for mut e in self.runnable.drain(..) {
            e.world.refund_fuel(&mut e.fuel);
        }
        for mut p in self.parked.drain(..) {
            p.entry.world.refund_fuel(&mut p.entry.fuel);
        }
        for mut e in self.paused.drain(..) {
            e.world.refund_fuel(&mut e.fuel);
        }
    }

    fn finish(&mut self, exit: ContextExit) -> PumpStep {
        self.drain_fuel_cells();
        let final_exit = if self.persistent_root {
            if exit.is_domain_terminal() {
                self.root_world.finish_domain(exit.clone());
                self.root_world.runtime.shutdown_all_domains();
            } else {
                self.root_world
                    .runtime
                    .shutdown_child_domains(self.root_world.domain.id);
            }
            exit
        } else {
            self.root_world.finish_domain(exit.clone());
            self.root_world
                .runtime
                .shutdown_child_domains(self.root_world.domain.id);
            self.root_world.runtime.shutdown_all_domains();
            self.root_world.domain.terminal_exit().unwrap_or(exit)
        };
        self.done = Some(final_exit.clone());
        PumpStep::Done(self.build_output(final_exit))
    }

    /// Point-in-time domain-tree and telemetry report when `RunConfig::observe_domains` is enabled (`#3407`).
    pub fn domain_tree_report(&self) -> Option<crate::DomainTreeReport> {
        self.root_world.runtime.domain_tree_report()
    }

    fn build_output(&self, exit: ContextExit) -> RunOutput {
        let fuel_used = self
            .root_world
            .budgets
            .snapshot()
            .first()
            .map(|s| s.used_fuel)
            .unwrap_or(0);
        RunOutput {
            exit,
            fuel_used,
            memory: self.root_world.guest_mem_arc(),
            snapshot: self.root_world.take_captured_snapshot(),
            trap_backtrace: self.root_world.take_trap_backtrace(),
            trap_fiber: self.root_world.take_trap_fiber(),
            fault_addr: self.root_world.take_fault_addr(),
            notes: self.root_world.runtime.take_notes(),
            twin_traps: self.root_world.collect_twin_traps(),
            vcpus_spawned: u64::from(self.root_world.next_carrier.load(Ordering::Relaxed)),
            result_types: self.root_world.active_result_types(),
            jit_tables: self.root_world.capture_jit_tables(),
            powerbox: Box::new(self.root_world.capture_powerbox_summary()),
            domain_tree: self.root_world.runtime.domain_tree_report().map(Box::new),
        }
    }
}

impl Drop for CoopPump {
    fn drop(&mut self) {
        if self.parallel_held.take().is_some() {
            return;
        }
        if self.done.is_none() {
            if self.persistent_root {
                self.drain_fuel_cells();
            } else {
                let _ = self.finish(ContextExit::Trapped(Trap::Killed));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compile_bytecode, RunConfig};

    #[test]
    fn thread_join_park_predicate_never_consumes_finished_exit() {
        let m = temen_text::parse_module(
            "memory 16\nfunc () -> (i64) {\nblock 0 () {\n  v0 = i64.const 0\n  return v0\n}\n}\n",
        )
        .unwrap();
        let eng = compile_bytecode(&m).unwrap();
        let world = DomainWorld::new(eng, RunConfig::default()).unwrap();
        let ctx = world.domain.register_context(ContextKind::Thread);
        let (handle, slot) = world.threads.lock().unwrap().alloc(WaitableId(1)).unwrap();

        // 1. Initial join lookup sees the thread still Running.
        assert!(matches!(
            world.lookup_thread_join(handle),
            ThreadJoinLookup::Running(_, None)
        ));
        assert!(world.is_thread_running(handle));

        // 2. Thread finishes right before `register_object_checked` runs its predicate!
        world.finish_thread(ctx, slot, ContextExit::Returned(vec![143]));

        // 3. The pure read-only predicate returns `false` WITHOUT consuming `joined`!
        assert!(!world.is_thread_running(handle));

        // 4. Re-looping `lookup_thread_join` MUST still receive `FinishedThread([143])`, NOT `Spent`!
        assert!(matches!(
            world.lookup_thread_join(handle),
            ThreadJoinLookup::FinishedThread(ContextExit::Returned(ref v)) if v == &[143]
        ));
        // 5. Only the *second* join observes `Spent` (-EBADF).
        assert!(matches!(
            world.lookup_thread_join(handle),
            ThreadJoinLookup::Spent
        ));
    }

    #[test]
    fn detached_thread_finish_never_overwrites_restored_completed_slot() {
        let m = temen_text::parse_module(
            "memory 16\nfunc () -> (i64) {\nblock 0 () {\n  v0 = i64.const 0\n  return v0\n}\n}\n",
        )
        .unwrap();
        let eng = compile_bytecode(&m).unwrap();
        let world = DomainWorld::new(eng, RunConfig::default()).unwrap();

        // Slot 0 was reused at gen 2 by joinable thread A, which completed before freeze and was
        // restored with `rec.ctx == None` and `rec.exit == Some(Returned([107]))`.
        world.threads.lock().unwrap().restore_completed_thread(
            0,
            2,
            WaitableId(10),
            ContextExit::Returned(vec![107]),
            2,
        );
        let handle = temen_ir::handles::pack(0, 2);

        // Detached thread B (which originally held slot 0 gen 1) finishes on thaw and reports exit
        // `52`: even if passed slot 0, `finish_thread` must NEVER overwrite an already-completed
        // slot whose `rec.ctx` is `None`.
        let detached_ctx = world.domain.register_context(ContextKind::Thread);
        world.finish_thread(detached_ctx, 0, ContextExit::Returned(vec![52]));

        assert!(matches!(
            world.lookup_thread_join(handle),
            ThreadJoinLookup::FinishedThread(ContextExit::Returned(ref v)) if v == &[107]
        ));
    }

    #[test]
    fn finish_thread_distinguishes_completed_vs_unwound_during_freeze() {
        let m = temen_text::parse_module(
            "memory 16\nfunc () -> (i64) {\nblock 0 () {\n  v0 = i64.const 0\n  return v0\n}\n}\n",
        )
        .unwrap();
        let eng = compile_bytecode(&m).unwrap();
        let world = DomainWorld::new(eng, RunConfig::default()).unwrap();

        let (h_done, slot_done) = world
            .threads
            .lock()
            .unwrap()
            .alloc(world.alloc_waitable())
            .unwrap();
        let ctx_done = world.domain.register_context(ContextKind::Thread);
        world.threads.lock().unwrap().set_ctx(slot_done, ctx_done);
        world.record_durable_thread(LiveDurableThread {
            task: 1,
            handle: h_done,
            joinable: true,
            ctx: ctx_done,
            thread_slot: slot_done,
            func_idx: 0,
            arg0: 0,
            arg1: 0,
            tls: 0,
        });

        let (h_unw, slot_unw) = world
            .threads
            .lock()
            .unwrap()
            .alloc(world.alloc_waitable())
            .unwrap();
        let ctx_unw = world.domain.register_context(ContextKind::Thread);
        world.threads.lock().unwrap().set_ctx(slot_unw, ctx_unw);
        world.record_durable_thread(LiveDurableThread {
            task: 2,
            handle: h_unw,
            joinable: true,
            ctx: ctx_unw,
            thread_slot: slot_unw,
            func_idx: 0,
            arg0: 0,
            arg1: 0,
            tls: 0,
        });

        // Freeze fires right after `ctx_done` returned from `drive_parallel_loop` (no captured
        // frames), while `ctx_unw` actually froze and captured canonical frames.
        assert!(world.trigger_frame_freeze());
        world.push_captured_frame(temen_snapshot::runtime::ContextFramesSnap {
            kind: temen_snapshot::runtime::ContextFramesKind::Thread(h_unw as u32),
            frames: vec![temen_snapshot::runtime::FrameSnap {
                unit_id: 0,
                func: 0,
                block: 0,
                inst: 0,
                invoke_flags: 0,
                values: vec![],
            }],
            setjmps: vec![],
            next_setjmp_token: 0,
            upcall_depths: vec![],
            pending_resume: false,
            entry_pending_safepoint: false,
            is_fiber: false,
        });

        world.finish_thread(ctx_done, slot_done, ContextExit::Returned(vec![77]));
        world.finish_thread(ctx_unw, slot_unw, ContextExit::Returned(vec![0]));

        assert!(matches!(
            world.lookup_thread_join(h_done),
            ThreadJoinLookup::FinishedThread(ContextExit::Returned(ref v)) if v == &[77]
        ));
        assert!(
            !world.is_thread_running(h_unw),
            "unwound thread wakes joiners (`unwound = true`) so they can quiesce"
        );
        {
            let tbl = world.threads.lock().unwrap();
            let Some((_, ChildSlot::Thread(rec))) = tbl.table.get_live(h_unw) else {
                panic!("unwound thread slot must remain live");
            };
            assert!(rec.unwound, "unwound thread marked unwound");
            assert!(
                rec.exit.is_none(),
                "unwound thread must not record a terminal exit"
            );
        }
        let live_handles: Vec<i32> = world
            .durable_threads
            .lock()
            .unwrap()
            .iter()
            .map(|t| t.handle)
            .collect();
        assert_eq!(
            live_handles,
            vec![h_unw],
            "only the unwound thread stays in durable_threads; completed thread removed"
        );
    }

    #[test]
    fn non_root_child_finish_kills_joinable_and_detached_grandchildren() {
        let m = temen_text::parse_module(
            "memory 16\nfunc () -> (i64) {\nblock 0 () {\n  v0 = i64.const 0\n  return v0\n}\n}\n",
        )
        .unwrap();
        let eng = compile_bytecode(&m).unwrap();
        let root = DomainWorld::new(eng.clone(), RunConfig::default()).unwrap();
        let make_child = |parent: &Arc<DomainWorld>, detached: bool| -> Arc<DomainWorld> {
            let child = DomainWorld::new_in_runtime_full(
                Arc::clone(&parent.runtime),
                eng.clone(),
                parent.domain.budget,
                None,
                parent.fuel_chunk,
                parent.quantum,
                parent.reserved_size_log2,
                None,
                None,
                Arc::clone(parent.domain.hooks()),
                Arc::clone(&parent.caps),
                Vec::new(),
                &[],
                &[],
                &[],
                None,
            )
            .unwrap();
            if detached {
                parent.record_detached_child(Arc::clone(&child));
            } else {
                parent
                    .powerbox
                    .lock_mut()
                    .owned_children
                    .push(Arc::clone(&child));
            }
            child
        };

        // Strict structured lifetimes (#3240): a non-root §14 child's normal return tears down
        // BOTH its joinable (`owned_children`) and `detach`ed (`detached_children`) grandchildren
        // recursively, reclaiming their budget charges immediately.
        let child = make_child(&root, false);
        let joinable_gc = make_child(&child, false);
        let detached_gc = make_child(&child, true);
        let great_gc = make_child(&detached_gc, false);

        child.finish_domain(ContextExit::Returned(vec![7]));

        for (label, dom) in [
            ("joinable grandchild", &joinable_gc),
            ("detached grandchild", &detached_gc),
            ("great-grandchild", &great_gc),
        ] {
            assert!(
                matches!(
                    dom.domain.terminal_exit(),
                    Some(ContextExit::Trapped(Trap::ThreadFault))
                ),
                "{label} must end with ThreadFault when its ancestor returns"
            );
        }
    }

    #[test]
    fn sparse_paged_region_enforces_mem_grant() {
        let map_span = |at: u64, len: u64, mem_limit: u64| -> i64 {
            let src = format!(
                "memory 16\n\
                 data ro 40960 \"memory\"\n\
                 func () -> (i64) {{\n\
                 block 0 () {{\n\
                   vnp = i64.const 40960\n\
                   vnl = i64.const 6\n\
                   vas = self.resolve vnp vnl\n\
                   voff = i64.const {at}\n\
                   vlen = i64.const {len}\n\
                   vprot = i32.const 3\n\
                   vr = call.cap 3 0 (i64, i64, i32) -> (i64) vas (voff, vlen, vprot)\n\
                   return vr\n\
                 }}\n\
                 }}\n"
            );
            let m = temen_text::parse_module(&src).unwrap();
            let eng = compile_bytecode(&m).unwrap();
            let reg = Arc::new(
                temen_mem::Region::sparse_paged(1 << 30, temen_mem::host_page_size()).unwrap(),
            );
            let cfg = RunConfig {
                limits: temen_kernel::Limits {
                    mem: mem_limit,
                    ..temen_kernel::Limits::default()
                },
                reserved_size_log2: Some(30),
                external_region: Some(reg),
                initial_grants: vec![crate::InitialGrant {
                    name: "memory".to_string(),
                    kind: crate::GrantKind::AddressSpace {
                        base: 0,
                        size: 1 << 30,
                    },
                }],
                ..RunConfig::default()
            };
            let out = crate::run(eng, 0, &[], cfg);
            match out.exit {
                ContextExit::Returned(v) => v[0],
                other => panic!("unexpected exit: {other:?}"),
            }
        };
        // Mapping 65 MiB under a 64 MiB grant is refused (-ENOMEM).
        assert_eq!(map_span(1 << 20, 65 << 20, 64 << 20), -12);
        // Mapping 16 KiB at a high sparse offset (100 MiB) under a 64 MiB grant succeeds.
        assert_eq!(map_span(100 << 20, 16384, 64 << 20), 0);
    }

    #[test]
    fn sequential_child_windows_release_before_next_spawn() {
        let root_src = r#"memory 17
data ro 49152 "budget"
data ro 49168 "kid"
export 0 func "kid" 1
func (i32) -> (i64) {
block 0 (vinst: i32) {
  vbp = i64.const 49152
  vbl = i64.const 6
  vb = self.resolve vbp vbl
  vkp = i64.const 49168
  vkl = i64.const 3
  vk = self.resolve vkp vkl
  vrec = i64.const 34816
  vw0 = i64.const -4294967296
  i64.store vrec vw0
  i32.store vrec vk offset=8
  i32.store vrec vb offset=12
  vw6 = i64.const 4294967295
  i64.store vrec vw6 offset=48
  vi = i64.const 0
  vacc = i64.const 0
  br 1(vinst, vi, vacc)
}
block 1 (vin: i32, vi1: i64, vacc1: i64) {
  vrec1 = i64.const 34816
  vh = call.cap 6 0 (i64) -> (i32) vin (vrec1)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vin (vh)
  vacc2 = i64.add vacc1 vj
  vone = i64.const 1
  vi2 = i64.add vi1 vone
  vn = i64.const 10
  vmore = i64.lt_s vi2 vn
  br_if vmore 1(vin, vi2, vacc2) 2(vacc2)
}
block 2 (vres: i64) {
  return vres
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  va = i64.const 16400
  vold = i64.load va
  v7 = i64.const 7
  i64.store va v7
  vl = i64.load va
  vs = i64.add vold vl
  return vs
  }
}
"#;
        let m = temen_text::parse_module(root_src).unwrap();
        let eng = compile_bytecode(&m).unwrap();
        let child_mod = temen_ir::child_image_at(&m, 1).unwrap();
        let child_eng = compile_bytecode(&child_mod).unwrap();
        let issued: Arc<Mutex<Vec<std::sync::Weak<temen_mem::Region>>>> =
            Arc::new(Mutex::new(Vec::new()));
        let issued_cb = Arc::clone(&issued);
        let cfg = RunConfig {
            limits: temen_kernel::Limits {
                fuel: 5_000_000,
                ..temen_kernel::Limits::default()
            },
            initial_grants: vec![
                crate::InitialGrant {
                    name: "instantiator".to_string(),
                    kind: crate::GrantKind::Instantiator,
                },
                crate::InitialGrant {
                    name: "budget".to_string(),
                    kind: crate::GrantKind::BudgetLimits(temen_kernel::Limits {
                        mem: 1 << 20,
                        ..temen_kernel::Limits::default()
                    }),
                },
                crate::InitialGrant {
                    name: "kid".to_string(),
                    kind: crate::GrantKind::Module(child_eng),
                },
            ],
            child_window: Some(Arc::new(move |size_log2| {
                let mut list = issued_cb.lock().unwrap();
                assert!(
                    list.iter().all(|w| w.upgrade().is_none()),
                    "previous joined child window must drop before the next child spawns"
                );
                let r = Arc::new(temen_mem::Region::sparse_paged(
                    1u64 << size_log2,
                    temen_mem::host_page_size(),
                )?);
                list.push(Arc::downgrade(&r));
                Some(r)
            })),
            ..RunConfig::default()
        };
        let inst = i64::from(temen_ir::handles::pack(0, 1));
        let out = crate::run(eng, 0, &[inst], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![70]));
        let list = issued.lock().unwrap();
        assert_eq!(list.len(), 10);
        assert!(list.iter().all(|w| w.upgrade().is_none()));
    }

    #[test]
    fn child_join_exit_waits_for_finish_domain_refunds_and_lane_release() {
        let m = temen_text::parse_module(
            "memory 16\nfunc () -> (i64) {\nblock 0 () {\n  v0 = i64.const 0\n  return v0\n}\n}\n",
        )
        .unwrap();
        let eng = compile_bytecode(&m).unwrap();
        let cfg = RunConfig {
            limits: temen_kernel::Limits {
                mem: 1 << 18,
                tasks: 4,
                ..temen_kernel::Limits::default()
            },
            ..RunConfig::default()
        };
        let world = DomainWorld::new(eng, cfg).unwrap();
        let snap_before = world.budgets.snapshot();
        assert!(snap_before[0].used_mem > 0);
        assert!(snap_before[0].used_tasks > 0);

        // Calling `ctl.end()` alone records `domain.terminal_exit()` BEFORE `finish_domain` has
        // refunded memory/tasks or released the D66 lane. `child_join_exit()` must remain `None`
        // so a parent's non-parking `join` cannot observe the child as finished too early.
        let exit = ContextExit::Returned(vec![42]);
        world.ctl.end(exit.clone());
        assert_eq!(world.domain.terminal_exit(), Some(exit.clone()));
        assert_eq!(world.child_join_exit(), None);

        let mut lane_released_before_publish = false;
        world.finish_domain_with_release(exit.clone(), || {
            let snap_mid = world.budgets.snapshot();
            assert_eq!(
                snap_mid[0].used_mem, 0,
                "mem must be refunded before before_notify"
            );
            assert_eq!(
                snap_mid[0].used_tasks, 0,
                "tasks must be refunded before before_notify"
            );
            assert_eq!(
                world.child_join_exit(),
                None,
                "join_exit must not be published until before_notify releases the D66 lane"
            );
            lane_released_before_publish = true;
        });

        assert!(lane_released_before_publish);
        assert_eq!(world.child_join_exit(), Some(exit));
    }

    #[test]
    fn can_detect_parallel_deadlock_suppressed_by_freeze_flag() {
        let m = temen_text::parse_module(
            "memory 16\nfunc () -> (i64) {\nblock 0 () {\n  v0 = i64.const 0\n  return v0\n}\n}\n",
        )
        .unwrap();
        let eng = compile_bytecode(&m).unwrap();
        let world = DomainWorld::new(eng, RunConfig::default()).unwrap();
        assert!(world.can_detect_parallel_deadlock());

        world.ctl.trigger_freeze();
        assert!(
            !world.can_detect_parallel_deadlock(),
            "parallel deadlock detection must not fire while a durable freeze is in progress"
        );
    }

    #[test]
    fn serve_twin_reap_waits_for_finish_domain_refunds() {
        let m = temen_text::parse_module(
            "memory 16\nfunc () -> (i64) {\nblock 0 () {\n  v0 = i64.const 0\n  return v0\n}\n}\n",
        )
        .unwrap();
        let eng = compile_bytecode(&m).unwrap();
        let server = DomainWorld::new(eng.clone(), RunConfig::default()).unwrap();
        let twin = DomainWorld::new(
            eng,
            RunConfig {
                limits: temen_kernel::Limits {
                    mem: 1 << 18,
                    tasks: 4,
                    ..temen_kernel::Limits::default()
                },
                ..RunConfig::default()
            },
        )
        .unwrap();
        let waitable = server.runtime.alloc_waitable();
        twin.set_join_waitable(waitable);
        server.register_serve_twin(7, Arc::clone(&twin), waitable);

        // `ctl.end()` sets `domain.terminal_exit()` BEFORE `finish_domain` refunds memory/tasks.
        // `try_reap_serve_twin` must still return `None` so callers cannot reap and observe the
        // twin's window still charged (`#3258`).
        let exit = ContextExit::Returned(vec![0]);
        twin.ctl.end(exit.clone());
        assert_eq!(twin.domain.terminal_exit(), Some(exit.clone()));
        assert_eq!(server.try_reap_serve_twin(7), None);

        twin.finish_domain(exit);
        assert_eq!(twin.budgets.snapshot()[0].used_mem, 0);
        assert_eq!(server.try_reap_serve_twin(7), Some(0));
    }

    #[test]
    fn drive_cooperative_rechecks_doorbell_after_offload_completes() {
        struct RacingOffloadCap {
            waitable: WaitableId,
            ctl: Mutex<Option<DomainControl>>,
            ready: AtomicBool,
        }
        impl crate::CapHandler for RacingOffloadCap {
            fn call(
                &self,
                _domain: temen_kernel::DomainId,
                _ctx: ContextId,
                _handle: i32,
                _type_id: u32,
                _op: u32,
                _args: &[i64],
                _mem: Option<&dyn GuestMem>,
            ) -> CapOutcome {
                if self.ready.load(Ordering::Acquire) {
                    CapOutcome::Ready(vec![42])
                } else {
                    CapOutcome::Park {
                        key: WaitKey::Object(self.waitable),
                        deadline: None,
                        interruptible: true,
                    }
                }
            }
            fn still_waiting(&self, _key: WaitKey) -> bool {
                !self.ready.load(Ordering::Acquire)
            }
            fn has_in_flight_for_domain(&self, _domain: temen_kernel::DomainId) -> bool {
                // Force the exact #3259 interleaving: the offload completes and notifies
                // `WaitIndex` right between `any_ready` and `has_in_flight_offloads()`, then
                // releases its in-flight mark so `has_in_flight_offloads()` returns `false`.
                if !self.ready.swap(true, Ordering::AcqRel) {
                    if let Some(ctl) = self.ctl.lock().unwrap().clone() {
                        ctl.notify_object_all(self.waitable, WakeReason::Ready);
                    }
                }
                false
            }
        }

        let m = temen_text::parse_module(
            "memory 16\n\
             func (i32) -> (i64) {\n\
             block 0 (vh: i32) {\n\
               v0 = i64.const 0\n\
               vr = call.cap 268435456 0 (i64) -> (i64) vh (v0)\n\
               return vr\n\
             }\n\
             }\n",
        )
        .unwrap();
        let eng = compile_bytecode(&m).unwrap();
        let cap = Arc::new(RacingOffloadCap {
            waitable: WaitableId(0x6100_9999),
            ctl: Mutex::new(None),
            ready: AtomicBool::new(false),
        });
        let cap_cb = Arc::clone(&cap);
        let cfg = RunConfig {
            mode: RunMode::Cooperative,
            caps: Arc::clone(&cap) as Arc<dyn crate::CapHandler>,
            initial_grants: vec![crate::InitialGrant {
                name: "race".into(),
                kind: crate::GrantKind::Host {
                    type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                    inner_handle: 1,
                },
            }],
            on_domain_created: Some(Arc::new(move |_id, ctl| {
                *cap_cb.ctl.lock().unwrap() = Some(ctl);
            })),
            ..RunConfig::default()
        };
        let handle = temen_ir::handles::pack(0, 1);
        let out = crate::run(eng, 0, &[i64::from(handle)], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![42]));
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn os_thread_pool_closes_atomically_with_drain_no_stragglers_2881() {
        for _ in 0..32 {
            let pool = Arc::new(OsThreadPool::new());
            let in_flight_workers = Arc::new(AtomicUsize::new(0));
            let completed_workers = Arc::new(AtomicUsize::new(0));
            let committed = Arc::new(AtomicUsize::new(0));
            let barrier = Arc::new(std::sync::Barrier::new(5));

            let mut spawners = Vec::new();
            for i in 0..4 {
                let pool = Arc::clone(&pool);
                let in_flight = Arc::clone(&in_flight_workers);
                let done = Arc::clone(&completed_workers);
                let committed = Arc::clone(&committed);
                let b = Arc::clone(&barrier);
                spawners.push(std::thread::spawn(move || {
                    b.wait();
                    for j in 0..16 {
                        let Some(guard) = pool.try_begin_spawn() else {
                            break;
                        };
                        // Exercise RAII drop without commit on every 5th slot.
                        if (i + j) % 5 == 0 {
                            drop(guard);
                            continue;
                        }
                        in_flight.fetch_add(1, Ordering::AcqRel);
                        let in_flight_c = Arc::clone(&in_flight);
                        let done_c = Arc::clone(&done);
                        let jh = std::thread::spawn(move || {
                            std::thread::yield_now();
                            done_c.fetch_add(1, Ordering::AcqRel);
                            in_flight_c.fetch_sub(1, Ordering::AcqRel);
                        });
                        committed.fetch_add(1, Ordering::AcqRel);
                        guard.commit(crate::parallel::CarrierJoinHandle::Os(jh));
                    }
                }));
            }

            barrier.wait();
            std::thread::yield_now();
            let _ = pool.drain(true);
            // Once `drain(true)` returns, every committed worker must have finished and no new
            // spawn may succeed.
            assert!(
                pool.try_begin_spawn().is_none(),
                "pool must remain closed after drain(true)"
            );
            assert_eq!(
                in_flight_workers.load(Ordering::Acquire),
                0,
                "zero straggler OS threads may outlive drain(true)"
            );
            for s in spawners {
                s.join().unwrap();
            }
            assert_eq!(
                completed_workers.load(Ordering::Acquire),
                committed.load(Ordering::Acquire),
                "every committed worker must have completed before drain(true) returned"
            );
        }
    }
}
