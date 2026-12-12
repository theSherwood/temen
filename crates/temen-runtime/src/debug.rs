//! Zero-overhead DAP / debugger / time-travel seam over `Engine::Bytecode` + `DomainWorld`
//! (`#3203`, closing `#2554` and `#2615`).
//!
//! - Uses `temen_bytecode::vm::step_one` (identical opcode dispatch to `step`, zero hot-path cost
//!   when not debugging — Invariant 9b & 15).
//! - Drives the exact same [`DomainWorld`], [`crate::powerbox::Powerbox`], and [`crate::Runtime`]
//!   as [`crate::driver::run_entry`], so process seams (`fork`, `execve`, `pspawn`, `waitpid`,
//!   `pipe` — `#2554`) run live with zero `Declined` traps.
//! - Honors [`DomainControl::set_paused`] (`#2615`), returning [`DebugStop::Idle`] when all live
//!   tasks are paused or parked and resuming cleanly once unpaused.
//! - Records deterministic [`CapTape`] + [`SchedTape`] alongside a checkpoint ladder
//!   (`CHECKPOINT_STRIDE = 1024`) for `step_back()` and `seek(turn)`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub use temen_bytecode::debug::{
    bind_line, bind_line_with_line, func_name, inspect_mem_access, inspect_mem_event,
    poll_value_watch, read_var, resolve_value_watch, source_loc, var_addr, write_var, IrPc,
    MemAccess, MemEvent, MemWatch, ValueSite, ValueWatch, VarValue, WatchKind,
};
use temen_bytecode::vm::{step_one_with_table, DEFAULT_MAX_CALL_DEPTH};
use temen_bytecode::{Code, ExecState, MemView, StepConfig};
use temen_kernel::wait::RegisteredPark;
use temen_kernel::{
    CapOutcome, CarrierId, ContextExit, ContextId, ContextKind, DomainControl, DomainId,
    DomainTableSnapshot, FiberResumeClaim, FuelCell, GuestMem, PageRun, ParkDecision, PollAction,
    PollFlags, Step, Trap, TypeId, WaitKey, WaitSlot, WaiterSpec, WakeReason, YieldReason,
    ERRNO_EBADF, FIBER_PARKED, FIBER_RETURNED, FIBER_SUSPENDED, WAIT_NOT_EQUAL, WAIT_TIMED_OUT,
};

use crate::driver::{
    restore_cut_from_artifact, wake_to_futex_status, Deadline, DomainWorld, ExtraDomainFrames,
    FiberParkInfo, FiberRecord, RestoredCut, ThreadTable,
};
use crate::mem::BytecodeMem;
use crate::page_image::PageImage;
use crate::powerbox::{
    classify_cap_for_replay, dispatch_cap_call, execute_fork_bytecode, execute_replace_image,
    execute_spawn_process, DispatchOutcome, Powerbox, SlowDispatchOutcome,
};
use crate::{CapResult, Engine, RunConfig, RunMode};

/// Checkpoint interval (in single-step turns) for deterministic time-travel rollback.
pub const CHECKPOINT_STRIDE: u64 = 1024;

/// Default total deduplicated page-payload byte budget for a [`RuntimeDebugSession`]'s checkpoint
/// ladder (`64 MiB`; `0` = unbounded, `#3317`). Checkpoint 0 is always pinned.
pub const DEFAULT_CHECKPOINT_BUDGET: usize = 64 << 20;

/// Reason a [`RuntimeDebugSession`] yielded control back to the debugger / DAP frontend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DebugStop {
    /// Completed a single-step (`step_in` / `step_over` / `step_out` / `seek` / `step_back`).
    Step,
    /// Hit a registered breakpoint at `pc`.
    Breakpoint(IrPc),
    /// Hit a memory watchpoint `id` before executing the accessing instruction.
    MemWatch { id: u32, access: MemAccess },
    /// Hit an SSA value watchpoint `id` after its observed value changed.
    ValueWatch { id: u32, value: i64 },
    /// All live domains/tasks are paused (`DomainControl::set_paused(true)`, `#2615`) or parked
    /// with no runnable work available right now.
    Idle,
    /// The root domain finished (`Returned`, `Exited`, or `Trapped`).
    Exited(ContextExit),
}

/// Summary of a live task tracked by [`RuntimeDebugSession`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugThreadInfo {
    pub domain: DomainId,
    pub ctx: ContextId,
    pub kind: ContextKind,
    pub paused: bool,
    pub parked: bool,
    pub pc: Option<IrPc>,
}

/// What a parked thread is blocked on (DAP `#1986`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockedOn {
    Futex(u64),
    Join(u64),
}

/// One scheduler lifecycle event recorded by [`RuntimeDebugSession`] (DAP `#1981` / `#1987`,
/// driving `schedTrace` and `RaceModel`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedTraceEvent {
    Turn {
        turn: u64,
        task: usize,
    },
    ParkJoin {
        turn: u64,
        task: usize,
        child: usize,
    },
    ParkWait {
        turn: u64,
        task: usize,
        key: u64,
    },
    WakeNotify {
        turn: u64,
        waker: usize,
        wakee: usize,
    },
    WakeJoin {
        turn: u64,
        waker: usize,
        wakee: usize,
    },
    WakeTimeout {
        turn: u64,
        task: usize,
    },
    Spawn {
        turn: u64,
        parent: usize,
        task: usize,
    },
    Call {
        turn: u64,
        task: usize,
        module: u16,
        func: u32,
    },
    Return {
        turn: u64,
        task: usize,
    },
    Join {
        turn: u64,
        task: usize,
        child: usize,
    },
}

/// Callback invoked before every memory-accessing op (`(turn, task_id, event)`).
pub type AccessSinkFn = Box<dyn FnMut(u64, usize, MemEvent) + Send>;

/// Callback invoked for every [`SchedTraceEvent`].
pub type SchedSinkFn = Box<dyn FnMut(&SchedTraceEvent) + Send>;

/// Lifecycle event emitted when [`RuntimeDebugSession`] records a rewind anchor (checkpoint or
/// undo segment) or restores to one (`#2917`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RewindEvent {
    /// The engine just saved a rewind anchor at `turn` (state before instruction `turn`).
    Anchor(u64),
    /// The engine just restored to anchor `turn` (via `undo_to` or `seek`), before replaying
    /// `[turn, target_turn)`.
    Restored(u64),
}

/// Callback invoked on [`RuntimeDebugSession`] rewind anchor/restore transitions (`#2917`).
pub type RewindSinkFn = Box<dyn FnMut(RewindEvent) + Send>;

/// Guest memory layout snapshot for DAP `memoryMap` introspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemMapInfo {
    pub page_size: u64,
    pub mapped: u64,
    pub reserved: u64,
    pub page_runs: Vec<PageRun>,
}

/// Recorded debugger mutation re-applied deterministically across time-travel `seek` replays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScheduledWrite {
    Window {
        module: u32,
        addr: u64,
        bytes: Vec<u8>,
    },
    Var {
        module: u32,
        ctx: ContextId,
        frame: usize,
        name: String,
        value: i64,
        width: usize,
    },
}

/// Retention policy for the incremental [`RuntimeDebugSession`] undo journal (`#1556` / `#1558`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JournalPolicy {
    /// Maximum total pre-image bytes retained before evicting oldest undo history.
    pub byte_budget: usize,
    /// Turn interval between lightweight execution-state segment boundaries.
    pub segment_stride: u64,
}

impl Default for JournalPolicy {
    fn default() -> Self {
        Self {
            byte_budget: 16 << 20,
            segment_stride: 64,
        }
    }
}

/// One recorded host capability call outcome for deterministic replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapTapeRecord {
    pub turn: u64,
    pub domain: DomainId,
    pub ctx: ContextId,
    pub handle: i32,
    pub type_id: u32,
    pub op: u32,
    pub results: Vec<i64>,
}

/// Deterministic tape of host capability return values and park-to-wake turn spans recorded
/// during live debugging (`#2558`).
#[derive(Clone, Debug, Default)]
pub struct CapTape {
    pub records: Vec<CapTapeRecord>,
    /// O(1) lookup index: `(turn, domain, ctx) -> index in records`.
    index: std::collections::HashMap<(u64, DomainId, ContextId), usize>,
    /// Recorded host-answered park spans: `(park_turn, domain, ctx) -> wake_turn`
    /// (`u64::MAX` while still pending, updated to the wake turn when `drain_queues` admits the
    /// answer, `#2558`).
    park_wakes: std::collections::HashMap<(u64, DomainId, ContextId), u64>,
}

impl CapTape {
    pub fn record(&mut self, rec: CapTapeRecord) {
        let key = (rec.turn, rec.domain, rec.ctx);
        let idx = self.records.len();
        self.records.push(rec);
        self.index.insert(key, idx);
    }

    pub fn lookup(&self, turn: u64, domain: DomainId, ctx: ContextId) -> Option<&[i64]> {
        let &idx = self.index.get(&(turn, domain, ctx))?;
        self.records.get(idx).map(|r| r.results.as_slice())
    }

    pub fn record_park(&mut self, park_turn: u64, domain: DomainId, ctx: ContextId) {
        self.park_wakes
            .entry((park_turn, domain, ctx))
            .or_insert(u64::MAX);
    }

    pub fn record_park_wake(
        &mut self,
        park_turn: u64,
        domain: DomainId,
        ctx: ContextId,
        wake_turn: u64,
    ) {
        self.park_wakes.insert((park_turn, domain, ctx), wake_turn);
    }

    pub fn lookup_park_wake(
        &self,
        park_turn: u64,
        domain: DomainId,
        ctx: ContextId,
    ) -> Option<u64> {
        self.park_wakes.get(&(park_turn, domain, ctx)).copied()
    }

    /// Discard any recorded entries strictly at-or-after `turn` when live execution diverges
    /// forward from a rewound point.
    pub fn truncate_from(&mut self, turn: u64) {
        if self.records.iter().any(|r| r.turn >= turn) {
            self.records.retain(|r| r.turn < turn);
            self.index.clear();
            for (i, r) in self.records.iter().enumerate() {
                self.index.insert((r.turn, r.domain, r.ctx), i);
            }
        }
        self.park_wakes.retain(|&(pt, _, _), _| pt < turn);
    }
}

/// Deterministic scheduling tape recording which `(domain, ctx)` stepped on each turn.
#[derive(Clone, Debug, Default)]
pub struct SchedTape {
    pub turns: Vec<(DomainId, ContextId)>,
}

impl SchedTape {
    pub fn record(&mut self, domain: DomainId, ctx: ContextId) {
        self.turns.push((domain, ctx));
    }

    pub fn scheduled_at(&self, turn: u64) -> Option<(DomainId, ContextId)> {
        self.turns.get(turn as usize).copied()
    }
}

#[derive(Clone)]
struct DebugActiveFiber {
    handle: i64,
    ctx: ContextId,
    resumer_ctx: ContextId,
    resumer_kind: ContextKind,
    resumer_exec: ExecState,
    block: bool,
}

#[derive(Clone)]
struct DebugTask {
    world: Arc<DomainWorld>,
    ctx: ContextId,
    kind: ContextKind,
    exec: ExecState,
    fiber_stack: Vec<DebugActiveFiber>,
    tls: i64,
    thread_slot: Option<u16>,
    fuel: FuelCell,
}

impl DebugTask {
    fn new_root(world: Arc<DomainWorld>, mut exec: ExecState) -> DebugTask {
        let slot = world.domain.shadow_arena().map(|_| 0u32);
        exec.set_durable_shadow_base(world.durable_shadow_base(slot));
        let fuel = world.make_fuel_cell();
        DebugTask {
            world,
            ctx: ContextId(0),
            kind: ContextKind::Root,
            exec,
            fiber_stack: Vec::new(),
            tls: 0,
            thread_slot: None,
            fuel,
        }
    }

    fn new_thread(
        world: Arc<DomainWorld>,
        ctx: ContextId,
        slot: u16,
        exec: ExecState,
        tls: i64,
    ) -> DebugTask {
        let fuel = world.make_fuel_cell();
        DebugTask {
            world,
            ctx,
            kind: ContextKind::Thread,
            exec,
            fiber_stack: Vec::new(),
            tls,
            thread_slot: Some(slot),
            fuel,
        }
    }
}

#[derive(Clone, Copy)]
enum DebugParkKind {
    Futex,
    CapFutex,
    Reexec,
    CapCall {
        /// `Some(park_turn)` for non-reexec host-answered calls recorded in `CapTape` (`#2558`).
        replay_park_turn: Option<u64>,
    },
    /// Replayed host-answered cap park that wakes deterministically at `wake_turn` (`#2558`).
    ReplayCapWake {
        wake_turn: u64,
    },
}

struct ParkedDebugTask {
    task: DebugTask,
    key: WaitKey,
    slot: Option<Arc<WaitSlot>>,
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    deadline: Option<Deadline>,
    kind: DebugParkKind,
    blocked: Option<BlockedOn>,
    interruptible: bool,
}

struct SavedParkedTask {
    task: DebugTask,
    key: WaitKey,
    deadline: Option<Deadline>,
    kind: DebugParkKind,
    blocked: Option<BlockedOn>,
    interruptible: bool,
}

struct DomainCheckpoint {
    world: Arc<DomainWorld>,
    mem: Option<PageImage>,
    used_mem: u64,
    grown_mem_bytes: u64,
    next_carrier: u32,
    domain_table: DomainTableSnapshot,
    threads: ThreadTable,
    fibers: HashMap<ContextId, FiberRecord>,
    powerbox: Powerbox,
}

type ExtraStateBox = Arc<dyn std::any::Any + Send + Sync>;
type ExtraCaptureFn = Box<dyn Fn() -> ExtraStateBox + Send>;
type ExtraRestoreFn = Box<dyn Fn(&dyn std::any::Any) + Send>;

struct Checkpoint {
    turn: u64,
    runnable: Vec<DebugTask>,
    paused: Vec<DebugTask>,
    parked: Vec<SavedParkedTask>,
    domains: Vec<DomainCheckpoint>,
    domain_modules: Vec<(DomainId, Arc<DomainWorld>)>,
    selected: (DomainId, ContextId),
    sched_rng: u64,
    extra_states: Vec<ExtraStateBox>,
}

struct ExtraStateHook {
    capture: ExtraCaptureFn,
    restore: ExtraRestoreFn,
}

struct UndoWrite {
    turn: u64,
    world: Arc<DomainWorld>,
    addr: u64,
    old_bytes: Vec<u8>,
}

struct UndoSegment {
    turn: u64,
    tasks: Vec<DebugTask>,
    selected: (DomainId, ContextId),
    sched_rng: u64,
    extra_states: Vec<ExtraStateBox>,
}

struct UndoJournal {
    armed: bool,
    policy: JournalPolicy,
    writes: VecDeque<UndoWrite>,
    segments: VecDeque<UndoSegment>,
    bytes_used: usize,
    floor_turn: u64,
}

impl UndoJournal {
    fn new(armed: bool) -> Self {
        Self {
            armed,
            policy: JournalPolicy::default(),
            writes: VecDeque::new(),
            segments: VecDeque::new(),
            bytes_used: 0,
            floor_turn: 0,
        }
    }

    fn clear(&mut self, floor: u64) {
        self.writes.clear();
        self.segments.clear();
        self.bytes_used = 0;
        self.floor_turn = floor;
    }

    fn record_write(&mut self, turn: u64, world: Arc<DomainWorld>, addr: u64, old_bytes: Vec<u8>) {
        if !self.armed || old_bytes.is_empty() {
            return;
        }
        let cost = old_bytes.len();
        self.bytes_used += cost;
        self.writes.push_back(UndoWrite {
            turn,
            world,
            addr,
            old_bytes,
        });
        while self.bytes_used > self.policy.byte_budget {
            let Some(evicted) = self.writes.pop_front() else {
                break;
            };
            self.bytes_used = self.bytes_used.saturating_sub(evicted.old_bytes.len());
            self.floor_turn = self.floor_turn.max(evicted.turn.saturating_add(1));
        }
        while self
            .segments
            .front()
            .is_some_and(|s| s.turn < self.floor_turn)
        {
            self.segments.pop_front();
        }
    }

    fn truncate_after(&mut self, turn: u64) {
        while self.writes.back().is_some_and(|w| w.turn > turn) {
            if let Some(w) = self.writes.pop_back() {
                self.bytes_used = self.bytes_used.saturating_sub(w.old_bytes.len());
            }
        }
        while self.segments.back().is_some_and(|s| s.turn > turn) {
            self.segments.pop_back();
        }
    }

    fn can_undo_to(&self, target_turn: u64, cur_turn: u64) -> bool {
        self.armed
            && target_turn < cur_turn
            && target_turn >= self.floor_turn
            && self.segments.iter().any(|s| s.turn <= target_turn)
    }
}

/// Interactive debugger & time-travel session over a Bytecode [`DomainWorld`].
pub struct RuntimeDebugSession {
    root_world: Arc<DomainWorld>,
    runnable: VecDeque<DebugTask>,
    parked: Vec<ParkedDebugTask>,
    paused: Vec<DebugTask>,
    selected: (DomainId, ContextId),
    breakpoints: HashSet<IrPc>,
    mem_watches: Vec<MemWatch>,
    value_watches: Vec<ValueWatch>,
    next_watch_id: u32,
    turn: u64,
    cap_tape: CapTape,
    sched_tape: SchedTape,
    checkpoints: Vec<Checkpoint>,
    /// Deduplicated page-payload byte budget for `checkpoints` (`0` = unbounded, `#3317`).
    checkpoint_budget: usize,
    extra_hooks: Vec<ExtraStateHook>,
    exited: Option<ContextExit>,
    /// Retained root task after trap/exit so post-mortem `stackTrace`, `variables`, and `evaluate`
    /// can inspect the faulting/exiting frame until rewound.
    finished_root: Option<DebugTask>,
    replaying: bool,
    /// Suppress re-triggering the exact same breakpoint twice at the same turn.
    last_bp_turn: Option<u64>,
    last_mem_watch_turn: Option<u64>,
    /// Last faulting guest address on `Trap::MemoryFault` (DAP `#1190`).
    last_fault_addr: Option<u64>,
    /// Optional per-memory-op observer (`MemModel` / `RaceModel`).
    access_sink: Option<AccessSinkFn>,
    /// Optional recorded scheduler trace (`schedTrace`).
    sched_trace: Option<Vec<SchedTraceEvent>>,
    /// Optional live scheduler event consumer (`RaceModel`).
    sched_sink: Option<SchedSinkFn>,
    /// Optional rewind anchor/restore lifecycle observer (`MemModel`, `#2917`).
    rewind_sink: Option<RewindSinkFn>,
    /// When `true`, only the selected task advances (DAP `singleThread`).
    single_thread: bool,
    /// Optional deterministic scheduler seed (PRNG state over `runnable`).
    sched_seed: Option<u64>,
    sched_rng: u64,
    /// Optional explicit per-turn context-ID schedule plan (DAP `schedule` witness replay).
    sched_plan: Option<Vec<u64>>,
    /// When `true` (DAP mode) and `sched_seed` is `None`, rotate deterministically across
    /// runnable tasks every `DEBUG_QUANTUM` turns (lowest-index within the first quantum).
    lowest_index_sched: bool,
    /// When `true` (during non-`singleThread` `step_over`/`step_out`), share turns 1-for-1 across
    /// runnable tasks so stepping over a spin-wait on another thread's flag always terminates.
    stepping_round_robin: bool,
    /// Concrete forced switches `(turn, ctx_id)` replayed across `seek`.
    forced_switches: Vec<(u64, u64)>,
    /// Recorded debugger state writes `(turn, write)` replayed across `seek`.
    scheduled_writes: Vec<(u64, ScheduledWrite)>,
    /// Most recently stepped task (for `focus_last_ran`).
    last_ran: Option<(DomainId, ContextId)>,
    /// Bounded incremental undo journal (`#1556`).
    journal: UndoJournal,
    undo_steps: usize,
    replay_steps: usize,
    /// When `true`, skip reverse-debugging history (checkpoints, undo journal, `sched_tape`,
    /// `cap_tape`, `stoppable_history`) so forward-only capture runs at full speed with O(1) RAM.
    forward_only: bool,
    /// Incremental `(turn, ctx_id, depth, has_source_loc)` history for O(1) depth-aware
    /// `step_back` target search (replaces the legacy O(N) probe replay).
    stoppable_history: Vec<(u64, u64, usize, bool)>,
    /// Deterministic `module_id -> (DomainId, DomainWorld)` registry (module 0 = root; module 1+ =
    /// spawned child domains, `#2239`).
    domain_modules: Vec<(DomainId, Arc<DomainWorld>)>,
    /// Module-scoped breakpoints `(module_id, pc)` bound from `set_line_breakpoints` (`#2239`).
    domain_breakpoints: HashSet<(u32, IrPc)>,
    /// Source-line breakpoint requests `(file, lines)` automatically bound into newly spawned
    /// child modules as they arrive (`#2239`).
    line_bps: Vec<(String, Vec<u32>)>,
}

impl RuntimeDebugSession {
    /// Launch a new debug session for an `Engine::Bytecode` module under `cfg` (forced into
    /// `RunMode::Cooperative` for deterministic single-stepping).
    pub fn new(
        engine: Engine,
        entry_func: u32,
        args: &[i64],
        cfg: RunConfig,
    ) -> Result<RuntimeDebugSession, Trap> {
        Self::new_inner(engine, entry_func, args, cfg, false)
    }

    fn new_inner(
        engine: Engine,
        entry_func: u32,
        args: &[i64],
        mut cfg: RunConfig,
        forward_only: bool,
    ) -> Result<RuntimeDebugSession, Trap> {
        cfg.mode = RunMode::Cooperative;
        let code = match &engine {
            Engine::Bytecode(c) => Arc::clone(c),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(_) => return Err(Trap::CapFault),
        };
        let root_world = DomainWorld::new(engine, cfg)?;
        if !forward_only {
            if let Some(ref bmem) = root_world.image().bytecode_mem {
                bmem.enable_dirty_tracking();
            }
        }
        let root_exec = ExecState::new_entry(&code, entry_func, args)?;
        let root_task = DebugTask::new_root(Arc::clone(&root_world), root_exec);
        let selected = (root_world.domain.id, ContextId(0));
        let domain_modules = vec![(root_world.domain.id, Arc::clone(&root_world))];
        let mut runnable = VecDeque::new();
        runnable.push_back(root_task);

        let mut sess = RuntimeDebugSession {
            root_world,
            runnable,
            parked: Vec::new(),
            paused: Vec::new(),
            selected,
            breakpoints: HashSet::new(),
            mem_watches: Vec::new(),
            value_watches: Vec::new(),
            next_watch_id: 1,
            turn: 0,
            cap_tape: CapTape::default(),
            sched_tape: SchedTape::default(),
            checkpoints: Vec::new(),
            checkpoint_budget: DEFAULT_CHECKPOINT_BUDGET,
            extra_hooks: Vec::new(),
            exited: None,
            finished_root: None,
            replaying: false,
            last_bp_turn: None,
            last_mem_watch_turn: None,
            last_fault_addr: None,
            access_sink: None,
            sched_trace: None,
            sched_sink: None,
            rewind_sink: None,
            single_thread: false,
            sched_seed: None,
            sched_rng: 0,
            sched_plan: None,
            lowest_index_sched: false,
            stepping_round_robin: false,
            forced_switches: Vec::new(),
            scheduled_writes: Vec::new(),
            last_ran: None,
            journal: UndoJournal::new(!forward_only),
            undo_steps: 0,
            replay_steps: 0,
            forward_only,
            stoppable_history: Vec::new(),
            domain_modules,
            domain_breakpoints: HashSet::new(),
            line_bps: Vec::new(),
        };
        if !forward_only {
            sess.save_checkpoint();
            sess.save_undo_segment();
        }
        Ok(sess)
    }

    /// Construct a forward-only [`RuntimeDebugSession`] that skips reverse-history recording
    /// (checkpoints, undo journal, tapes) for fast breakpoint/watchpoint capture (e.g. Futamura).
    pub fn new_forward_only(
        engine: Engine,
        entry_func: u32,
        args: &[i64],
        cfg: RunConfig,
    ) -> Result<Self, Trap> {
        Self::new_inner(engine, entry_func, args, cfg, true)
    }

    /// Restore a live time-travel [`RuntimeDebugSession`] directly from a canonical v60
    /// [`temen_snapshot::runtime::RuntimeArtifact`] (e.g. captured from a live `run_entry`,
    /// `CoopPump`, `ParallelRun`, or another `RuntimeDebugSession::freeze_artifact`) (`#2658`,
    /// `#3318`).
    ///
    /// Checkpoint 0 is anchored at the thawed state so `step_back()` / `seek(0)` can rewind to the
    /// exact thawed moment.
    pub fn from_artifact(
        engine: Engine,
        entry_func: u32,
        entry_args: &[i64],
        art: &temen_snapshot::runtime::RuntimeArtifact,
        mut cfg: RunConfig,
    ) -> Result<RuntimeDebugSession, temen_snapshot::runtime::RuntimeSnapshotError> {
        use temen_snapshot::runtime::RuntimeSnapshotError;
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if matches!(engine, Engine::Cranelift(_)) {
            return Err(RuntimeSnapshotError::Malformed(
                "RuntimeDebugSession::from_artifact requires Engine::Bytecode",
            ));
        }
        cfg.mode = RunMode::Cooperative;
        let RestoredCut {
            world: root_world,
            root_task,
            coop_extra_tasks,
            ..
        } = restore_cut_from_artifact(engine, entry_func, entry_args, art, cfg, false)?;
        let root_ct = root_task.ok_or(RuntimeSnapshotError::Malformed(
            "thawed debug session missing root task",
        ))?;

        let arm_dirty = |w: &DomainWorld| {
            if let Some(ref bmem) = w.image().bytecode_mem {
                bmem.enable_dirty_tracking();
            }
        };
        arm_dirty(&root_world);

        let mut domain_modules = vec![(root_world.domain.id, Arc::clone(&root_world))];
        let mut runnable = VecDeque::new();
        let root_fuel = root_world.make_fuel_cell();
        runnable.push_back(DebugTask {
            world: Arc::clone(&root_world),
            ctx: root_ct.ctx,
            kind: root_ct.kind,
            exec: root_ct.exec,
            fiber_stack: Vec::new(),
            tls: root_ct.tls,
            thread_slot: root_ct.thread_slot,
            fuel: root_fuel,
        });
        for (w, t) in coop_extra_tasks {
            arm_dirty(&w);
            if !domain_modules.iter().any(|(id, _)| *id == w.domain.id) {
                domain_modules.push((w.domain.id, Arc::clone(&w)));
            }
            let fuel = w.make_fuel_cell();
            runnable.push_back(DebugTask {
                world: w,
                ctx: t.ctx,
                kind: t.kind,
                exec: t.exec,
                fiber_stack: Vec::new(),
                tls: t.tls,
                thread_slot: t.thread_slot,
                fuel,
            });
        }
        let selected = (root_world.domain.id, ContextId(0));
        let mut sess = RuntimeDebugSession {
            root_world,
            runnable,
            parked: Vec::new(),
            paused: Vec::new(),
            selected,
            breakpoints: HashSet::new(),
            mem_watches: Vec::new(),
            value_watches: Vec::new(),
            next_watch_id: 1,
            turn: 0,
            cap_tape: CapTape::default(),
            sched_tape: SchedTape::default(),
            checkpoints: Vec::new(),
            checkpoint_budget: DEFAULT_CHECKPOINT_BUDGET,
            extra_hooks: Vec::new(),
            exited: None,
            finished_root: None,
            replaying: false,
            last_bp_turn: None,
            last_mem_watch_turn: None,
            last_fault_addr: None,
            access_sink: None,
            sched_trace: None,
            sched_sink: None,
            rewind_sink: None,
            single_thread: false,
            sched_seed: None,
            sched_rng: 0,
            sched_plan: None,
            lowest_index_sched: false,
            stepping_round_robin: false,
            forced_switches: Vec::new(),
            scheduled_writes: Vec::new(),
            last_ran: None,
            journal: UndoJournal::new(true),
            undo_steps: 0,
            replay_steps: 0,
            forward_only: false,
            stoppable_history: Vec::new(),
            domain_modules,
            domain_breakpoints: HashSet::new(),
            line_bps: Vec::new(),
        };
        sess.save_checkpoint();
        sess.save_undo_segment();
        Ok(sess)
    }

    /// Non-destructively export this live [`RuntimeDebugSession`]'s current state (memory,
    /// handles, budgets, pipes/regions, host caps, fibers, threads, children, and canonical
    /// `TAG_FRAMES` execution frames) as canonical v60 wire bytes (`#2658`, `#3318`).
    ///
    /// The returned bytes can be thawed directly via [`crate::durable::thaw`] /
    /// [`crate::durable::thaw_with_args`] or [`Self::from_artifact`], and the debug session can
    /// continue stepping forward or backward afterwards.
    pub fn freeze_artifact(
        &self,
    ) -> Result<Vec<u8>, temen_snapshot::runtime::RuntimeSnapshotError> {
        use temen_snapshot::runtime::{ContextFramesKind, RuntimeSnapshotError};
        if self.exited.is_some() {
            return Err(RuntimeSnapshotError::Malformed(
                "cannot freeze an exited RuntimeDebugSession",
            ));
        }
        let mut extra: HashMap<DomainId, ExtraDomainFrames> = HashMap::new();
        let mut capture_task = |task: &DebugTask, rewind: bool| {
            let img = task.world.image();
            #[allow(irrefutable_let_patterns)]
            let Engine::Bytecode(ref code) = img.engine
            else {
                return;
            };
            let mut exec = task.exec.clone();
            if rewind {
                exec.rewind_for_reexec();
            }
            let mut fstack = task.fiber_stack.clone();
            while let Some(active) = fstack.pop() {
                let fiber_exec = std::mem::replace(&mut exec, active.resumer_exec);
                let (fslot, _) = temen_kernel::unpack_fiber_handle(active.handle);
                if let Ok(cf) = fiber_exec.capture_frames(code, ContextFramesKind::Fiber(fslot)) {
                    extra
                        .entry(task.world.domain.id)
                        .or_default()
                        .frames
                        .push(cf);
                }
                exec.rewind_for_reexec();
            }
            if !exec.has_frames() {
                return;
            }
            let ed = extra.entry(task.world.domain.id).or_default();
            if let Some(slot) = task.thread_slot {
                let handle = task
                    .world
                    .threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .handle_of_slot(slot);
                if let Some(h) = handle {
                    ed.thread_tls.insert(h, task.tls);
                    if let Ok(cf) = exec.capture_frames(code, ContextFramesKind::Thread(h as u32)) {
                        ed.frames.push(cf);
                    }
                }
            } else {
                ed.root_tls = Some(task.tls);
                if let Ok(cf) = exec.capture_frames(code, ContextFramesKind::Root) {
                    ed.frames.push(cf);
                }
            }
        };
        for t in &self.runnable {
            capture_task(t, false);
        }
        for t in &self.paused {
            capture_task(t, false);
        }
        for p in &self.parked {
            let rewind = matches!(
                p.kind,
                DebugParkKind::Futex
                    | DebugParkKind::CapCall { .. }
                    | DebugParkKind::ReplayCapWake { .. }
            );
            capture_task(&p.task, rewind);
        }
        self.root_world.quiesce_and_capture_with_frames(0, &extra)
    }

    /// Enable or disable forward-only mode (disables checkpointing, undo journal, and replay
    /// tapes, and drops any buffered history when enabled).
    pub fn set_forward_only(&mut self, on: bool) {
        self.forward_only = on;
        if on {
            self.set_journal_armed(false);
            self.checkpoints.clear();
            self.stoppable_history.clear();
        }
    }

    /// Root domain's [`DomainControl`] (allows tests/DAP frontends to call `set_paused`, `kill`,
    /// `trigger_freeze`, etc. — `#2615`).
    pub fn domain_ctl(&self) -> DomainControl {
        self.root_world.ctl.clone()
    }

    /// Root [`DomainWorld`] reference.
    pub fn root_world(&self) -> &Arc<DomainWorld> {
        &self.root_world
    }

    /// Runtime [`temen_kernel::WaitIndex`] for waking parked external capabilities
    /// (`StdPowerbox::provide_stdin`, `DeclaredCapHub::provide_cap`).
    pub fn wait_index(&self) -> &Arc<temen_kernel::WaitIndex> {
        &self.root_world.waits
    }

    /// Current deterministic instruction turn counter.
    pub fn turn(&self) -> u64 {
        self.turn
    }

    /// Recorded capability call tape.
    pub fn cap_tape(&self) -> &CapTape {
        &self.cap_tape
    }

    /// Recorded scheduling interleaving tape.
    pub fn sched_tape(&self) -> &SchedTape {
        &self.sched_tape
    }

    /// Number of stored time-travel checkpoints.
    pub fn checkpoint_count(&self) -> usize {
        self.checkpoints.len()
    }

    /// Configure the maximum deduplicated page-payload bytes retained by time-travel checkpoints
    /// (`0` = unbounded; default [`DEFAULT_CHECKPOINT_BUDGET`]). Checkpoint 0 is always pinned.
    pub fn set_checkpoint_budget(&mut self, bytes: usize) {
        self.checkpoint_budget = bytes;
        self.evict_checkpoints_over_budget();
    }

    /// Total deduplicated page-payload bytes currently held across all stored checkpoints.
    pub fn checkpoint_held_bytes(&self) -> usize {
        let mut total = 0usize;
        let mut prev: Option<&Checkpoint> = None;
        for cp in &self.checkpoints {
            for d in &cp.domains {
                if let Some(ref img) = d.mem {
                    let below = prev
                        .and_then(|p| {
                            p.domains
                                .iter()
                                .find(|pd| pd.world.domain.id == d.world.domain.id)
                        })
                        .and_then(|pd| pd.mem.as_ref());
                    total += img.unique_bytes_beyond(below);
                }
            }
            prev = Some(cp);
        }
        total
    }

    // ---- Breakpoints & Watchpoints -------------------------------------------------------------

    pub fn add_breakpoint(&mut self, pc: IrPc) {
        self.breakpoints.insert(pc);
    }

    pub fn remove_breakpoint(&mut self, pc: IrPc) {
        self.breakpoints.remove(&pc);
    }

    pub fn clear_breakpoints(&mut self) {
        self.breakpoints.clear();
        self.domain_breakpoints.clear();
        self.line_bps.clear();
    }

    /// Returns `true` if `pc` (in the selected domain's module) is a breakpoint.
    pub fn is_breakpoint(&self, pc: IrPc) -> bool {
        let m = self.selected_module();
        self.breakpoints.contains(&pc) || self.domain_breakpoints.contains(&(m, pc))
    }

    /// Suppress re-triggering a breakpoint at the current turn so `continue` makes progress
    /// after `seek` or `undo_to` lands on a breakpoint op.
    pub fn arm_breakpoint_skip(&mut self) {
        self.last_bp_turn = Some(self.turn);
    }

    /// Replace source `file`'s line breakpoints with `lines`, binding across the root module and
    /// all currently known child modules (and auto-binding any future spawned child modules, `#2239`).
    pub fn set_line_breakpoints(&mut self, file: &str, lines: Vec<u32>) -> Vec<Option<u32>> {
        self.line_bps.retain(|(f, _)| f != file);
        if !lines.is_empty() {
            self.line_bps.push((file.to_string(), lines.clone()));
        }
        self.rebuild_domain_breakpoints();
        lines
            .iter()
            .map(|&line| {
                self.domain_modules.iter().find_map(|(_, w)| {
                    let img = w.image();
                    let di = img.code().debug_info.as_deref()?;
                    bind_line_with_line(di, file, line).map(|(bound_line, _)| bound_line)
                })
            })
            .collect()
    }

    fn module_id_for_domain(&self, dom: DomainId) -> u32 {
        self.domain_modules
            .iter()
            .position(|(d, _)| *d == dom)
            .unwrap_or(0) as u32
    }

    fn register_domain_module(&mut self, world: &Arc<DomainWorld>) -> u32 {
        if let Some(pos) = self
            .domain_modules
            .iter()
            .position(|(d, _)| *d == world.domain.id)
        {
            return pos as u32;
        }
        if !self.forward_only {
            if let Some(ref bmem) = world.image().bytecode_mem {
                bmem.enable_dirty_tracking();
            }
        }
        let id = self.domain_modules.len() as u32;
        self.domain_modules
            .push((world.domain.id, Arc::clone(world)));
        self.rebind_line_breakpoints_for(id, world);
        id
    }

    fn rebind_line_breakpoints_for(&mut self, mod_id: u32, world: &Arc<DomainWorld>) {
        let img = world.image();
        let Some(di) = img.code().debug_info.as_deref() else {
            return;
        };
        let root_di = if mod_id > 0 {
            self.root_world.image().code().debug_info.clone()
        } else {
            None
        };
        for (file, lines) in &self.line_bps {
            for &line in lines {
                if let Some((bound_line, pc)) = bind_line_with_line(di, file, line) {
                    if let Some(ref rdi) = root_di {
                        if let Some((root_line, _)) = bind_line_with_line(rdi, file, line) {
                            if bound_line != root_line {
                                continue;
                            }
                        }
                    }
                    self.domain_breakpoints.insert((mod_id, pc));
                }
            }
        }
    }

    fn rebuild_domain_breakpoints(&mut self) {
        self.domain_breakpoints.clear();
        let mods: Vec<(u32, Arc<DomainWorld>)> = self
            .domain_modules
            .iter()
            .enumerate()
            .map(|(i, (_, w))| (i as u32, Arc::clone(w)))
            .collect();
        for (id, w) in mods {
            self.rebind_line_breakpoints_for(id, &w);
        }
    }

    /// Return the `-g` [`temen_ir::DebugInfo`] for module index `module` (`0` = root, `1+` = child
    /// domains).
    pub fn debug_info_for(&self, module: u32) -> Option<Arc<temen_ir::DebugInfo>> {
        let (_, w) = self.domain_modules.get(module as usize)?;
        w.image().code().debug_info.clone()
    }

    /// Module index (`0` = root, `1+` = child domain) of the currently selected task.
    pub fn selected_module(&self) -> u32 {
        self.module_id_for_domain(self.selected.0)
    }

    /// Recorded `(turn, ctx_id, frame_depth, has_source_loc)` history of executed turns.
    pub fn stoppable_history(&self) -> &[(u64, u64, usize, bool)] {
        &self.stoppable_history
    }

    /// Terminal exit of the root domain, if it has finished.
    pub fn exited(&self) -> Option<&ContextExit> {
        self.exited.as_ref()
    }

    /// Context IDs currently in the runnable queue (in scheduling order).
    pub fn runnable_ctxs(&self) -> Vec<u64> {
        self.runnable.iter().map(|t| u64::from(t.ctx.0)).collect()
    }

    /// Bind a source `(file, line)` to the first matching [`IrPc`] in the selected domain's
    /// debug info.
    pub fn bind_line(&self, file: &str, line: u32) -> Option<IrPc> {
        let task = self.selected_task()?;
        let img = task.world.image();
        let di = img.code().debug_info.as_deref()?;
        bind_line(di, file, line)
    }

    /// Register a memory watchpoint over `[addr, addr + len)` returning its unique watch ID.
    pub fn add_mem_watch(&mut self, addr: u64, len: u64, kind: WatchKind) -> u32 {
        let id = self.next_watch_id;
        self.next_watch_id += 1;
        self.mem_watches.push(MemWatch {
            id,
            addr,
            len,
            kind,
        });
        id
    }

    pub fn remove_mem_watch(&mut self, id: u32) {
        self.mem_watches.retain(|w| w.id != id);
    }

    /// Register an SSA value watchpoint in function `func`, returning its unique watch ID.
    pub fn add_value_watch(&mut self, func: u32, site: ValueSite) -> u32 {
        let id = self.next_watch_id;
        self.next_watch_id += 1;
        let last = self.selected_task().and_then(|task| {
            let img = task.world.image();
            let mut probe = ValueWatch {
                id,
                func,
                site: site.clone(),
                last: None,
            };
            poll_value_watch(img.code(), &task.exec, &mut probe)
        });
        self.value_watches.push(ValueWatch {
            id,
            func,
            site,
            last,
        });
        id
    }

    pub fn remove_value_watch(&mut self, id: u32) {
        self.value_watches.retain(|w| w.id != id);
    }

    // ---- Inspection ----------------------------------------------------------------------------

    fn selected_task(&self) -> Option<&DebugTask> {
        self.runnable
            .iter()
            .find(|t| (t.world.domain.id, t.ctx) == self.selected)
            .or_else(|| {
                self.paused
                    .iter()
                    .find(|t| (t.world.domain.id, t.ctx) == self.selected)
            })
            .or_else(|| {
                self.parked
                    .iter()
                    .find(|p| (p.task.world.domain.id, p.task.ctx) == self.selected)
                    .map(|p| &p.task)
            })
            .or_else(|| self.runnable.front())
            .or_else(|| self.paused.first())
            .or_else(|| self.parked.first().map(|p| &p.task))
            .or(self.finished_root.as_ref())
    }

    pub fn current_ir_pc(&self) -> Option<IrPc> {
        let task = self.selected_task()?;
        let img = task.world.image();
        task.exec.current_ir_pc(img.code())
    }

    pub fn frames(&self) -> Vec<IrPc> {
        let Some(task) = self.selected_task() else {
            return Vec::new();
        };
        let img = task.world.image();
        task.exec.frames_ir(img.code())
    }

    pub fn source_loc(&self) -> Option<(String, u32, u32)> {
        let pc = self.current_ir_pc()?;
        let task = self.selected_task()?;
        let img = task.world.image();
        let di = img.code().debug_info.as_deref()?;
        let (file, line, col) = source_loc(di, pc)?;
        Some((file.to_string(), line, col))
    }

    /// Read a source-level variable by name at `frame_depth` (`0` = innermost frame) across ALL 6
    /// `VarLoc` forms (`Window`, `Ssa`, `SsaList`, `WindowVia`, `Fixed`, `Tls`).
    pub fn read_var(&self, frame_depth: usize, name: &str, width: usize) -> Option<VarValue> {
        let task = self.selected_task()?;
        let img = task.world.image();
        let code = img.code();
        if let Some(ref bmem) = img.bytecode_mem {
            let dbg_mem = DebugMemReader(bmem);
            return read_var(
                code,
                &task.exec,
                Some(&dbg_mem),
                task.tls,
                frame_depth,
                name,
                width,
            );
        }
        let mem_arc = task.world.guest_mem_arc();
        read_var(
            code,
            &task.exec,
            mem_arc.as_deref(),
            task.tls,
            frame_depth,
            name,
            width,
        )
    }

    /// Read raw SSA register `val_idx` in the current block of `frame_depth` (`0` = innermost
    /// active frame), returning `(func, block, reg)` if the value has been defined by this stop.
    pub fn read_ssa_raw(
        &self,
        frame_depth: usize,
        val_idx: usize,
    ) -> Option<(u32, u32, temen_bytecode::Reg)> {
        let task = self.selected_task()?;
        let img = task.world.image();
        let code = img.code();
        let pcs = task.exec.frames_ir(code);
        let pc = *pcs.get(frame_depth)?;
        let reg = task.exec.read_ssa_at(
            code,
            frame_depth,
            pc.block,
            pc.inst,
            u32::try_from(val_idx).ok()?,
        )?;
        Some((pc.func, pc.block, reg))
    }

    /// Resolve a variable's guest window address (if memory-resident) at `frame_depth`.
    pub fn var_addr(&self, frame_depth: usize, name: &str) -> Option<u64> {
        let task = self.selected_task()?;
        let img = task.world.image();
        let code = img.code();
        var_addr(code, &task.exec, task.tls, frame_depth, name)
    }

    pub fn read_window(&self, offset: u64, len: usize) -> Result<Vec<u8>, Trap> {
        let world = self
            .selected_task()
            .map(|t| &t.world)
            .unwrap_or(&self.root_world);
        let img = world.image();
        if let Some(ref bmem) = img.bytecode_mem {
            let mut buf = vec![0u8; len];
            bmem.read_bytes_debug(offset, &mut buf)?;
            return Ok(buf);
        }
        drop(img);
        let mem = world.guest_mem_arc().ok_or(Trap::MemoryFault)?;
        let mut buf = vec![0u8; len];
        mem.read_bytes(offset, &mut buf)?;
        Ok(buf)
    }

    pub fn write_window(&self, offset: u64, bytes: &[u8]) -> Result<(), Trap> {
        let task = self.selected_task().ok_or(Trap::MemoryFault)?;
        let mem = task.world.guest_mem_arc().ok_or(Trap::MemoryFault)?;
        mem.write_bytes(offset, bytes)
    }

    pub fn threads(&self) -> Vec<DebugThreadInfo> {
        let mut out = Vec::new();
        for t in &self.runnable {
            let pc = t.exec.current_ir_pc(t.world.image().code());
            out.push(DebugThreadInfo {
                domain: t.world.domain.id,
                ctx: t.ctx,
                kind: t.kind,
                paused: t.world.domain.is_paused(),
                parked: false,
                pc,
            });
        }
        for t in &self.paused {
            let pc = t.exec.current_ir_pc(t.world.image().code());
            out.push(DebugThreadInfo {
                domain: t.world.domain.id,
                ctx: t.ctx,
                kind: t.kind,
                paused: true,
                parked: false,
                pc,
            });
        }
        for p in &self.parked {
            let pc = p.task.exec.current_ir_pc(p.task.world.image().code());
            out.push(DebugThreadInfo {
                domain: p.task.world.domain.id,
                ctx: p.task.ctx,
                kind: p.task.kind,
                paused: p.task.world.domain.is_paused(),
                parked: true,
                pc,
            });
        }
        out
    }

    pub fn select_thread(&mut self, domain: DomainId, ctx: ContextId) -> bool {
        let exists = self
            .runnable
            .iter()
            .any(|t| t.world.domain.id == domain && t.ctx == ctx)
            || self
                .paused
                .iter()
                .any(|t| t.world.domain.id == domain && t.ctx == ctx)
            || self
                .parked
                .iter()
                .any(|p| p.task.world.domain.id == domain && p.task.ctx == ctx);
        if exists {
            self.selected = (domain, ctx);
        }
        exists
    }

    // ---- DAP Observability, Policy, Mutation, & Undo Journal -----------------------------------

    /// Install or clear a per-memory-op observer (`MemModel` / `RaceModel`).
    pub fn set_access_sink(&mut self, sink: Option<AccessSinkFn>) {
        self.access_sink = sink;
    }

    /// Arm or disarm the recorded scheduler trace tape (`schedTrace`).
    pub fn set_sched_trace(&mut self, on: bool) {
        if on {
            if self.sched_trace.is_none() {
                self.sched_trace = Some(Vec::new());
            }
        } else {
            self.sched_trace = None;
        }
    }

    /// Recorded scheduler trace events when armed.
    pub fn sched_trace(&self) -> Option<&[SchedTraceEvent]> {
        self.sched_trace.as_deref()
    }

    /// Install or clear a live scheduler-event consumer (`RaceModel`).
    pub fn set_sched_sink(&mut self, sink: Option<SchedSinkFn>) {
        self.sched_sink = sink;
    }

    /// Install or clear a rewind anchor/restore lifecycle observer (`MemModel`, `#2917`).
    pub fn set_rewind_sink(&mut self, sink: Option<RewindSinkFn>) {
        self.rewind_sink = sink;
    }

    /// Restrict stepping to the currently selected thread only (DAP `singleThread`).
    pub fn set_single_thread(&mut self, on: bool) {
        self.single_thread = on;
    }

    /// Configure a deterministic scheduler seed for pseudo-random runnable-task selection.
    pub fn set_sched_seed(&mut self, seed: Option<u64>) {
        self.sched_seed = seed;
        self.sched_rng = seed.unwrap_or(0).wrapping_add(0x9e37_79b9_7f4a_7c15);
        if self.turn == 0 {
            if let Some(cp) = self.checkpoints.first_mut() {
                if cp.turn == 0 {
                    cp.sched_rng = self.sched_rng;
                }
            }
            if let Some(seg) = self.journal.segments.front_mut() {
                if seg.turn == 0 {
                    seg.sched_rng = self.sched_rng;
                }
            }
        }
    }

    /// Configure an explicit per-turn context-ID schedule plan (DAP `schedule` witness replay).
    pub fn set_sched_plan(&mut self, plan: Option<Vec<u64>>) {
        self.sched_plan = plan;
    }

    /// When `on`, always schedule the lowest-index runnable `(DomainId, ContextId)` task when
    /// unseeded (matching DAP's deterministic default policy).
    pub fn set_lowest_index_sched(&mut self, on: bool) {
        self.lowest_index_sched = on;
    }

    /// Force the scheduler to pick `target_ctx` (or the next runnable thread other than the front
    /// when `None`) at the current turn, recording the override for deterministic replay.
    pub fn force_switch(&mut self, target_ctx: Option<u64>) -> Option<u64> {
        let chosen = match target_ctx {
            Some(id) => self
                .runnable
                .iter()
                .find(|t| u64::from(t.ctx.0) == id)
                .map(|t| u64::from(t.ctx.0))?,
            None => self.runnable.get(1).map(|t| u64::from(t.ctx.0))?,
        };
        self.forced_switches.push((self.turn, chosen));
        Some(chosen)
    }

    /// Report what each parked thread is currently blocked on (DAP `#1986`).
    pub fn blocked_on(&self) -> Vec<(u64, BlockedOn)> {
        self.parked
            .iter()
            .filter_map(|p| p.blocked.map(|b| (u64::from(p.task.ctx.0), b)))
            .collect()
    }

    /// Return the currently selected `(DomainId, ContextId)`.
    pub fn selected_thread(&self) -> (DomainId, ContextId) {
        self.selected
    }

    /// Return the `(DomainId, ContextId)` that stepped most recently.
    pub fn last_ran_thread(&self) -> Option<(DomainId, ContextId)> {
        self.last_ran
    }

    /// Return the selected domain's `-g` [`DebugInfo`], if present.
    pub fn debug_info(&self) -> Option<Arc<temen_ir::DebugInfo>> {
        let task = self.selected_task()?;
        task.world.image().code().debug_info.clone()
    }

    /// Bind a source `(file, line)` returning both the bound line and [`IrPc`].
    pub fn bind_line_with_line(&self, file: &str, line: u32) -> Option<(u32, IrPc)> {
        let task = self.selected_task()?;
        let img = task.world.image();
        let di = img.code().debug_info.as_deref()?;
        bind_line_with_line(di, file, line)
    }

    /// Resolve an SSA-resident variable in `frame_depth` for [`Self::add_value_watch`].
    pub fn resolve_value_watch(&self, frame_depth: usize, name: &str) -> Option<(u32, ValueSite)> {
        let task = self.selected_task()?;
        let img = task.world.image();
        resolve_value_watch(img.code(), &task.exec, frame_depth, name)
    }

    /// Guest linear-memory layout snapshot for DAP `memoryMap`.
    pub fn mem_map_info(&self) -> Option<MemMapInfo> {
        let world = self
            .selected_task()
            .map(|t| &t.world)
            .unwrap_or(&self.root_world);
        let mem = world.guest_mem_arc()?;
        Some(MemMapInfo {
            page_size: mem.page_size(),
            mapped: mem.window_size(),
            reserved: mem.reserved_size(),
            page_runs: mem.page_runs(),
        })
    }

    /// Last faulting guest address observed on `Trap::MemoryFault` (DAP `#1190`).
    pub fn fault_addr(&self) -> Option<u64> {
        self.last_fault_addr
    }

    /// Mutate guest window bytes at `offset` and record the write so time-travel `seek` replays it
    /// deterministically at the current turn.
    pub fn record_write_window(&mut self, offset: u64, bytes: &[u8]) -> bool {
        let Some((domain, world, mem)) = self.selected_task().and_then(|t| {
            Some((
                t.world.domain.id,
                Arc::clone(&t.world),
                t.world.guest_mem_arc()?,
            ))
        }) else {
            return false;
        };
        let module = self.module_id_for_domain(domain);
        let mut old = vec![0u8; bytes.len()];
        let had_old = mem.read_bytes(offset, &mut old).is_ok();
        if mem.write_bytes(offset, bytes).is_err() {
            return false;
        }
        if had_old {
            self.journal.record_write(self.turn, world, offset, old);
        }
        self.scheduled_writes.push((
            self.turn,
            ScheduledWrite::Window {
                module,
                addr: offset,
                bytes: bytes.to_vec(),
            },
        ));
        true
    }

    /// Mutate source variable `name` in `frame_depth` (supporting all 6 `VarLoc` forms) and record
    /// the write so time-travel `seek` replays it deterministically at the current turn.
    pub fn write_var(&mut self, frame_depth: usize, name: &str, value: i64, width: usize) -> bool {
        let target = self.selected;
        let module = self.module_id_for_domain(target.0);
        let ok = self.apply_var_write(target.0, target.1, frame_depth, name, value, width, true);
        if ok {
            self.scheduled_writes.push((
                self.turn,
                ScheduledWrite::Var {
                    module,
                    ctx: target.1,
                    frame: frame_depth,
                    name: name.to_string(),
                    value,
                    width,
                },
            ));
        }
        ok
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_var_write(
        &mut self,
        domain: DomainId,
        ctx: ContextId,
        frame_depth: usize,
        name: &str,
        value: i64,
        width: usize,
        record_journal: bool,
    ) -> bool {
        let task = self
            .runnable
            .iter_mut()
            .find(|t| t.world.domain.id == domain && t.ctx == ctx)
            .or_else(|| {
                self.paused
                    .iter_mut()
                    .find(|t| t.world.domain.id == domain && t.ctx == ctx)
            })
            .or_else(|| {
                self.parked
                    .iter_mut()
                    .find(|p| p.task.world.domain.id == domain && p.task.ctx == ctx)
                    .map(|p| &mut p.task)
            });
        let Some(task) = task else {
            return false;
        };
        let img = task.world.image();
        let code = img.code();
        let mem_arc = task.world.guest_mem_arc();
        let pre_image = if record_journal && self.journal.armed {
            var_addr(code, &task.exec, task.tls, frame_depth, name).and_then(|addr| {
                let n = width.min(8);
                let mut old = vec![0u8; n];
                mem_arc.as_deref()?.read_bytes(addr, &mut old).ok()?;
                Some((Arc::clone(&task.world), addr, old))
            })
        } else {
            None
        };
        let ok = write_var(
            code,
            &mut task.exec,
            mem_arc.as_deref(),
            task.tls,
            frame_depth,
            name,
            value,
            width,
        );
        if ok {
            if let Some((world, addr, old)) = pre_image {
                self.journal.record_write(self.turn, world, addr, old);
            }
        }
        ok
    }

    fn apply_scheduled_writes_at(&mut self, turn: u64) {
        let due: Vec<ScheduledWrite> = self
            .scheduled_writes
            .iter()
            .filter(|(t, _)| *t == turn)
            .map(|(_, w)| w.clone())
            .collect();
        for w in due {
            match w {
                ScheduledWrite::Window {
                    module,
                    addr,
                    bytes,
                } => {
                    if let Some(world) = self.find_world_by_module(module) {
                        if let Some(mem) = world.guest_mem_arc() {
                            if self.journal.armed && !bytes.is_empty() {
                                let mut old = vec![0u8; bytes.len()];
                                if mem.read_bytes(addr, &mut old).is_ok() && old != bytes {
                                    self.journal
                                        .record_write(turn, Arc::clone(&world), addr, old);
                                }
                            }
                            let _ = mem.write_bytes(addr, &bytes);
                        }
                    }
                }
                ScheduledWrite::Var {
                    module,
                    ctx,
                    frame,
                    name,
                    value,
                    width,
                } => {
                    if let Some((domain, _)) = self.domain_modules.get(module as usize) {
                        let domain = *domain;
                        let _ =
                            self.apply_var_write(domain, ctx, frame, &name, value, width, false);
                    }
                }
            }
        }
    }

    fn find_world_by_module(&self, module: u32) -> Option<Arc<DomainWorld>> {
        self.domain_modules
            .get(module as usize)
            .map(|(_, w)| Arc::clone(w))
    }

    /// Register an external state capture/restore hook (e.g. `StdPowerbox` streams or
    /// `MemFsHandle` state) so checkpoints and undo segments rewind external host state cleanly.
    pub fn add_extra_state_hook<T: Send + Sync + 'static>(
        &mut self,
        capture: impl Fn() -> T + Send + 'static,
        restore: impl Fn(&T) + Send + 'static,
    ) {
        let init: ExtraStateBox = Arc::new(capture());
        self.extra_hooks.push(ExtraStateHook {
            capture: Box::new(move || Arc::new(capture())),
            restore: Box::new(move |any| {
                if let Some(val) = any.downcast_ref::<T>() {
                    restore(val);
                }
            }),
        });
        // Backfill the initial turn-0 checkpoint and undo segment.
        for cp in &mut self.checkpoints {
            if cp.extra_states.len() < self.extra_hooks.len() {
                cp.extra_states.push(Arc::clone(&init));
            }
        }
        for seg in &mut self.journal.segments {
            if seg.extra_states.len() < self.extra_hooks.len() {
                seg.extra_states.push(Arc::clone(&init));
            }
        }
    }

    /// Arm or disarm the incremental undo journal (`#1556`).
    pub fn set_journal_armed(&mut self, on: bool) {
        self.journal.armed = on;
        if on && self.journal.segments.is_empty() {
            self.journal.floor_turn = self.turn;
            self.save_undo_segment();
        }
    }

    /// Replace the incremental undo journal retention policy (`#1558`).
    pub fn set_journal_policy(&mut self, policy: JournalPolicy) {
        self.journal.policy = policy;
    }

    /// `(backward steps served by undo journal, backward steps served by checkpoint replay)`.
    pub fn backward_counts(&self) -> (usize, usize) {
        (self.undo_steps, self.replay_steps)
    }

    /// Returns `true` when `target_turn` can be reached in-place via the undo journal without a
    /// full checkpoint replay.
    pub fn can_undo_to(&self, target_turn: u64) -> bool {
        self.parked.is_empty()
            && self.paused.is_empty()
            && self.journal.can_undo_to(target_turn, self.turn)
    }

    /// Rewind in-place to `target_turn` using the incremental undo journal (`#1556`). Returns
    /// `false` (leaving state untouched) if `target_turn` is outside the journal's retained reach.
    pub fn undo_to(&mut self, target_turn: u64) -> bool {
        if !self.can_undo_to(target_turn) {
            return false;
        }
        let Some(seg_idx) = self
            .journal
            .segments
            .iter()
            .rposition(|s| s.turn <= target_turn)
        else {
            return false;
        };
        let seg_turn = self.journal.segments[seg_idx].turn;
        let seg_tasks = self.journal.segments[seg_idx].tasks.clone();
        let seg_selected = self.journal.segments[seg_idx].selected;
        let seg_rng = self.journal.segments[seg_idx].sched_rng;
        let seg_extra = self.journal.segments[seg_idx].extra_states.clone();

        // Revert every journaled memory write at or after `seg_turn` in reverse order.
        while self
            .journal
            .writes
            .back()
            .is_some_and(|w| w.turn >= seg_turn)
        {
            if let Some(w) = self.journal.writes.pop_back() {
                self.journal.bytes_used = self.journal.bytes_used.saturating_sub(w.old_bytes.len());
                if let Some(mem) = w.world.guest_mem_arc() {
                    let _ = mem.write_bytes(w.addr, &w.old_bytes);
                }
            }
        }
        while self
            .journal
            .segments
            .back()
            .is_some_and(|s| s.turn > seg_turn)
        {
            self.journal.segments.pop_back();
        }

        // Restore register/frame state and external hooks at `seg_turn`.
        self.root_world.domain.clear_terminal_for_rewind();
        self.runnable.clear();
        self.paused.clear();
        self.parked.clear();
        for t in seg_tasks {
            t.world.domain.clear_terminal_for_rewind();
            self.runnable.push_back(t);
        }
        for (hook, snap) in self.extra_hooks.iter().zip(seg_extra.iter()) {
            (hook.restore)(snap.as_ref());
        }
        self.turn = seg_turn;
        self.selected = seg_selected;
        self.sched_rng = seg_rng;
        self.exited = None;
        self.finished_root = None;
        self.last_bp_turn = None;
        self.last_mem_watch_turn = None;
        self.last_fault_addr = None;
        self.emit_rewind(RewindEvent::Restored(seg_turn));

        // Re-step the short segment tail `[seg_turn, target_turn)`, re-recording writes into the
        // journal so consecutive `step_back()` calls continue to hit the undo path.
        self.replaying = true;
        while self.turn < target_turn {
            match self.step_one_turn(false, false) {
                DebugStop::Step => continue,
                _ => break,
            }
        }
        self.apply_scheduled_writes_at(self.turn);
        self.replaying = false;
        self.undo_steps += 1;
        true
    }

    fn emit_sched(&mut self, ev: SchedTraceEvent) {
        if let Some(ref mut trace) = self.sched_trace {
            trace.push(ev);
        }
        if let Some(ref mut sink) = self.sched_sink {
            sink(&ev);
        }
    }

    fn emit_rewind(&mut self, ev: RewindEvent) {
        if let Some(ref mut sink) = self.rewind_sink {
            sink(ev);
        }
    }

    fn capture_extra_states(&self) -> Vec<ExtraStateBox> {
        self.extra_hooks.iter().map(|h| (h.capture)()).collect()
    }

    fn save_undo_segment(&mut self) {
        if !self.journal.armed || !self.parked.is_empty() || !self.paused.is_empty() {
            return;
        }
        if self
            .journal
            .segments
            .back()
            .is_some_and(|s| s.turn == self.turn)
        {
            return;
        }
        let tasks: Vec<DebugTask> = self.runnable.iter().cloned().collect();
        let extra_states = self.capture_extra_states();
        self.journal.segments.push_back(UndoSegment {
            turn: self.turn,
            tasks,
            selected: self.selected,
            sched_rng: self.sched_rng,
            extra_states,
        });
        let anchor_turn = self.turn;
        self.emit_rewind(RewindEvent::Anchor(anchor_turn));
    }

    fn maybe_save_undo_segment(&mut self) {
        let stride = self.journal.policy.segment_stride.max(1);
        if self.journal.armed && self.turn > 0 && self.turn.is_multiple_of(stride) {
            self.save_undo_segment();
        }
    }

    // ---- Stepping & Execution Control ----------------------------------------------------------

    /// Execute a single IR instruction on the next runnable task.
    pub fn step_in(&mut self) -> DebugStop {
        self.step_one_turn(false, true)
    }

    /// Execute a single IR instruction while honoring breakpoints and watchpoints (for budgeted
    /// `run_until_turn` loops).
    pub fn step_checking_traps(&mut self) -> DebugStop {
        self.step_one_turn(true, true)
    }

    /// Execute until control returns to the same or shallower call frame on the selected task (or
    /// hits a breakpoint/watchpoint/idle/exit).
    pub fn step_over(&mut self) -> DebugStop {
        let start_depth = self
            .selected_task()
            .map(|t| t.exec.frame_depth())
            .unwrap_or(0);
        let target = self.selected;
        let prev_rr = self.stepping_round_robin;
        self.stepping_round_robin = !self.single_thread;
        let mut target_stepped = false;
        let res = loop {
            if !target_stepped {
                self.arm_breakpoint_skip();
            }
            match self.step_one_turn(true, true) {
                DebugStop::Step => {
                    if self.last_ran == Some(target) {
                        target_stepped = true;
                        if let Some(t) = self.selected_task() {
                            if (t.world.domain.id, t.ctx) == target
                                && t.exec.frame_depth() <= start_depth
                            {
                                break DebugStop::Step;
                            }
                        } else {
                            break DebugStop::Step;
                        }
                    } else if self.selected_task().is_none() {
                        break DebugStop::Step;
                    }
                }
                other => break other,
            }
        };
        self.stepping_round_robin = prev_rr;
        res
    }

    /// Execute until the selected task returns from its current call frame (depth < start_depth).
    pub fn step_out(&mut self) -> DebugStop {
        let start_depth = self
            .selected_task()
            .map(|t| t.exec.frame_depth())
            .unwrap_or(0);
        if start_depth <= 1 {
            return self.run_until_stop();
        }
        let target = self.selected;
        let prev_rr = self.stepping_round_robin;
        self.stepping_round_robin = !self.single_thread;
        let mut target_stepped = false;
        let res = loop {
            if !target_stepped {
                self.arm_breakpoint_skip();
            }
            match self.step_one_turn(true, true) {
                DebugStop::Step => {
                    if self.last_ran == Some(target) {
                        target_stepped = true;
                        if let Some(t) = self.selected_task() {
                            if (t.world.domain.id, t.ctx) == target
                                && t.exec.frame_depth() < start_depth
                            {
                                break DebugStop::Step;
                            }
                        } else {
                            break DebugStop::Step;
                        }
                    } else if self.selected_task().is_none() {
                        break DebugStop::Step;
                    }
                }
                other => break other,
            }
        };
        self.stepping_round_robin = prev_rr;
        res
    }

    /// Continue running until a breakpoint, watchpoint, idle/paused state, or domain exit.
    pub fn run_until_stop(&mut self) -> DebugStop {
        loop {
            match self.step_one_turn(true, true) {
                DebugStop::Step => continue,
                other => return other,
            }
        }
    }

    /// Run forward until `self.turn() == target_turn` (or an earlier stop condition).
    pub fn run_until_turn(&mut self, target_turn: u64) -> DebugStop {
        while self.turn < target_turn {
            match self.step_one_turn(false, false) {
                DebugStop::Step => continue,
                other => return other,
            }
        }
        DebugStop::Step
    }

    // ---- Time-Travel (`step_back` / `seek`) ----------------------------------------------------

    /// Step backward by one deterministic instruction turn — via the incremental undo journal when
    /// retained, falling back transparently to checkpoint-ladder replay (`#1556`).
    pub fn step_back(&mut self) -> DebugStop {
        if self.turn == 0 {
            return DebugStop::Step;
        }
        let target = self.turn - 1;
        if self.undo_to(target) {
            return DebugStop::Step;
        }
        self.replay_steps += 1;
        self.seek(target)
    }

    /// Seek to an arbitrary deterministic instruction turn (backward via nearest checkpoint +
    /// deterministic `SchedTape`/`CapTape` replay, or forward via normal execution).
    pub fn seek(&mut self, target_turn: u64) -> DebugStop {
        if target_turn == self.turn {
            return DebugStop::Step;
        }
        if target_turn > self.turn {
            let recorded_end = self.sched_tape.turns.len() as u64;
            if self.turn < recorded_end {
                let replay_to = target_turn.min(recorded_end);
                self.replaying = true;
                while self.turn < replay_to {
                    match self.step_one_turn(false, false) {
                        DebugStop::Step => continue,
                        other => {
                            self.replaying = false;
                            return other;
                        }
                    }
                }
                self.replaying = false;
            }
            if self.turn < target_turn {
                return self.run_until_turn(target_turn);
            }
            return DebugStop::Step;
        }
        // Find nearest checkpoint with `cp.turn <= target_turn`.
        let cp_idx = self
            .checkpoints
            .iter()
            .rposition(|cp| cp.turn <= target_turn)
            .unwrap_or(0);
        self.restore_checkpoint(cp_idx);
        let restored_turn = self.turn;
        self.emit_rewind(RewindEvent::Restored(restored_turn));
        self.journal.clear(self.turn);
        self.save_undo_segment();
        self.replaying = true;
        while self.turn < target_turn {
            match self.step_one_turn(false, false) {
                DebugStop::Step => continue,
                other => {
                    self.replaying = false;
                    return other;
                }
            }
        }
        self.apply_scheduled_writes_at(self.turn);
        self.replaying = false;
        DebugStop::Step
    }

    fn save_checkpoint(&mut self) {
        let mut seen_worlds: Vec<Arc<DomainWorld>> = vec![Arc::clone(&self.root_world)];
        let mut record_world = |w: &Arc<DomainWorld>| {
            if !seen_worlds.iter().any(|s| s.domain.id == w.domain.id) {
                seen_worlds.push(Arc::clone(w));
            }
        };
        let runnable: Vec<DebugTask> = self
            .runnable
            .iter()
            .map(|t| {
                record_world(&t.world);
                t.clone()
            })
            .collect();
        let paused: Vec<DebugTask> = self
            .paused
            .iter()
            .map(|t| {
                record_world(&t.world);
                t.clone()
            })
            .collect();
        let parked: Vec<SavedParkedTask> = self
            .parked
            .iter()
            .map(|p| {
                record_world(&p.task.world);
                SavedParkedTask {
                    task: p.task.clone(),
                    key: p.key,
                    deadline: p.deadline,
                    kind: p.kind,
                    blocked: p.blocked,
                    interruptible: p.interruptible,
                }
            })
            .collect();
        let mut domains = Vec::with_capacity(seen_worlds.len());
        for w in seen_worlds {
            let mem = {
                let img = w.image();
                img.bytecode_mem.as_ref().map(|bmem| {
                    if !bmem.is_dirty_tracking_enabled() {
                        bmem.enable_dirty_tracking();
                    }
                    let prev_img = self
                        .checkpoints
                        .last()
                        .and_then(|cp| cp.domains.iter().find(|d| d.world.domain.id == w.domain.id))
                        .and_then(|d| d.mem.as_ref());
                    PageImage::capture_bytecode_mem_tracked(bmem, prev_img)
                })
            };
            let used_mem = w.budgets.used_mem(w.domain.budget);
            let grown_mem_bytes = *w.grown_mem_bytes.lock().unwrap_or_else(|e| e.into_inner());
            let next_carrier = w.next_carrier.load(Ordering::Relaxed);
            let domain_table = w.domain.snapshot_table_for_debug();
            let threads = w.threads.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let fibers = w
                .fibers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|(&ctx, rec)| (ctx, rec.clone_for_bytecode_debug()))
                .collect();
            let powerbox = w.powerbox.lock_read().clone();
            domains.push(DomainCheckpoint {
                world: w,
                mem,
                used_mem,
                grown_mem_bytes,
                next_carrier,
                domain_table,
                threads,
                fibers,
                powerbox,
            });
        }
        let extra_states = self.capture_extra_states();
        self.checkpoints.push(Checkpoint {
            turn: self.turn,
            runnable,
            paused,
            parked,
            domains,
            domain_modules: self.domain_modules.clone(),
            selected: self.selected,
            sched_rng: self.sched_rng,
            extra_states,
        });
        self.evict_checkpoints_over_budget();
        let anchor_turn = self.turn;
        self.emit_rewind(RewindEvent::Anchor(anchor_turn));
    }

    fn evict_checkpoints_over_budget(&mut self) {
        if self.checkpoint_budget == 0 {
            return;
        }
        let here = self.turn;
        while self.checkpoints.len() > 1 && self.checkpoint_held_bytes() > self.checkpoint_budget {
            let victim = (1..self.checkpoints.len())
                .max_by_key(|&i| self.checkpoints[i].turn.abs_diff(here))
                .expect("len > 1");
            self.checkpoints.remove(victim);
        }
    }

    fn restore_checkpoint(&mut self, idx: usize) {
        let cp = &self.checkpoints[idx];
        for d in &cp.domains {
            d.world
                .waits
                .wake_domain(d.world.domain.id, WakeReason::Revoked, false);
            if let Some(ref snap) = d.mem {
                let img = d.world.image();
                if let Some(ref bmem) = img.bytecode_mem {
                    let _ = snap.restore_bytecode_mem(bmem);
                }
            }
            let mut timed_parked = 0usize;
            *d.world.fibers.lock().unwrap_or_else(|e| e.into_inner()) = d
                .fibers
                .iter()
                .map(|(&ctx, rec)| {
                    if rec.parked.as_ref().is_some_and(|p| p.deadline.is_some()) {
                        timed_parked += 1;
                    }
                    let mut cloned = rec.clone_for_bytecode_debug();
                    cloned.mem_charge = Some(crate::driver::FiberMemCharge::from_existing(
                        Arc::clone(&d.world.budgets),
                        d.world.domain.budget,
                    ));
                    (ctx, cloned)
                })
                .collect();
            d.world
                .timed_parked_fibers
                .store(timed_parked, Ordering::Release);
            let cur_used = d.world.budgets.used_mem(d.world.domain.budget);
            if cur_used > d.used_mem {
                d.world
                    .budgets
                    .refund_mem(d.world.domain.budget, cur_used - d.used_mem);
            } else if d.used_mem > cur_used {
                let _ = d
                    .world
                    .budgets
                    .charge_mem(d.world.domain.budget, d.used_mem - cur_used);
            }
            *d.world
                .grown_mem_bytes
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = d.grown_mem_bytes;
            d.world
                .next_carrier
                .store(d.next_carrier, Ordering::Relaxed);
            d.world.ctl.clear_terminal_for_rewind();
            d.world.domain.restore_table_for_debug(&d.domain_table);
            *d.world.threads.lock().unwrap_or_else(|e| e.into_inner()) = d.threads.clone();
            *d.world.powerbox.lock_mut() = d.powerbox.clone();
        }
        let extra = cp.extra_states.clone();
        self.domain_modules = cp.domain_modules.clone();
        self.root_world.ctl.clear_terminal_for_rewind();
        self.runnable.clear();
        self.paused.clear();
        self.parked.clear();
        for t in &cp.runnable {
            t.world.ctl.clear_terminal_for_rewind();
            self.runnable.push_back(t.clone());
        }
        for t in &cp.paused {
            t.world.ctl.clear_terminal_for_rewind();
            self.paused.push(t.clone());
        }
        for sp in &cp.parked {
            sp.task.world.ctl.clear_terminal_for_rewind();
            if let DebugParkKind::ReplayCapWake { wake_turn } = sp.kind {
                self.parked.push(ParkedDebugTask {
                    task: sp.task.clone(),
                    key: sp.key,
                    slot: None,
                    deadline: None,
                    kind: DebugParkKind::ReplayCapWake { wake_turn },
                    blocked: sp.blocked,
                    interruptible: sp.interruptible,
                });
                continue;
            }
            if let DebugParkKind::CapCall {
                replay_park_turn: Some(park_turn),
            } = sp.kind
            {
                if let Some(wake_turn) =
                    self.cap_tape
                        .lookup_park_wake(park_turn, sp.task.world.domain.id, sp.task.ctx)
                {
                    self.parked.push(ParkedDebugTask {
                        task: sp.task.clone(),
                        key: sp.key,
                        slot: None,
                        deadline: None,
                        kind: DebugParkKind::ReplayCapWake { wake_turn },
                        blocked: sp.blocked,
                        interruptible: sp.interruptible,
                    });
                    continue;
                }
            }
            let spec = WaiterSpec {
                domain: sp.task.world.domain.id,
                ctx: sp.task.ctx,
                kind: sp.task.kind,
                interruptible: sp.interruptible,
            };
            let reg = match sp.key {
                WaitKey::Futex { .. } => {
                    sp.task
                        .world
                        .waits
                        .register_futex_checked(sp.key, spec, || true, || false)
                }
                WaitKey::Object(_) => {
                    sp.task
                        .world
                        .waits
                        .register_object_checked(sp.key, spec, || true, || false)
                }
            };
            if let RegisteredPark::Parked { slot, .. } = reg {
                self.parked.push(ParkedDebugTask {
                    task: sp.task.clone(),
                    key: sp.key,
                    slot: Some(slot),
                    deadline: sp.deadline,
                    kind: sp.kind,
                    blocked: sp.blocked,
                    interruptible: sp.interruptible,
                });
            } else {
                self.runnable.push_back(sp.task.clone());
            }
        }
        self.turn = cp.turn;
        self.selected = cp.selected;
        self.sched_rng = cp.sched_rng;
        self.exited = None;
        self.finished_root = None;
        self.last_bp_turn = None;
        self.last_mem_watch_turn = None;
        self.last_fault_addr = None;
        if let Some(ref mut trace) = self.sched_trace {
            trace.clear();
        }
        for (hook, snap) in self.extra_hooks.iter().zip(extra.iter()) {
            (hook.restore)(snap.as_ref());
        }
        self.rebuild_domain_breakpoints();
    }

    // ---- Internal Single-Step Engine -----------------------------------------------------------

    fn drain_queues(&mut self) {
        // 0. Drain newly spawned child/forked/pspawned Bytecode domains from `coop_inbox`.
        let spawns: Vec<_> = {
            let mut inbox = self
                .root_world
                .runtime
                .coop_inbox
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            inbox.drain(..).collect()
        };
        for sp in spawns {
            self.register_domain_module(&sp.world);
            let mut task = DebugTask::new_root(sp.world, sp.exec);
            task.tls = sp.tls;
            self.runnable.push_back(task);
        }

        // 0b. Re-admit any paused tasks whose domain was unpaused (`#2615`) or ended.
        let mut pi = 0;
        while pi < self.paused.len() {
            let dom = &self.paused[pi].world.domain;
            let pf = dom.poll_flags();
            if !dom.is_paused() || pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                let task = self.paused.remove(pi);
                self.runnable.push_back(task);
            } else {
                pi += 1;
            }
        }

        // 0c. Move any newly paused tasks out of `runnable` (`DomainControl::set_paused(true)`, `#2615`).
        let mut ri = 0;
        while ri < self.runnable.len() {
            let dom = &self.runnable[ri].world.domain;
            let pf = dom.poll_flags();
            if dom.is_paused() && !pf.contains(PollFlags::ENDED) && !pf.contains(PollFlags::KILL) {
                let task = self.runnable.remove(ri).unwrap();
                self.paused.push(task);
            } else {
                ri += 1;
            }
        }

        // 1. Poll any parked tasks whose `WaitSlot` is ready, deadline elapsed, or replay cap wake
        // turn reached (`#2558`).
        let mut i = 0;
        while i < self.parked.len() {
            if let DebugParkKind::ReplayCapWake { wake_turn } = self.parked[i].kind {
                if self.turn >= wake_turn {
                    let p = self.parked.remove(i);
                    self.runnable.push_back(p.task);
                } else {
                    i += 1;
                }
                continue;
            }
            #[allow(unused_mut)]
            let mut ready_reason = self.parked[i].slot.as_ref().and_then(|s| s.poll());
            if ready_reason.is_none() {
                if let Some(dl) = self.parked[i].deadline {
                    if self.root_world.runtime.deadline_expired(dl) {
                        let p = &self.parked[i];
                        if self
                            .root_world
                            .waits
                            .cancel(p.key, p.task.ctx, WakeReason::Timeout)
                        {
                            ready_reason = Some(WakeReason::Timeout);
                        } else {
                            ready_reason = p
                                .slot
                                .as_ref()
                                .and_then(|s| s.poll())
                                .or(Some(WakeReason::Timeout));
                        }
                    }
                }
            }
            if let Some(reason) = ready_reason {
                let mut p = self.parked.remove(i);
                if matches!(reason, WakeReason::Timeout) {
                    let turn = self.turn;
                    self.emit_sched(SchedTraceEvent::WakeTimeout {
                        turn,
                        task: p.task.ctx.0 as usize,
                    });
                }
                if matches!(reason, WakeReason::Paused) {
                    if matches!(p.kind, DebugParkKind::Futex) {
                        p.task.exec.rewind_for_reexec();
                    } else if matches!(p.kind, DebugParkKind::CapFutex) {
                        p.task
                            .exec
                            .deliver_results(&[i64::from(temen_kernel::WAIT_OK)]);
                    }
                    self.paused.push(p.task);
                    continue;
                }
                match p.kind {
                    DebugParkKind::Futex => match wake_to_futex_status(reason) {
                        Ok(st) => {
                            p.task.exec.deliver_i32(st);
                            self.runnable.push_back(p.task);
                        }
                        Err(t) => {
                            let exit = p
                                .task
                                .world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(t));
                            p.task.world.finish_domain(exit);
                        }
                    },
                    DebugParkKind::CapFutex => match wake_to_futex_status(reason) {
                        Ok(st) => {
                            p.task.exec.deliver_results(&[i64::from(st)]);
                            self.runnable.push_back(p.task);
                        }
                        Err(t) => {
                            let exit = p
                                .task
                                .world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(t));
                            p.task.world.finish_domain(exit);
                        }
                    },
                    DebugParkKind::Reexec => {
                        p.task.exec.rewind_for_reexec();
                        self.runnable.push_back(p.task);
                    }
                    DebugParkKind::CapCall { replay_park_turn } => {
                        if let Some(park_turn) = replay_park_turn {
                            if !self.replaying && !self.forward_only {
                                self.cap_tape.record_park_wake(
                                    park_turn,
                                    p.task.world.domain.id,
                                    p.task.ctx,
                                    self.turn,
                                );
                            }
                        }
                        // Already rewound before parking so `current_ir_pc()` points at the call
                        // while parked. If `svc.wait(timeout_ns)` timed out, emit a one-shot wake
                        // token so the re-executed `svc.wait` returns `0` instead of re-parking.
                        if matches!(reason, WakeReason::Timeout)
                            && p.key == WaitKey::Object(p.task.world.serve.inbox_waitable())
                        {
                            p.task.world.serve.notify_client_gone(&p.task.world.waits);
                        }
                        self.runnable.push_back(p.task);
                    }
                    DebugParkKind::ReplayCapWake { .. } => unreachable!("handled above"),
                }
            } else {
                i += 1;
            }
        }
    }

    fn pick_next_task(&mut self) -> Option<DebugTask> {
        if self.replaying {
            if let Some((dom_id, ctx_id)) = self.sched_tape.scheduled_at(self.turn) {
                if let Some(pos) = self
                    .runnable
                    .iter()
                    .position(|t| t.world.domain.id == dom_id && t.ctx == ctx_id)
                {
                    return self.runnable.remove(pos);
                }
            }
        }
        // Forced switch at this exact turn takes precedence.
        if let Some(&(_, ctx_id)) = self
            .forced_switches
            .iter()
            .rev()
            .find(|&&(t, _)| t == self.turn)
        {
            if let Some(pos) = self
                .runnable
                .iter()
                .position(|t| u64::from(t.ctx.0) == ctx_id)
            {
                return self.runnable.remove(pos);
            }
        }
        // DAP `singleThread`: advance only the selected task if runnable.
        if self.single_thread {
            if let Some(pos) = self
                .runnable
                .iter()
                .position(|t| (t.world.domain.id, t.ctx) == self.selected)
            {
                return self.runnable.remove(pos);
            }
        }
        // Non-singleThread step shares turns 1-for-1 across runnable tasks so stepping over a
        // spin-wait on another thread's flag always terminates.
        if self.stepping_round_robin && self.runnable.len() > 1 {
            let mut order: Vec<usize> = (0..self.runnable.len()).collect();
            order.sort_by_key(|&i| {
                let t = &self.runnable[i];
                (t.world.domain.id.0, t.ctx.0)
            });
            let idx = order[(self.turn as usize) % order.len()];
            return self.runnable.remove(idx);
        }
        // Explicit per-turn schedule witness replay (`schedule` launch arg).
        if let Some(ref plan) = self.sched_plan {
            if let Some(&target_ctx) = plan.get(self.turn as usize) {
                if let Some(pos) = self
                    .runnable
                    .iter()
                    .position(|t| u64::from(t.ctx.0) == target_ctx)
                {
                    return self.runnable.remove(pos);
                }
            }
        }
        // Seeded deterministic PRNG pick over `runnable`.
        if self.sched_seed.is_some() && self.runnable.len() > 1 {
            // SplitMix64 step for deterministic, cross-platform scheduling variation.
            let mut x = self.sched_rng;
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            self.sched_rng = x;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
            let idx = (x as usize) % self.runnable.len();
            return self.runnable.remove(idx);
        }
        if self.lowest_index_sched && self.runnable.len() > 1 {
            // Deterministic cooperative preemption quantum: lowest-index runnable within the first
            // quantum, then rotates across runnable tasks so spin-waits and deadlocks settle.
            const DEBUG_QUANTUM: u64 = 1 << 16;
            let mut order: Vec<usize> = (0..self.runnable.len()).collect();
            order.sort_by_key(|&i| {
                let t = &self.runnable[i];
                (t.world.domain.id.0, t.ctx.0)
            });
            let idx = order[((self.turn / DEBUG_QUANTUM) as usize) % order.len()];
            return self.runnable.remove(idx);
        }
        self.runnable.pop_front()
    }

    fn step_one_turn(&mut self, check_pre_traps: bool, check_post_watches: bool) -> DebugStop {
        if let Some(ref exit) = self.exited {
            return DebugStop::Exited(exit.clone());
        }

        if !self.replaying {
            // Stepping forward from a rewound turn invalidates any future checkpoints/journal/tape tail.
            if self.checkpoints.last().is_some_and(|c| c.turn > self.turn) {
                let now = self.turn;
                self.checkpoints.retain(|c| c.turn <= now);
            }
            self.journal.truncate_after(self.turn);
            if self.sched_tape.turns.len() > self.turn as usize {
                self.sched_tape.turns.truncate(self.turn as usize);
            }
            self.cap_tape.truncate_from(self.turn);
            while self
                .stoppable_history
                .last()
                .is_some_and(|&(t, ..)| t >= self.turn)
            {
                self.stoppable_history.pop();
            }
        }
        if !self.scheduled_writes.is_empty() {
            self.apply_scheduled_writes_at(self.turn);
        }

        self.drain_queues();

        if let Some(exit) = self.root_world.domain.terminal_exit() {
            self.exited = Some(exit.clone());
            return DebugStop::Exited(exit);
        }

        let Some(mut task) = self.pick_next_task() else {
            // #2615: all live tasks are paused or parked -> report `DebugStop::Idle` so the
            // debugger frontend can inspect or call `set_paused(false)`!
            if !self.paused.is_empty() || !self.parked.is_empty() {
                return DebugStop::Idle;
            }
            let exit = ContextExit::Trapped(Trap::ThreadFault);
            self.exited = Some(exit.clone());
            return DebugStop::Exited(exit);
        };

        self.selected = (task.world.domain.id, task.ctx);
        let cur_turn = self.turn;
        let task_idx = task.ctx.0 as usize;
        let mod_id = self.module_id_for_domain(task.world.domain.id);
        let img = task.world.image();
        let code = img.code();
        let cur_pc = task.exec.current_ir_pc(code);

        // Single-decode memory inspection shared by watchpoints, access_sink, fault_addr, and
        // undo-journal pre-image capture (Invariant 15).
        let mem_ev = inspect_mem_event(code, &task.exec);

        // Pre-instruction breakpoint & memory watchpoint checks.
        if check_pre_traps {
            if let Some(pc) = cur_pc {
                let bp_hit = self.breakpoints.contains(&pc)
                    || self.domain_breakpoints.contains(&(mod_id, pc));
                if bp_hit && self.last_bp_turn != Some(cur_turn) {
                    self.last_bp_turn = Some(cur_turn);
                    drop(img);
                    self.runnable.push_front(task);
                    return DebugStop::Breakpoint(pc);
                }
            }
            if !self.mem_watches.is_empty() && self.last_mem_watch_turn != Some(cur_turn) {
                if let Some(ev) = mem_ev {
                    for acc in ev.to_accesses().into_iter().flatten() {
                        if let Some(w) = self.mem_watches.iter().find(|w| w.matches(acc)) {
                            let id = w.id;
                            self.last_mem_watch_turn = Some(cur_turn);
                            drop(img);
                            self.runnable.push_front(task);
                            return DebugStop::MemWatch { id, access: acc };
                        }
                    }
                }
            }
        }

        if let Some(ev) = mem_ev {
            if let Some(ref mut sink) = self.access_sink {
                sink(cur_turn, task_idx, ev);
            }
            if self.journal.armed {
                let write_range = match ev {
                    MemEvent::Store { addr, width }
                    | MemEvent::AtomicStore { addr, width }
                    | MemEvent::AtomicRmw { addr, width }
                    | MemEvent::AtomicCmpxchg { addr, width } => Some((addr, u64::from(width))),
                    MemEvent::Copy { dst, len, .. } | MemEvent::Fill { dst, len } => {
                        Some((dst, len))
                    }
                    MemEvent::Load { .. } | MemEvent::AtomicLoad { .. } => None,
                };
                if let Some((addr, len)) = write_range {
                    if len > self.journal.policy.byte_budget as u64 {
                        // Write exceeds journal retention budget: advance floor past this turn so
                        // `can_undo_to` falls back to checkpoint replay rather than skipping it.
                        self.journal.clear(cur_turn.saturating_add(1));
                    } else if len > 0 {
                        if let Some(ref bmem) = img.bytecode_mem {
                            let mut old = vec![0u8; len as usize];
                            if bmem.read_bytes(addr, &mut old).is_ok() {
                                self.journal.record_write(
                                    cur_turn,
                                    Arc::clone(&task.world),
                                    addr,
                                    old,
                                );
                            }
                        }
                    }
                }
            }
        }
        let pending_fault_addr = mem_ev.map(|ev| ev.fault_addr());

        self.last_ran = Some((task.world.domain.id, task.ctx));
        if !self.replaying && !self.forward_only {
            self.sched_tape.record(task.world.domain.id, task.ctx);
            if let Some(pc) = cur_pc {
                let sourced = code
                    .debug_info
                    .as_deref()
                    .and_then(|di| source_loc(di, pc))
                    .is_some();
                self.stoppable_history.push((
                    cur_turn,
                    u64::from(task.ctx.0),
                    task.exec.frame_depth(),
                    sourced,
                ));
            }
        }
        self.emit_sched(SchedTraceEvent::Turn {
            turn: cur_turn,
            task: task_idx,
        });

        let depth_before = task.exec.frame_depth();
        let cfg = StepConfig {
            quantum: 1,
            max_call_depth: DEFAULT_MAX_CALL_DEPTH,
        };
        let fn_table = task.world.bytecode_fn_table();
        let step = if let Some(ref bmem) = img.bytecode_mem {
            bmem.with_mem_view(|mem| {
                step_one_with_table(
                    code,
                    fn_table.as_deref(),
                    &mut task.exec,
                    mem,
                    &mut task.fuel,
                    task.world.domain.poll_word(),
                    &mut task.tls,
                    cfg,
                )
            })
        } else {
            step_one_with_table(
                code,
                fn_table.as_deref(),
                &mut task.exec,
                &MemView::NONE,
                &mut task.fuel,
                task.world.domain.poll_word(),
                &mut task.tls,
                cfg,
            )
        };
        drop(img);

        self.turn += 1;

        if matches!(
            step,
            Step::Finished(ContextExit::Trapped(Trap::MemoryFault))
        ) {
            self.last_fault_addr = pending_fault_addr;
        }
        let depth_after = task.exec.frame_depth();
        if depth_after > depth_before {
            if let Some(func) = task.exec.top_func() {
                self.emit_sched(SchedTraceEvent::Call {
                    turn: cur_turn,
                    task: task_idx,
                    module: 0,
                    func,
                });
            }
        } else if depth_after < depth_before && depth_after > 0 {
            self.emit_sched(SchedTraceEvent::Return {
                turn: cur_turn,
                task: task_idx,
            });
        }

        let root_id = self.root_world.domain.id;
        let carrier_id = CarrierId(0);

        match step {
            Step::Yield(YieldReason::Quantum) => {
                // Normal single-instruction advance completed!
                let hit_val = self.poll_value_watches(&task);
                self.runnable.push_back(task);
                self.maybe_checkpoint();
                if check_post_watches {
                    if let Some((id, value)) = hit_val {
                        return DebugStop::ValueWatch { id, value };
                    }
                }
                DebugStop::Step
            }

            Step::Yield(YieldReason::FuelRefill) => {
                if task.world.draw_fuel(&mut task.fuel) {
                    self.runnable.push_front(task);
                    self.maybe_checkpoint();
                    DebugStop::Step
                } else {
                    let exit = ContextExit::Trapped(Trap::OutOfFuel);
                    self.handle_task_finished(task, exit, root_id)
                }
            }

            Step::Yield(YieldReason::Poll(flags)) => {
                match task
                    .world
                    .domain
                    .evaluate_poll(flags, task.exec.upcall_depth())
                {
                    PollAction::Continue => {
                        self.runnable.push_back(task);
                        self.maybe_checkpoint();
                        DebugStop::Step
                    }
                    PollAction::Pause => {
                        self.paused.push(task);
                        DebugStop::Step
                    }
                    PollAction::Freeze => {
                        if task.world.trigger_window_freeze() {
                            self.runnable.push_back(task);
                            DebugStop::Step
                        } else {
                            let exit = ContextExit::Trapped(Trap::OutOfFuel);
                            self.handle_task_finished(task, exit, root_id)
                        }
                    }
                    PollAction::Terminate(trap) => {
                        let exit = task
                            .world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(trap));
                        self.handle_task_finished(task, exit, root_id)
                    }
                    PollAction::Upcall {
                        func_idx,
                        arg,
                        alt_data_sp,
                    } => {
                        let img = task.world.image();
                        match task.exec.inject_upcall(
                            img.code(),
                            func_idx,
                            arg,
                            alt_data_sp,
                            DEFAULT_MAX_CALL_DEPTH,
                        ) {
                            Ok(true) => {
                                drop(img);
                                self.runnable.push_back(task);
                                self.maybe_checkpoint();
                                DebugStop::Step
                            }
                            Ok(false) => {
                                drop(img);
                                task.world
                                    .domain
                                    .hooks()
                                    .upcall_finished(task.world.domain.id);
                                self.runnable.push_back(task);
                                self.maybe_checkpoint();
                                DebugStop::Step
                            }
                            Err(t) => {
                                drop(img);
                                let exit = ContextExit::Trapped(t);
                                self.handle_task_finished(task, exit, root_id)
                            }
                        }
                    }
                }
            }

            Step::UpcallFinished(count) => {
                for _ in 0..count {
                    task.world
                        .domain
                        .hooks()
                        .upcall_finished(task.world.domain.id);
                }
                self.runnable.push_back(task);
                self.maybe_checkpoint();
                DebugStop::Step
            }

            Step::FiberReturn { val } => {
                if let Some(active) = task.fiber_stack.pop() {
                    task.world
                        .fibers
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&active.ctx);
                    task.world.domain.finish_fiber(active.handle);
                    task.ctx = active.resumer_ctx;
                    task.kind = active.resumer_kind;
                    task.exec = active.resumer_exec;
                    task.exec.deliver_fiber_resume(FIBER_RETURNED, val);
                    self.runnable.push_back(task);
                    self.maybe_checkpoint();
                    return DebugStop::Step;
                }
                self.handle_task_finished(task, ContextExit::Returned(vec![val]), root_id)
            }

            Step::Finished(exit) => {
                if let Some(active) = task.fiber_stack.pop() {
                    if exit.is_domain_terminal() {
                        return self.handle_task_finished(task, exit, root_id);
                    }
                    let ret_val = match exit {
                        ContextExit::Returned(ref v) => v.first().copied().unwrap_or(0),
                        _ => 0,
                    };
                    task.world
                        .fibers
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&active.ctx);
                    task.world.domain.finish_fiber(active.handle);
                    task.ctx = active.resumer_ctx;
                    task.kind = active.resumer_kind;
                    task.exec = active.resumer_exec;
                    task.exec.deliver_fiber_resume(FIBER_RETURNED, ret_val);
                    self.runnable.push_back(task);
                    self.maybe_checkpoint();
                    return DebugStop::Step;
                }
                self.handle_task_finished(task, exit, root_id)
            }

            Step::FutexNotify { addr, count } => {
                let key = task.world.futex_key(addr);
                let woken_waiters: Vec<usize> = self
                    .parked
                    .iter()
                    .filter(|p| p.key == key)
                    .take(count as usize)
                    .map(|p| p.task.ctx.0 as usize)
                    .collect();
                let woken = task.world.waits.notify(key, count, WakeReason::Ready);
                for wakee in woken_waiters.into_iter().take(woken as usize) {
                    self.emit_sched(SchedTraceEvent::WakeNotify {
                        turn: cur_turn,
                        waker: task_idx,
                        wakee,
                    });
                }
                task.exec.deliver_i32(woken as i32);
                self.runnable.push_back(task);
                self.maybe_checkpoint();
                DebugStop::Step
            }

            Step::FutexWait {
                addr,
                expected,
                width64,
                timeout_ns,
            } => {
                let key = task.world.futex_key(addr);
                if timeout_ns == 0 {
                    let eq = task.world.check_futex_eq(addr, expected, width64);
                    task.exec
                        .deliver_i32(if eq { WAIT_TIMED_OUT } else { WAIT_NOT_EQUAL });
                    self.runnable.push_back(task);
                    self.maybe_checkpoint();
                    return DebugStop::Step;
                }
                let deadline =
                    (timeout_ns > 0).then(|| task.world.runtime.deadline_after(timeout_ns as u64));

                let spec = WaiterSpec {
                    domain: task.world.domain.id,
                    ctx: task.ctx,
                    kind: task.kind,
                    interruptible: true,
                };
                match task.world.waits.register_futex_checked(
                    key,
                    spec,
                    || task.world.check_futex_eq(addr, expected, width64),
                    || task.world.domain.is_interrupt_pending(),
                ) {
                    RegisteredPark::Immediate(_) => {
                        if task.kind == ContextKind::GuestFiber {
                            let active = task.fiber_stack.pop().expect("GuestFiber has resumer");
                            if active.block {
                                task.fiber_stack.push(active);
                                task.exec.deliver_i32(WAIT_NOT_EQUAL);
                                self.runnable.push_back(task);
                            } else {
                                let slot = temen_kernel::WaitSlot::new();
                                slot.wake(WakeReason::NotEqual);
                                let fiber_exec =
                                    std::mem::replace(&mut task.exec, active.resumer_exec);
                                {
                                    let mut fibers =
                                        task.world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                                    if let Some(rec) = fibers.get_mut(&active.ctx) {
                                        rec.exec = Some(fiber_exec);
                                        task.world.set_fiber_parked(
                                            rec,
                                            FiberParkInfo {
                                                key,
                                                slot,
                                                deadline: None,
                                                ctx: active.ctx,
                                                reexec_on_wake: false,
                                            },
                                        );
                                    }
                                }
                                let _ = task.world.domain.mark_fiber_parked(active.handle, key);
                                let _ = task
                                    .world
                                    .domain
                                    .wake_fiber_by_ctx(active.ctx, WakeReason::NotEqual);
                                task.ctx = active.resumer_ctx;
                                task.kind = active.resumer_kind;
                                task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                                self.runnable.push_back(task);
                            }
                        } else {
                            task.exec.deliver_i32(WAIT_NOT_EQUAL);
                            self.runnable.push_back(task);
                        }
                    }
                    RegisteredPark::Paused => {
                        task.exec.rewind_for_reexec();
                        self.paused.push(task);
                    }
                    RegisteredPark::Interrupted | RegisteredPark::Revoked => {
                        task.exec.rewind_for_reexec();
                        self.runnable.push_back(task);
                    }
                    RegisteredPark::Parked { slot, decision } => {
                        if decision == ParkDecision::YieldFiber {
                            let active = task.fiber_stack.pop().expect("GuestFiber has resumer");
                            let fiber_exec = std::mem::replace(&mut task.exec, active.resumer_exec);
                            {
                                let mut fibers =
                                    task.world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                                if let Some(rec) = fibers.get_mut(&active.ctx) {
                                    rec.exec = Some(fiber_exec);
                                    task.world.set_fiber_parked(
                                        rec,
                                        FiberParkInfo {
                                            key,
                                            slot: Arc::clone(&slot),
                                            deadline,
                                            ctx: active.ctx,
                                            reexec_on_wake: false,
                                        },
                                    );
                                }
                            }
                            let parked = task.world.domain.mark_fiber_parked(active.handle, key);
                            task.ctx = active.resumer_ctx;
                            task.kind = active.resumer_kind;
                            if !parked {
                                task.exec.rewind_for_reexec();
                                self.runnable.push_back(task);
                            } else if active.block {
                                task.exec.rewind_for_reexec();
                                self.parked.push(ParkedDebugTask {
                                    task,
                                    key,
                                    slot: Some(slot),
                                    deadline,
                                    kind: DebugParkKind::Reexec,
                                    blocked: Some(BlockedOn::Futex(addr)),
                                    interruptible: true,
                                });
                            } else {
                                task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                                self.runnable.push_back(task);
                            }
                        } else {
                            self.emit_sched(SchedTraceEvent::ParkWait {
                                turn: cur_turn,
                                task: task_idx,
                                key: addr,
                            });
                            self.parked.push(ParkedDebugTask {
                                task,
                                key,
                                slot: Some(slot),
                                deadline,
                                kind: DebugParkKind::Futex,
                                blocked: Some(BlockedOn::Futex(addr)),
                                interruptible: true,
                            });
                        }
                    }
                }
                self.maybe_checkpoint();
                DebugStop::Step
            }

            Step::FiberNew { func_idx, arg0 } => {
                let img = task.world.image();
                let code = img.code();
                let fn_table = task.world.bytecode_fn_table();
                let (slot_idx, mut fexec) = if let Some(ref tbl) = fn_table {
                    let mask = (tbl.len() - 1) as u32;
                    let slot_idx = func_idx & mask;
                    let fe = tbl.resolve_slot(slot_idx).and_then(|(uc, uid, fidx)| {
                        if uid == 0 && !tbl.is_linked() {
                            ExecState::new_fiber_entry(code, fidx, arg0).ok()
                        } else {
                            ExecState::new_unit_fiber_entry(uc, uid, fidx, arg0).ok()
                        }
                    });
                    (slot_idx, fe)
                } else {
                    let slot_idx = func_idx & code.fn_table_mask;
                    (
                        slot_idx,
                        ExecState::new_fiber_entry(code, slot_idx, arg0).ok(),
                    )
                };
                let Some(mem_charge) = crate::driver::FiberMemCharge::charge(
                    &task.world.budgets,
                    task.world.domain.budget,
                ) else {
                    drop(img);
                    return self.handle_task_finished(
                        task,
                        ContextExit::Trapped(Trap::FiberFault),
                        root_id,
                    );
                };
                let durable_slot = task.world.alloc_and_init_shadow_slot().ok().flatten();
                if let Some(ref mut fe) = fexec {
                    fe.set_durable_shadow_base(task.world.durable_shadow_base(durable_slot));
                }
                let (ctx, handle) = task.world.domain.create_fiber(durable_slot);
                task.world
                    .fibers
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(
                        ctx,
                        FiberRecord {
                            handle,
                            func_idx: slot_idx,
                            arg0,
                            durable_slot,
                            exec: fexec,
                            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                            kfiber: None,
                            started: false,
                            parked: None,
                            mem_charge: Some(mem_charge),
                            consumed: false,
                            pending_resume_arg: None,
                        },
                    );
                drop(img);
                task.exec.deliver_results(&[handle]);
                self.runnable.push_back(task);
                self.maybe_checkpoint();
                DebugStop::Step
            }

            Step::FiberResume { handle, val, block } => {
                task.world.expire_fiber_if_timed_out(handle);
                match task.world.domain.claim_fiber_resume(handle, carrier_id) {
                    FiberResumeClaim::Claimed { ctx, wake } => {
                        let (mut fiber_exec, started, reexec_on_wake) = {
                            let mut fibers =
                                task.world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                            let Some(rec) = fibers.get_mut(&ctx) else {
                                drop(fibers);
                                return self.handle_task_finished(
                                    task,
                                    ContextExit::Trapped(Trap::FiberFault),
                                    root_id,
                                );
                            };
                            let reexec = task
                                .world
                                .take_fiber_parked(rec)
                                .is_some_and(|p| p.reexec_on_wake);
                            let Some(exec) = rec.exec.take() else {
                                drop(fibers);
                                return self.handle_task_finished(
                                    task,
                                    ContextExit::Trapped(Trap::IndirectCallType),
                                    root_id,
                                );
                            };
                            let was_started = rec.started;
                            rec.started = true;
                            (exec, was_started, reexec)
                        };
                        if !started {
                            fiber_exec.set_entry_arg1(val);
                        } else if let Some(reason) = wake {
                            if !reexec_on_wake {
                                if let Ok(st) = wake_to_futex_status(reason) {
                                    fiber_exec.deliver_i32(st);
                                }
                            }
                        } else {
                            fiber_exec.deliver_results(&[val]);
                        }
                        let resumer_exec = std::mem::replace(&mut task.exec, fiber_exec);
                        task.fiber_stack.push(DebugActiveFiber {
                            handle,
                            ctx,
                            resumer_ctx: task.ctx,
                            resumer_kind: task.kind,
                            resumer_exec,
                            block,
                        });
                        task.ctx = ctx;
                        task.kind = ContextKind::GuestFiber;
                        self.runnable.push_back(task);
                    }
                    FiberResumeClaim::StillParked => {
                        if block {
                            if let Some((key, slot, deadline, _)) =
                                task.world.fiber_park_slot(handle)
                            {
                                task.exec.rewind_for_reexec();
                                self.parked.push(ParkedDebugTask {
                                    task,
                                    key,
                                    slot: Some(slot),
                                    deadline,
                                    kind: DebugParkKind::Reexec,
                                    blocked: None,
                                    interruptible: true,
                                });
                                self.maybe_checkpoint();
                                return DebugStop::Step;
                            }
                        }
                        task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                        self.runnable.push_back(task);
                    }
                    FiberResumeClaim::Spent => {
                        task.exec.deliver_fiber_resume(ERRNO_EBADF, 0);
                        self.runnable.push_back(task);
                    }
                    FiberResumeClaim::Fault => {
                        return self.handle_task_finished(
                            task,
                            ContextExit::Trapped(Trap::FiberFault),
                            root_id,
                        );
                    }
                }
                self.maybe_checkpoint();
                DebugStop::Step
            }

            Step::FiberSuspend { val } => {
                let Some(active) = task.fiber_stack.pop() else {
                    return self.handle_task_finished(
                        task,
                        ContextExit::Trapped(Trap::FiberFault),
                        root_id,
                    );
                };
                let fiber_exec = std::mem::replace(&mut task.exec, active.resumer_exec);
                {
                    let mut fibers = task.world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(rec) = fibers.get_mut(&active.ctx) {
                        rec.exec = Some(fiber_exec);
                    }
                }
                task.world.domain.suspend_fiber(active.handle);
                task.ctx = active.resumer_ctx;
                task.kind = active.resumer_kind;
                task.exec.deliver_fiber_resume(FIBER_SUSPENDED, val);
                self.runnable.push_back(task);
                self.maybe_checkpoint();
                DebugStop::Step
            }

            Step::ThreadSpawn {
                unit_id,
                func_idx,
                arg0,
                arg1,
            } => {
                let img = task.world.image();
                let code = img.code();
                let unit_code = if unit_id == 0 {
                    None
                } else {
                    match task.world.bytecode_jit_unit(unit_id) {
                        Some(uc) => Some(uc),
                        None => {
                            drop(img);
                            return self.handle_task_finished(
                                task,
                                ContextExit::Trapped(Trap::ThreadFault),
                                root_id,
                            );
                        }
                    }
                };
                let target_code: &Code = unit_code.as_deref().unwrap_or(code);
                let Some(f) = target_code.funcs.get(func_idx as usize) else {
                    drop(img);
                    return self.handle_task_finished(
                        task,
                        ContextExit::Trapped(Trap::ThreadFault),
                        root_id,
                    );
                };
                if f.type_id != TypeId::fiber_entry() {
                    drop(img);
                    return self.handle_task_finished(
                        task,
                        ContextExit::Trapped(Trap::IndirectCallType),
                        root_id,
                    );
                }
                if !task.world.budgets.charge_tasks(task.world.domain.budget, 1) {
                    drop(img);
                    return self.handle_task_finished(
                        task,
                        ContextExit::Trapped(Trap::ThreadFault),
                        root_id,
                    );
                }
                let durable_slot = task.world.alloc_and_init_shadow_slot().ok().flatten();
                let exec_res = match unit_code {
                    Some(uc) => ExecState::new_unit_entry(uc, unit_id, func_idx, &[arg0, arg1]),
                    None => ExecState::new_entry(code, func_idx, &[arg0, arg1]),
                };
                let mut texec = match exec_res {
                    Ok(e) => e,
                    Err(t) => {
                        drop(img);
                        task.world.budgets.refund_tasks(task.world.domain.budget, 1);
                        return self.handle_task_finished(task, ContextExit::Trapped(t), root_id);
                    }
                };
                texec.set_durable_shadow_base(task.world.durable_shadow_base(durable_slot));
                drop(img);
                let waitable = task.world.alloc_waitable();
                let alloc_res = task
                    .world
                    .threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .alloc(waitable);
                let (handle, slot) = match alloc_res {
                    Ok(pair) => pair,
                    Err(t) => {
                        if let Some(s) = durable_slot {
                            task.world.domain.free_durable_slot(s);
                        }
                        task.world.budgets.refund_tasks(task.world.domain.budget, 1);
                        return self.handle_task_finished(task, ContextExit::Trapped(t), root_id);
                    }
                };
                let tctx = task
                    .world
                    .domain
                    .register_context(ContextKind::Thread, durable_slot);
                task.world
                    .threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .set_ctx(slot, tctx);
                let dense_tls = task.world.next_carrier.fetch_add(1, Ordering::Relaxed) as i64;
                task.exec.deliver_i32(handle);
                let child_task =
                    DebugTask::new_thread(Arc::clone(&task.world), tctx, slot, texec, dense_tls);
                self.emit_sched(SchedTraceEvent::Spawn {
                    turn: cur_turn,
                    parent: task_idx,
                    task: tctx.0 as usize,
                });
                self.runnable.push_back(task);
                self.runnable.push_back(child_task);
                self.maybe_checkpoint();
                DebugStop::Step
            }

            Step::ThreadJoin { handle } => {
                let child_ctx = task
                    .world
                    .threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .ctx_of(handle)
                    .map_or(handle as usize, |c| c.0 as usize);
                match task.world.lookup_thread_join(handle) {
                    crate::driver::ThreadJoinLookup::FinishedThread(exit) => match exit {
                        ContextExit::Returned(v) => {
                            self.emit_sched(SchedTraceEvent::Join {
                                turn: cur_turn,
                                task: task_idx,
                                child: child_ctx,
                            });
                            task.exec
                                .deliver_results(&[0, v.first().copied().unwrap_or(0)]);
                            self.runnable.push_back(task);
                            self.maybe_checkpoint();
                            DebugStop::Step
                        }
                        other => self.handle_task_finished(task, other, root_id),
                    },
                    crate::driver::ThreadJoinLookup::FinishedChild(exit) => {
                        let (status, val) = match exit {
                            ContextExit::Returned(v) => (0i64, v.first().copied().unwrap_or(0)),
                            ContextExit::Trapped(t) => (t.code(), 0),
                            ContextExit::Exited(code) => (Trap::Exit(code).code(), 0),
                        };
                        self.emit_sched(SchedTraceEvent::Join {
                            turn: cur_turn,
                            task: task_idx,
                            child: child_ctx,
                        });
                        task.exec.deliver_results(&[status, val]);
                        self.runnable.push_back(task);
                        self.maybe_checkpoint();
                        DebugStop::Step
                    }
                    crate::driver::ThreadJoinLookup::Spent => {
                        task.exec.deliver_results(&[i64::from(ERRNO_EBADF), 0]);
                        self.runnable.push_back(task);
                        self.maybe_checkpoint();
                        DebugStop::Step
                    }
                    crate::driver::ThreadJoinLookup::Fault => self.handle_task_finished(
                        task,
                        ContextExit::Trapped(Trap::ThreadFault),
                        root_id,
                    ),
                    crate::driver::ThreadJoinLookup::Running(waitable, _opt_child) => {
                        let key = WaitKey::Object(waitable);
                        let spec = WaiterSpec {
                            domain: task.world.domain.id,
                            ctx: task.ctx,
                            kind: task.kind,
                            interruptible: false,
                        };
                        match task.world.waits.register_object_checked(
                            key,
                            spec,
                            || task.world.is_thread_running(handle),
                            || false,
                        ) {
                            RegisteredPark::Parked { slot, .. } => {
                                self.emit_sched(SchedTraceEvent::ParkJoin {
                                    turn: cur_turn,
                                    task: task_idx,
                                    child: child_ctx,
                                });
                                task.exec.rewind_for_reexec();
                                self.parked.push(ParkedDebugTask {
                                    task,
                                    key,
                                    slot: Some(slot),
                                    deadline: None,
                                    kind: DebugParkKind::Reexec,
                                    blocked: Some(BlockedOn::Join(child_ctx as u64)),
                                    interruptible: false,
                                });
                            }
                            RegisteredPark::Paused => {
                                task.exec.rewind_for_reexec();
                                self.paused.push(task);
                            }
                            RegisteredPark::Immediate(_)
                            | RegisteredPark::Interrupted
                            | RegisteredPark::Revoked => {
                                task.exec.rewind_for_reexec();
                                self.runnable.push_back(task);
                            }
                        }
                        self.maybe_checkpoint();
                        DebugStop::Step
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
                let (reexec, inv_journal) =
                    classify_cap_for_replay(&task.world, handle, type_id, op);
                if inv_journal {
                    self.journal.clear(cur_turn.saturating_add(1));
                }
                // In deterministic replay mode, replay recorded `CapTape` scalar results and
                // park-to-wake spans (`#2558`) when the capability does not need to re-execute
                // against rewound host/memory state.
                if self.replaying && !reexec {
                    if let Some(vals) =
                        self.cap_tape
                            .lookup(cur_turn, task.world.domain.id, task.ctx)
                    {
                        task.exec.deliver_results(vals);
                        self.runnable.push_back(task);
                        self.maybe_checkpoint();
                        return DebugStop::Step;
                    }
                    if let Some(wake_turn) =
                        self.cap_tape
                            .lookup_park_wake(cur_turn, task.world.domain.id, task.ctx)
                    {
                        task.exec.rewind_for_reexec();
                        self.parked.push(ParkedDebugTask {
                            task,
                            key: WaitKey::Object(temen_kernel::WaitableId(0)),
                            slot: None,
                            deadline: None,
                            kind: DebugParkKind::ReplayCapWake { wake_turn },
                            blocked: None,
                            interruptible: true,
                        });
                        self.maybe_checkpoint();
                        return DebugStop::Step;
                    }
                }
                let mem_arc = task.world.guest_mem_arc();
                let mut fast_out = [0i64; 8];
                let nres_usize = usize::from(nresults);
                let out_slice = if nres_usize <= fast_out.len() {
                    &mut fast_out[..nres_usize]
                } else {
                    &mut []
                };
                let cap_res = match dispatch_cap_call(
                    &task.world,
                    carrier_id,
                    task.ctx,
                    task.kind,
                    handle,
                    type_id,
                    op,
                    task.exec.cap_args(nargs),
                    nresults,
                    out_slice,
                    &mut task.fuel,
                    &mut task.tls,
                    false,
                    mem_arc.as_deref(),
                ) {
                    DispatchOutcome::Ready => CapResult::ready_slice(
                        &fast_out[..usize::from(nresults).min(fast_out.len())],
                    ),
                    DispatchOutcome::Trap(t) => CapResult::Kernel(CapOutcome::Trap(t)),
                    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                    DispatchOutcome::InvokeJitFast { .. } => {
                        unreachable!("Engine::Bytecode never caches Cranelift trampolines")
                    }
                    DispatchOutcome::Slow(slow) => match *slow {
                        SlowDispatchOutcome::InvokeJitUnit { unit, .. } => {
                            let Some(unit_code) = unit.code.as_bytecode().cloned() else {
                                return self.handle_task_finished(
                                    task,
                                    ContextExit::Trapped(Trap::CapFault),
                                    root_id,
                                );
                            };
                            let args_copy = task.exec.cap_args_copy();
                            if let Err(t) = task.exec.push_invoke_frame(
                                unit_code,
                                unit.unit_id,
                                &args_copy[1..nargs as usize],
                                DEFAULT_MAX_CALL_DEPTH,
                            ) {
                                return self.handle_task_finished(
                                    task,
                                    ContextExit::Trapped(t),
                                    root_id,
                                );
                            }
                            self.runnable.push_back(task);
                            self.maybe_checkpoint();
                            return DebugStop::Step;
                        }
                        SlowDispatchOutcome::CloneCaller {
                            server,
                            twin_domain,
                            reply_orig,
                            reply_twin,
                        } => {
                            let reply = crate::powerbox::execute_clone_caller_bytecode(
                                &task.world,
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
                };
                match cap_res {
                    CapResult::ReplaceImage(plan) => {
                        self.journal.clear(cur_turn.saturating_add(1));
                        match execute_replace_image(&task.world, *plan) {
                            Ok((entry_func, entry_args)) => {
                                let img = task.world.image();
                                match ExecState::new_entry(img.code(), entry_func, &entry_args) {
                                    Ok(mut new_exec) => {
                                        let slot = task.world.domain.shadow_arena().map(|_| 0u32);
                                        new_exec.set_durable_shadow_base(
                                            task.world.durable_shadow_base(slot),
                                        );
                                        drop(img);
                                        task.exec = new_exec;
                                        task.fiber_stack.clear();
                                        task.ctx = ContextId(0);
                                        task.kind = ContextKind::Root;
                                        self.runnable.push_back(task);
                                    }
                                    Err(t) => {
                                        drop(img);
                                        return self.handle_task_finished(
                                            task,
                                            ContextExit::Trapped(t),
                                            root_id,
                                        );
                                    }
                                }
                            }
                            Err(err_code) => {
                                task.exec.deliver_results(&[err_code]);
                                self.runnable.push_back(task);
                            }
                        }
                    }
                    CapResult::CloneDomain(plan) => {
                        self.journal.clear(cur_turn.saturating_add(1));
                        // #2554: live `fork()` through `DomainWorld` — never `Declined`!
                        let pid_or_err =
                            execute_fork_bytecode(&task.world, &task.exec, task.tls, *plan);
                        if !self.replaying && !self.forward_only {
                            self.cap_tape.record(CapTapeRecord {
                                turn: cur_turn,
                                domain: task.world.domain.id,
                                ctx: task.ctx,
                                handle,
                                type_id,
                                op,
                                results: vec![pid_or_err],
                            });
                        }
                        task.exec.deliver_results(&[pid_or_err]);
                        self.runnable.push_back(task);
                    }
                    CapResult::SpawnProcess(plan) => {
                        self.journal.clear(cur_turn.saturating_add(1));
                        let pid_or_err = execute_spawn_process(&task.world, *plan);
                        if !self.replaying && !self.forward_only {
                            self.cap_tape.record(CapTapeRecord {
                                turn: cur_turn,
                                domain: task.world.domain.id,
                                ctx: task.ctx,
                                handle,
                                type_id,
                                op,
                                results: vec![pid_or_err],
                            });
                        }
                        task.exec.deliver_results(&[pid_or_err]);
                        self.runnable.push_back(task);
                    }
                    CapResult::MintSharedRegion { .. }
                    | CapResult::MintHostCap(_)
                    | CapResult::CloseHandleAndReturn { .. } => {
                        unreachable!("powerbox-resolved CapResult escaped dispatch")
                    }
                    CapResult::FusedFutexWait(plan) => {
                        if plan.timeout_ns == 0 {
                            if plan.notify_count > 0 {
                                let _ = task.world.waits.notify(
                                    plan.notify_key,
                                    plan.notify_count,
                                    WakeReason::Ready,
                                );
                            }
                            let eq = task
                                .world
                                .check_fused_wait_eq(&plan.wait_source, plan.expected);
                            let st = i64::from(if eq { WAIT_TIMED_OUT } else { WAIT_NOT_EQUAL });
                            task.exec.deliver_results(&[st]);
                            self.runnable.push_back(task);
                            self.maybe_checkpoint();
                            return DebugStop::Step;
                        }
                        let deadline = (plan.timeout_ns > 0)
                            .then(|| task.world.runtime.deadline_after(plan.timeout_ns as u64));
                        let spec = WaiterSpec {
                            domain: task.world.domain.id,
                            ctx: task.ctx,
                            kind: task.kind,
                            interruptible: true,
                        };
                        let out = task.world.waits.notify_and_register_futex_checked(
                            plan.notify_key,
                            plan.notify_count,
                            WakeReason::Ready,
                            plan.wait_key,
                            spec,
                            || {
                                task.world
                                    .check_fused_wait_eq(&plan.wait_source, plan.expected)
                            },
                            || task.world.domain.is_interrupt_pending(),
                        );
                        match out.park {
                            RegisteredPark::Immediate(_) => {
                                task.exec.deliver_results(&[i64::from(WAIT_NOT_EQUAL)]);
                                self.runnable.push_back(task);
                            }
                            RegisteredPark::Paused => {
                                task.exec
                                    .deliver_results(&[i64::from(temen_kernel::WAIT_OK)]);
                                self.paused.push(task);
                            }
                            RegisteredPark::Revoked => {
                                let exit = task
                                    .world
                                    .domain
                                    .terminal_exit()
                                    .unwrap_or(ContextExit::Trapped(Trap::Killed));
                                let finished_dom = task.world.domain.id;
                                task.world.finish_domain(exit.clone());
                                if finished_dom == root_id && task.kind == ContextKind::Root {
                                    self.exited = Some(exit.clone());
                                    return DebugStop::Exited(exit);
                                }
                            }
                            RegisteredPark::Interrupted => {
                                task.exec
                                    .deliver_results(&[i64::from(temen_kernel::WAIT_OK)]);
                                self.runnable.push_back(task);
                            }
                            RegisteredPark::Parked { slot, .. } => {
                                let key_off = match plan.wait_key {
                                    WaitKey::Futex { offset, .. } => offset,
                                    WaitKey::Object(id) => id.0,
                                };
                                self.parked.push(ParkedDebugTask {
                                    task,
                                    key: plan.wait_key,
                                    slot: Some(slot),
                                    deadline,
                                    kind: DebugParkKind::CapFutex,
                                    blocked: Some(BlockedOn::Futex(key_off)),
                                    interruptible: true,
                                });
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
                        if !self.replaying && !self.forward_only {
                            self.cap_tape.record(CapTapeRecord {
                                turn: cur_turn,
                                domain: task.world.domain.id,
                                ctx: task.ctx,
                                handle,
                                type_id,
                                op,
                                results: slice.to_vec(),
                            });
                        }
                        task.exec.deliver_results(slice);
                        let hit_val = self.poll_value_watches(&task);
                        self.runnable.push_back(task);
                        self.maybe_checkpoint();
                        if check_post_watches {
                            if let Some((id, value)) = hit_val {
                                return DebugStop::ValueWatch { id, value };
                            }
                        }
                    }
                    CapResult::Kernel(CapOutcome::Ready(vals)) => {
                        if !self.replaying && !self.forward_only {
                            self.cap_tape.record(CapTapeRecord {
                                turn: cur_turn,
                                domain: task.world.domain.id,
                                ctx: task.ctx,
                                handle,
                                type_id,
                                op,
                                results: vals.clone(),
                            });
                        }
                        task.exec.deliver_results(&vals);
                        let hit_val = self.poll_value_watches(&task);
                        self.runnable.push_back(task);
                        self.maybe_checkpoint();
                        if check_post_watches {
                            if let Some((id, value)) = hit_val {
                                return DebugStop::ValueWatch { id, value };
                            }
                        }
                        return DebugStop::Step;
                    }
                    CapResult::Kernel(CapOutcome::Trap(t)) => {
                        return self.handle_task_finished(task, ContextExit::Trapped(t), root_id);
                    }
                    CapResult::Kernel(CapOutcome::Park {
                        key,
                        deadline: dl_ns,
                        interruptible,
                    }) => {
                        let spec = WaiterSpec {
                            domain: task.world.domain.id,
                            ctx: task.ctx,
                            kind: task.kind,
                            interruptible,
                        };
                        let deadline = dl_ns.map(|ns| task.world.runtime.deadline_after(ns));
                        match task.world.waits.register_object_checked(
                            key,
                            spec,
                            || task.world.still_waiting(key),
                            || task.world.domain.is_interrupt_pending(),
                        ) {
                            RegisteredPark::Parked { slot, .. } => {
                                let replay_park_turn =
                                    if !reexec && !self.replaying && !self.forward_only {
                                        self.cap_tape.record_park(
                                            cur_turn,
                                            task.world.domain.id,
                                            task.ctx,
                                        );
                                        Some(cur_turn)
                                    } else {
                                        None
                                    };
                                task.exec.rewind_for_reexec();
                                self.parked.push(ParkedDebugTask {
                                    task,
                                    key,
                                    slot: Some(slot),
                                    deadline,
                                    kind: DebugParkKind::CapCall { replay_park_turn },
                                    blocked: None,
                                    interruptible,
                                });
                            }
                            RegisteredPark::Paused => {
                                task.exec.rewind_for_reexec();
                                self.paused.push(task);
                            }
                            RegisteredPark::Immediate(_)
                            | RegisteredPark::Interrupted
                            | RegisteredPark::Revoked => {
                                task.exec.rewind_for_reexec();
                                self.runnable.push_back(task);
                            }
                        }
                    }
                }
                self.maybe_checkpoint();
                DebugStop::Step
            }

            Step::Park {
                key,
                deadline: dl_ns,
                interruptible,
            } => {
                let spec = WaiterSpec {
                    domain: task.world.domain.id,
                    ctx: task.ctx,
                    kind: task.kind,
                    interruptible,
                };
                let deadline = dl_ns.map(|ns| task.world.runtime.deadline_after(ns));
                match task.world.waits.register_object_checked(
                    key,
                    spec,
                    || true,
                    || task.world.domain.is_interrupt_pending(),
                ) {
                    RegisteredPark::Parked { slot, .. } => {
                        self.parked.push(ParkedDebugTask {
                            task,
                            key,
                            slot: Some(slot),
                            deadline,
                            kind: DebugParkKind::Reexec,
                            blocked: None,
                            interruptible,
                        });
                    }
                    RegisteredPark::Paused => self.paused.push(task),
                    RegisteredPark::Immediate(_)
                    | RegisteredPark::Interrupted
                    | RegisteredPark::Revoked => {
                        self.runnable.push_back(task);
                    }
                }
                self.maybe_checkpoint();
                DebugStop::Step
            }

            Step::PageFault { addr } => {
                match crate::powerbox::enqueue_page_fault(&task.world, addr, None) {
                    Err(t) => {
                        task.world.record_fault_addr(addr);
                        return self.handle_task_finished(task, ContextExit::Trapped(t), root_id);
                    }
                    Ok(crate::powerbox::PageFaultEnqueue::Supplied)
                    | Ok(crate::powerbox::PageFaultEnqueue::Retry) => {
                        self.runnable.push_back(task);
                    }
                    Ok(crate::powerbox::PageFaultEnqueue::Parked(key, reply)) => {
                        let waiter_kind = if task.kind == ContextKind::GuestFiber {
                            ContextKind::Thread
                        } else {
                            task.kind
                        };
                        let spec = WaiterSpec {
                            domain: task.world.domain.id,
                            ctx: task.ctx,
                            kind: waiter_kind,
                            interruptible: false,
                        };
                        match task.world.waits.register_object_checked(
                            key,
                            spec,
                            || task.world.domain.poll_flags().is_empty() && reply.is_pending(),
                            || false,
                        ) {
                            RegisteredPark::Parked { slot, .. } => {
                                self.parked.push(ParkedDebugTask {
                                    task,
                                    key,
                                    slot: Some(slot),
                                    deadline: None,
                                    kind: DebugParkKind::Reexec,
                                    blocked: None,
                                    interruptible: false,
                                });
                            }
                            RegisteredPark::Paused => self.paused.push(task),
                            RegisteredPark::Immediate(_)
                            | RegisteredPark::Interrupted
                            | RegisteredPark::Revoked => {
                                if !matches!(reply.take(), Some(temen_kernel::SvcReply::Ok(_))) {
                                    task.world.record_fault_addr(addr);
                                    return self.handle_task_finished(
                                        task,
                                        ContextExit::Trapped(Trap::MemoryFault),
                                        root_id,
                                    );
                                }
                                self.runnable.push_back(task);
                            }
                        }
                    }
                }
                self.maybe_checkpoint();
                DebugStop::Step
            }

            Step::TierUp { func, args, .. } => {
                let img = task.world.image();
                let res = task.exec.decline_tierup(
                    img.code(),
                    func,
                    &args,
                    temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
                );
                drop(img);
                match res {
                    Ok(()) => {
                        self.runnable.push_back(task);
                        DebugStop::Step
                    }
                    Err(t) => self.handle_task_finished(task, ContextExit::Trapped(t), root_id),
                }
            }
        }
    }

    fn poll_value_watches(&mut self, task: &DebugTask) -> Option<(u32, i64)> {
        if self.value_watches.is_empty() {
            return None;
        }
        let img = task.world.image();
        let code = img.code();
        for w in &mut self.value_watches {
            if let Some(new_val) = poll_value_watch(code, &task.exec, w) {
                return Some((w.id, new_val.i64()));
            }
        }
        None
    }

    fn maybe_checkpoint(&mut self) {
        if self.forward_only {
            return;
        }
        self.maybe_save_undo_segment();
        if !self.replaying
            && self.turn > 0
            && self.turn.is_multiple_of(CHECKPOINT_STRIDE)
            && self.checkpoints.last().is_none_or(|c| c.turn < self.turn)
        {
            self.save_checkpoint();
        }
    }

    fn handle_task_finished(
        &mut self,
        mut task: DebugTask,
        exit: ContextExit,
        root_id: DomainId,
    ) -> DebugStop {
        task.world.refund_fuel(&mut task.fuel);
        let exit = task.world.domain.terminal_exit().unwrap_or(exit);
        if let Some(slot) = task.thread_slot {
            let waker = task.ctx.0 as usize;
            let turn = self.turn.saturating_sub(1);
            task.world.finish_thread(task.ctx, slot, exit);
            let woken_joiners: Vec<usize> = self
                .parked
                .iter()
                .filter(|p| {
                    matches!(p.blocked, Some(BlockedOn::Join(_)))
                        && p.slot.as_ref().is_some_and(|s| s.poll().is_some())
                })
                .map(|p| p.task.ctx.0 as usize)
                .collect();
            for wakee in woken_joiners {
                self.emit_sched(SchedTraceEvent::WakeJoin { turn, waker, wakee });
            }
            DebugStop::Step
        } else {
            task.world.finish_domain(exit.clone());
            if task.world.domain.id == root_id {
                self.root_world.runtime.shutdown_all_domains();
                self.exited = Some(exit.clone());
                self.finished_root = Some(task);
                DebugStop::Exited(exit)
            } else {
                DebugStop::Step
            }
        }
    }
}

/// Thin debugger-only [`GuestMem`] view that routes `read_bytes` through
/// [`BytecodeMem::read_bytes_debug`] so `read_var` can inspect variables at low offsets without
/// weakening guest memory confinement (Invariant 13).
struct DebugMemReader<'a>(&'a BytecodeMem);

impl GuestMem for DebugMemReader<'_> {
    fn window_size(&self) -> u64 {
        self.0.window_size()
    }

    fn reserved_size(&self) -> u64 {
        self.0.reserved_size()
    }

    fn page_size(&self) -> u64 {
        self.0.page_size()
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), Trap> {
        self.0.read_bytes_debug(offset, out)
    }

    fn write_bytes(&self, offset: u64, src: &[u8]) -> Result<(), Trap> {
        self.0.write_bytes(offset, src)
    }

    fn protect(&self, offset: u64, len: u64, prot: temen_kernel::PageProt) -> Result<(), Trap> {
        self.0.protect(offset, len, prot)
    }

    fn grow(&self, new_size: u64) -> Result<u64, Trap> {
        self.0.grow(new_size)
    }

    fn page_runs(&self) -> Vec<PageRun> {
        self.0.page_runs()
    }
}

// ---- Shared Debug Inspector Types & Forward-Capture Facade (Invariant 15) ----------------------

/// Module-qualified IR instruction coordinate shared by `temen-dap` and [`DebugInspector`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ModulePc {
    pub module: u32,
    pub func: temen_ir::FuncIdx,
    pub block: usize,
    pub inst: usize,
}

/// Source location resolved from §6 debug info.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceLoc {
    pub file: String,
    pub line: u32,
    pub col: u32,
    pub library: bool,
}

/// Typed guest value surfaced by debugger returns and variable/SSA inspection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DebugValue {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    Ref(u64),
    V128([u8; 16]),
}

impl DebugValue {
    pub fn to_raw_i64(self) -> i64 {
        match self {
            DebugValue::I32(x) => x as i64,
            DebugValue::I64(x) => x,
            DebugValue::F32(x) => x.to_bits() as i64,
            DebugValue::F64(x) => x.to_bits() as i64,
            DebugValue::Ref(x) => x as i64,
            DebugValue::V128(b) => {
                i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            }
        }
    }

    pub fn from_raw_i64(raw: i64, ty: Option<temen_ir::ValType>) -> Self {
        match ty {
            Some(temen_ir::ValType::I32) => DebugValue::I32(raw as i32),
            Some(temen_ir::ValType::F32) => DebugValue::F32(f32::from_bits(raw as u32)),
            Some(temen_ir::ValType::F64) => DebugValue::F64(f64::from_bits(raw as u64)),
            Some(temen_ir::ValType::Ref) => DebugValue::Ref(raw as u64),
            _ => DebugValue::I64(raw),
        }
    }

    pub fn from_reg(r: temen_bytecode::Reg, ty: temen_ir::ValType) -> Self {
        match ty {
            temen_ir::ValType::I32 | temen_ir::ValType::Cap => DebugValue::I32(r.i32()),
            temen_ir::ValType::I64 => DebugValue::I64(r.i64()),
            temen_ir::ValType::F32 => DebugValue::F32(r.f32()),
            temen_ir::ValType::F64 => DebugValue::F64(r.f64()),
            temen_ir::ValType::Ref => DebugValue::Ref(r.u64()),
            temen_ir::ValType::V128 => DebugValue::V128(r.0.to_le_bytes()),
        }
    }
}

/// Variable read result: either a promoted SSA register value or raw window bytes.
#[derive(Clone, Debug, PartialEq)]
pub enum DebugVarValue {
    Value(DebugValue),
    Bytes(Vec<u8>),
}

/// Opaque watchpoint handle returned by [`DebugInspector::set_watchpoint`] and `temen-dap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WatchId(u32);

impl WatchId {
    pub fn from_raw(raw: u32) -> Self {
        WatchId(raw)
    }

    pub fn raw(self) -> u32 {
        self.0
    }
}

/// Why a debug execution paused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Breakpoint,
    Step,
    Pause,
    Watchpoint { addr: u64, write: bool },
    StdinPark,
    CapPark { id: u64 },
}

/// Result of advancing a debug session.
#[derive(Clone, Debug, PartialEq)]
pub enum InspectorStop {
    Break { reason: StopReason, pc: ModulePc },
    Finished(Result<Vec<DebugValue>, Trap>),
    Blocked,
}

/// Convert a bytecode [`temen_bytecode::Reg`] into a typed [`DebugValue`] using §6 debug info
/// (shared by `temen-dap` and [`DebugInspector`]).
pub fn reg_to_debug_value(
    r: temen_bytecode::Reg,
    di: Option<&temen_ir::DebugInfo>,
    func: u32,
    name: &str,
    width: usize,
) -> DebugValue {
    if let Some(di) = di {
        if let Some(v) = di
            .vars
            .iter()
            .find(|v| (v.func == func || v.func == u32::MAX) && v.name == name)
        {
            if let Some(tid) = v.type_id {
                if let Some(temen_ir::TypeDef::Base { encoding, size, .. }) =
                    di.types.get(tid as usize)
                {
                    match (encoding, *size) {
                        (temen_ir::Encoding::Float, 4) => return DebugValue::F32(r.f32()),
                        (temen_ir::Encoding::Float, 8) => return DebugValue::F64(r.f64()),
                        (_, 1..=4) => return DebugValue::I32(r.i32()),
                        (_, 16) => return DebugValue::V128(r.0.to_le_bytes()),
                        _ => return DebugValue::I64(r.i64()),
                    }
                }
            }
            match v.ty.as_str() {
                "float" | "f32" => return DebugValue::F32(r.f32()),
                "double" | "f64" => return DebugValue::F64(r.f64()),
                "v128" => return DebugValue::V128(r.0.to_le_bytes()),
                "i32" | "int" | "unsigned int" | "signed int" => return DebugValue::I32(r.i32()),
                _ => {}
            }
        }
    }
    match width {
        16 => DebugValue::V128(r.0.to_le_bytes()),
        4 => DebugValue::I32(r.i32()),
        _ => DebugValue::I64(r.i64()),
    }
}

/// Forward-only debugger & state-capture inspector over [`RuntimeDebugSession`] (`Engine::Bytecode`),
/// replacing the retired `temen-interp::Inspector` for programmatic breakpoint/watchpoint capture
/// (e.g. Futamura specialization and `temen-run::Instance::debug_attach`).
pub struct DebugInspector {
    sess: RuntimeDebugSession,
    module: temen_ir::Module,
    entry_func: temen_ir::FuncIdx,
    type_cache: std::sync::Mutex<HashMap<u32, Vec<Vec<temen_ir::ValType>>>>,
}

impl DebugInspector {
    /// Attach to `module`'s `func(args)` with a deny-all `RunConfig` and `fuel` limit.
    pub fn attach(
        module: &temen_ir::Module,
        func: temen_ir::FuncIdx,
        args: &[DebugValue],
        fuel: u64,
    ) -> Self {
        let declared_win = module.memory.map_or(0, |mc| 1u64 << mc.size_log2);
        let cfg = RunConfig {
            limits: temen_kernel::Limits {
                fuel,
                mem: temen_kernel::Limits::default().mem.max(declared_win),
                ..temen_kernel::Limits::default()
            },
            reserved_size_log2: Some(temen_ir::default_reserved_log2()),
            ..RunConfig::default()
        };
        Self::attach_with_config(module, func, args, cfg).expect("DebugInspector::attach")
    }

    /// Attach to `module`'s `func(args)` with a caller-supplied [`RunConfig`] (e.g. a powerbox
    /// setup built by `temen-run::Instance::debug_attach`).
    pub fn attach_with_config(
        module: &temen_ir::Module,
        func: temen_ir::FuncIdx,
        args: &[DebugValue],
        mut cfg: RunConfig,
    ) -> Result<Self, String> {
        if cfg.reserved_size_log2.is_none() {
            cfg.reserved_size_log2 = Some(temen_ir::default_reserved_log2());
        }
        let engine = crate::compile_bytecode(module).map_err(|e| format!("{e:?}"))?;
        let raw_args: Vec<i64> = args.iter().copied().map(DebugValue::to_raw_i64).collect();
        let sess = RuntimeDebugSession::new_forward_only(engine, func, &raw_args, cfg)
            .map_err(|t| format!("debug attach trapped: {t:?}"))?;
        Ok(Self {
            sess,
            module: module.clone(),
            entry_func: func,
            type_cache: std::sync::Mutex::new(HashMap::new()),
        })
    }

    pub fn set_breakpoint(&mut self, pc: ModulePc) {
        self.sess.add_breakpoint(IrPc {
            func: pc.func,
            block: pc.block as u32,
            inst: pc.inst as u32,
        });
    }

    pub fn clear_breakpoint(&mut self, pc: ModulePc) -> bool {
        let bpc = IrPc {
            func: pc.func,
            block: pc.block as u32,
            inst: pc.inst as u32,
        };
        let had = self.sess.is_breakpoint(bpc);
        self.sess.remove_breakpoint(bpc);
        had
    }

    pub fn set_watchpoint(&mut self, addr: u64, len: u64, kind: WatchKind) -> WatchId {
        WatchId::from_raw(self.sess.add_mem_watch(addr, len, kind))
    }

    pub fn run_until_stop(&mut self) -> InspectorStop {
        let stop = self.sess.run_until_stop();
        self.map_stop(stop)
    }

    pub fn step(&mut self) -> InspectorStop {
        let stop = self.sess.step_in();
        self.map_stop(stop)
    }

    pub fn step_out(&mut self) -> InspectorStop {
        let stop = self.sess.step_out();
        self.map_stop(stop)
    }

    pub fn clock(&self) -> u64 {
        self.sess.turn()
    }

    pub fn read_ir_value(&self, frame_from_top: usize, value_idx: usize) -> Option<DebugValue> {
        let (func, block, reg) = self.sess.read_ssa_raw(frame_from_top, value_idx)?;
        let ty = {
            let mut cache = self.type_cache.lock().unwrap_or_else(|e| e.into_inner());
            let ftypes = cache.entry(func).or_insert_with(|| {
                let Some(f) = self.module.funcs.get(func as usize) else {
                    return Vec::new();
                };
                temen_verify::func_value_types(
                    f,
                    &self.module.funcs,
                    &self.module.types,
                    self.module.memory.is_some(),
                )
            });
            *ftypes.get(block as usize)?.get(value_idx)?
        };
        Some(DebugValue::from_reg(reg, ty))
    }

    pub fn read_var(
        &self,
        frame_from_top: usize,
        name: &str,
        width: usize,
    ) -> Option<DebugVarValue> {
        match self.sess.read_var(frame_from_top, name, width)? {
            VarValue::Bytes(b) => Some(DebugVarValue::Bytes(b)),
            VarValue::Reg(r) => {
                let m = self.sess.selected_module();
                let di = self.sess.debug_info_for(m);
                let func = self
                    .sess
                    .frames()
                    .get(frame_from_top)
                    .map(|pc| pc.func)
                    .unwrap_or(0);
                Some(DebugVarValue::Value(reg_to_debug_value(
                    r,
                    di.as_deref(),
                    func,
                    name,
                    width,
                )))
            }
        }
    }

    pub fn read_window(&self, addr: u64, len: usize) -> Result<Vec<u8>, Trap> {
        self.sess.read_window(addr, len)
    }

    fn current_pc(&self) -> Option<ModulePc> {
        let pc = self.sess.current_ir_pc()?;
        Some(ModulePc {
            module: self.sess.selected_module(),
            func: pc.func,
            block: pc.block as usize,
            inst: pc.inst as usize,
        })
    }

    fn map_exit(&self, exit: &ContextExit) -> InspectorStop {
        match exit {
            ContextExit::Returned(raws) => {
                let res_tys = self
                    .module
                    .funcs
                    .get(self.entry_func as usize)
                    .map(|f| f.results.as_slice())
                    .unwrap_or(&[]);
                let vals = raws
                    .iter()
                    .enumerate()
                    .map(|(i, &r)| DebugValue::from_raw_i64(r, res_tys.get(i).copied()))
                    .collect();
                InspectorStop::Finished(Ok(vals))
            }
            ContextExit::Exited(code) => InspectorStop::Finished(Err(Trap::Exit(*code))),
            ContextExit::Trapped(t) => InspectorStop::Finished(Err(*t)),
        }
    }

    fn map_stop(&self, stop: DebugStop) -> InspectorStop {
        match stop {
            DebugStop::Step => {
                if let Some(exit) = self.sess.exited() {
                    return self.map_exit(exit);
                }
                match self.current_pc() {
                    Some(pc) => InspectorStop::Break {
                        reason: StopReason::Step,
                        pc,
                    },
                    None => InspectorStop::Blocked,
                }
            }
            DebugStop::Breakpoint(pc) => InspectorStop::Break {
                reason: StopReason::Breakpoint,
                pc: ModulePc {
                    module: self.sess.selected_module(),
                    func: pc.func,
                    block: pc.block as usize,
                    inst: pc.inst as usize,
                },
            },
            DebugStop::MemWatch { access, .. } => match self.current_pc() {
                Some(pc) => InspectorStop::Break {
                    reason: StopReason::Watchpoint {
                        addr: access.addr,
                        write: access.write,
                    },
                    pc,
                },
                None => InspectorStop::Blocked,
            },
            DebugStop::ValueWatch { .. } => match self.current_pc() {
                Some(pc) => InspectorStop::Break {
                    reason: StopReason::Watchpoint {
                        addr: 0,
                        write: true,
                    },
                    pc,
                },
                None => InspectorStop::Blocked,
            },
            DebugStop::Idle => {
                if let Some(exit) = self.sess.exited() {
                    return self.map_exit(exit);
                }
                InspectorStop::Blocked
            }
            DebugStop::Exited(exit) => self.map_exit(&exit),
        }
    }
}
