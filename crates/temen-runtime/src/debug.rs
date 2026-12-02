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

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::Arc;
#[cfg(not(target_family = "wasm"))]
use std::time::{Duration, Instant};

pub use temen_bytecode::debug::{
    bind_line, inspect_mem_access, poll_value_watch, read_var, source_loc, var_addr, IrPc,
    MemAccess, MemWatch, ValueSite, ValueWatch, VarValue, WatchKind,
};
use temen_bytecode::vm::{step_one_with_table, DEFAULT_MAX_CALL_DEPTH};
use temen_bytecode::{Code, ExecState, MemView, StepConfig};
use temen_kernel::wait::RegisteredPark;
use temen_kernel::{
    CapOutcome, CarrierId, ContextExit, ContextId, ContextKind, DomainControl, DomainId,
    FiberResumeClaim, FuelCell, ParkDecision, PollAction, PollFlags, Step, Trap, TypeId, WaitKey,
    WaitSlot, WaiterSpec, WakeReason, YieldReason, ERRNO_EBADF, FIBER_PARKED, FIBER_RETURNED,
    FIBER_SUSPENDED, WAIT_NOT_EQUAL, WAIT_TIMED_OUT,
};

use crate::driver::{wake_to_futex_status, Deadline, DomainWorld, FiberParkInfo, FiberRecord};
use crate::mem::BytecodeMem;
use crate::powerbox::{
    dispatch_cap_call, execute_fork_bytecode, execute_replace_image, execute_spawn_process,
    DispatchOutcome,
};
use crate::{CapResult, Engine, RunConfig, RunMode};

/// Checkpoint interval (in single-step turns) for deterministic time-travel rollback.
pub const CHECKPOINT_STRIDE: u64 = 1024;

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

/// Deterministic tape of host capability return values recorded during live debugging.
#[derive(Clone, Debug, Default)]
pub struct CapTape {
    pub records: Vec<CapTapeRecord>,
}

impl CapTape {
    pub fn record(&mut self, rec: CapTapeRecord) {
        self.records.push(rec);
    }

    pub fn lookup(&self, turn: u64, domain: DomainId, ctx: ContextId) -> Option<&[i64]> {
        self.records
            .iter()
            .find(|r| r.turn == turn && r.domain == domain && r.ctx == ctx)
            .map(|r| r.results.as_slice())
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
    Reexec,
    CapCall,
}

struct ParkedDebugTask {
    task: DebugTask,
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    key: WaitKey,
    slot: Arc<WaitSlot>,
    #[cfg_attr(target_family = "wasm", allow(dead_code))]
    deadline: Option<Deadline>,
    kind: DebugParkKind,
}

struct Checkpoint {
    turn: u64,
    tasks: Vec<DebugTask>,
    mem_snaps: Vec<(Arc<DomainWorld>, Arc<BytecodeMem>)>,
    selected: (DomainId, ContextId),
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
    exited: Option<ContextExit>,
    replaying: bool,
    /// Suppress re-triggering the exact same breakpoint twice at the same turn.
    last_bp_turn: Option<u64>,
    last_mem_watch_turn: Option<u64>,
}

impl RuntimeDebugSession {
    /// Launch a new debug session for an `Engine::Bytecode` module under `cfg` (forced into
    /// `RunMode::Cooperative` for deterministic single-stepping).
    pub fn new(
        engine: Engine,
        entry_func: u32,
        args: &[i64],
        mut cfg: RunConfig,
    ) -> Result<RuntimeDebugSession, Trap> {
        cfg.mode = RunMode::Cooperative;
        let code = match &engine {
            Engine::Bytecode(c) => Arc::clone(c),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(_) => return Err(Trap::CapFault),
        };
        let root_world = DomainWorld::new(engine, cfg)?;
        let root_exec = ExecState::new_entry(&code, entry_func, args)?;
        let root_task = DebugTask::new_root(Arc::clone(&root_world), root_exec);
        let selected = (root_world.domain.id, ContextId(0));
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
            exited: None,
            replaying: false,
            last_bp_turn: None,
            last_mem_watch_turn: None,
        };
        sess.save_checkpoint();
        Ok(sess)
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

    // ---- Breakpoints & Watchpoints -------------------------------------------------------------

    pub fn add_breakpoint(&mut self, pc: IrPc) {
        self.breakpoints.insert(pc);
    }

    pub fn remove_breakpoint(&mut self, pc: IrPc) {
        self.breakpoints.remove(&pc);
    }

    pub fn clear_breakpoints(&mut self) {
        self.breakpoints.clear();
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
        self.value_watches.push(ValueWatch {
            id,
            func,
            site,
            last: None,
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

    /// Resolve a variable's guest window address (if memory-resident) at `frame_depth`.
    pub fn var_addr(&self, frame_depth: usize, name: &str) -> Option<u64> {
        let task = self.selected_task()?;
        let img = task.world.image();
        let code = img.code();
        var_addr(code, &task.exec, task.tls, frame_depth, name)
    }

    pub fn read_window(&self, offset: u64, len: usize) -> Result<Vec<u8>, Trap> {
        let task = self.selected_task().ok_or(Trap::MemoryFault)?;
        let mem = task.world.guest_mem_arc().ok_or(Trap::MemoryFault)?;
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

    // ---- Stepping & Execution Control ----------------------------------------------------------

    /// Execute a single IR instruction on the next runnable task.
    pub fn step_in(&mut self) -> DebugStop {
        self.step_one_turn(false)
    }

    /// Execute until control returns to the same or shallower call frame on the selected task (or
    /// hits a breakpoint/watchpoint/idle/exit).
    pub fn step_over(&mut self) -> DebugStop {
        let start_depth = self
            .selected_task()
            .map(|t| t.exec.frame_depth())
            .unwrap_or(0);
        let target = self.selected;
        loop {
            match self.step_one_turn(true) {
                DebugStop::Step => {
                    if let Some(t) = self.selected_task() {
                        if (t.world.domain.id, t.ctx) == target
                            && t.exec.frame_depth() <= start_depth
                        {
                            return DebugStop::Step;
                        }
                    } else {
                        return DebugStop::Step;
                    }
                }
                other => return other,
            }
        }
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
        loop {
            match self.step_one_turn(true) {
                DebugStop::Step => {
                    if let Some(t) = self.selected_task() {
                        if (t.world.domain.id, t.ctx) == target
                            && t.exec.frame_depth() < start_depth
                        {
                            return DebugStop::Step;
                        }
                    } else {
                        return DebugStop::Step;
                    }
                }
                other => return other,
            }
        }
    }

    /// Continue running until a breakpoint, watchpoint, idle/paused state, or domain exit.
    pub fn run_until_stop(&mut self) -> DebugStop {
        loop {
            match self.step_one_turn(true) {
                DebugStop::Step => continue,
                other => return other,
            }
        }
    }

    /// Run forward until `self.turn() == target_turn` (or an earlier stop condition).
    pub fn run_until_turn(&mut self, target_turn: u64) -> DebugStop {
        while self.turn < target_turn {
            match self.step_one_turn(false) {
                DebugStop::Step => continue,
                other => return other,
            }
        }
        DebugStop::Step
    }

    // ---- Time-Travel (`step_back` / `seek`) ----------------------------------------------------

    /// Step backward by one deterministic instruction turn via checkpoint-ladder replay.
    pub fn step_back(&mut self) -> DebugStop {
        if self.turn == 0 {
            return DebugStop::Step;
        }
        self.seek(self.turn - 1)
    }

    /// Seek to an arbitrary deterministic instruction turn (backward via nearest checkpoint +
    /// deterministic `SchedTape`/`CapTape` replay, or forward via normal execution).
    pub fn seek(&mut self, target_turn: u64) -> DebugStop {
        if target_turn == self.turn {
            return DebugStop::Step;
        }
        if target_turn > self.turn {
            return self.run_until_turn(target_turn);
        }
        // Find nearest checkpoint with `cp.turn <= target_turn`.
        let cp_idx = self
            .checkpoints
            .iter()
            .rposition(|cp| cp.turn <= target_turn)
            .unwrap_or(0);
        self.restore_checkpoint(cp_idx);
        self.replaying = true;
        while self.turn < target_turn {
            match self.step_one_turn(false) {
                DebugStop::Step => continue,
                other => {
                    self.replaying = false;
                    return other;
                }
            }
        }
        self.replaying = false;
        DebugStop::Step
    }

    fn save_checkpoint(&mut self) {
        let mut tasks: Vec<DebugTask> = Vec::new();
        let mut seen_worlds: Vec<Arc<DomainWorld>> = Vec::new();
        for t in self.runnable.iter().chain(self.paused.iter()) {
            tasks.push(t.clone());
            if !seen_worlds.iter().any(|w| w.domain.id == t.world.domain.id) {
                seen_worlds.push(Arc::clone(&t.world));
            }
        }
        for p in &self.parked {
            tasks.push(p.task.clone());
            if !seen_worlds
                .iter()
                .any(|w| w.domain.id == p.task.world.domain.id)
            {
                seen_worlds.push(Arc::clone(&p.task.world));
            }
        }
        let mut mem_snaps = Vec::new();
        for w in seen_worlds {
            let img = w.image();
            if let Some(ref bmem) = img.bytecode_mem {
                mem_snaps.push((w, bmem.clone_snapshot()));
            }
        }
        self.checkpoints.push(Checkpoint {
            turn: self.turn,
            tasks,
            mem_snaps,
            selected: self.selected,
        });
    }

    fn restore_checkpoint(&mut self, idx: usize) {
        let cp = &self.checkpoints[idx];
        for (w, snap) in &cp.mem_snaps {
            let img = w.image();
            if let Some(ref bmem) = img.bytecode_mem {
                bmem.restore_from(snap);
            }
        }
        self.runnable.clear();
        self.paused.clear();
        self.parked.clear();
        for t in &cp.tasks {
            self.runnable.push_back(t.clone());
        }
        self.turn = cp.turn;
        self.selected = cp.selected;
        self.exited = None;
        self.last_bp_turn = None;
        self.last_mem_watch_turn = None;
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
            self.runnable
                .push_back(DebugTask::new_root(sp.world, sp.exec));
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

        // 1. Poll any parked tasks whose `WaitSlot` is ready or deadline elapsed.
        let mut i = 0;
        while i < self.parked.len() {
            #[allow(unused_mut)]
            let mut ready_reason = self.parked[i].slot.poll();
            #[cfg(not(target_family = "wasm"))]
            if ready_reason.is_none() {
                if let Some(dl) = self.parked[i].deadline {
                    if Instant::now() >= dl {
                        let p = &self.parked[i];
                        if self
                            .root_world
                            .waits
                            .cancel(p.key, p.task.ctx, WakeReason::Timeout)
                        {
                            ready_reason = Some(WakeReason::Timeout);
                        } else {
                            ready_reason = p.slot.poll().or(Some(WakeReason::Timeout));
                        }
                    }
                }
            }
            if let Some(reason) = ready_reason {
                let mut p = self.parked.remove(i);
                if matches!(reason, WakeReason::Paused) {
                    if matches!(p.kind, DebugParkKind::Futex | DebugParkKind::CapCall) {
                        p.task.exec.rewind_for_reexec();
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
                    DebugParkKind::Reexec | DebugParkKind::CapCall => {
                        p.task.exec.rewind_for_reexec();
                        self.runnable.push_back(p.task);
                    }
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
        self.runnable.pop_front()
    }

    fn step_one_turn(&mut self, check_traps: bool) -> DebugStop {
        if let Some(ref exit) = self.exited {
            return DebugStop::Exited(exit.clone());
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
        let img = task.world.image();
        let code = img.code();

        // Pre-instruction breakpoint & memory watchpoint checks.
        if check_traps {
            if let Some(pc) = task.exec.current_ir_pc(code) {
                if self.breakpoints.contains(&pc) && self.last_bp_turn != Some(self.turn) {
                    self.last_bp_turn = Some(self.turn);
                    self.runnable.push_front(task);
                    return DebugStop::Breakpoint(pc);
                }
            }
            if !self.mem_watches.is_empty() && self.last_mem_watch_turn != Some(self.turn) {
                for acc in inspect_mem_access(code, &task.exec).into_iter().flatten() {
                    if let Some(w) = self.mem_watches.iter().find(|w| w.matches(acc)) {
                        let id = w.id;
                        self.last_mem_watch_turn = Some(self.turn);
                        self.runnable.push_front(task);
                        return DebugStop::MemWatch { id, access: acc };
                    }
                }
            }
        }

        if !self.replaying {
            self.sched_tape.record(task.world.domain.id, task.ctx);
        }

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

        let cur_turn = self.turn;
        self.turn += 1;

        let root_id = self.root_world.domain.id;
        let carrier_id = CarrierId(0);

        match step {
            Step::Yield(YieldReason::Quantum) => {
                // Normal single-instruction advance completed!
                let hit_val = self.poll_value_watches(&task);
                self.runnable.push_back(task);
                self.maybe_checkpoint();
                if check_traps {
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

            Step::Finished(exit) => {
                if let Some(active) = task.fiber_stack.pop() {
                    if exit.is_domain_terminal() {
                        return self.handle_task_finished(task, exit, root_id);
                    }
                    let ret_val = match exit {
                        ContextExit::Returned(ref v) => v.first().copied().unwrap_or(0),
                        _ => 0,
                    };
                    task.world.domain.finish_fiber(active.handle);
                    task.world
                        .fibers
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&active.ctx);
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
                let woken = task.world.waits.notify(key, count, WakeReason::Ready);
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
                #[cfg(not(target_family = "wasm"))]
                let deadline = (timeout_ns > 0)
                    .then(|| Instant::now() + Duration::from_nanos(timeout_ns as u64));
                #[cfg(target_family = "wasm")]
                let deadline = (timeout_ns > 0).then_some(timeout_ns as u64);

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
                                        rec.parked = Some(FiberParkInfo {
                                            key,
                                            slot,
                                            deadline: None,
                                            ctx: active.ctx,
                                            reexec_on_wake: false,
                                        });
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
                    RegisteredPark::Interrupted => {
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
                                    rec.parked = Some(FiberParkInfo {
                                        key,
                                        slot: Arc::clone(&slot),
                                        deadline,
                                        ctx: active.ctx,
                                        reexec_on_wake: false,
                                    });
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
                                    slot,
                                    deadline,
                                    kind: DebugParkKind::Reexec,
                                });
                            } else {
                                task.exec.deliver_fiber_resume(FIBER_PARKED, 0);
                                self.runnable.push_back(task);
                            }
                        } else {
                            self.parked.push(ParkedDebugTask {
                                task,
                                key,
                                slot,
                                deadline,
                                kind: DebugParkKind::Futex,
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
                        if uid == 0 {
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
                            let reexec = rec.parked.take().is_some_and(|p| p.reexec_on_wake);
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
                                    slot,
                                    deadline,
                                    kind: DebugParkKind::Reexec,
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
                let dense_tls = task.world.next_carrier.fetch_add(1, Ordering::Relaxed) as i64;
                task.exec.deliver_i32(handle);
                let child_task =
                    DebugTask::new_thread(Arc::clone(&task.world), tctx, slot, texec, dense_tls);
                self.runnable.push_back(task);
                self.runnable.push_back(child_task);
                self.maybe_checkpoint();
                DebugStop::Step
            }

            Step::ThreadJoin { handle } => match task.world.lookup_thread_join(handle) {
                crate::driver::ThreadJoinLookup::Finished(exit) => match exit {
                    ContextExit::Returned(v) => {
                        task.exec
                            .deliver_results(&[0, v.first().copied().unwrap_or(0)]);
                        self.runnable.push_back(task);
                        self.maybe_checkpoint();
                        DebugStop::Step
                    }
                    other => self.handle_task_finished(task, other, root_id),
                },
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
                crate::driver::ThreadJoinLookup::Running(waitable) => {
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
                            task.exec.rewind_for_reexec();
                            self.parked.push(ParkedDebugTask {
                                task,
                                key,
                                slot,
                                deadline: None,
                                kind: DebugParkKind::Reexec,
                            });
                        }
                        RegisteredPark::Paused => {
                            task.exec.rewind_for_reexec();
                            self.paused.push(task);
                        }
                        RegisteredPark::Immediate(_) | RegisteredPark::Interrupted => {
                            task.exec.rewind_for_reexec();
                            self.runnable.push_back(task);
                        }
                    }
                    self.maybe_checkpoint();
                    DebugStop::Step
                }
            },

            Step::CallCap {
                handle,
                type_id,
                op,
                args,
                nargs,
                nresults,
            } => {
                // In deterministic replay mode, replay recorded `CapTape` results if present!
                if self.replaying {
                    if let Some(vals) =
                        self.cap_tape
                            .lookup(cur_turn, task.world.domain.id, task.ctx)
                    {
                        task.exec.deliver_results(vals);
                        self.runnable.push_back(task);
                        return DebugStop::Step;
                    }
                }
                let cap_res = match dispatch_cap_call(
                    &task.world,
                    carrier_id,
                    task.ctx,
                    task.kind,
                    handle,
                    type_id,
                    op,
                    &args[..nargs as usize],
                    nresults,
                    &mut task.fuel,
                    &mut task.tls,
                    false,
                ) {
                    DispatchOutcome::InvokeJitUnit(unit) => {
                        let Some(unit_code) = unit.code.as_bytecode().cloned() else {
                            return self.handle_task_finished(
                                task,
                                ContextExit::Trapped(Trap::CapFault),
                                root_id,
                            );
                        };
                        if let Err(t) = task.exec.push_invoke_frame(
                            unit_code,
                            unit.unit_id,
                            &args[1..nargs as usize],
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
                    DispatchOutcome::Result(res) => res,
                };
                match cap_res {
                    CapResult::ReplaceImage(plan) => {
                        match execute_replace_image(&task.world, plan) {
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
                        // #2554: live `fork()` through `DomainWorld` — never `Declined`!
                        let pid_or_err = execute_fork_bytecode(&task.world, &task.exec, plan);
                        if !self.replaying {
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
                        let pid_or_err = execute_spawn_process(&task.world, plan);
                        if !self.replaying {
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
                    CapResult::Kernel(CapOutcome::Ready(vals)) => {
                        if !self.replaying {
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
                        if check_traps {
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
                        #[cfg(not(target_family = "wasm"))]
                        let deadline = dl_ns.map(|ns| Instant::now() + Duration::from_nanos(ns));
                        #[cfg(target_family = "wasm")]
                        let deadline = dl_ns;
                        match task.world.waits.register_object_checked(
                            key,
                            spec,
                            || task.world.still_waiting(key),
                            || task.world.domain.is_interrupt_pending(),
                        ) {
                            RegisteredPark::Parked { slot, .. } => {
                                self.parked.push(ParkedDebugTask {
                                    task,
                                    key,
                                    slot,
                                    deadline,
                                    kind: DebugParkKind::CapCall,
                                });
                            }
                            RegisteredPark::Paused => {
                                task.exec.rewind_for_reexec();
                                self.paused.push(task);
                            }
                            RegisteredPark::Immediate(_) | RegisteredPark::Interrupted => {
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
                #[cfg(not(target_family = "wasm"))]
                let deadline = dl_ns.map(|ns| Instant::now() + Duration::from_nanos(ns));
                #[cfg(target_family = "wasm")]
                let deadline = dl_ns;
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
                            slot,
                            deadline,
                            kind: DebugParkKind::Reexec,
                        });
                    }
                    RegisteredPark::Paused => self.paused.push(task),
                    RegisteredPark::Immediate(_) | RegisteredPark::Interrupted => {
                        self.runnable.push_back(task);
                    }
                }
                self.maybe_checkpoint();
                DebugStop::Step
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
        if let Some(slot) = task.thread_slot {
            task.world.finish_thread(task.ctx, slot, exit);
            DebugStop::Step
        } else {
            task.world.finish_domain(exit.clone());
            if task.world.domain.id == root_id {
                self.root_world.runtime.shutdown_all_domains();
                self.exited = Some(exit.clone());
                DebugStop::Exited(exit)
            } else {
                DebugStop::Step
            }
        }
    }
}
