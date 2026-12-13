//! Stage 1d (`#3197`): `Engine::Cranelift` bridge over the shared [`DomainWorld`].
//!
//! 100% `#![forbid(unsafe_code)]` (all hardware-guard, FFI, and `temen-fiber` stack-switching
//! unsafe lives inside `temen_jit::kernel_engine`). Shares ONE `Domain`, `WaitIndex`, `BudgetTree`,
//! `DomainControl`, `ThreadTable`, `FiberRecord`, and `CapHandler` with `Engine::Bytecode`
//! (Invariant 15).

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use temen_bytecode::vm::{step_with_table as bc_step_with_table, ExecState, StepConfig};
use temen_jit::kernel_engine::{
    park_current_fiber, suspend_current_fiber, BridgeCapOutcome, BridgeErr, CompiledKernelModule,
    KernelBridge, KernelCapturedFrames, KernelFiber, KernelFiberStep, KernelGotHandle,
    KernelMemory, KernelRunOutcome, PollOutcome,
};
use temen_kernel::wait::RegisteredPark;
use temen_kernel::{
    CapOutcome, CarrierId, ContextExit, ContextId, ContextKind, FiberResumeClaim, FuelCell,
    GuestMem, LaneGuard, ParkDecision, PollAction, PollFlags, Step, Trap, TypeId, WaitKey,
    WaitSlot, WaiterSpec, WakeReason, YieldReason, ERRNO_EBADF, FIBER_PARKED, FIBER_RETURNED,
    FIBER_SUSPENDED, WAIT_NOT_EQUAL, WAIT_OK, WAIT_TIMED_OUT,
};
use temen_snapshot::runtime::{ContextFramesKind, ContextFramesSnap};

use crate::driver::{
    wake_to_futex_status, Deadline, DomainWorld, FiberParkInfo, FiberRecord, HeldGate,
    LiveDurableThread, PendingCloneCaller, ThreadJoinLookup,
};
use crate::powerbox::{
    dispatch_cap_call, execute_clone_caller_cranelift, execute_fork_cranelift,
    execute_fork_cranelift_frames, execute_replace_image, execute_spawn_process, DispatchOutcome,
    SlowDispatchOutcome,
};
use crate::{CapResult, Engine};

struct CarrierFrame {
    carrier_id: CarrierId,
    /// Active context stack on this Carrier: `[Root/Thread, Fiber1, ...]`.
    ctx_stack: Vec<(ContextId, ContextKind, Option<u32>)>,
    /// D66 lane ownership for this Carrier OS thread: released across every park and re-acquired
    /// via `LaneGuard::acquire_blocking` before resuming guest code (INVARIANTS #3 D66).
    lane_budget: Option<(Arc<temen_kernel::BudgetTree>, temen_kernel::BudgetId)>,
    lane: Option<LaneGuard>,
}

/// A §12a `ServeHandler` running on its own guard-paged [`KernelFiber`] that parked mid-call
/// (on a futex, live offer, pipe, etc.) and is owned by the serving carrier (`CarrierId`).
pub(crate) struct ParkedServeHandler {
    pub(crate) req: temen_kernel::SvcRequest,
    pub(crate) func_idx: u32,
    pub(crate) handler_ctx: ContextId,
    pub(crate) durable_slot: Option<u32>,
    pub(crate) kfiber: KernelFiber,
    pub(crate) key: WaitKey,
    pub(crate) slot: Arc<WaitSlot>,
    pub(crate) deadline: Option<Deadline>,
    pub(crate) reexec_on_wake: bool,
}

type PendingServePark = (WaitKey, Arc<WaitSlot>, Option<Deadline>, bool);

std::thread_local! {
    static CARRIER: RefCell<Option<CarrierFrame>> = const { RefCell::new(None) };
    /// `const`-initialized `Copy` mirror of `(carrier_id, top_ctx, top_kind)` so
    /// `CraneliftBridge::cap_call` reads the active context in 3 instructions with zero `RefCell`
    /// borrow checks and zero TLS destructor registration (`#2954`).
    static CURRENT_CTX_FAST: Cell<(CarrierId, ContextId, ContextKind)> =
        const { Cell::new((CarrierId(0), ContextId(0), ContextKind::Root)) };
    /// `true` while executing an external held-domain activation with a finite caller-lent fuel
    /// budget: fuel refills must trap `OutOfFuel` rather than drawing from `DomainWorld.budgets`,
    /// and Carrier parks must preserve `fuel.remaining` untouched.
    static EXTERNAL_FUEL_LOAN: Cell<bool> = const { Cell::new(false) };
    /// Held domains whose `HeldGate::busy` is currently owned by an enclosing activation on this
    /// OS thread, along with that activation's shared `owns_busy` flag so nested synchronous
    /// self-calls can release/reacquire the outer gate across parks without double-releasing it.
    static ACTIVE_HELD_DOMAINS: RefCell<Vec<(temen_kernel::DomainId, Arc<AtomicBool>)>> =
        const { RefCell::new(Vec::new()) };
    /// Park metadata handed back by a `ServeHandler` fiber right before calling `park_current_fiber`.
    static PENDING_SERVE_PARK: RefCell<Option<PendingServePark>> =
        const { RefCell::new(None) };
    /// Non-ready `CapResult` (e.g. `Park`/`ReplaceImage`/`CloneDomain`/`SpawnProcess`) returned
    /// by `cap_call_fast` so `cap_call` forwards it to `cap_call_slow` without re-invoking the
    /// underlying host handler (`#3286`).
    static PENDING_FAST_CAP_RESULT: RefCell<Option<CapResult>> = const { RefCell::new(None) };
}

#[cold]
#[inline(never)]
fn stash_pending_fast_cap_result(res: CapResult) {
    PENDING_FAST_CAP_RESULT.with(|c| *c.borrow_mut() = Some(res));
}

#[inline]
fn take_pending_fast_cap_result() -> Option<CapResult> {
    PENDING_FAST_CAP_RESULT.with(|c| c.borrow_mut().take())
}

#[inline]
fn is_external_fuel_loan() -> bool {
    EXTERNAL_FUEL_LOAN.with(Cell::get)
}

#[inline]
pub(crate) fn is_in_held_activation(dom: temen_kernel::DomainId) -> bool {
    ACTIVE_HELD_DOMAINS.with(|v| v.borrow().iter().any(|(d, _)| *d == dom))
}

#[inline]
fn held_activation_owns_busy(dom: temen_kernel::DomainId) -> Option<Arc<AtomicBool>> {
    ACTIVE_HELD_DOMAINS.with(|v| {
        v.borrow()
            .iter()
            .rev()
            .find(|(d, _)| *d == dom)
            .map(|(_, owns)| Arc::clone(owns))
    })
}

struct ActiveHeldDomainGuard;

impl ActiveHeldDomainGuard {
    fn enter(dom: temen_kernel::DomainId, owns_busy: Arc<AtomicBool>) -> Self {
        ACTIVE_HELD_DOMAINS.with(|v| v.borrow_mut().push((dom, owns_busy)));
        Self
    }
}

impl Drop for ActiveHeldDomainGuard {
    fn drop(&mut self) {
        ACTIVE_HELD_DOMAINS.with(|v| {
            let _ = v.borrow_mut().pop();
        });
    }
}

struct ExternalFuelLoanGuard(bool);

impl ExternalFuelLoanGuard {
    fn enter(active: bool) -> Self {
        let prev = EXTERNAL_FUEL_LOAN.with(|c| {
            let old = c.get();
            c.set(active);
            old
        });
        Self(prev)
    }
}

impl Drop for ExternalFuelLoanGuard {
    fn drop(&mut self) {
        EXTERNAL_FUEL_LOAN.with(|c| c.set(self.0));
    }
}

#[inline]
fn current_carrier_id() -> CarrierId {
    CURRENT_CTX_FAST.with(Cell::get).0
}

#[inline]
fn current_ctx_and_kind() -> (ContextId, ContextKind) {
    let (_, ctx, kind) = CURRENT_CTX_FAST.with(Cell::get);
    (ctx, kind)
}

/// Read `(carrier_id, ctx, kind)` from the `const` `Copy` TLS mirror in 3 instructions.
#[inline]
fn current_carrier_ctx_and_kind() -> (CarrierId, ContextId, ContextKind) {
    CURRENT_CTX_FAST.with(Cell::get)
}

fn current_durable_slot() -> Option<u32> {
    CARRIER.with(|c| {
        c.borrow()
            .as_ref()
            .and_then(|f| f.ctx_stack.last().copied())
            .and_then(|(_, _, slot)| slot)
    })
}

fn push_ctx(ctx: ContextId, kind: ContextKind, durable_slot: Option<u32>) {
    CARRIER.with(|c| {
        if let Some(ref mut f) = *c.borrow_mut() {
            f.ctx_stack.push((ctx, kind, durable_slot));
            CURRENT_CTX_FAST.with(|fast| fast.set((f.carrier_id, ctx, kind)));
        }
    });
}

fn push_fiber_ctx(ctx: ContextId, durable_slot: Option<u32>) {
    push_ctx(ctx, ContextKind::GuestFiber, durable_slot);
}

fn pop_fiber_ctx() {
    CARRIER.with(|c| {
        if let Some(ref mut f) = *c.borrow_mut() {
            let _ = f.ctx_stack.pop();
            let (ctx, kind) = f
                .ctx_stack
                .last()
                .map(|&(ctx, kind, _)| (ctx, kind))
                .unwrap_or((ContextId(0), ContextKind::Root));
            CURRENT_CTX_FAST.with(|fast| fast.set((f.carrier_id, ctx, kind)));
        }
    });
}

struct FiberCtxGuard;

impl Drop for FiberCtxGuard {
    fn drop(&mut self) {
        pop_fiber_ctx();
    }
}

struct CarrierGuard;

impl Drop for CarrierGuard {
    fn drop(&mut self) {
        CARRIER.with(|c| {
            *c.borrow_mut() = None;
        });
        CURRENT_CTX_FAST.with(|fast| fast.set((CarrierId(0), ContextId(0), ContextKind::Root)));
    }
}

fn install_carrier(
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    durable_slot: Option<u32>,
    lane_budget: Option<(Arc<temen_kernel::BudgetTree>, temen_kernel::BudgetId)>,
    lane: Option<LaneGuard>,
) -> CarrierGuard {
    CARRIER.with(|c| {
        *c.borrow_mut() = Some(CarrierFrame {
            carrier_id,
            ctx_stack: vec![(ctx, kind, durable_slot)],
            lane_budget,
            lane,
        });
    });
    CURRENT_CTX_FAST.with(|fast| fast.set((carrier_id, ctx, kind)));
    CarrierGuard
}

fn release_carrier_lane() {
    let released = CARRIER.with(|c| c.borrow_mut().as_mut().and_then(|f| f.lane.take()));
    drop(released);
}

fn reacquire_carrier_lane(is_aborted: impl FnMut() -> bool) -> bool {
    let target = CARRIER.with(|c| {
        c.borrow().as_ref().and_then(|f| {
            if f.lane.is_some() {
                None
            } else {
                f.lane_budget.clone()
            }
        })
    });
    let Some((budgets, bid)) = target else {
        return true;
    };
    let Some(guard) = LaneGuard::acquire_blocking(&budgets, bid, is_aborted) else {
        return false;
    };
    CARRIER.with(|c| {
        if let Some(ref mut f) = *c.borrow_mut() {
            f.lane = Some(guard);
        }
    });
    true
}

/// Bridge from `temen_jit::kernel_engine` thunks into the shared [`DomainWorld`].
pub(crate) struct CraneliftBridge {
    world: Arc<DomainWorld>,
    /// Domain whose budget pays for fuel refills (caller domain for animated/pure offers).
    fuel_world: Arc<DomainWorld>,
    /// Present when running inside an `OfferPolicy::Single` animated offer: released across
    /// blocking/fiber parks (`OfferParked`) and re-acquired before resuming provider code.
    single_busy: Option<Arc<AtomicBool>>,
    /// Present when running inside a **held** domain activation (`#2695`): released across
    /// Carrier-level blocking parks so other activations can enter, and re-acquired on wake.
    held_gate: Option<Arc<HeldGate>>,
    /// Tracks whether this activation currently holds `held_gate.busy`.
    owns_held_busy: Arc<AtomicBool>,
    /// Cached `(image_epoch, kernel_mem)` snapshotted at construction so `cap_call` passes
    /// `Option<&dyn GuestMem>` with zero `image.read()` and zero `Arc::clone`/`drop` (`#2954`).
    cached_image_epoch: u64,
    cached_kmem: Option<Arc<KernelMemory>>,
    /// Cached immutable domain powerbox id, domain id, and `caps.supports_call_fast()` (`#3286`).
    pb_id: u64,
    domain_id: temen_kernel::DomainId,
    caps_has_fast: bool,
}

struct DeferredHandoffFlushGuard<'a>(&'a temen_kernel::WaitIndex);

impl Drop for DeferredHandoffFlushGuard<'_> {
    fn drop(&mut self) {
        crate::powerbox::flush_carrier_deferred_handoffs(self.0);
    }
}

impl CraneliftBridge {
    pub(crate) fn new(world: Arc<DomainWorld>) -> CraneliftBridge {
        let fuel_world = Arc::clone(&world);
        Self::new_with(
            world,
            fuel_world,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
        )
    }

    fn new_with(
        world: Arc<DomainWorld>,
        fuel_world: Arc<DomainWorld>,
        single_busy: Option<Arc<AtomicBool>>,
        held_gate: Option<Arc<HeldGate>>,
        owns_held_busy: Arc<AtomicBool>,
    ) -> CraneliftBridge {
        let (cached_image_epoch, cached_kmem) = world.kernel_mem_with_epoch();
        let pb_id = world.powerbox.id();
        let domain_id = world.domain.id;
        let caps_has_fast = world.caps.supports_call_fast();
        CraneliftBridge {
            world,
            fuel_world,
            single_busy,
            held_gate,
            owns_held_busy,
            cached_image_epoch,
            cached_kmem,
            pb_id,
            domain_id,
            caps_has_fast,
        }
    }

    #[inline]
    fn compiled(&self) -> Arc<CompiledKernelModule> {
        let img = self.world.image();
        match img.engine {
            Engine::Cranelift(ref c) => Arc::clone(c),
            Engine::Bytecode(_) => unreachable!("CraneliftBridge on Engine::Bytecode"),
        }
    }

    #[inline]
    fn kernel_mem(&self) -> Arc<KernelMemory> {
        let img = self.world.image();
        Arc::clone(
            img.kernel_mem
                .as_ref()
                .expect("Engine::Cranelift always initializes KernelMemory"),
        )
    }

    fn terminal_trap(&self, fallback: Trap) -> Trap {
        match self.world.domain.terminal_exit() {
            Some(ContextExit::Trapped(t)) => t,
            _ => fallback,
        }
    }

    fn terminal_fallback(&self) -> Trap {
        let fallback = if self.world.domain.poll_flags().contains(PollFlags::KILL) {
            Trap::Killed
        } else {
            Trap::OutOfFuel
        };
        self.terminal_trap(fallback)
    }

    #[inline]
    fn caller_ended(&self) -> bool {
        self.fuel_world.domain.id != self.world.domain.id
            && self.fuel_world.domain.terminal_exit().is_some()
    }

    fn release_single_for_park(&self) {
        if let Some(ref busy) = self.single_busy {
            busy.store(false, Ordering::Release);
        }
    }

    fn reacquire_single_after_park(&self) {
        if let Some(ref busy) = self.single_busy {
            while busy
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                std::thread::yield_now();
            }
        }
    }

    fn release_carrier_gate_for_park(&self) {
        if let Some(ref gate) = self.held_gate {
            if self.owns_held_busy.swap(false, Ordering::AcqRel) {
                gate.release_busy();
            }
        } else {
            self.release_single_for_park();
        }
        release_carrier_lane();
    }

    fn reacquire_carrier_gate_after_park(&self) -> bool {
        if !reacquire_carrier_lane(|| {
            self.world.domain.terminal_exit().is_some() || self.caller_ended()
        }) {
            return false;
        }
        if let Some(ref gate) = self.held_gate {
            let caller = (self.fuel_world.domain.id != self.world.domain.id)
                .then_some(self.fuel_world.as_ref());
            if gate.acquire_busy(&self.world, caller) {
                self.owns_held_busy.store(true, Ordering::Release);
                true
            } else {
                false
            }
        } else {
            self.reacquire_single_after_park();
            true
        }
    }

    /// Park the Carrier on `Domain::pause_cv` (zero busy-spin) while `PollFlags::PAUSED` is set,
    /// refunding Carrier fuel while stopped and redrawing on resume.
    fn wait_pause_gate(&self, fuel: &mut FuelCell) -> Result<(), Trap> {
        if crate::durable::is_window_unwinding(&self.world) || self.world.is_frame_freezing() {
            return Ok(());
        }
        if !is_external_fuel_loan() {
            self.fuel_world.refund_fuel(fuel);
        }
        self.release_carrier_gate_for_park();
        let wait_res = self.world.wait_while_paused_with_deadlock_check();
        if !self.reacquire_carrier_gate_after_park() {
            return Err(if self.caller_ended() {
                Trap::Killed
            } else {
                self.terminal_fallback()
            });
        }
        let resumed = wait_res?;
        if !resumed {
            return Err(self.terminal_fallback());
        }
        if self.world.domain.poll_flags().contains(PollFlags::FREEZE)
            && !self.world.trigger_window_freeze()
        {
            let _ = self.world.trigger_frame_freeze();
        }
        // Redraw fuel opportunistically on resume; if exhausted (`fuel.remaining == 0`), the next
        // IR-anchored safepoint triggers `on_fuel_refill` -> `Trap::OutOfFuel` (Invariant #9).
        if !is_external_fuel_loan() {
            let _ = self.fuel_world.draw_fuel(fuel);
        }
        Ok(())
    }

    /// Resolve an interrupted `cap_call` park (`WakeReason::Interrupted` or
    /// `RegisteredPark::Interrupted`): evaluate `PollAction::Upcall` + `should_restart_park`.
    /// Returns `Ok(Some(outcome))` if the call should return `Interrupted` to `krt_cap_call`,
    /// or `Ok(None)` if the call should re-check its condition (e.g. resumed after pause or
    /// spurious/ignored signal).
    fn resolve_cap_interrupt(
        &self,
        upcall_depth: u32,
        fuel: &mut FuelCell,
    ) -> Result<Option<BridgeCapOutcome>, Trap> {
        let flags = self.world.domain.poll_flags();
        if flags.contains(PollFlags::ENDED) || flags.contains(PollFlags::KILL) {
            return Err(self.terminal_fallback());
        }
        match self
            .world
            .domain
            .evaluate_poll(flags, upcall_depth as usize)
        {
            PollAction::Continue => {
                if self
                    .world
                    .domain
                    .hooks()
                    .should_restart_park(self.world.domain.id)
                {
                    Ok(None)
                } else {
                    Ok(Some(BridgeCapOutcome::Interrupted {
                        upcall: None,
                        restart: false,
                    }))
                }
            }
            PollAction::Terminate(t) => Err(self.terminal_trap(t)),
            PollAction::Freeze => {
                if self.world.trigger_window_freeze() {
                    self.world.mark_reissue(current_durable_slot());
                    Ok(Some(BridgeCapOutcome::Ready))
                } else if self.world.trigger_frame_freeze() {
                    Ok(Some(BridgeCapOutcome::Freeze {
                        completed_results: None,
                    }))
                } else {
                    Err(self.terminal_trap(Trap::OutOfFuel))
                }
            }
            PollAction::Pause => {
                self.wait_pause_gate(fuel)?;
                Ok(None)
            }
            PollAction::Upcall {
                func_idx,
                arg,
                alt_data_sp,
            } => {
                let restart = self
                    .world
                    .domain
                    .hooks()
                    .should_restart_park(self.world.domain.id);
                Ok(Some(BridgeCapOutcome::Interrupted {
                    upcall: Some((func_idx, arg, alt_data_sp)),
                    restart,
                }))
            }
        }
    }

    /// Block the calling Carrier OS thread on `slot` until woken or `deadline` elapses.
    ///
    /// Keeps the Carrier's `fuel_draw` chunk intact across the park (matching `temen-interp`
    /// and avoiding a timing race between a spawner parking in `thread.join` and its child's
    /// refill); unburned fuel is refunded when the Carrier exits or stops at a pause gate.
    fn block_carrier_on_slot(
        &self,
        key: WaitKey,
        ctx: ContextId,
        slot: &Arc<WaitSlot>,
        deadline: Option<Deadline>,
        fuel: &mut FuelCell,
    ) -> Result<WakeReason, Trap> {
        if !is_external_fuel_loan() {
            self.fuel_world.refund_fuel(fuel);
        }
        self.release_carrier_gate_for_park();
        self.world.launch_deferred_freeze_threads();
        let reason = match deadline {
            Some(dl) => {
                let rem = self.world.runtime.deadline_remaining(dl);
                match self.world.runtime.wait_slot_timeout(slot, rem) {
                    Some(r) => r,
                    None => {
                        if self.world.waits.cancel(key, ctx, WakeReason::Timeout) {
                            WakeReason::Timeout
                        } else {
                            slot.poll().unwrap_or(WakeReason::Timeout)
                        }
                    }
                }
            }
            None => self.world.wait_slot_untimed(slot)?,
        };
        if !self.reacquire_carrier_gate_after_park() {
            return Err(if self.caller_ended() {
                Trap::Killed
            } else {
                self.terminal_fallback()
            });
        }
        if !is_external_fuel_loan() {
            let _ = self.fuel_world.draw_fuel(fuel);
        }
        Ok(reason)
    }
}

impl KernelBridge for CraneliftBridge {
    fn record_trap_backtrace(&self, frames: Vec<temen_jit::JitFrameLoc>) {
        let converted = frames
            .into_iter()
            .map(|f| crate::driver::TrapFrameLoc {
                func: f.func,
                func_name: f.func_name,
                file: f.file,
                line: f.line,
                col: f.col,
            })
            .collect();
        self.world.record_trap_backtrace(converted);
    }

    fn on_poll(
        &self,
        flags: u64,
        upcall_depth: u32,
        fuel: &mut FuelCell,
    ) -> Result<PollOutcome, Trap> {
        let mut pf = PollFlags(flags);
        loop {
            match self.world.domain.evaluate_poll(pf, upcall_depth as usize) {
                PollAction::Continue => return Ok(PollOutcome::Continue),
                PollAction::Terminate(t) => return Err(self.terminal_trap(t)),
                PollAction::Freeze => {
                    if self.world.trigger_window_freeze() {
                        return Ok(PollOutcome::Continue);
                    }
                    if self.world.trigger_frame_freeze() {
                        return Ok(PollOutcome::Freeze);
                    }
                    return Err(self.terminal_trap(Trap::OutOfFuel));
                }
                PollAction::Upcall {
                    func_idx,
                    arg,
                    alt_data_sp,
                } => {
                    return Ok(PollOutcome::Upcall {
                        func_idx,
                        arg,
                        alt_data_sp,
                    })
                }
                PollAction::Pause => {
                    if crate::durable::is_window_unwinding(&self.world) {
                        return Ok(PollOutcome::Continue);
                    }
                    if self.world.is_frame_freezing() {
                        return Ok(PollOutcome::Freeze);
                    }
                    self.wait_pause_gate(fuel)?;
                    if self.world.is_frame_freezing() {
                        return Ok(PollOutcome::Freeze);
                    }
                    pf = self.world.domain.poll_flags();
                    if pf.is_empty() {
                        return Ok(PollOutcome::Continue);
                    }
                }
            }
        }
    }

    fn on_upcall_finished(&self) {
        self.world
            .domain
            .hooks()
            .upcall_finished(self.world.domain.id);
    }

    fn on_fuel_refill(&self, fuel: &mut FuelCell) -> Result<(), Trap> {
        if is_external_fuel_loan() {
            return Err(Trap::OutOfFuel);
        }
        if !self.fuel_world.metered {
            fuel.remaining = u64::MAX;
            return Ok(());
        }
        if !self.fuel_world.draw_fuel(fuel) {
            self.fuel_world
                .ctl
                .end(ContextExit::Trapped(Trap::OutOfFuel));
            return Err(Trap::OutOfFuel);
        }
        // Charge the 1 safepoint unit that hit `remaining == 0`.
        fuel.remaining = fuel.remaining.saturating_sub(1);
        Ok(())
    }

    fn futex_wait(
        &self,
        addr: u64,
        expected: i64,
        width64: bool,
        timeout_ns: i64,
        fuel: &mut FuelCell,
    ) -> Result<i32, BridgeErr> {
        if crate::durable::is_window_unwinding(&self.world) {
            return Ok(temen_ir::durable_abi::WAIT_FROZEN);
        }
        if self.world.is_frame_freezing() {
            return Err(BridgeErr::Freeze);
        }
        // Validate alignment, NULL guard, and window bounds via hardware-backed `KernelMemory`.
        if self.kernel_mem().atomic_load(addr, width64).is_none() {
            return Err(Trap::MemoryFault.into());
        }
        if timeout_ns == 0 {
            let eq = self.world.check_futex_eq(addr, expected, width64);
            return Ok(if eq { WAIT_TIMED_OUT } else { WAIT_NOT_EQUAL });
        }
        let deadline =
            (timeout_ns > 0).then(|| self.world.runtime.deadline_after(timeout_ns as u64));
        let key = self.world.futex_key(addr);
        let (ctx, kind) = current_ctx_and_kind();
        let owner_world = if kind == ContextKind::GuestFiber {
            &self.fuel_world
        } else {
            &self.world
        };
        let spec = WaiterSpec {
            domain: owner_world.domain.id,
            ctx,
            kind,
            interruptible: true,
        };
        loop {
            self.world.maybe_activate_pending_freeze();
            if crate::durable::is_window_unwinding(&self.world) {
                return Ok(temen_ir::durable_abi::WAIT_FROZEN);
            }
            if self.world.is_frame_freezing() {
                return Err(BridgeErr::Freeze);
            }
            if self.caller_ended() {
                return Err(Trap::Killed.into());
            }
            crate::powerbox::flush_carrier_deferred_handoffs(&self.world.waits);
            match self.world.waits.register_futex_checked(
                key,
                spec,
                || {
                    !self.caller_ended()
                        && !crate::durable::is_window_unwinding(&self.world)
                        && !self.world.is_frame_freezing()
                        && !self.world.domain.poll_flags().contains(PollFlags::FREEZE)
                        && self.world.check_futex_eq(addr, expected, width64)
                },
                || owner_world.domain.is_interrupt_pending(),
            ) {
                RegisteredPark::Immediate(_) => {
                    let pf = self.world.domain.poll_flags();
                    if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                        return Err(self.terminal_fallback().into());
                    }
                    self.world.maybe_activate_pending_freeze();
                    if crate::durable::is_window_unwinding(&self.world) {
                        return Ok(temen_ir::durable_abi::WAIT_FROZEN);
                    }
                    if self.world.is_frame_freezing()
                        || (pf.contains(PollFlags::FREEZE) && self.world.trigger_frame_freeze())
                    {
                        return Err(BridgeErr::Freeze);
                    }
                    if pf.contains(PollFlags::PAUSED) {
                        self.wait_pause_gate(fuel)?;
                        continue;
                    }
                    if kind == ContextKind::GuestFiber {
                        // Stage a pre-woken `WakeReason::NotEqual` park so non-blocking
                        // `cont.resume` observes one transient `FIBER_PARKED` before the next
                        // resume delivers `WAIT_NOT_EQUAL` (matching the tree-walk oracle), while
                        // `cont.resume.block` immediately re-claims and delivers `WAIT_NOT_EQUAL`.
                        let slot = temen_kernel::WaitSlot::new();
                        slot.wake(WakeReason::NotEqual);
                        {
                            let mut fibers =
                                owner_world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(rec) = fibers.get_mut(&ctx) {
                                owner_world.set_fiber_parked(
                                    rec,
                                    FiberParkInfo {
                                        key,
                                        slot,
                                        deadline: None,
                                        ctx,
                                        reexec_on_wake: false,
                                    },
                                );
                            }
                        }
                        self.release_single_for_park();
                        let wake_val = park_current_fiber()
                            .ok_or_else(|| BridgeErr::from(Trap::FiberFault))?;
                        self.reacquire_single_after_park();
                        if self.world.is_frame_freezing() {
                            return Err(BridgeErr::Freeze);
                        }
                        let pf = self.world.domain.poll_flags();
                        if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                            return Err(self.terminal_fallback().into());
                        }
                        return Ok(wake_val as i32);
                    }
                    return Ok(WAIT_NOT_EQUAL);
                }
                RegisteredPark::Paused => {
                    self.wait_pause_gate(fuel)?;
                    continue;
                }
                RegisteredPark::Revoked => {
                    return Err(self.terminal_fallback().into());
                }
                RegisteredPark::Interrupted => {
                    return Ok(WAIT_OK);
                }
                RegisteredPark::Parked { slot, decision } => {
                    if matches!(kind, ContextKind::ServeHandler(_)) {
                        PENDING_SERVE_PARK.with(|c| {
                            *c.borrow_mut() = Some((key, slot, deadline, false));
                        });
                        self.release_single_for_park();
                        let wake_val = park_current_fiber()
                            .ok_or_else(|| BridgeErr::from(Trap::FiberFault))?;
                        self.reacquire_single_after_park();
                        if self.world.is_frame_freezing() {
                            return Err(BridgeErr::Freeze);
                        }
                        let pf = self.world.domain.poll_flags();
                        if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                            return Err(self.terminal_fallback().into());
                        }
                        if wake_val == i64::MIN {
                            self.wait_pause_gate(fuel)?;
                            continue;
                        }
                        return Ok(wake_val as i32);
                    } else if decision == ParkDecision::YieldFiber {
                        // Record park metadata on the fiber's owning domain (`fuel_world`) BEFORE
                        // yielding; `fiber_resume` stores the suspended `KernelFiber` back FIRST and
                        // calls `mark_fiber_parked` SECOND.
                        {
                            let mut fibers =
                                owner_world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(rec) = fibers.get_mut(&ctx) {
                                owner_world.set_fiber_parked(
                                    rec,
                                    FiberParkInfo {
                                        key,
                                        slot,
                                        deadline,
                                        ctx,
                                        reexec_on_wake: false,
                                    },
                                );
                            }
                        }
                        self.release_single_for_park();
                        let wake_val = park_current_fiber()
                            .ok_or_else(|| BridgeErr::from(Trap::FiberFault))?;
                        self.reacquire_single_after_park();
                        if self.world.is_frame_freezing() {
                            return Err(BridgeErr::Freeze);
                        }
                        let pf = self.world.domain.poll_flags();
                        if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                            return Err(self.terminal_fallback().into());
                        }
                        return Ok(wake_val as i32);
                    } else {
                        let reason = self.block_carrier_on_slot(key, ctx, &slot, deadline, fuel)?;
                        if matches!(reason, WakeReason::Paused) {
                            self.wait_pause_gate(fuel)?;
                            continue;
                        }
                        if matches!(reason, WakeReason::Freeze) {
                            if self.world.trigger_window_freeze() {
                                return Ok(temen_ir::durable_abi::WAIT_FROZEN);
                            }
                            if self.world.trigger_frame_freeze() {
                                return Err(BridgeErr::Freeze);
                            }
                            return Err(self.terminal_trap(Trap::OutOfFuel).into());
                        }
                        return wake_to_futex_status(reason)
                            .map_err(|t| BridgeErr::from(self.terminal_trap(t)));
                    }
                }
            }
        }
    }

    fn futex_notify(&self, addr: u64, count: u32) -> Result<i32, Trap> {
        // Match oracle `Mem::confine_for_notify` (`checked_reserved(addr, 0, 1)`):
        // `atomic.notify` reads no guest memory, so only reservation bounds apply
        // (no alignment or page-protection check).
        let Some(mem) = self.world.guest_mem_arc() else {
            return Err(Trap::MemoryFault);
        };
        if addr >= mem.reserved_size() {
            return Err(Trap::MemoryFault);
        }
        let key = self.world.futex_key(addr);
        let woken = self.world.waits.notify(key, count, WakeReason::Ready);
        Ok(woken as i32)
    }

    fn thread_spawn(
        &self,
        unit_id: u32,
        func_idx: u32,
        arg0: i64,
        arg1: i64,
        fuel: &mut FuelCell,
    ) -> Result<i32, Trap> {
        let (entry_compiled, resolved_func) =
            if unit_id == temen_jit::kernel_engine::PIC_SLOT_UNIT_ID {
                self.world
                    .kernel_fn_table()
                    .and_then(|tbl| tbl.resolve_slot(func_idx))
                    .ok_or(Trap::ThreadFault)?
            } else if unit_id == 0 {
                (self.compiled(), func_idx)
            } else {
                (
                    self.world
                        .cranelift_jit_unit(unit_id)
                        .ok_or(Trap::ThreadFault)?,
                    func_idx,
                )
            };
        let Some(tid) = entry_compiled.func_type_id(resolved_func) else {
            return Err(Trap::ThreadFault);
        };
        if tid != TypeId::fiber_entry() {
            return Err(Trap::IndirectCallType);
        }
        if self.world.budgets.lanes_cap(self.world.domain.budget) == 0 {
            return Err(Trap::ThreadFault);
        }
        // #3081: refund the spawner's unspent chunk so a freshly-spawned thread can immediately
        // draw the remaining domain budget, then pay the child's 1-unit entry directly from the
        // shared budget tree.
        let child_fuel = if self.fuel_world.metered {
            if is_external_fuel_loan() {
                if fuel.remaining == 0 {
                    return Err(Trap::OutOfFuel);
                }
                fuel.remaining -= 1;
            } else {
                self.fuel_world.refund_fuel(fuel);
                if !self
                    .fuel_world
                    .budgets
                    .take_fuel_exact(self.fuel_world.domain.budget, 1)
                {
                    return Err(Trap::OutOfFuel);
                }
            }
            FuelCell::metered(1)
        } else {
            FuelCell::unlimited()
        };
        let refund_entry = |fuel: &mut FuelCell| {
            if self.fuel_world.metered {
                if is_external_fuel_loan() {
                    fuel.remaining = fuel.remaining.saturating_add(1);
                } else {
                    self.fuel_world
                        .budgets
                        .refund_fuel(self.fuel_world.domain.budget, 1);
                }
            }
        };
        let lane_guard: Option<LaneGuard> = None;
        if !self.world.budgets.charge_tasks(self.world.domain.budget, 1) {
            refund_entry(fuel);
            return Err(Trap::ThreadFault);
        }
        let durable_slot = match self.world.alloc_and_init_thread_shadow_slot() {
            Ok(s) => s,
            Err(_) => {
                self.world.budgets.refund_tasks(self.world.domain.budget, 1);
                refund_entry(fuel);
                return Err(Trap::ThreadFault);
            }
        };
        let waitable = self.world.alloc_waitable();
        let (handle, slot) = match self
            .world
            .threads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc(waitable)
        {
            Ok(pair) => pair,
            Err(t) => {
                if let Some(s) = durable_slot {
                    self.world.domain.free_durable_slot(s);
                }
                self.world.budgets.refund_tasks(self.world.domain.budget, 1);
                refund_entry(fuel);
                return Err(t);
            }
        };
        let shadow_base = self.world.durable_shadow_base(durable_slot);
        let ctx = self
            .world
            .domain
            .register_context(ContextKind::Thread, durable_slot);
        let (spawner_ctx, _) = current_ctx_and_kind();
        let parent_task = self.world.task_of_ctx(spawner_ctx);
        let task_id = {
            let mut tbl = self.world.threads.lock().unwrap_or_else(|e| e.into_inner());
            tbl.set_ctx(slot, ctx);
            tbl.set_parent_task(slot, parent_task);
            tbl.task_of_slot(slot)
        };
        let cid_raw = self.world.next_carrier.fetch_add(1, Ordering::Relaxed);
        let cid = CarrierId(cid_raw);
        let tls = i64::from(cid_raw);
        let recorded_func = if unit_id == temen_jit::kernel_engine::PIC_SLOT_UNIT_ID || unit_id == 0
        {
            func_idx
        } else {
            self.world
                .jit_unit_func_slot(unit_id, func_idx)
                .unwrap_or(func_idx)
        };
        self.world.record_durable_thread(LiveDurableThread {
            task: task_id,
            parent_task,
            handle,
            joinable: true,
            ctx,
            thread_slot: slot,
            func_idx: recorded_func,
            arg0,
            arg1,
            tls,
            durable_slot: durable_slot.unwrap_or(0),
        });
        let w = Arc::clone(&self.world);
        let carrier_guard = self.world.enter_spawned_carrier();
        let job = move || {
            let _carrier = carrier_guard;
            run_cranelift_thread_ex(
                w,
                cid,
                ctx,
                slot,
                unit_id,
                func_idx,
                arg0,
                arg1,
                tls,
                shadow_base,
                lane_guard,
                Some(child_fuel),
            );
        };
        if crate::durable::is_window_unwinding_or_armed(&self.world) {
            self.world.enqueue_deferred_freeze_thread(Box::new(job));
        } else {
            let Some(os_guard) = self.world.try_begin_os_spawn() else {
                drop(job);
                let exit = self
                    .world
                    .domain
                    .terminal_exit()
                    .unwrap_or(ContextExit::Trapped(Trap::ThreadFault));
                self.world.finish_thread(ctx, slot, exit);
                return Err(self.terminal_fallback());
            };
            let jh = std::thread::spawn(job);
            os_guard.commit(crate::parallel::CarrierJoinHandle::Os(jh));
        }
        Ok(handle)
    }

    fn thread_join(&self, handle: i32, fuel: &mut FuelCell) -> Result<(i64, i64), BridgeErr> {
        loop {
            if self.world.has_deferred_freeze_threads() {
                release_carrier_lane();
                self.world.drain_deferred_freeze_threads();
                if !reacquire_carrier_lane(|| self.world.domain.terminal_exit().is_some()) {
                    return Err(self.terminal_fallback().into());
                }
            }
            match self.world.lookup_thread_join(handle) {
                ThreadJoinLookup::FinishedThread(exit) => match exit {
                    ContextExit::Returned(v) => return Ok((0, v.first().copied().unwrap_or(0))),
                    ContextExit::Trapped(t) => {
                        self.world.ctl.end(ContextExit::Trapped(t));
                        return Err(t.into());
                    }
                    _ => return Err(Trap::ThreadFault.into()),
                },
                ThreadJoinLookup::FinishedChild(exit) => {
                    let (status, val) = match exit {
                        ContextExit::Returned(v) => (0i64, v.first().copied().unwrap_or(0)),
                        ContextExit::Trapped(t) => (t.code(), 0),
                        ContextExit::Exited(code) => (Trap::Exit(code).code(), 0),
                    };
                    return Ok((status, val));
                }
                ThreadJoinLookup::Spent => return Ok((i64::from(ERRNO_EBADF), 0)),
                ThreadJoinLookup::Fault => return Err(Trap::ThreadFault.into()),
                ThreadJoinLookup::Running(waitable, opt_child) => {
                    let is_child = opt_child.is_some();
                    if self.world.is_frame_freezing() {
                        return Err(BridgeErr::Freeze);
                    }
                    if crate::durable::is_window_unwinding(&self.world)
                        && (is_child || self.world.is_thread_unwound(handle))
                    {
                        self.world.mark_reissue(current_durable_slot());
                        return Ok((i64::from(temen_ir::durable_abi::WAIT_FROZEN), 0));
                    }
                    let key = WaitKey::Object(waitable);
                    let (ctx, kind) = current_ctx_and_kind();
                    let spec = WaiterSpec {
                        domain: self.world.domain.id,
                        ctx,
                        kind,
                        interruptible: true,
                    };
                    if self.caller_ended() {
                        return Err(Trap::Killed.into());
                    }
                    match self.world.waits.register_object_checked(
                        key,
                        spec,
                        || {
                            let pf = self.world.domain.poll_flags();
                            !self.caller_ended()
                                && !pf.contains(PollFlags::ENDED)
                                && !pf.contains(PollFlags::KILL)
                                && !pf.contains(PollFlags::FREEZE)
                                && !self.world.is_frame_freezing()
                                && !(is_child && crate::durable::is_window_unwinding(&self.world))
                                && self.world.is_thread_running(handle)
                        },
                        || false,
                    ) {
                        RegisteredPark::Immediate(_) | RegisteredPark::Interrupted => {
                            let pf = self.world.domain.poll_flags();
                            if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                                return Err(self.terminal_fallback().into());
                            }
                            if self.world.is_frame_freezing() {
                                return Err(BridgeErr::Freeze);
                            }
                            if pf.contains(PollFlags::FREEZE) {
                                if self.world.trigger_window_freeze() {
                                    if is_child || self.world.is_thread_unwound(handle) {
                                        self.world.mark_reissue(current_durable_slot());
                                        return Ok((
                                            i64::from(temen_ir::durable_abi::WAIT_FROZEN),
                                            0,
                                        ));
                                    }
                                } else if self.world.trigger_frame_freeze() {
                                    return Err(BridgeErr::Freeze);
                                }
                            }
                        }
                        RegisteredPark::Paused => {
                            self.wait_pause_gate(fuel)?;
                        }
                        RegisteredPark::Revoked => {
                            return Err(self.terminal_fallback().into());
                        }
                        RegisteredPark::Parked { slot, decision } => {
                            if matches!(kind, ContextKind::ServeHandler(_)) {
                                PENDING_SERVE_PARK.with(|c| {
                                    *c.borrow_mut() = Some((key, slot, None, true));
                                });
                                self.release_single_for_park();
                                let _ = park_current_fiber()
                                    .ok_or_else(|| BridgeErr::from(Trap::FiberFault))?;
                                self.reacquire_single_after_park();
                                if self.world.is_frame_freezing() {
                                    return Err(BridgeErr::Freeze);
                                }
                                let pf = self.world.domain.poll_flags();
                                if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                                    return Err(self.terminal_fallback().into());
                                }
                            } else if decision == ParkDecision::YieldFiber {
                                {
                                    let mut fibers =
                                        self.world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                                    if let Some(rec) = fibers.get_mut(&ctx) {
                                        self.world.set_fiber_parked(
                                            rec,
                                            FiberParkInfo {
                                                key,
                                                slot,
                                                deadline: None,
                                                ctx,
                                                reexec_on_wake: true,
                                            },
                                        );
                                    }
                                }
                                self.release_single_for_park();
                                let _ = park_current_fiber()
                                    .ok_or_else(|| BridgeErr::from(Trap::FiberFault))?;
                                self.reacquire_single_after_park();
                                if self.world.is_frame_freezing() {
                                    return Err(BridgeErr::Freeze);
                                }
                                let pf = self.world.domain.poll_flags();
                                if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                                    return Err(self.terminal_fallback().into());
                                }
                            } else {
                                let reason =
                                    self.block_carrier_on_slot(key, ctx, &slot, None, fuel)?;
                                if matches!(reason, WakeReason::Paused) {
                                    self.wait_pause_gate(fuel)?;
                                    continue;
                                }
                                if matches!(reason, WakeReason::Freeze) {
                                    if self.world.trigger_window_freeze() {
                                        if is_child || self.world.is_thread_unwound(handle) {
                                            self.world.mark_reissue(current_durable_slot());
                                            return Ok((
                                                i64::from(temen_ir::durable_abi::WAIT_FROZEN),
                                                0,
                                            ));
                                        }
                                        continue;
                                    }
                                    if self.world.trigger_frame_freeze() {
                                        return Err(BridgeErr::Freeze);
                                    }
                                }
                                let pf = self.world.domain.poll_flags();
                                if matches!(reason, WakeReason::Revoked)
                                    || pf.contains(PollFlags::ENDED)
                                    || pf.contains(PollFlags::KILL)
                                {
                                    return Err(self.terminal_fallback().into());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn fiber_new(&self, func_idx: u32, arg0: i64) -> Result<i64, Trap> {
        let compiled = self.compiled();
        let fn_table = self.world.kernel_fn_table();
        let (entry_compiled, entry_func, entry_got, slot_idx) = if let Some(ref tbl) = fn_table {
            let slot_idx = ((func_idx as u64) & tbl.mask()) as u32;
            match tbl.resolve_slot_with_got(slot_idx) {
                Some((m, f, g)) => (m, f, g, slot_idx),
                None => (
                    Arc::clone(&compiled),
                    u32::MAX,
                    KernelGotHandle::NULL,
                    slot_idx,
                ),
            }
        } else {
            let slot_idx = ((func_idx as u64) & compiled.fn_table_mask) as u32;
            (
                Arc::clone(&compiled),
                slot_idx,
                KernelGotHandle::NULL,
                slot_idx,
            )
        };
        let Some(mem_charge) =
            crate::driver::FiberMemCharge::charge(&self.world.budgets, self.world.domain.budget)
        else {
            return Err(Trap::FiberFault);
        };
        let durable_slot = match self.world.alloc_and_init_shadow_slot() {
            Ok(s) => s,
            Err(_) => return Err(Trap::FiberFault),
        };
        let shadow_base = self.world.durable_shadow_base(durable_slot);
        let bridge = self.world.cached_kernel_bridge();
        let kfiber = KernelFiber::try_new_with_table(
            entry_compiled,
            entry_func,
            arg0,
            self.kernel_mem(),
            self.world.domain.poll_word(),
            shadow_base,
            fn_table,
            entry_got,
            bridge,
        )
        .ok();
        let (ctx, handle) = self.world.domain.create_fiber(durable_slot);
        self.world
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
                    exec: None,
                    kfiber,
                    started: false,
                    parked: None,
                    mem_charge: Some(mem_charge),
                    consumed: false,
                    pending_resume_arg: None,
                },
            );
        Ok(handle)
    }

    fn fiber_resume(
        &self,
        handle: i64,
        val: i64,
        block: bool,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
    ) -> Result<(i32, i64), BridgeErr> {
        let carrier_id = current_carrier_id();
        let mut ticked = false;
        loop {
            if self.world.is_frame_freezing() {
                return Err(BridgeErr::Freeze);
            }
            if !ticked {
                crate::durable::tick_fiber_countdown(&self.world);
                ticked = true;
            } else if crate::durable::is_window_unwinding(&self.world) {
                self.world.mark_reissue(current_durable_slot());
                return Ok((temen_ir::durable_abi::FIBER_FROZEN, 0));
            }
            self.world.expire_fiber_if_timed_out(handle);
            match self.world.domain.claim_fiber_resume(handle, carrier_id) {
                FiberResumeClaim::Claimed { ctx, wake } => {
                    let (kfiber_opt, exec_opt, fiber_slot, started, reexec_on_wake, consumed_thaw) = {
                        let mut fibers =
                            self.world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                        let Some(rec) = fibers.get_mut(&ctx) else {
                            return Err(Trap::FiberFault.into());
                        };
                        let reexec = self
                            .world
                            .take_fiber_parked(rec)
                            .is_some_and(|p| p.reexec_on_wake);
                        let kf = rec.kfiber.take();
                        let ex = if kf.is_none() { rec.exec.take() } else { None };
                        if kf.is_none() && ex.is_none() {
                            return Err(Trap::FiberFault.into());
                        }
                        let was_started = rec.started;
                        rec.started = true;
                        let consumed_thaw = !was_started && rec.consumed;
                        if consumed_thaw {
                            rec.consumed = false;
                            rec.pending_resume_arg = Some(val);
                        } else if was_started {
                            rec.consumed = crate::durable::is_window_unwinding(&self.world);
                        }
                        (kf, ex, rec.durable_slot, was_started, reexec, consumed_thaw)
                    };

                    if let Some(mut fexec) = exec_opt {
                        // Thawed `FrameSnap` fiber: step its restored `ExecState` over live
                        // `KernelMemory` (`#3319`).
                        if !started {
                            fexec.set_entry_arg1(val);
                        } else if let Some(reason) = wake {
                            if !reexec_on_wake {
                                let status = i64::from(
                                    wake_to_futex_status(reason)
                                        .map_err(|t| BridgeErr::from(self.terminal_trap(t)))?,
                                );
                                fexec.deliver_results(&[status]);
                            } else if matches!(reason, WakeReason::Revoked) && {
                                let pf = self.world.domain.poll_flags();
                                pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL)
                            } {
                                return Err(self.terminal_trap(Trap::OutOfFuel).into());
                            }
                        } else if fexec.has_pending_result() {
                            fexec.deliver_results(&[val]);
                        }
                        let fslot_u32 = temen_ir::handles::slot_of(handle as i32) as u32;
                        push_fiber_ctx(ctx, fiber_slot);
                        let outcome = {
                            let _guard = FiberCtxGuard;
                            run_cranelift_resumed_exec(
                                &self.world,
                                self,
                                &mut fexec,
                                fuel,
                                carrier_tls,
                                ContextFramesKind::Fiber(fslot_u32),
                                true,
                            )
                        };
                        match outcome {
                            ResumedExecOutcome::FiberSuspended(yval) => {
                                {
                                    let mut fibers =
                                        self.world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                                    if let Some(rec) = fibers.get_mut(&ctx) {
                                        rec.exec = Some(fexec);
                                    }
                                }
                                self.world.domain.suspend_fiber(handle);
                                return Ok((FIBER_SUSPENDED, yval));
                            }
                            ResumedExecOutcome::FiberParked(park_info) => {
                                let (key, slot, deadline, park_ctx) = (
                                    park_info.key,
                                    Arc::clone(&park_info.slot),
                                    park_info.deadline,
                                    park_info.ctx,
                                );
                                {
                                    let mut fibers =
                                        self.world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                                    if let Some(rec) = fibers.get_mut(&ctx) {
                                        rec.exec = Some(fexec);
                                        self.world.set_fiber_parked(rec, park_info);
                                    }
                                }
                                let still_parked = self.world.domain.mark_fiber_parked(handle, key);
                                if let Some(reason) = slot.poll() {
                                    let _ = self.world.domain.wake_fiber_by_ctx(park_ctx, reason);
                                    if block {
                                        continue;
                                    }
                                    return Ok((FIBER_PARKED, 0));
                                }
                                if !still_parked {
                                    if block {
                                        continue;
                                    }
                                    return Ok((FIBER_PARKED, 0));
                                }
                                if block {
                                    let reason = self.block_carrier_on_slot(
                                        key, park_ctx, &slot, deadline, fuel,
                                    )?;
                                    if matches!(reason, WakeReason::Freeze)
                                        && !self.world.trigger_window_freeze()
                                        && self.world.trigger_frame_freeze()
                                    {
                                        return Err(BridgeErr::Freeze);
                                    }
                                    let pf = self.world.domain.poll_flags();
                                    if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL)
                                    {
                                        return Err(self.terminal_trap(Trap::OutOfFuel).into());
                                    }
                                    continue;
                                }
                                return Ok((FIBER_PARKED, 0));
                            }
                            ResumedExecOutcome::Frozen(snap) => {
                                self.world.push_captured_frame(snap);
                                {
                                    let mut fibers =
                                        self.world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                                    if let Some(rec) = fibers.get_mut(&ctx) {
                                        rec.exec = Some(fexec);
                                    }
                                }
                                self.world.domain.suspend_fiber(handle);
                                return Err(BridgeErr::Freeze);
                            }
                            ResumedExecOutcome::Finished(ContextExit::Returned(vals)) => {
                                self.world
                                    .fibers
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .remove(&ctx);
                                self.world.domain.finish_fiber(handle);
                                return Ok((FIBER_RETURNED, vals.first().copied().unwrap_or(0)));
                            }
                            ResumedExecOutcome::Finished(ContextExit::Trapped(t)) => {
                                self.world
                                    .fibers
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .remove(&ctx);
                                self.world.domain.finish_fiber(handle);
                                self.world.ctl.end(ContextExit::Trapped(t));
                                return Err(t.into());
                            }
                            ResumedExecOutcome::Finished(ContextExit::Exited(code)) => {
                                self.world
                                    .fibers
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .remove(&ctx);
                                self.world.domain.finish_fiber(handle);
                                self.world.ctl.end(ContextExit::Exited(code));
                                return Err(Trap::Exit(code).into());
                            }
                            ResumedExecOutcome::ExecCommitted(_, _) => {
                                self.world
                                    .fibers
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .remove(&ctx);
                                self.world.domain.finish_fiber(handle);
                                return Err(Trap::FiberFault.into());
                            }
                        }
                    }
                    let kfiber = kfiber_opt.expect("kfiber present when exec_opt is None");

                    let resume_arg = if consumed_thaw {
                        0
                    } else if !started {
                        val
                    } else if let Some(reason) = wake {
                        if !reexec_on_wake {
                            i64::from(
                                wake_to_futex_status(reason)
                                    .map_err(|t| BridgeErr::from(self.terminal_trap(t)))?,
                            )
                        } else if matches!(reason, WakeReason::Revoked) && {
                            let pf = self.world.domain.poll_flags();
                            pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL)
                        } {
                            return Err(self.terminal_trap(Trap::OutOfFuel).into());
                        } else {
                            0
                        }
                    } else {
                        val
                    };

                    let resumer_slot = current_durable_slot();
                    if let (Some(sh), Some(fslot), Some(mem)) = (
                        self.world.domain.shadow_arena(),
                        fiber_slot,
                        self.world.guest_mem_arc(),
                    ) {
                        let fiber_sp =
                            crate::durable::read_shadow_sp(mem.as_ref(), sh, fslot as usize);
                        let next_phase = if fiber_sp > sh.frame_base(fslot as usize) {
                            temen_ir::durable_abi::STATE_REWINDING
                        } else {
                            temen_ir::durable_abi::STATE_NORMAL
                        };
                        let _ = crate::durable::write_thaw_state(
                            mem.as_ref(),
                            sh,
                            fslot as usize,
                            next_phase,
                        );
                    }

                    push_fiber_ctx(ctx, fiber_slot);
                    let (returned_kfiber, step) = {
                        let _guard = FiberCtxGuard;
                        kfiber.resume_owned(resume_arg, fuel, carrier_tls)
                    };

                    // §12.8 concurrent-thaw: carry the fiber's thaw phase back to the resumer on
                    // the return switch (matching `temen-interp`'s `shadow_switch`), so a deepest
                    // rewound fiber flipping its thaw word to `STATE_NORMAL` transitions its
                    // waiting resumer out of `STATE_REWINDING`.
                    if let (Some(sh), Some(fslot), Some(rslot), Some(mem)) = (
                        self.world.domain.shadow_arena(),
                        fiber_slot,
                        resumer_slot,
                        self.world.guest_mem_arc(),
                    ) {
                        let phase =
                            crate::durable::read_thaw_state(mem.as_ref(), sh, fslot as usize);
                        let _ = crate::durable::write_thaw_state(
                            mem.as_ref(),
                            sh,
                            rslot as usize,
                            phase,
                        );
                    }

                    match step {
                        KernelFiberStep::Suspended(yval) => {
                            {
                                let mut fibers =
                                    self.world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                                if let Some(rec) = fibers.get_mut(&ctx) {
                                    rec.kfiber = returned_kfiber;
                                }
                            }
                            self.world.domain.suspend_fiber(handle);
                            return Ok((FIBER_SUSPENDED, yval));
                        }
                        KernelFiberStep::Parked => {
                            // Store the suspended `KernelFiber` back FIRST, then publish `Parked`
                            // on `Domain` so any concurrent wake/claim sees a fully parked stack.
                            let park_info = {
                                let mut fibers =
                                    self.world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                                if let Some(rec) = fibers.get_mut(&ctx) {
                                    rec.kfiber = returned_kfiber;
                                    rec.parked
                                        .as_ref()
                                        .map(|p| (p.key, Arc::clone(&p.slot), p.deadline, p.ctx))
                                } else {
                                    None
                                }
                            };
                            let Some((key, slot, deadline, park_ctx)) = park_info else {
                                return Err(Trap::FiberFault.into());
                            };
                            let still_parked = self.world.domain.mark_fiber_parked(handle, key);
                            if let Some(reason) = slot.poll() {
                                let _ = self.world.domain.wake_fiber_by_ctx(park_ctx, reason);
                                if block {
                                    continue;
                                }
                                return Ok((FIBER_PARKED, 0));
                            }
                            if !still_parked {
                                // Concurrent wake already promoted the fiber to `WakeReady`!
                                if block {
                                    continue;
                                }
                                return Ok((FIBER_PARKED, 0));
                            }
                            if block {
                                let reason = self
                                    .block_carrier_on_slot(key, park_ctx, &slot, deadline, fuel)?;
                                if matches!(reason, WakeReason::Freeze)
                                    && !self.world.trigger_window_freeze()
                                    && self.world.trigger_frame_freeze()
                                {
                                    return Err(BridgeErr::Freeze);
                                }
                                let pf = self.world.domain.poll_flags();
                                if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                                    return Err(self.terminal_trap(Trap::OutOfFuel).into());
                                }
                                continue;
                            }
                            return Ok((FIBER_PARKED, 0));
                        }
                        KernelFiberStep::Frozen(captured) => {
                            let fslot_u32 = temen_ir::handles::slot_of(handle as i32) as u32;
                            match self.world.finalize_cranelift_frames(
                                captured,
                                ContextFramesKind::Fiber(fslot_u32),
                                true,
                                None,
                            ) {
                                Ok(snap) => {
                                    self.world.push_captured_frame(snap);
                                    self.world.domain.suspend_fiber(handle);
                                    return Err(BridgeErr::Freeze);
                                }
                                Err(_) => {
                                    self.world
                                        .fibers
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .remove(&ctx);
                                    self.world.domain.finish_fiber(handle);
                                    return Err(self.terminal_trap(Trap::OutOfFuel).into());
                                }
                            }
                        }
                        KernelFiberStep::Complete(rval) => {
                            if crate::durable::is_window_unwinding(&self.world) {
                                // Distinguish a fiber that actually unwound into its shadow slot
                                // (`sp != frame_base`) from one that genuinely returned while
                                // `STATE_UNWINDING` was set (`sp == frame_base`, #1835).
                                if let (Some(sh), Some(dslot), Some(mem)) = (
                                    self.world.domain.shadow_arena(),
                                    fiber_slot,
                                    self.world.guest_mem_arc(),
                                ) {
                                    let sp = crate::durable::read_shadow_sp(
                                        mem.as_ref(),
                                        sh,
                                        dslot as usize,
                                    );
                                    if !temen_ir::thaw::extent_fits(sh, dslot as usize, sp) {
                                        return Err(Trap::Unreachable.into());
                                    }
                                    if sp != sh.frame_base(dslot as usize) {
                                        return Ok((temen_ir::durable_abi::FIBER_FROZEN, 0));
                                    }
                                }
                            }
                            self.world
                                .fibers
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .remove(&ctx);
                            self.world.domain.finish_fiber(handle);
                            return Ok((FIBER_RETURNED, rval));
                        }
                        KernelFiberStep::Trapped(t) => {
                            self.world
                                .fibers
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .remove(&ctx);
                            self.world.domain.finish_fiber(handle);
                            self.world.ctl.end(ContextExit::Trapped(t));
                            return Err(t.into());
                        }
                    }
                }
                FiberResumeClaim::StillParked => {
                    if block {
                        if let Some((key, slot, deadline, park_ctx)) =
                            self.world.fiber_park_slot(handle)
                        {
                            let reason =
                                self.block_carrier_on_slot(key, park_ctx, &slot, deadline, fuel)?;
                            if matches!(reason, WakeReason::Freeze)
                                && !self.world.trigger_window_freeze()
                                && self.world.trigger_frame_freeze()
                            {
                                return Err(BridgeErr::Freeze);
                            }
                            let pf = self.world.domain.poll_flags();
                            if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                                return Err(self.terminal_trap(Trap::OutOfFuel).into());
                            }
                            continue;
                        }
                    }
                    return Ok((FIBER_PARKED, 0));
                }
                FiberResumeClaim::Spent => return Ok((ERRNO_EBADF, 0)),
                FiberResumeClaim::Fault => return Err(Trap::FiberFault.into()),
            }
        }
    }

    fn fiber_suspend(&self, val: i64) -> Result<i64, BridgeErr> {
        let (ctx, kind) = current_ctx_and_kind();
        if kind != ContextKind::GuestFiber {
            return Err(Trap::FiberFault.into());
        }
        if self.world.is_frame_freezing() {
            return Err(BridgeErr::Freeze);
        }
        crate::durable::tick_fiber_countdown(&self.world);
        // #1538: a thawed fiber whose park was already consumed re-executes its `suspend` during
        // rewind — return the new resume arg directly without re-parking!
        let pending_arg = {
            let mut fibers = self.world.fibers.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(rec) = fibers.get_mut(&ctx) {
                if let Some(arg) = rec.pending_resume_arg.take() {
                    Some(arg)
                } else {
                    rec.consumed = !crate::durable::is_window_unwinding(&self.world);
                    None
                }
            } else {
                None
            }
        };
        if let Some(arg) = pending_arg {
            return Ok(arg);
        }
        let resumed =
            suspend_current_fiber(val).ok_or_else(|| BridgeErr::from(Trap::FiberFault))?;
        if self.world.is_frame_freezing() {
            return Err(BridgeErr::Freeze);
        }
        Ok(resumed)
    }

    fn cap_call(
        &self,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        results: &mut [i64],
        upcall_depth: u32,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
    ) -> Result<BridgeCapOutcome, Trap> {
        let (carrier_id, ctx, kind) = current_carrier_ctx_and_kind();
        if let Some(stashed) = take_pending_fast_cap_result() {
            return self.cap_call_slow(
                Some(SlowDispatchOutcome::Result(stashed)),
                carrier_id,
                ctx,
                kind,
                handle,
                type_id,
                op,
                args,
                results,
                upcall_depth,
                fuel,
                carrier_tls,
            );
        }
        let slow_mem;
        let mem_ref: Option<&dyn GuestMem> = if self.world.image_epoch() == self.cached_image_epoch
        {
            self.cached_kmem.as_deref().map(|km| km as &dyn GuestMem)
        } else {
            slow_mem = self.world.guest_mem_arc();
            slow_mem.as_deref()
        };
        match dispatch_cap_call(
            &self.world,
            carrier_id,
            ctx,
            kind,
            handle,
            type_id,
            op,
            args,
            results.len() as u8,
            results,
            fuel,
            carrier_tls,
            true,
            mem_ref,
        ) {
            // `krt_cap_call_inner` checks `(*ctx.domain_poll).load(Acquire)` right after we return
            // `Ready` and dispatches `FREEZE`/`PAUSED`/`UPCALL`/`KILL` via `on_poll`.
            DispatchOutcome::Ready => Ok(BridgeCapOutcome::Ready),
            DispatchOutcome::InvokeJitFast { tramp, got } => Ok(BridgeCapOutcome::InvokeUnit {
                tramp,
                args_offset: 1,
                got,
            }),
            DispatchOutcome::Trap(t) => Err(t),
            DispatchOutcome::Slow(slow) => self.cap_call_slow(
                Some(*slow),
                carrier_id,
                ctx,
                kind,
                handle,
                type_id,
                op,
                args,
                results,
                upcall_depth,
                fuel,
                carrier_tls,
            ),
        }
    }

    #[inline]
    fn cap_call_fast(
        &self,
        handle_counts: u64,
        tid_op: u64,
        a0: i64,
        a1: i64,
        a2: i64,
    ) -> temen_jit::kernel_engine::FastCapOutcome {
        use temen_jit::kernel_engine::{
            unpack_cap_handle_counts, unpack_cap_tid_op, FastCapOutcome,
        };
        let (handle, nargs, _nresults) = unpack_cap_handle_counts(handle_counts);
        if !self.caps_has_fast || nargs > 2 {
            return self.cap_call_fast_miss(handle_counts, tid_op, a0, a1, a2);
        }
        let (type_id, op) = unpack_cap_tid_op(tid_op);
        let cur_epoch = self.world.powerbox.epoch();
        if let Some((inner_handle, host_tid, eff_op)) =
            crate::powerbox::resolve_host_cap_mru_only(self.pb_id, cur_epoch, handle, type_id, op)
        {
            if let Some(v) = self
                .world
                .caps
                .call_fast(inner_handle, host_tid, eff_op, a0, a1)
            {
                return FastCapOutcome::Ready(v);
            }
        }
        // `nargs <= 2`, so `a2` is unused on this miss path — pass `0` to avoid spilling `%r9`
        // across the hot `call_fast` path (`#3297`).
        self.cap_call_fast_miss(handle_counts, tid_op, a0, a1, 0)
    }

    #[inline]
    fn fast_dispatch(&self) -> Option<temen_jit::kernel_engine::FastBridgeDispatch> {
        if self.world.has_external_powerbox || self.world.domain.has_shadow_arena() {
            Some(temen_jit::kernel_engine::FastBridgeDispatch::slow())
        } else {
            Some(temen_jit::kernel_engine::fast_bridge_dispatch(self))
        }
    }

    fn demand_page_miss(&self, off: u64, len: u64, flags: u64) -> Result<(), BridgeErr> {
        self.demand_page_miss_impl(off, len, flags)
    }
}

impl CraneliftBridge {
    /// Execute a fused doorbell `notify+wait` / `signal+wait` crossing (`#3312`) using
    /// [`temen_kernel::WaitIndex::notify_and_register_futex_checked`] under a single lock,
    /// delivering `WAIT_OK` (0), `WAIT_NOT_EQUAL` (1), or `WAIT_TIMED_OUT` (2) as `i64`.
    fn execute_fused_futex_wait(
        &self,
        plan: crate::FusedFutexWaitPlan,
        fuel: &mut FuelCell,
    ) -> Result<i64, BridgeErr> {
        if crate::durable::is_window_unwinding(&self.world) {
            return Ok(i64::from(temen_ir::durable_abi::WAIT_FROZEN));
        }
        if self.world.is_frame_freezing() {
            return Err(BridgeErr::Freeze);
        }
        if plan.timeout_ns == 0 {
            if plan.notify_count > 0 {
                let _ =
                    self.world
                        .waits
                        .notify(plan.notify_key, plan.notify_count, WakeReason::Ready);
            }
            let eq = self
                .world
                .check_fused_wait_eq(&plan.wait_source, plan.expected);
            return Ok(i64::from(if eq { WAIT_TIMED_OUT } else { WAIT_NOT_EQUAL }));
        }
        let deadline = (plan.timeout_ns > 0)
            .then(|| self.world.runtime.deadline_after(plan.timeout_ns as u64));
        let key = plan.wait_key;
        let (ctx, kind) = current_ctx_and_kind();
        let owner_world = if kind == ContextKind::GuestFiber {
            &self.fuel_world
        } else {
            &self.world
        };
        let spec = WaiterSpec {
            domain: owner_world.domain.id,
            ctx,
            kind,
            interruptible: true,
        };
        let mut notified = false;
        loop {
            self.world.maybe_activate_pending_freeze();
            if crate::durable::is_window_unwinding(&self.world) {
                return Ok(i64::from(temen_ir::durable_abi::WAIT_FROZEN));
            }
            if self.world.is_frame_freezing() {
                return Err(BridgeErr::Freeze);
            }
            if self.caller_ended() {
                return Err(Trap::Killed.into());
            }
            crate::powerbox::flush_carrier_deferred_handoffs(&self.world.waits);
            let check_eq = || {
                !self.caller_ended()
                    && !crate::durable::is_window_unwinding(&self.world)
                    && !self.world.is_frame_freezing()
                    && !self.world.domain.poll_flags().contains(PollFlags::FREEZE)
                    && self
                        .world
                        .check_fused_wait_eq(&plan.wait_source, plan.expected)
            };
            let reg = if !notified {
                notified = true;
                self.world
                    .waits
                    .notify_and_register_futex_checked(
                        plan.notify_key,
                        plan.notify_count,
                        WakeReason::Ready,
                        key,
                        spec,
                        check_eq,
                        || owner_world.domain.is_interrupt_pending(),
                    )
                    .park
            } else {
                self.world
                    .waits
                    .register_futex_checked(key, spec, check_eq, || {
                        owner_world.domain.is_interrupt_pending()
                    })
            };
            match reg {
                RegisteredPark::Immediate(_) => {
                    let pf = self.world.domain.poll_flags();
                    if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                        return Err(self.terminal_fallback().into());
                    }
                    self.world.maybe_activate_pending_freeze();
                    if crate::durable::is_window_unwinding(&self.world) {
                        return Ok(i64::from(temen_ir::durable_abi::WAIT_FROZEN));
                    }
                    if self.world.is_frame_freezing()
                        || (pf.contains(PollFlags::FREEZE) && self.world.trigger_frame_freeze())
                    {
                        return Err(BridgeErr::Freeze);
                    }
                    if pf.contains(PollFlags::PAUSED) {
                        self.wait_pause_gate(fuel)?;
                        continue;
                    }
                    return Ok(i64::from(WAIT_NOT_EQUAL));
                }
                RegisteredPark::Paused => {
                    self.wait_pause_gate(fuel)?;
                    continue;
                }
                RegisteredPark::Revoked => {
                    return Err(self.terminal_fallback().into());
                }
                RegisteredPark::Interrupted => {
                    return Ok(i64::from(WAIT_OK));
                }
                RegisteredPark::Parked { slot, decision } => {
                    if matches!(kind, ContextKind::ServeHandler(_)) {
                        PENDING_SERVE_PARK.with(|c| {
                            *c.borrow_mut() = Some((key, slot, deadline, false));
                        });
                        self.release_single_for_park();
                        let wake_val = park_current_fiber()
                            .ok_or_else(|| BridgeErr::from(Trap::FiberFault))?;
                        self.reacquire_single_after_park();
                        if self.world.is_frame_freezing() {
                            return Err(BridgeErr::Freeze);
                        }
                        let pf = self.world.domain.poll_flags();
                        if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                            return Err(self.terminal_fallback().into());
                        }
                        if wake_val == i64::MIN {
                            self.wait_pause_gate(fuel)?;
                            continue;
                        }
                        return Ok(wake_val);
                    } else if decision == ParkDecision::YieldFiber {
                        {
                            let mut fibers =
                                owner_world.fibers.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(rec) = fibers.get_mut(&ctx) {
                                owner_world.set_fiber_parked(
                                    rec,
                                    FiberParkInfo {
                                        key,
                                        slot,
                                        deadline,
                                        ctx,
                                        reexec_on_wake: false,
                                    },
                                );
                            }
                        }
                        self.release_single_for_park();
                        let wake_val = park_current_fiber()
                            .ok_or_else(|| BridgeErr::from(Trap::FiberFault))?;
                        self.reacquire_single_after_park();
                        if self.world.is_frame_freezing() {
                            return Err(BridgeErr::Freeze);
                        }
                        let pf = self.world.domain.poll_flags();
                        if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                            return Err(self.terminal_fallback().into());
                        }
                        return Ok(wake_val);
                    } else {
                        let reason = self.block_carrier_on_slot(key, ctx, &slot, deadline, fuel)?;
                        if matches!(reason, WakeReason::Paused) {
                            self.wait_pause_gate(fuel)?;
                            continue;
                        }
                        if matches!(reason, WakeReason::Freeze) {
                            if self.world.trigger_window_freeze() {
                                return Ok(i64::from(temen_ir::durable_abi::WAIT_FROZEN));
                            }
                            if self.world.trigger_frame_freeze() {
                                return Err(BridgeErr::Freeze);
                            }
                            return Err(self.terminal_trap(Trap::OutOfFuel).into());
                        }
                        return wake_to_futex_status(reason)
                            .map(i64::from)
                            .map_err(|t| BridgeErr::from(self.terminal_trap(t)));
                    }
                }
            }
        }
    }

    /// Unified out-of-line miss / `call_ex` path for `cap_call_fast` (`#3297`): handles L2 cache
    /// promotion, `!caps_has_fast`, `nargs == 3`, and buffer/complex ops (`call_fast() == None`)
    /// via `CapHandler::call_ex` while keeping `cap_fast_tramp_for::<CraneliftBridge>` tiny.
    #[inline(never)]
    fn cap_call_fast_miss(
        &self,
        handle_counts: u64,
        tid_op: u64,
        a0: i64,
        a1: i64,
        a2: i64,
    ) -> temen_jit::kernel_engine::FastCapOutcome {
        use temen_jit::kernel_engine::{
            unpack_cap_handle_counts, unpack_cap_tid_op, FastCapOutcome,
        };
        debug_assert!(!self.world.has_external_powerbox && !self.world.domain.has_shadow_arena());
        let (handle, nargs, _nresults) = unpack_cap_handle_counts(handle_counts);
        let (type_id, op) = unpack_cap_tid_op(tid_op);
        let cur_epoch = self.world.powerbox.epoch();
        let Some((inner_handle, host_tid, eff_op)) =
            crate::powerbox::resolve_host_cap_fast(self.pb_id, cur_epoch, handle, type_id, op)
        else {
            return FastCapOutcome::Fallback;
        };
        if self.world.image_epoch() != self.cached_image_epoch {
            return FastCapOutcome::Fallback;
        }
        let (_, ctx, _) = current_carrier_ctx_and_kind();
        let args_buf = [a0, a1, a2];
        let args = &args_buf[..nargs.min(3)];
        let mem_ref = self.cached_kmem.as_deref().map(|km| km as &dyn GuestMem);
        let res = self.world.caps.call_ex(
            self.domain_id,
            ctx,
            inner_handle,
            host_tid,
            eff_op,
            args,
            mem_ref,
        );
        if let CapResult::Ready1(v) = res {
            return FastCapOutcome::Ready(v);
        }
        if let CapResult::Ready0 = res {
            return FastCapOutcome::Ready(0);
        }
        if let CapResult::Ready2(v, _) = res {
            return FastCapOutcome::Ready(v);
        }
        self.cap_call_fast_cold(res)
    }
    /// Resolve non-scalar/slow `CapResult` returned from `cap_call_fast` without ever invoking the
    /// underlying host handler a second time.
    #[cold]
    #[inline(never)]
    fn cap_call_fast_cold(&self, res: CapResult) -> temen_jit::kernel_engine::FastCapOutcome {
        use temen_jit::kernel_engine::FastCapOutcome;
        match crate::powerbox::finish_host_cap_result(&self.world, res) {
            CapResult::Ready0 => FastCapOutcome::Ready(0),
            CapResult::Ready1(v) | CapResult::Ready2(v, _) => FastCapOutcome::Ready(v),
            CapResult::Kernel(CapOutcome::Ready(vals)) => {
                FastCapOutcome::Ready(vals.first().copied().unwrap_or(0))
            }
            CapResult::Kernel(CapOutcome::Trap(t)) => FastCapOutcome::trap(t),
            other => {
                stash_pending_fast_cap_result(other);
                FastCapOutcome::Fallback
            }
        }
    }
    #[cold]
    #[inline(never)]
    fn cap_call_post_poll(&self, pf: PollFlags, fuel: &mut FuelCell) -> Result<bool, Trap> {
        if pf.contains(PollFlags::FREEZE)
            && !self.world.trigger_window_freeze()
            && self.world.trigger_frame_freeze()
        {
            return Ok(true);
        }
        if pf.contains(PollFlags::PAUSED) {
            self.wait_pause_gate(fuel)?;
            if self.world.is_frame_freezing() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn cap_call_slow(
        &self,
        mut pending_slow: Option<SlowDispatchOutcome>,
        carrier_id: CarrierId,
        ctx: ContextId,
        kind: ContextKind,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        results: &mut [i64],
        upcall_depth: u32,
        fuel: &mut FuelCell,
        carrier_tls: &mut i64,
    ) -> Result<BridgeCapOutcome, Trap> {
        loop {
            let slow = if let Some(s) = pending_slow.take() {
                s
            } else {
                let slow_mem;
                let mem_ref: Option<&dyn GuestMem> =
                    if self.world.image_epoch() == self.cached_image_epoch {
                        self.cached_kmem.as_deref().map(|km| km as &dyn GuestMem)
                    } else {
                        slow_mem = self.world.guest_mem_arc();
                        slow_mem.as_deref()
                    };
                match dispatch_cap_call(
                    &self.world,
                    carrier_id,
                    ctx,
                    kind,
                    handle,
                    type_id,
                    op,
                    args,
                    results.len() as u8,
                    results,
                    fuel,
                    carrier_tls,
                    true,
                    mem_ref,
                ) {
                    DispatchOutcome::Ready => {
                        let pf = self.world.domain.poll_flags();
                        if pf.0 != 0 && self.cap_call_post_poll(pf, fuel)? {
                            return Ok(BridgeCapOutcome::Freeze {
                                completed_results: Some(results.to_vec()),
                            });
                        }
                        return Ok(BridgeCapOutcome::Ready);
                    }
                    DispatchOutcome::InvokeJitFast { tramp, got } => {
                        return Ok(BridgeCapOutcome::InvokeUnit {
                            tramp,
                            args_offset: 1,
                            got,
                        });
                    }
                    DispatchOutcome::Trap(t) => return Err(t),
                    DispatchOutcome::Slow(s) => *s,
                }
            };
            let cap_res = match slow {
                SlowDispatchOutcome::InvokeJitUnit { unit, got } => {
                    let tramp = unit
                        .code
                        .as_cranelift()
                        .map(|c| c.entry_trampoline_addr())
                        .ok_or(Trap::CapFault)?;
                    return Ok(BridgeCapOutcome::InvokeUnit {
                        tramp,
                        args_offset: 1,
                        got,
                    });
                }
                SlowDispatchOutcome::CloneCaller {
                    server,
                    twin_domain,
                    reply_orig,
                    reply_twin,
                } => {
                    if kind == ContextKind::Root
                        && self.world.domain.shadow_arena().is_none()
                        && self.compiled().source_module.is_some()
                        && !temen_jit::kernel_engine::current_has_live_setjmp()
                    {
                        *self
                            .world
                            .pending_clone_caller
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some(PendingCloneCaller {
                            server,
                            twin_domain,
                            reply_orig,
                            reply_twin,
                        });
                        return Ok(BridgeCapOutcome::Freeze {
                            completed_results: None,
                        });
                    }
                    if let Some(srv) = self.world.runtime.world_of(server) {
                        srv.abandon_serve_twin(twin_domain.0 as i32);
                    }
                    CapResult::Kernel(CapOutcome::Ready(vec![
                        reply_orig.unwrap_or(temen_ir::errno::ENOSYS)
                    ]))
                }
                SlowDispatchOutcome::Result(res) => res,
            };
            match cap_res {
                CapResult::ReplaceImage(plan) => match execute_replace_image(&self.world, *plan) {
                    Ok((entry_func, entry_args)) => {
                        *self
                            .world
                            .pending_exec_entry
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some((entry_func, entry_args));
                        return Ok(BridgeCapOutcome::HostUnwind);
                    }
                    Err(err_code) => {
                        results.fill(0);
                        if let Some(dst) = results.first_mut() {
                            *dst = err_code;
                        }
                        return Ok(BridgeCapOutcome::Ready);
                    }
                },
                CapResult::CloneDomain(plan) => {
                    // Canonical un-instrumented Cranelift `fork()` via `TRAP_FREEZE` + `FrameSnap`
                    // (`#3319`): zero guest-memory shadow stack required! Still refuses probeably
                    // (`-ENOSYS`) when a live native `setjmp` checkpoint is active (`#2877`).
                    if kind == ContextKind::Root
                        && self.world.domain.shadow_arena().is_none()
                        && self.compiled().source_module.is_some()
                        && !temen_jit::kernel_engine::current_has_live_setjmp()
                    {
                        *self
                            .world
                            .pending_fork
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some(*plan);
                        return Ok(BridgeCapOutcome::Freeze {
                            completed_results: None,
                        });
                    }
                    // Legacy Stage 2d (`#3203`): Cranelift durable `fork()` via `temen-durable`
                    // shadow unwind (retained until Phase 3b removes `temen-durable`).
                    let kmem = self.kernel_mem();
                    if self.world.engine().is_durable_instrumented() {
                        if let Some(shadow) = self.world.domain.shadow_arena() {
                            if crate::durable::read_shadow_sp(kmem.as_ref(), shadow, 0)
                                == shadow.frame_base(0)
                            {
                                *self
                                    .world
                                    .pending_fork
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner()) = Some(*plan);
                                self.world.latch_freeze_triggered();
                                let _ = crate::durable::write_freeze_state(
                                    kmem.as_ref(),
                                    shadow,
                                    temen_ir::durable_abi::STATE_UNWINDING,
                                );
                                results.fill(0);
                                return Ok(BridgeCapOutcome::Ready);
                            }
                        }
                    }
                    results.fill(0);
                    if let Some(dst) = results.first_mut() {
                        *dst = temen_ir::errno::ENOSYS;
                    }
                    return Ok(BridgeCapOutcome::Ready);
                }
                CapResult::SpawnProcess(plan) => {
                    let pid_or_err = execute_spawn_process(&self.world, *plan);
                    results.fill(0);
                    if let Some(dst) = results.first_mut() {
                        *dst = pid_or_err;
                    }
                    return Ok(BridgeCapOutcome::Ready);
                }
                CapResult::MintSharedRegion { .. }
                | CapResult::MintHostCap(_)
                | CapResult::CloseHandleAndReturn { .. } => {
                    unreachable!("powerbox-resolved CapResult escaped dispatch")
                }
                CapResult::FusedFutexWait(plan) => {
                    let status = match self.execute_fused_futex_wait(*plan, fuel) {
                        Ok(s) => s,
                        Err(BridgeErr::Freeze) => {
                            return Ok(BridgeCapOutcome::Freeze {
                                completed_results: None,
                            });
                        }
                        Err(BridgeErr::Trap(t)) => return Err(t),
                    };
                    if !results.is_empty() {
                        results[0] = status;
                        results[1..].fill(0);
                    }
                    let pf = self.world.domain.poll_flags();
                    if pf.0 != 0 && self.cap_call_post_poll(pf, fuel)? {
                        return Ok(BridgeCapOutcome::Freeze {
                            completed_results: Some(results.to_vec()),
                        });
                    }
                    return Ok(BridgeCapOutcome::Ready);
                }
                CapResult::Ready0 => {
                    results.fill(0);
                    let pf = self.world.domain.poll_flags();
                    if pf.0 != 0 && self.cap_call_post_poll(pf, fuel)? {
                        return Ok(BridgeCapOutcome::Freeze {
                            completed_results: Some(results.to_vec()),
                        });
                    }
                    return Ok(BridgeCapOutcome::Ready);
                }
                CapResult::Ready1(v) => {
                    if !results.is_empty() {
                        results[0] = v;
                        results[1..].fill(0);
                    }
                    let pf = self.world.domain.poll_flags();
                    if pf.0 != 0 && self.cap_call_post_poll(pf, fuel)? {
                        return Ok(BridgeCapOutcome::Freeze {
                            completed_results: Some(results.to_vec()),
                        });
                    }
                    return Ok(BridgeCapOutcome::Ready);
                }
                CapResult::Ready2(a, b) => {
                    let vals = [a, b];
                    let n = vals.len().min(results.len());
                    results[..n].copy_from_slice(&vals[..n]);
                    if n < results.len() {
                        results[n..].fill(0);
                    }
                    let pf = self.world.domain.poll_flags();
                    if pf.0 != 0 && self.cap_call_post_poll(pf, fuel)? {
                        return Ok(BridgeCapOutcome::Freeze {
                            completed_results: Some(results.to_vec()),
                        });
                    }
                    return Ok(BridgeCapOutcome::Ready);
                }
                CapResult::Kernel(CapOutcome::Ready(vals)) => {
                    let n = vals.len().min(results.len());
                    results[..n].copy_from_slice(&vals[..n]);
                    if n < results.len() {
                        results[n..].fill(0);
                    }
                    let pf = self.world.domain.poll_flags();
                    if pf.0 != 0 && self.cap_call_post_poll(pf, fuel)? {
                        return Ok(BridgeCapOutcome::Freeze {
                            completed_results: Some(results.to_vec()),
                        });
                    }
                    return Ok(BridgeCapOutcome::Ready);
                }
                CapResult::Kernel(CapOutcome::Trap(t)) => {
                    return Err(t);
                }
                CapResult::Kernel(CapOutcome::Park {
                    key,
                    deadline: dl_ns,
                    interruptible,
                }) => {
                    self.world.maybe_activate_pending_freeze();
                    if self.world.is_frame_freezing() {
                        return Ok(BridgeCapOutcome::Freeze {
                            completed_results: None,
                        });
                    }
                    if crate::durable::is_window_unwinding(&self.world) {
                        if !temen_ir::durable_abi::is_serve_op(type_id, op) {
                            self.world.mark_reissue(current_durable_slot());
                        }
                        if let Some(dst) = results.first_mut() {
                            *dst = 0;
                        }
                        return Ok(BridgeCapOutcome::Ready);
                    }
                    let pf = self.world.domain.poll_flags();
                    if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                        return Err(self.terminal_fallback());
                    }
                    let deadline = dl_ns.map(|ns| self.world.runtime.deadline_after(ns));
                    let owner_world = if kind == ContextKind::GuestFiber {
                        &self.fuel_world
                    } else {
                        &self.world
                    };
                    let spec = WaiterSpec {
                        domain: owner_world.domain.id,
                        ctx,
                        kind,
                        interruptible,
                    };
                    crate::powerbox::flush_carrier_deferred_handoffs(&self.world.waits);
                    let is_handoff_wait = key == WaitKey::Object(self.world.serve.inbox_waitable())
                        && dl_ns.is_none()
                        && !self.world.domain.has_shadow_arena()
                        && !matches!(kind, ContextKind::GuestFiber | ContextKind::ServeHandler(_));
                    let handoff_guard = is_handoff_wait
                        .then(|| self.world.serve.enter_handoff_wait_guard(carrier_tls));
                    match self.world.waits.register_object_checked(
                        key,
                        spec,
                        || {
                            let pf = self.world.domain.poll_flags();
                            !pf.contains(PollFlags::ENDED)
                                && !pf.contains(PollFlags::KILL)
                                && !pf.contains(PollFlags::FREEZE)
                                && !self.world.is_frame_freezing()
                                && !crate::durable::is_window_unwinding(&self.world)
                                && self.world.still_waiting(key)
                        },
                        || owner_world.domain.is_interrupt_pending(),
                    ) {
                        RegisteredPark::Immediate(_) => {
                            drop(handoff_guard);
                            let pf = self.world.domain.poll_flags();
                            if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                                return Err(self.terminal_fallback());
                            }
                            self.world.maybe_activate_pending_freeze();
                            if self.world.is_frame_freezing()
                                || (pf.contains(PollFlags::FREEZE)
                                    && !self.world.trigger_window_freeze()
                                    && self.world.trigger_frame_freeze())
                            {
                                return Ok(BridgeCapOutcome::Freeze {
                                    completed_results: None,
                                });
                            }
                            if crate::durable::is_window_unwinding(&self.world) {
                                if !temen_ir::durable_abi::is_serve_op(type_id, op) {
                                    self.world.mark_reissue(current_durable_slot());
                                }
                                if let Some(dst) = results.first_mut() {
                                    *dst = 0;
                                }
                                return Ok(BridgeCapOutcome::Ready);
                            }
                            if kind == ContextKind::GuestFiber
                                && !(type_id == temen_ir::cap_id::INSTANTIATOR && op == 1)
                                && !pf.contains(PollFlags::PAUSED)
                                && !pf.contains(PollFlags::FREEZE)
                            {
                                // #2742: stage a pre-woken `WakeReason::Ready` park so non-blocking
                                // `cont.resume` observes one transient `FIBER_PARKED` before the
                                // next resume re-executes and delivers the reply, while
                                // `cont.resume.block` immediately re-claims without blocking.
                                let slot = temen_kernel::WaitSlot::new();
                                slot.wake(WakeReason::Ready);
                                {
                                    let mut fibers = owner_world
                                        .fibers
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    if let Some(rec) = fibers.get_mut(&ctx) {
                                        owner_world.set_fiber_parked(
                                            rec,
                                            FiberParkInfo {
                                                key,
                                                slot,
                                                deadline: None,
                                                ctx,
                                                reexec_on_wake: true,
                                            },
                                        );
                                    }
                                }
                                self.release_single_for_park();
                                let _ = park_current_fiber().ok_or(Trap::FiberFault)?;
                                self.reacquire_single_after_park();
                                if self.world.is_frame_freezing() {
                                    return Ok(BridgeCapOutcome::Freeze {
                                        completed_results: None,
                                    });
                                }
                                let pf = self.world.domain.poll_flags();
                                if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                                    return Err(self.terminal_fallback());
                                }
                            }
                        }
                        RegisteredPark::Paused => {
                            drop(handoff_guard);
                            self.wait_pause_gate(fuel)?;
                            if self.world.is_frame_freezing() {
                                return Ok(BridgeCapOutcome::Freeze {
                                    completed_results: None,
                                });
                            }
                        }
                        RegisteredPark::Revoked => {
                            drop(handoff_guard);
                            return Err(self.terminal_fallback());
                        }
                        RegisteredPark::Interrupted => {
                            drop(handoff_guard);
                            if let Some(outcome) = self.resolve_cap_interrupt(upcall_depth, fuel)? {
                                return Ok(outcome);
                            }
                        }
                        RegisteredPark::Parked { slot, decision } => {
                            if matches!(kind, ContextKind::ServeHandler(_)) {
                                drop(handoff_guard);
                                PENDING_SERVE_PARK.with(|c| {
                                    *c.borrow_mut() = Some((key, slot, deadline, true));
                                });
                                self.release_single_for_park();
                                let _ = park_current_fiber().ok_or(Trap::FiberFault)?;
                                self.reacquire_single_after_park();
                                if self.world.is_frame_freezing() {
                                    return Ok(BridgeCapOutcome::Freeze {
                                        completed_results: None,
                                    });
                                }
                                let pf = self.world.domain.poll_flags();
                                if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                                    return Err(self.terminal_fallback());
                                }
                            } else if decision == ParkDecision::YieldFiber
                                && !(type_id == temen_ir::cap_id::INSTANTIATOR && op == 1)
                            {
                                drop(handoff_guard);
                                {
                                    let mut fibers = owner_world
                                        .fibers
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    if let Some(rec) = fibers.get_mut(&ctx) {
                                        owner_world.set_fiber_parked(
                                            rec,
                                            FiberParkInfo {
                                                key,
                                                slot,
                                                deadline,
                                                ctx,
                                                reexec_on_wake: true,
                                            },
                                        );
                                    }
                                }
                                self.release_single_for_park();
                                let _ = park_current_fiber().ok_or(Trap::FiberFault)?;
                                self.reacquire_single_after_park();
                                if self.world.is_frame_freezing() {
                                    return Ok(BridgeCapOutcome::Freeze {
                                        completed_results: None,
                                    });
                                }
                                let pf = self.world.domain.poll_flags();
                                if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                                    return Err(self.terminal_fallback());
                                }
                            } else {
                                let reason =
                                    self.block_carrier_on_slot(key, ctx, &slot, deadline, fuel)?;
                                drop(handoff_guard);
                                match reason {
                                    WakeReason::Paused => {
                                        self.wait_pause_gate(fuel)?;
                                        if self.world.is_frame_freezing() {
                                            return Ok(BridgeCapOutcome::Freeze {
                                                completed_results: None,
                                            });
                                        }
                                    }
                                    WakeReason::Freeze => {
                                        if self.world.trigger_window_freeze() {
                                            if !temen_ir::durable_abi::is_serve_op(type_id, op) {
                                                self.world.mark_reissue(current_durable_slot());
                                            }
                                            if let Some(dst) = results.first_mut() {
                                                *dst = 0;
                                            }
                                            return Ok(BridgeCapOutcome::Ready);
                                        }
                                        if self.world.trigger_frame_freeze() {
                                            return Ok(BridgeCapOutcome::Freeze {
                                                completed_results: None,
                                            });
                                        }
                                        return Err(self.terminal_trap(Trap::OutOfFuel));
                                    }
                                    WakeReason::Interrupted => {
                                        if let Some(outcome) =
                                            self.resolve_cap_interrupt(upcall_depth, fuel)?
                                        {
                                            return Ok(outcome);
                                        }
                                    }
                                    WakeReason::Revoked => {
                                        let pf = self.world.domain.poll_flags();
                                        if pf.contains(PollFlags::ENDED)
                                            || pf.contains(PollFlags::KILL)
                                        {
                                            return Err(self.terminal_fallback());
                                        }
                                    }
                                    WakeReason::Ready
                                    | WakeReason::NotEqual
                                    | WakeReason::Timeout => {}
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn demand_page_miss_impl(&self, off: u64, len: u64, flags: u64) -> Result<(), BridgeErr> {
        if len == 0 {
            return Ok(());
        }
        if self.world.is_frame_freezing() {
            return Err(BridgeErr::Freeze);
        }
        let kmem = self.kernel_mem();
        let demand_limit = kmem.demand_limit();
        let null_guard = kmem.null_guard();
        let page = temen_kernel::GuestMem::page_size(&*kmem);
        let is_write = (flags & temen_jit::PAGE_MISS_WRITE) != 0;
        let is_fatal = (flags & temen_jit::PAGE_MISS_FATAL) != 0;
        if (null_guard > 0 && off < null_guard) || demand_limit == 0 || off >= demand_limit {
            self.world.record_fault_addr(off);
            return Err(Trap::MemoryFault.into());
        }
        let end = off.saturating_add(len).min(demand_limit);
        let first_pg = off / page;
        let last_pg = (end - 1) / page;
        for pg in first_pg..=last_pg {
            let pg_base = pg * page;
            let fault_addr = off.max(pg_base);
            match kmem.page_prot(pg) {
                temen_kernel::PageProt::Rw => continue,
                temen_kernel::PageProt::Ro => {
                    if is_write {
                        self.world.record_fault_addr(fault_addr);
                        return Err(Trap::MemoryFault.into());
                    }
                    continue;
                }
                temen_kernel::PageProt::None => {
                    if is_fatal {
                        self.world.record_fault_addr(fault_addr);
                        return Err(Trap::MemoryFault.into());
                    }
                }
            }
            let (carrier_id, ctx, _) = current_carrier_ctx_and_kind();
            loop {
                match crate::powerbox::enqueue_page_fault(
                    &self.world,
                    fault_addr,
                    Some((carrier_id, true)),
                ) {
                    Err(t) => {
                        self.world.record_fault_addr(fault_addr);
                        return Err(t.into());
                    }
                    Ok(crate::powerbox::PageFaultEnqueue::Supplied) => {
                        break;
                    }
                    Ok(crate::powerbox::PageFaultEnqueue::Retry) => {
                        if self.world.is_frame_freezing() {
                            return Err(BridgeErr::Freeze);
                        }
                        std::thread::yield_now();
                        continue;
                    }
                    Ok(crate::powerbox::PageFaultEnqueue::Parked(key, reply)) => {
                        crate::powerbox::flush_carrier_deferred_handoffs(&self.world.waits);
                        // §2.2 / #3166: always block the whole vCPU carrier (never yield
                        // `FIBER_PARKED` even when a `KernelFiber` is executing on this thread).
                        let spec = WaiterSpec {
                            domain: self.world.domain.id,
                            ctx,
                            kind: ContextKind::Thread,
                            interruptible: false,
                        };
                        let still_waiting =
                            || self.world.domain.poll_flags().is_empty() && reply.is_pending();
                        loop {
                            match self.world.waits.register_object_checked(
                                key,
                                spec,
                                still_waiting,
                                || false,
                            ) {
                                RegisteredPark::Parked { slot, .. } => {
                                    self.release_single_for_park();
                                    let wait_res = self.world.wait_slot_untimed(&slot);
                                    self.reacquire_single_after_park();
                                    let reason = wait_res?;
                                    if matches!(reason, WakeReason::Freeze)
                                        && !self.world.trigger_window_freeze()
                                        && self.world.trigger_frame_freeze()
                                    {
                                        return Err(BridgeErr::Freeze);
                                    }
                                    if matches!(reason, WakeReason::Paused) {
                                        self.release_single_for_park();
                                        let resumed = self.world.domain.wait_while_paused();
                                        self.reacquire_single_after_park();
                                        if !resumed {
                                            return Err(self.terminal_fallback().into());
                                        }
                                        if self.world.is_frame_freezing() {
                                            return Err(BridgeErr::Freeze);
                                        }
                                        if reply.is_pending() {
                                            continue;
                                        }
                                    }
                                    break;
                                }
                                RegisteredPark::Paused => {
                                    self.release_single_for_park();
                                    let resumed = self.world.domain.wait_while_paused();
                                    self.reacquire_single_after_park();
                                    if !resumed {
                                        return Err(self.terminal_fallback().into());
                                    }
                                    if self.world.is_frame_freezing() {
                                        return Err(BridgeErr::Freeze);
                                    }
                                    if reply.is_pending() {
                                        continue;
                                    }
                                    break;
                                }
                                RegisteredPark::Revoked => {
                                    return Err(self.terminal_fallback().into());
                                }
                                RegisteredPark::Immediate(_) | RegisteredPark::Interrupted => {
                                    if self.world.is_frame_freezing()
                                        || (self
                                            .world
                                            .domain
                                            .poll_flags()
                                            .contains(PollFlags::FREEZE)
                                            && !self.world.trigger_window_freeze()
                                            && self.world.trigger_frame_freeze())
                                    {
                                        return Err(BridgeErr::Freeze);
                                    }
                                    break;
                                }
                            }
                        }
                        if matches!(reply.take(), Some(temen_kernel::SvcReply::Ok(_)))
                            && kmem.page_prot(pg) == temen_kernel::PageProt::Rw
                        {
                            break;
                        }
                        self.world.record_fault_addr(fault_addr);
                        return Err(Trap::MemoryFault.into());
                    }
                }
            }
        }
        Ok(())
    }
}

/// Construct a fresh [`KernelFiber`] for a thawed Cranelift fiber (`run_thawed_entry`).
pub(crate) fn make_thawed_cranelift_fiber(
    world: &Arc<DomainWorld>,
    func_idx: u32,
    arg0: i64,
    durable_shadow_base: u64,
) -> Option<KernelFiber> {
    let img = world.image();
    let compiled = match img.engine {
        Engine::Cranelift(ref c) => Arc::clone(c),
        Engine::Bytecode(_) => return None,
    };
    let kmem = Arc::clone(img.kernel_mem.as_ref()?);
    let fn_table = world.kernel_fn_table();
    let (entry_compiled, entry_func, entry_got) = if let Some(ref tbl) = fn_table {
        tbl.resolve_slot_with_got(func_idx).unwrap_or((
            Arc::clone(&compiled),
            func_idx,
            KernelGotHandle::NULL,
        ))
    } else {
        (compiled, func_idx, KernelGotHandle::NULL)
    };
    let bridge: Arc<dyn KernelBridge> = Arc::new(CraneliftBridge::new(Arc::clone(world)));
    KernelFiber::try_new_with_table(
        entry_compiled,
        entry_func,
        arg0,
        kmem,
        world.domain.poll_word(),
        durable_shadow_base,
        fn_table,
        entry_got,
        bridge,
    )
    .ok()
}

/// Pre-rewind a thawed Cranelift fiber whose durable shadow slot contains unwound frames so it
/// reconstructs its native stack and re-parks at its `suspend` point before the guest calls
/// `cont.resume` (matching `temen-durable`'s `SuspendKind::Yield` re-issue protocol).
pub(crate) fn pre_rewind_thawed_cranelift_fiber(
    world: &Arc<DomainWorld>,
    ctx: ContextId,
    durable_slot: u32,
    kf: &mut KernelFiber,
) -> bool {
    let mut fuel = world.make_fuel_cell();
    let mut tls = 0i64;
    let needs_carrier = CARRIER.with(|c| c.borrow().is_none());
    let _carrier_guard = if needs_carrier {
        Some(install_carrier(
            CarrierId(0),
            ctx,
            ContextKind::GuestFiber,
            Some(durable_slot),
            None,
            None,
        ))
    } else {
        push_fiber_ctx(ctx, Some(durable_slot));
        None
    };
    let _fiber_guard = (!needs_carrier).then(|| FiberCtxGuard);
    let suspended = matches!(
        kf.resume(0, &mut fuel, &mut tls),
        KernelFiberStep::Suspended(_)
    );
    world.refund_fuel(&mut fuel);
    suspended
}

/// Unwind any suspended or parked Cranelift fibers prior to snapshot capture — capturing canonical
/// `FrameSnap` continuations when `world.is_frame_freezing()` (`#3319`) or spilling into durable
/// shadow slots when `STATE_UNWINDING` (`#1835`).
fn unwind_live_cranelift_fibers_for_freeze(world: &Arc<DomainWorld>) {
    if world.is_frame_freezing() && world.domain.shadow_arena().is_none() {
        let Some((base_code, bc_fn_table)) = world.thaw_bytecode_code_and_table() else {
            return;
        };
        let already: std::collections::HashSet<u32> = world
            .captured_frames
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter_map(|cf| match cf.kind {
                ContextFramesKind::Fiber(s) => Some(s),
                _ => None,
            })
            .collect();
        let mut to_unwind: Vec<(ContextId, u32, KernelFiber)> = Vec::new();
        {
            let mut fibers = world.fibers.lock().unwrap_or_else(|e| e.into_inner());
            for (&ctx, rec) in fibers.iter_mut() {
                let fslot = temen_ir::handles::slot_of(rec.handle as i32) as u32;
                if already.contains(&fslot) {
                    continue;
                }
                if let Some(ref fexec) = rec.exec {
                    if let Ok(cf) =
                        fexec.capture_frames(&base_code, ContextFramesKind::Fiber(fslot))
                    {
                        world.push_captured_frame(cf);
                    }
                    continue;
                }
                if !rec.started {
                    let fe_opt = if let Some(ref tbl) = bc_fn_table {
                        tbl.resolve_slot(rec.func_idx).and_then(|(uc, uid, fidx)| {
                            if uid == 0 && !tbl.is_linked() {
                                ExecState::new_fiber_entry(&base_code, fidx, rec.arg0).ok()
                            } else {
                                ExecState::new_unit_fiber_entry(uc, uid, fidx, rec.arg0).ok()
                            }
                        })
                    } else {
                        ExecState::new_fiber_entry(&base_code, rec.func_idx, rec.arg0).ok()
                    };
                    if let Some(fe) = fe_opt {
                        if let Ok(cf) =
                            fe.capture_frames(&base_code, ContextFramesKind::Fiber(fslot))
                        {
                            world.push_captured_frame(cf);
                        }
                    }
                    continue;
                }
                if let Some(kf) = rec.kfiber.take() {
                    to_unwind.push((ctx, fslot, kf));
                }
            }
        }
        for (ctx, fslot, mut kf) in to_unwind {
            let mut fuel = FuelCell::unlimited();
            let mut tls = 0i64;
            push_fiber_ctx(ctx, None);
            let _guard = FiberCtxGuard;
            match kf.resume(0, &mut fuel, &mut tls) {
                KernelFiberStep::Frozen(captured) => {
                    if let Ok(snap) = world.finalize_cranelift_frames(
                        captured,
                        ContextFramesKind::Fiber(fslot),
                        true,
                        None,
                    ) {
                        world.push_captured_frame(snap);
                    }
                }
                KernelFiberStep::Trapped(t) => {
                    world.finish_domain(ContextExit::Trapped(t));
                    return;
                }
                _ => {}
            }
        }
        return;
    }

    let Some(shadow) = world.domain.shadow_arena() else {
        return;
    };
    let Some(mem) = world.guest_mem_arc() else {
        return;
    };
    let to_unwind: Vec<(ContextId, u32, bool, KernelFiber)> = {
        let mut fibers = world.fibers.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        for (&ctx, rec) in fibers.iter_mut() {
            if !rec.started {
                continue;
            }
            let Some(slot) = rec.durable_slot else {
                continue;
            };
            let sp = crate::durable::read_shadow_sp(mem.as_ref(), shadow, slot as usize);
            if sp != shadow.frame_base(slot as usize) {
                if !temen_ir::thaw::extent_fits(shadow, slot as usize, sp) {
                    drop(fibers);
                    world.finish_domain(ContextExit::Trapped(Trap::Unreachable));
                    return;
                }
                continue;
            }
            let was_parked = rec.parked.is_some();
            if let Some(kf) = rec.kfiber.take() {
                out.push((ctx, slot, was_parked, kf));
            }
        }
        out
    };
    for (ctx, slot, was_parked, mut kf) in to_unwind {
        let arg = if was_parked {
            i64::from(temen_ir::durable_abi::WAIT_FROZEN)
        } else {
            0
        };
        let mut fuel = FuelCell::unlimited();
        let mut tls = 0i64;
        push_fiber_ctx(ctx, Some(slot));
        let _guard = FiberCtxGuard;
        match kf.resume(arg, &mut fuel, &mut tls) {
            KernelFiberStep::Trapped(t) => {
                world.finish_domain(ContextExit::Trapped(t));
                return;
            }
            KernelFiberStep::Complete(_) => {
                let sp = crate::durable::read_shadow_sp(mem.as_ref(), shadow, slot as usize);
                if !temen_ir::thaw::extent_fits(shadow, slot as usize, sp) {
                    world.finish_domain(ContextExit::Trapped(Trap::Unreachable));
                    return;
                }
            }
            _ => {}
        }
    }
}

/// Run an inline function on `Engine::Cranelift` (animated/pure offer, live self-call, or
/// `ServeHandler`) using `run_animated_entry` (zero nested `sigsetjmp` inside `KernelFiber`,
/// `#3158`; nested hardware guard on OS thread stacks, `#3167`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cranelift_inline(
    target_world: &Arc<DomainWorld>,
    fuel_world: &Arc<DomainWorld>,
    func_idx: u32,
    args: &[i64],
    fuel: &mut FuelCell,
    tls: &mut i64,
    single_busy: Option<&Arc<AtomicBool>>,
    ctx_kind: ContextKind,
    durable_slot: Option<u32>,
) -> Result<Vec<i64>, Trap> {
    let img = target_world.image();
    let compiled = match img.engine {
        Engine::Cranelift(ref c) => c,
        Engine::Bytecode(_) => unreachable!(),
    };
    let kmem = img
        .kernel_mem
        .as_ref()
        .expect("Engine::Cranelift initializes KernelMemory");
    let bridge: Arc<dyn KernelBridge> =
        if Arc::ptr_eq(target_world, fuel_world) && single_busy.is_none() {
            target_world.cached_kernel_bridge()
        } else {
            Arc::new(CraneliftBridge::new_with(
                Arc::clone(target_world),
                Arc::clone(fuel_world),
                single_busy.cloned(),
                None,
                Arc::new(AtomicBool::new(false)),
            ))
        };
    let pushed_serve = matches!(ctx_kind, ContextKind::ServeHandler(_));
    if pushed_serve {
        let (ctx, _) = current_ctx_and_kind();
        push_ctx(ctx, ctx_kind, durable_slot);
    }
    let _serve_guard = pushed_serve.then(|| FiberCtxGuard);
    let shadow_base = target_world.durable_shadow_base(durable_slot);
    let fn_table = target_world.kernel_fn_table();
    compiled.run_animated_entry_with_table(
        func_idx,
        args,
        kmem,
        target_world.domain.poll_word(),
        fuel,
        tls,
        shadow_base,
        fn_table.as_deref(),
        bridge,
    )
}

/// Outcome of a guest-initiated live-offer call into a **held** domain (`#2695`).
pub(crate) enum HeldGuestOutcome {
    /// Handler returned normally with these result words.
    Returned(Vec<i64>),
    /// Held target domain ended (either before or during the call) -> caller receives `CAP_REVOKED`.
    TargetEnded,
    /// Calling domain was killed/ended while parked inside the held target -> caller unwinds.
    CallerUnwind,
}

struct HeldActiveGuard(Arc<HeldGate>);

impl Drop for HeldActiveGuard {
    fn drop(&mut self) {
        if self.0.active_calls.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.notify_all();
        }
    }
}

struct HeldBusyGuard {
    gate: Arc<HeldGate>,
    owns_busy: Arc<AtomicBool>,
}

impl Drop for HeldBusyGuard {
    fn drop(&mut self) {
        if self.owns_busy.swap(false, Ordering::AcqRel) {
            self.gate.release_busy();
        }
    }
}

struct HeldTargetTrackGuard {
    caller: Arc<DomainWorld>,
    parent_dom: temen_kernel::DomainId,
    ctx: ContextId,
}

impl Drop for HeldTargetTrackGuard {
    fn drop(&mut self) {
        let mut v = self
            .caller
            .active_held_targets
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = v
            .iter()
            .position(|(d, c, _)| *d == self.parent_dom && *c == self.ctx)
        {
            v.swap_remove(pos);
        }
    }
}

/// Run an external embedder activation (`DomainSession::call_held`) on `Engine::Cranelift`
/// directly on the caller's thread, burning caller-lent `fuel_loan` and serializing through the
/// domain's shared [`HeldGate`].
pub(crate) fn run_cranelift_held_activation(
    world: &Arc<DomainWorld>,
    func_idx: u32,
    args: &[i64],
    fuel_loan: &mut u64,
) -> crate::HeldCallOutcome {
    let _flush_guard = DeferredHandoffFlushGuard(&world.waits);
    let Some(gate) = world.held.clone() else {
        return crate::HeldCallOutcome::Failed(temen_ir::errno::EINVAL);
    };
    gate.active_calls.fetch_add(1, Ordering::AcqRel);
    let _active_guard = HeldActiveGuard(Arc::clone(&gate));

    if !gate.acquire_busy(world, None) {
        return crate::HeldCallOutcome::Failed(temen_ir::errno::EBADF);
    }
    let owns_busy = Arc::new(AtomicBool::new(true));
    let _busy_guard = HeldBusyGuard {
        gate: Arc::clone(&gate),
        owns_busy: Arc::clone(&owns_busy),
    };
    let _held_dom_guard = ActiveHeldDomainGuard::enter(world.domain.id, Arc::clone(&owns_busy));

    let ctx = world.domain.register_context(ContextKind::Thread, None);
    let cid = CarrierId(world.next_carrier.fetch_add(1, Ordering::Relaxed));
    let _carrier_guard = install_carrier(cid, ctx, ContextKind::Thread, None, None, None);

    let finite_loan = *fuel_loan != u64::MAX;
    let mut fuel = if finite_loan {
        // #3138: a held activation's own entry prologue is free (matching the tree-walk oracle),
        // while `kernel_engine` charges 1 unit at every function prologue.
        FuelCell::metered(fuel_loan.saturating_add(1))
    } else {
        FuelCell::unlimited()
    };
    let _loan_guard = ExternalFuelLoanGuard::enter(finite_loan);
    let mut tls = gate.root_tls.load(Ordering::Acquire);

    let (compiled, kmem) = {
        let img = world.image();
        let compiled = match img.engine {
            Engine::Cranelift(ref c) => Arc::clone(c),
            Engine::Bytecode(_) => unreachable!(),
        };
        let kmem = Arc::clone(
            img.kernel_mem
                .as_ref()
                .expect("Engine::Cranelift initializes KernelMemory"),
        );
        (compiled, kmem)
    };
    let bridge: Arc<dyn KernelBridge> = Arc::new(CraneliftBridge::new_with(
        Arc::clone(world),
        Arc::clone(world),
        None,
        Some(Arc::clone(&gate)),
        Arc::clone(&owns_busy),
    ));
    let fn_table = world.kernel_fn_table();
    let res = compiled.run_entry_with_table(
        func_idx,
        args,
        &kmem,
        world.domain.poll_word(),
        &mut fuel,
        &mut tls,
        0,
        fn_table.as_deref(),
        KernelGotHandle::NULL,
        bridge,
    );
    world.domain.finish_context(ctx);
    if finite_loan {
        *fuel_loan = fuel.remaining.min(*fuel_loan);
    }

    match res {
        KernelRunOutcome::Returned(vals) => crate::HeldCallOutcome::Results(vals),
        KernelRunOutcome::Trapped(t) => {
            if world.domain.terminal_exit().is_none() {
                world.finish_domain(ContextExit::Trapped(t));
            }
            crate::HeldCallOutcome::Failed(temen_ir::errno::EBADF)
        }
        KernelRunOutcome::HostUnwind | KernelRunOutcome::Frozen(_) => {
            if world.domain.terminal_exit().is_none() {
                let exit = if finite_loan && fuel.remaining == 0 {
                    ContextExit::Trapped(Trap::OutOfFuel)
                } else {
                    ContextExit::Trapped(Trap::ThreadFault)
                };
                world.finish_domain(exit);
            }
            crate::HeldCallOutcome::Failed(temen_ir::errno::EBADF)
        }
    }
}

/// Run a guest-initiated `CapKind::LiveOffer` call into a **held** `target_world` on the caller's
/// thread (`#2695`). Supports cross-domain child-to-parent calls and background-thread self-calls
/// (waiting for `rested` + acquiring `HeldGate::busy`), nested re-entrant self-calls inside an
/// existing activation (inheriting the enclosing activation's `HeldGate::busy`), and self-calls
/// during `entry` before the domain rests.
pub(crate) fn run_cranelift_held_from_guest(
    target_world: &Arc<DomainWorld>,
    caller_world: &Arc<DomainWorld>,
    func_idx: u32,
    args: &[i64],
    fuel: &mut FuelCell,
) -> HeldGuestOutcome {
    let Some(gate) = target_world.held.clone() else {
        return HeldGuestOutcome::TargetEnded;
    };
    let is_self = target_world.domain.id == caller_world.domain.id;
    let enclosing_owns_busy = held_activation_owns_busy(target_world.domain.id);
    let in_gate = enclosing_owns_busy.is_some();
    let in_entry = is_self && !gate.rested.load(Ordering::Acquire);
    let need_acquire = !in_gate && !in_entry;

    let _active_guard;
    let _track_guard;
    let _ctx_guard;
    let _busy_guard;
    let _held_dom_guard;
    let target_ctx;
    // Share the enclosing activation's `owns_busy` flag on nested synchronous self-calls so
    // parking inside a nested call temporarily releases/reacquires the outer gate without
    // double-releasing it on unwind (`#3164`).
    let owns_busy = enclosing_owns_busy.unwrap_or_else(|| Arc::new(AtomicBool::new(need_acquire)));

    if need_acquire {
        gate.active_calls.fetch_add(1, Ordering::AcqRel);
        _active_guard = Some(HeldActiveGuard(Arc::clone(&gate)));

        let ctx = target_world
            .domain
            .register_context(ContextKind::Thread, None);
        target_ctx = Some(ctx);
        if !is_self {
            caller_world
                .active_held_targets
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((target_world.domain.id, ctx, Arc::clone(&gate)));
            _track_guard = Some(HeldTargetTrackGuard {
                caller: Arc::clone(caller_world),
                parent_dom: target_world.domain.id,
                ctx,
            });
        } else {
            _track_guard = None;
        }

        let caller_opt = (!is_self).then_some(caller_world.as_ref());
        if !gate.acquire_busy(target_world, caller_opt) {
            target_world.domain.finish_context(ctx);
            return if !is_self && caller_world.domain.terminal_exit().is_some() {
                HeldGuestOutcome::CallerUnwind
            } else {
                HeldGuestOutcome::TargetEnded
            };
        }
        _busy_guard = Some(HeldBusyGuard {
            gate: Arc::clone(&gate),
            owns_busy: Arc::clone(&owns_busy),
        });
        _held_dom_guard = Some(ActiveHeldDomainGuard::enter(
            target_world.domain.id,
            Arc::clone(&owns_busy),
        ));
        push_ctx(ctx, ContextKind::Thread, None);
        _ctx_guard = Some(FiberCtxGuard);
    } else {
        _active_guard = None;
        _track_guard = None;
        _ctx_guard = None;
        _busy_guard = None;
        _held_dom_guard = None;
        target_ctx = None;
    }

    let (compiled, kmem) = {
        let img = target_world.image();
        let compiled = match img.engine {
            Engine::Cranelift(ref c) => Arc::clone(c),
            Engine::Bytecode(_) => unreachable!(),
        };
        let kmem = Arc::clone(
            img.kernel_mem
                .as_ref()
                .expect("Engine::Cranelift initializes KernelMemory"),
        );
        (compiled, kmem)
    };
    let bridge: Arc<dyn KernelBridge> = Arc::new(CraneliftBridge::new_with(
        Arc::clone(target_world),
        Arc::clone(caller_world),
        None,
        if in_entry {
            None
        } else {
            Some(Arc::clone(&gate))
        },
        Arc::clone(&owns_busy),
    ));
    let mut tls = gate.root_tls.load(Ordering::Acquire);
    let fn_table = target_world.kernel_fn_table();
    // #3138: nested held activation's entry prologue is free, matching the tree-walk oracle.
    let pre_fuel = fuel.remaining;
    let credited = fuel.remaining != u64::MAX;
    if credited {
        fuel.remaining = fuel.remaining.saturating_add(1);
    }
    let res = compiled.run_animated_entry_with_table(
        func_idx,
        args,
        &kmem,
        target_world.domain.poll_word(),
        fuel,
        &mut tls,
        0,
        fn_table.as_deref(),
        bridge,
    );
    if credited {
        fuel.remaining = fuel.remaining.min(pre_fuel);
    }
    if let Some(ctx) = target_ctx {
        target_world.domain.finish_context(ctx);
    }
    match res {
        Ok(vals) => HeldGuestOutcome::Returned(vals),
        Err(t) => {
            if !is_self && caller_world.domain.terminal_exit().is_some() {
                return HeldGuestOutcome::CallerUnwind;
            }
            if target_world.domain.terminal_exit().is_none() {
                target_world.finish_domain(ContextExit::Trapped(t));
            }
            HeldGuestOutcome::TargetEnded
        }
    }
}

/// Run a deferred `GuestFiber` call into a held domain on a fresh tracked OS thread so the fiber
/// parks cleanly (`FIBER_PARKED`) until the enclosing held activation releases `HeldGate::busy`
/// (`#3164`).
pub(crate) fn run_cranelift_held_deferred_from_fiber(
    target_world: &Arc<DomainWorld>,
    caller_world: &Arc<DomainWorld>,
    func_idx: u32,
    args: &[i64],
) -> HeldGuestOutcome {
    let cid = CarrierId(target_world.next_carrier.fetch_add(1, Ordering::Relaxed));
    let _carrier_guard = install_carrier(cid, ContextId(0), ContextKind::Thread, None, None, None);
    let mut fuel = target_world.make_fuel_cell();
    let out = run_cranelift_held_from_guest(target_world, caller_world, func_idx, args, &mut fuel);
    target_world.refund_fuel(&mut fuel);
    out
}

/// §12a Cranelift serve loop (`svc.poll` / `svc.wait`): runs each `ServeHandler` on its own
/// guard-paged [`KernelFiber`] (`KernelFiber::try_new_serve`) sharing `carrier_tls` with the
/// serving vCPU, parking individual handlers in `world.parked_serve_handlers[carrier_id]` so the
/// serve loop can continue serving other requests (including self-calls, `#2742`) and revoke any
/// carrier-owned parked handlers at once when the serving vCPU returns or traps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cranelift_serve(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    caller_ctx: ContextId,
    caller_kind: ContextKind,
    wait: bool,
    timeout_ns: Option<i64>,
    fuel: &mut FuelCell,
    carrier_tls: &mut i64,
) -> CapOutcome {
    if matches!(caller_kind, ContextKind::ServeHandler(_)) {
        return CapOutcome::Ready(vec![temen_ir::errno::EINVAL]);
    }
    let overall_deadline =
        timeout_ns.and_then(|ns| (ns > 0).then(|| world.runtime.deadline_after(ns as u64)));
    let mut served = 0i64;

    loop {
        let handoff_n = world.serve.take_handoff_served();
        if handoff_n > 0 {
            served = served.saturating_add(handoff_n.min(i64::MAX as u64) as i64);
        }
        // 1. Resume any ready parked `ServeHandler` owned by this carrier.
        let ready_handler = {
            let mut map = world
                .parked_serve_handlers
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut found = None;
            if let Some(list) = map.get_mut(&carrier_id) {
                let mut i = 0;
                while i < list.len() {
                    let reason = if let Some(r) = list[i].slot.poll() {
                        Some(r)
                    } else if list[i]
                        .deadline
                        .is_some_and(|dl| world.runtime.deadline_remaining(dl).is_zero())
                    {
                        if world
                            .waits
                            .cancel(list[i].key, list[i].handler_ctx, WakeReason::Timeout)
                        {
                            Some(WakeReason::Timeout)
                        } else {
                            Some(list[i].slot.poll().unwrap_or(WakeReason::Timeout))
                        }
                    } else {
                        None
                    };
                    if let Some(r) = reason {
                        found = Some((list.remove(i), r));
                        break;
                    }
                    i += 1;
                }
            }
            found
        };

        if let Some((h, reason)) = ready_handler {
            let wake_val = if h.reexec_on_wake {
                0i64
            } else if matches!(reason, WakeReason::Paused) {
                i64::MIN
            } else {
                match wake_to_futex_status(reason) {
                    Ok(status) => i64::from(status),
                    Err(t) => {
                        drop(h.kfiber);
                        return crate::powerbox::finish_serve_request(
                            world,
                            &h.req,
                            h.func_idx,
                            h.handler_ctx,
                            h.durable_slot,
                            *carrier_tls,
                            crate::driver::InlineOutcome::Trapped(t),
                        );
                    }
                }
            };
            let _ctx_guard = {
                push_ctx(
                    h.handler_ctx,
                    ContextKind::ServeHandler(h.req.call_id),
                    h.durable_slot,
                );
                FiberCtxGuard
            };
            let (opt_kf, step, vals) = h.kfiber.resume_serve_owned(wake_val, fuel, carrier_tls);
            drop(_ctx_guard);
            match step {
                KernelFiberStep::Complete(_) => {
                    match crate::powerbox::finish_serve_request(
                        world,
                        &h.req,
                        h.func_idx,
                        h.handler_ctx,
                        h.durable_slot,
                        *carrier_tls,
                        crate::driver::InlineOutcome::Returned(vals),
                    ) {
                        CapOutcome::Ready(ref v) if v.as_slice() == [1] => served += 1,
                        CapOutcome::Ready(v) if v.as_slice() == [0] => {
                            return CapOutcome::Ready(v);
                        }
                        other => return other,
                    }
                }
                KernelFiberStep::Trapped(t) => {
                    return crate::powerbox::finish_serve_request(
                        world,
                        &h.req,
                        h.func_idx,
                        h.handler_ctx,
                        h.durable_slot,
                        *carrier_tls,
                        crate::driver::InlineOutcome::Trapped(t),
                    );
                }
                KernelFiberStep::Parked => {
                    let Some(kf) = opt_kf else {
                        return CapOutcome::Trap(Trap::FiberFault);
                    };
                    let Some((key, slot, deadline, reexec_on_wake)) =
                        PENDING_SERVE_PARK.with(|c| c.borrow_mut().take())
                    else {
                        return CapOutcome::Trap(Trap::FiberFault);
                    };
                    world
                        .parked_serve_handlers
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .entry(carrier_id)
                        .or_default()
                        .push(ParkedServeHandler {
                            req: h.req,
                            func_idx: h.func_idx,
                            handler_ctx: h.handler_ctx,
                            durable_slot: h.durable_slot,
                            kfiber: kf,
                            key,
                            slot,
                            deadline,
                            reexec_on_wake,
                        });
                }
                KernelFiberStep::Suspended(_) | KernelFiberStep::Frozen(_) => {
                    return crate::powerbox::finish_serve_request(
                        world,
                        &h.req,
                        h.func_idx,
                        h.handler_ctx,
                        h.durable_slot,
                        *carrier_tls,
                        crate::driver::InlineOutcome::Trapped(Trap::FiberFault),
                    );
                }
            }
            continue;
        }

        // 2. Pop the next queued `SvcRequest` from the inbox (unless a freeze is already unwinding,
        //    in which case leave queued dispatches unconsumed so `SvcServe` re-issues on thaw).
        if crate::durable::is_window_unwinding(world) {
            return CapOutcome::Ready(vec![0]);
        }
        match world.serve.try_pop() {
            Ok(Some(req)) => {
                let (req, func_idx, handler_ctx, durable_slot) =
                    match crate::powerbox::start_serve_request(world, req) {
                        Ok(started) => started,
                        Err(crate::powerbox::StartServeErr::Skipped) => continue,
                        Err(crate::powerbox::StartServeErr::Outcome(CapOutcome::Ready(v))) => {
                            return CapOutcome::Ready(if served > 0 { vec![served] } else { v });
                        }
                        Err(crate::powerbox::StartServeErr::Outcome(other)) => return other,
                    };
                let img = world.image();
                let compiled = match img.engine {
                    Engine::Cranelift(ref c) => Arc::clone(c),
                    Engine::Bytecode(_) => unreachable!(),
                };
                let kmem = Arc::clone(
                    img.kernel_mem
                        .as_ref()
                        .expect("Engine::Cranelift initializes KernelMemory"),
                );
                drop(img);
                let fn_table = world.kernel_fn_table();
                let shadow_base = world.durable_shadow_base(durable_slot);
                let bridge = world.cached_kernel_bridge();
                let kfiber = match KernelFiber::try_new_serve(
                    compiled,
                    func_idx,
                    req.args.clone(),
                    kmem,
                    world.domain.poll_word(),
                    shadow_base,
                    fn_table,
                    bridge,
                ) {
                    Ok(kf) => kf,
                    Err(t) => {
                        return crate::powerbox::finish_serve_request(
                            world,
                            &req,
                            func_idx,
                            handler_ctx,
                            durable_slot,
                            *carrier_tls,
                            crate::driver::InlineOutcome::Trapped(t),
                        );
                    }
                };
                let _ctx_guard = {
                    push_ctx(
                        handler_ctx,
                        ContextKind::ServeHandler(req.call_id),
                        durable_slot,
                    );
                    FiberCtxGuard
                };
                let (opt_kf, step, vals) = kfiber.resume_serve_owned(0, fuel, carrier_tls);
                drop(_ctx_guard);
                match step {
                    KernelFiberStep::Complete(_) => {
                        match crate::powerbox::finish_serve_request(
                            world,
                            &req,
                            func_idx,
                            handler_ctx,
                            durable_slot,
                            *carrier_tls,
                            crate::driver::InlineOutcome::Returned(vals),
                        ) {
                            CapOutcome::Ready(ref v) if v.as_slice() == [1] => served += 1,
                            CapOutcome::Ready(v) if v.as_slice() == [0] => {
                                return CapOutcome::Ready(v);
                            }
                            other => return other,
                        }
                    }
                    KernelFiberStep::Trapped(t) => {
                        return crate::powerbox::finish_serve_request(
                            world,
                            &req,
                            func_idx,
                            handler_ctx,
                            durable_slot,
                            *carrier_tls,
                            crate::driver::InlineOutcome::Trapped(t),
                        );
                    }
                    KernelFiberStep::Parked => {
                        let Some(kf) = opt_kf else {
                            return CapOutcome::Trap(Trap::FiberFault);
                        };
                        let Some((key, slot, deadline, reexec_on_wake)) =
                            PENDING_SERVE_PARK.with(|c| c.borrow_mut().take())
                        else {
                            return CapOutcome::Trap(Trap::FiberFault);
                        };
                        world
                            .parked_serve_handlers
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .entry(carrier_id)
                            .or_default()
                            .push(ParkedServeHandler {
                                req,
                                func_idx,
                                handler_ctx,
                                durable_slot,
                                kfiber: kf,
                                key,
                                slot,
                                deadline,
                                reexec_on_wake,
                            });
                    }
                    KernelFiberStep::Suspended(_) | KernelFiberStep::Frozen(_) => {
                        return crate::powerbox::finish_serve_request(
                            world,
                            &req,
                            func_idx,
                            handler_ctx,
                            durable_slot,
                            *carrier_tls,
                            crate::driver::InlineOutcome::Trapped(Trap::FiberFault),
                        );
                    }
                }
                continue;
            }
            Err(e) => {
                return CapOutcome::Ready(vec![if served > 0 { served } else { e }]);
            }
            Ok(None) => {
                if !wait || served > 0 {
                    return CapOutcome::Ready(vec![served]);
                }
                if timeout_ns == Some(0)
                    || overall_deadline
                        .is_some_and(|dl| world.runtime.deadline_remaining(dl).is_zero())
                    || world.serve.take_client_gone()
                {
                    return CapOutcome::Ready(vec![0]);
                }
                let has_parked = world
                    .parked_serve_handlers
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&carrier_id)
                    .is_some_and(|v| !v.is_empty());
                if !has_parked && overall_deadline.is_none() {
                    // Delegate untimed empty wait to `CraneliftBridge::cap_call`'s park path
                    // (preserves GuestFiber `FIBER_PARKED`, upcall interrupts, pause/freeze, and
                    // `wait_slot_untimed` deadlock detection with zero duplication).
                    let key = WaitKey::Object(world.serve.inbox_waitable());
                    world.runtime.register_wait_check(
                        key,
                        crate::powerbox::WaitCheck::ServeInbox(Arc::clone(&world.serve)),
                    );
                    return CapOutcome::Park {
                        key,
                        deadline: None,
                        interruptible: true,
                    };
                }
                let pf = world.domain.poll_flags();
                if pf.contains(PollFlags::ENDED) || pf.contains(PollFlags::KILL) {
                    let trap = match world.domain.terminal_exit() {
                        Some(ContextExit::Trapped(t)) => t,
                        Some(ContextExit::Exited(c)) => Trap::Exit(c),
                        _ => Trap::Killed,
                    };
                    return CapOutcome::Trap(trap);
                }
                if pf.contains(PollFlags::PAUSED) {
                    release_carrier_lane();
                    let resumed = world.domain.wait_while_paused();
                    if !reacquire_carrier_lane(|| {
                        let p = world.domain.poll_flags();
                        p.contains(PollFlags::ENDED) || p.contains(PollFlags::KILL)
                    }) || !resumed
                    {
                        return CapOutcome::Trap(Trap::Killed);
                    }
                    continue;
                }
                crate::powerbox::flush_carrier_deferred_handoffs(&world.waits);
                let epoch = world.runtime.doorbell_epoch();
                let inbox_key = WaitKey::Object(world.serve.inbox_waitable());
                let spec = WaiterSpec {
                    domain: world.domain.id,
                    ctx: caller_ctx,
                    kind: ContextKind::Thread,
                    interruptible: true,
                };
                let registered = world.waits.register_object_checked(
                    inbox_key,
                    spec,
                    || {
                        let p = world.domain.poll_flags();
                        if !p.is_empty() || !world.serve.should_wait_inbox() {
                            return false;
                        }
                        let map = world
                            .parked_serve_handlers
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        !map.get(&carrier_id)
                            .is_some_and(|v| v.iter().any(|h| h.slot.poll().is_some()))
                    },
                    || world.domain.is_interrupt_pending(),
                );
                if !matches!(registered, RegisteredPark::Parked { .. }) {
                    continue;
                }
                let earliest_rem: Option<std::time::Duration> = {
                    let mut best = overall_deadline.map(|dl| world.runtime.deadline_remaining(dl));
                    let map = world
                        .parked_serve_handlers
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if let Some(list) = map.get(&carrier_id) {
                        for h in list {
                            if let Some(dl) = h.deadline {
                                let rem = world.runtime.deadline_remaining(dl);
                                best = Some(match best {
                                    Some(cur) => cur.min(rem),
                                    None => rem,
                                });
                            }
                        }
                    }
                    best
                };
                if !is_external_fuel_loan() {
                    world.refund_fuel(fuel);
                }
                release_carrier_lane();
                let wait_res = match earliest_rem {
                    Some(rem) => {
                        if !rem.is_zero() {
                            world.runtime.wait_doorbell_timeout(epoch, rem);
                        }
                        Ok(())
                    }
                    None => world.runtime.wait_doorbell_untimed_checked(epoch, || {
                        world.can_detect_parallel_deadlock()
                    }),
                };
                let _ = world.waits.cancel(inbox_key, caller_ctx, WakeReason::Ready);
                if !reacquire_carrier_lane(|| {
                    let p = world.domain.poll_flags();
                    p.contains(PollFlags::ENDED) || p.contains(PollFlags::KILL)
                }) {
                    return CapOutcome::Trap(Trap::Killed);
                }
                if !is_external_fuel_loan() {
                    let _ = world.draw_fuel(fuel);
                }
                if let Err(t) = wait_res {
                    return CapOutcome::Trap(t);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_cranelift_thread_ex(
    world: Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    slot: u16,
    unit_id: u32,
    func_idx: u32,
    arg0: i64,
    arg1: i64,
    mut tls: i64,
    durable_shadow_base: u64,
    lane_guard: Option<LaneGuard>,
    initial_fuel: Option<FuelCell>,
) {
    let img = world.image();
    let base_compiled = match img.engine {
        Engine::Cranelift(ref c) => Arc::clone(c),
        Engine::Bytecode(_) => unreachable!(),
    };
    let kmem = Arc::clone(
        img.kernel_mem
            .as_ref()
            .expect("Engine::Cranelift initializes KernelMemory"),
    );
    drop(img);
    let fn_table = world.kernel_fn_table();
    let (compiled, resolved_func, entry_got) =
        if unit_id == temen_jit::kernel_engine::PIC_SLOT_UNIT_ID {
            match fn_table
                .as_ref()
                .and_then(|tbl| tbl.resolve_slot_with_got(func_idx))
            {
                Some(triple) => triple,
                None => {
                    drop(lane_guard);
                    world.finish_thread(ctx, slot, ContextExit::Trapped(Trap::ThreadFault));
                    return;
                }
            }
        } else if unit_id == 0 {
            (base_compiled, func_idx, KernelGotHandle::NULL)
        } else {
            match world.cranelift_jit_unit(unit_id) {
                Some(u) => {
                    let g = fn_table
                        .as_ref()
                        .map_or(KernelGotHandle::NULL, |t| t.unit_got(unit_id));
                    (u, func_idx, g)
                }
                None => {
                    drop(lane_guard);
                    world.finish_thread(ctx, slot, ContextExit::Trapped(Trap::ThreadFault));
                    return;
                }
            }
        };
    let durable_slot = world.domain.shadow_arena().and_then(|sh| {
        if durable_shadow_base >= sh.base {
            Some(((durable_shadow_base - sh.base) / sh.stride) as u32)
        } else {
            None
        }
    });
    let lane_guard = match lane_guard {
        Some(g) => g,
        None => match LaneGuard::acquire_blocking(&world.budgets, world.domain.budget, || {
            world.domain.terminal_exit().is_some()
        }) {
            Some(g) => g,
            None => {
                let exit = world
                    .domain
                    .terminal_exit()
                    .unwrap_or(ContextExit::Trapped(Trap::ThreadFault));
                world.finish_thread(ctx, slot, exit);
                return;
            }
        },
    };
    let _guard = install_carrier(
        carrier_id,
        ctx,
        ContextKind::Thread,
        durable_slot,
        Some((Arc::clone(&world.budgets), world.domain.budget)),
        Some(lane_guard),
    );
    let mut fuel = initial_fuel.unwrap_or_else(|| world.make_fuel_cell());
    let bridge: Arc<dyn KernelBridge> = Arc::new(CraneliftBridge::new(Arc::clone(&world)));

    let res = compiled.run_entry_with_table(
        resolved_func,
        &[arg0, arg1],
        &kmem,
        world.domain.poll_word(),
        &mut fuel,
        &mut tls,
        durable_shadow_base,
        fn_table.as_deref(),
        entry_got,
        bridge,
    );
    world.refund_fuel(&mut fuel);
    let exit = match res {
        KernelRunOutcome::Returned(vals) => {
            if crate::durable::is_window_unwinding(&world) {
                let _ = world.trigger_window_freeze();
                if let (Some(sh), Some(dslot)) = (world.domain.shadow_arena(), durable_slot) {
                    let sp = crate::durable::read_shadow_sp(kmem.as_ref(), sh, dslot as usize);
                    if !temen_ir::thaw::extent_fits(sh, dslot as usize, sp) {
                        ContextExit::Trapped(Trap::Unreachable)
                    } else {
                        ContextExit::Returned(vals)
                    }
                } else {
                    ContextExit::Returned(vals)
                }
            } else {
                ContextExit::Returned(vals)
            }
        }
        KernelRunOutcome::Frozen(captured) => {
            let _ = world.trigger_frame_freeze();
            let handle = {
                let mut dts = world
                    .durable_threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(rec) = dts.iter_mut().find(|t| t.ctx == ctx) {
                    rec.tls = tls;
                    Some(rec.handle)
                } else {
                    let tbl = world.threads.lock().unwrap_or_else(|e| e.into_inner());
                    tbl.handle_of_slot(slot)
                }
            };
            if let Some(h) = handle {
                match world.finalize_cranelift_frames(
                    captured,
                    ContextFramesKind::Thread(h as u32),
                    false,
                    None,
                ) {
                    Ok(snap) => {
                        world.push_captured_frame(snap);
                        ContextExit::Returned(Vec::new())
                    }
                    Err(_) => ContextExit::Trapped(Trap::OutOfFuel),
                }
            } else {
                ContextExit::Trapped(Trap::OutOfFuel)
            }
        }
        KernelRunOutcome::Trapped(t) => world
            .domain
            .terminal_exit()
            .unwrap_or(ContextExit::Trapped(t)),
        KernelRunOutcome::HostUnwind => world
            .domain
            .terminal_exit()
            .unwrap_or(ContextExit::Trapped(Trap::OutOfFuel)),
    };
    // #2742: revoke any ServeHandlers parked by this serving vCPU at once on vCPU exit.
    world.revoke_carrier_serve_handlers(carrier_id);
    // Release the D66 lane *before* `finish_thread` publishes `rec.exit = Some(...)` so a joiner
    // waking from `thread.join` can immediately re-spawn under an exact lane ceiling (#3214).
    release_carrier_lane();
    world.finish_thread(ctx, slot, exit);
}

/// Resume a thawed `FrameSnap` OS thread on `Engine::Cranelift` (`#3319`).
pub(crate) fn run_cranelift_resumed_thread(
    world: Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    slot: u16,
    mut exec: ExecState,
    mut tls: i64,
    initial_lane: Option<LaneGuard>,
) {
    let _flush_guard = DeferredHandoffFlushGuard(&world.waits);
    let lane_guard = match initial_lane {
        Some(g) => g,
        None => match LaneGuard::acquire_blocking(&world.budgets, world.domain.budget, || {
            world.domain.terminal_exit().is_some()
        }) {
            Some(g) => g,
            None => {
                let exit = world
                    .domain
                    .terminal_exit()
                    .unwrap_or(ContextExit::Trapped(Trap::ThreadFault));
                world.finish_thread(ctx, slot, exit);
                return;
            }
        },
    };
    let _guard = install_carrier(
        carrier_id,
        ctx,
        ContextKind::Thread,
        None,
        Some((Arc::clone(&world.budgets), world.domain.budget)),
        Some(lane_guard),
    );
    let mut fuel = world.make_fuel_cell();
    let bridge = CraneliftBridge::new(Arc::clone(&world));
    let handle = {
        let dts = world
            .durable_threads
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        dts.iter()
            .find(|t| t.ctx == ctx)
            .map(|t| t.handle as u32)
            .unwrap_or(0)
    };
    let outcome = run_cranelift_resumed_exec(
        &world,
        &bridge,
        &mut exec,
        &mut fuel,
        &mut tls,
        ContextFramesKind::Thread(handle),
        false,
    );
    world.refund_fuel(&mut fuel);
    let exit = match outcome {
        ResumedExecOutcome::Finished(exit) => exit,
        ResumedExecOutcome::Frozen(snap) => {
            let _ = world.trigger_frame_freeze();
            {
                let mut dts = world
                    .durable_threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some(rec) = dts.iter_mut().find(|t| t.ctx == ctx) {
                    rec.tls = tls;
                }
            }
            world.push_captured_frame(snap);
            ContextExit::Returned(Vec::new())
        }
        ResumedExecOutcome::FiberSuspended(_)
        | ResumedExecOutcome::FiberParked(_)
        | ResumedExecOutcome::ExecCommitted(_, _) => world
            .domain
            .terminal_exit()
            .unwrap_or(ContextExit::Trapped(Trap::ThreadFault)),
    };
    world.revoke_carrier_serve_handlers(carrier_id);
    release_carrier_lane();
    world.finish_thread(ctx, slot, exit);
}

/// Top-level `Engine::Cranelift` driver entry point invoked by [`crate::driver::run_entry`],
/// §14 spawned child domains, and `pspawn` processes.
pub(crate) fn run_cranelift_entry(
    world: &Arc<DomainWorld>,
    entry_func: u32,
    args: &[i64],
    initial_lane: Option<LaneGuard>,
) -> ContextExit {
    run_cranelift_entry_with_tls(world, entry_func, args, 0, initial_lane)
}

/// Completion policy for [`run_cranelift_entry_inner`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum EntryCompletion {
    /// Root / `pspawn` domain: end the domain on any exit.
    FinishDomain,
    /// §14 child domain: finish via `complete_child_root_with_release` (tearing down children
    /// before releasing the D66 carrier lane, unless unwinding for a durable freeze snapshot).
    CompleteChild,
    /// Persistent `DomainSession` call: keep the domain alive across normal `Returned` exits.
    KeepSessionAlive,
}

/// Like [`run_cranelift_entry`], supplying initial `tls` (used for thawed domains and Cranelift
/// durable `fork()` twins). Loops on [`KernelRunOutcome::HostUnwind`] for transactional `execve`
/// and on `pending_fork` / `pending_clone_caller` (`#3203`, `#2855`, `#3319`).
pub(crate) fn run_cranelift_entry_with_tls(
    world: &Arc<DomainWorld>,
    entry_func: u32,
    args: &[i64],
    initial_tls: i64,
    initial_lane: Option<LaneGuard>,
) -> ContextExit {
    run_cranelift_entry_inner(
        world,
        entry_func,
        args,
        initial_tls,
        EntryCompletion::FinishDomain,
        initial_lane,
        None,
    )
}

/// Resume a thawed or freshly forked `FrameSnap` root on `Engine::Cranelift` (`#3319`).
pub(crate) fn run_cranelift_resumed_entry(
    world: &Arc<DomainWorld>,
    exec: ExecState,
    initial_tls: i64,
    initial_lane: Option<LaneGuard>,
) -> ContextExit {
    run_cranelift_entry_inner(
        world,
        0,
        &[],
        initial_tls,
        EntryCompletion::FinishDomain,
        initial_lane,
        Some(exec),
    )
}

/// Resume a thawed `FrameSnap` §14 child domain root on `Engine::Cranelift` (`#3319`).
pub(crate) fn run_cranelift_resumed_child_entry(
    world: &Arc<DomainWorld>,
    exec: ExecState,
    initial_tls: i64,
    initial_lane: Option<LaneGuard>,
) -> ContextExit {
    run_cranelift_entry_inner(
        world,
        0,
        &[],
        initial_tls,
        EntryCompletion::CompleteChild,
        initial_lane,
        Some(exec),
    )
}

/// Run a §14 child domain's root entry on `Engine::Cranelift`, completing the child (and tearing
/// down its own children) strictly *before* releasing its D66 carrier lane (`#3240`).
pub(crate) fn run_cranelift_child_entry(
    world: &Arc<DomainWorld>,
    entry_func: u32,
    args: &[i64],
    initial_tls: i64,
    initial_lane: Option<LaneGuard>,
) -> ContextExit {
    run_cranelift_entry_inner(
        world,
        entry_func,
        args,
        initial_tls,
        EntryCompletion::CompleteChild,
        initial_lane,
        None,
    )
}

/// Run a single call against a persistent [`crate::DomainSession`] on `Engine::Cranelift`,
/// keeping `world` alive across normal `Returned` exits (`#3204`).
pub(crate) fn run_cranelift_session_call(
    world: &Arc<DomainWorld>,
    entry_func: u32,
    args: &[i64],
    initial_tls: i64,
    initial_lane: Option<LaneGuard>,
) -> ContextExit {
    run_cranelift_entry_inner(
        world,
        entry_func,
        args,
        initial_tls,
        EntryCompletion::KeepSessionAlive,
        initial_lane,
        None,
    )
}

fn finish_cranelift_frame_freeze(world: &Arc<DomainWorld>, tls: i64) -> ContextExit {
    world.propagate_freeze_to_children();
    world
        .waits
        .wake_domain(world.domain.id, WakeReason::Freeze, false);
    release_carrier_lane();
    if world.domain.id == temen_kernel::DomainId(0) {
        world.join_all_subtree_os_threads();
    } else {
        while world.drain_deferred_freeze_threads_nonempty() || world.join_all_os_threads_nonempty()
        {
        }
        world.join_all_os_threads();
    }
    unwind_live_cranelift_fibers_for_freeze(world);
    if let Some(term) = world.domain.terminal_exit() {
        return term;
    }
    world.capture_and_store_snapshot(tls);
    ContextExit::Returned(Vec::new())
}

fn run_cranelift_entry_inner(
    world: &Arc<DomainWorld>,
    entry_func: u32,
    args: &[i64],
    initial_tls: i64,
    completion: EntryCompletion,
    initial_lane: Option<LaneGuard>,
    mut cur_resumed: Option<ExecState>,
) -> ContextExit {
    let _flush_guard = DeferredHandoffFlushGuard(&world.waits);
    let lane_guard = match initial_lane {
        Some(g) => g,
        None => match LaneGuard::acquire_blocking(&world.budgets, world.domain.budget, || {
            world.domain.terminal_exit().is_some()
        }) {
            Some(g) => g,
            None => {
                let exit = world
                    .domain
                    .terminal_exit()
                    .unwrap_or(ContextExit::Trapped(Trap::ThreadFault));
                match completion {
                    EntryCompletion::FinishDomain => world.finish_domain(exit.clone()),
                    EntryCompletion::CompleteChild => {
                        world.complete_child_root(exit.clone());
                        if world.domain.terminal_exit().is_some() {
                            world.join_all_os_threads();
                            world.clear_fibers();
                        }
                    }
                    EntryCompletion::KeepSessionAlive => {}
                }
                return exit;
            }
        },
    };
    let root_slot = world.domain.shadow_arena().map(|_| 0u32);
    let _guard = install_carrier(
        CarrierId(0),
        ContextId(0),
        ContextKind::Root,
        root_slot,
        Some((Arc::clone(&world.budgets), world.domain.budget)),
        Some(lane_guard),
    );
    let mut fuel = world.make_fuel_cell();
    let mut tls = initial_tls;
    let bridge_concrete = Arc::new(CraneliftBridge::new(Arc::clone(world)));
    let bridge: Arc<dyn KernelBridge> = Arc::clone(&bridge_concrete) as Arc<dyn KernelBridge>;
    let mut cur_entry = entry_func;
    let mut cur_args = args.to_vec();

    let root_exit = loop {
        if let Some(mut exec) = cur_resumed.take() {
            match run_cranelift_resumed_exec(
                world,
                &bridge_concrete,
                &mut exec,
                &mut fuel,
                &mut tls,
                ContextFramesKind::Root,
                false,
            ) {
                ResumedExecOutcome::Finished(exit) => break exit,
                ResumedExecOutcome::Frozen(snap) => {
                    *world
                        .frozen_root_tls
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = Some(tls);
                    world.push_captured_frame(snap);
                    break finish_cranelift_frame_freeze(world, tls);
                }
                ResumedExecOutcome::ExecCommitted(next_entry, next_args) => {
                    cur_entry = next_entry;
                    cur_args = next_args;
                    tls = 0;
                    continue;
                }
                ResumedExecOutcome::FiberSuspended(_) | ResumedExecOutcome::FiberParked(_) => {
                    break ContextExit::Trapped(Trap::FiberFault);
                }
            }
        }

        let img = world.image();
        let compiled = match img.engine {
            Engine::Cranelift(ref c) => Arc::clone(c),
            Engine::Bytecode(_) => unreachable!(),
        };
        let kmem = Arc::clone(
            img.kernel_mem
                .as_ref()
                .expect("Engine::Cranelift initializes KernelMemory"),
        );
        drop(img);

        let cur_slot = world.domain.shadow_arena().map(|_| 0u32);
        let shadow_base = world.durable_shadow_base(cur_slot);
        let fn_table = world.kernel_fn_table();
        match compiled.run_entry_with_table(
            cur_entry,
            &cur_args,
            &kmem,
            world.domain.poll_word(),
            &mut fuel,
            &mut tls,
            shadow_base,
            fn_table.as_deref(),
            KernelGotHandle::NULL,
            Arc::clone(&bridge),
        ) {
            KernelRunOutcome::Returned(vals) => {
                // 1. Check if this unwind was triggered by Cranelift durable `fork()` (`#3203`)!
                let pending_fork = world
                    .pending_fork
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                if let Some(plan) = pending_fork {
                    let pid_or_err = execute_fork_cranelift(world, cur_entry, &cur_args, tls, plan);
                    world.reset_freeze_auth();
                    if let Some(shadow) = world.domain.shadow_arena() {
                        let _ = crate::durable::write_freeze_state(
                            kmem.as_ref(),
                            shadow,
                            temen_ir::durable_abi::STATE_NORMAL,
                        );
                        let _ = crate::durable::write_thaw_state(
                            kmem.as_ref(),
                            shadow,
                            0,
                            temen_ir::durable_abi::STATE_REWINDING,
                        );
                        let _ = crate::durable::inject_leaf_reply_mem(
                            kmem.as_ref(),
                            shadow,
                            0,
                            pid_or_err,
                        );
                    }
                    continue;
                }

                // 2. Check if this unwind was a durable freeze snapshot!
                if crate::durable::is_window_unwinding(world) {
                    if let Some(sh) = world.domain.shadow_arena() {
                        let root_sp = crate::durable::read_shadow_sp(kmem.as_ref(), sh, 0);
                        if !temen_ir::thaw::extent_fits(sh, 0, root_sp) {
                            break ContextExit::Trapped(Trap::Unreachable);
                        }
                    }
                    world.propagate_freeze_to_children();
                    world
                        .waits
                        .wake_domain(world.domain.id, WakeReason::Freeze, false);
                    release_carrier_lane();
                    if world.domain.id == temen_kernel::DomainId(0) {
                        world.join_all_subtree_os_threads();
                    } else {
                        while world.drain_deferred_freeze_threads_nonempty()
                            || world.join_all_os_threads_nonempty()
                        {}
                        world.join_all_os_threads();
                    }
                    unwind_live_cranelift_fibers_for_freeze(world);
                    if let Some(term) = world.domain.terminal_exit() {
                        break term;
                    }
                    world.capture_and_store_snapshot(tls);
                    world.capture_and_store_freeze_harvest(tls);
                }
                let mut vals = vals;
                for (v, ty) in vals
                    .iter_mut()
                    .zip(world.image().engine.func_result_types(cur_entry))
                {
                    if ty == temen_ir::ValType::I32 {
                        *v = i64::from(*v as i32);
                    }
                }
                break ContextExit::Returned(vals);
            }
            KernelRunOutcome::Frozen(captured) => {
                match try_handle_pending_fork_or_clone_native(
                    world,
                    tls,
                    None,
                    captured,
                    ContextFramesKind::Root,
                    false,
                ) {
                    NativeFreezeContinuation::Resumed(parent_exec) => {
                        cur_resumed = Some(parent_exec);
                        continue;
                    }
                    NativeFreezeContinuation::Trap(t) => break ContextExit::Trapped(t),
                    NativeFreezeContinuation::NotForkOrClone(captured) => {
                        // Canonical host-captured `FrameSnap` freeze (`#3319`).
                        let Ok(snap) = world.finalize_cranelift_frames(
                            captured,
                            ContextFramesKind::Root,
                            false,
                            None,
                        ) else {
                            break ContextExit::Trapped(Trap::OutOfFuel);
                        };
                        *world
                            .frozen_root_tls
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = Some(tls);
                        world.push_captured_frame(snap);
                        break finish_cranelift_frame_freeze(world, tls);
                    }
                }
            }
            KernelRunOutcome::Trapped(t) => {
                break world
                    .domain
                    .terminal_exit()
                    .unwrap_or(ContextExit::Trapped(t));
            }
            KernelRunOutcome::HostUnwind => {
                let next = world
                    .pending_exec_entry
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take();
                match next {
                    Some((next_entry, next_args)) => {
                        cur_entry = next_entry;
                        cur_args = next_args;
                        tls = 0;
                        continue;
                    }
                    None => {
                        break world
                            .domain
                            .terminal_exit()
                            .unwrap_or(ContextExit::Trapped(Trap::OutOfFuel));
                    }
                }
            }
        }
    };

    world.refund_fuel(&mut fuel);
    world.revoke_carrier_serve_handlers(CarrierId(0));
    match completion {
        EntryCompletion::FinishDomain => {
            // Invariant 6: root completion ends the domain, closes its ServeQueue, tears down all
            // §14 children, releases the D66 lane, notifies any parent joiner, joins sibling OS
            // threads, and drops abandoned fibers (breaking the `DomainWorld -> FiberRecord ->
            // KernelFiber -> CraneliftBridge` cycle).
            world.finish_domain_with_release(root_exit.clone(), release_carrier_lane);
            if world.domain.id == temen_kernel::DomainId(0) {
                world.runtime.shutdown_all_domains();
            }
            world.join_all_os_threads();
            world.clear_fibers();
        }
        EntryCompletion::CompleteChild => {
            if (crate::durable::is_window_unwinding(world) || world.is_frame_freezing())
                && matches!(root_exit, ContextExit::Returned(_))
                && world.domain.terminal_exit().is_none()
                && world.has_unwound_root()
            {
                release_carrier_lane();
            } else {
                world.complete_child_root_with_release(root_exit.clone(), release_carrier_lane);
                if world.domain.terminal_exit().is_some() {
                    world.join_all_os_threads();
                    world.clear_fibers();
                }
            }
        }
        EntryCompletion::KeepSessionAlive => {
            if root_exit.is_domain_terminal() {
                world.finish_domain_with_release(root_exit.clone(), release_carrier_lane);
                if world.domain.id == temen_kernel::DomainId(0) {
                    world.runtime.shutdown_all_domains();
                }
                world.join_all_os_threads();
                world.clear_fibers();
            } else {
                release_carrier_lane();
                if let Some(ref held) = world.held {
                    held.mark_rested(tls);
                }
            }
        }
    }
    world.domain.terminal_exit().unwrap_or(root_exit)
}

/// Outcome of driving a thawed or fork-resumed `ExecState` over live [`KernelMemory`] (`#3319`).
enum ResumedExecOutcome {
    Finished(ContextExit),
    Frozen(ContextFramesSnap),
    ExecCommitted(u32, Vec<i64>),
    FiberSuspended(i64),
    FiberParked(FiberParkInfo),
}

/// Concatenate a thawed bytecode caller frame stack (`exec`) with an inner native Cranelift
/// `TRAP_FREEZE` frame stack (`native`), producing one canonical [`ContextFramesSnap`] for double
/// freeze or fork/clone_caller inside a native re-entry (`#3319`).
fn merge_exec_and_native_frames(
    world: &Arc<DomainWorld>,
    base_code: &temen_bytecode::Code,
    exec: &ExecState,
    native: KernelCapturedFrames,
    kind: ContextFramesKind,
    is_fiber: bool,
    cap_result_override: Option<&[i64]>,
) -> Result<ContextFramesSnap, &'static str> {
    let mut base_snap = exec.capture_frames(base_code, kind)?;
    let native_snap =
        world.finalize_cranelift_frames(native, kind, is_fiber, cap_result_override)?;
    let base_depth = base_snap.frames.len() as u32;
    base_snap.frames.extend(native_snap.frames);
    for d in native_snap.upcall_depths {
        base_snap.upcall_depths.push(base_depth.saturating_add(d));
    }
    base_snap.pending_resume = native_snap.pending_resume;
    Ok(base_snap)
}

enum NativeFreezeContinuation {
    Resumed(ExecState),
    NotForkOrClone(KernelCapturedFrames),
    Trap(Trap),
}

/// Shared handler for pending `fork()` (`CloneDomain`) and server-initiated `self.clone_caller`
/// (`#2855`, `#3319`) after a native Cranelift `TRAP_FREEZE` unwind — used by both
/// `run_cranelift_entry_inner` (`outer = None`) and `Step::TierUp` (`outer = Some(...)`,
/// Invariant #15).
fn try_handle_pending_fork_or_clone_native(
    world: &Arc<DomainWorld>,
    tls: i64,
    outer: Option<&ExecState>,
    captured: KernelCapturedFrames,
    frame_kind: ContextFramesKind,
    is_fiber: bool,
) -> NativeFreezeContinuation {
    let restore = |base_code: &temen_bytecode::Code,
                   bc_fn_table: Option<&temen_bytecode::BytecodeFnTable>,
                   cap: KernelCapturedFrames,
                   reply: i64|
     -> Result<ExecState, ()> {
        let snap = if let Some(outer_exec) = outer {
            merge_exec_and_native_frames(
                world,
                base_code,
                outer_exec,
                cap,
                frame_kind,
                is_fiber,
                Some(&[reply]),
            )
        } else {
            world.finalize_cranelift_frames(cap, frame_kind, is_fiber, Some(&[reply]))
        }
        .map_err(|_| ())?;
        ExecState::restore_frames(
            base_code,
            bc_fn_table,
            &snap,
            temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
        )
        .map_err(|_| ())
    };

    if let Some(plan) = world
        .pending_fork
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        let Some((base_code, bc_fn_table)) = world.thaw_bytecode_code_and_table() else {
            return NativeFreezeContinuation::Trap(Trap::OutOfFuel);
        };
        let Ok(child_exec) = restore(&base_code, bc_fn_table.as_deref(), captured.clone(), 0)
        else {
            return NativeFreezeContinuation::Trap(Trap::OutOfFuel);
        };
        let pid_or_err = execute_fork_cranelift_frames(world, child_exec, tls, plan);
        let Ok(parent_exec) = restore(&base_code, bc_fn_table.as_deref(), captured, pid_or_err)
        else {
            return NativeFreezeContinuation::Trap(Trap::OutOfFuel);
        };
        return NativeFreezeContinuation::Resumed(parent_exec);
    }

    if let Some(plan) = world
        .pending_clone_caller
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
    {
        let Some((base_code, bc_fn_table)) = world.thaw_bytecode_code_and_table() else {
            if let Some(srv) = world.runtime.world_of(plan.server) {
                srv.abandon_serve_twin(plan.twin_domain.0 as i32);
            }
            return NativeFreezeContinuation::Trap(Trap::OutOfFuel);
        };
        let Ok(twin_exec) = restore(
            &base_code,
            bc_fn_table.as_deref(),
            captured.clone(),
            plan.reply_twin,
        ) else {
            if let Some(srv) = world.runtime.world_of(plan.server) {
                srv.abandon_serve_twin(plan.twin_domain.0 as i32);
            }
            return NativeFreezeContinuation::Trap(Trap::OutOfFuel);
        };
        let reply = execute_clone_caller_cranelift(
            world,
            twin_exec,
            tls,
            plan.server,
            plan.twin_domain,
            plan.reply_orig,
        );
        let Ok(parent_exec) = restore(&base_code, bc_fn_table.as_deref(), captured, reply) else {
            return NativeFreezeContinuation::Trap(Trap::OutOfFuel);
        };
        return NativeFreezeContinuation::Resumed(parent_exec);
    }

    NativeFreezeContinuation::NotForkOrClone(captured)
}

/// Drive a thawed or fork-resumed [`ExecState`] directly over `world`'s live mmap'd
/// [`KernelMemory`] (zero copies via [`KernelMemory::with_borrowed_region`]), re-entering native
/// Cranelift immediately on every scalar-signature `Call` / `CallIndirect` via `Step::TierUp`
/// (`Hotness { per_call: 0, window: 0 }`) and delegating all kernel/cap operations to
/// [`CraneliftBridge`] (`#3319`, Invariant #15).
fn run_cranelift_resumed_exec(
    world: &Arc<DomainWorld>,
    bridge: &CraneliftBridge,
    exec: &mut ExecState,
    fuel: &mut FuelCell,
    tls: &mut i64,
    frame_kind: ContextFramesKind,
    is_fiber: bool,
) -> ResumedExecOutcome {
    let Some((base_code, bc_fn_table)) = world.thaw_bytecode_code_and_table() else {
        return ResumedExecOutcome::Finished(ContextExit::Trapped(Trap::OutOfFuel));
    };
    let (compiled, kmem) = {
        let img = world.image();
        let compiled = match img.engine {
            Engine::Cranelift(ref c) => Arc::clone(c),
            Engine::Bytecode(_) => unreachable!(),
        };
        let kmem = Arc::clone(
            img.kernel_mem
                .as_ref()
                .expect("Engine::Cranelift initializes KernelMemory"),
        );
        (compiled, kmem)
    };

    // Re-enter native Cranelift immediately on every scalar-signature `Call` / `CallIndirect`
    // (skip on thawed `GuestFiber`, which executes on the resumer's OS stack rather than a
    // `KernelFiber` coroutine stack, and skip if live `setjmp` checkpoints exist).
    let enable_tierup = !is_fiber && !exec.has_setjmps();
    if enable_tierup {
        let eligible: Vec<bool> = base_code
            .funcs
            .iter()
            .enumerate()
            .map(|(fi, f)| {
                let param_types = base_code
                    .func_reg_types
                    .get(fi)
                    .map(|rt| &rt[..(f.num_params as usize).min(rt.len())])
                    .unwrap_or(&[]);
                !param_types
                    .iter()
                    .chain(f.result_types.iter())
                    .any(|&t| t == temen_ir::ValType::V128)
            })
            .collect();
        exec.set_tierup(
            0,
            temen_bytecode::tierup::ProgramEmit {
                eligible: eligible.into(),
                page_checked: false,
                hot: temen_bytecode::tierup::Hotness {
                    per_call: 0,
                    window: 0,
                },
            },
        );
    }

    let step_cfg = StepConfig {
        quantum: world.quantum,
        max_call_depth: temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
    };
    let bridge_dyn: Arc<dyn KernelBridge> = Arc::new(CraneliftBridge::new(Arc::clone(world)));

    loop {
        if world.is_frame_freezing() {
            return match exec.capture_frames(&base_code, frame_kind) {
                Ok(snap) => ResumedExecOutcome::Frozen(snap),
                Err(_) => ResumedExecOutcome::Finished(ContextExit::Trapped(Trap::OutOfFuel)),
            };
        }

        let step = kmem.with_borrowed_region(|opt| {
            let view = match opt {
                Some((region, window, prots, null_guard, page_size, demand_limit)) => {
                    temen_bytecode::vm::MemView {
                        region: Some(region),
                        window: Some(window),
                        readonly_ranges: &[],
                        page_prots: Some(prots),
                        null_guard,
                        page_size,
                        backed_pages: None,
                        demand_limit,
                    }
                }
                None => temen_bytecode::vm::MemView::NONE,
            };
            bc_step_with_table(
                &base_code,
                bc_fn_table.as_deref(),
                exec,
                &view,
                fuel,
                world.domain.poll_word(),
                tls,
                step_cfg,
            )
        });

        match step {
            Step::Finished(exit) => return ResumedExecOutcome::Finished(exit),
            Step::FiberReturn { val } => {
                return ResumedExecOutcome::Finished(ContextExit::Returned(vec![val]));
            }
            Step::FiberSuspend { val } => {
                return ResumedExecOutcome::FiberSuspended(val);
            }
            Step::Yield(YieldReason::Quantum) => continue,
            Step::Yield(YieldReason::FuelRefill) => {
                if !world.metered {
                    fuel.remaining = u64::MAX;
                    continue;
                }
                if !world.draw_fuel(fuel) {
                    world.ctl.end(ContextExit::Trapped(Trap::OutOfFuel));
                    return ResumedExecOutcome::Finished(ContextExit::Trapped(Trap::OutOfFuel));
                }
            }
            Step::Yield(YieldReason::Poll(pf)) => {
                match bridge.on_poll(pf.0, exec.upcall_depth() as u32, fuel) {
                    Ok(PollOutcome::Continue) => {}
                    Ok(PollOutcome::Freeze) => {
                        return match exec.capture_frames(&base_code, frame_kind) {
                            Ok(snap) => ResumedExecOutcome::Frozen(snap),
                            Err(_) => {
                                ResumedExecOutcome::Finished(ContextExit::Trapped(Trap::OutOfFuel))
                            }
                        };
                    }
                    Ok(PollOutcome::Upcall {
                        func_idx,
                        arg,
                        alt_data_sp,
                    }) => {
                        if let Err(t) = exec.inject_upcall(
                            &base_code,
                            func_idx,
                            arg,
                            alt_data_sp,
                            temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
                        ) {
                            return ResumedExecOutcome::Finished(ContextExit::Trapped(t));
                        }
                    }
                    Err(t) => return ResumedExecOutcome::Finished(ContextExit::Trapped(t)),
                }
            }
            Step::UpcallFinished(count) => {
                for _ in 0..count {
                    bridge.on_upcall_finished();
                }
            }
            Step::FutexWait {
                addr,
                expected,
                width64,
                timeout_ns,
            } => {
                if is_fiber {
                    if kmem.atomic_load(addr, width64).is_none() {
                        return ResumedExecOutcome::Finished(ContextExit::Trapped(
                            Trap::MemoryFault,
                        ));
                    }
                    if timeout_ns == 0 {
                        let eq = world.check_futex_eq(addr, expected, width64);
                        exec.deliver_results(&[i64::from(if eq {
                            WAIT_TIMED_OUT
                        } else {
                            WAIT_NOT_EQUAL
                        })]);
                        continue;
                    }
                    let deadline =
                        (timeout_ns > 0).then(|| world.runtime.deadline_after(timeout_ns as u64));
                    let key = world.futex_key(addr);
                    let (ctx, kind) = current_ctx_and_kind();
                    let spec = WaiterSpec {
                        domain: world.domain.id,
                        ctx,
                        kind,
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
                            if world.is_frame_freezing() {
                                return match exec.capture_frames(&base_code, frame_kind) {
                                    Ok(snap) => ResumedExecOutcome::Frozen(snap),
                                    Err(_) => ResumedExecOutcome::Finished(ContextExit::Trapped(
                                        Trap::OutOfFuel,
                                    )),
                                };
                            }
                            let slot = WaitSlot::new();
                            slot.wake(WakeReason::NotEqual);
                            return ResumedExecOutcome::FiberParked(FiberParkInfo {
                                key,
                                slot,
                                deadline: None,
                                ctx,
                                reexec_on_wake: false,
                            });
                        }
                        RegisteredPark::Parked { slot, .. } => {
                            return ResumedExecOutcome::FiberParked(FiberParkInfo {
                                key,
                                slot,
                                deadline,
                                ctx,
                                reexec_on_wake: false,
                            });
                        }
                        RegisteredPark::Interrupted => {
                            exec.deliver_results(&[i64::from(WAIT_OK)]);
                        }
                        RegisteredPark::Paused => {
                            if let Err(t) = bridge.wait_pause_gate(fuel) {
                                return ResumedExecOutcome::Finished(ContextExit::Trapped(t));
                            }
                        }
                        RegisteredPark::Revoked => {
                            return ResumedExecOutcome::Finished(ContextExit::Trapped(
                                Trap::OutOfFuel,
                            ));
                        }
                    }
                } else {
                    match bridge.futex_wait(addr, expected, width64, timeout_ns, fuel) {
                        Ok(status) => exec.deliver_results(&[i64::from(status)]),
                        Err(BridgeErr::Freeze) => {
                            return match exec.capture_frames(&base_code, frame_kind) {
                                Ok(snap) => ResumedExecOutcome::Frozen(snap),
                                Err(_) => ResumedExecOutcome::Finished(ContextExit::Trapped(
                                    Trap::OutOfFuel,
                                )),
                            };
                        }
                        Err(BridgeErr::Trap(t)) => {
                            return ResumedExecOutcome::Finished(ContextExit::Trapped(t));
                        }
                    }
                }
            }
            Step::FutexNotify { addr, count } => match bridge.futex_notify(addr, count) {
                Ok(n) => exec.deliver_results(&[i64::from(n)]),
                Err(t) => return ResumedExecOutcome::Finished(ContextExit::Trapped(t)),
            },
            Step::ThreadSpawn {
                unit_id,
                func_idx,
                arg0,
                arg1,
            } => match bridge.thread_spawn(unit_id, func_idx, arg0, arg1, fuel) {
                Ok(h) => exec.deliver_results(&[i64::from(h)]),
                Err(t) => return ResumedExecOutcome::Finished(ContextExit::Trapped(t)),
            },
            Step::ThreadJoin { handle } => {
                if is_fiber {
                    match world.lookup_thread_join(handle) {
                        ThreadJoinLookup::FinishedThread(exit) => match exit {
                            ContextExit::Returned(v) => {
                                exec.deliver_results(&[0, v.first().copied().unwrap_or(0)]);
                            }
                            ContextExit::Trapped(t) => {
                                world.ctl.end(ContextExit::Trapped(t));
                                return ResumedExecOutcome::Finished(ContextExit::Trapped(t));
                            }
                            _ => {
                                return ResumedExecOutcome::Finished(ContextExit::Trapped(
                                    Trap::ThreadFault,
                                ));
                            }
                        },
                        ThreadJoinLookup::FinishedChild(exit) => {
                            let (status, val) = match exit {
                                ContextExit::Returned(v) => (0i64, v.first().copied().unwrap_or(0)),
                                ContextExit::Trapped(t) => (t.code(), 0),
                                ContextExit::Exited(code) => (Trap::Exit(code).code(), 0),
                            };
                            exec.deliver_results(&[status, val]);
                        }
                        ThreadJoinLookup::Spent => {
                            exec.deliver_results(&[i64::from(ERRNO_EBADF), 0]);
                        }
                        ThreadJoinLookup::Fault => {
                            return ResumedExecOutcome::Finished(ContextExit::Trapped(
                                Trap::ThreadFault,
                            ));
                        }
                        ThreadJoinLookup::Running(waitable, _) => {
                            let key = WaitKey::Object(waitable);
                            let (ctx, kind) = current_ctx_and_kind();
                            let spec = WaiterSpec {
                                domain: world.domain.id,
                                ctx,
                                kind,
                                interruptible: true,
                            };
                            exec.rewind_for_reexec();
                            match world.waits.register_object_checked(
                                key,
                                spec,
                                || !world.is_frame_freezing() && world.is_thread_running(handle),
                                || false,
                            ) {
                                RegisteredPark::Parked { slot, .. } => {
                                    return ResumedExecOutcome::FiberParked(FiberParkInfo {
                                        key,
                                        slot,
                                        deadline: None,
                                        ctx,
                                        reexec_on_wake: true,
                                    });
                                }
                                RegisteredPark::Revoked => {
                                    return ResumedExecOutcome::Finished(ContextExit::Trapped(
                                        Trap::OutOfFuel,
                                    ));
                                }
                                _ => {}
                            }
                        }
                    }
                } else {
                    match bridge.thread_join(handle, fuel) {
                        Ok((status, val)) => exec.deliver_results(&[status, val]),
                        Err(BridgeErr::Freeze) => {
                            return match exec.capture_frames(&base_code, frame_kind) {
                                Ok(snap) => ResumedExecOutcome::Frozen(snap),
                                Err(_) => ResumedExecOutcome::Finished(ContextExit::Trapped(
                                    Trap::OutOfFuel,
                                )),
                            };
                        }
                        Err(BridgeErr::Trap(t)) => {
                            return ResumedExecOutcome::Finished(ContextExit::Trapped(t));
                        }
                    }
                }
            }
            Step::FiberNew { func_idx, arg0 } => match bridge.fiber_new(func_idx, arg0) {
                Ok(h) => exec.deliver_results(&[h]),
                Err(t) => return ResumedExecOutcome::Finished(ContextExit::Trapped(t)),
            },
            Step::FiberResume { handle, val, block } => {
                match bridge.fiber_resume(handle, val, block, fuel, tls) {
                    Ok((status, rval)) => exec.deliver_results(&[i64::from(status), rval]),
                    Err(BridgeErr::Freeze) => {
                        return match exec.capture_frames(&base_code, frame_kind) {
                            Ok(snap) => ResumedExecOutcome::Frozen(snap),
                            Err(_) => {
                                ResumedExecOutcome::Finished(ContextExit::Trapped(Trap::OutOfFuel))
                            }
                        };
                    }
                    Err(BridgeErr::Trap(t)) => {
                        return ResumedExecOutcome::Finished(ContextExit::Trapped(t));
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
                let args_buf = exec.cap_args_copy();
                let args = &args_buf[..usize::from(nargs).min(args_buf.len())];
                let mut res_buf = [0i64; 16];
                let res_len = usize::from(nresults).min(res_buf.len());
                if is_fiber {
                    let (carrier_id, ctx, kind) = current_carrier_ctx_and_kind();
                    let mem_ref: Option<&dyn GuestMem> = Some(&*kmem as &dyn GuestMem);
                    let outcome = dispatch_cap_call(
                        world,
                        carrier_id,
                        ctx,
                        kind,
                        handle,
                        type_id,
                        op,
                        args,
                        nresults,
                        &mut res_buf[..res_len],
                        fuel,
                        tls,
                        true,
                        mem_ref,
                    );
                    match outcome {
                        DispatchOutcome::Ready => {
                            exec.deliver_results(&res_buf[..res_len]);
                            continue;
                        }
                        DispatchOutcome::Trap(t) => {
                            return ResumedExecOutcome::Finished(ContextExit::Trapped(t));
                        }
                        DispatchOutcome::Slow(slow) => match *slow {
                            SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Park {
                                key,
                                deadline: dl_ns,
                                interruptible,
                            })) => {
                                let deadline = dl_ns.map(|ns| world.runtime.deadline_after(ns));
                                let spec = WaiterSpec {
                                    domain: world.domain.id,
                                    ctx,
                                    kind,
                                    interruptible,
                                };
                                exec.rewind_for_reexec();
                                match world.waits.register_object_checked(
                                    key,
                                    spec,
                                    || !world.is_frame_freezing() && world.still_waiting(key),
                                    || world.domain.is_interrupt_pending(),
                                ) {
                                    RegisteredPark::Parked { slot, .. } => {
                                        return ResumedExecOutcome::FiberParked(FiberParkInfo {
                                            key,
                                            slot,
                                            deadline,
                                            ctx,
                                            reexec_on_wake: true,
                                        });
                                    }
                                    RegisteredPark::Immediate(_) => {
                                        let slot = WaitSlot::new();
                                        slot.wake(WakeReason::Ready);
                                        return ResumedExecOutcome::FiberParked(FiberParkInfo {
                                            key,
                                            slot,
                                            deadline: None,
                                            ctx,
                                            reexec_on_wake: true,
                                        });
                                    }
                                    RegisteredPark::Revoked => {
                                        return ResumedExecOutcome::Finished(ContextExit::Trapped(
                                            Trap::OutOfFuel,
                                        ));
                                    }
                                    _ => continue,
                                }
                            }
                            other => {
                                match bridge.cap_call_slow(
                                    Some(other),
                                    carrier_id,
                                    ctx,
                                    kind,
                                    handle,
                                    type_id,
                                    op,
                                    args,
                                    &mut res_buf[..res_len],
                                    exec.upcall_depth() as u32,
                                    fuel,
                                    tls,
                                ) {
                                    Ok(BridgeCapOutcome::Ready) => {
                                        exec.deliver_results(&res_buf[..res_len]);
                                    }
                                    Ok(BridgeCapOutcome::Freeze { completed_results }) => {
                                        if let Some(vals) = completed_results {
                                            exec.deliver_results(&vals);
                                        }
                                        return match exec.capture_frames(&base_code, frame_kind) {
                                            Ok(snap) => ResumedExecOutcome::Frozen(snap),
                                            Err(_) => ResumedExecOutcome::Finished(
                                                ContextExit::Trapped(Trap::OutOfFuel),
                                            ),
                                        };
                                    }
                                    Err(t) => {
                                        return ResumedExecOutcome::Finished(ContextExit::Trapped(
                                            t,
                                        ));
                                    }
                                    _ => {
                                        return ResumedExecOutcome::Finished(ContextExit::Trapped(
                                            Trap::FiberFault,
                                        ));
                                    }
                                }
                            }
                        },
                        DispatchOutcome::InvokeJitFast { .. } => {
                            return ResumedExecOutcome::Finished(ContextExit::Trapped(
                                Trap::CapFault,
                            ));
                        }
                    }
                    continue;
                }

                match bridge.cap_call(
                    handle,
                    type_id,
                    op,
                    args,
                    &mut res_buf[..res_len],
                    exec.upcall_depth() as u32,
                    fuel,
                    tls,
                ) {
                    Ok(BridgeCapOutcome::Ready) => {
                        exec.deliver_results(&res_buf[..res_len]);
                    }
                    Ok(BridgeCapOutcome::InvokeUnit { got: unit_got, .. }) => {
                        // Look up the unit via `handle` (or `args[0]`): delegate to `Jit.invoke`
                        // directly via `CompiledKernelModule::run_entry_with_table`.
                        let Some(unit_compiled) = world.resolve_jit_code_unit(handle, args) else {
                            return ResumedExecOutcome::Finished(ContextExit::Trapped(
                                Trap::CapFault,
                            ));
                        };
                        let fn_table = world.kernel_fn_table();
                        match unit_compiled.run_entry_with_table(
                            0,
                            &args[1..],
                            &kmem,
                            world.domain.poll_word(),
                            fuel,
                            tls,
                            0,
                            fn_table.as_deref(),
                            unit_got,
                            Arc::clone(&bridge_dyn),
                        ) {
                            KernelRunOutcome::Returned(vals) => {
                                exec.deliver_results(&vals);
                            }
                            KernelRunOutcome::Frozen(mut unit_captured) => {
                                if let Some(first) = unit_captured.frames.first_mut() {
                                    first.invoke_flags |= 1;
                                }
                                return match merge_exec_and_native_frames(
                                    world,
                                    &base_code,
                                    exec,
                                    unit_captured,
                                    frame_kind,
                                    is_fiber,
                                    None,
                                ) {
                                    Ok(snap) => ResumedExecOutcome::Frozen(snap),
                                    Err(_) => ResumedExecOutcome::Finished(ContextExit::Trapped(
                                        Trap::OutOfFuel,
                                    )),
                                };
                            }
                            KernelRunOutcome::Trapped(t) => {
                                return ResumedExecOutcome::Finished(
                                    world
                                        .domain
                                        .terminal_exit()
                                        .unwrap_or(ContextExit::Trapped(t)),
                                );
                            }
                            KernelRunOutcome::HostUnwind => {
                                if let Some((ne, na)) = world
                                    .pending_exec_entry
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .take()
                                {
                                    return ResumedExecOutcome::ExecCommitted(ne, na);
                                }
                                return ResumedExecOutcome::Finished(ContextExit::Trapped(
                                    Trap::OutOfFuel,
                                ));
                            }
                        }
                    }
                    Ok(BridgeCapOutcome::Freeze { completed_results }) => {
                        if let Some(plan) = world
                            .pending_fork
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                        {
                            let mut child_exec = exec.clone();
                            child_exec.deliver_results(&[0]);
                            let pid_or_err =
                                execute_fork_cranelift_frames(world, child_exec, *tls, plan);
                            exec.deliver_results(&[pid_or_err]);
                            continue;
                        }
                        if let Some(plan) = world
                            .pending_clone_caller
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                        {
                            let mut twin_exec = exec.clone();
                            twin_exec.deliver_results(&[plan.reply_twin]);
                            let reply = execute_clone_caller_cranelift(
                                world,
                                twin_exec,
                                *tls,
                                plan.server,
                                plan.twin_domain,
                                plan.reply_orig,
                            );
                            exec.deliver_results(&[reply]);
                            continue;
                        }
                        if let Some(vals) = completed_results {
                            exec.deliver_results(&vals);
                        }
                        return match exec.capture_frames(&base_code, frame_kind) {
                            Ok(snap) => ResumedExecOutcome::Frozen(snap),
                            Err(_) => {
                                ResumedExecOutcome::Finished(ContextExit::Trapped(Trap::OutOfFuel))
                            }
                        };
                    }
                    Ok(BridgeCapOutcome::HostUnwind) => {
                        if let Some((ne, na)) = world
                            .pending_exec_entry
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                        {
                            return ResumedExecOutcome::ExecCommitted(ne, na);
                        }
                        return ResumedExecOutcome::Finished(
                            world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(Trap::OutOfFuel)),
                        );
                    }
                    Ok(BridgeCapOutcome::Interrupted { upcall, restart }) => {
                        if restart {
                            exec.rewind_for_reexec();
                        } else {
                            exec.deliver_results(&[temen_ir::errno::EINTR]);
                        }
                        if let Some((fi, arg, sp)) = upcall {
                            if let Err(t) = exec.inject_upcall(
                                &base_code,
                                fi,
                                arg,
                                sp,
                                temen_bytecode::vm::DEFAULT_MAX_CALL_DEPTH,
                            ) {
                                return ResumedExecOutcome::Finished(ContextExit::Trapped(t));
                            }
                        }
                    }
                    Err(t) => return ResumedExecOutcome::Finished(ContextExit::Trapped(t)),
                }
            }
            Step::PageFault { addr } => match bridge.demand_page_miss(addr, 1, 0) {
                Ok(()) => {}
                Err(BridgeErr::Freeze) => {
                    return match exec.capture_frames(&base_code, frame_kind) {
                        Ok(snap) => ResumedExecOutcome::Frozen(snap),
                        Err(_) => {
                            ResumedExecOutcome::Finished(ContextExit::Trapped(Trap::OutOfFuel))
                        }
                    };
                }
                Err(BridgeErr::Trap(t)) => {
                    return ResumedExecOutcome::Finished(ContextExit::Trapped(t));
                }
            },
            Step::Park { .. } => {
                return ResumedExecOutcome::Finished(ContextExit::Trapped(Trap::ThreadFault));
            }
            Step::TierUp { module, func, args } => {
                // Immediate native Cranelift re-entry (`#3319`): `bc_step` already charged the
                // callee's entry safepoint, so credit +1 fuel before entering compiled code
                // (Invariant #9) and preserve seamless double-freeze / fork / clone_caller!
                if fuel.remaining != u64::MAX {
                    fuel.remaining = fuel.remaining.saturating_add(1);
                }
                let fn_table = world.kernel_fn_table();
                let res = compiled.run_entry_with_table(
                    func,
                    &args,
                    &kmem,
                    world.domain.poll_word(),
                    fuel,
                    tls,
                    0,
                    fn_table.as_deref(),
                    KernelGotHandle::NULL,
                    Arc::clone(&bridge_dyn),
                );
                match res {
                    KernelRunOutcome::Returned(vals) => {
                        exec.deliver_results(&vals);
                        exec.emitted_returned(module, func, 1);
                    }
                    KernelRunOutcome::Frozen(native_captured) => {
                        match try_handle_pending_fork_or_clone_native(
                            world,
                            *tls,
                            Some(exec),
                            native_captured,
                            frame_kind,
                            is_fiber,
                        ) {
                            NativeFreezeContinuation::Resumed(mut parent_exec) => {
                                if let Some(tu) = exec.take_tierup() {
                                    parent_exec.restore_tierup(Some(tu));
                                }
                                *exec = parent_exec;
                                continue;
                            }
                            NativeFreezeContinuation::Trap(t) => {
                                return ResumedExecOutcome::Finished(ContextExit::Trapped(t));
                            }
                            NativeFreezeContinuation::NotForkOrClone(native_captured) => {
                                return match merge_exec_and_native_frames(
                                    world,
                                    &base_code,
                                    exec,
                                    native_captured,
                                    frame_kind,
                                    is_fiber,
                                    None,
                                ) {
                                    Ok(snap) => ResumedExecOutcome::Frozen(snap),
                                    Err(_) => ResumedExecOutcome::Finished(ContextExit::Trapped(
                                        Trap::OutOfFuel,
                                    )),
                                };
                            }
                        }
                    }
                    KernelRunOutcome::Trapped(t) => {
                        return ResumedExecOutcome::Finished(
                            world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(t)),
                        );
                    }
                    KernelRunOutcome::HostUnwind => {
                        if let Some((ne, na)) = world
                            .pending_exec_entry
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                        {
                            return ResumedExecOutcome::ExecCommitted(ne, na);
                        }
                        return ResumedExecOutcome::Finished(
                            world
                                .domain
                                .terminal_exit()
                                .unwrap_or(ContextExit::Trapped(Trap::OutOfFuel)),
                        );
                    }
                }
            }
        }
    }
}
