//! Custom-platform parallel execution (`ParallelPlatform`, `ParallelTier`, `EmittedCall`,
//! `RunDoor`, and `ParallelRun`) for hosts without OS `std::thread` / `Instant::now` — notably the
//! `wasm32 + atomics` Web Worker driver (`#1414 B6`, `#3191`).
//!
//! Pure, `#![forbid(unsafe_code)]`, wasm32/wasm64-clean.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, TryLockError, Weak};

use temen_ir::ValType;
use temen_kernel::{CarrierId, ContextId, FuelCell, Trap, WaitIndex};

use crate::driver::{
    finish_parallel_root, prepare_parallel_root, prepare_parallel_root_linked,
    prepare_parallel_root_over_world, run_parallel_bounce, run_parallel_root, DomainWorld,
    PreparedParallelRoot, RunOutput,
};
use crate::powerbox::Runtime;
use crate::std_caps::DeclaredCapHub;
use crate::tierup::TierUpConfig;
use crate::{Engine, RunConfig};

/// Boxed closure handed to [`ParallelPlatform::spawn`] to execute a carrier thread.
pub type ThreadStart = Box<dyn FnOnce() + Send + 'static>;

/// Foreign-window hand-off descriptor passed to [`ParallelPlatform::spawn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpawnWindow {
    /// `Region::Foreign` id of the spawned carrier's window.
    pub id: u32,
    /// `true` when transferring a newly minted child window to another domain (the caller drops
    /// its local handle after handing it off); `false` when spawning a sibling thread within the
    /// caller's own domain (the caller keeps using the window).
    pub hand_off: bool,
}

/// Platform hooks for [`crate::RunMode::Parallel`] on hosts without OS `std::thread` or
/// `std::time::Instant::now` (e.g. `wasm32 + atomics` Web Workers).
#[derive(Clone, Copy)]
pub struct ParallelPlatform {
    /// Start a carrier thread running `start`. `window` describes the carrier's `Region::Foreign`
    /// window when it lives in a browser foreign `WebAssembly.Memory`, or `None`.
    pub spawn: fn(ThreadStart, Option<SpawnWindow>) -> Result<(), ()>,
    /// Monotonic wall clock in nanoseconds (replaces `std::time::Instant::now()`).
    pub now_ns: fn() -> u64,
}

/// Join handle abstracting native `std::thread::JoinHandle` and custom-platform completion flags.
pub(crate) enum CarrierJoinHandle {
    #[cfg(not(target_family = "wasm"))]
    Os(std::thread::JoinHandle<()>),
    Flag(Arc<(Mutex<bool>, Condvar)>),
}

impl CarrierJoinHandle {
    pub(crate) fn is_finished(&self) -> bool {
        match self {
            #[cfg(not(target_family = "wasm"))]
            CarrierJoinHandle::Os(h) => h.is_finished(),
            CarrierJoinHandle::Flag(pair) => *pair.0.lock().unwrap_or_else(|e| e.into_inner()),
        }
    }

    pub(crate) fn join(self) {
        match self {
            #[cfg(not(target_family = "wasm"))]
            CarrierJoinHandle::Os(h) => {
                let _ = h.join();
            }
            CarrierJoinHandle::Flag(pair) => {
                let (mu, cv) = &*pair;
                let mut done = mu.lock().unwrap_or_else(|e| e.into_inner());
                while !*done {
                    done = cv.wait(done).unwrap_or_else(|e| e.into_inner());
                }
            }
        }
    }
}

/// RAII guard signaling a [`CarrierJoinHandle::Flag`] on drop (even on unwind).
pub(crate) struct FlagJoinGuard {
    pair: Arc<(Mutex<bool>, Condvar)>,
}

impl FlagJoinGuard {
    pub(crate) fn new(pair: Arc<(Mutex<bool>, Condvar)>) -> Self {
        Self { pair }
    }
}

impl Drop for FlagJoinGuard {
    fn drop(&mut self) {
        let (mu, cv) = &*self.pair;
        *mu.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_all();
    }
}

/// Shared pump condition variable for [`ParallelRun`] in `pump = true` mode.
pub(crate) struct PumpSignal {
    mu: Mutex<PumpSignalState>,
    cv: Condvar,
    on_progress: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

struct PumpSignalState {
    gen: u64,
    finished: Option<RunOutput>,
}

impl PumpSignal {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            mu: Mutex::new(PumpSignalState {
                gen: 0,
                finished: None,
            }),
            cv: Condvar::new(),
            on_progress: Mutex::new(None),
        })
    }

    fn set_progress_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.on_progress.lock().unwrap_or_else(|e| e.into_inner()) = hook;
    }

    pub(crate) fn fire_progress(&self) {
        let hook = self
            .on_progress
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(f) = hook {
            f();
        }
    }

    pub(crate) fn notify(&self) {
        {
            let mut g = self.mu.lock().unwrap_or_else(|e| e.into_inner());
            g.gen = g.gen.wrapping_add(1);
            self.cv.notify_all();
        }
        self.fire_progress();
    }

    /// Non-blocking twin of [`Self::notify`] for [`RunDoor`] (main-thread safe on wasm32+atomics).
    pub(crate) fn try_notify(&self) -> bool {
        let mut g = match self.mu.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return false,
        };
        g.gen = g.gen.wrapping_add(1);
        self.cv.notify_all();
        true
    }

    pub(crate) fn set_finished(&self, out: RunOutput) {
        {
            let mut g = self.mu.lock().unwrap_or_else(|e| e.into_inner());
            g.finished = Some(out);
            g.gen = g.gen.wrapping_add(1);
            self.cv.notify_all();
        }
        self.fire_progress();
    }
}

struct DoorTarget {
    runtime: Weak<Runtime>,
    signal: Option<Weak<PumpSignal>>,
}

/// Non-blocking external control door for a live [`ParallelRun`] (browser main-thread safe:
/// neither [`Self::stop`] nor [`Self::wake`] ever blocks on a mutex).
#[derive(Default)]
pub struct RunDoor {
    stopped: AtomicBool,
    woken: AtomicBool,
    target: Mutex<Option<DoorTarget>>,
    on_progress: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl RunDoor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a `RunDoor` with a worker-side progress hook invoked whenever the door or its
    /// attached `PumpSignal` releases an internal lock (`#2765` `Atomics.waitAsync` wakeup).
    pub fn with_progress_hook(hook: Arc<dyn Fn() + Send + Sync>) -> Self {
        Self {
            stopped: AtomicBool::new(false),
            woken: AtomicBool::new(false),
            target: Mutex::new(None),
            on_progress: Some(hook),
        }
    }

    fn fire_progress(&self) {
        if let Some(ref f) = self.on_progress {
            f();
        }
    }

    /// Clear prior stop/wake requests before starting the next run.
    pub fn reset(&self) {
        self.stopped.store(false, Ordering::SeqCst);
        self.woken.store(false, Ordering::SeqCst);
    }

    /// Ask the live run to stop with [`Trap::OutOfFuel`]. Never blocks: returns `false` if an
    /// internal lock was contended (caller retries), or `true` once signaled (or when no run is
    /// live; a run started later stops immediately unless [`Self::reset`] is called).
    pub fn stop(&self) -> bool {
        self.stopped.store(true, Ordering::SeqCst);
        let guard = match self.target.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return false,
        };
        let Some(ref target) = *guard else {
            return true;
        };
        if let Some(rt) = target.runtime.upgrade() {
            if !rt.try_stop_all_domains() {
                return false;
            }
        }
        if let Some(sig) = target.signal.as_ref().and_then(Weak::upgrade) {
            if !sig.try_notify() {
                return false;
            }
        }
        true
    }

    /// Wake the thread pumping a `pump = true` [`ParallelRun`] so it drains newly arrived inbox
    /// answers/input. Never blocks: returns `false` if contended, `true` once notified or idle.
    pub fn wake(&self) -> bool {
        self.woken.store(true, Ordering::SeqCst);
        let guard = match self.target.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return false,
        };
        let Some(ref target) = *guard else {
            return true;
        };
        if let Some(sig) = target.signal.as_ref().and_then(Weak::upgrade) {
            if !sig.try_notify() {
                return false;
            }
        }
        true
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    pub fn has_wake(&self) -> bool {
        self.woken.load(Ordering::SeqCst)
    }

    pub fn take_wake(&self) -> bool {
        self.woken.swap(false, Ordering::SeqCst)
    }

    pub(crate) fn attach(&self, runtime: &Arc<Runtime>, signal: Option<&Arc<PumpSignal>>) {
        if let Some(sig) = signal {
            sig.set_progress_hook(self.on_progress.clone());
        }
        {
            let mut guard = self.target.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(DoorTarget {
                runtime: Arc::downgrade(runtime),
                signal: signal.map(Arc::downgrade),
            });
        }
        self.fire_progress();
    }

    pub(crate) fn detach(&self) {
        {
            let mut guard = self.target.lock().unwrap_or_else(|e| e.into_inner());
            *guard = None;
        }
        self.fire_progress();
    }
}

/// Target of a synchronous emitted-tier call on a parallel carrier thread.
pub enum EmittedTarget<'a> {
    /// A region or leaf entry `f{func}` of program `module` (`0` = root, `>= 1` = child/exec).
    Region { module: u32, func: u32 },
    /// A §22 `Jit.invoke` unit entry `f0`.
    Unit {
        code: i32,
        wasm: &'a Arc<[u8]>,
        params: &'a [ValType],
        results: &'a [ValType],
    },
}

/// Callback signature invoked synchronously on a parallel carrier thread to execute a tiered-up
/// region, leaf, or §22 unit on the host's emitted wasm tier.
pub type ParallelTierRun = Arc<dyn Fn(&mut EmittedCall<'_>) -> Result<(), Trap> + Send + Sync>;

/// Emitted-tier configuration attached to [`RunConfig::parallel_tier`].
#[derive(Clone)]
pub struct ParallelTier {
    /// Region, leaf, and granted-module emit configuration (shared with [`crate::CoopPump`]).
    pub config: TierUpConfig,
    /// Number of `u64` words to allocate per carrier thread for its spill stack (`0` = none).
    pub spill_words: usize,
    /// Synchronous runner executed on the calling carrier thread.
    pub run: ParallelTierRun,
}

/// Context passed to [`ParallelTier::run`] while a carrier thread executes emitted wasm code.
pub struct EmittedCall<'a> {
    pub target: EmittedTarget<'a>,
    pub argv: &'a [i64],
    pub win: *const u8,
    pub mapped: u64,
    pub end: &'a AtomicU64,
    pub memory: Option<u32>,
    /// True when this call enters a whole-process leaf emit (`TierUpConfig::leaf`), false for a
    /// region emit (`TierUpConfig::root`/`modules`) or §22 unit.
    pub is_leaf: bool,
    /// Execution context slot within a foreign window's header (`0` for root/single-context,
    /// `1..child_window_contexts` for spawned detached child threads, `#2443`).
    pub context_slot: u32,
    pub results: Vec<i64>,
    pub work: u64,
    pub fault: Option<u64>,
    world: &'a Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: temen_kernel::ContextKind,
    thread_slot: Option<u32>,
    /// Active vCPU's `vcpu.tls` word (#1773): seeded from the calling task on entry, synced across
    /// `bounce`, and written back to the task on return/trap.
    pub tls: i64,
    fuel: &'a mut FuelCell,
    paged: bool,
    spill: &'a mut Vec<u64>,
    serve_state: crate::driver::BounceServeState<'a>,
}

impl<'a> EmittedCall<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        target: EmittedTarget<'a>,
        argv: &'a [i64],
        world: &'a Arc<DomainWorld>,
        carrier_id: CarrierId,
        ctx: ContextId,
        kind: temen_kernel::ContextKind,
        thread_slot: Option<u32>,
        context_slot: u32,
        tls: i64,
        fuel: &'a mut FuelCell,
        paged: bool,
        is_leaf: bool,
        spill: &'a mut Vec<u64>,
        serve_state: crate::driver::BounceServeState<'a>,
    ) -> Self {
        if let Some(ref stats) = world.observe_stats {
            stats.add_tierup();
        }
        let img = world.image();
        let (win, mapped, memory) = match img.bytecode_mem.as_ref() {
            Some(bm) => {
                let win = bm
                    .region()
                    .raw_base()
                    .map_or(core::ptr::null(), |p| p as *const u8);
                let mapped = if paged {
                    bm.live_pagestate().2
                } else {
                    bm.mapped()
                };
                let memory = bm.foreign_id();
                (win, mapped, memory)
            }
            None => (core::ptr::null(), 0, None),
        };
        drop(img);
        Self {
            target,
            argv,
            win,
            mapped,
            end: world.domain.poll_word(),
            memory,
            is_leaf,
            context_slot,
            results: Vec::new(),
            work: 0,
            fault: None,
            world,
            carrier_id,
            ctx,
            kind,
            thread_slot,
            tls,
            fuel,
            paged,
            spill,
            serve_state,
        }
    }

    /// Parameter and result slot counts for cross-tier bounce `target` (`#2688`), so foreign-memory
    /// hosts copy only the live argument/result slots instead of the whole `XCALL_MAX_SLOTS` buffer.
    pub fn bounce_slots(&self, target: u32) -> Option<(u32, u32)> {
        crate::driver::resolve_bounce_slots(self.world, target)
    }

    /// Synchronous cross-tier bounce called by emitted wasm (`env.call_interp`) to run function or
    /// dispatch-table slot `target` on the interpreter, blocking this carrier thread if needed.
    pub fn bounce(
        &mut self,
        target: u32,
        io: &mut [i64],
        _spill_len: usize,
    ) -> Result<usize, Trap> {
        if let Some(ref stats) = self.world.observe_stats {
            stats.add_bounce();
        }
        let res = run_parallel_bounce(
            self.world,
            self.carrier_id,
            self.ctx,
            self.kind,
            self.thread_slot,
            self.context_slot,
            &mut self.tls,
            self.fuel,
            self.spill,
            &mut self.serve_state,
            target,
            io,
        );
        self.mapped = self.mapped_now();
        res
    }

    /// `#1997` — draw up to `max_slice` fuel units from the active task's `FuelCell` /
    /// `BudgetTree` for an emitted wasm-JIT slice. Returns `Err(Trap::Killed)` /
    /// `Err(Trap::OutOfFuel)` when the domain is already killed or ended.
    pub fn draw_fuel(&mut self, max_slice: u64) -> Result<u64, Trap> {
        self.world.draw_emitted_fuel(self.fuel, max_slice)
    }

    /// `#1997` — refund `remaining` unburned fuel units from an emitted wasm-JIT slice back to the
    /// active task's `FuelCell` (before a cross-tier bounce, on return, or on trap).
    pub fn refund_fuel(&mut self, remaining: u64) {
        self.world.refund_emitted_fuel(self.fuel, remaining);
    }

    /// `#1997` / `#2280` — handle an emitted wasm-JIT `env.trap(OUT_OF_FUEL)` checkpoint on a
    /// parallel carrier thread:
    /// - blocks cleanly while the domain is paused (`SIGSTOP` / `PollFlags::PAUSED`),
    /// - aborts immediately on `SIGKILL` / `PollFlags::ENDED`,
    /// - refills up to `max_slice` units from the task's `BudgetTree` (returning `Ok(Some(M - 1))`
    ///   to pay for the triggering safepoint, or `Ok(None)` when the budget chain is exhausted).
    pub fn refill_fuel(&mut self, max_slice: u64, extra_burned: u64) -> Result<Option<u64>, Trap> {
        let flags = self.world.domain.poll_flags();
        if flags.contains(temen_kernel::PollFlags::PAUSED) {
            let resumed = self.world.wait_while_paused_with_deadlock_check()?;
            if !resumed {
                let pf = self.world.domain.poll_flags();
                return Err(if pf.contains(temen_kernel::PollFlags::KILL) {
                    Trap::Killed
                } else {
                    Trap::OutOfFuel
                });
            }
        }
        self.world
            .refill_emitted_fuel(self.fuel, max_slice, extra_burned)
    }

    /// Current committed window extent in bytes (re-queried after bounces that may `vm_map`),
    /// or the live page-state table's coverage in bytes when page-checked (`#2591`, `#2592`).
    pub fn mapped_now(&self) -> u64 {
        let img = self.world.image();
        match img.bytecode_mem.as_ref() {
            Some(bm) if self.paged => bm.live_pagestate().2,
            Some(bm) => bm.mapped(),
            None => 0,
        }
    }

    /// Shared live page-state table `(ptr, len)` if this emitted call is page-checked, else `None`
    /// (`#2592`). Points directly into the domain's `BytecodeMem::live_pagestate` so every thread
    /// sees `vm_unmap`/`vm_protect`/`vm_map` immediately without bouncing.
    pub fn pagestate(&self) -> Option<(*const u8, usize)> {
        if !self.paged {
            return None;
        }
        let img = self.world.image();
        let bm = img.bytecode_mem.as_ref()?;
        let (ptr, len, _) = bm.live_pagestate();
        Some((ptr, len))
    }

    /// Monotonic page-map mutation version for foreign-memory `windowTier` stamp caching (`#2592`).
    pub fn pagestate_version(&self) -> u64 {
        self.world
            .image()
            .bytecode_mem
            .as_ref()
            .map_or(0, |bm| bm.map_version())
    }

    /// Carrier thread's spill stack `(ptr, len_words)` if spilling is enabled, else `None`.
    pub fn spill(&mut self) -> Option<(*mut u64, usize)> {
        (!self.spill.is_empty()).then_some((self.spill.as_mut_ptr(), self.spill.len()))
    }

    /// Monotonic generation of this domain's §22 dispatch table.
    pub fn table_gen(&self) -> u32 {
        self.world
            .jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .table_gen
    }

    /// Installed or `ref.func`-reserved §22 unit `(domain_id, unit_id, func_idx)` at
    /// dispatch-table `slot`, if any.
    pub fn slot_unit_func(&self, slot: u32) -> Option<(u32, u32, u32)> {
        let jit = self.world.jit.read().unwrap_or_else(|e| e.into_inner());
        let (unit_id, func_idx) = jit.slot_unit(slot)?;
        Some((self.world.domain.id.0, unit_id, func_idx))
    }

    /// Installed or `ref.func`-reserved §22 unit `(domain_id, unit_id)` at dispatch-table `slot`,
    /// if any.
    pub fn slot_unit(&self, slot: u32) -> Option<(u32, u32)> {
        let (dom, unit_id, _func_idx) = self.slot_unit_func(slot)?;
        Some((dom, unit_id))
    }

    /// Emitted wasm bytes for §22 unit `(domain_id, unit_id)`.
    pub fn unit_wasm(&self, (domain_id, unit_id): (u32, u32)) -> Option<Arc<[u8]>> {
        if domain_id != self.world.domain.id.0 {
            return None;
        }
        self.world
            .jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .unit_wasm(unit_id)
    }

    /// Entry signature `(params, results)` for §22 unit `(domain_id, unit_id)`.
    pub fn unit_sig(&self, key: (u32, u32)) -> Option<crate::UnitSig> {
        self.unit_func_sig(key, 0)
    }

    /// Signature `(params, results)` for function `func_idx` of §22 unit `(domain_id, unit_id)`.
    pub fn unit_func_sig(
        &self,
        (domain_id, unit_id): (u32, u32),
        func_idx: u32,
    ) -> Option<crate::UnitSig> {
        if domain_id != self.world.domain.id.0 {
            return None;
        }
        let jit = self.world.jit.read().unwrap_or_else(|e| e.into_inner());
        jit.get_unit_by_id(unit_id)?.func_sig(func_idx)
    }
}

/// Outcome of one [`ParallelRun::step`] call.
pub enum ParallelStep {
    /// Run finished (clean return, `exit`, or trap).
    Done(Box<RunOutput>),
    /// A task parked on a declared host-completed capability (`DeclaredCapHub`); answer via
    /// [`DeclaredCapHub::provide_cap`] using [`ParallelRun::waits`].
    CapPark { id: u64 },
    /// All live carriers are parked waiting for external host input/answers; call
    /// [`ParallelRun::wait`] before pumping again.
    Idle,
    /// Woken by [`RunDoor::wake`] so the host can drain its inbox and pump again.
    Paused,
}

/// Pumpable parallel execution handle for embedders that drive a multi-carrier run from a control
/// thread (e.g. `browser/`'s `X2Run` over `wasm32 + atomics` Web Workers).
pub struct ParallelRun {
    runtime: Arc<Runtime>,
    root_world: Arc<DomainWorld>,
    door: Option<Arc<RunDoor>>,
    declared_caps: Option<Arc<DeclaredCapHub>>,
    signal: Option<Arc<PumpSignal>>,
    /// Present in `pump = false` mode until the single `step()` runs the root inline.
    inline_root: Option<PreparedParallelRoot>,
    /// Present in `pump = true` mode until joined on completion/drop.
    spawned_root: Option<CarrierJoinHandle>,
    /// True when driving one call on a persistent [`crate::DomainSession`] world.
    persistent_root: bool,
    idle_gen: u64,
    finished: bool,
}

impl ParallelRun {
    /// Prepare (and, when `pump == true`, launch) a parallel run.
    ///
    /// - When `pump == false`, the root task runs inline on the caller's thread inside the first
    ///   [`Self::step`], avoiding an extra carrier thread when no host-completed caps or late
    ///   stdin are needed.
    /// - When `pump == true`, the root task runs on a spawned carrier thread while the caller
    ///   pumps [`Self::step`] / [`Self::wait`] for [`ParallelStep::CapPark`], [`ParallelStep::Idle`],
    ///   and [`ParallelStep::Paused`] events.
    pub fn new(
        engine: Engine,
        entry_func: u32,
        args: &[i64],
        mut cfg: RunConfig,
        pump: bool,
    ) -> Result<Self, Trap> {
        cfg.mode = crate::RunMode::Parallel;
        if pump {
            cfg.external_wake = true;
        }
        let door = cfg.run_door.clone();
        let declared_caps = cfg.declared_caps.clone();
        let signal = pump.then(PumpSignal::new);
        let prepared = prepare_parallel_root(engine, entry_func, args, cfg, signal.clone())?;
        Self::from_prepared(prepared, door, declared_caps, signal, pump)
    }

    /// Prepare (and, when `pump == true`, launch) a parallel run over a Stage 4 compile-once PIC
    /// [`crate::LinkedProgram`] (`#3557`), sharing [`Self::from_prepared`] (Invariant 15).
    pub fn new_linked(
        prog: &crate::pic_link::LinkedProgram,
        args: &[i64],
        mut cfg: RunConfig,
        pump: bool,
    ) -> Result<Self, Trap> {
        cfg.mode = crate::RunMode::Parallel;
        if pump {
            cfg.external_wake = true;
        }
        let door = cfg.run_door.clone();
        let declared_caps = cfg.declared_caps.clone();
        let signal = pump.then(PumpSignal::new);
        let prepared = prepare_parallel_root_linked(prog, args, cfg, signal.clone())?;
        Self::from_prepared(prepared, door, declared_caps, signal, pump)
    }

    fn from_prepared(
        prepared: PreparedParallelRoot,
        door: Option<Arc<RunDoor>>,
        declared_caps: Option<Arc<DeclaredCapHub>>,
        signal: Option<Arc<PumpSignal>>,
        pump: bool,
    ) -> Result<Self, Trap> {
        let runtime = Arc::clone(&prepared.world.runtime);
        let root_world = Arc::clone(&prepared.world);

        if let Some(ref sig) = signal {
            if let Some(ref hub) = declared_caps {
                let sig_cb = Arc::clone(sig);
                hub.set_on_announce(Arc::new(move || sig_cb.notify()));
            }
        }
        if let Some(ref d) = door {
            d.attach(&runtime, signal.as_ref());
            if d.is_stopped() {
                let _ = runtime.try_stop_all_domains();
            }
        }

        if pump {
            let sig = signal.clone().expect("pump signal");
            let win_id = root_world
                .foreign_window_id()
                .map(|id| SpawnWindow { id, hand_off: true });
            let jh = runtime
                .spawn_carrier(win_id, move || {
                    let out = run_parallel_root(prepared);
                    sig.set_finished(out);
                })
                .map_err(|()| {
                    if let Some(ref d) = door {
                        d.detach();
                    }
                    Trap::ThreadFault
                })?;
            Ok(Self {
                runtime,
                root_world,
                door,
                declared_caps,
                signal,
                inline_root: None,
                spawned_root: Some(jh),
                persistent_root: false,
                idle_gen: 0,
                finished: false,
            })
        } else {
            Ok(Self {
                runtime,
                root_world,
                door,
                declared_caps,
                signal: None,
                inline_root: Some(prepared),
                spawned_root: None,
                persistent_root: false,
                idle_gen: 0,
                finished: false,
            })
        }
    }

    /// Launch a held (`pump = true`) [`ParallelRun`] over an already-constructed [`DomainWorld`]
    /// (shared by `CoopPump` on `Engine::Cranelift` and `DomainSession::begin_pump` — `#2561`,
    /// `#2662`, `INVARIANTS.md` #15).
    pub(crate) fn over_world_held(
        world: Arc<DomainWorld>,
        entry_func: u32,
        args: &[i64],
        persistent_root: bool,
    ) -> Result<Self, Trap> {
        let runtime = Arc::clone(&world.runtime);
        let declared_caps = runtime.declared_caps().cloned();
        let signal = PumpSignal::new();
        let prepared = prepare_parallel_root_over_world(
            Arc::clone(&world),
            None,
            entry_func,
            args,
            persistent_root,
            Some(Arc::clone(&signal)),
        )?;
        if let Some(ref hub) = declared_caps {
            let sig_cb = Arc::clone(&signal);
            hub.set_on_announce(Arc::new(move || sig_cb.notify()));
        }
        let sig = Arc::clone(&signal);
        let win_id = world
            .foreign_window_id()
            .map(|id| SpawnWindow { id, hand_off: true });
        let jh = runtime
            .spawn_carrier(win_id, move || {
                let out = run_parallel_root(prepared);
                sig.set_finished(out);
            })
            .map_err(|()| Trap::ThreadFault)?;
        Ok(Self {
            runtime,
            root_world: world,
            door: None,
            declared_caps,
            signal: Some(signal),
            inline_root: None,
            spawned_root: Some(jh),
            persistent_root,
            idle_gen: 0,
            finished: false,
        })
    }

    /// Drive the run until the next host-visible event or completion.
    pub fn step(&mut self) -> ParallelStep {
        if let Some(prepared) = self.inline_root.take() {
            let out = run_parallel_root(prepared);
            self.finish_cleanup();
            return ParallelStep::Done(Box::new(out));
        }
        let Some(ref sig) = self.signal else {
            return ParallelStep::Done(Box::new(finish_parallel_root(
                &self.root_world,
                Trap::Malformed,
            )));
        };
        let mut g = sig.mu.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(out) = g.finished.take() {
                drop(g);
                if let Some(jh) = self.spawned_root.take() {
                    jh.join();
                }
                self.finish_cleanup();
                return ParallelStep::Done(Box::new(out));
            }
            if self.door.as_ref().is_some_and(|d| d.take_wake()) {
                drop(g);
                sig.fire_progress();
                return ParallelStep::Paused;
            }
            if let Some(id) = self.declared_caps.as_ref().and_then(|h| h.take_announced()) {
                drop(g);
                sig.fire_progress();
                return ParallelStep::CapPark { id };
            }
            let packed = self.runtime.carrier_state.load(Ordering::SeqCst);
            let live = (packed >> 32) as u32;
            let blocked = packed as u32;
            if live > 0 && blocked >= live && !self.runtime.waits.has_pending_wakes() {
                self.idle_gen = g.gen;
                drop(g);
                sig.fire_progress();
                return ParallelStep::Idle;
            }
            g = sig.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Block the pump thread after [`ParallelStep::Idle`] until the run changes state (an answer,
    /// stdin feed, external wake, cap park, stop, or completion).
    pub fn wait(&self) {
        let Some(ref sig) = self.signal else {
            return;
        };
        {
            let mut g = sig.mu.lock().unwrap_or_else(|e| e.into_inner());
            while g.gen == self.idle_gen
                && g.finished.is_none()
                && !self
                    .door
                    .as_ref()
                    .is_some_and(|d| d.has_wake() || d.is_stopped())
                && !self
                    .declared_caps
                    .as_ref()
                    .is_some_and(|h| h.has_announced())
            {
                g = sig.cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        }
        sig.fire_progress();
    }

    /// Shared [`WaitIndex`] for answering parked `DeclaredCapHub` requests or feeding `stdin`.
    pub fn waits(&self) -> &Arc<WaitIndex> {
        &self.runtime.waits
    }

    /// Out-of-band control handle (pause / interrupt / kill / freeze) for the root domain (`#2541`).
    pub fn domain_ctl(&self) -> temen_kernel::DomainControl {
        self.root_world.ctl.clone()
    }

    /// Trigger a live freeze on this [`ParallelRun`] (`#2541`, `#3318`), waking all parked
    /// carriers and the pump wait loop so the next [`Self::step`] drains to `ParallelStep::Done`
    /// carrying `RunOutput::snapshot`.
    pub fn trigger_freeze(&self) {
        self.root_world.ctl.trigger_freeze();
        let _ = self.root_world.trigger_frame_freeze();
        if let Some(ref sig) = self.signal {
            sig.notify();
        }
    }

    /// Mint a [`crate::LiveOfferHandle`] referencing this running domain's
    /// `impl_exports[export_idx]` so another domain (or thawed cut) can invoke it via
    /// [`crate::GrantKind::LiveOffer`] (`#3373`).
    pub fn live_offer(&self, export_idx: u32) -> Result<crate::LiveOfferHandle, Trap> {
        let eng = self.root_world.engine();
        if (export_idx as usize) >= eng.impl_exports().len() {
            return Err(Trap::CapFault);
        }
        Ok(crate::LiveOfferHandle {
            target: Arc::clone(&self.root_world),
            export_idx,
        })
    }

    /// Point-in-time domain-tree and telemetry report when `RunConfig::observe_domains` is enabled (`#3407`).
    pub fn domain_tree_report(&self) -> Option<crate::DomainTreeReport> {
        self.runtime.domain_tree_report()
    }

    /// §22 dispatch table `table_log2` of the root domain (`0` if no `Jit` grant reserved slots).
    pub fn jit_table_log2(&self) -> u8 {
        self.root_world
            .jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .table_log2
    }

    fn finish_cleanup(&mut self) {
        if !self.finished {
            self.finished = true;
            self.runtime.clear_pump_signal();
            if let Some(ref d) = self.door {
                d.detach();
            }
        }
    }
}

impl Drop for ParallelRun {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.runtime.try_stop_all_domains();
            self.runtime.shutdown_all_domains();
            if let Some(jh) = self.spawned_root.take() {
                jh.join();
            }
            self.finish_cleanup();
        } else if self.persistent_root {
            if let Some(jh) = self.spawned_root.take() {
                jh.join();
            }
        }
    }
}
