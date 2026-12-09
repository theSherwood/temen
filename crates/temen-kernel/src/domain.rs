//! [`Domain`], [`DomainControl`], generational handle packing (Invariant 11), and
//! single-lock guest-fiber ownership/migration state transitions (`#3187` / `#3194`).
//!
//! ## Key invariants upheld here
//! - **Invariant 6 (One world / one lifetime):** `Domain` holds one shared `poll_flags: AtomicU64`
//!   and one terminal `Option<ContextExit>`. The first trap, `exit`, or root completion sets
//!   `PollFlags::ENDED` and wakes every waiter in this domain with `WakeReason::Revoked`.
//! - **Invariant 11 (Top byte belongs to guest tag):** 64-bit fiber handles lay out as
//!   `[tag:8][gen:32][slot:24]`. `unpack_fiber_handle` explicitly masks the generation to 32 bits
//!   (`(h >> 24) & 0xFFFF_FFFF`), so any guest pointer tag in bits 56..63 is strictly inert.
//! - **Decision 21 (Lock-free single-carrier fast path):** `multi_carrier: AtomicBool` starts
//!   `false` and flips to `true` with `Release` ordering only when a second Carrier attaches
//!   (`thread.spawn` or concurrent offer admission).
//! - **Red-team refinement #3 (`FIBER_PARKED`, status 2):** A `GuestFiber` parked in `WaitIndex`
//!   transitions `Running -> Parked`, returns `FIBER_PARKED` to its resumer, and becomes `Ready`
//!   when woken so *any* Carrier can claim and resume it exclusively (`FiberResumeClaim::Claimed`).

use crate::budget::BudgetId;
use crate::sync::{
    lock_unpoisoned, wait_unpoisoned, Arc, AtomicBool, AtomicU64, Condvar, Mutex, Ordering,
};
use crate::types::{
    CarrierId, ContextExit, ContextId, ContextKind, ContextState, DomainId, LifecycleHooks,
    PollAction, PollFlags, Trap, WaitKey, WaitableId, WakeReason, MAX_SIG_HANDLER_NEST,
};

/// Returned by [`Domain::try_alloc_durable_slot`] when a durable domain's bounded `ShadowArena`
/// slot pool has no free slots left (`#2804`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ShadowArenaExhausted;
use crate::wait::WaitIndex;

/// Default no-op lifecycle hooks (used when no personality such as `temen-posix` is attached).
pub struct NoopLifecycleHooks;

impl LifecycleHooks for NoopLifecycleHooks {}

/// Late-bound [`LifecycleHooks`] wrapper (`OnceLock`-backed, lock-free after `set()`).
///
/// Lets a personality construct its `LifecycleHooks` implementation holding a [`DomainControl`]
/// for the very [`Domain`] those hooks attach to (used by root setup, `fork`, and `pspawn`).
#[derive(Default)]
pub struct LateHooks {
    inner: std::sync::OnceLock<std::sync::Arc<dyn LifecycleHooks>>,
}

impl LateHooks {
    pub fn new() -> std::sync::Arc<LateHooks> {
        std::sync::Arc::new(LateHooks {
            inner: std::sync::OnceLock::new(),
        })
    }

    /// Install the concrete [`LifecycleHooks`] once before the domain starts executing.
    pub fn set(&self, hooks: std::sync::Arc<dyn LifecycleHooks>) -> bool {
        self.inner.set(hooks).is_ok()
    }
}

impl LifecycleHooks for LateHooks {
    fn take_upcall(&self, domain: DomainId) -> Option<(u32, i64, u64)> {
        self.inner.get()?.take_upcall(domain)
    }

    fn upcall_finished(&self, domain: DomainId) {
        if let Some(h) = self.inner.get() {
            h.upcall_finished(domain);
        }
    }

    fn should_restart_park(&self, domain: DomainId) -> bool {
        self.inner
            .get()
            .is_some_and(|h| h.should_restart_park(domain))
    }

    fn on_domain_exit(&self, domain: DomainId, exit: &ContextExit) {
        if let Some(h) = self.inner.get() {
            h.on_domain_exit(domain, exit);
        }
    }
}

/// Slot bit width for 64-bit fiber handles (`[tag:8][gen:32][slot:24]` — Invariant 11).
const FIBER_SLOT_BITS: u32 = 24;
const FIBER_SLOT_MASK: u64 = (1u64 << FIBER_SLOT_BITS) - 1;
const FIBER_GEN_MASK: u64 = 0xFFFF_FFFF;

/// Pack a `(slot, generation)` pair into a 64-bit guest fiber handle obeying Invariant 11:
/// bits 0..24 = slot, bits 24..56 = generation (32 bits), bits 56..64 = 0 (reserved for guest tag).
#[inline]
pub const fn pack_fiber_handle(slot: u32, gen: u32) -> i64 {
    let lo = (slot as u64) & FIBER_SLOT_MASK;
    let mid = ((gen as u64) & FIBER_GEN_MASK) << FIBER_SLOT_BITS;
    (lo | mid) as i64
}

/// Unpack a guest fiber handle, masking out the top byte (bits 56..63) per Invariant 11 so any
/// guest pointer tag is strictly inert.
#[inline]
pub const fn unpack_fiber_handle(handle: i64) -> (u32, u32) {
    let raw = handle as u64;
    let slot = (raw & FIBER_SLOT_MASK) as u32;
    let gen = ((raw >> FIBER_SLOT_BITS) & FIBER_GEN_MASK) as u32;
    (slot, gen)
}

/// Generational handle slot for a thread or fiber context.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HandleSlot {
    pub slot: u32,
    pub gen: u32,
}

/// Exclusive ownership / migration state of a `GuestFiber` (replaces `fiber_registry.rs`'s
/// separate atomic + 4-lock-hold protocol with one state transition under the domain lock).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FiberSlotState {
    /// Created via `cont.new`, never resumed yet (or yielded via `suspend`), ready to be claimed.
    Suspended,
    /// Currently executing on `carrier`. Any concurrent `cont.resume` sees `FiberFault`.
    Running { carrier: CarrierId },
    /// Parked in [`WaitIndex`] (returned `FIBER_PARKED` status 2 to its resumer). Not yet woken.
    Parked { key: WaitKey },
    /// Was parked in `WaitIndex` and has now been woken with `reason`; ready for any Carrier's
    /// next `cont.resume` to claim and re-execute (Invariant 7).
    WakeReady { reason: WakeReason },
    /// Completed (returned or trapped); slot is dead and any further `cont.resume` traps
    /// `FiberFault`.
    Done,
}

/// Result of attempting to claim a `GuestFiber` for `cont.resume`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FiberResumeClaim {
    /// Claimed exclusively for `carrier`. `wake` is `Some(reason)` if resuming from a `WakeReady`
    /// park (so the engine re-executes per Invariant 7), or `None` for initial/suspended resume.
    Claimed {
        ctx: ContextId,
        wake: Option<WakeReason>,
    },
    /// Fiber is still parked in `WaitIndex` (`FIBER_PARKED` = 3 — caller gets status 3 without
    /// blocking).
    StillParked,
    /// Handle named a fiber that already returned (`(-EBADF, 0)`, Invariant 5 / `#2667`).
    Spent,
    /// Forged handle (generation never issued) or already running on another Carrier ->
    /// `Trap::FiberFault`.
    Fault,
}

/// Result of polling a `GuestFiber`'s readiness (used by guest schedulers / `cont.poll`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FiberPoll {
    StillParked,
    ClaimedReady,
    NotParked,
    Fault,
}

/// Kernel metadata tracked for every live [`Context`] in a [`Domain`].
#[derive(Clone, Debug)]
pub struct ContextMeta {
    pub id: ContextId,
    pub kind: ContextKind,
    pub state: ContextState,
    /// Optional durable shadow-arena slot (uniform for ALL `ContextKind`s — closes `#2804`).
    pub durable_slot: Option<u32>,
}

#[derive(Clone)]
struct FiberEntry {
    gen: u32,
    ctx: ContextId,
    state: FiberSlotState,
}

#[derive(Clone)]
struct DomainTable {
    next_ctx: u32,
    contexts: Vec<ContextMeta>,
    fibers: Vec<Option<FiberEntry>>,
    /// Highest generation ever issued per slot (`None` if never issued), so we can distinguish a
    /// **spent** handle (`gen <= last_gen` on a finished/recycled slot -> `(-EBADF, 0)`, `#2667`)
    /// from a **forged** handle (unissued slot or `gen > last_gen` -> `Trap::FiberFault`).
    fiber_issued_gen: Vec<Option<u32>>,
    free_fiber_slots: Vec<u32>,
    free_fiber_ctxs: Vec<ContextId>,
    terminal: Option<ContextExit>,
    paused: bool,
    /// Declared durable shadow arena for this domain (`Memory.shadow`), if any.
    shadow: Option<temen_ir::durable_abi::ShadowArena>,
    /// Bitmask of allocated shadow-arena slots (`bit s == 1` => slot `s` is live). Slot `0` is
    /// permanently owned by `ContextKind::Root` when `shadow.is_some()`.
    durable_slots: u64,
    /// Non-interposable provenance attestation (`CAP_SELF` op 4).
    attestation: crate::types::Attestation,
}

/// Opaque snapshot of a [`Domain`]'s context/fiber table for deterministic debugger time-travel.
#[derive(Clone)]
pub struct DomainTableSnapshot(DomainTable);

/// One isolation domain: one window identity, one lifetime (Invariant 6), one shared safepoint
/// poll word (`poll`), one `multi_carrier` latch (Decision 21), and one context/fiber registry.
pub struct Domain {
    pub id: DomainId,
    pub budget: BudgetId,
    /// Shared safepoint poll word. Read-only on the hot path (L1-shared across Carriers); `VmCtx`
    /// points directly at this `AtomicU64` at offset 0 (red-team refinement #2).
    poll: Arc<AtomicU64>,
    /// Decision 21: `false` while only one Carrier runs this domain (lock-free fast path); flips
    /// `true` (`Release`) before a second Carrier begins executing in this domain.
    multi_carrier: AtomicBool,
    /// Lock-free gate for [`Self::shadow_arena`]: `false` on all non-durable runs so fiber/cap
    /// hot paths never lock `table` just to discover `shadow == None`.
    has_shadow: AtomicBool,
    table: Mutex<DomainTable>,
    /// Real wakeable pause gate (`DomainControl::set_paused(false)` / `end()` / `kill()` notify).
    pause_cv: Condvar,
    hooks: std::sync::Arc<dyn LifecycleHooks>,
}

impl Domain {
    /// Create a new domain with its root `ContextId(0)` registered.
    pub fn new(
        id: DomainId,
        budget: BudgetId,
        hooks: std::sync::Arc<dyn LifecycleHooks>,
    ) -> Arc<Domain> {
        let root = ContextMeta {
            id: ContextId(0),
            kind: ContextKind::Root,
            state: ContextState::Runnable,
            durable_slot: None,
        };
        Arc::new(Domain {
            id,
            budget,
            poll: Arc::new(AtomicU64::new(0)),
            multi_carrier: AtomicBool::new(false),
            has_shadow: AtomicBool::new(false),
            table: Mutex::new(DomainTable {
                next_ctx: 1,
                contexts: vec![root],
                fibers: Vec::new(),
                fiber_issued_gen: Vec::new(),
                free_fiber_slots: Vec::new(),
                free_fiber_ctxs: Vec::new(),
                terminal: None,
                paused: false,
                shadow: None,
                durable_slots: 0,
                attestation: crate::types::Attestation::default(),
            }),
            pause_cv: Condvar::new(),
            hooks,
        })
    }

    /// Return this domain's non-interposable [`crate::types::Attestation`].
    pub fn attestation(&self) -> crate::types::Attestation {
        lock_unpoisoned(&self.table).attestation
    }

    /// Set this domain's [`crate::types::Attestation`] (called on child spawn or durable thaw).
    pub fn set_attestation(&self, attestation: crate::types::Attestation) {
        lock_unpoisoned(&self.table).attestation = attestation;
    }

    /// Access the shared safepoint poll word (`VmCtx.domain_poll` points here).
    #[inline]
    pub fn poll_word(&self) -> &AtomicU64 {
        &self.poll
    }

    /// Clone the `Arc<AtomicU64>` poll word handle (for engine state / tests).
    pub fn poll_arc(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.poll)
    }

    /// Fast-path read of the current safepoint poll flags.
    #[inline]
    pub fn poll_flags(&self) -> PollFlags {
        PollFlags(self.poll.load(Ordering::Acquire))
    }

    /// Decision 21: whether this domain has transitioned to multi-carrier execution.
    #[inline]
    pub fn is_multi_carrier(&self) -> bool {
        self.multi_carrier.load(Ordering::Acquire)
    }

    /// Latch multi-carrier mode (`Release`) before handing work to a second Carrier.
    #[inline]
    pub fn promote_multi_carrier(&self) {
        self.multi_carrier.store(true, Ordering::Release);
    }

    /// Configure (or clear, e.g. on `execve`) the declared durable [`ShadowArena`] for this domain.
    /// When `Some(arena)` with `arena.contexts() > 0`, slot `0` is permanently assigned to `Root`.
    pub fn configure_shadow(&self, shadow: Option<temen_ir::durable_abi::ShadowArena>) {
        let mut t = lock_unpoisoned(&self.table);
        let active = shadow.filter(|a| a.contexts() > 0);
        t.shadow = active;
        t.durable_slots = if active.is_some() { 1 } else { 0 };
        self.has_shadow.store(active.is_some(), Ordering::Release);
        if let Some(root) = t.contexts.first_mut() {
            root.durable_slot = active.map(|_| 0);
        }
    }

    /// Fast-path check for whether this domain has a declared durable [`ShadowArena`].
    #[inline]
    pub fn has_shadow_arena(&self) -> bool {
        self.has_shadow.load(Ordering::Relaxed)
    }

    /// Return the domain's declared durable [`ShadowArena`], if any.
    #[inline]
    pub fn shadow_arena(&self) -> Option<temen_ir::durable_abi::ShadowArena> {
        if !self.has_shadow.load(Ordering::Acquire) {
            return None;
        }
        lock_unpoisoned(&self.table).shadow
    }

    /// Allocate a bounded durable shadow-arena slot for a non-root context (`Thread`,
    /// `GuestFiber`, or `ServeHandler` — `#2804`).
    ///
    /// - Non-durable domain (`shadow == None`): returns `Ok(None)`.
    /// - Durable domain with a free slot in `1..contexts.min(64)`: marks it live and returns
    ///   `Ok(Some(slot))`.
    /// - Durable domain whose shadow-arena slots are exhausted: returns `Err(ShadowArenaExhausted)`
    ///   so callers fail probeably (`-EAGAIN` for `ServeHandler`, `ThreadFault` for
    ///   `thread.spawn`, `FiberFault` for `cont.new`).
    pub fn try_alloc_durable_slot(&self) -> Result<Option<u32>, ShadowArenaExhausted> {
        let mut t = lock_unpoisoned(&self.table);
        let Some(arena) = t.shadow else {
            return Ok(None);
        };
        let cap = arena
            .contexts()
            .min(temen_ir::durable_abi::MAX_SHADOW_CONTEXTS) as u32;
        for slot in 1..cap {
            let bit = 1u64 << slot;
            if t.durable_slots & bit == 0 {
                t.durable_slots |= bit;
                return Ok(Some(slot));
            }
        }
        Err(ShadowArenaExhausted)
    }

    /// Allocate a shadow-arena slot for a spawned `thread.spawn` vCPU from the top of the arena
    /// downward (`ctx_ceiling()..=1`), matching `ShadowContexts::reserve` (`#2804` / `#3034`).
    pub fn try_alloc_durable_thread_slot(&self) -> Result<Option<u32>, ShadowArenaExhausted> {
        let mut t = lock_unpoisoned(&self.table);
        let Some(arena) = t.shadow else {
            return Ok(None);
        };
        let cap = arena
            .contexts()
            .min(temen_ir::durable_abi::MAX_SHADOW_CONTEXTS) as u32;
        for slot in (1..cap).rev() {
            let bit = 1u64 << slot;
            if t.durable_slots & bit == 0 {
                t.durable_slots |= bit;
                return Ok(Some(slot));
            }
        }
        Err(ShadowArenaExhausted)
    }

    /// Reserve a specific shadow-arena `slot` (used on thaw to restore captured slot assignments).
    pub fn reserve_durable_slot(&self, slot: u32) -> bool {
        let mut t = lock_unpoisoned(&self.table);
        let Some(arena) = t.shadow else {
            return false;
        };
        let cap = arena
            .contexts()
            .min(temen_ir::durable_abi::MAX_SHADOW_CONTEXTS) as u32;
        if slot == 0 || slot >= cap {
            return false;
        }
        let bit = 1u64 << slot;
        if t.durable_slots & bit != 0 {
            return false;
        }
        t.durable_slots |= bit;
        true
    }

    /// Release a previously allocated non-root shadow-arena slot back to the pool.
    pub fn free_durable_slot(&self, slot: u32) {
        if slot == 0 || slot >= 64 {
            return;
        }
        let mut t = lock_unpoisoned(&self.table);
        t.durable_slots &= !(1u64 << slot);
    }

    /// Compute the guest-memory base offset for `slot` (`0` if non-durable or `slot == None`).
    pub fn durable_shadow_base(&self, slot: Option<u32>) -> u64 {
        let Some(s) = slot else {
            return 0;
        };
        lock_unpoisoned(&self.table)
            .shadow
            .map_or(0, |a| a.region_base(s as usize))
    }

    /// Register a new `Thread` or `ServeHandler` context in this domain.
    pub fn register_context(&self, kind: ContextKind, durable_slot: Option<u32>) -> ContextId {
        let mut t = lock_unpoisoned(&self.table);
        let id = ContextId(t.next_ctx);
        t.next_ctx += 1;
        t.contexts.push(ContextMeta {
            id,
            kind,
            state: ContextState::Runnable,
            durable_slot,
        });
        if matches!(kind, ContextKind::Thread) {
            self.promote_multi_carrier();
        }
        id
    }

    /// Mark a non-root context finished and automatically release its durable shadow slot.
    pub fn finish_context(&self, ctx: ContextId) {
        let mut t = lock_unpoisoned(&self.table);
        if let Some(m) = t.contexts.get_mut(ctx.0 as usize) {
            m.state = ContextState::Done;
            if let Some(slot) = m.durable_slot.take() {
                if slot > 0 && slot < 64 {
                    t.durable_slots &= !(1u64 << slot);
                }
            }
        }
    }

    /// True if any `ContextKind::Thread` context in this domain has not finished yet.
    pub fn has_live_threads(&self) -> bool {
        let t = lock_unpoisoned(&self.table);
        t.contexts.iter().any(|m| {
            matches!(m.kind, ContextKind::Thread) && !matches!(m.state, ContextState::Done)
        })
    }

    /// Allocate a new `GuestFiber` context and generational handle (`[0:8][gen:32][slot:24]`).
    pub fn create_fiber(&self, durable_slot: Option<u32>) -> (ContextId, i64) {
        let mut t = lock_unpoisoned(&self.table);
        let ctx = if let Some(reused) = t.free_fiber_ctxs.pop() {
            t.contexts[reused.0 as usize] = ContextMeta {
                id: reused,
                kind: ContextKind::GuestFiber,
                state: ContextState::Suspended,
                durable_slot,
            };
            reused
        } else {
            let ctx = ContextId(t.next_ctx);
            t.next_ctx += 1;
            t.contexts.push(ContextMeta {
                id: ctx,
                kind: ContextKind::GuestFiber,
                state: ContextState::Suspended,
                durable_slot,
            });
            ctx
        };
        let (slot, gen) = if let Some(free) = t.free_fiber_slots.pop() {
            let gen = t.fiber_issued_gen[free as usize].map_or(0, |g| g.wrapping_add(1));
            t.fibers[free as usize] = Some(FiberEntry {
                gen,
                ctx,
                state: FiberSlotState::Suspended,
            });
            t.fiber_issued_gen[free as usize] = Some(gen);
            (free, gen)
        } else {
            let idx = t.fibers.len() as u32;
            let gen = 0u32;
            t.fibers.push(Some(FiberEntry {
                gen,
                ctx,
                state: FiberSlotState::Suspended,
            }));
            t.fiber_issued_gen.push(Some(gen));
            (idx, gen)
        };
        (ctx, pack_fiber_handle(slot, gen))
    }

    /// Exclusively claim a `GuestFiber` for `cont.resume` on `carrier` (masks top guest tag byte
    /// per Invariant 11).
    pub fn claim_fiber_resume(&self, handle: i64, carrier: CarrierId) -> FiberResumeClaim {
        let (slot, gen) = unpack_fiber_handle(handle);
        let mut t = lock_unpoisoned(&self.table);
        let Some(Some(issued)) = t.fiber_issued_gen.get(slot as usize).copied() else {
            return FiberResumeClaim::Fault;
        };
        if gen > issued {
            // Generation never issued for this slot -> forged handle traps FiberFault.
            return FiberResumeClaim::Fault;
        }
        let Some(Some(entry)) = t.fibers.get_mut(slot as usize) else {
            // Slot previously issued this generation and is now finished -> spent (-EBADF, #2667).
            return FiberResumeClaim::Spent;
        };
        if entry.gen != gen {
            // Earlier generation of a recycled slot -> spent (-EBADF, #2667).
            return FiberResumeClaim::Spent;
        }
        match entry.state {
            FiberSlotState::Suspended => {
                entry.state = FiberSlotState::Running { carrier };
                let ctx = entry.ctx;
                if let Some(m) = t.contexts.get_mut(ctx.0 as usize) {
                    m.state = ContextState::Running { carrier };
                }
                FiberResumeClaim::Claimed { ctx, wake: None }
            }
            FiberSlotState::WakeReady { reason } => {
                entry.state = FiberSlotState::Running { carrier };
                let ctx = entry.ctx;
                if let Some(m) = t.contexts.get_mut(ctx.0 as usize) {
                    m.state = ContextState::Running { carrier };
                }
                FiberResumeClaim::Claimed {
                    ctx,
                    wake: Some(reason),
                }
            }
            FiberSlotState::Parked { .. } => FiberResumeClaim::StillParked,
            FiberSlotState::Running { .. } => FiberResumeClaim::Fault,
            FiberSlotState::Done => FiberResumeClaim::Spent,
        }
    }

    /// Transition a running `GuestFiber` back to `Suspended` (when it executes `suspend`).
    pub fn suspend_fiber(&self, handle: i64) -> bool {
        let (slot, gen) = unpack_fiber_handle(handle);
        let mut t = lock_unpoisoned(&self.table);
        let Some(Some(entry)) = t.fibers.get_mut(slot as usize) else {
            return false;
        };
        if entry.gen != gen || !matches!(entry.state, FiberSlotState::Running { .. }) {
            return false;
        }
        entry.state = FiberSlotState::Suspended;
        let ctx = entry.ctx;
        if let Some(m) = t.contexts.get_mut(ctx.0 as usize) {
            m.state = ContextState::Suspended;
        }
        true
    }

    /// Mark a running `GuestFiber` as `Parked { key }` (`FIBER_PARKED` = 3 — red-team #3).
    /// Returns `false` if a concurrent wake already promoted it to `WakeReady` before park
    /// publication completed!
    pub fn mark_fiber_parked(&self, handle: i64, key: WaitKey) -> bool {
        let (slot, gen) = unpack_fiber_handle(handle);
        let mut t = lock_unpoisoned(&self.table);
        let Some(Some(entry)) = t.fibers.get_mut(slot as usize) else {
            return false;
        };
        if entry.gen != gen {
            return false;
        }
        match entry.state {
            FiberSlotState::Running { .. } => {
                entry.state = FiberSlotState::Parked { key };
                let ctx = entry.ctx;
                if let Some(m) = t.contexts.get_mut(ctx.0 as usize) {
                    m.state = ContextState::Parked {
                        key,
                        deadline: None,
                        interruptible: true,
                    };
                }
                true
            }
            FiberSlotState::WakeReady { .. } => false,
            _ => false,
        }
    }

    /// Notify a parked `GuestFiber` (by `ContextId`, invoked from `WaitIndex`'s wake path) so any
    /// Carrier can claim and resume it next.
    pub fn wake_fiber_by_ctx(&self, ctx: ContextId, reason: WakeReason) -> bool {
        let mut t = lock_unpoisoned(&self.table);
        for entry in t.fibers.iter_mut().flatten() {
            if entry.ctx == ctx {
                if matches!(
                    entry.state,
                    FiberSlotState::Parked { .. } | FiberSlotState::Running { .. }
                ) {
                    entry.state = FiberSlotState::WakeReady { reason };
                    if let Some(m) = t.contexts.get_mut(ctx.0 as usize) {
                        m.state = ContextState::Runnable;
                    }
                    return true;
                }
                return false;
            }
        }
        false
    }

    /// Restore a thawed `GuestFiber` at its exact generational handle `(slot, gen)` so handles
    /// spilled inside the guest's durable shadow frames remain valid after thaw.
    pub fn restore_fiber(
        &self,
        slot: u32,
        gen: u32,
        durable_slot: Option<u32>,
    ) -> Option<(ContextId, i64)> {
        /// Maximum fiber slot index accepted on thaw (DoS guard against OOM table resize).
        const MAX_FIBER_SLOTS: u32 = 65_536;
        if slot >= MAX_FIBER_SLOTS {
            return None;
        }
        let mut t = lock_unpoisoned(&self.table);
        let idx = slot as usize;
        if idx >= t.fibers.len() {
            t.fibers.resize_with(idx + 1, || None);
            t.fiber_issued_gen.resize(idx + 1, None);
        }
        if t.fibers[idx].is_some() {
            return None;
        }
        let ctx = ContextId(t.next_ctx);
        t.next_ctx += 1;
        t.contexts.push(ContextMeta {
            id: ctx,
            kind: ContextKind::GuestFiber,
            state: ContextState::Suspended,
            durable_slot,
        });
        t.fibers[idx] = Some(FiberEntry {
            gen,
            ctx,
            state: FiberSlotState::Suspended,
        });
        let updated = t.fiber_issued_gen[idx].map_or(gen, |prev| prev.max(gen));
        t.fiber_issued_gen[idx] = Some(updated);
        t.free_fiber_slots.retain(|&s| s != slot);
        Some((ctx, pack_fiber_handle(slot, gen)))
    }

    /// Snapshot live fiber handles `(slot, gen, ctx, durable_slot)` for durable freeze capture.
    pub fn live_fibers(&self) -> Vec<(u32, u32, ContextId, Option<u32>)> {
        let t = lock_unpoisoned(&self.table);
        t.fibers
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                let e = entry.as_ref()?;
                let dslot = t
                    .contexts
                    .get(e.ctx.0 as usize)
                    .and_then(|m| m.durable_slot);
                Some((slot as u32, e.gen, e.ctx, dslot))
            })
            .collect()
    }

    /// Restore a recycled free fiber slot preserving its next-to-issue generation counter across
    /// thaw so stale handles to earlier occupants stay rejected (`#2667`) and the next `cont.new`
    /// issues `(slot, next_gen)`.
    pub fn restore_free_fiber(&self, slot: u32, next_gen: u32) -> bool {
        let mut t = lock_unpoisoned(&self.table);
        let idx = slot as usize;
        if idx >= t.fibers.len() {
            t.fibers.resize_with(idx + 1, || None);
            t.fiber_issued_gen.resize(idx + 1, None);
        }
        if t.fibers[idx].is_some() {
            return false;
        }
        if next_gen > 0 {
            let issued = next_gen.wrapping_sub(1);
            let updated = t.fiber_issued_gen[idx].map_or(issued, |prev| prev.max(issued));
            t.fiber_issued_gen[idx] = Some(updated);
        }
        if !t.free_fiber_slots.contains(&slot) {
            t.free_fiber_slots.push(slot);
        }
        true
    }

    /// Snapshot free recycled fiber slots `(slot, next_gen)` for durable freeze capture, matching
    /// `temen-interp`'s bumped free-slot generation convention (`issued_gen + 1`).
    pub fn free_fiber_generations(&self) -> Vec<(u32, u32)> {
        let t = lock_unpoisoned(&self.table);
        t.fibers
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                if entry.is_some() {
                    return None;
                }
                let issued = t.fiber_issued_gen.get(slot).copied().flatten()?;
                Some((slot as u32, issued.wrapping_add(1)))
            })
            .collect()
    }

    /// Mark a `GuestFiber` completed and recycle its slot with a fresh generation so stale handles
    /// return `Spent` (`-EBADF`, `#2667`) and unissued handles trap `FiberFault`.
    pub fn finish_fiber(&self, handle: i64) -> bool {
        let (slot, gen) = unpack_fiber_handle(handle);
        let mut t = lock_unpoisoned(&self.table);
        let Some(entry_opt) = t.fibers.get_mut(slot as usize) else {
            return false;
        };
        let Some(entry) = entry_opt else {
            return false;
        };
        if entry.gen != gen {
            return false;
        }
        let ctx = entry.ctx;
        *entry_opt = None;
        t.free_fiber_slots.push(slot);
        let (dslot, is_fiber) = if let Some(m) = t.contexts.get_mut(ctx.0 as usize) {
            m.state = ContextState::Done;
            (m.durable_slot.take(), m.kind == ContextKind::GuestFiber)
        } else {
            (None, false)
        };
        if let Some(dslot) = dslot {
            if dslot > 0 && dslot < 64 {
                t.durable_slots &= !(1u64 << dslot);
            }
        }
        if is_fiber {
            t.free_fiber_ctxs.push(ctx);
        }
        true
    }

    /// Check whether this domain has reached a terminal exit (Invariant 6).
    pub fn terminal_exit(&self) -> Option<ContextExit> {
        lock_unpoisoned(&self.table).terminal.clone()
    }

    /// Record the domain's first terminal exit and set `PollFlags::ENDED`. Returns `true` if this
    /// call was the first to terminate the domain (invoking `LifecycleHooks::on_domain_exit`).
    pub fn record_terminal(&self, exit: ContextExit) -> bool {
        let first = {
            let mut t = lock_unpoisoned(&self.table);
            let first = if t.terminal.is_some() {
                false
            } else {
                t.terminal = Some(exit.clone());
                true
            };
            self.poll.fetch_or(PollFlags::ENDED, Ordering::Release);
            self.pause_cv.notify_all();
            first
        };
        if first {
            self.hooks.on_domain_exit(self.id, &exit);
        }
        first
    }

    /// Non-blocking twin of [`Self::record_terminal`] for callers that must never block on a mutex
    /// (e.g. a browser main thread calling `RunDoor::stop()`). Returns `None` if the table lock is
    /// busy, or `Some(first)` once recorded and `PollFlags::ENDED` is set.
    #[cfg(not(loom))]
    pub fn try_record_terminal(&self, exit: ContextExit) -> Option<bool> {
        let first = {
            let mut t = match self.table.try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => return None,
            };
            let first = if t.terminal.is_some() {
                false
            } else {
                t.terminal = Some(exit.clone());
                true
            };
            self.poll.fetch_or(PollFlags::ENDED, Ordering::Release);
            self.pause_cv.notify_all();
            first
        };
        if first {
            self.hooks.on_domain_exit(self.id, &exit);
        }
        Some(first)
    }

    /// Clear `terminal` and `ENDED`/`KILL` poll flags when a deterministic debugger rewinds past
    /// an earlier exit or trap (`RuntimeDebugSession::undo_to` / `seek`).
    pub fn clear_terminal_for_rewind(&self) {
        let mut t = lock_unpoisoned(&self.table);
        t.terminal = None;
        self.poll
            .fetch_and(!(PollFlags::ENDED | PollFlags::KILL), Ordering::Release);
    }

    /// Snapshot the domain's context/fiber metadata table for a deterministic debugger checkpoint.
    pub fn snapshot_table_for_debug(&self) -> DomainTableSnapshot {
        DomainTableSnapshot(lock_unpoisoned(&self.table).clone())
    }

    /// Restore the domain's context/fiber metadata table from a debugger checkpoint snapshot.
    pub fn restore_table_for_debug(&self, snap: &DomainTableSnapshot) {
        let mut t = lock_unpoisoned(&self.table);
        *t = snap.0.clone();
        self.has_shadow.store(t.shadow.is_some(), Ordering::Release);
        self.poll
            .fetch_and(!(PollFlags::ENDED | PollFlags::KILL), Ordering::Release);
    }

    /// True if this domain is currently paused (`DomainControl::set_paused(true)`).
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.poll_flags().contains(PollFlags::PAUSED)
    }

    /// True if a durable freeze quiesce has been requested on this domain.
    #[inline]
    pub fn is_freezing(&self) -> bool {
        self.poll_flags().contains(PollFlags::FREEZE)
    }

    /// True if a deliverable async upcall is armed on this domain (`^C` pre-park race check).
    #[inline]
    pub fn is_interrupt_pending(&self) -> bool {
        let f = self.poll_flags();
        f.contains(PollFlags::UPCALL) && !f.contains(PollFlags::PAUSED)
    }

    /// Block the calling OS-thread Carrier on this domain's real `Condvar` pause gate until
    /// `DomainControl::set_paused(false)`, `trigger_freeze()`, `end()`, or `kill()` wakes it.
    ///
    /// Returns `true` if the domain resumed normally (or is unwinding for freeze), `false` if the
    /// domain ended or was killed while paused.
    pub fn wait_while_paused(&self) -> bool {
        let mut t = lock_unpoisoned(&self.table);
        while t.paused
            && t.terminal.is_none()
            && !self.poll_flags().contains(PollFlags::KILL)
            && !self.poll_flags().contains(PollFlags::ENDED)
            && !self.poll_flags().contains(PollFlags::FREEZE)
        {
            t = wait_unpoisoned(&self.pause_cv, t);
        }
        t.terminal.is_none()
            && !self.poll_flags().contains(PollFlags::KILL)
            && !self.poll_flags().contains(PollFlags::ENDED)
    }

    /// Interpret non-zero [`PollFlags`] observed at a safepoint on a context currently nested
    /// `upcall_depth` async upcalls deep.
    ///
    /// When `upcall_depth >= MAX_SIG_HANDLER_NEST`, `PollFlags::UPCALL` is **left set** for
    /// sibling contexts and `PollAction::Continue` is returned without calling `take_upcall`.
    pub fn evaluate_poll(&self, flags: PollFlags, upcall_depth: usize) -> PollAction {
        if flags.contains(PollFlags::ENDED) {
            let trap = self
                .terminal_exit()
                .and_then(|e| e.as_trap())
                .unwrap_or(Trap::Killed);
            return PollAction::Terminate(trap);
        }
        if flags.contains(PollFlags::KILL) {
            return PollAction::Terminate(Trap::Killed);
        }
        if flags.contains(PollFlags::FREEZE) {
            return PollAction::Freeze;
        }
        if flags.contains(PollFlags::PAUSED) {
            return PollAction::Pause;
        }
        if flags.contains(PollFlags::UPCALL) {
            if upcall_depth >= MAX_SIG_HANDLER_NEST {
                // Per-context ceiling reached: do NOT clear domain-wide UPCALL so siblings can
                // still consume deliverable upcalls (`#3202`).
                return PollAction::Continue;
            }
            if let Some((func_idx, arg, alt_data_sp)) = self.hooks.take_upcall(self.id) {
                return PollAction::Upcall {
                    func_idx,
                    arg,
                    alt_data_sp,
                };
            }
            // No pending upcall left — clear the bit cleanly.
            self.poll.fetch_and(!PollFlags::UPCALL, Ordering::AcqRel);
        }
        PollAction::Continue
    }

    /// Access this domain's [`LifecycleHooks`].
    pub fn hooks(&self) -> &std::sync::Arc<dyn LifecycleHooks> {
        &self.hooks
    }
}

/// Cloneable control handle handed to personalities / embedders with the 4 OS-neutral verbs
/// (`#3187` decision 6): `set_paused`, `interrupt_parks`, `arm_upcall`, `end`.
#[derive(Clone)]
pub struct DomainControl {
    domain: Arc<Domain>,
    waits: Arc<WaitIndex>,
}

impl DomainControl {
    pub fn new(domain: Arc<Domain>, waits: Arc<WaitIndex>) -> DomainControl {
        DomainControl { domain, waits }
    }

    pub fn domain_id(&self) -> DomainId {
        self.domain.id
    }

    /// Access the shared [`WaitIndex`] (e.g., for personality-owned waitable object notifications).
    pub fn waits(&self) -> &Arc<WaitIndex> {
        &self.waits
    }

    /// Verb 1: pause or resume all contexts in this domain (job control `SIGSTOP`/`SIGCONT`,
    /// debugger pause, or freeze quiesce).
    ///
    /// Uses a real wakeable `Condvar` gate on [`Domain`] and updates [`WaitIndex`]'s
    /// `paused_domains` set (`#1171` stopped-reader withholding).
    pub fn set_paused(&self, paused: bool) {
        {
            let mut t = lock_unpoisoned(&self.domain.table);
            t.paused = paused;
            if paused {
                self.domain
                    .poll
                    .fetch_or(PollFlags::PAUSED, Ordering::Release);
            } else {
                self.domain
                    .poll
                    .fetch_and(!PollFlags::PAUSED, Ordering::Release);
                self.domain.pause_cv.notify_all();
            }
        }
        self.waits.set_domain_paused(self.domain.id, paused);
    }

    /// Request a durable freeze quiesce on this domain: sets `PollFlags::FREEZE`, wakes any
    /// paused Carriers out of the pause gate, and wakes all parked waiters in this domain with
    /// [`WakeReason::Freeze`] so every context unwinds cleanly into its shadow slot.
    pub fn trigger_freeze(&self) -> u32 {
        {
            let _t = lock_unpoisoned(&self.domain.table);
            self.domain
                .poll
                .fetch_or(PollFlags::FREEZE, Ordering::Release);
            self.domain.pause_cv.notify_all();
        }
        self.waits
            .wake_domain(self.domain.id, WakeReason::Freeze, false)
    }

    /// Clear `PollFlags::FREEZE` (e.g., after a domain completes an internal checkpoint or thaw).
    pub fn clear_freeze(&self) {
        self.domain
            .poll
            .fetch_and(!PollFlags::FREEZE, Ordering::Release);
    }

    /// Verb 2: interrupt all interruptible parks in this domain (`^C` / `-EINTR`) while an
    /// interrupt is still pending (`Domain::is_interrupt_pending`). Strictly scoped to
    /// `self.domain.id` (Invariant 12).
    ///
    /// Checking `is_interrupt_pending()` under `WaitIndex`'s lock ensures a delayed
    /// `interrupt_parks()` cannot spuriously interrupt a *new* park registered after the
    /// triggering upcall was already consumed and disarmed (e.g., a `SIGINT` handler that
    /// `longjmp`s into a subsequent blocking `read(0)`).
    pub fn interrupt_parks(&self) -> u32 {
        self.waits
            .wake_domain_if(self.domain.id, WakeReason::Interrupted, true, || {
                self.domain.is_interrupt_pending()
            })
    }

    /// Verb 3: arm an async upcall at the next safepoint (e.g., Bash `SIGINT` trap).
    pub fn arm_upcall(&self) {
        self.domain
            .poll
            .fetch_or(PollFlags::UPCALL, Ordering::Release);
    }

    /// Clear `PollFlags::UPCALL` when a personality masks or clears all deliverable upcalls.
    pub fn disarm_upcall(&self) {
        self.domain
            .poll
            .fetch_and(!PollFlags::UPCALL, Ordering::Release);
    }

    /// Wake all waiters on a personality-owned waitable object with `reason` (e.g.,
    /// `WakeReason::Ready` for `waitpid(WUNTRACED|WCONTINUED)` or `feed_terminal`).
    pub fn notify_object_all(&self, id: WaitableId, reason: WakeReason) -> u32 {
        self.waits.notify_all(WaitKey::Object(id), reason)
    }

    /// Wake up to `count` FIFO waiters on a personality-owned waitable object with `reason`.
    pub fn notify_object(&self, id: WaitableId, count: u32, reason: WakeReason) -> u32 {
        self.waits.notify(WaitKey::Object(id), count, reason)
    }

    /// Verb 4: terminate this domain with `exit` (Invariant 6: one lifetime) and revoke all
    /// domain waiters so none can hang (`#3225`).
    pub fn end(&self, exit: ContextExit) -> bool {
        let first = self.domain.record_terminal(exit);
        self.waits.revoke_domain(self.domain.id);
        first
    }

    /// Clear terminal exit and wait revocation markers when rewinding a time-travel debug
    /// checkpoint.
    pub fn clear_terminal_for_rewind(&self) {
        self.domain.clear_terminal_for_rewind();
        self.waits.clear_domain_revoked(self.domain.id);
    }

    /// Arm a fatal external kill on this domain (terminates with [`Trap::Killed`], distinct from
    /// [`Trap::OutOfFuel`]).
    pub fn kill(&self) {
        {
            let _t = lock_unpoisoned(&self.domain.table);
            self.domain
                .poll
                .fetch_or(PollFlags::KILL, Ordering::Release);
            self.domain.pause_cv.notify_all();
        }
        self.waits.revoke_domain(self.domain.id);
    }

    /// Arm a freeze quiesce request on this domain.
    pub fn request_freeze(&self) {
        self.domain
            .poll
            .fetch_or(PollFlags::FREEZE, Ordering::Release);
        self.waits
            .wake_domain(self.domain.id, WakeReason::Freeze, false);
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use crate::types::MemSpaceId;

    #[test]
    fn fiber_handle_ignores_top_guest_tag_byte_invariant_11() {
        let domain = Domain::new(DomainId(0), BudgetId::ROOT, Arc::new(NoopLifecycleHooks));
        let (ctx, handle) = domain.create_fiber(None);
        // Stamp an arbitrary non-zero guest tag into bits 56..63.
        let tagged = ((handle as u64) | (0xABu64 << 56)) as i64;
        assert_eq!(unpack_fiber_handle(handle), unpack_fiber_handle(tagged));
        assert_eq!(
            domain.claim_fiber_resume(tagged, CarrierId(0)),
            FiberResumeClaim::Claimed { ctx, wake: None }
        );
        // Double-resume while running traps FiberFault even with a different tag.
        let tagged2 = ((handle as u64) | (0x55u64 << 56)) as i64;
        assert_eq!(
            domain.claim_fiber_resume(tagged2, CarrierId(1)),
            FiberResumeClaim::Fault
        );
        assert!(domain.finish_fiber(tagged));
        // Spent handle (finished fiber) returns Spent (-EBADF, #2667).
        assert_eq!(
            domain.claim_fiber_resume(handle, CarrierId(0)),
            FiberResumeClaim::Spent
        );
        // Stale generation after slot recycling also returns Spent.
        let (_ctx2, handle2) = domain.create_fiber(None);
        assert_ne!(handle, handle2);
        assert_eq!(
            domain.claim_fiber_resume(handle, CarrierId(0)),
            FiberResumeClaim::Spent
        );
        // Unissued generation or out-of-range slot is forged -> traps FiberFault.
        let forged = pack_fiber_handle(0, 999);
        assert_eq!(
            domain.claim_fiber_resume(forged, CarrierId(0)),
            FiberResumeClaim::Fault
        );
        assert_eq!(
            domain.claim_fiber_resume(pack_fiber_handle(77, 1), CarrierId(0)),
            FiberResumeClaim::Fault
        );
    }

    #[test]
    fn fiber_parked_and_migrated_across_carriers() {
        let domain = Domain::new(DomainId(0), BudgetId::ROOT, Arc::new(NoopLifecycleHooks));
        let (ctx, handle) = domain.create_fiber(None);
        let key = WaitKey::Futex {
            space: MemSpaceId(1),
            offset: 128,
        };
        assert_eq!(
            domain.claim_fiber_resume(handle, CarrierId(0)),
            FiberResumeClaim::Claimed { ctx, wake: None }
        );
        assert!(domain.mark_fiber_parked(handle, key));
        // Polling/resuming while still parked returns StillParked.
        assert_eq!(
            domain.claim_fiber_resume(handle, CarrierId(1)),
            FiberResumeClaim::StillParked
        );
        // Woken by notifier -> Carrier 1 claims and resumes it with WakeReason::Ready.
        assert!(domain.wake_fiber_by_ctx(ctx, WakeReason::Ready));
        assert_eq!(
            domain.claim_fiber_resume(handle, CarrierId(1)),
            FiberResumeClaim::Claimed {
                ctx,
                wake: Some(WakeReason::Ready)
            }
        );
    }

    #[test]
    fn domain_control_verbs_update_poll_word_and_terminal_once() {
        let waits = Arc::new(WaitIndex::default());
        let domain = Domain::new(DomainId(3), BudgetId::ROOT, Arc::new(NoopLifecycleHooks));
        let ctl = DomainControl::new(Arc::clone(&domain), Arc::clone(&waits));

        assert!(domain.poll_flags().is_empty());
        ctl.set_paused(true);
        assert!(domain.poll_flags().contains(PollFlags::PAUSED));
        assert_eq!(
            domain.evaluate_poll(domain.poll_flags(), 0),
            PollAction::Pause
        );
        ctl.set_paused(false);
        assert!(domain.poll_flags().is_empty());

        // `kill()` reports Trap::Killed (distinct from Trap::OutOfFuel).
        let dom_k = Domain::new(DomainId(4), BudgetId::ROOT, Arc::new(NoopLifecycleHooks));
        let ctl_k = DomainControl::new(Arc::clone(&dom_k), Arc::clone(&waits));
        ctl_k.kill();
        assert_eq!(
            dom_k.evaluate_poll(dom_k.poll_flags(), 0),
            PollAction::Terminate(Trap::Killed)
        );

        // `upcall_depth >= MAX_SIG_HANDLER_NEST` leaves `PollFlags::UPCALL` armed for siblings.
        let dom_u = Domain::new(DomainId(5), BudgetId::ROOT, Arc::new(NoopLifecycleHooks));
        let ctl_u = DomainControl::new(Arc::clone(&dom_u), Arc::clone(&waits));
        ctl_u.arm_upcall();
        assert_eq!(
            dom_u.evaluate_poll(dom_u.poll_flags(), MAX_SIG_HANDLER_NEST),
            PollAction::Continue
        );
        assert!(dom_u.poll_flags().contains(PollFlags::UPCALL));

        assert!(ctl.end(ContextExit::Exited(7)));
        assert!(!ctl.end(ContextExit::Trapped(Trap::Unreachable)));
        assert_eq!(domain.terminal_exit(), Some(ContextExit::Exited(7)));
        assert_eq!(
            domain.evaluate_poll(domain.poll_flags(), 0),
            PollAction::Terminate(Trap::Exit(7))
        );
    }

    #[test]
    fn durable_shadow_slot_pool_and_freeze_verbs() {
        let waits = Arc::new(WaitIndex::default());
        let domain = Domain::new(DomainId(6), BudgetId::ROOT, Arc::new(NoopLifecycleHooks));
        let ctl = DomainControl::new(Arc::clone(&domain), Arc::clone(&waits));

        // Non-durable domain yields Ok(None) without error.
        assert_eq!(domain.try_alloc_durable_slot(), Ok(None));

        // Configure a 3-slot shadow arena: slot 0 = Root, slots 1 & 2 = allocatable.
        let arena = temen_ir::durable_abi::ShadowArena::new(16384, 16384 + 3 * 4096);
        domain.configure_shadow(Some(arena));
        assert_eq!(domain.durable_shadow_base(Some(0)), 16384);

        let s1 = domain.try_alloc_durable_slot().unwrap().unwrap();
        let s2 = domain.try_alloc_durable_slot().unwrap().unwrap();
        assert_eq!((s1, s2), (1, 2));
        assert_eq!(domain.durable_shadow_base(Some(s1)), 16384 + 4096);
        // Exhaustion returns Err(()) so ServeHandler returns -EAGAIN (#2804).
        assert_eq!(domain.try_alloc_durable_slot(), Err(ShadowArenaExhausted));

        // Register a ServeHandler on s1 and finish it -> slot 1 is automatically freed!
        let h_ctx = domain.register_context(ContextKind::ServeHandler(crate::CallId(1)), Some(s1));
        domain.finish_context(h_ctx);
        assert_eq!(domain.try_alloc_durable_slot(), Ok(Some(1)));

        // Fiber finishing releases its slot too.
        let (_fctx, fhandle) = domain.create_fiber(Some(s2));
        assert!(domain.finish_fiber(fhandle));
        assert_eq!(domain.try_alloc_durable_slot(), Ok(Some(2)));

        // Restoring a fiber preserves its exact (slot, gen) handle.
        let (rctx, rhandle) = domain.restore_fiber(4, 9, None).unwrap();
        assert_eq!(
            domain.claim_fiber_resume(rhandle, CarrierId(0)),
            FiberResumeClaim::Claimed {
                ctx: rctx,
                wake: None
            }
        );

        // `trigger_freeze` sets PollFlags::FREEZE and clears cleanly.
        ctl.trigger_freeze();
        assert!(domain.is_freezing());
        assert_eq!(
            domain.evaluate_poll(domain.poll_flags(), 0),
            PollAction::Freeze
        );
        ctl.clear_freeze();
        assert!(!domain.is_freezing());
    }
}
