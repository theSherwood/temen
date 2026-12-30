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

use std::collections::VecDeque;

use crate::budget::BudgetId;
use crate::serve::SvcNotifier;
use crate::sync::{
    lock_unpoisoned, wait_unpoisoned, Arc, AtomicBool, AtomicU32, AtomicU64, Condvar, Mutex,
    Ordering,
};
use crate::types::{
    CarrierId, ContextExit, ContextId, ContextKind, ContextState, DomainId, LifecycleHooks,
    PollAction, PollFlags, Trap, WaitKey, WaitableId, WakeReason, MAX_SIG_HANDLER_NEST,
};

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
}

const FIBER_TAG_EMPTY: u8 = 0;
const FIBER_TAG_SUSPENDED: u8 = 1;
const FIBER_TAG_RUNNING: u8 = 2;
const FIBER_TAG_PARKED: u8 = 3;
const FIBER_TAG_WAKE_READY: u8 = 4;

const FIBER_STATE_GEN_MASK: u64 = 0xFFFF_FFFF;
const FIBER_STATE_TAG_SHIFT: u32 = 32;
const FIBER_STATE_WAKE_SHIFT: u32 = 36;
const FIBER_STATE_IN_QUEUE_BIT: u64 = 1u64 << 40;

#[inline]
const fn encode_wake_reason(r: WakeReason) -> u8 {
    match r {
        WakeReason::Ready => 0,
        WakeReason::NotEqual => 1,
        WakeReason::Timeout => 2,
        WakeReason::Interrupted => 3,
        WakeReason::Revoked => 4,
        WakeReason::Paused => 5,
        WakeReason::Freeze => 6,
    }
}

#[inline]
const fn decode_wake_reason(code: u8) -> WakeReason {
    match code {
        0 => WakeReason::Ready,
        1 => WakeReason::NotEqual,
        2 => WakeReason::Timeout,
        3 => WakeReason::Interrupted,
        4 => WakeReason::Revoked,
        5 => WakeReason::Paused,
        _ => WakeReason::Freeze,
    }
}

#[inline]
const fn pack_fiber_slot_state(tag: u8, gen: u32, wake: u8, in_queue: bool) -> u64 {
    (gen as u64)
        | ((tag as u64) << FIBER_STATE_TAG_SHIFT)
        | (((wake & 0xF) as u64) << FIBER_STATE_WAKE_SHIFT)
        | if in_queue {
            FIBER_STATE_IN_QUEUE_BIT
        } else {
            0
        }
}

#[inline]
const fn unpack_fiber_slot_state(raw: u64) -> (u8, u32, u8, bool) {
    let gen = (raw & FIBER_STATE_GEN_MASK) as u32;
    let tag = ((raw >> FIBER_STATE_TAG_SHIFT) & 0xF) as u8;
    let wake = ((raw >> FIBER_STATE_WAKE_SHIFT) & 0xF) as u8;
    let in_queue = (raw & FIBER_STATE_IN_QUEUE_BIT) != 0;
    (tag, gen, wake, in_queue)
}

/// Cache-line-isolated lock-free state slot for one `GuestFiber` (`#3126`).
///
/// Keeping each slot on its own 64-byte cache line eliminates cross-vCPU false sharing when
/// parallel carriers resume adjacent fiber slots (`slot 0, 1, 2, 3...`).
#[repr(align(64))]
struct FiberAtomicSlot {
    /// Packed `[in_queue:1][wake:4][tag:4][gen:32]`.
    state: AtomicU64,
    /// `0` = never issued; `gen + 1` = highest generation ever issued for this slot (`#2667`).
    issued: AtomicU64,
    /// Live occupant `ContextId.0` (published with `Release` before `state` leaves `Empty`).
    ctx: AtomicU32,
}

impl FiberAtomicSlot {
    fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            issued: AtomicU64::new(0),
            ctx: AtomicU32::new(0),
        }
    }
}

#[cfg(not(any(loom, shuttle)))]
const FIBER_SLAB_CHUNK: usize = 64;
#[cfg(not(any(loom, shuttle)))]
const FIBER_SLAB_CHUNKS: usize = 1024; // 65,536 slots max

#[cfg(not(any(loom, shuttle)))]
type ChunkDir<T> = std::sync::OnceLock<Box<[std::sync::OnceLock<Box<[T]>>]>>;

/// Append-only lock-free slab of [`FiberAtomicSlot`]s (`#3126`).
///
/// Under `std`, allocates the chunk directory lazily on first fiber creation (zero overhead for
/// fiberless domains) and 64-slot chunks on demand via `OnceLock`. Under `loom`/`shuttle`, uses a
/// fixed pre-allocated slice so every atomic transition is exhaustively model-checked.
struct FiberAtomicSlab {
    #[cfg(not(any(loom, shuttle)))]
    first: std::sync::OnceLock<Box<[FiberAtomicSlot]>>,
    #[cfg(not(any(loom, shuttle)))]
    chunks: ChunkDir<FiberAtomicSlot>,
    #[cfg(any(loom, shuttle))]
    slots: Box<[FiberAtomicSlot]>,
}

impl FiberAtomicSlab {
    fn new() -> Self {
        #[cfg(not(any(loom, shuttle)))]
        {
            Self {
                first: std::sync::OnceLock::new(),
                chunks: std::sync::OnceLock::new(),
            }
        }
        #[cfg(any(loom, shuttle))]
        {
            let slots: Vec<FiberAtomicSlot> = (0..32).map(|_| FiberAtomicSlot::new()).collect();
            Self {
                slots: slots.into_boxed_slice(),
            }
        }
    }

    #[inline]
    fn get(&self, slot: u32) -> Option<&FiberAtomicSlot> {
        #[cfg(not(any(loom, shuttle)))]
        {
            let idx = slot as usize;
            if idx < FIBER_SLAB_CHUNK {
                return Some(&self.first.get()?[idx]);
            }
            let ci = idx / FIBER_SLAB_CHUNK;
            if ci >= FIBER_SLAB_CHUNKS {
                return None;
            }
            let dir = self.chunks.get()?;
            let chunk = dir[ci].get()?;
            Some(&chunk[idx % FIBER_SLAB_CHUNK])
        }
        #[cfg(any(loom, shuttle))]
        {
            self.slots.get(slot as usize)
        }
    }

    fn get_or_alloc(&self, slot: u32) -> Option<&FiberAtomicSlot> {
        #[cfg(not(any(loom, shuttle)))]
        {
            let idx = slot as usize;
            if idx < FIBER_SLAB_CHUNK {
                let chunk = self.first.get_or_init(|| {
                    (0..FIBER_SLAB_CHUNK)
                        .map(|_| FiberAtomicSlot::new())
                        .collect::<Vec<_>>()
                        .into_boxed_slice()
                });
                return Some(&chunk[idx]);
            }
            let ci = idx / FIBER_SLAB_CHUNK;
            if ci >= FIBER_SLAB_CHUNKS {
                return None;
            }
            let dir = self.chunks.get_or_init(|| {
                (0..FIBER_SLAB_CHUNKS)
                    .map(|_| std::sync::OnceLock::new())
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            let chunk = dir[ci].get_or_init(|| {
                (0..FIBER_SLAB_CHUNK)
                    .map(|_| FiberAtomicSlot::new())
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            Some(&chunk[idx % FIBER_SLAB_CHUNK])
        }
        #[cfg(any(loom, shuttle))]
        {
            self.slots.get(slot as usize)
        }
    }
}

#[cfg(not(any(loom, shuttle)))]
const CTX_MAP_CHUNK: usize = 256;
#[cfg(not(any(loom, shuttle)))]
const CTX_MAP_CHUNKS: usize = 1024; // 262,144 contexts

/// Lock-free `ContextId -> fiber_slot + 1` side table (`0` = not a live fiber) so
/// [`Domain::wake_fiber_by_ctx`] and `DomainWorld`'s per-slot fiber table resolve `ctx -> slot`
/// in O(1) without touching `Domain::table` (`#3126`).
struct CtxSlotMap {
    #[cfg(not(any(loom, shuttle)))]
    chunks: ChunkDir<AtomicU32>,
    #[cfg(any(loom, shuttle))]
    entries: Box<[AtomicU32]>,
}

impl CtxSlotMap {
    fn new() -> Self {
        #[cfg(not(any(loom, shuttle)))]
        {
            Self {
                chunks: std::sync::OnceLock::new(),
            }
        }
        #[cfg(any(loom, shuttle))]
        {
            let entries: Vec<AtomicU32> = (0..64).map(|_| AtomicU32::new(0)).collect();
            Self {
                entries: entries.into_boxed_slice(),
            }
        }
    }

    #[inline]
    fn get(&self, ctx: ContextId) -> Option<u32> {
        let raw = {
            #[cfg(not(any(loom, shuttle)))]
            {
                let idx = ctx.0 as usize;
                let ci = idx / CTX_MAP_CHUNK;
                if ci >= CTX_MAP_CHUNKS {
                    return None;
                }
                let dir = self.chunks.get()?;
                let chunk = dir[ci].get()?;
                chunk[idx % CTX_MAP_CHUNK].load(Ordering::Acquire)
            }
            #[cfg(any(loom, shuttle))]
            {
                self.entries.get(ctx.0 as usize)?.load(Ordering::Acquire)
            }
        };
        raw.checked_sub(1)
    }

    fn set(&self, ctx: ContextId, slot: Option<u32>) {
        let val = slot.map_or(0, |s| s + 1);
        #[cfg(not(any(loom, shuttle)))]
        {
            let idx = ctx.0 as usize;
            let ci = idx / CTX_MAP_CHUNK;
            if ci >= CTX_MAP_CHUNKS {
                return;
            }
            let dir = self.chunks.get_or_init(|| {
                (0..CTX_MAP_CHUNKS)
                    .map(|_| std::sync::OnceLock::new())
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            let chunk = dir[ci].get_or_init(|| {
                (0..CTX_MAP_CHUNK)
                    .map(|_| AtomicU32::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            });
            chunk[idx % CTX_MAP_CHUNK].store(val, Ordering::Release);
        }
        #[cfg(any(loom, shuttle))]
        {
            if let Some(entry) = self.entries.get(ctx.0 as usize) {
                entry.store(val, Ordering::Release);
            }
        }
    }
}

#[derive(Clone)]
struct DomainTable {
    next_ctx: u32,
    contexts: Vec<ContextMeta>,
    /// High-water fiber slot count (`0..fiber_slots_len` have been allocated or restored).
    fiber_slots_len: u32,
    free_fiber_slots: Vec<u32>,
    free_fiber_ctxs: Vec<ContextId>,
    terminal: Option<ContextExit>,
    paused: bool,
    /// Non-interposable provenance attestation (`CAP_SELF` op 4).
    attestation: crate::types::Attestation,
}

/// Opaque snapshot of a [`Domain`]'s context/fiber table for deterministic debugger time-travel.
#[derive(Clone)]
pub struct DomainTableSnapshot {
    table: DomainTable,
    /// `(state_word, issued_word, ctx_id)` for each slot `0..table.fiber_slots_len`.
    fiber_slots: Vec<(u64, u64, u32)>,
    ready_fibers: VecDeque<i64>,
}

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
    /// Lock-free cache-line-isolated fiber slot state slab (`#3126`).
    fiber_slab: FiberAtomicSlab,
    /// Lock-free `ContextId -> fiber_slot` map for O(1) `wake_fiber_by_ctx` (`#3126`).
    ctx_to_fiber_slot: CtxSlotMap,
    /// Deduplicated FIFO queue of `GuestFiber` handles woken into `WakeReady` (`#2497`).
    ready_fibers: Mutex<VecDeque<i64>>,
    /// Optional `self.fiber_notify` `cap_id::POST` doorbell signalled whenever any parked
    /// `GuestFiber` transitions into `WakeReady` (`#2497`).
    fiber_notifier: Mutex<Option<std::sync::Arc<dyn SvcNotifier>>>,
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
        };
        Arc::new(Domain {
            id,
            budget,
            poll: Arc::new(AtomicU64::new(0)),
            multi_carrier: AtomicBool::new(false),
            fiber_slab: FiberAtomicSlab::new(),
            ctx_to_fiber_slot: CtxSlotMap::new(),
            ready_fibers: Mutex::new(VecDeque::new()),
            fiber_notifier: Mutex::new(None),
            table: Mutex::new(DomainTable {
                next_ctx: 1,
                contexts: vec![root],
                fiber_slots_len: 0,
                free_fiber_slots: Vec::new(),
                free_fiber_ctxs: Vec::new(),
                terminal: None,
                paused: false,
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

    /// Register a new `Thread` or `ServeHandler` context in this domain.
    pub fn register_context(&self, kind: ContextKind) -> ContextId {
        let mut t = lock_unpoisoned(&self.table);
        let id = ContextId(t.next_ctx);
        t.next_ctx += 1;
        t.contexts.push(ContextMeta {
            id,
            kind,
            state: ContextState::Runnable,
        });
        if matches!(kind, ContextKind::Thread) {
            self.promote_multi_carrier();
        }
        id
    }

    /// Mark a non-root context finished.
    pub fn finish_context(&self, ctx: ContextId) {
        let mut t = lock_unpoisoned(&self.table);
        if let Some(m) = t.contexts.get_mut(ctx.0 as usize) {
            m.state = ContextState::Done;
        }
    }

    /// Look up the [`ContextKind`] registered for `ctx`, if present (`#3374`).
    pub fn context_kind(&self, ctx: ContextId) -> Option<ContextKind> {
        let t = lock_unpoisoned(&self.table);
        t.contexts.get(ctx.0 as usize).map(|m| m.kind)
    }

    /// True if any `ContextKind::Thread` context in this domain has not finished yet.
    pub fn has_live_threads(&self) -> bool {
        let t = lock_unpoisoned(&self.table);
        t.contexts.iter().any(|m| {
            matches!(m.kind, ContextKind::Thread) && !matches!(m.state, ContextState::Done)
        })
    }

    /// Look up the live fiber slot index for `ctx` in O(1) without locking `Domain::table` (`#3126`).
    #[inline]
    pub fn fiber_slot_for_ctx(&self, ctx: ContextId) -> Option<u32> {
        self.ctx_to_fiber_slot.get(ctx)
    }

    /// Allocate a new `GuestFiber` context and generational handle (`[0:8][gen:32][slot:24]`).
    pub fn create_fiber(&self) -> (ContextId, i64) {
        let mut t = lock_unpoisoned(&self.table);
        let ctx = if let Some(reused) = t.free_fiber_ctxs.pop() {
            t.contexts[reused.0 as usize] = ContextMeta {
                id: reused,
                kind: ContextKind::GuestFiber,
                state: ContextState::Suspended,
            };
            reused
        } else {
            let ctx = ContextId(t.next_ctx);
            t.next_ctx += 1;
            t.contexts.push(ContextMeta {
                id: ctx,
                kind: ContextKind::GuestFiber,
                state: ContextState::Suspended,
            });
            ctx
        };
        let (slot_idx, gen) = if let Some(free) = t.free_fiber_slots.pop() {
            let slot = self
                .fiber_slab
                .get_or_alloc(free)
                .expect("free fiber slot within slab bounds");
            let prev_issued = slot.issued.load(Ordering::Acquire);
            let gen = if prev_issued == 0 {
                0u32
            } else {
                ((prev_issued - 1) as u32).wrapping_add(1)
            };
            (free, gen)
        } else {
            let idx = t.fiber_slots_len;
            t.fiber_slots_len += 1;
            (idx, 0u32)
        };
        let slot = self
            .fiber_slab
            .get_or_alloc(slot_idx)
            .expect("fiber slot count exceeded slab capacity");
        slot.ctx.store(ctx.0, Ordering::Release);
        let next_issued = u64::from(gen) + 1;
        let prev_issued = slot.issued.load(Ordering::Acquire);
        if next_issued > prev_issued {
            slot.issued.store(next_issued, Ordering::Release);
        }
        self.ctx_to_fiber_slot.set(ctx, Some(slot_idx));
        slot.state.store(
            pack_fiber_slot_state(FIBER_TAG_SUSPENDED, gen, 0, false),
            Ordering::Release,
        );
        (ctx, pack_fiber_handle(slot_idx, gen))
    }

    /// Exclusively claim a `GuestFiber` for `cont.resume` on `carrier` (masks top guest tag byte
    /// per Invariant 11). Lock-free single-CAS hot path (`#3126`).
    pub fn claim_fiber_resume(&self, handle: i64, _carrier: CarrierId) -> FiberResumeClaim {
        let (slot_idx, gen) = unpack_fiber_handle(handle);
        let Some(slot) = self.fiber_slab.get(slot_idx) else {
            return FiberResumeClaim::Fault;
        };
        let mut cur = slot.state.load(Ordering::Acquire);
        loop {
            let (tag, cur_gen, wake_code, in_queue) = unpack_fiber_slot_state(cur);
            if tag == FIBER_TAG_EMPTY || cur_gen != gen {
                let issued = slot.issued.load(Ordering::Acquire);
                if issued == 0 || u64::from(gen) > issued - 1 {
                    // Generation never issued for this slot -> forged handle traps FiberFault.
                    return FiberResumeClaim::Fault;
                }
                // Slot previously issued this generation and is now finished/recycled -> spent
                // (`-EBADF`, `#2667`).
                return FiberResumeClaim::Spent;
            }
            match tag {
                FIBER_TAG_SUSPENDED => {
                    let next = pack_fiber_slot_state(FIBER_TAG_RUNNING, gen, 0, in_queue);
                    match slot.state.compare_exchange_weak(
                        cur,
                        next,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            let ctx = ContextId(slot.ctx.load(Ordering::Acquire));
                            return FiberResumeClaim::Claimed { ctx, wake: None };
                        }
                        Err(actual) => cur = actual,
                    }
                }
                FIBER_TAG_WAKE_READY => {
                    let next = pack_fiber_slot_state(FIBER_TAG_RUNNING, gen, 0, in_queue);
                    match slot.state.compare_exchange_weak(
                        cur,
                        next,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            let ctx = ContextId(slot.ctx.load(Ordering::Acquire));
                            return FiberResumeClaim::Claimed {
                                ctx,
                                wake: Some(decode_wake_reason(wake_code)),
                            };
                        }
                        Err(actual) => cur = actual,
                    }
                }
                FIBER_TAG_PARKED => return FiberResumeClaim::StillParked,
                FIBER_TAG_RUNNING => return FiberResumeClaim::Fault,
                _ => return FiberResumeClaim::Spent,
            }
        }
    }

    /// Transition a running `GuestFiber` back to `Suspended` (when it executes `suspend`).
    /// Lock-free single-CAS hot path (`#3126`).
    pub fn suspend_fiber(&self, handle: i64) -> bool {
        let (slot_idx, gen) = unpack_fiber_handle(handle);
        let Some(slot) = self.fiber_slab.get(slot_idx) else {
            return false;
        };
        let mut cur = slot.state.load(Ordering::Acquire);
        loop {
            let (tag, cur_gen, _, in_queue) = unpack_fiber_slot_state(cur);
            if cur_gen != gen || (tag != FIBER_TAG_RUNNING && tag != FIBER_TAG_WAKE_READY) {
                return false;
            }
            let next = pack_fiber_slot_state(FIBER_TAG_SUSPENDED, gen, 0, in_queue);
            match slot
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Mark a running `GuestFiber` as `Parked` (`FIBER_PARKED` = 3 — red-team #3).
    /// Returns `false` if a concurrent wake already promoted it to `WakeReady` before park
    /// publication completed. Lock-free single-CAS hot path (`#3126`).
    pub fn mark_fiber_parked(&self, handle: i64, _key: WaitKey) -> bool {
        let (slot_idx, gen) = unpack_fiber_handle(handle);
        let Some(slot) = self.fiber_slab.get(slot_idx) else {
            return false;
        };
        let mut cur = slot.state.load(Ordering::Acquire);
        loop {
            let (tag, cur_gen, _, in_queue) = unpack_fiber_slot_state(cur);
            if cur_gen != gen || tag != FIBER_TAG_RUNNING {
                return false;
            }
            let next = pack_fiber_slot_state(FIBER_TAG_PARKED, gen, 0, in_queue);
            match slot
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Notify a parked `GuestFiber` (by `ContextId`, invoked from `WaitIndex`'s wake path) so any
    /// Carrier can claim and resume it next, enqueueing it into the deduplicated ready queue
    /// (`#2497`). Lock-free slot lookup + CAS (`#3126`).
    pub fn wake_fiber_by_ctx(&self, ctx: ContextId, reason: WakeReason) -> bool {
        self.wake_fiber_by_ctx_inner(ctx, reason).is_some()
    }

    /// Same as [`Self::wake_fiber_by_ctx`], additionally ringing the registered
    /// `self.fiber_notify` `cap_id::POST` doorbell outside any lock when the fiber transitions
    /// into `WakeReady` (`#2497`).
    pub fn wake_fiber_by_ctx_with_waits(
        &self,
        ctx: ContextId,
        reason: WakeReason,
        waits: &WaitIndex,
    ) -> bool {
        let Some(_handle) = self.wake_fiber_by_ctx_inner(ctx, reason) else {
            return false;
        };
        self.signal_fiber_notifier(waits);
        true
    }

    fn wake_fiber_by_ctx_inner(&self, ctx: ContextId, reason: WakeReason) -> Option<i64> {
        let slot_idx = self.ctx_to_fiber_slot.get(ctx)?;
        let slot = self.fiber_slab.get(slot_idx)?;
        let wake_code = encode_wake_reason(reason);
        let mut cur = slot.state.load(Ordering::Acquire);
        loop {
            let (tag, cur_gen, _, in_queue) = unpack_fiber_slot_state(cur);
            if tag != FIBER_TAG_PARKED && tag != FIBER_TAG_RUNNING {
                return None;
            }
            if slot.ctx.load(Ordering::Acquire) != ctx.0 {
                return None;
            }
            let next = pack_fiber_slot_state(FIBER_TAG_WAKE_READY, cur_gen, wake_code, true);
            match slot
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    let handle = pack_fiber_handle(slot_idx, cur_gen);
                    if !in_queue {
                        lock_unpoisoned(&self.ready_fibers).push_back(handle);
                    }
                    return Some(handle);
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Ring the registered `self.fiber_notify` doorbell (if any) outside every internal lock.
    pub fn signal_fiber_notifier(&self, waits: &WaitIndex) {
        let notifier = lock_unpoisoned(&self.fiber_notifier).clone();
        if let Some(n) = notifier {
            n.notify(waits);
        }
    }

    /// Register (or clear with `None`) the `self.fiber_notify` `cap_id::POST` doorbell (`#2497`).
    /// If the ready queue already holds a live ready fiber, rings the doorbell immediately so the
    /// scheduler cannot miss an already-ready wakeup.
    pub fn set_fiber_notifier(
        &self,
        waits: &WaitIndex,
        notifier: Option<std::sync::Arc<dyn SvcNotifier>>,
    ) {
        let has_ready = {
            let mut slot = lock_unpoisoned(&self.fiber_notifier);
            *slot = notifier.clone();
            !lock_unpoisoned(&self.ready_fibers).is_empty()
        };
        if has_ready {
            if let Some(n) = notifier {
                n.notify(waits);
            }
        }
    }

    /// ABA-safe deduplicated pop of the next `WakeReady` guest-fiber handle (`#2497`).
    /// Returns `None` when no woken fiber is waiting (mapped to `-1` by `self.fiber_ready_pop`
    /// since handle `0` is a valid live handle `(slot=0, gen=0)`!).
    pub fn pop_ready_fiber(&self) -> Option<i64> {
        loop {
            let handle = lock_unpoisoned(&self.ready_fibers).pop_front()?;
            let (slot_idx, gen) = unpack_fiber_handle(handle);
            let Some(slot) = self.fiber_slab.get(slot_idx) else {
                continue;
            };
            let mut cur = slot.state.load(Ordering::Acquire);
            loop {
                let (tag, cur_gen, wake_code, in_queue) = unpack_fiber_slot_state(cur);
                if cur_gen != gen || tag == FIBER_TAG_EMPTY {
                    // Recycled or finished slot: discard stale entry without touching new gen.
                    break;
                }
                if !in_queue {
                    // Already cleared by a concurrent pop/reset.
                    break;
                }
                let next = pack_fiber_slot_state(tag, cur_gen, wake_code, false);
                match slot.state.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        if tag == FIBER_TAG_WAKE_READY {
                            return Some(handle);
                        }
                        break;
                    }
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    /// Mark a freshly thawed in-flight/parked fiber as `WakeReady` and enqueue it into
    /// `ready_fibers` so a `self.fiber_ready_pop()` scheduler discovers it immediately on resume
    /// without any snapshot wire format changes (`#2497`).
    pub fn mark_fiber_wake_ready_for_thaw(&self, handle: i64) {
        let (slot_idx, gen) = unpack_fiber_handle(handle);
        let Some(slot) = self.fiber_slab.get(slot_idx) else {
            return;
        };
        let mut cur = slot.state.load(Ordering::Acquire);
        loop {
            let (tag, cur_gen, _, in_queue) = unpack_fiber_slot_state(cur);
            if cur_gen != gen || tag != FIBER_TAG_SUSPENDED {
                return;
            }
            let next = pack_fiber_slot_state(
                FIBER_TAG_WAKE_READY,
                gen,
                encode_wake_reason(WakeReason::Ready),
                true,
            );
            match slot
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    if !in_queue {
                        lock_unpoisoned(&self.ready_fibers).push_back(handle);
                    }
                    return;
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Restore a thawed `GuestFiber` at its exact generational handle `(slot, gen)` so handles
    /// spilled inside guest memory or canonical IR frames remain valid after thaw.
    pub fn restore_fiber(&self, slot_idx: u32, gen: u32) -> Option<(ContextId, i64)> {
        /// Maximum fiber slot index accepted on thaw (DoS guard against OOM table resize).
        const MAX_FIBER_SLOTS: u32 = 65_536;
        if slot_idx >= MAX_FIBER_SLOTS {
            return None;
        }
        let mut t = lock_unpoisoned(&self.table);
        let slot = self.fiber_slab.get_or_alloc(slot_idx)?;
        let (cur_tag, _, _, _) = unpack_fiber_slot_state(slot.state.load(Ordering::Acquire));
        if cur_tag != FIBER_TAG_EMPTY {
            return None;
        }
        if slot_idx >= t.fiber_slots_len {
            t.fiber_slots_len = slot_idx + 1;
        }
        let ctx = ContextId(t.next_ctx);
        t.next_ctx += 1;
        t.contexts.push(ContextMeta {
            id: ctx,
            kind: ContextKind::GuestFiber,
            state: ContextState::Suspended,
        });
        slot.ctx.store(ctx.0, Ordering::Release);
        let next_issued = u64::from(gen) + 1;
        let prev_issued = slot.issued.load(Ordering::Acquire);
        if next_issued > prev_issued {
            slot.issued.store(next_issued, Ordering::Release);
        }
        self.ctx_to_fiber_slot.set(ctx, Some(slot_idx));
        slot.state.store(
            pack_fiber_slot_state(FIBER_TAG_SUSPENDED, gen, 0, false),
            Ordering::Release,
        );
        t.free_fiber_slots.retain(|&s| s != slot_idx);
        Some((ctx, pack_fiber_handle(slot_idx, gen)))
    }

    /// Snapshot live fiber handles `(slot, gen, ctx)` for durable freeze capture.
    pub fn live_fibers(&self) -> Vec<(u32, u32, ContextId)> {
        let len = lock_unpoisoned(&self.table).fiber_slots_len;
        let mut out = Vec::new();
        for slot_idx in 0..len {
            let Some(slot) = self.fiber_slab.get(slot_idx) else {
                continue;
            };
            let (tag, gen, _, _) = unpack_fiber_slot_state(slot.state.load(Ordering::Acquire));
            if tag != FIBER_TAG_EMPTY {
                let ctx = ContextId(slot.ctx.load(Ordering::Acquire));
                out.push((slot_idx, gen, ctx));
            }
        }
        out
    }

    /// Restore a recycled free fiber slot preserving its next-to-issue generation counter across
    /// thaw so stale handles to earlier occupants stay rejected (`#2667`) and the next `cont.new`
    /// issues `(slot, next_gen)`.
    pub fn restore_free_fiber(&self, slot_idx: u32, next_gen: u32) -> bool {
        let mut t = lock_unpoisoned(&self.table);
        let Some(slot) = self.fiber_slab.get_or_alloc(slot_idx) else {
            return false;
        };
        let (cur_tag, _, _, _) = unpack_fiber_slot_state(slot.state.load(Ordering::Acquire));
        if cur_tag != FIBER_TAG_EMPTY {
            return false;
        }
        if slot_idx >= t.fiber_slots_len {
            t.fiber_slots_len = slot_idx + 1;
        }
        if next_gen > 0 {
            let issued_word = u64::from(next_gen); // (next_gen - 1) + 1
            let prev = slot.issued.load(Ordering::Acquire);
            if issued_word > prev {
                slot.issued.store(issued_word, Ordering::Release);
            }
        }
        if !t.free_fiber_slots.contains(&slot_idx) {
            t.free_fiber_slots.push(slot_idx);
        }
        true
    }

    /// Snapshot free recycled fiber slots `(slot, next_gen)` for durable freeze capture, matching
    /// `temen-interp`'s bumped free-slot generation convention (`issued_gen + 1`).
    pub fn free_fiber_generations(&self) -> Vec<(u32, u32)> {
        let len = lock_unpoisoned(&self.table).fiber_slots_len;
        let mut out = Vec::new();
        for slot_idx in 0..len {
            let Some(slot) = self.fiber_slab.get(slot_idx) else {
                continue;
            };
            let (tag, _, _, _) = unpack_fiber_slot_state(slot.state.load(Ordering::Acquire));
            if tag != FIBER_TAG_EMPTY {
                continue;
            }
            let issued = slot.issued.load(Ordering::Acquire);
            if issued == 0 {
                continue;
            }
            let next_gen = ((issued - 1) as u32).wrapping_add(1);
            out.push((slot_idx, next_gen));
        }
        out
    }

    /// Mark a `GuestFiber` completed and recycle its slot with a fresh generation so stale handles
    /// return `Spent` (`-EBADF`, `#2667`) and unissued handles trap `FiberFault`.
    pub fn finish_fiber(&self, handle: i64) -> bool {
        let (slot_idx, gen) = unpack_fiber_handle(handle);
        let Some(slot) = self.fiber_slab.get(slot_idx) else {
            return false;
        };
        let mut t = lock_unpoisoned(&self.table);
        let mut cur = slot.state.load(Ordering::Acquire);
        let ctx = loop {
            let (tag, cur_gen, _, _) = unpack_fiber_slot_state(cur);
            if tag == FIBER_TAG_EMPTY || cur_gen != gen {
                return false;
            }
            let next = pack_fiber_slot_state(FIBER_TAG_EMPTY, gen, 0, false);
            match slot
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break ContextId(slot.ctx.load(Ordering::Acquire)),
                Err(actual) => cur = actual,
            }
        };
        self.ctx_to_fiber_slot.set(ctx, None);
        t.free_fiber_slots.push(slot_idx);
        let is_fiber = if let Some(m) = t.contexts.get_mut(ctx.0 as usize) {
            m.state = ContextState::Done;
            m.kind == ContextKind::GuestFiber
        } else {
            false
        };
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
    #[cfg(not(any(loom, shuttle)))]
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
        let t = lock_unpoisoned(&self.table).clone();
        let mut fiber_slots = Vec::with_capacity(t.fiber_slots_len as usize);
        for slot_idx in 0..t.fiber_slots_len {
            if let Some(slot) = self.fiber_slab.get(slot_idx) {
                fiber_slots.push((
                    slot.state.load(Ordering::Acquire),
                    slot.issued.load(Ordering::Acquire),
                    slot.ctx.load(Ordering::Acquire),
                ));
            } else {
                fiber_slots.push((0, 0, 0));
            }
        }
        let ready_fibers = lock_unpoisoned(&self.ready_fibers).clone();
        DomainTableSnapshot {
            table: t,
            fiber_slots,
            ready_fibers,
        }
    }

    /// Restore the domain's context/fiber metadata table from a debugger checkpoint snapshot.
    pub fn restore_table_for_debug(&self, snap: &DomainTableSnapshot) {
        let mut t = lock_unpoisoned(&self.table);
        let old_len = t.fiber_slots_len;
        let old_ctx_len = t.next_ctx;
        for c in 0..old_ctx_len {
            self.ctx_to_fiber_slot.set(ContextId(c), None);
        }
        for slot_idx in 0..old_len {
            if let Some(slot) = self.fiber_slab.get(slot_idx) {
                slot.state.store(0, Ordering::Release);
                slot.issued.store(0, Ordering::Release);
                slot.ctx.store(0, Ordering::Release);
            }
        }
        *t = snap.table.clone();
        for (idx, &(st, iss, ctx_id)) in snap.fiber_slots.iter().enumerate() {
            if let Some(slot) = self.fiber_slab.get_or_alloc(idx as u32) {
                slot.ctx.store(ctx_id, Ordering::Release);
                slot.issued.store(iss, Ordering::Release);
                slot.state.store(st, Ordering::Release);
                let (tag, _, _, _) = unpack_fiber_slot_state(st);
                if tag != FIBER_TAG_EMPTY {
                    self.ctx_to_fiber_slot
                        .set(ContextId(ctx_id), Some(idx as u32));
                }
            }
        }
        *lock_unpoisoned(&self.ready_fibers) = snap.ready_fibers.clone();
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

#[cfg(all(test, not(any(loom, shuttle))))]
mod tests {
    use super::*;
    use crate::types::MemSpaceId;

    #[test]
    fn fiber_handle_ignores_top_guest_tag_byte_invariant_11() {
        let domain = Domain::new(DomainId(0), BudgetId::ROOT, Arc::new(NoopLifecycleHooks));
        let (ctx, handle) = domain.create_fiber();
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
        let (_ctx2, handle2) = domain.create_fiber();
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
        let (ctx, handle) = domain.create_fiber();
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
    fn restore_fiber_and_freeze_verbs() {
        let waits = Arc::new(WaitIndex::default());
        let domain = Domain::new(DomainId(6), BudgetId::ROOT, Arc::new(NoopLifecycleHooks));
        let ctl = DomainControl::new(Arc::clone(&domain), Arc::clone(&waits));

        // Register and finish a ServeHandler context cleanly.
        let h_ctx = domain.register_context(ContextKind::ServeHandler(crate::CallId(1)));
        domain.finish_context(h_ctx);

        // Restoring a fiber preserves its exact (slot, gen) handle.
        let (rctx, rhandle) = domain.restore_fiber(4, 9).unwrap();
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

    #[test]
    fn suspend_fiber_clears_stale_wake_ready() {
        // temen#3469: a concurrent wake while a fiber is `Running` promotes it to `WakeReady`;
        // a subsequent explicit `suspend_fiber` must clear `WakeReady` back to `Suspended` so the
        // next `claim_fiber_resume` delivers `wake: None` (preserving the explicit resume arg).
        let domain = Domain::new(DomainId(7), BudgetId::ROOT, Arc::new(NoopLifecycleHooks));
        let (ctx, handle) = domain.create_fiber();
        assert_eq!(
            domain.claim_fiber_resume(handle, CarrierId(0)),
            FiberResumeClaim::Claimed { ctx, wake: None }
        );
        assert!(domain.wake_fiber_by_ctx(ctx, WakeReason::Ready));
        assert!(domain.suspend_fiber(handle));
        assert_eq!(
            domain.claim_fiber_resume(handle, CarrierId(0)),
            FiberResumeClaim::Claimed { ctx, wake: None }
        );
    }
}
