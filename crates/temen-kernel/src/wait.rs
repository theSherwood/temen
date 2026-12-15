//! Unified [`WaitIndex`] for futexes and kernel waitable objects (`#3187` / `#3194`).
//!
//! Combines three hard-won properties in one `#![forbid(unsafe_code)]`, Loom-verified structure:
//! 1. **Lock-free no-wake fast path (`#2989`):** 64 cache-line-aligned (`#[repr(align(128))]`)
//!    atomic waiter-count stripes with Dekker `SeqCst` fences (`enter` -> `fence(SeqCst)` -> load
//!    word vs. guest store -> `fence(SeqCst)` -> `quiet`). `notify` with zero waiters returns `0`
//!    without taking any lock.
//! 2. **Non-blocking guest fiber parks (`FIBER_PARKED`, status 2 — red-team refinement #3):**
//!    A `ContextKind::GuestFiber` waiter enters the same `WaitKey` queue as any thread, under a
//!    single lock hold (fixing `#3153`'s 4-lock-hold fiber hand-off), and returns
//!    [`ParkDecision::YieldFiber`] instead of blocking the Carrier OS thread.
//! 3. **Domain-scoped wakes (Invariant 12) and last-sleeper deadlock settle (`#2967`):**
//!    `wake_domain` sweeps only waiters belonging to a specific `DomainId` (optionally only
//!    `interruptible` ones for `SIGINT` / `-EINTR`).

use std::collections::{HashMap, VecDeque};

use crate::sync::{
    fence, lock_unpoisoned, wait_unpoisoned, Arc, AtomicU64, Condvar, Mutex, Ordering,
};
use crate::types::{ContextId, ContextKind, DomainId, ParkDecision, WaitKey, WakeReason};

/// Power-of-two stripe count for lock-free futex no-wake checks (64 × 128 B = 8 KiB per runtime).
pub const STRIPES: usize = 64;

/// One cache-line-isolated waiter counter (128 bytes: Apple aarch64 line, two x86-64 lines).
#[repr(align(128))]
struct Stripe(AtomicU64);

struct FutexStripes {
    stripes: Box<[Stripe]>,
}

impl Default for FutexStripes {
    fn default() -> FutexStripes {
        FutexStripes {
            stripes: (0..STRIPES).map(|_| Stripe(AtomicU64::new(0))).collect(),
        }
    }
}

#[inline]
fn stripe_of(key: &WaitKey) -> Option<usize> {
    match *key {
        WaitKey::Futex { space, offset } => {
            let h = (offset ^ space.0.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            Some((h >> (64 - STRIPES.trailing_zeros())) as usize)
        }
        WaitKey::Object(_) => None,
    }
}

impl FutexStripes {
    #[inline]
    fn enter(&self, key: &WaitKey) {
        if let Some(s) = stripe_of(key) {
            self.stripes[s].0.fetch_add(1, Ordering::SeqCst);
            fence(Ordering::SeqCst);
        }
    }

    #[inline]
    fn leave(&self, key: &WaitKey) {
        if let Some(s) = stripe_of(key) {
            let prev = self.stripes[s].0.fetch_sub(1, Ordering::Relaxed);
            debug_assert!(prev != 0, "futex stripe count underflowed");
        }
    }

    #[inline]
    fn quiet(&self, key: &WaitKey) -> bool {
        let Some(s) = stripe_of(key) else {
            return false;
        };
        fence(Ordering::SeqCst);
        self.stripes[s].0.load(Ordering::Relaxed) == 0
    }

    #[cfg(test)]
    fn total(&self) -> u64 {
        self.stripes
            .iter()
            .map(|s| s.0.load(Ordering::Relaxed))
            .sum()
    }
}

struct WaitSlotState {
    reason: Option<WakeReason>,
    /// Optional domain `(carrier_state, carrier_wake_seq)` updated inside `wake()` before `wake()`
    /// notifies the waiter or returns to the notifier, enabling linearizable last-sleeper deadlock
    /// detection without TOCTOU against concurrent offload completions (`#3214`).
    untimed_carrier: Option<(Arc<AtomicU64>, Arc<AtomicU64>)>,
}

/// Per-park synchronization cell shared between a parked waiter and its notifier.
///
/// For a blocking Carrier (`Root` / `Thread` / `ServeHandler`), the Carrier waits on `cv` until
/// `reason` becomes `Some(...)`. For a `GuestFiber` or cooperative Carrier, the caller polls
/// `take_reason()` or registers an optional wake callback (via the runtime's runnable queue).
pub struct WaitSlot {
    state: Mutex<WaitSlotState>,
    cv: Condvar,
}

impl WaitSlot {
    pub fn new() -> Arc<WaitSlot> {
        Arc::new(WaitSlot {
            state: Mutex::new(WaitSlotState {
                reason: None,
                untimed_carrier: None,
            }),
            cv: Condvar::new(),
        })
    }

    /// Deliver `reason` once. Returns `true` if this call performed the wake (first writer wins).
    pub fn wake(&self, reason: WakeReason) -> bool {
        let mut g = lock_unpoisoned(&self.state);
        if g.reason.is_some() {
            return false;
        }
        g.reason = Some(reason);
        if let Some((counter, wake_seq)) = g.untimed_carrier.take() {
            wake_seq.fetch_add(1, Ordering::SeqCst);
            counter.fetch_sub(1, Ordering::SeqCst);
        }
        self.cv.notify_one();
        true
    }

    /// Non-blocking twin of [`Self::wake`] for callers that must never block on a mutex (e.g. a
    /// browser main thread calling `RunDoor::stop()`). Returns `None` if the slot lock is busy,
    /// or `Some(woke)` once updated.
    #[cfg(not(any(loom, shuttle)))]
    pub fn try_wake(&self, reason: WakeReason) -> Option<bool> {
        let mut g = match self.state.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        if g.reason.is_some() {
            return Some(false);
        }
        g.reason = Some(reason);
        if let Some((counter, wake_seq)) = g.untimed_carrier.take() {
            wake_seq.fetch_add(1, Ordering::SeqCst);
            counter.fetch_sub(1, Ordering::SeqCst);
        }
        self.cv.notify_one();
        Some(true)
    }

    /// Attach an untimed blocking carrier counter + monotonic `wake_seq` to this slot if not yet
    /// woken. Returns `Some(new_value)` — the exact atomic post-increment `u64` value (so callers
    /// may pack `(live_carriers << 32) | blocked_carriers` in one `AtomicU64` and observe a
    /// linearizable snapshot of both counts at the moment of attachment, `#3214`) — or `None` if
    /// the slot was already woken.
    pub fn attach_untimed_carrier(
        &self,
        counter: &Arc<AtomicU64>,
        wake_seq: &Arc<AtomicU64>,
    ) -> Option<u64> {
        let mut g = lock_unpoisoned(&self.state);
        if g.reason.is_some() {
            return None;
        }
        if g.untimed_carrier.is_some() {
            return Some(counter.load(Ordering::SeqCst));
        }
        g.untimed_carrier = Some((Arc::clone(counter), Arc::clone(wake_seq)));
        Some(counter.fetch_add(1, Ordering::SeqCst) + 1)
    }

    /// Detach any still-attached untimed carrier counter (idempotent; no-op if `wake()` already
    /// decremented it).
    pub fn detach_untimed_carrier(&self) {
        let mut g = lock_unpoisoned(&self.state);
        if let Some((counter, wake_seq)) = g.untimed_carrier.take() {
            wake_seq.fetch_add(1, Ordering::SeqCst);
            counter.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Non-blocking check for whether this slot has already been woken.
    pub fn poll(&self) -> Option<WakeReason> {
        lock_unpoisoned(&self.state).reason
    }

    /// Block the current OS thread until woken (used by Parallel Carrier for non-fiber contexts).
    pub fn wait_blocking(&self) -> WakeReason {
        let mut g = lock_unpoisoned(&self.state);
        while g.reason.is_none() {
            g = wait_unpoisoned(&self.cv, g);
        }
        g.reason.unwrap()
    }

    /// Block the current OS thread until woken or `timeout` elapses (real builds only).
    #[cfg(not(any(loom, shuttle)))]
    pub fn wait_timeout_blocking(&self, timeout: std::time::Duration) -> Option<WakeReason> {
        let deadline = std::time::Instant::now() + timeout;
        let mut g = lock_unpoisoned(&self.state);
        loop {
            if let Some(r) = g.reason {
                return Some(r);
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                return None;
            }
            let (ng, timed_out) = crate::sync::wait_timeout_unpoisoned(&self.cv, g, deadline - now);
            g = ng;
            if let Some(r) = g.reason {
                return Some(r);
            }
            if timed_out {
                return None;
            }
        }
    }

    /// Like [`Self::wait_timeout_blocking`], reading monotonic nanoseconds from `now_ns` instead of
    /// `std::time::Instant::now()` (which panics on `wasm32`).
    #[cfg(not(any(loom, shuttle)))]
    pub fn wait_timeout_blocking_with_clock(
        &self,
        timeout: std::time::Duration,
        now_ns: fn() -> u64,
    ) -> Option<WakeReason> {
        let dur_ns = timeout.as_nanos().min(u64::MAX as u128) as u64;
        let deadline = now_ns().saturating_add(dur_ns);
        let mut g = lock_unpoisoned(&self.state);
        loop {
            if let Some(r) = g.reason {
                return Some(r);
            }
            let now = now_ns();
            if now >= deadline {
                return None;
            }
            let rem = std::time::Duration::from_nanos(deadline - now);
            let (ng, timed_out) = crate::sync::wait_timeout_unpoisoned(&self.cv, g, rem);
            g = ng;
            if let Some(r) = g.reason {
                return Some(r);
            }
            if timed_out {
                return None;
            }
        }
    }
}

/// Metadata identifying a waiter entering [`WaitIndex`].
#[derive(Clone, Copy, Debug)]
pub struct WaiterSpec {
    pub domain: DomainId,
    pub ctx: ContextId,
    pub kind: ContextKind,
    pub interruptible: bool,
}

struct WaiterEntry {
    spec: WaiterSpec,
    slot: Arc<WaitSlot>,
    /// Set when a `WakeReason::Ready` notify skipped this waiter because its domain was paused
    /// (`#1171`), so `set_domain_paused(domain, false)` re-admits it cleanly on `SIGCONT`.
    missed_ready: bool,
}

/// What [`WaitIndex::register_futex`] or [`WaitIndex::register_object`] returns to the Caller.
pub enum RegisteredPark {
    /// Did not park (e.g., futex word was not equal -> `1`, or object already ready -> `0`).
    Immediate(i64),
    /// Did not park because `spec.interruptible` was set and an interrupt was already pending
    /// under the `WaitIndex` lock (`^C` race closure, `#3202`).
    Interrupted,
    /// Did not park because `spec.domain` is already paused (`PollFlags::PAUSED`); the caller
    /// should enter the pause gate instead of blocking on `key`.
    Paused,
    /// Did not park because `spec.domain` has already been revoked (`DomainControl::end` /
    /// `kill`); the caller must not park and should exit with the domain's terminal state
    /// (`#3225`, Invariant 6).
    Revoked,
    /// Waiter is parked in the queue; `slot` will receive the [`WakeReason`].
    /// If `spec.kind == ContextKind::GuestFiber`, the caller must yield `FIBER_PARKED` (status 3)
    /// without blocking the Carrier OS thread.
    Parked {
        slot: Arc<WaitSlot>,
        decision: ParkDecision,
    },
}

/// Outcome of [`WaitIndex::notify_and_register_futex_checked`] (`#3312`).
pub struct NotifyAndPark {
    /// Number of FIFO waiters woken on `notify_key`.
    pub woken: u32,
    /// When `woken == 1`, the `(DomainId, ContextId)` of the single woken peer so a cooperative
    /// carrier can opportunistically hand execution directly to it when the caller parks
    /// (Invariant 4: execution-carrier hint only, never priority or fairness policy).
    pub handoff_hint: Option<(DomainId, ContextId)>,
    /// Park registration result for the caller on `wait_key`.
    pub park: RegisteredPark,
}

/// Optional host-level wake hook called *outside* `WaitIndex`'s lock whenever a waiter is woken
/// (e.g., to push a woken cooperative Context or `GuestFiber` back onto a runnable queue).
pub type WakeCallback = std::sync::Arc<dyn Fn(WaiterSpec, WakeReason) + Send + Sync>;

/// Fixed-capacity inline stack batch with cold heap overflow (`#![forbid(unsafe_code)]`,
/// Loom-safe, `#3315`). Eliminates steady-state heap allocation on `notify` and wake sweeps when
/// waking up to `N` waiters.
struct SmallBatch<T, const N: usize> {
    inline: [Option<T>; N],
    inline_len: usize,
    overflow: Vec<T>,
}

impl<T, const N: usize> SmallBatch<T, N> {
    fn new() -> Self {
        Self {
            inline: std::array::from_fn(|_| None),
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, item: T) {
        if self.inline_len < N {
            self.inline[self.inline_len] = Some(item);
            self.inline_len += 1;
        } else {
            self.overflow.push(item);
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.inline_len + self.overflow.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.overflow.is_empty()
    }

    #[inline]
    fn first(&self) -> Option<&T> {
        if self.inline_len > 0 {
            self.inline[0].as_ref()
        } else {
            self.overflow.first()
        }
    }

    fn drain_into<F: FnMut(T)>(mut self, mut f: F) {
        for slot in self.inline.iter_mut().take(self.inline_len) {
            if let Some(item) = slot.take() {
                f(item);
            }
        }
        for item in self.overflow {
            f(item);
        }
    }
}

/// Inline capacity for [`SmallBatch`] on `WaitIndex` wake paths.
const INLINE_WAKES: usize = 8;

/// Per-key FIFO waiter queue with a zero-allocation single-waiter representation (`#3315`).
///
/// The overwhelming majority of futex and object wait keys hold at most one parked waiter at a
/// time (e.g., SPSC ring doorbells). Storing a lone waiter inline avoids allocating and freeing a
/// `VecDeque` on every park/notify cycle.
#[derive(Default)]
enum WaitQueue {
    #[default]
    Empty,
    One(WaiterEntry),
    Many(VecDeque<WaiterEntry>),
}

impl WaitQueue {
    fn push_back(&mut self, entry: WaiterEntry) {
        match std::mem::replace(self, WaitQueue::Empty) {
            WaitQueue::Empty => *self = WaitQueue::One(entry),
            WaitQueue::One(first) => {
                let mut q = VecDeque::with_capacity(4);
                q.push_back(first);
                q.push_back(entry);
                *self = WaitQueue::Many(q);
            }
            WaitQueue::Many(mut q) => {
                q.push_back(entry);
                *self = WaitQueue::Many(q);
            }
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            WaitQueue::Empty => true,
            WaitQueue::One(_) => false,
            WaitQueue::Many(q) => q.is_empty(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            WaitQueue::Empty => 0,
            WaitQueue::One(_) => 1,
            WaitQueue::Many(q) => q.len(),
        }
    }

    fn remove_by_ctx(&mut self, ctx: ContextId) -> Option<WaiterEntry> {
        match self {
            WaitQueue::Empty => None,
            WaitQueue::One(e) if e.spec.ctx == ctx => {
                match std::mem::replace(self, WaitQueue::Empty) {
                    WaitQueue::One(entry) => Some(entry),
                    _ => unreachable!(),
                }
            }
            WaitQueue::One(_) => None,
            WaitQueue::Many(q) => {
                let pos = q.iter().position(|e| e.spec.ctx == ctx)?;
                q.remove(pos)
            }
        }
    }

    /// Pop up to `max_take` FIFO waiters matching `pred`, optionally visiting skipped entries
    /// (for `#1171` `missed_ready` tagging).
    fn drain_matching<P, S>(
        &mut self,
        max_take: usize,
        mut pred: P,
        mut on_skip: S,
        out: &mut SmallBatch<WaiterEntry, INLINE_WAKES>,
        stripes: &FutexStripes,
        key: &WaitKey,
    ) where
        P: FnMut(&WaiterEntry) -> bool,
        S: FnMut(&mut WaiterEntry),
    {
        if max_take == 0 {
            return;
        }
        match self {
            WaitQueue::Empty => {}
            WaitQueue::One(entry) => {
                if pred(entry) {
                    if let WaitQueue::One(taken) = std::mem::replace(self, WaitQueue::Empty) {
                        stripes.leave(key);
                        out.push(taken);
                    }
                } else {
                    on_skip(entry);
                }
            }
            WaitQueue::Many(q) => {
                let mut taken = 0usize;
                let mut idx = 0usize;
                while taken < max_take && idx < q.len() {
                    if pred(&q[idx]) {
                        let entry = q.remove(idx).unwrap();
                        stripes.leave(key);
                        out.push(entry);
                        taken += 1;
                    } else {
                        on_skip(&mut q[idx]);
                        idx += 1;
                    }
                }
            }
        }
    }

    /// Pop the first FIFO waiter matching `pred` (zero-stack-batch fast path for `notify(..., 1)`).
    fn pop_one_matching<P, S>(
        &mut self,
        mut pred: P,
        mut on_skip: S,
        stripes: &FutexStripes,
        key: &WaitKey,
    ) -> Option<WaiterEntry>
    where
        P: FnMut(&WaiterEntry) -> bool,
        S: FnMut(&mut WaiterEntry),
    {
        match self {
            WaitQueue::Empty => None,
            WaitQueue::One(entry) => {
                if pred(entry) {
                    if let WaitQueue::One(taken) = std::mem::replace(self, WaitQueue::Empty) {
                        stripes.leave(key);
                        return Some(taken);
                    }
                    None
                } else {
                    on_skip(entry);
                    None
                }
            }
            WaitQueue::Many(q) => {
                let mut idx = 0usize;
                while idx < q.len() {
                    if pred(&q[idx]) {
                        let entry = q.remove(idx).unwrap();
                        stripes.leave(key);
                        return Some(entry);
                    }
                    on_skip(&mut q[idx]);
                    idx += 1;
                }
                None
            }
        }
    }

    fn count_domain(&self, domain: DomainId) -> usize {
        match self {
            WaitQueue::Empty => 0,
            WaitQueue::One(e) => usize::from(e.spec.domain == domain),
            WaitQueue::Many(q) => q.iter().filter(|e| e.spec.domain == domain).count(),
        }
    }
}

struct WaitState {
    queues: HashMap<WaitKey, WaitQueue>,
    /// Domains currently paused (`DomainControl::set_paused(true)`). Protected by the same lock
    /// as `queues` so `#1171` stopped-reader withholding in `notify` needs zero extra locks and has
    /// zero lock-ordering cycles.
    paused_domains: std::collections::HashSet<DomainId>,
    /// Domains permanently revoked (`DomainControl::end` / `kill`). Protected by the same lock as
    /// `queues` so a concurrent or subsequent `register_futex*` / `register_object*` can never
    /// enqueue a waiter after domain teardown (`#3225`, Invariant 6).
    revoked_domains: std::collections::HashSet<DomainId>,
}

/// Unified wait table shared by all domains in a runtime instance.
pub struct WaitIndex {
    stripes: FutexStripes,
    state: Mutex<WaitState>,
    /// Number of dequeued waiters currently in transit between `state` unlock and
    /// `WaitSlot::wake` (which decrements the runtime's untimed-blocked carrier count).
    /// Checked by parallel deadlock detection so a preempted `deliver_wakes` never causes a
    /// false-positive `ThreadFault`.
    pending_wakes: AtomicU64,
    on_wake: Option<WakeCallback>,
}

impl Default for WaitIndex {
    fn default() -> WaitIndex {
        WaitIndex::new(None)
    }
}

impl WaitIndex {
    /// Construct a new `WaitIndex`, with an optional `on_wake` callback invoked whenever any
    /// waiter leaves a queue with a [`WakeReason`].
    pub fn new(on_wake: Option<WakeCallback>) -> WaitIndex {
        WaitIndex {
            stripes: FutexStripes::default(),
            state: Mutex::new(WaitState {
                queues: HashMap::new(),
                paused_domains: std::collections::HashSet::new(),
                revoked_domains: std::collections::HashSet::new(),
            }),
            pending_wakes: AtomicU64::new(0),
            on_wake,
        }
    }

    /// True while any waiter removed from a wait queue is still awaiting `WaitSlot::wake`.
    pub fn has_pending_wakes(&self) -> bool {
        self.pending_wakes.load(Ordering::SeqCst) != 0
    }

    /// Dekker-ordered futex registration (no interrupt-pending check).
    pub fn register_futex<F>(&self, key: WaitKey, spec: WaiterSpec, check_eq: F) -> RegisteredPark
    where
        F: FnOnce() -> bool,
    {
        self.register_futex_checked(key, spec, check_eq, || false)
    }

    /// Dekker-ordered futex registration with atomic under-lock `revoked_domains`,
    /// `interrupt_pending` (`^C` race closure), and `#1171` paused-domain checks:
    /// 1. Under `state` lock, reject already-revoked domains with `RegisteredPark::Revoked`.
    /// 2. Count in on `stripes` + `fence(SeqCst)`.
    /// 3. Run `check_eq()` to verify the guest word still equals `expected`.
    /// 4. If `spec.domain` is paused, count out and return `RegisteredPark::Paused`.
    /// 5. If `spec.interruptible && interrupt_pending()`, count out and return
    ///    `RegisteredPark::Interrupted`.
    /// 6. Otherwise enqueue FIFO waiter and return `RegisteredPark::Parked`.
    pub fn register_futex_checked<F, I>(
        &self,
        key: WaitKey,
        spec: WaiterSpec,
        check_eq: F,
        interrupt_pending: I,
    ) -> RegisteredPark
    where
        F: FnOnce() -> bool,
        I: FnOnce() -> bool,
    {
        let mut st = lock_unpoisoned(&self.state);
        self.register_futex_locked(&mut st, key, spec, check_eq, interrupt_pending)
    }

    fn register_futex_locked<F, I>(
        &self,
        st: &mut WaitState,
        key: WaitKey,
        spec: WaiterSpec,
        check_eq: F,
        interrupt_pending: I,
    ) -> RegisteredPark
    where
        F: FnOnce() -> bool,
        I: FnOnce() -> bool,
    {
        if st.revoked_domains.contains(&spec.domain) {
            return RegisteredPark::Revoked;
        }
        self.stripes.enter(&key);
        if !check_eq() {
            self.stripes.leave(&key);
            return RegisteredPark::Immediate(1);
        }
        if st.paused_domains.contains(&spec.domain) {
            self.stripes.leave(&key);
            return RegisteredPark::Paused;
        }
        if spec.interruptible && interrupt_pending() {
            self.stripes.leave(&key);
            return RegisteredPark::Interrupted;
        }
        let slot = WaitSlot::new();
        let entry = WaiterEntry {
            spec,
            slot: Arc::clone(&slot),
            missed_ready: false,
        };
        st.queues.entry(key).or_default().push_back(entry);
        let decision = if spec.kind == ContextKind::GuestFiber {
            ParkDecision::YieldFiber
        } else {
            ParkDecision::Blocked(WakeReason::Ready)
        };
        RegisteredPark::Parked { slot, decision }
    }

    /// Fused doorbell wake + Dekker-ordered futex registration under a **single** queue mutex
    /// acquisition (`#3312`).
    ///
    /// Wakes up to `notify_count` FIFO waiters on `notify_key` (with `#1171` stopped-reader
    /// withholding) and atomically registers the caller on `wait_key` (sharing the exact same
    /// `revoked_domains`, Dekker stripe fence, `check_eq`, paused, and interrupt checks as
    /// [`Self::register_futex_checked`]) before dropping the queue lock and delivering wakes.
    ///
    /// Because the notify runs before wait registration under the same lock:
    /// - Two peers executing mutual `notify_and_register_futex_checked` serialize cleanly with
    ///   zero lost wakeups.
    /// - Calling with `notify_key == wait_key` wakes pre-existing waiters without self-waking.
    /// - When `woken == 1`, `handoff_hint` records the lone woken peer's `(DomainId, ContextId)`
    ///   for opportunistic carrier hand-off when the caller parks (Invariant 4: carrier hint only).
    #[allow(clippy::too_many_arguments)]
    pub fn notify_and_register_futex_checked<F, I>(
        &self,
        notify_key: WaitKey,
        notify_count: u32,
        notify_reason: WakeReason,
        wait_key: WaitKey,
        spec: WaiterSpec,
        check_eq: F,
        interrupt_pending: I,
    ) -> NotifyAndPark
    where
        F: FnOnce() -> bool,
        I: FnOnce() -> bool,
    {
        if notify_count <= 1 {
            let (entry, park) = {
                let mut st = lock_unpoisoned(&self.state);
                let taken = if notify_count == 1 {
                    let withhold_paused =
                        notify_reason == WakeReason::Ready && !st.paused_domains.is_empty();
                    let WaitState {
                        queues,
                        paused_domains,
                        ..
                    } = &mut *st;
                    let mut one = None;
                    if let Some(q) = queues.get_mut(&notify_key) {
                        one = q.pop_one_matching(
                            |e| !(withhold_paused && paused_domains.contains(&e.spec.domain)),
                            |e| {
                                e.missed_ready = true;
                            },
                            &self.stripes,
                            &notify_key,
                        );
                        if q.is_empty() {
                            queues.remove(&notify_key);
                        }
                    }
                    if one.is_some() {
                        self.pending_wakes.fetch_add(1, Ordering::SeqCst);
                    }
                    one
                } else {
                    None
                };
                let park = self.register_futex_locked(
                    &mut st,
                    wait_key,
                    spec,
                    check_eq,
                    interrupt_pending,
                );
                (taken, park)
            };
            let (woken, handoff_hint) = match entry {
                Some(e) => {
                    let hint = (e.spec.domain, e.spec.ctx);
                    let n = self.deliver_one_wake(e, notify_reason);
                    (n, Some(hint))
                }
                None => (0, None),
            };
            return NotifyAndPark {
                woken,
                handoff_hint,
                park,
            };
        }

        let mut woken_batch: SmallBatch<WaiterEntry, INLINE_WAKES> = SmallBatch::new();
        let park = {
            let mut st = lock_unpoisoned(&self.state);
            let withhold_paused =
                notify_reason == WakeReason::Ready && !st.paused_domains.is_empty();
            let WaitState {
                queues,
                paused_domains,
                ..
            } = &mut *st;
            if let Some(q) = queues.get_mut(&notify_key) {
                q.drain_matching(
                    notify_count as usize,
                    |e| !(withhold_paused && paused_domains.contains(&e.spec.domain)),
                    |e| {
                        e.missed_ready = true;
                    },
                    &mut woken_batch,
                    &self.stripes,
                    &notify_key,
                );
                if q.is_empty() {
                    queues.remove(&notify_key);
                }
            }
            if !woken_batch.is_empty() {
                self.pending_wakes
                    .fetch_add(woken_batch.len() as u64, Ordering::SeqCst);
            }
            self.register_futex_locked(&mut st, wait_key, spec, check_eq, interrupt_pending)
        };
        let handoff_hint = if woken_batch.len() == 1 {
            woken_batch.first().map(|e| (e.spec.domain, e.spec.ctx))
        } else {
            None
        };
        let woken = self.deliver_wakes(woken_batch, notify_reason);
        NotifyAndPark {
            woken,
            handoff_hint,
            park,
        }
    }

    /// Register a waiter on a kernel waitable object (`WaitKey::Object(id)`), guarded by
    /// `still_waiting()` under the queue lock so a concurrent signal cannot be lost.
    pub fn register_object<F>(
        &self,
        key: WaitKey,
        spec: WaiterSpec,
        still_waiting: F,
    ) -> RegisteredPark
    where
        F: FnOnce() -> bool,
    {
        self.register_object_checked(key, spec, still_waiting, || false)
    }

    /// Register a waiter on a kernel waitable object (`WaitKey::Object(id)`), checking
    /// `revoked_domains`, `still_waiting()`, and (when `spec.interruptible`) `interrupt_pending()`
    /// under the queue lock so neither domain death (`#3225`), a concurrent signal, nor a
    /// concurrent `^C` interrupt can be lost (`#3202`).
    pub fn register_object_checked<F, I>(
        &self,
        key: WaitKey,
        spec: WaiterSpec,
        still_waiting: F,
        interrupt_pending: I,
    ) -> RegisteredPark
    where
        F: FnOnce() -> bool,
        I: FnOnce() -> bool,
    {
        let mut st = lock_unpoisoned(&self.state);
        if st.revoked_domains.contains(&spec.domain) {
            return RegisteredPark::Revoked;
        }
        let is_futex = matches!(key, WaitKey::Futex { .. });
        if is_futex {
            self.stripes.enter(&key);
        }
        if !still_waiting() {
            if is_futex {
                self.stripes.leave(&key);
            }
            return RegisteredPark::Immediate(0);
        }
        if st.paused_domains.contains(&spec.domain) {
            if is_futex {
                self.stripes.leave(&key);
            }
            return RegisteredPark::Paused;
        }
        if spec.interruptible && interrupt_pending() {
            if is_futex {
                self.stripes.leave(&key);
            }
            return RegisteredPark::Interrupted;
        }
        let slot = WaitSlot::new();
        let entry = WaiterEntry {
            spec,
            slot: Arc::clone(&slot),
            missed_ready: false,
        };
        st.queues.entry(key).or_default().push_back(entry);
        drop(st);
        let decision = if spec.kind == ContextKind::GuestFiber {
            ParkDecision::YieldFiber
        } else {
            ParkDecision::Blocked(WakeReason::Ready)
        };
        RegisteredPark::Parked { slot, decision }
    }

    /// Wake up to `count` FIFO waiters on `key` with `reason`.
    ///
    /// For `WaitKey::Futex`, checks the lock-free stripe counter first (Dekker `fence(SeqCst)` +
    /// load): if 0, returns `0` immediately without touching the queue mutex (`#2989`).
    ///
    /// `#1171` stopped-reader withholding: when `reason == WakeReason::Ready`, waiters whose
    /// domain is currently paused (`paused_domains`) are skipped (recording `missed_ready = true`)
    /// so a stopped process cannot steal a data-arrival wake from a running sibling; resuming the
    /// domain (`set_domain_paused(domain, false)`) re-admits any skipped waiter cleanly.
    pub fn notify(&self, key: WaitKey, count: u32, reason: WakeReason) -> u32 {
        if count == 0 {
            return 0;
        }
        if matches!(key, WaitKey::Futex { .. }) && self.stripes.quiet(&key) {
            return 0;
        }
        if count == 1 {
            let entry = {
                let mut st = lock_unpoisoned(&self.state);
                let withhold_paused = reason == WakeReason::Ready && !st.paused_domains.is_empty();
                let WaitState {
                    queues,
                    paused_domains,
                    ..
                } = &mut *st;
                let mut taken = None;
                if let Some(q) = queues.get_mut(&key) {
                    taken = q.pop_one_matching(
                        |e| !(withhold_paused && paused_domains.contains(&e.spec.domain)),
                        |e| {
                            e.missed_ready = true;
                        },
                        &self.stripes,
                        &key,
                    );
                    if q.is_empty() {
                        queues.remove(&key);
                    }
                }
                if taken.is_some() {
                    self.pending_wakes.fetch_add(1, Ordering::SeqCst);
                }
                taken
            };
            return match entry {
                Some(e) => self.deliver_one_wake(e, reason),
                None => 0,
            };
        }
        let mut woken: SmallBatch<WaiterEntry, INLINE_WAKES> = SmallBatch::new();
        {
            let mut st = lock_unpoisoned(&self.state);
            let withhold_paused = reason == WakeReason::Ready && !st.paused_domains.is_empty();
            let WaitState {
                queues,
                paused_domains,
                ..
            } = &mut *st;
            if let Some(q) = queues.get_mut(&key) {
                q.drain_matching(
                    count as usize,
                    |e| !(withhold_paused && paused_domains.contains(&e.spec.domain)),
                    |e| {
                        e.missed_ready = true;
                    },
                    &mut woken,
                    &self.stripes,
                    &key,
                );
                if q.is_empty() {
                    queues.remove(&key);
                }
            }
            if !woken.is_empty() {
                self.pending_wakes
                    .fetch_add(woken.len() as u64, Ordering::SeqCst);
            }
        }
        self.deliver_wakes(woken, reason)
    }

    /// Wake *all* waiters on `key` with `reason` (e.g., thread exit / object completion).
    pub fn notify_all(&self, key: WaitKey, reason: WakeReason) -> u32 {
        self.notify(key, u32::MAX, reason)
    }

    /// Record whether `domain` is paused (`#1171` stopped-reader withholding).
    ///
    /// - When `paused == true`: inserts `domain` into `paused_domains` (unless already revoked)
    ///   and wakes every currently parked waiter belonging to `domain` with `WakeReason::Paused`
    ///   so they enter the pause gate immediately.
    /// - When `paused == false`: removes `domain` from `paused_domains` and wakes any queued
    ///   waiter of `domain` that missed a `WakeReason::Ready` notification while stopped.
    pub fn set_domain_paused(&self, domain: DomainId, paused: bool) -> u32 {
        let mut woken: SmallBatch<WaiterEntry, INLINE_WAKES> = SmallBatch::new();
        let reason = if paused {
            WakeReason::Paused
        } else {
            WakeReason::Ready
        };
        {
            let mut st = lock_unpoisoned(&self.state);
            if paused {
                if st.revoked_domains.contains(&domain) {
                    return 0;
                }
                st.paused_domains.insert(domain);
                for (&key, q) in st.queues.iter_mut() {
                    q.drain_matching(
                        usize::MAX,
                        |e| e.spec.domain == domain,
                        |_| {},
                        &mut woken,
                        &self.stripes,
                        &key,
                    );
                }
            } else {
                st.paused_domains.remove(&domain);
                for (&key, q) in st.queues.iter_mut() {
                    q.drain_matching(
                        usize::MAX,
                        |e| e.spec.domain == domain && e.missed_ready,
                        |_| {},
                        &mut woken,
                        &self.stripes,
                        &key,
                    );
                }
            }
            st.queues.retain(|_, q| !q.is_empty());
            if !woken.is_empty() {
                self.pending_wakes
                    .fetch_add(woken.len() as u64, Ordering::SeqCst);
            }
        }
        let n = self.deliver_wakes(woken, reason);
        if !paused && n == 0 {
            if let Some(cb) = &self.on_wake {
                cb(
                    WaiterSpec {
                        domain,
                        ctx: ContextId(0),
                        kind: ContextKind::Root,
                        interruptible: false,
                    },
                    WakeReason::Ready,
                );
            }
        }
        n
    }

    /// Mark `domain` paused in `WaitIndex` WITHOUT waking already-parked waiters (used in tests
    /// and when withholding wakes for an already-queued reader).
    pub fn mark_domain_paused_only(&self, domain: DomainId, paused: bool) -> u32 {
        if !paused {
            return self.set_domain_paused(domain, false);
        }
        let mut st = lock_unpoisoned(&self.state);
        if !st.revoked_domains.contains(&domain) {
            st.paused_domains.insert(domain);
        }
        0
    }

    /// Remove `domain` from `paused_domains` when it terminates so dead IDs are never retained.
    pub fn clear_domain_paused(&self, domain: DomainId) {
        let was_paused = lock_unpoisoned(&self.state).paused_domains.remove(&domain);
        if was_paused {
            if let Some(cb) = &self.on_wake {
                cb(
                    WaiterSpec {
                        domain,
                        ctx: ContextId(0),
                        kind: ContextKind::Root,
                        interruptible: false,
                    },
                    WakeReason::Revoked,
                );
            }
        }
    }

    /// Permanently revoke `domain` in this `WaitIndex` (`DomainControl::end` / `kill`, `#3225`):
    /// atomically under the queue lock, record `domain` in `revoked_domains` (so no concurrent or
    /// subsequent `register_futex*` / `register_object*` can enqueue a waiter after teardown),
    /// clear any paused state, and wake every queued waiter of `domain` with `WakeReason::Revoked`.
    pub fn revoke_domain(&self, domain: DomainId) -> u32 {
        let mut woken: SmallBatch<WaiterEntry, INLINE_WAKES> = SmallBatch::new();
        let was_paused = {
            let mut st = lock_unpoisoned(&self.state);
            st.revoked_domains.insert(domain);
            let was_paused = st.paused_domains.remove(&domain);
            for (&key, q) in st.queues.iter_mut() {
                q.drain_matching(
                    usize::MAX,
                    |e| e.spec.domain == domain,
                    |_| {},
                    &mut woken,
                    &self.stripes,
                    &key,
                );
            }
            st.queues.retain(|_, q| !q.is_empty());
            if !woken.is_empty() {
                self.pending_wakes
                    .fetch_add(woken.len() as u64, Ordering::SeqCst);
            }
            was_paused
        };
        let n = self.deliver_wakes(woken, WakeReason::Revoked);
        if was_paused || n == 0 {
            if let Some(cb) = &self.on_wake {
                cb(
                    WaiterSpec {
                        domain,
                        ctx: ContextId(0),
                        kind: ContextKind::Root,
                        interruptible: false,
                    },
                    WakeReason::Revoked,
                );
            }
        }
        n
    }

    /// Clear `domain`'s revoked marker when rewinding a time-travel debug checkpoint.
    pub fn clear_domain_revoked(&self, domain: DomainId) {
        lock_unpoisoned(&self.state).revoked_domains.remove(&domain);
    }

    /// Remove a specific waiter (e.g., on timeout) if it is still queued, returning `true` if
    /// removed before any notifier popped it.
    pub fn cancel(&self, key: WaitKey, ctx: ContextId, reason: WakeReason) -> bool {
        let removed = {
            let mut st = lock_unpoisoned(&self.state);
            let mut found = None;
            if let Some(q) = st.queues.get_mut(&key) {
                if let Some(entry) = q.remove_by_ctx(ctx) {
                    self.stripes.leave(&key);
                    found = Some(entry);
                }
                if q.is_empty() {
                    st.queues.remove(&key);
                }
            }
            if found.is_some() {
                self.pending_wakes.fetch_add(1, Ordering::SeqCst);
            }
            found
        };
        if let Some(entry) = removed {
            let woke = entry.slot.wake(reason);
            let prev = self.pending_wakes.fetch_sub(1, Ordering::SeqCst);
            debug_assert!(prev != 0, "pending_wakes underflowed in cancel");
            if woke {
                if let Some(cb) = &self.on_wake {
                    cb(entry.spec, reason);
                }
                return true;
            }
        }
        false
    }

    /// Domain-scoped wake sweep (Invariant 12: never sweeps other domains).
    ///
    /// When `only_interruptible` is `true` (e.g., `DomainControl::interrupt_parks()`), non-
    /// interruptible waits remain queued. When `false` (e.g., `DomainControl::end()` or
    /// `set_paused(true)`), every waiter belonging to `domain` is woken.
    pub fn wake_domain(
        &self,
        domain: DomainId,
        reason: WakeReason,
        only_interruptible: bool,
    ) -> u32 {
        self.wake_domain_if(domain, reason, only_interruptible, || true)
    }

    /// Domain-scoped wake sweep gated by `should_wake`, evaluated **under `WaitIndex`'s lock**.
    ///
    /// Returning `false` from `should_wake` aborts the sweep with `0` wakes before touching any
    /// queue — preventing a delayed `interrupt_parks()` from waking a *new* park registered after
    /// the triggering upcall was already consumed and disarmed.
    pub fn wake_domain_if(
        &self,
        domain: DomainId,
        reason: WakeReason,
        only_interruptible: bool,
        should_wake: impl FnOnce() -> bool,
    ) -> u32 {
        let mut woken: SmallBatch<WaiterEntry, INLINE_WAKES> = SmallBatch::new();
        {
            let mut st = lock_unpoisoned(&self.state);
            if !should_wake() {
                return 0;
            }
            for (&key, q) in st.queues.iter_mut() {
                q.drain_matching(
                    usize::MAX,
                    |e| e.spec.domain == domain && (!only_interruptible || e.spec.interruptible),
                    |_| {},
                    &mut woken,
                    &self.stripes,
                    &key,
                );
            }
            st.queues.retain(|_, q| !q.is_empty());
            if !woken.is_empty() {
                self.pending_wakes
                    .fetch_add(woken.len() as u64, Ordering::SeqCst);
            }
        }
        let n = self.deliver_wakes(woken, reason);
        if n == 0 && matches!(reason, WakeReason::Freeze) {
            if let Some(cb) = &self.on_wake {
                cb(
                    WaiterSpec {
                        domain,
                        ctx: ContextId(0),
                        kind: ContextKind::Root,
                        interruptible: false,
                    },
                    reason,
                );
            }
        }
        n
    }

    /// Wake every queued waiter belonging to `(domain, ctx)` with `reason`.
    pub fn wake_context(&self, domain: DomainId, ctx: ContextId, reason: WakeReason) -> u32 {
        let mut woken: SmallBatch<WaiterEntry, INLINE_WAKES> = SmallBatch::new();
        {
            let mut st = lock_unpoisoned(&self.state);
            for (&key, q) in st.queues.iter_mut() {
                q.drain_matching(
                    usize::MAX,
                    |e| e.spec.domain == domain && e.spec.ctx == ctx,
                    |_| {},
                    &mut woken,
                    &self.stripes,
                    &key,
                );
            }
            st.queues.retain(|_, q| !q.is_empty());
            if !woken.is_empty() {
                self.pending_wakes
                    .fetch_add(woken.len() as u64, Ordering::SeqCst);
            }
        }
        self.deliver_wakes(woken, reason)
    }

    /// Non-blocking wake of every queued waiter across all domains (for a browser main thread
    /// calling `RunDoor::stop()`, which cannot block on any mutex). Returns `true` once every
    /// queued waiter has been woken, or `false` if any lock was busy (caller retries).
    #[cfg(not(any(loom, shuttle)))]
    pub fn try_wake_all(&self, reason: WakeReason) -> bool {
        let mut st = match self.state.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        let mut all_done = true;
        let mut callbacks: SmallBatch<WaiterSpec, INLINE_WAKES> = SmallBatch::new();
        for (&key, q) in st.queues.iter_mut() {
            match q {
                WaitQueue::Empty => {}
                WaitQueue::One(entry) => match entry.slot.try_wake(reason) {
                    Some(woken) => {
                        if let WaitQueue::One(taken) = std::mem::replace(q, WaitQueue::Empty) {
                            self.stripes.leave(&key);
                            if woken {
                                callbacks.push(taken.spec);
                            }
                        }
                    }
                    None => all_done = false,
                },
                WaitQueue::Many(deque) => {
                    let mut i = 0;
                    while i < deque.len() {
                        match deque[i].slot.try_wake(reason) {
                            Some(woken) => {
                                let entry = deque.remove(i).unwrap();
                                self.stripes.leave(&key);
                                if woken {
                                    callbacks.push(entry.spec);
                                }
                            }
                            None => {
                                all_done = false;
                                i += 1;
                            }
                        }
                    }
                }
            }
        }
        st.queues.retain(|_, q| !q.is_empty());
        drop(st);
        if let Some(cb) = &self.on_wake {
            callbacks.drain_into(|spec| cb(spec, reason));
        }
        all_done
    }

    #[inline]
    fn deliver_one_wake(&self, entry: WaiterEntry, reason: WakeReason) -> u32 {
        let woke = entry.slot.wake(reason);
        let prev = self.pending_wakes.fetch_sub(1, Ordering::SeqCst);
        debug_assert!(prev != 0, "pending_wakes underflowed in deliver_one_wake");
        if woke {
            if let Some(cb) = &self.on_wake {
                cb(entry.spec, reason);
            }
            1
        } else {
            0
        }
    }

    fn deliver_wakes(
        &self,
        woken: SmallBatch<WaiterEntry, INLINE_WAKES>,
        reason: WakeReason,
    ) -> u32 {
        let mut n = 0u32;
        woken.drain_into(|entry| {
            n += self.deliver_one_wake(entry, reason);
        });
        n
    }

    /// Number of currently parked waiters belonging to `domain` (used by `#2967` last-sleeper
    /// deadlock settle).
    pub fn parked_count(&self, domain: DomainId) -> usize {
        let st = lock_unpoisoned(&self.state);
        st.queues.values().map(|q| q.count_domain(domain)).sum()
    }

    /// Total parked waiters across all keys (for diagnostics and tests).
    pub fn total_parked(&self) -> usize {
        let st = lock_unpoisoned(&self.state);
        st.queues.values().map(WaitQueue::len).sum()
    }

    #[cfg(test)]
    pub(crate) fn stripe_total(&self) -> u64 {
        self.stripes.total()
    }
}

#[cfg(all(test, not(any(loom, shuttle))))]
mod tests {
    use super::*;
    use crate::types::{MemSpaceId, WaitableId};

    #[test]
    fn futex_fifo_notify_and_lock_free_quiet_path() {
        let idx = WaitIndex::default();
        let k = WaitKey::Futex {
            space: MemSpaceId(1),
            offset: 64,
        };
        assert_eq!(idx.notify(k, 1, WakeReason::Ready), 0);

        let s1 = WaiterSpec {
            domain: DomainId(0),
            ctx: ContextId(1),
            kind: ContextKind::Thread,
            interruptible: true,
        };
        let s2 = WaiterSpec {
            domain: DomainId(0),
            ctx: ContextId(2),
            kind: ContextKind::GuestFiber,
            interruptible: true,
        };
        let slot1 = match idx.register_futex(k, s1, || true) {
            RegisteredPark::Parked { slot, decision } => {
                assert_eq!(decision, ParkDecision::Blocked(WakeReason::Ready));
                slot
            }
            _ => panic!("expected parked"),
        };
        let slot2 = match idx.register_futex(k, s2, || true) {
            RegisteredPark::Parked { slot, decision } => {
                assert_eq!(decision, ParkDecision::YieldFiber);
                slot
            }
            _ => panic!("expected parked fiber"),
        };
        assert_eq!(idx.stripe_total(), 2);

        // FIFO: wakes slot1 first, slot2 stays parked.
        assert_eq!(idx.notify(k, 1, WakeReason::Ready), 1);
        assert_eq!(slot1.poll(), Some(WakeReason::Ready));
        assert_eq!(slot2.poll(), None);
        assert_eq!(idx.stripe_total(), 1);

        // Second notify wakes slot2.
        assert_eq!(idx.notify(k, 1, WakeReason::Ready), 1);
        assert_eq!(slot2.poll(), Some(WakeReason::Ready));
        assert_eq!(idx.stripe_total(), 0);
        assert_eq!(idx.total_parked(), 0);
    }

    #[test]
    fn domain_scoped_wake_never_touches_other_domains() {
        let idx = WaitIndex::default();
        let k = WaitKey::Object(WaitableId(99));
        let d0_intr = WaiterSpec {
            domain: DomainId(0),
            ctx: ContextId(1),
            kind: ContextKind::Root,
            interruptible: true,
        };
        let d0_non_intr = WaiterSpec {
            domain: DomainId(0),
            ctx: ContextId(2),
            kind: ContextKind::Thread,
            interruptible: false,
        };
        let d1_intr = WaiterSpec {
            domain: DomainId(1),
            ctx: ContextId(1),
            kind: ContextKind::Root,
            interruptible: true,
        };
        let slot_d0_i = match idx.register_object(k, d0_intr, || true) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!(),
        };
        let slot_d0_n = match idx.register_object(k, d0_non_intr, || true) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!(),
        };
        let slot_d1_i = match idx.register_object(k, d1_intr, || true) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!(),
        };

        // Interrupt domain 0 only: only d0's interruptible waiter wakes.
        assert_eq!(
            idx.wake_domain(DomainId(0), WakeReason::Interrupted, true),
            1
        );
        assert_eq!(slot_d0_i.poll(), Some(WakeReason::Interrupted));
        assert_eq!(slot_d0_n.poll(), None);
        assert_eq!(slot_d1_i.poll(), None);

        // End domain 0: d0's non-interruptible waiter wakes; domain 1 stays untouched!
        assert_eq!(idx.wake_domain(DomainId(0), WakeReason::Revoked, false), 1);
        assert_eq!(slot_d0_n.poll(), Some(WakeReason::Revoked));
        assert_eq!(slot_d1_i.poll(), None);
    }

    #[test]
    fn stripe_is_cache_line_aligned() {
        assert_eq!(std::mem::align_of::<Stripe>(), 128);
        assert_eq!(std::mem::size_of::<Stripe>(), 128);
    }

    #[test]
    fn stopped_reader_withholding_and_interrupt_pending() {
        let idx = WaitIndex::default();
        let k = WaitKey::Object(WaitableId(42));
        let stopped_dom = WaiterSpec {
            domain: DomainId(10),
            ctx: ContextId(0),
            kind: ContextKind::Root,
            interruptible: true,
        };
        let running_dom = WaiterSpec {
            domain: DomainId(11),
            ctx: ContextId(0),
            kind: ContextKind::Root,
            interruptible: true,
        };
        let slot_stopped = match idx.register_object(k, stopped_dom, || true) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!(),
        };
        let slot_running = match idx.register_object(k, running_dom, || true) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!(),
        };
        // Mark domain 10 paused without popping it: a single Ready notify must skip domain 10 and
        // wake domain 11 instead (#1171).
        idx.mark_domain_paused_only(DomainId(10), true);
        assert_eq!(idx.notify(k, 1, WakeReason::Ready), 1);
        assert_eq!(slot_stopped.poll(), None);
        assert_eq!(slot_running.poll(), Some(WakeReason::Ready));

        // Unpausing domain 10 re-admits the withheld waiter with WakeReason::Ready.
        assert_eq!(idx.set_domain_paused(DomainId(10), false), 1);
        assert_eq!(slot_stopped.poll(), Some(WakeReason::Ready));

        // Under-lock interrupt_pending returns RegisteredPark::Interrupted immediately.
        assert!(matches!(
            idx.register_object_checked(k, running_dom, || true, || true),
            RegisteredPark::Interrupted
        ));
    }

    /// #3214 — Pin the exact forced interleaving that caused false-positive `Trap::ThreadFault`
    /// deadlocks when `live_carriers` and `untimed_blocked_carriers` were separate atomics:
    /// 1. Joiner attaches to an unwoken slot while worker is live (`live = 2, blocked: 0 -> 1`).
    /// 2. Worker wakes the slot (`blocked: 1 -> 0`) and exits (`live: 2 -> 1`).
    /// 3. Joiner inspects the atomic `(live, blocked)` snapshot returned by `attach_untimed_carrier`:
    ///    it sees `(2, 1)` (`blocked < live`) rather than comparing stale `blocked = 1` against
    ///    post-exit `live = 1`, and worker's `fetch_sub(1 << 32)` sees `(1, 0)` (`blocked < live`).
    #[test]
    fn packed_untimed_carrier_snapshot_prevents_wake_exit_toctou() {
        let state = Arc::new(AtomicU64::new(2u64 << 32)); // live = 2, blocked = 0
        let wake_seq = Arc::new(AtomicU64::new(0));
        let slot = WaitSlot::new();

        // Step 1: joiner attaches while worker is still live.
        let packed = slot
            .attach_untimed_carrier(&state, &wake_seq)
            .expect("slot not yet woken");
        // Step 2 (forced interleaving before joiner inspects `packed`): worker wakes slot and exits.
        assert!(slot.wake(WakeReason::Ready));
        assert_eq!(wake_seq.load(Ordering::SeqCst), 1);
        let prev = state.fetch_sub(1u64 << 32, Ordering::SeqCst);
        let worker_rem_live = ((prev >> 32) as u32).saturating_sub(1);
        let worker_blocked = prev as u32;
        assert_eq!((worker_rem_live, worker_blocked), (1, 0));
        assert!(worker_blocked < worker_rem_live);

        // Step 3: joiner inspects its atomic snapshot from step 1 — no false-positive deadlock!
        let joiner_live = (packed >> 32) as u32;
        let joiner_blocked = packed as u32;
        assert_eq!((joiner_live, joiner_blocked), (2, 1));
        assert!(joiner_blocked < joiner_live);

        // Final counter state is clean: live = 1, blocked = 0.
        slot.detach_untimed_carrier();
        assert_eq!(state.load(Ordering::SeqCst), 1u64 << 32);
        assert_eq!(wake_seq.load(Ordering::SeqCst), 1);
    }

    /// Pin the offload-completion vs deadlock-check TOCTOU (seen in `cap_park` on macOS):
    /// 1. Child is blocked on an offload (`live = 2, blocked = 1`).
    /// 2. Root joins child (`blocked: 1 -> 2 == live`) and snapshots `(seq1, cur)`.
    /// 3. Before root checks `has_in_flight_offloads()`, the offload completes, wakes child
    ///    (`wake_seq` advances `0 -> 1`, `blocked: 2 -> 1`), and child clears its offload record.
    /// 4. Even if child re-blocks on a new offload (ABA on `carrier_state = (2, 2)`), root's
    ///    post-check observes `seq2 != seq1` and refuses to declare a false-positive deadlock.
    #[test]
    fn wake_seq_advances_before_unblock_closing_offload_deadlock_toctou() {
        let state = Arc::new(AtomicU64::new(2u64 << 32)); // live = 2, blocked = 0
        let wake_seq = Arc::new(AtomicU64::new(0));
        let child_slot = WaitSlot::new();
        let root_slot = WaitSlot::new();

        assert_eq!(
            child_slot.attach_untimed_carrier(&state, &wake_seq),
            Some((2u64 << 32) | 1)
        );
        let seq1 = wake_seq.load(Ordering::SeqCst);
        let cur = root_slot
            .attach_untimed_carrier(&state, &wake_seq)
            .expect("root attaches");
        assert_eq!(cur, (2u64 << 32) | 2);

        // Forced interleaving: child's offload wakes child, then child even re-parks (ABA!).
        assert!(child_slot.wake(WakeReason::Ready));
        let child_slot_2 = WaitSlot::new();
        assert_eq!(
            child_slot_2.attach_untimed_carrier(&state, &wake_seq),
            Some((2u64 << 32) | 2)
        );

        // Even though `carrier_state` returned to `(2, 2)`, `wake_seq` strictly advanced!
        assert_eq!(state.load(Ordering::SeqCst), cur);
        assert_ne!(wake_seq.load(Ordering::SeqCst), seq1);

        child_slot_2.detach_untimed_carrier();
        root_slot.detach_untimed_carrier();
        assert_eq!(state.load(Ordering::SeqCst), 2u64 << 32);
    }

    /// #3225 — `revoke_domain` wakes queued waiters and rejects any later `register_futex*` or
    /// `register_object*` for that domain with `RegisteredPark::Revoked`, without affecting other
    /// domains; `clear_domain_revoked` re-enables registration for time-travel debug rewind.
    #[test]
    fn revoke_domain_rejects_subsequent_registrations_until_cleared_3225() {
        let idx = WaitIndex::default();
        let fk = WaitKey::Futex {
            space: MemSpaceId(1),
            offset: 64,
        };
        let ok = WaitKey::Object(WaitableId(42));
        let d0 = WaiterSpec {
            domain: DomainId(0),
            ctx: ContextId(1),
            kind: ContextKind::Root,
            interruptible: true,
        };
        let d1 = WaiterSpec {
            domain: DomainId(1),
            ctx: ContextId(1),
            kind: ContextKind::Root,
            interruptible: true,
        };

        // Revoke domain 0 BEFORE any waiter registers (the exact macOS #3225 interleaving).
        assert_eq!(idx.revoke_domain(DomainId(0)), 0);
        assert!(matches!(
            idx.register_futex(fk, d0, || true),
            RegisteredPark::Revoked
        ));
        assert!(matches!(
            idx.register_object(ok, d0, || true),
            RegisteredPark::Revoked
        ));
        assert_eq!(idx.total_parked(), 0);
        assert_eq!(idx.stripe_total(), 0);

        // Domain 1 is unaffected (Invariant 12).
        let s1 = match idx.register_futex(fk, d1, || true) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!("domain 1 must still park"),
        };
        assert_eq!(idx.notify(fk, 1, WakeReason::Ready), 1);
        assert_eq!(s1.poll(), Some(WakeReason::Ready));

        // Time-travel debug rewind clears revocation cleanly.
        idx.clear_domain_revoked(DomainId(0));
        let s0 = match idx.register_futex(fk, d0, || true) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!("cleared domain 0 must park again"),
        };
        assert_eq!(idx.revoke_domain(DomainId(0)), 1);
        assert_eq!(s0.poll(), Some(WakeReason::Revoked));
        assert_eq!(idx.total_parked(), 0);
        assert_eq!(idx.stripe_total(), 0);
        assert!(!idx.has_pending_wakes());
    }

    #[test]
    fn pending_wakes_is_balanced_across_all_wake_paths() {
        let idx = WaitIndex::default();
        assert!(!idx.has_pending_wakes());
        let fk = WaitKey::Futex {
            space: MemSpaceId(1),
            offset: 128,
        };
        let spec = |ctx| WaiterSpec {
            domain: DomainId(0),
            ctx: ContextId(ctx),
            kind: ContextKind::Root,
            interruptible: true,
        };

        let _ = idx.register_futex(fk, spec(1), || true);
        assert_eq!(idx.notify(fk, 1, WakeReason::Ready), 1);
        assert!(!idx.has_pending_wakes());

        let _ = idx.register_futex(fk, spec(2), || true);
        assert!(idx.cancel(fk, ContextId(2), WakeReason::Timeout));
        assert!(!idx.has_pending_wakes());

        let _ = idx.register_futex(fk, spec(3), || true);
        assert_eq!(idx.wake_domain(DomainId(0), WakeReason::Freeze, false), 1);
        assert!(!idx.has_pending_wakes());

        let _ = idx.register_futex(fk, spec(4), || true);
        assert_eq!(
            idx.wake_context(DomainId(0), ContextId(4), WakeReason::Revoked),
            1
        );
        assert!(!idx.has_pending_wakes());

        let _ = idx.register_futex(fk, spec(5), || true);
        assert_eq!(idx.set_domain_paused(DomainId(0), true), 1);
        assert!(!idx.has_pending_wakes());
        assert_eq!(idx.set_domain_paused(DomainId(0), false), 0);

        let _ = idx.register_futex(fk, spec(6), || true);
        assert_eq!(idx.revoke_domain(DomainId(0)), 1);
        assert!(!idx.has_pending_wakes());
    }

    /// Deterministically pin the window between `WaitIndex` removing a waiter from `st.queues` and
    /// `WaitSlot::wake` decrementing the untimed-blocked carrier count: `has_pending_wakes()` must
    /// stay `true` throughout that window so parallel deadlock detection cannot false-positive.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn pending_wakes_stays_true_until_slot_wake_completes() {
        let idx = std::sync::Arc::new(WaitIndex::default());
        let fk = WaitKey::Futex {
            space: MemSpaceId(1),
            offset: 256,
        };
        let spec = WaiterSpec {
            domain: DomainId(0),
            ctx: ContextId(1),
            kind: ContextKind::Root,
            interruptible: false,
        };
        let slot = match idx.register_futex(fk, spec, || true) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!("waiter must park"),
        };

        // Hold `slot.state` so `wake_domain` dequeues the waiter, drops `idx.state`, and blocks
        // right before `slot.wake(WakeReason::Freeze)` can complete.
        let slot_guard = lock_unpoisoned(&slot.state);
        let idx2 = std::sync::Arc::clone(&idx);
        let waker =
            std::thread::spawn(move || idx2.wake_domain(DomainId(0), WakeReason::Freeze, false));

        while idx.total_parked() > 0 {
            std::thread::yield_now();
        }
        assert!(
            idx.has_pending_wakes(),
            "dequeued waiter not yet delivered to slot.wake must report pending_wakes > 0"
        );

        drop(slot_guard);
        assert_eq!(waker.join().unwrap(), 1);
        assert!(!idx.has_pending_wakes());
        assert_eq!(slot.poll(), Some(WakeReason::Freeze));
    }

    #[test]
    fn notify_and_register_futex_wakes_peer_parks_caller_and_reports_handoff_hint() {
        let idx = WaitIndex::default();
        let bell_a = WaitKey::Futex {
            space: MemSpaceId(9),
            offset: 0,
        };
        let bell_b = WaitKey::Futex {
            space: MemSpaceId(9),
            offset: 64,
        };
        let spec_a = WaiterSpec {
            domain: DomainId(1),
            ctx: ContextId(10),
            kind: ContextKind::Root,
            interruptible: true,
        };
        let spec_b = WaiterSpec {
            domain: DomainId(2),
            ctx: ContextId(20),
            kind: ContextKind::Root,
            interruptible: true,
        };

        // Peer B parks waiting on bell_b.
        let slot_b = match idx.register_futex(bell_b, spec_b, || true) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!("peer B must park"),
        };

        // Peer A fuses notify(bell_b, 1) + wait(bell_a) under one lock.
        let out = idx.notify_and_register_futex_checked(
            bell_b,
            1,
            WakeReason::Ready,
            bell_a,
            spec_a,
            || true,
            || false,
        );
        assert_eq!(out.woken, 1);
        assert_eq!(out.handoff_hint, Some((DomainId(2), ContextId(20))));
        assert_eq!(slot_b.poll(), Some(WakeReason::Ready));
        assert!(!idx.has_pending_wakes());
        let slot_a = match out.park {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!("peer A must park"),
        };

        // Peer B replies with notify(bell_a, 1) + wait(bell_b) when bell_b already moved (check_eq=false).
        let out2 = idx.notify_and_register_futex_checked(
            bell_a,
            1,
            WakeReason::Ready,
            bell_b,
            spec_b,
            || false,
            || false,
        );
        assert_eq!(out2.woken, 1);
        assert_eq!(out2.handoff_hint, Some((DomainId(1), ContextId(10))));
        assert!(matches!(out2.park, RegisteredPark::Immediate(1)));
        assert_eq!(slot_a.poll(), Some(WakeReason::Ready));
        assert_eq!(idx.total_parked(), 0);
        assert!(!idx.has_pending_wakes());
    }

    #[test]
    fn notify_and_register_same_key_and_revoked_or_paused_domains() {
        let idx = WaitIndex::default();
        let key = WaitKey::Futex {
            space: MemSpaceId(9),
            offset: 128,
        };
        let spec_a = WaiterSpec {
            domain: DomainId(1),
            ctx: ContextId(1),
            kind: ContextKind::Root,
            interruptible: true,
        };
        let spec_b = WaiterSpec {
            domain: DomainId(2),
            ctx: ContextId(2),
            kind: ContextKind::Root,
            interruptible: true,
        };

        // Pre-existing waiter A on `key`; B does notify(key, 1) + wait(key) — wakes A, never self.
        let slot_a = match idx.register_futex(key, spec_a, || true) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!(),
        };
        let out = idx.notify_and_register_futex_checked(
            key,
            1,
            WakeReason::Ready,
            key,
            spec_b,
            || true,
            || false,
        );
        assert_eq!(out.woken, 1);
        assert_eq!(slot_a.poll(), Some(WakeReason::Ready));
        let slot_b = match out.park {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!(),
        };
        assert_eq!(slot_b.poll(), None, "caller must not wake itself");

        // Revoked caller still wakes peer? No — even if revoked, caller receives Revoked cleanly
        // and total_parked stays consistent.
        let _ = idx.revoke_domain(DomainId(1));
        let out_rev = idx.notify_and_register_futex_checked(
            key,
            u32::MAX,
            WakeReason::Ready,
            key,
            spec_a,
            || true,
            || false,
        );
        assert_eq!(out_rev.woken, 1);
        assert_eq!(out_rev.handoff_hint, Some((DomainId(2), ContextId(2))));
        assert!(matches!(out_rev.park, RegisteredPark::Revoked));
        assert_eq!(slot_b.poll(), Some(WakeReason::Ready));
        assert_eq!(idx.total_parked(), 0);
        assert!(!idx.has_pending_wakes());
    }
}
