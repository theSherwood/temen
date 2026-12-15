//! Synchronization primitives abstracted cleanly over `std::sync` and `loom::sync` (`--cfg loom`).
//!
//! Keeping this shim in one place lets the entire `temen-kernel` crate be exhaustively
//! model-checked under `RUSTFLAGS="--cfg loom"` without scattering `#[cfg(loom)]` across the
//! state machine.

#[cfg(loom)]
pub use loom::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, Ordering};
#[cfg(loom)]
pub use loom::sync::{Arc, Condvar, Mutex, MutexGuard};

#[cfg(all(shuttle, not(loom)))]
pub use shuttle::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, Ordering};
#[cfg(all(shuttle, not(loom)))]
pub use shuttle::sync::{Arc, Condvar, Mutex, MutexGuard};

#[cfg(not(any(loom, shuttle)))]
pub use std::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, Ordering};
#[cfg(not(any(loom, shuttle)))]
pub use std::sync::{Arc, Condvar, Mutex, MutexGuard};

/// Lock a mutex, recovering its inner data if a previous holder panicked (no poison cascade).
#[inline]
pub fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Wait on a condvar, recovering from poison.
#[inline]
pub fn wait_unpoisoned<'a, T>(cv: &Condvar, g: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    match cv.wait(g) {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Wait on a condvar with a timeout (real builds only; loom/shuttle do not model wall clocks).
#[cfg(not(any(loom, shuttle)))]
#[inline]
pub fn wait_timeout_unpoisoned<'a, T>(
    cv: &Condvar,
    g: MutexGuard<'a, T>,
    dur: std::time::Duration,
) -> (MutexGuard<'a, T>, bool) {
    match cv.wait_timeout(g, dur) {
        Ok((g, res)) => (g, res.timed_out()),
        Err(poisoned) => {
            let (g, res) = poisoned.into_inner();
            (g, res.timed_out())
        }
    }
}

/// Globally unique ID source for [`EpochLock`] instances (`0` is reserved as an empty-cache
/// sentinel so a freshly initialized cache slot never collides with a live lock).
#[cfg(not(any(loom, shuttle)))]
static NEXT_EPOCH_LOCK_ID: AtomicU64 = AtomicU64::new(1);

/// Mutex-protected state paired with a globally unique `id` and a monotonic even/odd `epoch`
/// counter so lock-free reader caches can validate entries with a single `Acquire` load (`#2954`).
///
/// Protocol:
/// - `epoch` starts at `0` (even = quiescent).
/// - [`EpochLock::lock_mut`] acquires the mutex and immediately advances `epoch` from even to odd
///   (`Release`), causing any concurrent fast-path reader to miss and synchronize on
///   [`EpochLock::lock_read`]. When [`EpochMutGuard`] drops, it advances `epoch` from odd to the
///   next even number (`Release`) **before** releasing the underlying mutex.
/// - [`EpochLock::lock_read`] returns a read-only [`EpochReadGuard`] (implements `Deref` only,
///   never `DerefMut`) whose [`EpochReadGuard::epoch`] returns the exact even epoch observed while
///   holding the mutex.
/// - Fast-path readers cache `(lock.id(), guard.epoch(), copy_payload)` and validate with
///   `cached.id == lock.id() && cached.epoch == lock.epoch()`. Because `cached.epoch` is always
///   even, an in-flight writer (odd epoch) and any post-mutation state (higher even epoch) both
///   miss automatically without an extra branch.
/// - Keying on monotonic `id` rather than `DomainId` prevents stale hits when sequential runtimes
///   reuse `DomainId(0)` on the same OS thread.
pub struct EpochLock<T> {
    id: u64,
    epoch: AtomicU64,
    inner: Mutex<T>,
}

impl<T> EpochLock<T> {
    /// Create a new [`EpochLock`] with a fresh globally unique non-zero ID.
    #[cfg(not(any(loom, shuttle)))]
    pub fn new(value: T) -> Self {
        let id = NEXT_EPOCH_LOCK_ID.fetch_add(1, Ordering::Relaxed);
        Self::new_with_id(id, value)
    }

    /// Create a new [`EpochLock`] with an explicit non-zero `id` (used under `--cfg loom` and in
    /// unit tests).
    pub fn new_with_id(id: u64, value: T) -> Self {
        debug_assert!(
            id != 0,
            "EpochLock id 0 is reserved as empty-cache sentinel"
        );
        Self {
            id,
            epoch: AtomicU64::new(0),
            inner: Mutex::new(value),
        }
    }

    /// Globally unique non-zero identity of this lock instance.
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Current mutation epoch (`Acquire`). Even when quiescent, odd while a writer holds
    /// [`EpochMutGuard`].
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Acquire shared read-only access without bumping the epoch.
    #[inline]
    pub fn lock_read(&self) -> EpochReadGuard<'_, T> {
        let guard = lock_unpoisoned(&self.inner);
        let epoch = self.epoch.load(Ordering::Acquire);
        debug_assert!(
            epoch & 1 == 0,
            "EpochLock epoch must be even under lock_read"
        );
        EpochReadGuard { guard, epoch }
    }

    /// Acquire exclusive mutable access. Advances `epoch` to odd immediately after locking and to
    /// the next even value inside [`Drop`] before unlocking, so no mutation can omit invalidation.
    #[inline]
    pub fn lock_mut(&self) -> EpochMutGuard<'_, T> {
        let guard = lock_unpoisoned(&self.inner);
        let prev = self.epoch.fetch_add(1, Ordering::Release);
        debug_assert!(
            prev & 1 == 0,
            "EpochLock epoch must be even on lock_mut entry"
        );
        EpochMutGuard {
            guard,
            epoch: &self.epoch,
        }
    }
}

/// Read-only guard returned by [`EpochLock::lock_read`]. Implements [`core::ops::Deref`] only.
pub struct EpochReadGuard<'a, T> {
    guard: MutexGuard<'a, T>,
    epoch: u64,
}

impl<T> EpochReadGuard<'_, T> {
    /// Exact even epoch observed under the lock, safe to stamp onto cached read entries.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

impl<T> core::ops::Deref for EpochReadGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.guard
    }
}

/// Exclusive mutable guard returned by [`EpochLock::lock_mut`]. Automatically advances `epoch`
/// back to even before releasing the inner mutex on drop.
pub struct EpochMutGuard<'a, T> {
    guard: MutexGuard<'a, T>,
    epoch: &'a AtomicU64,
}

impl<T> core::ops::Deref for EpochMutGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<T> core::ops::DerefMut for EpochMutGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

impl<T> Drop for EpochMutGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        // `Drop::drop` always executes before field destructors (`self.guard`), so the even
        // post-mutation epoch is published with Release ordering before the mutex unlocks.
        let prev = self.epoch.fetch_add(1, Ordering::Release);
        debug_assert!(
            prev & 1 == 1,
            "EpochLock epoch must be odd on lock_mut exit"
        );
    }
}
