//! Steady-state heap-allocation pins and micro-benchmarks for `temen-kernel` hot paths (#3315).
//!
//! Uses a counting `#[global_allocator]` wrapping [`std::alloc::System`] serialized by a test
//! mutex so parallel test threads cannot perturb allocation counts.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use temen_kernel::wait::RegisteredPark;
use temen_kernel::{
    BudgetId, BudgetTree, ContextId, ContextKind, DomainId, Limits, MemSpaceId, ServeQueue,
    WaitIndex, WaitKey, WaitableId, WaiterSpec, WakeReason,
};

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TEST_SERIAL: Mutex<()> = Mutex::new(());

// SAFETY: Delegates directly to `std::alloc::System` while incrementing an atomic counter.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarded verbatim to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded verbatim to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarded verbatim to `System::alloc_zeroed`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarded verbatim to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    let before = ALLOC_COUNT.load(Ordering::SeqCst);
    let out = f();
    let after = ALLOC_COUNT.load(Ordering::SeqCst);
    (after.saturating_sub(before), out)
}

fn spec(domain: u32, ctx: u32) -> WaiterSpec {
    WaiterSpec {
        domain: DomainId(domain),
        ctx: ContextId(ctx),
        kind: ContextKind::Thread,
        interruptible: true,
    }
}

#[test]
fn wait_index_steady_state_notify_cancel_and_sweeps_are_zero_alloc() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let idx = WaitIndex::default();
    let key = WaitKey::Futex {
        space: MemSpaceId(1),
        offset: 64,
    };

    // Warm up the HashMap table once so bucket capacity exists.
    let _ = idx.register_futex(key, spec(0, 1), || true);
    assert_eq!(idx.notify(key, 1, WakeReason::Ready), 1);

    // 1. Quiet futex notify fast path: 0 allocs.
    let (allocs, woke) = count_allocs(|| idx.notify(key, 1, WakeReason::Ready));
    assert_eq!(woke, 0);
    assert_eq!(allocs, 0, "quiet futex notify must not allocate");

    // On macOS, Rust's `std::sync::Mutex` and `Condvar` lazily box their underlying pthread
    // primitives on first lock/notify inside a newly created `WaitSlot`, contributing up to 2
    // stdlib-internal allocations per woken fresh `WaitSlot`. Linux and Windows use inline
    // futex/SRW primitives and must allocate strictly 0.
    let slot_wake_os_budget = |woken: usize| -> usize {
        if cfg!(target_os = "macos") {
            2 * woken
        } else {
            0
        }
    };

    // 2. Single-waiter park + notify: park allocates only the WaitSlot Arc (1 alloc, no VecDeque);
    //    notify allocates 0 in WaitIndex itself!
    let (park_allocs, park_res) = count_allocs(|| idx.register_futex(key, spec(0, 10), || true));
    assert!(matches!(park_res, RegisteredPark::Parked { .. }));
    assert_eq!(
        park_allocs, 1,
        "single-waiter futex park should allocate only WaitSlot (no VecDeque)"
    );
    let (notify_allocs, woke) = count_allocs(|| idx.notify(key, 1, WakeReason::Ready));
    assert_eq!(woke, 1);
    assert!(
        notify_allocs <= slot_wake_os_budget(1),
        "single-waiter notify allocated {notify_allocs} (max {})",
        slot_wake_os_budget(1)
    );

    // 3. Multi-waiter notify (up to 8 inline waiters): 0 WaitIndex allocs on notify!
    for i in 0..8u32 {
        let _ = idx.register_futex(key, spec(0, 20 + i), || true);
    }
    let (notify8_allocs, woke8) = count_allocs(|| idx.notify_all(key, WakeReason::Ready));
    assert_eq!(woke8, 8);
    assert!(
        notify8_allocs <= slot_wake_os_budget(8),
        "waking 8 waiters allocated {notify8_allocs} (max {})",
        slot_wake_os_budget(8)
    );

    // 4. Cancel of a parked waiter: 0 WaitIndex allocs!
    let _ = idx.register_futex(key, spec(0, 30), || true);
    let (cancel_allocs, canceled) =
        count_allocs(|| idx.cancel(key, ContextId(30), WakeReason::Timeout));
    assert!(canceled);
    assert!(
        cancel_allocs <= slot_wake_os_budget(1),
        "cancel allocated {cancel_allocs} (max {})",
        slot_wake_os_budget(1)
    );

    // 5. Domain-scoped wake & context wake (up to 8 waiters): 0 WaitIndex allocs!
    for i in 0..4u32 {
        let k = WaitKey::Futex {
            space: MemSpaceId(1),
            offset: 128 + u64::from(i) * 8,
        };
        let _ = idx.register_futex(k, spec(7, 100 + i), || true);
    }
    let (wake_ctx_allocs, n) =
        count_allocs(|| idx.wake_context(DomainId(7), ContextId(100), WakeReason::Interrupted));
    assert_eq!(n, 1);
    assert!(
        wake_ctx_allocs <= slot_wake_os_budget(1),
        "wake_context allocated {wake_ctx_allocs} (max {})",
        slot_wake_os_budget(1)
    );

    let (wake_dom_allocs, n) =
        count_allocs(|| idx.wake_domain(DomainId(7), WakeReason::Interrupted, true));
    assert_eq!(n, 3);
    assert!(
        wake_dom_allocs <= slot_wake_os_budget(3),
        "wake_domain allocated {wake_dom_allocs} (max {})",
        slot_wake_os_budget(3)
    );
}

#[test]
fn budget_tree_and_serve_handoff_steady_state_are_zero_alloc() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let tree = BudgetTree::new(Limits {
        mem: 64 << 20,
        fuel: 1_000_000,
        tasks: 64,
        lanes: 8,
    });
    let child = tree
        .split(
            BudgetId::ROOT,
            Limits {
                mem: 16 << 20,
                fuel: 500_000,
                tasks: 16,
                lanes: 4,
            },
        )
        .expect("split");

    // Warm up OS-level lazy Condvar/Mutex initialization (e.g. macOS pthread_cond_t boxing).
    assert!(tree.acquire_lane(child));
    tree.release_lane(child);

    let (budget_allocs, ()) = count_allocs(|| {
        for _ in 0..100 {
            assert!(tree.charge_mem(child, 4096));
            tree.refund_mem(child, 4096);
            let drawn = tree.draw_fuel(child, 1000);
            assert_eq!(drawn, 1000);
            tree.refund_fuel(child, 500);
            assert!(tree.charge_tasks(child, 1));
            tree.refund_tasks(child, 1);
            assert!(tree.acquire_lane(child));
            tree.release_lane(child);
        }
    });
    assert_eq!(
        budget_allocs, 0,
        "BudgetTree steady-state ops must not allocate"
    );

    // ServeQueue direct-handoff claim/release/flush: 0 allocs after warm-up.
    let q = ServeQueue::new(WaitableId(42));
    let waits = WaitIndex::default();
    let mut server_tls = 0i64;
    let _wait_guard = q.enter_handoff_wait_guard(&mut server_tls);
    let tls0 = q.try_claim_handoff().expect("warm claim");
    let _ = q.release_handoff(&waits, 1, false, tls0);
    q.flush_handoff_wake(&waits);

    let (handoff_allocs, ()) = count_allocs(|| {
        for _ in 0..100 {
            let tls = q.try_claim_handoff().expect("claim handoff");
            let deferred = q.release_handoff(&waits, 1, false, tls);
            assert!(deferred);
            q.flush_handoff_wake(&waits);
        }
    });
    assert_eq!(
        handoff_allocs, 0,
        "ServeQueue handoff claim/release must not allocate"
    );
}

/// Reproducible micro-benchmark for `docs/measurements/kernel-hot-paths.md` (#3315).
/// Run with: `cargo test -p temen-kernel --release --test steady_state_allocs bench_kernel_hot_paths -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_kernel_hot_paths() {
    use std::time::Instant;
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let idx = WaitIndex::default();
    let key = WaitKey::Futex {
        space: MemSpaceId(1),
        offset: 64,
    };
    // Warm up table.
    let _ = idx.register_futex(key, spec(0, 1), || true);
    let _ = idx.notify(key, 1, WakeReason::Ready);

    const N: usize = 200_000;

    let (a_quiet, t_quiet) = count_allocs(|| {
        let t0 = Instant::now();
        for _ in 0..N {
            std::hint::black_box(idx.notify(key, 1, WakeReason::Ready));
        }
        t0.elapsed()
    });

    let (a_pair, t_pair) = count_allocs(|| {
        let t0 = Instant::now();
        for i in 0..N {
            let _ = std::hint::black_box(idx.register_futex(key, spec(0, i as u32), || true));
            std::hint::black_box(idx.notify(key, 1, WakeReason::Ready));
        }
        t0.elapsed()
    });

    let tree = BudgetTree::new(Limits {
        mem: 64 << 20,
        fuel: u64::MAX,
        tasks: 64,
        lanes: 8,
    });
    let child = tree
        .split(
            BudgetId::ROOT,
            Limits {
                mem: 16 << 20,
                fuel: u64::MAX,
                tasks: 16,
                lanes: 4,
            },
        )
        .unwrap();

    let (a_budget, t_budget) = count_allocs(|| {
        let t0 = Instant::now();
        for _ in 0..N {
            std::hint::black_box(tree.charge_mem(child, 4096));
            tree.refund_mem(child, 4096);
        }
        t0.elapsed()
    });

    let q = ServeQueue::new(WaitableId(42));
    let mut server_tls = 0i64;
    let _wait_guard = q.enter_handoff_wait_guard(&mut server_tls);
    let (a_handoff, t_handoff) = count_allocs(|| {
        let t0 = Instant::now();
        for _ in 0..N {
            if let Some(tls) = q.try_claim_handoff() {
                q.release_handoff(&idx, 1, false, tls);
            }
        }
        t0.elapsed()
    });

    println!(
        "quiet_notify: {:.1} ns/op ({} allocs / {N} ops)",
        t_quiet.as_nanos() as f64 / N as f64,
        a_quiet
    );
    println!(
        "park+notify_1: {:.1} ns/op ({} allocs / {N} ops)",
        t_pair.as_nanos() as f64 / N as f64,
        a_pair
    );
    println!(
        "budget_charge+refund: {:.1} ns/op ({} allocs / {N} ops)",
        t_budget.as_nanos() as f64 / N as f64,
        a_budget
    );
    println!(
        "serve_handoff_claim+release: {:.1} ns/op ({} allocs / {N} ops)",
        t_handoff.as_nanos() as f64 / N as f64,
        a_handoff
    );
}
