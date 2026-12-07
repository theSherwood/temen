//! #2127 — `SharedBacking::atomic` on the OS-mapped region backing (`new_shared_region`), the one
//! the interpreter's atomics reach a JIT-shared region through: real hardware atomics, so two
//! threads' fetch-adds lose nothing and a 64-bit load never sees half of a store.

use std::sync::Arc;
use temen_kernel::SharedBacking;

const N: u64 = 100_000;

#[test]
fn concurrent_fetch_adds_lose_nothing() {
    let r = temen_run::new_runtime_shared_region(4096).expect("a region");
    let add = |r: Arc<dyn SharedBacking>| {
        std::thread::spawn(move || {
            for _ in 0..N {
                r.atomic_rmw(8, 8, 0, 1);
            }
        })
    };
    let (a, b) = (add(r.clone()), add(r.clone()));
    a.join().expect("thread a");
    b.join().expect("thread b");
    assert_eq!(r.atomic_load(8, 8), 2 * N);
}

#[test]
fn a_load_never_sees_half_of_a_store() {
    let r = temen_run::new_runtime_shared_region(4096).expect("a region");
    let w = {
        let r = r.clone();
        std::thread::spawn(move || {
            for i in 0..N {
                let v = if i % 2 == 0 { u64::MAX } else { 0 };
                r.atomic_store(0, 8, v);
            }
        })
    };
    let torn = (0..N)
        .filter(|_| !matches!(r.atomic_load(0, 8), 0 | u64::MAX))
        .count();
    w.join().expect("writer");
    assert_eq!(torn, 0);
}

#[test]
fn narrow_widths_and_refusals() {
    let r = temen_run::new_runtime_shared_region(4096).expect("a region");
    // A 4-byte store keeps to its 4 bytes, and its old value comes back zero-extended.
    r.atomic_store(16, 8, u64::MAX);
    assert_eq!(r.atomic_rmw(16, 4, 5, 7), 0xffff_ffff);
    assert_eq!(r.atomic_load(16, 8), 0xffff_ffff_0000_0007);
    // Out of range, misaligned, or an odd width: 0, and nothing stored.
    assert_eq!(r.atomic_rmw(4096, 4, 5, 1), 0);
    assert_eq!(r.atomic_rmw(17, 4, 5, 1), 0);
    assert_eq!(r.atomic_rmw(16, 3, 5, 1), 0);
    assert_eq!(r.atomic_load(16, 8), 0xffff_ffff_0000_0007);
}
