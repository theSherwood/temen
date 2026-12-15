//! Randomized multi-thread Shuttle concurrency schedules for `temen-kernel` (`#3382`).
//!
//! Complements `loom_tests.rs` (exhaustive 2–3 thread exploration) by driving 4–6 concurrent
//! threads through hundreds of randomized schedules on `WaitIndex`, `DomainControl`,
//! `ServeQueue`, and `EpochLock`.
//!
//! Run with:
//! `RUSTFLAGS="--cfg shuttle" cargo test -p temen-kernel --lib shuttle`

use shuttle::sync::atomic::{AtomicU64, Ordering};
use shuttle::sync::Arc;
use shuttle::thread;

use crate::budget::BudgetId;
use crate::domain::{Domain, DomainControl, NoopLifecycleHooks};
use crate::serve::{ServeQueue, SvcReply};
use crate::sync::EpochLock;
use crate::types::{
    ContextExit, ContextId, ContextKind, DomainId, MemSpaceId, Trap, WaitKey, WaitableId,
    WakeReason,
};
use crate::wait::{RegisteredPark, WaitIndex, WaiterSpec};

/// 5-thread Dekker futex stress: 3 waiters + 1 notifier + 1 concurrent canceller across 250
/// randomized schedules. Zero waiters may ever be lost or stranded, and `total_parked` /
/// `stripe_total` must return to 0 on every schedule.
#[test]
fn shuttle_wait_index_multi_waiter_no_lost_wake() {
    shuttle::check_random(
        || {
            let waits = Arc::new(WaitIndex::default());
            let word = Arc::new(AtomicU64::new(0));
            let key = WaitKey::Futex {
                space: MemSpaceId(1),
                offset: 64,
            };

            let mut handles = Vec::new();
            for i in 1..=3u32 {
                let w = Arc::clone(&waits);
                let wd = Arc::clone(&word);
                handles.push(thread::spawn(move || {
                    let spec = WaiterSpec {
                        domain: DomainId(0),
                        ctx: ContextId(i),
                        kind: ContextKind::Thread,
                        interruptible: true,
                    };
                    match w.register_futex(key, spec, || wd.load(Ordering::Relaxed) == 0) {
                        RegisteredPark::Immediate(_) => {}
                        RegisteredPark::Parked { slot, .. } => {
                            let r = slot.wait_blocking();
                            assert!(matches!(r, WakeReason::Ready | WakeReason::Timeout));
                        }
                        _ => unreachable!("unexpected register_futex outcome"),
                    }
                }));
            }

            let c_waits = Arc::clone(&waits);
            let canceller = thread::spawn(move || {
                let _ = c_waits.cancel(key, ContextId(2), WakeReason::Timeout);
            });

            let n_waits = Arc::clone(&waits);
            let n_word = Arc::clone(&word);
            let notifier = thread::spawn(move || {
                n_word.store(1, Ordering::Relaxed);
                n_waits.notify(key, u32::MAX, WakeReason::Ready)
            });

            for h in handles {
                h.join().unwrap();
            }
            canceller.join().unwrap();
            let _ = notifier.join().unwrap();
            assert_eq!(waits.total_parked(), 0);
            assert_eq!(waits.stripe_total(), 0);
        },
        250,
    );
}

/// 4-thread Invariant 6 stress: 3 waiters parking on distinct futex keys while a killer ends the
/// domain (`DomainControl::end`). Every waiter must observe either immediate revocation or
/// `WakeReason::Revoked` — never stranded across 250 schedules.
#[test]
fn shuttle_domain_end_wakes_all_concurrent_waiters() {
    shuttle::check_random(
        || {
            let waits = Arc::new(WaitIndex::default());
            let domain = Domain::new(
                DomainId(0),
                BudgetId::ROOT,
                std::sync::Arc::new(NoopLifecycleHooks),
            );
            let ctl = DomainControl::new(Arc::clone(&domain), Arc::clone(&waits));

            let mut waiters = Vec::new();
            for i in 1..=3u32 {
                let w = Arc::clone(&waits);
                let key = WaitKey::Futex {
                    space: MemSpaceId(1),
                    offset: u64::from(i) * 64,
                };
                waiters.push(thread::spawn(move || {
                    let spec = WaiterSpec {
                        domain: DomainId(0),
                        ctx: ContextId(i),
                        kind: ContextKind::Thread,
                        interruptible: false,
                    };
                    match w.register_futex(key, spec, || true) {
                        RegisteredPark::Revoked => {}
                        RegisteredPark::Parked { slot, .. } => {
                            assert_eq!(slot.wait_blocking(), WakeReason::Revoked);
                        }
                        _ => unreachable!("unexpected domain_end register outcome"),
                    }
                }));
            }

            let killer = thread::spawn(move || {
                ctl.end(ContextExit::Trapped(Trap::Unreachable));
            });

            for h in waiters {
                h.join().unwrap();
            }
            killer.join().unwrap();
            assert_eq!(waits.total_parked(), 0);
            assert_eq!(waits.stripe_total(), 0);
        },
        250,
    );
}

/// 5-thread `ServeQueue` multi-client stress: 3 concurrent clients enqueueing requests while 1
/// server drains and 1 closer shuts down the queue. Every client must observe either a real
/// reply (`SvcReply::Ok`) or clean revocation (`EBADF`) — zero stranded callers across 200
/// schedules.
#[test]
fn shuttle_serve_queue_multi_client_enqueue_and_close() {
    shuttle::check_random(
        || {
            let waits = Arc::new(WaitIndex::default());
            let queue = ServeQueue::new(WaitableId(77));
            let mut clients = Vec::new();
            for i in 1..=3u32 {
                let q = Arc::clone(&queue);
                let w = Arc::clone(&waits);
                clients.push(thread::spawn(move || {
                    let reply_w = WaitableId(100 + u64::from(i));
                    match q.enqueue(&w, 0, 0, vec![i64::from(i)], reply_w) {
                        Err(e) => assert_eq!(e, temen_ir::errno::EBADF),
                        Ok((_, reply_slot)) => {
                            let spec = WaiterSpec {
                                domain: DomainId(i),
                                ctx: ContextId(0),
                                kind: ContextKind::Root,
                                interruptible: true,
                            };
                            match w.register_object(WaitKey::Object(reply_w), spec, || {
                                reply_slot.is_pending()
                            }) {
                                RegisteredPark::Immediate(_) => {}
                                RegisteredPark::Parked { slot, .. } => {
                                    let r = slot.wait_blocking();
                                    assert!(matches!(r, WakeReason::Ready | WakeReason::Revoked));
                                }
                                _ => unreachable!("unexpected client reply park outcome"),
                            }
                            let rep = reply_slot.take().expect("reply must be present");
                            assert!(matches!(
                                rep,
                                SvcReply::Ok(_) | SvcReply::Err(temen_ir::errno::EBADF)
                            ));
                        }
                    }
                }));
            }

            let s_q = Arc::clone(&queue);
            let s_w = Arc::clone(&waits);
            let server = thread::spawn(move || {
                for _ in 0..3 {
                    match s_q.try_pop() {
                        Ok(Some(req)) => {
                            s_q.complete(&s_w, &req, SvcReply::Ok(vec![42]));
                        }
                        Ok(None) => {
                            let spec = WaiterSpec {
                                domain: DomainId(0),
                                ctx: ContextId(0),
                                kind: ContextKind::Root,
                                interruptible: false,
                            };
                            match s_w.register_object(
                                WaitKey::Object(s_q.inbox_waitable()),
                                spec,
                                || s_q.should_wait_inbox(),
                            ) {
                                RegisteredPark::Immediate(_) => {
                                    if let Ok(Some(req)) = s_q.try_pop() {
                                        s_q.complete(&s_w, &req, SvcReply::Ok(vec![42]));
                                    } else {
                                        break;
                                    }
                                }
                                RegisteredPark::Parked { slot, .. } => {
                                    let r = slot.wait_blocking();
                                    if r == WakeReason::Revoked {
                                        break;
                                    }
                                    if let Ok(Some(req)) = s_q.try_pop() {
                                        s_q.complete(&s_w, &req, SvcReply::Ok(vec![42]));
                                    } else {
                                        break;
                                    }
                                }
                                _ => break,
                            }
                        }
                        Err(_) => break,
                    }
                }
            });

            let c_q = Arc::clone(&queue);
            let c_w = Arc::clone(&waits);
            let closer = thread::spawn(move || {
                c_q.close(&c_w);
            });

            for c in clients {
                c.join().unwrap();
            }
            closer.join().unwrap();
            server.join().unwrap();
            assert_eq!(waits.total_parked(), 0);
        },
        200,
    );
}

/// 4-thread `EpochLock` consistency stress: 2 writers mutating a counter + 2 readers caching
/// `(epoch, val)` and verifying that a matching even epoch never observes a stale value.
#[test]
fn shuttle_epoch_lock_concurrent_readers_and_writers() {
    shuttle::check_random(
        || {
            let lock = Arc::new(EpochLock::new_with_id(1, 0u64));
            let mut handles = Vec::new();

            for delta in [1u64, 10u64] {
                let l = Arc::clone(&lock);
                handles.push(thread::spawn(move || {
                    for _ in 0..2 {
                        let mut g = l.lock_mut();
                        *g += delta;
                    }
                }));
            }

            for _ in 0..2 {
                let l = Arc::clone(&lock);
                handles.push(thread::spawn(move || {
                    let (ep1, v1) = {
                        let g = l.lock_read();
                        (g.epoch(), *g)
                    };
                    assert_eq!(ep1 & 1, 0, "lock_read must return even epoch");
                    if l.epoch() == ep1 {
                        let g2 = l.lock_read();
                        if g2.epoch() == ep1 {
                            assert_eq!(*g2, v1);
                        }
                    }
                }));
            }

            for h in handles {
                h.join().unwrap();
            }
            let final_g = lock.lock_read();
            assert_eq!(*final_g, 22);
            assert_eq!(final_g.epoch(), 8);
        },
        250,
    );
}
