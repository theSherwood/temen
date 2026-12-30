//! Exhaustive Loom concurrency models for `temen-kernel` (red-team refinement #5).
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p temen-kernel --lib loom`

use loom::sync::atomic::{AtomicU64, Ordering};
use loom::sync::Arc;
use loom::thread;

use crate::budget::BudgetId;
use crate::domain::{Domain, DomainControl, FiberResumeClaim, NoopLifecycleHooks};
use crate::types::{
    CarrierId, ContextExit, ContextId, ContextKind, DomainId, MemSpaceId, Trap, WaitKey, WakeReason,
};
use crate::wait::{RegisteredPark, WaitIndex, WaiterSpec};

/// Model 1: Dekker futex protocol — a waiter checking `word == 0` vs. a notifier storing `1` and
/// calling `WaitIndex::notify`. Under every possible memory interleaving, either the waiter sees
/// `word != 0` immediately OR it parks and is guaranteed to be woken by the notifier (zero lost
/// wakes).
#[test]
fn loom_wait_index_dekker_no_lost_wake() {
    loom::model(|| {
        let waits = Arc::new(WaitIndex::default());
        let word = Arc::new(AtomicU64::new(0));
        let key = WaitKey::Futex {
            space: MemSpaceId(1),
            offset: 64,
        };

        let w_waits = Arc::clone(&waits);
        let w_word = Arc::clone(&word);
        let waiter = thread::spawn(move || {
            let spec = WaiterSpec {
                domain: DomainId(0),
                ctx: ContextId(1),
                kind: ContextKind::Thread,
                interruptible: true,
            };
            match w_waits.register_futex(key, spec, || w_word.load(Ordering::Relaxed) == 0) {
                RegisteredPark::Immediate(1) => true,
                RegisteredPark::Parked { slot, .. } => {
                    assert_eq!(slot.wait_blocking(), WakeReason::Ready);
                    true
                }
                _ => unreachable!(),
            }
        });

        let n_waits = Arc::clone(&waits);
        let n_word = Arc::clone(&word);
        let notifier = thread::spawn(move || {
            n_word.store(1, Ordering::Relaxed);
            n_waits.notify(key, 1, WakeReason::Ready)
        });

        assert!(waiter.join().unwrap());
        let _ = notifier.join().unwrap();
        assert_eq!(waits.total_parked(), 0);
        assert_eq!(waits.stripe_total(), 0);
    });
}

/// Model 2: `DomainControl::end` racing a thread registering a futex wait. Checking
/// `domain.poll_flags().is_empty()` inside `register_futex`'s Dekker-fenced predicate guarantees
/// that either the waiter observes `ENDED` immediately or `end()`'s `wake_domain` wakes it with
/// `WakeReason::Revoked` — no waiter is ever stranded past domain death (Invariant 6).
#[test]
fn loom_domain_end_never_strands_parking_waiter() {
    loom::model(|| {
        let waits = Arc::new(WaitIndex::default());
        let domain = Domain::new(
            DomainId(0),
            BudgetId::ROOT,
            std::sync::Arc::new(NoopLifecycleHooks),
        );
        let ctl = DomainControl::new(Arc::clone(&domain), Arc::clone(&waits));
        let key = WaitKey::Futex {
            space: MemSpaceId(1),
            offset: 128,
        };

        let w_waits = Arc::clone(&waits);
        let w_domain = Arc::clone(&domain);
        let waiter = thread::spawn(move || {
            let spec = WaiterSpec {
                domain: DomainId(0),
                ctx: ContextId(1),
                kind: ContextKind::Thread,
                interruptible: false,
            };
            match w_waits.register_futex(key, spec, || w_domain.poll_flags().is_empty()) {
                RegisteredPark::Immediate(_) | RegisteredPark::Revoked => {
                    // Observed ENDED / Revoked before parking — valid!
                }
                RegisteredPark::Parked { slot, .. } => {
                    assert_eq!(slot.wait_blocking(), WakeReason::Revoked);
                }
                RegisteredPark::Interrupted | RegisteredPark::Paused => unreachable!(),
            }
        });

        let killer = thread::spawn(move || {
            ctl.end(ContextExit::Trapped(Trap::Unreachable));
        });

        waiter.join().unwrap();
        killer.join().unwrap();
        assert_eq!(waits.total_parked(), 0);
    });
}

/// Model 2b (`#3225`): `DomainControl::end` racing a thread registering a futex wait whose guest
/// word never changes (`check_eq = || true`, the exact macOS CI hang in
/// `sibling_thread_trap_terminates_parked_root_invariant_6`). `WaitIndex::revoke_domain`
/// guarantees the waiter either sees `RegisteredPark::Revoked` immediately or is woken with
/// `WakeReason::Revoked` — never stranded even when the caller predicate does not inspect
/// `poll_flags()`.
#[test]
fn loom_domain_end_never_strands_waiter_when_word_unchanged_3225() {
    loom::model(|| {
        let waits = Arc::new(WaitIndex::default());
        let domain = Domain::new(
            DomainId(0),
            BudgetId::ROOT,
            std::sync::Arc::new(NoopLifecycleHooks),
        );
        let ctl = DomainControl::new(Arc::clone(&domain), Arc::clone(&waits));
        let key = WaitKey::Futex {
            space: MemSpaceId(1),
            offset: 192,
        };

        let w_waits = Arc::clone(&waits);
        let waiter = thread::spawn(move || {
            let spec = WaiterSpec {
                domain: DomainId(0),
                ctx: ContextId(1),
                kind: ContextKind::Root,
                interruptible: true,
            };
            match w_waits.register_futex(key, spec, || true) {
                RegisteredPark::Revoked => {}
                RegisteredPark::Parked { slot, .. } => {
                    assert_eq!(slot.wait_blocking(), WakeReason::Revoked);
                }
                RegisteredPark::Immediate(_)
                | RegisteredPark::Interrupted
                | RegisteredPark::Paused => unreachable!(),
            }
        });

        let killer = thread::spawn(move || {
            ctl.end(ContextExit::Trapped(Trap::Unreachable));
        });

        waiter.join().unwrap();
        killer.join().unwrap();
        assert_eq!(waits.total_parked(), 0);
        assert_eq!(waits.stripe_total(), 0);
    });
}

/// Model 3: `GuestFiber` `FIBER_PARKED` cross-Carrier migration — Carrier 0 parks a fiber,
/// a notifier wakes it, and Carrier 1 races with Carrier 0 to claim it. At most ONE Carrier claims
/// the fiber, and once woken exactly one succeeds.
#[test]
fn loom_guest_fiber_exclusive_claim_on_migration() {
    loom::model(|| {
        let domain = Domain::new(
            DomainId(0),
            BudgetId::ROOT,
            std::sync::Arc::new(NoopLifecycleHooks),
        );
        let (ctx, handle) = domain.create_fiber();
        let key = WaitKey::Futex {
            space: MemSpaceId(1),
            offset: 256,
        };
        assert_eq!(
            domain.claim_fiber_resume(handle, CarrierId(0)),
            FiberResumeClaim::Claimed { ctx, wake: None }
        );
        assert!(domain.mark_fiber_parked(handle, key));
        assert!(domain.wake_fiber_by_ctx(ctx, WakeReason::Ready));

        let d0 = Arc::clone(&domain);
        let t0 = thread::spawn(move || d0.claim_fiber_resume(handle, CarrierId(0)));
        let d1 = Arc::clone(&domain);
        let t1 = thread::spawn(move || d1.claim_fiber_resume(handle, CarrierId(1)));

        let r0 = t0.join().unwrap();
        let r1 = t1.join().unwrap();
        let claimed = usize::from(matches!(r0, FiberResumeClaim::Claimed { .. }))
            + usize::from(matches!(r1, FiberResumeClaim::Claimed { .. }));
        let faulted = usize::from(matches!(r0, FiberResumeClaim::Fault))
            + usize::from(matches!(r1, FiberResumeClaim::Fault));
        assert_eq!(claimed, 1, "exactly one Carrier must claim the woken fiber");
        assert_eq!(faulted, 1, "the losing Carrier must observe FiberFault");
    });
}

/// Model 4: Decision 21 `multi_carrier` fast-path latch — Carrier 0 writes shared state before
/// promoting `multi_carrier` (`Release`), and Carrier 1 reads `is_multi_carrier()` (`Acquire`).
/// Whenever Carrier 1 observes `true`, it must see Carrier 0's prior write.
#[test]
fn loom_multi_carrier_latch_happens_before() {
    loom::model(|| {
        let domain = Domain::new(
            DomainId(0),
            BudgetId::ROOT,
            std::sync::Arc::new(NoopLifecycleHooks),
        );
        let payload = Arc::new(AtomicU64::new(0));

        let d0 = Arc::clone(&domain);
        let p0 = Arc::clone(&payload);
        let t0 = thread::spawn(move || {
            p0.store(42, Ordering::Relaxed);
            d0.promote_multi_carrier();
        });

        let d1 = Arc::clone(&domain);
        let p1 = Arc::clone(&payload);
        let t1 = thread::spawn(move || {
            if d1.is_multi_carrier() {
                assert_eq!(p1.load(Ordering::Relaxed), 42);
            }
        });

        t0.join().unwrap();
        t1.join().unwrap();
    });
}

/// Model 5a: `ServeQueue` inbox wait vs. concurrent `enqueue` — proves zero lock-order cycles
/// and zero lost wakeups between `WaitIndex::register_object(should_wait_inbox)` and
/// `ServeQueue::enqueue`.
#[test]
fn loom_serve_queue_enqueue_vs_wait_no_lost_wake() {
    loom::model(|| {
        let waits = Arc::new(WaitIndex::default());
        let q = crate::serve::ServeQueue::new(crate::types::WaitableId(77));

        let s_waits = Arc::clone(&waits);
        let s_q = Arc::clone(&q);
        let server = thread::spawn(move || {
            let spec = WaiterSpec {
                domain: DomainId(0),
                ctx: ContextId(0),
                kind: ContextKind::Root,
                interruptible: true,
            };
            match s_waits.register_object(WaitKey::Object(s_q.inbox_waitable()), spec, || {
                s_q.should_wait_inbox()
            }) {
                RegisteredPark::Immediate(_) => {}
                RegisteredPark::Parked { slot, .. } => {
                    assert_eq!(slot.wait_blocking(), WakeReason::Ready);
                }
                RegisteredPark::Interrupted | RegisteredPark::Paused | RegisteredPark::Revoked => {
                    unreachable!()
                }
            }
            let req = s_q.try_pop().unwrap().expect("request must be visible");
            s_q.complete(&s_waits, &req, crate::serve::SvcReply::Ok(vec![99]));
        });

        let c_waits = Arc::clone(&waits);
        let c_q = Arc::clone(&q);
        let client = thread::spawn(move || {
            let reply_w = crate::types::WaitableId(88);
            let (_, reply_slot) = c_q
                .enqueue(&c_waits, 0, 0, vec![1], reply_w)
                .expect("queue open");
            let spec = WaiterSpec {
                domain: DomainId(1),
                ctx: ContextId(0),
                kind: ContextKind::Root,
                interruptible: true,
            };
            match c_waits
                .register_object(WaitKey::Object(reply_w), spec, || reply_slot.is_pending())
            {
                RegisteredPark::Immediate(_) => {}
                RegisteredPark::Parked { slot, .. } => {
                    assert_eq!(slot.wait_blocking(), WakeReason::Ready);
                }
                RegisteredPark::Interrupted | RegisteredPark::Paused | RegisteredPark::Revoked => {
                    unreachable!()
                }
            }
            assert_eq!(
                reply_slot.take(),
                Some(crate::serve::SvcReply::Ok(vec![99]))
            );
        });

        server.join().unwrap();
        client.join().unwrap();
        assert_eq!(waits.total_parked(), 0);
    });
}

/// Model 5b: `ServeQueue::close` racing a client enqueue + reply park — proves death-is-revocation
/// never strands a caller even if `close` fires between `enqueue` and `register_object`.
#[test]
fn loom_serve_queue_close_never_strands_caller() {
    loom::model(|| {
        let waits = Arc::new(WaitIndex::default());
        let q = crate::serve::ServeQueue::new(crate::types::WaitableId(77));

        let c_waits = Arc::clone(&waits);
        let c_q = Arc::clone(&q);
        let client = thread::spawn(move || {
            let reply_w = crate::types::WaitableId(88);
            match c_q.enqueue(&c_waits, 0, 0, vec![1], reply_w) {
                Err(e) => assert_eq!(e, temen_ir::errno::EBADF),
                Ok((_, reply_slot)) => {
                    let spec = WaiterSpec {
                        domain: DomainId(1),
                        ctx: ContextId(0),
                        kind: ContextKind::Root,
                        interruptible: true,
                    };
                    match c_waits
                        .register_object(WaitKey::Object(reply_w), spec, || reply_slot.is_pending())
                    {
                        RegisteredPark::Immediate(_) => {}
                        RegisteredPark::Parked { slot, .. } => {
                            assert_eq!(slot.wait_blocking(), WakeReason::Revoked);
                        }
                        RegisteredPark::Interrupted
                        | RegisteredPark::Paused
                        | RegisteredPark::Revoked => unreachable!(),
                    }
                    assert_eq!(
                        reply_slot.take(),
                        Some(crate::serve::SvcReply::Err(temen_ir::errno::EBADF))
                    );
                }
            }
        });

        let k_waits = Arc::clone(&waits);
        let k_q = Arc::clone(&q);
        let closer = thread::spawn(move || {
            k_q.close(&k_waits);
        });

        client.join().unwrap();
        closer.join().unwrap();
        assert_eq!(waits.total_parked(), 0);
    });
}

/// Model 5c: `ServeQueue::set_notifier` + futex-backed Post wait racing concurrent `enqueue`
/// (`#3270`) — proves zero lost wakeups and zero lock-order cycles when a server multiplexes
/// incoming calls onto a `Post` doorbell (`WaitKey::Futex`).
#[test]
fn loom_serve_queue_svc_notify_vs_enqueue_no_lost_wake() {
    use crate::types::MemSpaceId;
    use loom::sync::atomic::{AtomicU32, Ordering};

    struct MockPostNotifier {
        seq: Arc<AtomicU32>,
        space: MemSpaceId,
        offset: u64,
    }

    impl crate::serve::SvcNotifier for MockPostNotifier {
        fn notify(&self, waits: &WaitIndex) {
            self.seq.fetch_add(1, Ordering::SeqCst);
            waits.notify(
                WaitKey::Futex {
                    space: self.space,
                    offset: self.offset,
                },
                u32::MAX,
                WakeReason::Ready,
            );
        }
    }

    loom::model(|| {
        let waits = Arc::new(WaitIndex::default());
        let q = crate::serve::ServeQueue::new(crate::types::WaitableId(77));
        let seq = Arc::new(AtomicU32::new(0));
        let space = MemSpaceId(99);
        let offset = 8u64;

        let s_waits = Arc::clone(&waits);
        let s_q = Arc::clone(&q);
        let s_seq = Arc::clone(&seq);
        let server = thread::spawn(move || {
            let notifier: std::sync::Arc<dyn crate::serve::SvcNotifier> =
                std::sync::Arc::new(MockPostNotifier {
                    seq: Arc::clone(&s_seq),
                    space,
                    offset,
                });
            // Register doorbell, then loop: read seq, try_pop; if empty, wait on post seq futex.
            s_q.set_notifier(&s_waits, Some(notifier));
            let req = loop {
                let observed = s_seq.load(Ordering::SeqCst);
                if let Some(r) = s_q.try_pop().unwrap() {
                    break r;
                }
                let spec = WaiterSpec {
                    domain: DomainId(0),
                    ctx: ContextId(0),
                    kind: ContextKind::Root,
                    interruptible: true,
                };
                match s_waits.register_futex(WaitKey::Futex { space, offset }, spec, || {
                    s_seq.load(Ordering::SeqCst) == observed
                }) {
                    RegisteredPark::Immediate(_) => {}
                    RegisteredPark::Parked { slot, .. } => {
                        assert_eq!(slot.wait_blocking(), WakeReason::Ready);
                    }
                    RegisteredPark::Interrupted
                    | RegisteredPark::Paused
                    | RegisteredPark::Revoked => unreachable!(),
                }
            };
            assert_eq!(req.args, vec![7]);
        });

        let c_waits = Arc::clone(&waits);
        let c_q = Arc::clone(&q);
        let client = thread::spawn(move || {
            let reply_w = crate::types::WaitableId(88);
            let _ = c_q
                .enqueue(&c_waits, 0, 0, vec![7], reply_w)
                .expect("queue open");
        });

        server.join().unwrap();
        client.join().unwrap();
        assert!(seq.load(Ordering::SeqCst) >= 1);
        assert_eq!(waits.total_parked(), 0);
    });
}

/// Model 6 (`#3202`): `^C` race — `arm_upcall` + `interrupt_parks` racing `register_object_checked`
/// with `domain.is_interrupt_pending()` under `WaitIndex`'s lock. Under every interleaving, the
/// waiter either observes `RegisteredPark::Interrupted` immediately or is woken with
/// `WakeReason::Interrupted` (never stranded).
#[test]
fn loom_ctrl_c_interrupt_pending_never_strands_waiter() {
    loom::model(|| {
        let waits = Arc::new(WaitIndex::default());
        let domain = Domain::new(
            DomainId(0),
            BudgetId::ROOT,
            std::sync::Arc::new(NoopLifecycleHooks),
        );
        let ctl = DomainControl::new(Arc::clone(&domain), Arc::clone(&waits));
        let key = WaitKey::Object(crate::types::WaitableId(55));

        let w_waits = Arc::clone(&waits);
        let w_dom = Arc::clone(&domain);
        let waiter = thread::spawn(move || {
            let spec = WaiterSpec {
                domain: DomainId(0),
                ctx: ContextId(0),
                kind: ContextKind::Root,
                interruptible: true,
            };
            match w_waits.register_object_checked(
                key,
                spec,
                || true,
                || w_dom.is_interrupt_pending(),
            ) {
                RegisteredPark::Interrupted => {}
                RegisteredPark::Parked { slot, .. } => {
                    assert_eq!(slot.wait_blocking(), WakeReason::Interrupted);
                }
                _ => unreachable!(),
            }
        });

        let signaler = thread::spawn(move || {
            ctl.arm_upcall();
            ctl.interrupt_parks();
        });

        waiter.join().unwrap();
        signaler.join().unwrap();
        assert_eq!(waits.total_parked(), 0);
    });
}

/// Model 7 (`#3202` / `#1171`): real wakeable pause gate — Thread A races parking on an object
/// while Thread B executes `set_paused(true)` followed by `set_paused(false)` + `notify(Ready)`.
/// Under every interleaving, Thread A enters/exits `wait_while_paused()` cleanly and never strands.
#[test]
fn loom_pause_gate_and_unpause_never_deadlocks() {
    loom::model(|| {
        let waits = Arc::new(WaitIndex::default());
        let domain = Domain::new(
            DomainId(0),
            BudgetId::ROOT,
            std::sync::Arc::new(NoopLifecycleHooks),
        );
        let ctl = DomainControl::new(Arc::clone(&domain), Arc::clone(&waits));
        let ready = Arc::new(AtomicU64::new(0));
        let key = WaitKey::Object(crate::types::WaitableId(66));

        let w_waits = Arc::clone(&waits);
        let w_dom = Arc::clone(&domain);
        let w_ready = Arc::clone(&ready);
        let waiter = thread::spawn(move || {
            let spec = WaiterSpec {
                domain: DomainId(0),
                ctx: ContextId(0),
                kind: ContextKind::Root,
                interruptible: true,
            };
            loop {
                match w_waits.register_object_checked(
                    key,
                    spec,
                    || w_ready.load(Ordering::Acquire) == 0,
                    || false,
                ) {
                    RegisteredPark::Immediate(_) => break,
                    RegisteredPark::Paused => {
                        assert!(w_dom.wait_while_paused());
                    }
                    RegisteredPark::Parked { slot, .. } => match slot.wait_blocking() {
                        WakeReason::Ready => break,
                        WakeReason::Paused => {
                            assert!(w_dom.wait_while_paused());
                        }
                        other => panic!("unexpected wake: {other:?}"),
                    },
                    RegisteredPark::Interrupted | RegisteredPark::Revoked => unreachable!(),
                }
            }
            assert_eq!(w_ready.load(Ordering::Acquire), 1);
        });

        let ctrl = thread::spawn(move || {
            ctl.set_paused(true);
            ready.store(1, Ordering::Release);
            ctl.notify_object_all(crate::types::WaitableId(66), WakeReason::Ready);
            ctl.set_paused(false);
        });

        waiter.join().unwrap();
        ctrl.join().unwrap();
        assert_eq!(waits.total_parked(), 0);
    });
}

/// Model 8: delayed `interrupt_parks()` after `arm_upcall()` + consumer `disarm_upcall()` +
/// fresh `register_object_checked()` must NEVER spuriously wake the fresh park with
/// `WakeReason::Interrupted` (reproduces the `runtime_posix` `^C` → `longjmp` → second `read(0)`
/// `-EINTR` race). Model 6 already covers the initial `arm_upcall` + `interrupt_parks` vs park
/// race; this model starts with `UPCALL` already armed and exhaustively interleaves the consumer's
/// `disarm_upcall()` + fresh park against the signaler's delayed `interrupt_parks()` + `Ready`
/// delivery.
#[test]
fn loom_delayed_interrupt_parks_never_interrupts_subsequent_park() {
    loom::model(|| {
        let waits = Arc::new(WaitIndex::default());
        let domain = Domain::new(
            DomainId(0),
            BudgetId::ROOT,
            std::sync::Arc::new(NoopLifecycleHooks),
        );
        let ctl = DomainControl::new(Arc::clone(&domain), Arc::clone(&waits));
        let ready = Arc::new(AtomicU64::new(0));
        let key = WaitKey::Object(crate::types::WaitableId(78));

        // Signal was armed (e.g. under `Proc` lock) and observed by the guest before parking.
        ctl.arm_upcall();

        let w_waits = Arc::clone(&waits);
        let w_dom = Arc::clone(&domain);
        let w_ctl = ctl.clone();
        let w_ready = Arc::clone(&ready);
        let waiter = thread::spawn(move || {
            let spec = WaiterSpec {
                domain: DomainId(0),
                ctx: ContextId(0),
                kind: ContextKind::Root,
                interruptible: true,
            };
            // Consumer takes the signal upcall and disarms UPCALL (e.g. `take_upcall` + `longjmp`).
            w_ctl.disarm_upcall();

            // Fresh blocking read(0) after longjmp — MUST wake with Ready, NEVER Interrupted.
            match w_waits.register_object_checked(
                key,
                spec,
                || w_ready.load(Ordering::Acquire) == 0,
                || w_dom.is_interrupt_pending(),
            ) {
                RegisteredPark::Immediate(_) => {}
                RegisteredPark::Parked { slot, .. } => {
                    assert_eq!(slot.wait_blocking(), WakeReason::Ready);
                }
                RegisteredPark::Interrupted => {
                    panic!("subsequent park spuriously interrupted by stale interrupt_parks()");
                }
                RegisteredPark::Paused | RegisteredPark::Revoked => {
                    unreachable!("unexpected park outcome")
                }
            }
            assert_eq!(w_ready.load(Ordering::Acquire), 1);
        });

        let signaler = thread::spawn(move || {
            ctl.interrupt_parks();
            ready.store(1, Ordering::Release);
            ctl.notify_object_all(crate::types::WaitableId(78), WakeReason::Ready);
        });

        waiter.join().unwrap();
        signaler.join().unwrap();
        assert_eq!(waits.total_parked(), 0);
    });
}

/// Model 9 (`#2954`): [`EpochLock`] fast-path reader cache racing a concurrent `retire` under
/// `lock_mut()`.
///
/// Setup: reader warms its local cache `(id, epoch, val=10)` from the lock. Writer then retires
/// the slot (`val = None`) under `lock_mut()` and publishes a happens-before sync flag (`closed=1`,
/// Release). Reader checks the fast path once concurrently (must see either `Some(10)` linearized
/// before retire OR `None` after retire — never an odd epoch cached, never a forged value), and
/// once synchronized (`closed == 1`, Acquire) MUST miss the cache and observe `None`.
#[test]
fn loom_epoch_lock_retire_invalidates_cached_reader() {
    use crate::sync::EpochLock;

    loom::model(|| {
        let lock = Arc::new(EpochLock::new_with_id(1, Some(10u32)));
        let closed = Arc::new(AtomicU64::new(0));

        // Simulate thread-local cache warmed before the race.
        let mut cached: Option<(u64, u64, u32)> = {
            let g = lock.lock_read();
            g.map(|v| (lock.id(), g.epoch(), v))
        };

        let r_lock = Arc::clone(&lock);
        let r_closed = Arc::clone(&closed);
        let reader = thread::spawn(move || {
            let lookup = |cached: &mut Option<(u64, u64, u32)>| -> Option<u32> {
                let cur = r_lock.epoch();
                if let Some((cid, cep, val)) = *cached {
                    if cid == r_lock.id() && cep == cur {
                        return Some(val);
                    }
                }
                let g = r_lock.lock_read();
                let ep = g.epoch();
                assert_eq!(ep & 1, 0, "lock_read must only observe even epochs");
                let val = *g;
                *cached = val.map(|v| (r_lock.id(), ep, v));
                val
            };

            // 1. Concurrent lookup racing writer's retire: must be either Some(10) or None.
            let v1 = lookup(&mut cached);
            assert!(v1 == Some(10) || v1.is_none());

            // 2. If we observe the writer's post-retire sync flag, the next lookup MUST see None
            //    (stale cached entry MUST be invalidated by the epoch bump).
            if r_closed.load(Ordering::Acquire) == 1 {
                let v2 = lookup(&mut cached);
                assert_eq!(
                    v2, None,
                    "post-retire synchronized read must never hit stale cached entry"
                );
            }
        });

        let w_lock = Arc::clone(&lock);
        let w_closed = Arc::clone(&closed);
        let writer = thread::spawn(move || {
            {
                let mut g = w_lock.lock_mut();
                *g = None;
            }
            w_closed.store(1, Ordering::Release);
        });

        reader.join().unwrap();
        writer.join().unwrap();
    });
}

/// Model 10 (`#2954`): [`EpochLock`] cold miss (`lock_read`) racing concurrent `rebind`
/// (`lock_mut`) must never stamp the pre-rebind value with the post-rebind epoch (or vice versa),
/// so a subsequent fast-path read after `rebind` completes can never observe the stale target.
#[test]
fn loom_epoch_lock_rebind_never_caches_stale_under_new_epoch() {
    use crate::sync::EpochLock;

    loom::model(|| {
        let lock = Arc::new(EpochLock::new_with_id(2, 1u32));
        let rebound = Arc::new(AtomicU64::new(0));

        let r_lock = Arc::clone(&lock);
        let r_rebound = Arc::clone(&rebound);
        let reader = thread::spawn(move || {
            // Cold miss racing writer's `lock_mut` rebind `1 -> 2`.
            let cached: (u64, u64, u32) = {
                let g = r_lock.lock_read();
                let ep = g.epoch();
                let val = *g;
                // Invariant: epoch 0 <=> val 1; epoch 2 <=> val 2.
                if ep == 0 {
                    assert_eq!(val, 1);
                } else {
                    assert_eq!(ep, 2);
                    assert_eq!(val, 2);
                }
                (r_lock.id(), ep, val)
            };

            // Once writer publishes `rebound == 1`, fast-path read MUST observe `2` (either
            // because cached already holds `(id, 2, 2)` or because cached `(id, 0, 1)` misses!).
            if r_rebound.load(Ordering::Acquire) == 1 {
                let cur = r_lock.epoch();
                let val = if cached.0 == r_lock.id() && cached.1 == cur {
                    cached.2
                } else {
                    *r_lock.lock_read()
                };
                assert_eq!(
                    val, 2,
                    "post-rebind synchronized read must observe new binding 2, never stale 1"
                );
            }
        });

        let w_lock = Arc::clone(&lock);
        let w_rebound = Arc::clone(&rebound);
        let writer = thread::spawn(move || {
            {
                let mut g = w_lock.lock_mut();
                *g = 2;
            }
            w_rebound.store(1, Ordering::Release);
        });

        reader.join().unwrap();
        writer.join().unwrap();
    });
}

/// Model 11 (`#2852` / `#2490`): [`ServeQueue`] §10.2 direct handoff with deferred wake racing
/// against server `enter_handoff_wait` + `register_object(..., || should_wait_inbox())` +
/// `leave_handoff_wait`.
///
/// Proves:
/// 1. Server NEVER loses a deferred handoff wake or hangs in `wait_blocking()`.
/// 2. Server ALWAYS observes `served == 1` (either via `take_handoff_served()` or via the queued
///    fallback if the caller missed `try_claim_handoff()`).
#[test]
fn loom_serve_queue_handoff_deferred_wake_never_strands_server() {
    use crate::serve::ServeQueue;
    use crate::types::WaitableId;

    loom::model(|| {
        let waits = Arc::new(WaitIndex::default());
        let serve = ServeQueue::new(WaitableId(90));
        let in_handler = Arc::new(AtomicU64::new(0));

        let s_waits = Arc::clone(&waits);
        let s_serve = Arc::clone(&serve);
        let s_in = Arc::clone(&in_handler);
        let server = thread::spawn(move || {
            let mut server_tls = 5i64;
            let guard = s_serve.enter_handoff_wait_guard(&mut server_tls);
            let spec = WaiterSpec {
                domain: DomainId(1),
                ctx: ContextId(0),
                kind: ContextKind::Root,
                interruptible: true,
            };
            if let RegisteredPark::Parked { slot, .. } =
                s_waits.register_object(WaitKey::Object(s_serve.inbox_waitable()), spec, || {
                    s_serve.should_wait_inbox()
                })
            {
                let _ = slot.wait_blocking();
            }
            drop(guard);
            // After leaving handoff wait, no handoff handler may still be active (Invariant 6).
            assert_eq!(s_in.load(Ordering::Acquire), 0);
            let handoff_n = s_serve.take_handoff_served();
            let mut total = handoff_n;
            if handoff_n > 0 {
                assert_eq!(server_tls, 77);
            }
            if let Ok(Some(_req)) = s_serve.try_pop() {
                total += 1;
            }
            assert_eq!(total, 1);
        });

        let c_waits = Arc::clone(&waits);
        let c_serve = Arc::clone(&serve);
        let c_in = Arc::clone(&in_handler);
        let caller = thread::spawn(move || {
            if let Some(tls) = c_serve.try_claim_handoff() {
                assert_eq!(tls, 5);
                c_in.store(1, Ordering::Release);
                c_in.store(0, Ordering::Release);
                let deferred = c_serve.release_handoff(&c_waits, 1, false, 77);
                if deferred {
                    c_serve.flush_handoff_wake(&c_waits);
                }
            } else {
                let _ = c_serve
                    .enqueue(&c_waits, 0, 0, vec![], WaitableId(91))
                    .expect("enqueue");
            }
        });

        server.join().unwrap();
        caller.join().unwrap();
        assert_eq!(waits.total_parked(), 0);
    });
}

/// Model 12 (`#2852` / Invariant 6): concurrent `enqueue` arriving while a caller holds
/// `handoff_active == true` wakes the parked server, which MUST wait in `leave_handoff_wait` until
/// the handoff caller finishes before resuming its world, and MUST observe both dispatches.
#[test]
fn loom_serve_queue_handoff_vs_concurrent_enqueue_mutual_exclusion() {
    use crate::serve::ServeQueue;
    use crate::types::WaitableId;

    let mut b = loom::model::Builder::new();
    b.preemption_bound = Some(2);
    b.check(|| {
        let waits = Arc::new(WaitIndex::default());
        let serve = ServeQueue::new(WaitableId(95));
        let in_handler = Arc::new(AtomicU64::new(0));

        // Server is already parked in `enter_handoff_wait` + registered on `inbox_waitable`.
        let primary = serve.enter_handoff_wait(11);
        assert!(primary);
        let spec = WaiterSpec {
            domain: DomainId(1),
            ctx: ContextId(0),
            kind: ContextKind::Root,
            interruptible: true,
        };
        let srv_slot =
            match waits.register_object(WaitKey::Object(serve.inbox_waitable()), spec, || {
                serve.should_wait_inbox()
            }) {
                RegisteredPark::Parked { slot, .. } => slot,
                _ => unreachable!("fresh empty queue must park"),
            };

        // Caller 1 claims handoff synchronously so all 3 threads race on release_handoff vs
        // enqueue vs server wake + leave_handoff_wait.
        assert_eq!(serve.try_claim_handoff(), Some(11));
        in_handler.store(1, Ordering::Release);

        let s_serve = Arc::clone(&serve);
        let s_in = Arc::clone(&in_handler);
        let server = thread::spawn(move || {
            let _ = srv_slot.wait_blocking();
            let updated_tls = s_serve.leave_handoff_wait(primary);
            assert_eq!(updated_tls, Some(99));
            assert_eq!(
                s_in.load(Ordering::Acquire),
                0,
                "server resumed while direct handoff was still active (Invariant 6)"
            );
            let mut total = s_serve.take_handoff_served();
            if let Ok(Some(_req)) = s_serve.try_pop() {
                total += 1;
            }
            assert_eq!(
                total, 2,
                "server must observe both handoff and queued request"
            );
        });

        let c1_waits = Arc::clone(&waits);
        let c1_serve = Arc::clone(&serve);
        let c1_in = Arc::clone(&in_handler);
        let caller1 = thread::spawn(move || {
            c1_in.store(0, Ordering::Release);
            let _ = c1_serve.release_handoff(&c1_waits, 1, false, 99);
        });

        let c2_waits = Arc::clone(&waits);
        let c2_serve = Arc::clone(&serve);
        let caller2 = thread::spawn(move || {
            let _ = c2_serve
                .enqueue(&c2_waits, 0, 0, vec![], WaitableId(96))
                .expect("enqueue");
        });

        caller1.join().unwrap();
        caller2.join().unwrap();
        server.join().unwrap();
        assert_eq!(waits.total_parked(), 0);
    });
}

/// Model 16 (`#3312`): two SPSC ring peers concurrently executing fused
/// `notify_and_register_futex_checked` after bumping each other's bell word. Under every
/// interleaving at least one peer observes the other's write (`Immediate`) or wakes the parked
/// peer — zero lost wakeups and zero deadlocks.
#[test]
fn loom_fused_notify_and_wait_mutual_ring_no_lost_wake() {
    loom::model(|| {
        let waits = Arc::new(WaitIndex::default());
        let bell_a = Arc::new(loom::sync::atomic::AtomicU32::new(0));
        let bell_b = Arc::new(loom::sync::atomic::AtomicU32::new(0));
        let key_a = WaitKey::Futex {
            space: MemSpaceId(7),
            offset: 0,
        };
        let key_b = WaitKey::Futex {
            space: MemSpaceId(7),
            offset: 64,
        };

        let wa = Arc::clone(&waits);
        let ba1 = Arc::clone(&bell_a);
        let bb1 = Arc::clone(&bell_b);
        let peer_a = thread::spawn(move || {
            let spec_a = WaiterSpec {
                domain: DomainId(1),
                ctx: ContextId(1),
                kind: ContextKind::Root,
                interruptible: true,
            };
            // Publish frame for B, then atomically wake B and wait on bell_a == 0.
            bb1.store(1, Ordering::SeqCst);
            let res = wa.notify_and_register_futex_checked(
                key_b,
                1,
                WakeReason::Ready,
                key_a,
                spec_a,
                || ba1.load(Ordering::SeqCst) == 0,
                || false,
            );
            if let RegisteredPark::Parked { slot, .. } = res.park {
                assert_eq!(slot.wait_blocking(), WakeReason::Ready);
            }
            assert_eq!(ba1.load(Ordering::SeqCst), 1);
        });

        let wb = Arc::clone(&waits);
        let ba2 = Arc::clone(&bell_a);
        let bb2 = Arc::clone(&bell_b);
        let peer_b = thread::spawn(move || {
            let spec_b = WaiterSpec {
                domain: DomainId(2),
                ctx: ContextId(2),
                kind: ContextKind::Root,
                interruptible: true,
            };
            // Publish frame for A, then atomically wake A and wait on bell_b == 0.
            ba2.store(1, Ordering::SeqCst);
            let res = wb.notify_and_register_futex_checked(
                key_a,
                1,
                WakeReason::Ready,
                key_b,
                spec_b,
                || bb2.load(Ordering::SeqCst) == 0,
                || false,
            );
            if let RegisteredPark::Parked { slot, .. } = res.park {
                assert_eq!(slot.wait_blocking(), WakeReason::Ready);
            }
            assert_eq!(bb2.load(Ordering::SeqCst), 1);
        });

        peer_a.join().unwrap();
        peer_b.join().unwrap();
        assert_eq!(waits.total_parked(), 0);
        assert!(!waits.has_pending_wakes());
    });
}

/// Model 17 (`#3312`): `notify_and_register_futex_checked` racing with `revoke_domain` on the
/// caller's domain must either reject with `Revoked` or deliver `WakeReason::Revoked` on the
/// parked slot — never leaving an orphaned waiter or imbalanced `pending_wakes`.
#[test]
fn loom_fused_notify_and_wait_vs_revoke_domain() {
    loom::model(|| {
        let waits = Arc::new(WaitIndex::default());
        let key_a = WaitKey::Futex {
            space: MemSpaceId(7),
            offset: 0,
        };
        let key_b = WaitKey::Futex {
            space: MemSpaceId(7),
            offset: 64,
        };
        let spec_b = WaiterSpec {
            domain: DomainId(2),
            ctx: ContextId(2),
            kind: ContextKind::Root,
            interruptible: true,
        };
        let slot_b = match waits.register_futex(key_b, spec_b, || true) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => unreachable!(),
        };

        let wa = Arc::clone(&waits);
        let caller = thread::spawn(move || {
            let spec_a = WaiterSpec {
                domain: DomainId(1),
                ctx: ContextId(1),
                kind: ContextKind::Root,
                interruptible: true,
            };
            let res = wa.notify_and_register_futex_checked(
                key_b,
                1,
                WakeReason::Ready,
                key_a,
                spec_a,
                || true,
                || false,
            );
            assert_eq!(res.woken, 1);
            match res.park {
                RegisteredPark::Revoked => {}
                RegisteredPark::Parked { slot, .. } => {
                    assert_eq!(slot.wait_blocking(), WakeReason::Revoked);
                }
                _ => unreachable!(),
            }
        });

        let wr = Arc::clone(&waits);
        let revoker = thread::spawn(move || {
            let _ = wr.revoke_domain(DomainId(1));
        });

        caller.join().unwrap();
        revoker.join().unwrap();
        assert_eq!(slot_b.poll(), Some(WakeReason::Ready));
        assert_eq!(waits.total_parked(), 0);
        assert!(!waits.has_pending_wakes());
    });
}

/// Model: lock-free `mark_fiber_parked` racing with `wake_fiber_by_ctx` + `pop_ready_fiber`
/// (`#3126`, `#2497`). Across every interleaving, the fiber transitions cleanly to `WakeReady`,
/// `pop_ready_fiber()` yields the handle exactly once (no lost wakeup, no duplicate), and a
/// subsequent `claim_fiber_resume` succeeds with `WakeReason::Ready`.
#[test]
fn loom_fiber_park_wake_ready_pop_no_lost_wakeup() {
    loom::model(|| {
        let domain = Domain::new(
            DomainId(0),
            BudgetId::ROOT,
            std::sync::Arc::new(NoopLifecycleHooks),
        );
        let (ctx, handle) = domain.create_fiber();
        let key = WaitKey::Futex {
            space: MemSpaceId(1),
            offset: 64,
        };
        assert_eq!(
            domain.claim_fiber_resume(handle, CarrierId(0)),
            FiberResumeClaim::Claimed { ctx, wake: None }
        );

        let d0 = Arc::clone(&domain);
        let t_park = thread::spawn(move || d0.mark_fiber_parked(handle, key));
        let d1 = Arc::clone(&domain);
        let t_wake = thread::spawn(move || d1.wake_fiber_by_ctx(ctx, WakeReason::Ready));

        let _parked = t_park.join().unwrap();
        let woke = t_wake.join().unwrap();
        assert!(
            woke,
            "wake_fiber_by_ctx must succeed across every interleaving"
        );
        assert_eq!(
            domain.pop_ready_fiber(),
            Some(handle),
            "ready queue must yield the woken fiber handle once"
        );
        assert_eq!(
            domain.pop_ready_fiber(),
            None,
            "ready queue must not contain duplicate entries"
        );
        assert_eq!(
            domain.claim_fiber_resume(handle, CarrierId(1)),
            FiberResumeClaim::Claimed {
                ctx,
                wake: Some(WakeReason::Ready),
            }
        );
    });
}
