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
        let (ctx, handle) = domain.create_fiber(None);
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
