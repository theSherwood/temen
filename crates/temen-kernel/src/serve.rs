//! Bounded live-callee offer queue (`ServeQueue`) for `svc.poll` / `svc.wait` (`#3201`,
//! `OFFER_TRANSPORT.md` §3).
//!
//! Each domain owns one `ServeQueue` with a fixed capacity (`SVC_QUEUE_CAP = 64`) and a dedicated
//! `inbox_waitable: WaitableId`.
//! - Cross-domain callers enqueue a [`SvcRequest`] containing their own `reply_waitable` and park
//!   on `WaitKey::Object(reply_waitable)` via [`WaitIndex`].
//! - The server domain dequeues via `try_pop()` (for `svc.poll` / `svc.wait`), runs the target
//!   `impl_export` op as a [`crate::ContextKind::ServeHandler`], and delivers its reply via
//!   [`ServeQueue::complete`].
//! - When the server domain ends (returns, traps, or is killed — Invariant 6), [`ServeQueue::close`]
//!   atomically rejects future enqueues, fails every queued and in-flight request with `-EPIPE`,
//!   and wakes all parked callers and `svc.wait` waiters.
//! - Lock discipline: `ServeQueue`'s mutex is NEVER held across calls into `WaitIndex`; `WaitIndex`
//!   may call `ServeQueue::should_wait_inbox()` inside `register_object`'s `still_waiting` hook,
//!   establishing a strict one-way lock order (`WaitIndex::queues -> ServeQueue::inner`) with zero
//!   deadlock cycles and zero lost wakeups (Loom-verified).

use std::collections::VecDeque;

use crate::sync::{lock_unpoisoned, wait_unpoisoned, Arc, Condvar, Mutex};
use crate::types::{CallId, DomainId, Trap, WaitKey, WaitableId, WakeReason};
use crate::wait::WaitIndex;

/// Bounded per-domain live-serve inbox capacity (matches `OFFER_TRANSPORT.md` and `temen-interp`).
pub const SVC_QUEUE_CAP: usize = 64;

/// Maximum number of direct-handoff dispatches deferred before waking the parked `svc.wait`
/// waiter (`#2852` liveness bound: a caller that never parks cannot starve the server's own loop).
pub const HANDOFF_WAKE_BOUND: u64 = 1024;

/// Reply delivered from a server domain's `ServeHandler` back to a parked live-offer caller.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SvcReply {
    /// Handler returned normally with scalar result words.
    Ok(Vec<i64>),
    /// Transport/lifecycle error (e.g. `-EPIPE` on server death or `-EINVAL`).
    Err(i64),
    /// Handler trapped (caller observes `-EPIPE` per Invariant 5 / death-is-revocation).
    Trapped(Trap),
    /// Server invoked `self.clone_caller` (FORK.md §9.2): the waking caller clones itself into
    /// `twin_domain` owned by `server`, delivers `reply_twin` to the twin, and resumes itself
    /// with `reply_orig` (or `twin_domain.0 as i64` in pid mode).
    CloneCaller {
        server: DomainId,
        twin_domain: DomainId,
        reply_orig: Option<i64>,
        reply_twin: i64,
    },
    /// Server invoked blocking `self.reap` on a still-running twin: the waking caller parks on
    /// `join_waitable` and reaps `pid` from `server` when the twin finishes.
    WaitTwin {
        server: DomainId,
        pid: i32,
        join_waitable: WaitableId,
    },
}

/// Shared one-shot reply cell between a live-offer caller and the server domain.
pub struct SvcReplySlot {
    reply: Mutex<Option<SvcReply>>,
}

impl SvcReplySlot {
    pub fn new() -> Arc<SvcReplySlot> {
        Arc::new(SvcReplySlot {
            reply: Mutex::new(None),
        })
    }

    /// True while no reply has been delivered yet (used as `WaitIndex::register_object`'s
    /// `still_waiting` predicate).
    pub fn is_pending(&self) -> bool {
        lock_unpoisoned(&self.reply).is_none()
    }

    /// Deliver `reply` once. Returns `true` if this call populated the slot (first writer wins).
    pub fn set(&self, reply: SvcReply) -> bool {
        let mut g = lock_unpoisoned(&self.reply);
        if g.is_some() {
            return false;
        }
        *g = Some(reply);
        true
    }

    /// Non-blocking take/clone of the delivered reply, if ready.
    pub fn take(&self) -> Option<SvcReply> {
        lock_unpoisoned(&self.reply).clone()
    }
}

/// One queued live-callee offer invocation waiting to be served by `svc.poll` / `svc.wait`.
pub struct SvcRequest {
    pub call_id: CallId,
    pub export_idx: u32,
    pub op: u32,
    pub args: Vec<i64>,
    pub reply_waitable: WaitableId,
    pub reply: Arc<SvcReplySlot>,
    /// Non-`None` for §2.2 demand-paging faults: identifies the pre-registered `PageSink` on the
    /// pager domain that copies the supplied page bytes into the faulting child synchronously on
    /// handler return (zero TOCTOU between enqueue and concurrent server pop).
    pub page_sink_id: Option<u64>,
    /// Calling domain that enqueued this live-offer request (`None` for host-enqueued requests).
    /// Used by `self.reap` (`FORK.md §8.6`) to scope child reaping strictly to the caller's own
    /// forked twins.
    pub caller_domain: Option<DomainId>,
    /// Optional caller [`WaitIndex`] when the caller lives in a different `Runtime` from the
    /// server (e.g., an external `LiveOffer` granted across runtimes or thawed domains, `#3373`).
    /// `None` on the same-runtime hot path.
    pub reply_waits: Option<Arc<WaitIndex>>,
}

/// Non-destructive snapshot of one unread queued request in [`ServeQueue`] (`#3374`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueuedSvcReqSnapshot {
    pub call_id: CallId,
    pub export_idx: u32,
    pub op: u32,
    pub args: Vec<i64>,
    pub caller_domain: Option<DomainId>,
    pub has_page_sink: bool,
    pub is_cross_runtime: bool,
}

/// Optional doorbell signalled (strictly outside [`ServeQueue`]'s mutex) whenever a request is
/// enqueued, a client-gone token is delivered, or the queue closes (`#3270`).
pub trait SvcNotifier: Send + Sync {
    fn notify(&self, waits: &WaitIndex);
}

struct InFlight {
    call_id: CallId,
    reply_waitable: WaitableId,
    reply: Arc<SvcReplySlot>,
    caller_domain: Option<DomainId>,
    reply_waits: Option<Arc<WaitIndex>>,
}

struct ServeQueueInner {
    queue: VecDeque<SvcRequest>,
    in_flight: Vec<InFlight>,
    closed: bool,
    next_call_id: u64,
    live_clients: usize,
    had_clients: bool,
    /// One-shot `#1217` client-death token: set when a client child finishes so a wait-once
    /// `svc.wait` returns `0` instead of parking forever, while an unconditional `loop { svc.wait }`
    /// daemon (`#1228`) consumes the token once and re-parks on the next iteration.
    client_gone: bool,
    /// Optional doorbell registered via `self.svc_notify(post_handle)` (`#3270`).
    notifier: Option<std::sync::Arc<dyn SvcNotifier>>,
    /// Carriers parked in an empty untimed `svc.wait` eligible for §10.2 direct handoff (`#2490`).
    handoff_waiters: usize,
    /// True when the single primary waiter (`handoff_tls` owner) is still parked.
    handoff_primary: bool,
    /// Serving vCPU's `vcpu.tls` word shared with direct-handoff handlers (`#2742`).
    handoff_tls: i64,
    /// Exclusive lock on this domain's world while a caller runs a never-parking handler inline
    /// via §10.2 direct handoff (Invariant 6: one world per domain).
    handoff_active: bool,
    /// Number of direct-handoff dispatches not yet reported by `svc.wait` (`#2852`).
    handoff_served: u64,
    /// Count of `leave_handoff_wait` callers blocked on `handoff_done` awaiting `handoff_active == false`.
    handoff_wait_clear: usize,
}

/// RAII guard registering a carrier parked in an empty untimed `svc.wait` as eligible for §10.2
/// direct handoff (`#2490` / `#2852`), synchronizing on drop if a handoff is active (Invariant 6),
/// and propagating any `vcpu.tls` update back to the serving carrier (`#2742`).
pub struct HandoffWaitGuard<'a> {
    queue: &'a ServeQueue,
    tls: &'a mut i64,
    primary: bool,
}

impl Drop for HandoffWaitGuard<'_> {
    fn drop(&mut self) {
        if let Some(updated) = self.queue.leave_handoff_wait(self.primary) {
            *self.tls = updated;
        }
    }
}

/// Owned counterpart of [`HandoffWaitGuard`] for parked bytecode tasks (`CarrierTask`).
pub struct HandoffWaitToken {
    queue: Arc<ServeQueue>,
    primary: bool,
    left: bool,
}

impl HandoffWaitToken {
    pub fn enter(queue: &Arc<ServeQueue>, tls: i64) -> Self {
        let primary = queue.enter_handoff_wait(tls);
        Self {
            queue: Arc::clone(queue),
            primary,
            left: false,
        }
    }

    pub fn leave(mut self, tls: &mut i64) {
        self.left = true;
        if let Some(updated) = self.queue.leave_handoff_wait(self.primary) {
            *tls = updated;
        }
    }
}

impl Drop for HandoffWaitToken {
    fn drop(&mut self) {
        if !self.left {
            let _ = self.queue.leave_handoff_wait(self.primary);
        }
    }
}

/// Per-domain live-callee serve inbox (`svc.poll` / `svc.wait`).
pub struct ServeQueue {
    inbox_waitable: WaitableId,
    inner: Mutex<ServeQueueInner>,
    handoff_done: Condvar,
}

impl ServeQueue {
    pub fn new(inbox_waitable: WaitableId) -> Arc<ServeQueue> {
        Arc::new(ServeQueue {
            inbox_waitable,
            inner: Mutex::new(ServeQueueInner {
                queue: VecDeque::new(),
                in_flight: Vec::new(),
                closed: false,
                next_call_id: 1,
                live_clients: 0,
                had_clients: false,
                client_gone: false,
                notifier: None,
                handoff_waiters: 0,
                handoff_primary: false,
                handoff_tls: 0,
                handoff_active: false,
                handoff_served: 0,
                handoff_wait_clear: 0,
            }),
            handoff_done: Condvar::new(),
        })
    }

    /// Register (or clear with `None`) an external wake doorbell fired whenever the inbox becomes
    /// ready (`#3270`). Fires immediately outside the lock if work, `client_gone`, or `closed` is
    /// already observable, preventing lost wakeups between prior events and registration.
    pub fn set_notifier(
        &self,
        waits: &WaitIndex,
        notifier: Option<std::sync::Arc<dyn SvcNotifier>>,
    ) {
        let fire_now = {
            let mut g = lock_unpoisoned(&self.inner);
            let pending = !g.queue.is_empty() || g.client_gone || g.closed || g.handoff_served > 0;
            g.notifier = if g.closed { None } else { notifier.clone() };
            notifier.is_some() && pending
        };
        if fire_now {
            if let Some(n) = notifier {
                n.notify(waits);
            }
        }
    }

    /// True if a `self.svc_notify` doorbell is currently registered.
    pub fn has_notifier(&self) -> bool {
        lock_unpoisoned(&self.inner).notifier.is_some()
    }

    /// Waitable key that `svc.wait` parks on while the inbox is empty and open.
    #[inline]
    pub fn inbox_waitable(&self) -> WaitableId {
        self.inbox_waitable
    }

    /// Record a newly minted live client offer targeting this serve queue.
    pub fn register_client(&self) {
        let mut g = lock_unpoisoned(&self.inner);
        g.had_clients = true;
        g.live_clients = g.live_clients.saturating_add(1);
    }

    /// Deliver one `#1217` client-gone token and wake any parked `svc.wait` waiters so a
    /// wait-once server returns `0` when a client child ends (even if an ancestor still holds a
    /// handle to the offer).
    pub fn notify_client_gone(&self, waits: &WaitIndex) {
        let (should_wake, notifier) = {
            let mut g = lock_unpoisoned(&self.inner);
            if g.closed {
                (false, None)
            } else {
                g.client_gone = true;
                (true, g.notifier.clone())
            }
        };
        if should_wake {
            waits.notify_all(WaitKey::Object(self.inbox_waitable), WakeReason::Ready);
            if let Some(n) = notifier {
                n.notify(waits);
            }
        }
    }

    /// Consume a pending `#1217` client-gone token when the queue is empty (`svc.wait` returns `0`).
    pub fn take_client_gone(&self) -> bool {
        let mut g = lock_unpoisoned(&self.inner);
        if g.queue.is_empty() && g.client_gone {
            g.client_gone = false;
            true
        } else {
            false
        }
    }

    /// Release a client offer targeting this serve queue, waking parked `svc.wait` waiters when
    /// the last client is gone and the queue is drained so the server observes `0` instead of
    /// deadlocking.
    pub fn unregister_client(&self, waits: &WaitIndex) {
        let (drained, notifier) = {
            let mut g = lock_unpoisoned(&self.inner);
            g.live_clients = g.live_clients.saturating_sub(1);
            if g.had_clients && g.live_clients == 0 && !g.closed {
                g.client_gone = true;
                if g.queue.is_empty() {
                    (true, g.notifier.clone())
                } else {
                    (false, None)
                }
            } else {
                (false, None)
            }
        };
        if drained {
            waits.notify_all(WaitKey::Object(self.inbox_waitable), WakeReason::Ready);
            if let Some(n) = notifier {
                n.notify(waits);
            }
        }
    }

    /// True if at least one client offer was granted and every client has now dropped it with no
    /// pending requests left.
    pub fn all_clients_gone(&self) -> bool {
        let g = lock_unpoisoned(&self.inner);
        g.had_clients && g.live_clients == 0 && g.queue.is_empty()
    }

    /// Mark this carrier as parked in an empty untimed `svc.wait` eligible for §10.2 direct
    /// handoff, returning an RAII guard that calls [`Self::leave_handoff_wait`] on drop and writes
    /// back any `vcpu.tls` mutations performed by handed-off handlers.
    pub fn enter_handoff_wait_guard<'a>(&'a self, tls: &'a mut i64) -> HandoffWaitGuard<'a> {
        let primary = self.enter_handoff_wait(*tls);
        HandoffWaitGuard {
            queue: self,
            tls,
            primary,
        }
    }

    /// Register an empty untimed `svc.wait` waiter eligible for §10.2 direct handoff.
    /// Returns `true` if this waiter became the primary waiter owning `handoff_tls`.
    pub fn enter_handoff_wait(&self, tls: i64) -> bool {
        let mut g = lock_unpoisoned(&self.inner);
        let primary = g.handoff_waiters == 0;
        if primary {
            g.handoff_primary = true;
            g.handoff_tls = tls;
        }
        g.handoff_waiters = g.handoff_waiters.saturating_add(1);
        primary
    }

    /// Unregister an empty untimed `svc.wait` waiter and wait if a direct handoff is currently
    /// executing against this domain's world (Invariant 6: one world per domain).
    /// Returns `Some(updated_tls)` when `primary` is `true`.
    pub fn leave_handoff_wait(&self, primary: bool) -> Option<i64> {
        let mut g = lock_unpoisoned(&self.inner);
        g.handoff_waiters = g.handoff_waiters.saturating_sub(1);
        while g.handoff_active {
            g.handoff_wait_clear += 1;
            g = wait_unpoisoned(&self.handoff_done, g);
            g.handoff_wait_clear -= 1;
        }
        if primary {
            g.handoff_primary = false;
            Some(g.handoff_tls)
        } else {
            None
        }
    }

    /// Attempt to claim exclusive §10.2 direct-handoff access to a server parked in an empty
    /// untimed `svc.wait`. Returns `Some(server_tls)` if claimed, or `None` if the server is
    /// closed, busy, has multiple waiters, has queued/in-flight work, has a `svc_notify` doorbell,
    /// or has no handoff-eligible waiter.
    pub fn try_claim_handoff(&self) -> Option<i64> {
        let mut g = lock_unpoisoned(&self.inner);
        if g.closed
            || g.handoff_waiters != 1
            || !g.handoff_primary
            || g.handoff_active
            || !g.queue.is_empty()
            || !g.in_flight.is_empty()
            || g.client_gone
            || g.notifier.is_some()
        {
            return None;
        }
        g.handoff_active = true;
        Some(g.handoff_tls)
    }

    /// Release exclusive §10.2 direct-handoff access, crediting `served_delta` to `svc.wait` and
    /// writing back the serving vCPU's updated `tls` word.
    ///
    /// Implements `#2852` deferred wake: returns `true` if the `svc.wait` wake was deferred (the
    /// caller MUST flush via [`Self::flush_handoff_wake`] before parking or exiting), or `false`
    /// if the server was woken immediately (because `force_wake`, `HANDOFF_WAKE_BOUND`, queued
    /// work, `client_gone`, or `closed` fired).
    pub fn release_handoff(
        &self,
        waits: &WaitIndex,
        served_delta: u64,
        force_wake: bool,
        tls: i64,
    ) -> bool {
        let (wake_inbox, deferred, notify_cv) = {
            let mut g = lock_unpoisoned(&self.inner);
            debug_assert!(g.handoff_active);
            g.handoff_active = false;
            g.handoff_tls = tls;
            g.handoff_served = g.handoff_served.saturating_add(served_delta);
            let notify_cv = g.handoff_wait_clear > 0;
            let must_wake = force_wake
                || g.closed
                || g.client_gone
                || !g.queue.is_empty()
                || g.handoff_waiters == 0
                || g.handoff_served >= HANDOFF_WAKE_BOUND;
            let has_event =
                g.handoff_served > 0 || !g.queue.is_empty() || g.client_gone || g.closed;
            if must_wake && has_event {
                (true, false, notify_cv)
            } else {
                (false, g.handoff_served > 0, notify_cv)
            }
        };
        if notify_cv {
            self.handoff_done.notify_all();
        }
        if wake_inbox {
            waits.notify_all(WaitKey::Object(self.inbox_waitable), WakeReason::Ready);
        }
        deferred
    }

    /// Flush a previously deferred `#2852` direct-handoff wake before the caller parks or exits.
    pub fn flush_handoff_wake(&self, waits: &WaitIndex) {
        let wake = {
            let g = lock_unpoisoned(&self.inner);
            !g.handoff_active && g.handoff_served > 0
        };
        if wake {
            waits.notify_all(WaitKey::Object(self.inbox_waitable), WakeReason::Ready);
        }
    }

    /// Take and zero the accumulated direct-handoff served count for `svc.wait` / `svc.poll`.
    pub fn take_handoff_served(&self) -> u64 {
        let mut g = lock_unpoisoned(&self.inner);
        let n = g.handoff_served;
        g.handoff_served = 0;
        n
    }

    /// True if the queue is currently empty, open, has no pending `#1217` client-gone token, and
    /// has no unreported direct-handoff count — or while a direct handoff is actively running
    /// (safe to use inside `WaitIndex::register_object`).
    pub fn should_wait_inbox(&self) -> bool {
        let g = lock_unpoisoned(&self.inner);
        if g.handoff_active {
            return true;
        }
        !g.closed && g.queue.is_empty() && !g.client_gone && g.handoff_served == 0
    }

    /// True if this serve queue has been closed (server domain ended).
    pub fn is_closed(&self) -> bool {
        lock_unpoisoned(&self.inner).closed
    }

    /// Non-destructive FIFO snapshot of unread queued requests (`#3374`).
    pub fn snapshot_queued(&self) -> Vec<QueuedSvcReqSnapshot> {
        let g = lock_unpoisoned(&self.inner);
        g.queue
            .iter()
            .map(|r| QueuedSvcReqSnapshot {
                call_id: r.call_id,
                export_idx: r.export_idx,
                op: r.op,
                args: r.args.clone(),
                caller_domain: r.caller_domain,
                has_page_sink: r.page_sink_id.is_some(),
                is_cross_runtime: r.reply_waits.is_some(),
            })
            .collect()
    }

    /// Summary of active direct-handoff and in-flight dequeued requests for durable cut
    /// validation (`#3374`): `(handoff_active, Vec<(call_id, caller_domain, is_cross_runtime)>)`.
    pub fn in_flight_summary(&self) -> (bool, Vec<(CallId, Option<DomainId>, bool)>) {
        let g = lock_unpoisoned(&self.inner);
        let flights = g
            .in_flight
            .iter()
            .map(|f| (f.call_id, f.caller_domain, f.reply_waits.is_some()))
            .collect();
        (g.handoff_active, flights)
    }

    /// Restore one unread queued request directly onto the FIFO inbox during thaw (`#3374`),
    /// advancing `next_call_id` past `call_id` and returning the shared [`SvcReplySlot`].
    pub fn restore_queued(
        &self,
        call_id: CallId,
        caller_domain: Option<DomainId>,
        export_idx: u32,
        op: u32,
        args: Vec<i64>,
        reply_waitable: WaitableId,
    ) -> Arc<SvcReplySlot> {
        let mut g = lock_unpoisoned(&self.inner);
        g.next_call_id = g.next_call_id.max(call_id.0.saturating_add(1));
        let reply = SvcReplySlot::new();
        g.queue.push_back(SvcRequest {
            call_id,
            export_idx,
            op,
            args,
            reply_waitable,
            reply: Arc::clone(&reply),
            page_sink_id: None,
            caller_domain,
            reply_waits: None,
        });
        reply
    }

    /// Register one restored mid-call in-flight [`ServeHandler`] request during thaw (`#3374`),
    /// advancing `next_call_id` past `call_id` so subsequent RPCs never collide and [`Self::close`]
    /// still revokes the caller on server termination.
    pub fn restore_in_flight(
        &self,
        call_id: CallId,
        caller_domain: Option<DomainId>,
        reply_waitable: WaitableId,
    ) -> Arc<SvcReplySlot> {
        let mut g = lock_unpoisoned(&self.inner);
        g.next_call_id = g.next_call_id.max(call_id.0.saturating_add(1));
        let reply = SvcReplySlot::new();
        g.in_flight.push(InFlight {
            call_id,
            reply_waitable,
            reply: Arc::clone(&reply),
            caller_domain,
            reply_waits: None,
        });
        reply
    }

    /// Enqueue a cross-domain live-offer call and wake one `svc.wait` waiter.
    ///
    /// Returns `Err(temen_ir::errno::EPIPE)` if the server domain is already closed, or
    /// `Err(temen_ir::errno::EAGAIN)` if the bounded queue (`SVC_QUEUE_CAP`) is full.
    pub fn enqueue(
        &self,
        waits: &WaitIndex,
        export_idx: u32,
        op: u32,
        args: Vec<i64>,
        reply_waitable: WaitableId,
    ) -> Result<(CallId, Arc<SvcReplySlot>), i64> {
        self.enqueue_inner(
            waits,
            None,
            export_idx,
            op,
            args,
            reply_waitable,
            None,
            None,
        )
    }

    /// Like [`Self::enqueue`], tagging the request with the calling [`DomainId`] so `self.reap`
    /// scopes forked twins strictly to the caller that forked them (`FORK.md §8.6`).
    pub fn enqueue_from_domain(
        &self,
        waits: &WaitIndex,
        caller_domain: DomainId,
        export_idx: u32,
        op: u32,
        args: Vec<i64>,
        reply_waitable: WaitableId,
    ) -> Result<(CallId, Arc<SvcReplySlot>), i64> {
        self.enqueue_inner(
            waits,
            Some(caller_domain),
            export_idx,
            op,
            args,
            reply_waitable,
            None,
            None,
        )
    }

    /// Like [`Self::enqueue_from_domain`], allowing the caller to live on a different [`WaitIndex`]
    /// (`reply_waits = Some(...)`) than the server's `waits` (cross-runtime external `LiveOffer`,
    /// `#3373`).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_from_domain_with_waits(
        &self,
        server_waits: &WaitIndex,
        reply_waits: Option<Arc<WaitIndex>>,
        caller_domain: DomainId,
        export_idx: u32,
        op: u32,
        args: Vec<i64>,
        reply_waitable: WaitableId,
    ) -> Result<(CallId, Arc<SvcReplySlot>), i64> {
        self.enqueue_inner(
            server_waits,
            Some(caller_domain),
            export_idx,
            op,
            args,
            reply_waitable,
            None,
            reply_waits,
        )
    }

    /// Like [`Self::enqueue`], tagging the request with an optional pre-registered §2.2
    /// `page_sink_id` so the server settles the page synchronously before completing the reply.
    pub fn enqueue_with_sink(
        &self,
        waits: &WaitIndex,
        export_idx: u32,
        op: u32,
        args: Vec<i64>,
        reply_waitable: WaitableId,
        page_sink_id: Option<u64>,
    ) -> Result<(CallId, Arc<SvcReplySlot>), i64> {
        self.enqueue_inner(
            waits,
            None,
            export_idx,
            op,
            args,
            reply_waitable,
            page_sink_id,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_inner(
        &self,
        waits: &WaitIndex,
        caller_domain: Option<DomainId>,
        export_idx: u32,
        op: u32,
        args: Vec<i64>,
        reply_waitable: WaitableId,
        page_sink_id: Option<u64>,
        reply_waits: Option<Arc<WaitIndex>>,
    ) -> Result<(CallId, Arc<SvcReplySlot>), i64> {
        let (call_id, reply, notifier) = {
            let mut g = lock_unpoisoned(&self.inner);
            if g.closed {
                return Err(temen_ir::errno::EBADF);
            }
            if g.queue.len() + g.in_flight.len() >= SVC_QUEUE_CAP {
                return Err(temen_ir::errno::EAGAIN);
            }
            let call_id = CallId(g.next_call_id);
            g.next_call_id += 1;
            let reply = SvcReplySlot::new();
            g.queue.push_back(SvcRequest {
                call_id,
                export_idx,
                op,
                args,
                reply_waitable,
                reply: Arc::clone(&reply),
                page_sink_id,
                caller_domain,
                reply_waits,
            });
            (call_id, reply, g.notifier.clone())
        };
        waits.notify(WaitKey::Object(self.inbox_waitable), 1, WakeReason::Ready);
        if let Some(n) = notifier {
            n.notify(waits);
        }
        Ok((call_id, reply))
    }

    /// Non-blocking dequeue of the next pending live-offer request (`svc.poll` / `svc.wait`).
    ///
    /// Marks the dequeued request as in-flight so if the server domain dies before calling
    /// [`Self::complete`], [`Self::close`] still fails and wakes the caller with `-EBADF` (`CAP_REVOKED`).
    pub fn try_pop(&self) -> Result<Option<SvcRequest>, i64> {
        let mut g = lock_unpoisoned(&self.inner);
        if let Some(req) = g.queue.pop_front() {
            g.in_flight.push(InFlight {
                call_id: req.call_id,
                reply_waitable: req.reply_waitable,
                reply: Arc::clone(&req.reply),
                caller_domain: req.caller_domain,
                reply_waits: req.reply_waits.clone(),
            });
            return Ok(Some(req));
        }
        if g.closed {
            return Err(temen_ir::errno::EBADF);
        }
        Ok(None)
    }

    /// Complete an in-flight request with `reply` and wake the parked caller.
    pub fn complete(&self, waits: &WaitIndex, req: &SvcRequest, reply: SvcReply) {
        {
            let mut g = lock_unpoisoned(&self.inner);
            if let Some(pos) = g.in_flight.iter().position(|f| f.call_id == req.call_id) {
                g.in_flight.swap_remove(pos);
            }
        }
        let reason = match reply {
            SvcReply::Ok(_) | SvcReply::CloneCaller { .. } | SvcReply::WaitTwin { .. } => {
                WakeReason::Ready
            }
            SvcReply::Err(_) | SvcReply::Trapped(_) => WakeReason::Revoked,
        };
        req.reply.set(reply);
        req.reply_waits
            .as_deref()
            .unwrap_or(waits)
            .notify_all(WaitKey::Object(req.reply_waitable), reason);
    }

    /// Close this serve queue on server domain termination (Invariant 6: death-is-revocation).
    ///
    /// Fails every queued and in-flight request with `-EBADF` (`CAP_REVOKED`) and wakes every
    /// parked caller and `svc.wait` waiter. Idempotent.
    pub fn close(&self, waits: &WaitIndex) {
        let (queued, in_flight, notifier) = {
            let mut g = lock_unpoisoned(&self.inner);
            if g.closed {
                return;
            }
            g.closed = true;
            let queued: Vec<SvcRequest> = g.queue.drain(..).collect();
            let in_flight: Vec<InFlight> = std::mem::take(&mut g.in_flight);
            let notifier = g.notifier.take();
            (queued, in_flight, notifier)
        };
        for req in queued {
            req.reply.set(SvcReply::Err(temen_ir::errno::EBADF));
            req.reply_waits
                .as_deref()
                .unwrap_or(waits)
                .notify_all(WaitKey::Object(req.reply_waitable), WakeReason::Revoked);
        }
        for flight in in_flight {
            flight.reply.set(SvcReply::Err(temen_ir::errno::EBADF));
            flight
                .reply_waits
                .as_deref()
                .unwrap_or(waits)
                .notify_all(WaitKey::Object(flight.reply_waitable), WakeReason::Revoked);
        }
        waits.notify_all(WaitKey::Object(self.inbox_waitable), WakeReason::Revoked);
        if let Some(n) = notifier {
            n.notify(waits);
        }
    }
}

#[cfg(all(test, not(any(loom, shuttle))))]
mod tests {
    use super::*;
    use crate::types::{ContextId, ContextKind, DomainId};
    use crate::wait::{RegisteredPark, WaiterSpec};

    #[test]
    fn enqueue_pop_complete_and_capacity_limit() {
        let waits = WaitIndex::default();
        let q = ServeQueue::new(WaitableId(100));

        let (cid, slot) = q
            .enqueue(&waits, 0, 2, vec![10, 20], WaitableId(200))
            .unwrap();
        assert_eq!(cid, CallId(1));
        assert!(slot.is_pending());

        let req = q.try_pop().unwrap().expect("request queued");
        assert_eq!(req.call_id, cid);
        assert_eq!(req.export_idx, 0);
        assert_eq!(req.op, 2);
        assert_eq!(req.args, vec![10, 20]);

        q.complete(&waits, &req, SvcReply::Ok(vec![30]));
        assert!(!slot.is_pending());
        assert_eq!(slot.take(), Some(SvcReply::Ok(vec![30])));

        // Fill queue to SVC_QUEUE_CAP and verify backpressure (-EAGAIN).
        for i in 0..SVC_QUEUE_CAP {
            q.enqueue(&waits, 0, 0, vec![i as i64], WaitableId(300 + i as u64))
                .unwrap();
        }
        assert_eq!(
            q.enqueue(&waits, 0, 0, vec![], WaitableId(999)).err(),
            Some(temen_ir::errno::EAGAIN)
        );

        // Popping requests into `in_flight` does NOT open queue slots until they complete (#2964).
        let popped = q.try_pop().unwrap().expect("queued");
        assert_eq!(
            q.enqueue(&waits, 0, 0, vec![], WaitableId(999)).err(),
            Some(temen_ir::errno::EAGAIN)
        );
        q.complete(&waits, &popped, SvcReply::Ok(vec![0]));
        q.enqueue(&waits, 0, 0, vec![42], WaitableId(999)).unwrap();
    }

    #[test]
    fn close_revokes_queued_and_in_flight_callers_with_ebadf() {
        let waits = WaitIndex::default();
        let q = ServeQueue::new(WaitableId(100));

        let (_, slot_inflight) = q.enqueue(&waits, 0, 0, vec![], WaitableId(201)).unwrap();
        let (_, slot_queued) = q.enqueue(&waits, 0, 1, vec![], WaitableId(202)).unwrap();

        // Pop the first request so it is in-flight; leave the second queued.
        let _inflight = q.try_pop().unwrap().unwrap();

        let caller_spec = WaiterSpec {
            domain: DomainId(1),
            ctx: ContextId(0),
            kind: ContextKind::Root,
            interruptible: true,
        };
        let w1 = match waits.register_object(WaitKey::Object(WaitableId(201)), caller_spec, || {
            slot_inflight.is_pending()
        }) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => panic!("expected parked"),
        };
        let w2 = match waits.register_object(WaitKey::Object(WaitableId(202)), caller_spec, || {
            slot_queued.is_pending()
        }) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => panic!("expected parked"),
        };

        q.close(&waits);
        assert_eq!(w1.poll(), Some(WakeReason::Revoked));
        assert_eq!(w2.poll(), Some(WakeReason::Revoked));
        assert_eq!(
            slot_inflight.take(),
            Some(SvcReply::Err(temen_ir::errno::EBADF))
        );
        assert_eq!(
            slot_queued.take(),
            Some(SvcReply::Err(temen_ir::errno::EBADF))
        );
        assert_eq!(
            q.enqueue(&waits, 0, 0, vec![], WaitableId(203)).err(),
            Some(temen_ir::errno::EBADF)
        );
    }

    #[test]
    fn unregister_last_client_wakes_inbox_and_marks_all_clients_gone() {
        let waits = WaitIndex::default();
        let inbox = WaitableId(400);
        let q = ServeQueue::new(inbox);

        // Before any client is registered, server may wait for future clients.
        assert!(!q.all_clients_gone());
        assert!(q.should_wait_inbox());

        q.register_client();
        q.register_client();
        assert!(!q.all_clients_gone());
        assert!(q.should_wait_inbox());

        let server_spec = WaiterSpec {
            domain: DomainId(0),
            ctx: ContextId(0),
            kind: ContextKind::Root,
            interruptible: true,
        };
        let slot = match waits.register_object(WaitKey::Object(inbox), server_spec, || {
            q.should_wait_inbox()
        }) {
            RegisteredPark::Parked { slot, .. } => slot,
            _ => panic!("expected parked server"),
        };

        // Dropping the first of two clients keeps the server parked.
        q.unregister_client(&waits);
        assert_eq!(slot.poll(), None);
        assert!(!q.all_clients_gone());
        assert!(q.should_wait_inbox());

        // Dropping the last client wakes the server and prevents re-parking.
        q.unregister_client(&waits);
        assert_eq!(slot.poll(), Some(WakeReason::Ready));
        assert!(q.all_clients_gone());
        assert!(!q.should_wait_inbox());
    }

    #[test]
    fn svc_notifier_fires_on_enqueue_pending_client_gone_and_close() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingNotifier(AtomicUsize);
        impl SvcNotifier for CountingNotifier {
            fn notify(&self, _waits: &WaitIndex) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let waits = WaitIndex::default();
        let q = ServeQueue::new(WaitableId(500));
        let n = Arc::new(CountingNotifier(AtomicUsize::new(0)));

        // Register on empty queue: does not fire yet.
        q.set_notifier(&waits, Some(Arc::clone(&n) as Arc<dyn SvcNotifier>));
        assert!(q.has_notifier());
        assert_eq!(n.0.load(Ordering::SeqCst), 0);

        // Enqueue fires notifier once.
        let (_, _) = q.enqueue(&waits, 0, 1, vec![7], WaitableId(501)).unwrap();
        assert_eq!(n.0.load(Ordering::SeqCst), 1);

        // Re-registering while queue is non-empty fires immediately (no lost wake).
        let n2 = Arc::new(CountingNotifier(AtomicUsize::new(0)));
        q.set_notifier(&waits, Some(Arc::clone(&n2) as Arc<dyn SvcNotifier>));
        assert_eq!(n2.0.load(Ordering::SeqCst), 1);

        // Drain queue, then notify_client_gone fires n2.
        let req = q.try_pop().unwrap().unwrap();
        q.complete(&waits, &req, SvcReply::Ok(vec![0]));
        q.notify_client_gone(&waits);
        assert_eq!(n2.0.load(Ordering::SeqCst), 2);
        assert!(q.take_client_gone());

        // Clearing disables notifications.
        q.set_notifier(&waits, None);
        assert!(!q.has_notifier());
        let (_, _) = q.enqueue(&waits, 0, 2, vec![], WaitableId(502)).unwrap();
        assert_eq!(n2.0.load(Ordering::SeqCst), 2);

        // Close fires and clears registered notifier.
        let req2 = q.try_pop().unwrap().unwrap();
        q.complete(&waits, &req2, SvcReply::Ok(vec![0]));
        q.set_notifier(&waits, Some(Arc::clone(&n2) as Arc<dyn SvcNotifier>));
        assert_eq!(n2.0.load(Ordering::SeqCst), 2);
        q.close(&waits);
        assert_eq!(n2.0.load(Ordering::SeqCst), 3);
        assert!(!q.has_notifier());
    }
}
