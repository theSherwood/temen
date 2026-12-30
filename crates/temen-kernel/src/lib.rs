//! The passive, engine-agnostic runtime kernel (`#3187` / `#3194`).
//!
//! `temen-kernel` sits below every execution engine (`temen-bytecode`, `temen-jit`,
//! `temen-wasm-jit`, `OpOracle`) and above `temen-ir` only. It is `#![forbid(unsafe_code)]`,
//! wasm32/wasm64-clean, Miri-testable, and Loom-verified from commit 1.
//!
//! ## Six orthogonal primitives
//! 1. **Domain** ([`Domain`], [`DomainControl`]) — one isolation boundary, one window, one
//!    lifetime (Invariant 6), one shared safepoint poll word (`poll_flags`), and one
//!    `multi_carrier` fast-path latch (Decision 21).
//! 2. **Context** ([`Context`], [`ContextKind`], [`ContextState`]) — uniform runnable stack
//!    for `Root`, `Thread`, `GuestFiber`, and `ServeHandler`.
//! 3. **Carrier** ([`CarrierId`], [`FuelCell`]) — execution vehicle (OS thread or cooperative
//!    pump) that owns active fuel metering (Decision 30).
//! 4. **WaitIndex** ([`WaitIndex`], [`WaitKey`], [`WakeReason`], [`ParkDecision`]) — unified
//!    waiter table with lock-free per-stripe futex counts (`#2989`), last-sleeper deadlock settle
//!    (`#2967`), and non-blocking `GuestFiber` `YieldFiber` hand-off (`FIBER_PARKED`, status 2).
//! 5. **Budget** ([`BudgetTree`], [`BudgetId`], [`Limits`]) — 3-dimension durable ceiling tree
//!    (`mem`, `fuel`, `tasks`) plus D66 parallelism `lanes` (Invariant 3).
//! 6. **LifecycleHooks** ([`LifecycleHooks`]) — 4 OS-neutral hooks replacing personality-specific
//!    substrate state (Invariant 4 / 12).

#![forbid(unsafe_code)]

pub mod budget;
pub mod domain;
pub mod mem;
pub mod serve;
pub mod sync;
pub mod trust;
pub mod types;
pub mod wait;

#[cfg(all(test, loom))]
mod loom_tests;
#[cfg(all(test, shuttle, not(loom)))]
mod shuttle_tests;

pub use budget::{
    maps_pool, pool_workers, BudgetId, BudgetRef, BudgetSnapshot, BudgetTree, CapAlloc, CapPool,
    HostBuffer, HostCharge, LaneGuard, Limits, Pool, DEFAULT_CHANNEL, DEFAULT_FUEL, DEFAULT_MEM,
    DEFAULT_SPAWN, MAPS_IN_USE, MAPS_PER_DOMAIN, MAPS_PER_VCPU, OFFLOAD_POOL_THREADS, TABLE_ENTRY,
};
pub use domain::{
    pack_fiber_handle, unpack_fiber_handle, ContextMeta, Domain, DomainControl,
    DomainTableSnapshot, FiberPoll, FiberResumeClaim, FiberSlotState, HandleSlot, LateHooks,
    NoopLifecycleHooks,
};
pub use mem::{
    va_reservation_insert, va_reservation_overlaps, va_reservation_remove, BackedRun, GuestMem,
    HostMemCaps, PageProt, PageRun, ProtTable, SharedBacking, SliceGuestMem, VaReservation,
    MAX_VA_RESERVATIONS,
};
pub use serve::{
    HandoffWaitGuard, HandoffWaitToken, QueuedSvcReqSnapshot, ServeQueue, SvcNotifier, SvcReply,
    SvcReplySlot, SvcRequest, HANDOFF_WAKE_BOUND, SVC_QUEUE_CAP,
};
pub use sync::{EpochLock, EpochMutGuard, EpochReadGuard};
pub use temen_ir::Value;
pub use trust::{
    is_valid_trust_path, TrustLabel, TrustPattern, TrustSet, MAX_TRUST_LIST_BYTES,
    MAX_TRUST_PATH_LEN, MAX_TRUST_PATTERNS,
};
pub use types::{
    Attestation, CallId, CapOutcome, CarrierId, ContextExit, ContextId, ContextKind, ContextState,
    DomainId, FuelCell, KernelOps, LifecycleHooks, MemSpaceId, ParkDecision, PollAction, PollFlags,
    Step, Trap, TypeId, WaitKey, WaitableId, WakeReason, YieldReason, ERRNO_EBADF, FIBER_PARKED,
    FIBER_RETURNED, FIBER_SUSPENDED, MAX_CAP_ARGS, MAX_SIG_HANDLER_NEST, WAIT_NOT_EQUAL, WAIT_OK,
    WAIT_TIMED_OUT,
};
pub use wait::{NotifyAndPark, WaitIndex, WaitSlot, WaiterSpec, STRIPES};
