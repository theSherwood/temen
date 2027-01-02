//! Stage 2b (`#3201`): Unified powerbox, §14 detached children, animated library offers
//! (`OFFER_TRANSPORT.md`), and live-callee serving (`svc.poll` / `svc.wait`).
//!
//! One `#![forbid(unsafe_code)]` dispatch path serves ALL execution engines (`Engine::Bytecode`
//! Cooperative & Parallel, and `Engine::Cranelift`) per Invariant 15. Reuses
//! `temen_ir::handles::Table` for generational handle tracking on both capabilities and children.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

use temen_bytecode::ExecState;
use temen_encode::decode_module as decode_ir;
use temen_ir::handles::{Named, Table};
use temen_ir::{
    attest_op, cap_id, errno, self_op, FuncType, ImplExport, Import, ImportMode, ImportShape,
    SpawnRec, TypeEntry, ValType, CAP_ATTEST_TYPE_ID, CAP_DYN_TYPE_ID, CAP_IMPORT_ATTACH_TYPE_ID,
    CAP_IMPORT_TYPE_ID, CAP_SELF_TYPE_ID, GRANT_SERVE_LIVE_TAG, SPAWN_REC_LEN,
};
use temen_kernel::trust::{is_valid_trust_path, TrustLabel, TrustPattern, TrustSet};
use temen_kernel::{
    Attestation, BudgetId, BudgetRef, BudgetTree, CapOutcome, CarrierId, ContextExit, ContextId,
    ContextKind, Domain, DomainId, FuelCell, GuestMem, HostMemCaps, LaneGuard, LateHooks, Limits,
    MemSpaceId, PageProt, ServeQueue, SharedBacking, SvcNotifier, SvcReply, SvcReplySlot,
    SvcRequest, Trap, WaitIndex, WaitKey, WaitableId, WaiterSpec, WakeReason,
};

use crate::driver::{
    run_inline_func, spawn_child_domain, DomainImage, DomainWorld, InlineOutcome, InlineParkKind,
};
use crate::jit::{
    compile_unit_for_engine, unit_uses_ref_func, validate_and_link_unit, write_data_image,
    JitDurableMode, JitGrantConfig, RuntimeJitUnit,
};
use crate::mem::BytecodeMem;
use crate::pic_link::{CompiledLibrary, LinkedProgram};
use crate::region::{
    PipeEndHandle, PipeState, RegionPostLease, RuntimeSharedRegion, DEFAULT_PIPE_CAP,
};
use crate::{
    compile_bytecode, BuildError, CapHandler, CapResult, CloneDomainPlan, Engine, ExecImageSource,
    ReplaceImagePlan, RunConfig, RunMode, SpawnProcessPlan,
};

/// Bounded spawn grant record count & name length (matching `temen-interp` `#2349`).
pub const MAX_SPAWN_GRANTS: u64 = temen_ir::handles::SLOTS as u64;
pub const MAX_GRANT_NAME: usize = 256;
/// Sentinel handle in an op-17 spawn grant record that intentionally leaves an import (or trailing-`*`
/// prefix) unbound (`VM_EMPTY`, #2219): satisfies strict manifest binding while leaving the slot empty
/// so calling it traps `CapFault`.
pub use temen_ir::GRANT_EMPTY;

/// Base ID for structurally interned interface types (D59, `#3263`). `cap_id::GUEST_IMPL_BASE`
/// (`0x1000_0000`) itself is reserved as the generic dynamic-dispatch id for `__vm_host_call` and
/// un-vtabled host capabilities; interned interfaces (both host `HostVtable` and guest offers)
/// receive canonical IDs starting at `GUEST_IMPL_BASE + 1`.
const IFACE_ID_BASE: u32 = cap_id::GUEST_IMPL_BASE + 1;

/// High-bit namespace reserved for `temen-runtime`-owned waitables (`ChildExit`, `ServeInbox`,
/// `ServeReply`, `FutexEq`, `BlockingJob`, `Pipe`) so they cannot collide with embedder
/// `CapHandler` `WaitableId`s.
const RUNTIME_WAITABLE_BASE: u64 = 1u64 << 62;

/// Compact outcome of [`dispatch_cap_call`] (`<= 24` bytes), avoiding 80-byte `CapResult` stack
/// copies and drop glue on hot capability calls across both `Engine::Cranelift` and
/// `Engine::Bytecode` (`#2954`, Invariant 15).
pub(crate) enum DispatchOutcome {
    /// Ready reply already written into the caller's `out` slice (`0..out.len()`).
    Ready,
    /// Synchronous capability trap.
    Trap(Trap),
    /// Lock-free Cranelift `Jit.invoke` cache hit (zero locks, zero `Arc` clones).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    InvokeJitFast {
        tramp: usize,
        got: temen_jit::kernel_engine::KernelGotHandle,
    },
    /// Cold outcome (`Park`, `ReplaceImage`, `CloneDomain`, `SpawnProcess`, `InvokeJitUnit`,
    /// `CloneCaller`, or `Ready` with `nresults > out.len()`).
    Slow(Box<SlowDispatchOutcome>),
}

const _: () = assert!(std::mem::size_of::<DispatchOutcome>() <= 24);

/// Cold / boxed outcome returned via [`DispatchOutcome::Slow`].
pub(crate) enum SlowDispatchOutcome {
    Result(CapResult),
    InvokeJitUnit {
        unit: Arc<RuntimeJitUnit>,
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        got: temen_jit::kernel_engine::KernelGotHandle,
    },
    CloneCaller {
        server: DomainId,
        twin_domain: DomainId,
        reply_orig: Option<i64>,
        reply_twin: i64,
    },
}

/// Concurrency admission policy for an animated library offer (`OFFER_TRANSPORT.md`, D58/7.4).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OfferPolicy {
    /// Run-to-park atomicity: admissions are serialized via a `busy` gate; a concurrent caller
    /// while a handler is actively running receives `-EAGAIN`.
    Single,
    /// Concurrent admission with no gate; the provider synchronizes its own window with atomics /
    /// futexes.
    Threaded,
}

/// Initial capability grant configured on [`RunConfig::initial_grants`].
#[derive(Clone)]
pub struct InitialGrant {
    pub name: String,
    pub kind: GrantKind,
}

/// Kind of capability granted into a domain's powerbox.
#[derive(Clone)]
pub enum GrantKind {
    /// §14 child spawner (`cap_id::INSTANTIATOR`).
    Instantiator,
    /// Runtime module decoder/verifier/compiler (`cap_id::MODULE_LOADER`).
    ModuleLoader,
    /// Pre-compiled verified module (`cap_id::MODULE`).
    Module(Engine),
    /// Pre-compiled verified module explicitly NOT attested freezable for durable detached spawn
    /// (e.g. a domain's own `"child"` image, `#2864`).
    NonDurableModule(Engine),
    /// Stage 4 compile-once PIC shared library (`cap_id::CODE`, `#3273`): immutable, domain-
    /// independent compiled code re-grantable down the §14 child tree and linkable via
    /// `Jit.link_library` / `Jit.invoke` / `Jit.install` with per-domain GOTs and zero recompilation.
    CompiledLibrary(CompiledLibrary),
    /// Stage 4 compile-once PIC linked program (`cap_id::CODE`, `#3331`): spawnable as confined
    /// §14 child domains sharing compiled library code across sibling children.
    LinkedProgram(Arc<LinkedProgram>),
    /// Explicit budget handle (`cap_id::BUDGET`).
    Budget(BudgetId),
    /// Domain's own budget (`world.domain.budget`) without splitting a new child node (`#2001`).
    OwnBudget,
    /// Child budget split from the domain's budget at instantiation (`cap_id::BUDGET`).
    BudgetLimits(Limits),
    /// Linear-memory address-space authority (`cap_id::ADDRESS_SPACE`), optionally attenuated to
    /// `[base, base + size)`. Whole-window grant is `{ base: 0, size: u64::MAX }`.
    AddressSpace { base: u64, size: u64 },
    /// §13 shared-memory region (`cap_id::SHARED_REGION`, read-write handle).
    SharedRegion(Arc<RuntimeSharedRegion>),
    /// §13 shared-memory region attenuated to read-only (`cap_id::SHARED_REGION`, `#3272`).
    SharedRegionReadOnly(Arc<RuntimeSharedRegion>),
    /// §13 region-post doorbell (`cap_id::POST`, op 0 `signal` / op 1 `close`).
    RegionPost {
        region: Arc<RuntimeSharedRegion>,
        off: u32,
        badge: u64,
    },
    /// Attenuating freeze authority (`cap_id::FREEZE_AUTHORITY`, Invariant 14 R1).
    FreezeAuthority,
    /// Trust-delegation attester (`cap_id::ATTESTER`, `#3263`).
    Attester(TrustSet),
    /// Override the default host trust label of an inner grant (`#3263`).
    WithTrust {
        inner: Box<GrantKind>,
        trust: TrustLabel,
    },
    /// §22 Guest-JIT capability (`cap_id::JIT`, opt-in).
    Jit(JitGrantConfig),
    /// Host-precompiled §22 Guest-JIT code unit (`cap_id::CODE`) bound to the named
    /// [`GrantKind::Jit`] grant during root instantiation (verified + linked fail-closed).
    JitCode {
        jit_name: String,
        blob: Vec<u8>,
        symtab: Option<Vec<u8>>,
    },
    /// Pre-restored §22 Guest-JIT capability pointing directly at `table_idx` in
    /// `RunConfig::initial_jit_tables`.
    RestoredJit {
        table_idx: u32,
        config: JitGrantConfig,
    },
    /// Pre-restored §22 Guest-JIT code handle pointing directly at `(table_idx, unit_idx)` in
    /// `RunConfig::initial_jit_tables`.
    RestoredJitCode { table_idx: u32, unit_idx: u32 },
    /// Stateless pure guest offer (`OFFER_TRANSPORT.md` row 1): fresh empty world per call.
    PureOffer { engine: Engine, export_idx: u32 },
    /// Stateful caller-driven passive library offer (`OFFER_TRANSPORT.md` row 2, `#3375`):
    /// persistent passive `DomainWorld` served via a [`LiveOffer`] handle on the caller's Carrier
    /// with caller-pays fuel.
    PassiveOffer {
        engine: Engine,
        export_idx: u32,
        /// Overrides `ImplExport::threaded` if `Some`; `None` honors the module's declaration.
        policy: Option<OfferPolicy>,
        /// Optional budget ceiling for the provider's persistent window (clamped to root).
        limits: Option<Limits>,
    },
    /// Named host capability forwarded to `RunConfig::caps`.
    Host { type_id: u32, inner_handle: i32 },
    /// Named host capability carrying an op-ordered vtable `(op_names, op_sigs)` (e.g.
    /// `temen-posix`'s `cap_vtable()`) so any `__px_*`-linked module binds through the unified
    /// signature-checked `Powerbox::bind_imports` path across root, `execve`, and `pspawn`.
    HostVtable {
        type_id: u32,
        inner_handle: i32,
        vtable: Arc<(Vec<String>, Vec<FuncType>)>,
    },
    /// Universal B (`#2962`, `#2970`, `#3570`): grouped host interface paired with a
    /// `<slot>.msg` `SharedRegion` of `msg_size` bytes. Materialization mints the region, builds
    /// the handler via `make`, binds the domain's `CapPool`, and installs both `<slot>` and
    /// `<slot>.msg`. Fork and isolated child re-grants derive fresh regions and handlers from
    /// `make` automatically.
    HostVtableWithMsg {
        type_id: u32,
        vtable: Arc<(Vec<String>, Vec<FuncType>)>,
        msg_size: u64,
        make: HostMsgCapFactory,
    },
    /// Pre-granted core pipe end (`cap_id::STREAM`). Grants sharing the same `pipe_group` share
    /// one underlying [`PipeState`] bound to the runtime's [`WaitIndex`]; `cap == 0` uses
    /// `DEFAULT_PIPE_CAP`.
    PipeEnd {
        pipe_group: u64,
        is_write: bool,
        cap: usize,
    },
    /// Pre-constructed [`PipeEndHandle`] (e.g. an embedder-fed pipe whose other end lives outside
    /// the domain, marking the snapshot cut boundary).
    SharedPipeEnd(PipeEndHandle),
    /// Live-callee offer pointing at an already-running server domain's `impl_export` (`#3373`).
    LiveOffer(LiveOfferHandle),
}

/// Cloneable host-side handle referencing a running server domain's `impl_exports[export_idx]`
/// for granting via [`GrantKind::LiveOffer`] (including across separate runtimes / thawed cuts,
/// `#3373`).
#[derive(Clone)]
pub struct LiveOfferHandle {
    pub(crate) target: Arc<DomainWorld>,
    pub(crate) export_idx: u32,
}

/// Pure stateless guest offer (`OfferEntry.state = None` in `OFFER_TRANSPORT.md`).
pub struct PureOffer {
    pub engine: Engine,
    pub export_idx: u32,
    pub type_id: u32,
    pub ops: Vec<(String, FuncType)>,
    pub func_indices: Vec<u32>,
}

/// Caller-driven passive serving state attached to a passive [`DomainWorld`] (`#3375`).
///
/// A passive domain has no scheduler loop of its own: calls on any [`LiveOffer`] targeting it
/// execute directly on the caller's Carrier with caller-pays fuel, serialized by `busy` when
/// `policy == OfferPolicy::Single`. Trapping permanently terminates the target domain via
/// `finish_domain`, which revokes all [`LiveOffer`] handles pointing at it (Invariant #5).
pub(crate) struct PassiveServeState {
    pub policy: OfferPolicy,
    /// Admission gate for `OfferPolicy::Single` (`false` = idle / parked, `true` = actively running).
    pub busy: Arc<AtomicBool>,
}

/// Live-callee offer pointing at a domain's `impl_export` (`OFFER_TRANSPORT.md` rows 2 & 3).
///
/// When `target.passive` is `Some`, calls execute inline on the caller's Carrier with caller-pays
/// fuel (`GrantKind::PassiveOffer`, `#3375`); otherwise calls route through `target.serve` (or
/// inline for `inline_self` re-entrant self-calls `#2842`).
pub struct LiveOffer {
    pub target: Arc<DomainWorld>,
    pub export_idx: u32,
    pub type_id: u32,
    pub ops: Vec<(String, FuncType)>,
    pub func_indices: Vec<u32>,
    /// True only for `export.handle` self-export handles (re-entrant inline self-calls `#2842`);
    /// `false` for `child_offer` / `GRANT_SERVE_LIVE_TAG` / passive offers.
    pub inline_self: bool,
}

impl Drop for LiveOffer {
    fn drop(&mut self) {
        if self.target.passive.get().is_none() {
            self.target.serve.unregister_client(&self.target.waits);
        }
    }
}

/// Host-precompiled JIT unit staged before `DomainWorld` binds it to its named `Jit` grant.
/// Boxed inside [`CodeCap::StagedJit`] so this transient variant does not bloat [`CapKind`] on the
/// hot capability-dispatch path.
#[derive(Clone)]
pub struct StagedJitUnit {
    pub jit_name: String,
    pub blob: Vec<u8>,
    pub symtab: Option<Vec<u8>>,
}

/// Unified compiled-code backing for `cap_id::CODE` (`#3263` / `#1231`).
#[derive(Clone)]
pub enum CodeCap {
    /// Standalone compiled module (usable with `Instantiator.spawn`, `self.exec_module`, and
    /// `Jit.invoke`/`Jit.install` when preconditions hold).
    Module {
        engine: Engine,
        durable_attested: bool,
        /// `true` when minted by `ModuleLoader.from_bytes` so freeze carries verified IR bytes for
        /// thaw under a host-granted `ModuleLoader` (`#1682`).
        loader_minted: bool,
        /// RAII budget/VA/map charge for guest-compiled Cranelift code arenas (`#3006`).
        _code_lease: Option<Arc<crate::region::BudgetRefund>>,
    },
    /// Compiled unit bound to a domain-local `Jit` table (`world.jit.tables[table_idx]`).
    JitUnit { table_idx: u32, unit_idx: u32 },
    /// Host-precompiled JIT unit staged before `DomainWorld` binds it to its named `Jit` grant.
    StagedJit(Box<StagedJitUnit>),
    /// Stage 4 compile-once PIC shared library (`#3273`): read-only, domain-independent compiled
    /// code re-grantable down the §14 child tree and linkable into any child's `Jit` table.
    CompiledLibrary(CompiledLibrary),
    /// Stage 4 compile-once PIC linked program (`#3331`): immutable linked blueprint of shared
    /// [`CompiledLibrary`] code spawnable as confined §14 child domains with per-child GOTs and
    /// isolated linear memories, with zero per-child recompilation.
    LinkedProgram(Arc<LinkedProgram>),
}

/// One live entry in a domain's capability powerbox (`temen_ir::handles::Table<CapEntry>`).
#[derive(Clone)]
pub struct CapEntry {
    pub type_id: u32,
    pub label: Option<String>,
    pub kind: CapKind,
    /// Immutable trust provenance evaluated by `CAP_ATTEST` (`#3263`).
    pub trust: TrustLabel,
}

/// Factory constructing a Universal B host capability handler bound to a `<slot>.msg`
/// [`SharedBacking`] (`#2962`, `#2970`, `#3570`).
pub type HostMsgCapFactory =
    Arc<dyn Fn(Arc<dyn SharedBacking>) -> Arc<dyn CapHandler> + Send + Sync>;

/// Live `<slot>.msg` binding carried on `CapKind::Host` for Universal B host capabilities
/// (`#2970`, `#3570`). Calls dispatch directly to `handler` with `mem = None` (least privilege),
/// and fork / isolated child re-grants derive a fresh region and handler from `make`.
pub struct HostMsgBinding {
    pub region: Arc<RuntimeSharedRegion>,
    pub make: HostMsgCapFactory,
    pub handler: Arc<dyn CapHandler>,
}

#[derive(Clone)]
pub enum CapKind {
    Instantiator,
    /// Detached child's own exit authority (`cap_id::EXIT`, `#2755`): ends the calling domain and
    /// all of its threads cleanly with `ContextExit::Exited(code)` so parent `join` receives
    /// `(0, code)` without requiring the parent's own `exit` grant.
    DomainExit,
    ModuleLoader,
    Code(CodeCap),
    Budget(BudgetRef),
    AddressSpace {
        base: u64,
        size: u64,
    },
    SharedRegion {
        region: Arc<RuntimeSharedRegion>,
        writable: bool,
    },
    RegionPost {
        region: Arc<RuntimeSharedRegion>,
        off: u32,
        badge: u64,
        lease: RegionPostLease,
    },
    FreezeAuthority,
    Attester(TrustSet),
    Jit {
        /// Index into this domain's `DomainJitState::tables` (`u32::MAX` while staged before
        /// `DomainWorld` binds the table to the domain's memory size).
        table_idx: u32,
        config: JitGrantConfig,
    },
    PipeEnd(PipeEndHandle),
    PureOffer(Arc<PureOffer>),
    LiveOffer(Arc<LiveOffer>),
    /// Permanently revoked guest offer (dead/trapped `LiveOffer`, `#1681`).
    RevokedOffer(Arc<[(String, FuncType)]>),
    Host {
        type_id: u32,
        inner_handle: i32,
        vtable: Option<Arc<(Vec<String>, Vec<FuncType>)>>,
        /// Universal B (`#2970`, `#3570`): when `Some`, dispatches directly to `msg.handler`
        /// with `mem = None` and isolates `<slot>.msg` across fork and child re-grants.
        msg: Option<Arc<HostMsgBinding>>,
    },
    /// Dynamically minted host capability object (`CapResult::MintHostCap`, `#3330`), dispatched
    /// directly to its [`CapHandler`] and re-grantable down the grant graph.
    HostObj(Arc<dyn CapHandler>),
}

/// One live §14 child domain tracked in a parent's unified child/thread table.
#[derive(Clone)]
pub struct ChildEntry {
    pub world: Arc<DomainWorld>,
    pub join_waitable: WaitableId,
}

/// §2.2 demand-pager binding attached to a paged §14 child domain (`SpawnRec.pager != u32::MAX`).
/// Holds one `ServeQueue` client reference on the pager domain until the child's root returns
/// (or the child domain ends), so `svc.wait` on the pager returns `0` once no paged client can
/// fault (`#1217`, `#3166`).
pub(crate) struct PagerBinding {
    pub pager_world: Arc<DomainWorld>,
    pub export_idx: u32,
    client_registered: AtomicBool,
}

impl PagerBinding {
    pub(crate) fn new(pager_world: Arc<DomainWorld>, export_idx: u32) -> Self {
        pager_world.serve.register_client();
        Self {
            pager_world,
            export_idx,
            client_registered: AtomicBool::new(true),
        }
    }

    pub(crate) fn release_client(&self) {
        if self.client_registered.swap(false, Ordering::AcqRel) {
            self.pager_world
                .serve
                .unregister_client(&self.pager_world.waits);
            self.pager_world
                .serve
                .notify_client_gone(&self.pager_world.waits);
        }
    }
}

impl Drop for PagerBinding {
    fn drop(&mut self) {
        self.release_client();
    }
}

/// §2.2 pending page-supply sink registered on the pager domain before enqueuing a fault request.
/// Settled synchronously inside `run_serve_request` before delivering the reply so the pager
/// cannot overwrite its buffer before the page bytes are copied into the child window.
pub(crate) struct PageSink {
    pub child_world: Weak<DomainWorld>,
    pub page_base: u64,
    pub page_len: u64,
    pub page_off: u64,
}

impl PageSink {
    pub(crate) fn supply(self, value: i64, pager_mem: Option<&dyn GuestMem>) -> i64 {
        if value < 0 {
            return value;
        }
        let Some(child) = self.child_world.upgrade() else {
            return errno::EFAULT;
        };
        let Some(src) = (value as u64).checked_sub(self.page_off) else {
            return errno::EFAULT;
        };
        let Some(pm) = pager_mem else {
            return errno::EFAULT;
        };
        let len = self.page_len as usize;
        if len <= 4096 {
            let mut stack_buf = [0u8; 4096];
            let slice = &mut stack_buf[..len];
            if pm.read_bytes(src, slice).is_err() {
                return errno::EFAULT;
            }
            if child.supply_demand_page(self.page_base, slice) {
                return value;
            }
            return errno::EFAULT;
        }
        let mut buf = vec![0u8; len];
        if pm.read_bytes(src, &mut buf).is_err() {
            return errno::EFAULT;
        }
        if child.supply_demand_page(self.page_base, &buf) {
            value
        } else {
            errno::EFAULT
        }
    }
}

thread_local! {
    /// Per-carrier list of target [`ServeQueue`]s whose `#2852` direct-handoff wake was deferred
    /// (deduplicated by `Weak::ptr_eq`). Flushed before this carrier blocks, polls child exit, or
    /// exits so a server parked in `svc.wait` is never stranded.
    static DEFERRED_HANDOFFS: RefCell<Vec<Weak<ServeQueue>>> = const { RefCell::new(Vec::new()) };
}

fn record_deferred_handoff(queue: &Arc<ServeQueue>) {
    let weak = Arc::downgrade(queue);
    DEFERRED_HANDOFFS.with(|cell| {
        let mut list = cell.borrow_mut();
        if !list.iter().any(|w| Weak::ptr_eq(w, &weak)) {
            list.push(weak);
        }
    });
}

/// Flush all `#2852` deferred direct-handoff wakes accumulated by the current carrier thread.
///
/// Must be called before blocking on any waitable/doorbell, polling child status, or exiting a
/// carrier so servers whose `svc.wait` wake was deferred observe their served count promptly.
#[inline]
pub(crate) fn flush_carrier_deferred_handoffs(waits: &WaitIndex) {
    let has_any = DEFERRED_HANDOFFS.with(|cell| !cell.borrow().is_empty());
    if !has_any {
        return;
    }
    let pending = DEFERRED_HANDOFFS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    for w in pending {
        if let Some(q) = w.upgrade() {
            q.flush_handoff_wake(waits);
        }
    }
}

/// In-flight cross-domain live-offer call awaiting reply across a `CapOutcome::Park` re-execution.
pub(crate) enum PendingLiveCall {
    AwaitingReply {
        target_world: Arc<DomainWorld>,
        call_id: temen_kernel::CallId,
        reply_waitable: WaitableId,
        reply_slot: Arc<SvcReplySlot>,
    },
    WaitingTwin {
        server: DomainId,
        pid: i32,
        join_waitable: WaitableId,
    },
}

/// Active `ServeHandler` request tracked while executing so `self.clone_caller` / `self.reap`
/// can deliver the caller's reply early without double-replying on handler return, and freeze
/// can snapshot full cut-internal RPC metadata (`#3374`).
pub(crate) struct ActiveServeReq {
    pub export_idx: u32,
    pub op: u32,
    pub reply_waitable: WaitableId,
    pub reply_slot: Arc<SvcReplySlot>,
    pub caller_domain: Option<DomainId>,
    pub replied: bool,
}

/// Twin domain minted by a server's `self.clone_caller` (FORK.md §9.2) awaiting `self.reap`.
#[derive(Clone)]
pub(crate) enum ServeTwin {
    /// Pre-registered by `clone_caller` before the waking caller completes cloning.
    Pending { parent: Option<DomainId> },
    /// Cloned twin domain running (or finished, awaiting reap).
    Live {
        parent: Option<DomainId>,
        world: Arc<DomainWorld>,
        join_waitable: WaitableId,
    },
}

impl ServeTwin {
    pub(crate) fn parent(&self) -> Option<DomainId> {
        match self {
            ServeTwin::Pending { parent } | ServeTwin::Live { parent, .. } => *parent,
        }
    }
}

/// Paused passive-offer invocation handed back on mid-run park (`OfferParked`, Bytecode).
pub(crate) struct PendingPassiveCall {
    pub target: Arc<DomainWorld>,
    pub exec: ExecState,
    pub key: WaitKey,
    pub park_kind: InlineParkKind,
}

/// Deferred cooperative child task queued for `drive_cooperative` (single-threaded / wasm64-clean).
pub(crate) struct CoopSpawn {
    pub world: Arc<DomainWorld>,
    pub exec: ExecState,
    pub tls: i64,
    /// Present for fresh starts (§14 `spawn` and POSIX `pspawn`); `None` for mid-execution `fork`.
    pub entry: Option<(u32, Vec<i64>)>,
    /// True for §14 `spawn` (eligible for `TierUpConfig::modules` as well as `leaf`).
    pub is_child_spawn: bool,
    /// Present when queuing a sibling thread (e.g. thawed bytecode thread) rather than a domain root.
    pub thread_info: Option<(ContextId, u16)>,
}

/// Wait-predicate target registered with [`Runtime`] so `still_waiting(key)` prevents lost wakes
/// identically across `Engine::Bytecode` and `Engine::Cranelift`.
#[derive(Clone)]
pub(crate) enum WaitCheck {
    ChildJoinExit(Arc<DomainWorld>),
    ChildFreezeQuiesced(Arc<DomainWorld>),
    ThreadExit {
        world: Arc<DomainWorld>,
        handle: i32,
    },
    ServeInbox(Arc<ServeQueue>),
    ServeReply(Arc<SvcReplySlot>),
    PipeReadable(std::sync::Weak<PipeState>),
    PipeWritable(std::sync::Weak<PipeState>),
    FutexEq {
        world: std::sync::Weak<DomainWorld>,
        addr: u64,
        expected: i64,
        width64: bool,
    },
}

impl WaitCheck {
    pub(crate) fn still_waiting(&self) -> bool {
        match self {
            WaitCheck::ChildJoinExit(world) => world.child_join_exit().is_none(),
            WaitCheck::ChildFreezeQuiesced(world) => {
                let cf = world.child_freeze.lock().unwrap_or_else(|e| e.into_inner());
                cf.in_progress && !cf.quiesced && world.domain.terminal_exit().is_none()
            }
            WaitCheck::ThreadExit { world, handle } => world.is_thread_running(*handle),
            WaitCheck::ServeInbox(q) => q.should_wait_inbox(),
            WaitCheck::ServeReply(slot) => slot.is_pending(),
            WaitCheck::PipeReadable(p) => p.upgrade().is_some_and(|p| p.still_waiting_readable()),
            WaitCheck::PipeWritable(p) => p.upgrade().is_some_and(|p| p.still_waiting_writable()),
            WaitCheck::FutexEq {
                world,
                addr,
                expected,
                width64,
            } => world
                .upgrade()
                .is_some_and(|w| w.check_futex_eq(*addr, *expected, *width64)),
        }
    }
}

/// Canonical pre-seeded interface shapes for `cap_id::{STREAM, EXIT, CLOCK}` (`#3263`).
///
/// Pre-seeding these in [`IfaceInterner`] ensures that a guest domain offering a virtualized
/// `Stream`, `Exit`, or `Clock` receives the exact same `type_id` (`0`, `1`, `2`) as a host-provided
/// capability — eliminating any `type_id` root-vs-child leak while keeping `call.cap 0/1/2` stable.
fn builtin_iface_shapes() -> [(u32, Vec<(String, FuncType)>); 3] {
    [
        (
            cap_id::STREAM,
            vec![
                (
                    "read".to_string(),
                    FuncType {
                        params: vec![ValType::I64, ValType::I64],
                        results: vec![ValType::I64],
                    },
                ),
                (
                    "write".to_string(),
                    FuncType {
                        params: vec![ValType::I64, ValType::I64],
                        results: vec![ValType::I64],
                    },
                ),
                (
                    "close".to_string(),
                    FuncType {
                        params: vec![],
                        results: vec![ValType::I64],
                    },
                ),
            ],
        ),
        (
            cap_id::EXIT,
            vec![(
                "exit".to_string(),
                FuncType {
                    params: vec![ValType::I32],
                    results: vec![],
                },
            )],
        ),
        (
            cap_id::CLOCK,
            vec![(
                "now".to_string(),
                FuncType {
                    params: vec![],
                    results: vec![ValType::I64],
                },
            )],
        ),
    ]
}

/// Structural interface type interner shared across all domains in a [`Runtime`].
struct IfaceInterner {
    by_key: HashMap<Vec<(String, FuncType)>, u32>,
    builtins: [Vec<(String, FuncType)>; 3],
    by_id: Vec<Vec<(String, FuncType)>>,
}

impl Default for IfaceInterner {
    fn default() -> Self {
        let [(_, stream), (_, exit), (_, clock)] = builtin_iface_shapes();
        let mut by_key = HashMap::new();
        by_key.insert(stream.clone(), cap_id::STREAM);
        by_key.insert(exit.clone(), cap_id::EXIT);
        by_key.insert(clock.clone(), cap_id::CLOCK);
        Self {
            by_key,
            builtins: [stream, exit, clock],
            by_id: Vec::new(),
        }
    }
}

impl IfaceInterner {
    fn intern(&mut self, ops: &[(String, FuncType)]) -> u32 {
        if let Some(&id) = self.by_key.get(ops) {
            return id;
        }
        let id = IFACE_ID_BASE + self.by_id.len() as u32;
        let key = ops.to_vec();
        self.by_id.push(key.clone());
        self.by_key.insert(key, id);
        id
    }

    fn ops_for_id(&self, id: u32) -> Option<&[(String, FuncType)]> {
        if (id as usize) < self.builtins.len() {
            return Some(self.builtins[id as usize].as_slice());
        }
        let idx = id.checked_sub(IFACE_ID_BASE)? as usize;
        self.by_id.get(idx).map(Vec::as_slice)
    }
}

/// Structural interface coverage check (`req` covered by `prov`?): returns the op-index remap
/// `remap[consumer_op] = provider_op` when every required `(name, FuncType)` is present in `prov`.
pub fn coverage_remap(req: &[(String, FuncType)], prov: &[(String, FuncType)]) -> Option<Vec<u32>> {
    let mut remap = Vec::with_capacity(req.len());
    for (rname, rsig) in req {
        let pos = prov
            .iter()
            .position(|(pname, psig)| pname == rname && psig == rsig)?;
        remap.push(pos as u32);
    }
    Some(remap)
}

/// Shared multi-domain runtime backing a root domain and all its spawned children / providers.
pub struct Runtime {
    pub budgets: Arc<BudgetTree>,
    pub host_caps: Arc<HostMemCaps>,
    pub waits: Arc<WaitIndex>,
    pub mode: RunMode,
    external_wake: AtomicBool,
    domains: Arc<Mutex<HashMap<DomainId, Weak<Domain>>>>,
    worlds: Mutex<HashMap<DomainId, Weak<DomainWorld>>>,
    ifaces: Mutex<IfaceInterner>,
    next_domain: AtomicU32,
    next_pid: AtomicU32,
    next_waitable: AtomicU64,
    next_mem_space: AtomicU64,
    next_pipe_id: AtomicU64,
    pub(crate) coop_inbox: Mutex<VecDeque<CoopSpawn>>,
    coop_doorbell: Arc<(Mutex<(u64, u32)>, Condvar)>,
    wait_checks: Mutex<HashMap<WaitKey, WaitCheck>>,
    notes: Mutex<Vec<String>>,
    child_window: std::sync::OnceLock<crate::ChildWindowFactory>,
    child_window_contexts: AtomicU32,
    region_factory: std::sync::OnceLock<crate::RegionFactory>,
    code_cache: std::sync::OnceLock<Arc<crate::CodeCache>>,
    jit_wasm_emitter: std::sync::OnceLock<crate::JitWasmEmitter>,
    declared_caps: std::sync::OnceLock<Arc<crate::DeclaredCapHub>>,
    parallel_platform: std::sync::OnceLock<crate::ParallelPlatform>,
    parallel_tier: std::sync::OnceLock<crate::ParallelTier>,
    workers: std::sync::OnceLock<usize>,
    pump_signal: Mutex<Option<Arc<crate::parallel::PumpSignal>>>,
    parallel_programs: Mutex<ParallelProgramTable>,
    /// Run-wide packed `(live_carriers: u32) << 32 | (untimed_blocked_carriers: u32)` for
    /// linearizable cross-domain parallel deadlock detection (#1639 / #3214 / #3223).
    pub(crate) carrier_state: Arc<AtomicU64>,
    /// Monotonic sequence incremented whenever any untimed carrier wakes, detaches, spawns, or
    /// exits, closing the TOCTOU between observing `blocked >= live` and inspecting
    /// `has_in_flight_offloads()` (including ABA on `carrier_state`).
    pub(crate) carrier_wake_seq: Arc<AtomicU64>,
    pub(crate) has_deadline: AtomicBool,
    /// §10.2 direct handoff toggle shared across root and all §14 children (`#2490`).
    handoff: AtomicBool,
    /// Bounded timeout (milliseconds) for draining already-in-flight external `LiveOffer` RPCs
    /// during a `DrainingExternal` freeze barrier (`#3373`).
    freeze_drain_timeout_ms: AtomicU64,
    /// Optional injectable monotonic virtual clock for deterministic zero-sleep timer tests (#3381).
    virtual_clock: std::sync::OnceLock<Arc<VirtualClock>>,
    /// Optional monotonic wall-clock hook (`() -> u64` ns) for blocking Worker timed waits (#2576).
    wall_clock: std::sync::OnceLock<fn() -> u64>,
    /// Opt-in domain-tree and telemetry observer (`#3407`, `RunConfig::observe_domains`).
    observer: std::sync::OnceLock<Arc<crate::observe::DomainObserver>>,
    #[cfg(target_family = "wasm")]
    pub(crate) wasm_clock_ns: AtomicU64,
    process_threads: Mutex<Vec<(Option<DomainId>, crate::parallel::CarrierJoinHandle)>>,
}

/// Injectable monotonic virtual clock for deterministic, zero-wall-sleep timer/timeout testing
/// (`#3381`).
///
/// Share one `Arc<VirtualClock>` via [`crate::RunConfig::virtual_clock`] across a single run
/// (auto-advancing whenever all contexts are parked on timers) or across multiple cooperating
/// domains/machines (manual host-driven advancement via [`VirtualClock::advance_by`] /
/// [`VirtualClock::advance_to`]).
#[derive(Debug)]
pub struct VirtualClock {
    now_ns: AtomicU64,
    auto_advance: AtomicBool,
    waiters: std::sync::atomic::AtomicUsize,
    #[cfg(not(target_family = "wasm"))]
    waiter_observers: std::sync::atomic::AtomicUsize,
    gate: Mutex<()>,
    cv: std::sync::Condvar,
    #[cfg(not(target_family = "wasm"))]
    waiter_cv: std::sync::Condvar,
}

pub(crate) struct VirtualClockWaitGuard<'a> {
    clock: &'a VirtualClock,
}

impl Drop for VirtualClockWaitGuard<'_> {
    fn drop(&mut self) {
        self.clock.waiters.fetch_sub(1, Ordering::AcqRel);
    }
}

impl VirtualClock {
    /// Construct an auto-advancing virtual clock starting at `initial_ns`.
    pub fn new(initial_ns: u64) -> Arc<Self> {
        Arc::new(Self {
            now_ns: AtomicU64::new(initial_ns),
            auto_advance: AtomicBool::new(true),
            waiters: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(not(target_family = "wasm"))]
            waiter_observers: std::sync::atomic::AtomicUsize::new(0),
            gate: Mutex::new(()),
            cv: std::sync::Condvar::new(),
            #[cfg(not(target_family = "wasm"))]
            waiter_cv: std::sync::Condvar::new(),
        })
    }

    /// Construct a host-driven (non-auto-advancing) virtual clock starting at `initial_ns`.
    pub fn manual(initial_ns: u64) -> Arc<Self> {
        Arc::new(Self {
            now_ns: AtomicU64::new(initial_ns),
            auto_advance: AtomicBool::new(false),
            waiters: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(not(target_family = "wasm"))]
            waiter_observers: std::sync::atomic::AtomicUsize::new(0),
            gate: Mutex::new(()),
            cv: std::sync::Condvar::new(),
            #[cfg(not(target_family = "wasm"))]
            waiter_cv: std::sync::Condvar::new(),
        })
    }

    /// Current virtual timestamp in nanoseconds.
    #[inline]
    pub fn now_ns(&self) -> u64 {
        self.now_ns.load(Ordering::Acquire)
    }

    /// Number of runtime carriers currently blocked on a deadline against this virtual clock.
    #[inline]
    pub fn waiters(&self) -> usize {
        self.waiters.load(Ordering::Acquire)
    }

    /// Register one carrier as waiting on a deadline against this clock until the returned guard
    /// drops. Lock-free on the hot path unless a host driver is inside [`Self::wait_for_waiters`].
    pub(crate) fn enter_wait(&self) -> VirtualClockWaitGuard<'_> {
        self.waiters.fetch_add(1, Ordering::AcqRel);
        #[cfg(not(target_family = "wasm"))]
        if self.waiter_observers.load(Ordering::Acquire) > 0 {
            let _g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            self.waiter_cv.notify_all();
        }
        VirtualClockWaitGuard { clock: self }
    }

    /// Whether the runtime auto-advances this clock to the earliest pending deadline when idle.
    #[inline]
    pub fn auto_advance(&self) -> bool {
        self.auto_advance.load(Ordering::Acquire)
    }

    /// Toggle automatic idle deadline advancement.
    pub fn set_auto_advance(&self, on: bool) {
        self.auto_advance.store(on, Ordering::Release);
        let _g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }

    /// Advance the virtual clock by `delta_ns` nanoseconds, returning the new timestamp.
    pub fn advance_by(&self, delta_ns: u64) -> u64 {
        let _g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let next = self
            .now_ns
            .fetch_add(delta_ns, Ordering::AcqRel)
            .saturating_add(delta_ns);
        self.cv.notify_all();
        next
    }

    /// Monotonically advance the virtual clock to at least `abs_ns`, returning the resulting time.
    pub fn advance_to(&self, abs_ns: u64) -> u64 {
        let _g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let prev = self.now_ns.fetch_max(abs_ns, Ordering::AcqRel);
        let now = prev.max(abs_ns);
        self.cv.notify_all();
        now
    }

    /// Block until at least `min_waiters` carriers are waiting on deadlines against this clock, or
    /// `timeout` elapses. Lets host-driven test drivers advance a [`Self::manual`] clock
    /// deterministically without wall-clock sleeps.
    #[cfg(not(target_family = "wasm"))]
    pub fn wait_for_waiters(&self, min_waiters: usize, timeout: std::time::Duration) -> bool {
        struct ObserverGuard<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for ObserverGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.waiter_observers.fetch_add(1, Ordering::AcqRel);
        let _obs = ObserverGuard(&self.waiter_observers);
        let deadline = std::time::Instant::now() + timeout;
        let mut g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        while self.waiters.load(Ordering::Acquire) < min_waiters {
            let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return false;
            };
            let (ng, res) = self
                .waiter_cv
                .wait_timeout(g, rem)
                .unwrap_or_else(|e| e.into_inner());
            g = ng;
            if res.timed_out() && self.waiters.load(Ordering::Acquire) < min_waiters {
                return false;
            }
        }
        true
    }

    /// Block briefly until either the clock reaches `abs_ns` or `step_timeout` elapses so a
    /// waiting carrier can re-poll its [`temen_kernel::WaitSlot`].
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn wait_until_or_poll(&self, abs_ns: u64, step_timeout: std::time::Duration) {
        let g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        if self.now_ns.load(Ordering::Acquire) >= abs_ns {
            return;
        }
        self.waiters.fetch_add(1, Ordering::AcqRel);
        if self.waiter_observers.load(Ordering::Acquire) > 0 {
            self.waiter_cv.notify_all();
        }
        let _g = self.cv.wait_timeout(g, step_timeout);
        self.waiters.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Default)]
struct ParallelProgramTable {
    by_digest: HashMap<[u8; 32], u32>,
    /// Stage 4 PIC `LinkedProgram` domains carry per-domain GOTs (data/TLS bases), so each domain
    /// instance gets its own module slot (`#3557`, matching `CoopPump::register_linked_program_in`).
    by_linked_domain: HashMap<DomainId, u32>,
    emits: Vec<Option<Option<crate::ProgramEmit>>>,
}

static GLOBAL_REGION_ID: AtomicU64 = AtomicU64::new(1);
static GLOBAL_SHARED_MEM_SPACE: AtomicU64 = AtomicU64::new(1u64 << 48);

impl Runtime {
    pub fn new(limits: Limits, mode: RunMode) -> Arc<Runtime> {
        Self::new_with_external_wake(limits, mode, false)
    }

    pub fn new_with_external_wake(
        limits: Limits,
        mode: RunMode,
        external_wake: bool,
    ) -> Arc<Runtime> {
        Self::new_with_options(limits, mode, external_wake, None)
    }

    pub fn new_with_options(
        limits: Limits,
        mode: RunMode,
        external_wake: bool,
        max_mappings: Option<u64>,
    ) -> Arc<Runtime> {
        Self::new_with_budgets_and_caps(
            Arc::new(BudgetTree::new(limits)),
            mode,
            external_wake,
            max_mappings,
        )
    }

    pub fn new_with_budgets(
        budgets: Arc<BudgetTree>,
        mode: RunMode,
        external_wake: bool,
    ) -> Arc<Runtime> {
        Self::new_with_budgets_and_caps(budgets, mode, external_wake, None)
    }

    fn new_with_budgets_and_caps(
        budgets: Arc<BudgetTree>,
        mode: RunMode,
        external_wake: bool,
        max_mappings: Option<u64>,
    ) -> Arc<Runtime> {
        let domains: Arc<Mutex<HashMap<DomainId, Weak<Domain>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let coop_doorbell = Arc::new((Mutex::new((0u64, 0u32)), Condvar::new()));
        let carrier_state = Arc::new(AtomicU64::new(1u64 << 32));
        let carrier_wake_seq = Arc::new(AtomicU64::new(0));
        let doms_for_wake = Arc::clone(&domains);
        let bell_for_wake = Arc::clone(&coop_doorbell);
        let carriers_for_wake = Arc::clone(&carrier_state);
        let wake_seq_for_wake = Arc::clone(&carrier_wake_seq);
        let waits_weak: Arc<std::sync::OnceLock<Weak<WaitIndex>>> =
            Arc::new(std::sync::OnceLock::new());
        let waits_for_wake = Arc::clone(&waits_weak);
        let on_wake = Arc::new(move |spec: WaiterSpec, reason: WakeReason| {
            if spec.kind == ContextKind::GuestFiber {
                let dom = doms_for_wake
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&spec.domain)
                    .and_then(Weak::upgrade);
                if let Some(d) = dom {
                    if let Some(w) = waits_for_wake.get().and_then(Weak::upgrade) {
                        d.wake_fiber_by_ctx_with_waits(spec.ctx, reason, &w);
                    } else {
                        d.wake_fiber_by_ctx(spec.ctx, reason);
                    }
                }
            }
            let (lock, cv) = &*bell_for_wake;
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            state.0 = state.0.wrapping_add(1);
            let blocked = std::mem::take(&mut state.1);
            if blocked > 0 {
                wake_seq_for_wake.fetch_add(1, Ordering::SeqCst);
                carriers_for_wake.fetch_sub(u64::from(blocked), Ordering::SeqCst);
            }
            cv.notify_all();
        });
        let waits = Arc::new(WaitIndex::new(Some(on_wake)));
        let _ = waits_weak.set(Arc::downgrade(&waits));
        let host_caps = match max_mappings {
            Some(m) => Arc::new(HostMemCaps::new(m, u64::MAX)),
            None => Arc::new(HostMemCaps::default()),
        };
        Arc::new(Runtime {
            budgets,
            host_caps,
            waits,
            mode,
            external_wake: AtomicBool::new(external_wake),
            domains,
            worlds: Mutex::new(HashMap::new()),
            ifaces: Mutex::new(IfaceInterner::default()),
            next_domain: AtomicU32::new(0),
            next_pid: AtomicU32::new(2),
            next_waitable: AtomicU64::new(RUNTIME_WAITABLE_BASE),
            next_mem_space: AtomicU64::new(1),
            next_pipe_id: AtomicU64::new(1),
            coop_inbox: Mutex::new(VecDeque::new()),
            coop_doorbell,
            wait_checks: Mutex::new(HashMap::new()),
            notes: Mutex::new(Vec::new()),
            child_window: std::sync::OnceLock::new(),
            child_window_contexts: AtomicU32::new(1),
            region_factory: std::sync::OnceLock::new(),
            code_cache: std::sync::OnceLock::new(),
            jit_wasm_emitter: std::sync::OnceLock::new(),
            declared_caps: std::sync::OnceLock::new(),
            parallel_platform: std::sync::OnceLock::new(),
            parallel_tier: std::sync::OnceLock::new(),
            workers: std::sync::OnceLock::new(),
            pump_signal: Mutex::new(None),
            parallel_programs: Mutex::new(ParallelProgramTable::default()),
            carrier_state,
            carrier_wake_seq,
            has_deadline: AtomicBool::new(false),
            handoff: AtomicBool::new(true),
            freeze_drain_timeout_ms: AtomicU64::new(500),
            virtual_clock: std::sync::OnceLock::new(),
            wall_clock: std::sync::OnceLock::new(),
            observer: std::sync::OnceLock::new(),
            #[cfg(target_family = "wasm")]
            wasm_clock_ns: AtomicU64::new(0),
            process_threads: Mutex::new(Vec::new()),
        })
    }

    pub(crate) fn enable_observer(&self) {
        let _ = self
            .observer
            .get_or_init(crate::observe::DomainObserver::new);
    }

    #[inline]
    pub(crate) fn observer(&self) -> Option<&Arc<crate::observe::DomainObserver>> {
        self.observer.get()
    }

    /// Snapshot the opt-in [`crate::observe::DomainTreeReport`] for this runtime, if enabled via
    /// [`crate::RunConfig::observe_domains`] (`#3407`).
    pub fn domain_tree_report(&self) -> Option<crate::observe::DomainTreeReport> {
        self.observer.get().map(|obs| obs.snapshot(&self.budgets))
    }

    pub(crate) fn set_virtual_clock(&self, vc: Arc<VirtualClock>) {
        let _ = self.virtual_clock.set(vc);
    }

    pub(crate) fn set_wall_clock(&self, f: fn() -> u64) {
        let _ = self.wall_clock.set(f);
    }

    #[inline]
    pub(crate) fn wall_clock_fn(&self) -> Option<fn() -> u64> {
        self.parallel_platform
            .get()
            .map(|p| p.now_ns)
            .or_else(|| self.wall_clock.get().copied())
    }

    /// True when this runtime has a real blocking wall-clock source (`Instant` on native, or
    /// `wall_clock` / `parallel_platform` on `wasm32 +atomics`, `#2576`) and no `virtual_clock`.
    #[inline]
    pub(crate) fn has_blocking_wall_clock(&self) -> bool {
        if self.virtual_clock.get().is_some() {
            return false;
        }
        #[cfg(not(target_family = "wasm"))]
        {
            true
        }
        #[cfg(all(target_family = "wasm", target_feature = "atomics"))]
        {
            self.wall_clock.get().is_some() || self.parallel_platform.get().is_some()
        }
        #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
        {
            false
        }
    }

    #[inline]
    pub(crate) fn virtual_clock(&self) -> Option<&Arc<VirtualClock>> {
        self.virtual_clock.get()
    }

    pub(crate) fn set_handoff(&self, on: bool) {
        self.handoff.store(on, Ordering::Release);
    }

    #[inline]
    pub(crate) fn handoff(&self) -> bool {
        self.handoff.load(Ordering::Relaxed)
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn set_freeze_drain_timeout_ms(&self, ms: u64) {
        self.freeze_drain_timeout_ms.store(ms, Ordering::Release);
    }

    #[inline]
    pub(crate) fn freeze_drain_timeout_ms(&self) -> u64 {
        self.freeze_drain_timeout_ms.load(Ordering::Relaxed)
    }

    pub(crate) fn set_parallel_platform(&self, p: crate::ParallelPlatform) {
        let _ = self.parallel_platform.set(p);
    }

    pub(crate) fn set_parallel_tier(&self, tier: crate::ParallelTier) {
        let _ = self.parallel_tier.set(tier);
    }

    pub(crate) fn parallel_tier(&self) -> Option<&crate::ParallelTier> {
        self.parallel_tier.get()
    }

    pub(crate) fn set_workers(&self, n: usize) {
        let _ = self.workers.set(n);
    }

    pub(crate) fn workers(&self) -> Option<usize> {
        self.workers.get().copied()
    }

    #[inline]
    pub(crate) fn is_external_wake(&self) -> bool {
        self.external_wake.load(Ordering::Acquire)
    }

    pub(crate) fn set_external_wake(&self, enabled: bool) -> bool {
        self.external_wake.swap(enabled, Ordering::AcqRel)
    }

    pub(crate) fn set_pump_signal(&self, sig: Arc<crate::parallel::PumpSignal>) {
        *self.pump_signal.lock().unwrap_or_else(|e| e.into_inner()) = Some(sig);
    }

    pub(crate) fn clear_pump_signal(&self) {
        *self.pump_signal.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub(crate) fn notify_pump(&self) {
        let sig = self
            .pump_signal
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(sig) = sig {
            sig.notify();
        }
    }

    /// Register `world`'s bytecode module in the runtime's parallel program table (`0` for root,
    /// `>= 1` deduplicated by digest for children/execs).
    pub(crate) fn register_parallel_program(
        &self,
        world: &DomainWorld,
        is_root: bool,
    ) -> Option<(u32, [u8; 32], Arc<temen_ir::Module>)> {
        let img = world.image();
        #[allow(clippy::infallible_destructuring_match)]
        let code = match &img.engine {
            Engine::Bytecode(c) => c,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(_) => return None,
        };
        let m = code.source_module.clone()?;
        let digest = world.current_module_digest(code.module_digest, &m);
        let mut tbl = self
            .parallel_programs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if is_root {
            if tbl.emits.is_empty() {
                tbl.emits.push(None);
                tbl.by_digest.insert(digest, 0);
            }
            return Some((0, digest, m));
        }
        if let Some(&id) = tbl.by_digest.get(&digest) {
            return Some((id, digest, m));
        }
        if tbl.emits.is_empty() {
            tbl.emits.push(None);
        }
        let id = tbl.emits.len() as u32;
        tbl.emits.push(None);
        tbl.by_digest.insert(digest, id);
        Some((id, digest, m))
    }

    /// Query (and cache by program index) the [`crate::ProgramEmit`] for module `mod_id`
    /// (`0` for lazy root region fallback `#2589`, `>= 1` for granted child modules `#2248`).
    pub(crate) fn parallel_module_emit(
        &self,
        mod_id: u32,
        digest: [u8; 32],
        m: &temen_ir::Module,
    ) -> Option<crate::ProgramEmit> {
        let tier = self.parallel_tier()?;
        if mod_id == 0 && !tier.config.root.is_empty() {
            return Some(tier.config.root.clone());
        }
        {
            let tbl = self
                .parallel_programs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(Some(cached)) = tbl.emits.get(mod_id as usize) {
                return cached.clone();
            }
        }
        let emitter = if mod_id == 0 {
            tier.config.root_fallback.as_ref()?
        } else {
            tier.config.modules.as_ref()?
        };
        let offered = emitter(&crate::ModuleOffer {
            module: mod_id,
            image: m,
            digest,
        });
        let mut tbl = self
            .parallel_programs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = tbl.emits.get_mut(mod_id as usize) {
            return slot.get_or_insert(offered).clone();
        }
        offered
    }

    /// Register a Stage 4 PIC `LinkedProgram` domain in the parallel program table (`0` for root,
    /// per-`DomainId` slot `>= 1` for detached children since each domain carries its own GOT,
    /// `#3557`, matching `CoopPump::register_linked_program_in`).
    pub(crate) fn register_parallel_linked_program(
        &self,
        domain_id: DomainId,
        is_root: bool,
    ) -> u32 {
        let mut tbl = self
            .parallel_programs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if is_root {
            if tbl.emits.is_empty() {
                tbl.emits.push(None);
            }
            tbl.by_linked_domain.insert(domain_id, 0);
            return 0;
        }
        if let Some(&id) = tbl.by_linked_domain.get(&domain_id) {
            return id;
        }
        if tbl.emits.is_empty() {
            tbl.emits.push(None);
        }
        let id = tbl.emits.len() as u32;
        tbl.emits.push(None);
        tbl.by_linked_domain.insert(domain_id, id);
        id
    }

    /// Query (and cache by program index) the [`crate::ProgramEmit`] for a Stage 4 PIC
    /// `LinkedProgram` domain `mod_id` (`#3557`).
    pub(crate) fn parallel_linked_emit(
        &self,
        mod_id: u32,
        digest: [u8; 32],
        fn_table: &temen_bytecode::BytecodeFnTable,
        world: &DomainWorld,
    ) -> Option<crate::ProgramEmit> {
        let tier = self.parallel_tier()?;
        {
            let tbl = self
                .parallel_programs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(Some(cached)) = tbl.emits.get(mod_id as usize) {
                return cached.clone();
            }
        }
        let linked_emit = tier.config.linked.as_ref()?;
        let img = world.image();
        let pb = world.powerbox.lock_read();
        let import_sync = crate::tierup::import_sync_flags(&pb, world.caps.as_ref(), img.imports());
        let holds_jit = pb
            .caps
            .live()
            .any(|(_, e)| matches!(e.kind, crate::powerbox::CapKind::Jit { .. }));
        drop(pb);
        let offered = linked_emit(&crate::tierup::LinkedOffer {
            module: mod_id,
            digest,
            fn_table,
            merged_imports: img.imports(),
            merged_types: img.types(),
            holds_jit,
            import_sync,
        });
        let mut tbl = self
            .parallel_programs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = tbl.emits.get_mut(mod_id as usize) {
            return slot.get_or_insert(offered).clone();
        }
        offered
    }

    /// Cached root [`crate::ProgramEmit`] (module `0`), whether supplied eagerly in
    /// `TierUpConfig::root` or populated lazily via `TierUpConfig::root_fallback` (`#2589`).
    pub(crate) fn parallel_root_emit(&self) -> Option<crate::ProgramEmit> {
        let tier = self.parallel_tier()?;
        if !tier.config.root.is_empty() {
            return Some(tier.config.root.clone());
        }
        let tbl = self
            .parallel_programs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tbl.emits
            .first()
            .and_then(|s| s.as_ref())
            .and_then(|o| o.clone())
            .filter(|e| !e.is_empty())
    }

    pub(crate) fn set_child_window(&self, f: crate::ChildWindowFactory) {
        let _ = self.child_window.set(f);
    }

    pub(crate) fn child_window(&self) -> Option<&crate::ChildWindowFactory> {
        self.child_window.get()
    }

    pub(crate) fn set_child_window_contexts(&self, n: u32) {
        self.child_window_contexts
            .store(n.clamp(1, 64), Ordering::Relaxed);
    }

    pub(crate) fn child_window_contexts(&self) -> u32 {
        self.child_window_contexts.load(Ordering::Relaxed)
    }

    pub(crate) fn set_region_factory(&self, f: crate::RegionFactory) {
        let _ = self.region_factory.set(f);
    }

    pub(crate) fn region_factory(&self) -> Option<&crate::RegionFactory> {
        self.region_factory.get()
    }

    pub(crate) fn set_code_cache(&self, cache: Arc<crate::CodeCache>) {
        let _ = self.code_cache.set(cache);
    }

    pub(crate) fn code_cache(&self) -> &Arc<crate::CodeCache> {
        self.code_cache
            .get_or_init(|| Arc::new(crate::CodeCache::new()))
    }

    pub(crate) fn set_jit_wasm_emitter(&self, f: crate::JitWasmEmitter) {
        let _ = self.jit_wasm_emitter.set(f);
    }

    pub(crate) fn jit_wasm_emitter(&self) -> Option<&crate::JitWasmEmitter> {
        self.jit_wasm_emitter.get()
    }

    pub(crate) fn set_declared_caps(&self, hub: Arc<crate::DeclaredCapHub>) {
        let _ = self.declared_caps.set(hub);
    }

    pub(crate) fn declared_caps(&self) -> Option<&Arc<crate::DeclaredCapHub>> {
        self.declared_caps.get()
    }

    /// Settle a cross-domain parallel deadlock by finishing every live domain in this runtime
    /// with `Trap::ThreadFault` (waking every blocked carrier across root, children, and daemons).
    pub(crate) fn abort_all_domains_deadlock(&self) {
        let mut live: Vec<Arc<DomainWorld>> = {
            let map = self.worlds.lock().unwrap_or_else(|e| e.into_inner());
            map.values().filter_map(Weak::upgrade).collect()
        };
        live.sort_by_key(|w| w.domain.id.0);
        // Pass 1: mark every domain (starting with root) ended with `Trap::ThreadFault` BEFORE
        // waking any child's `join_waitable`, so a joining parent cannot wake and return the
        // child's trap as a normal value before its own domain sees `PollFlags::ENDED`.
        for w in &live {
            w.ctl.end(ContextExit::Trapped(Trap::ThreadFault));
        }
        for w in live {
            w.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
        }
    }

    pub(crate) fn has_domains(&self) -> bool {
        self.next_domain.load(Ordering::Acquire) > 0
    }

    pub(crate) fn record_note(&self, note: String) {
        self.notes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(note);
    }

    pub(crate) fn take_notes(&self) -> Vec<String> {
        std::mem::take(&mut *self.notes.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub(crate) fn register_world(&self, world: &Arc<DomainWorld>) {
        self.worlds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(world.domain.id, Arc::downgrade(world));
    }

    pub(crate) fn world_of(&self, id: DomainId) -> Option<Arc<DomainWorld>> {
        self.worlds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .and_then(Weak::upgrade)
    }

    pub(crate) fn has_in_flight_offloads(&self) -> bool {
        let live_worlds: Vec<Arc<DomainWorld>> = self
            .worlds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter_map(Weak::upgrade)
            .filter(|w| w.domain.terminal_exit().is_none())
            .collect();
        live_worlds
            .iter()
            .any(|w| w.caps.has_in_flight_for_domain(w.domain.id))
    }

    /// Snapshot the current cooperative doorbell generation before checking runnable/parked state.
    pub(crate) fn doorbell_epoch(&self) -> u64 {
        self.coop_doorbell
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
    }

    /// Block the cooperative Carrier until an external wake (`WaitIndex::notify`, `interrupt_parks`,
    /// `set_paused(false)`, `end`, `kill`) advances the doorbell past `seen_epoch`.
    pub(crate) fn wait_doorbell(&self, seen_epoch: u64) {
        flush_carrier_deferred_handoffs(&self.waits);
        let (lock, cv) = &*self.coop_doorbell;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        while state.0 == seen_epoch {
            state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Block a parallel carrier untimed on the cooperative doorbell while participating in
    /// linearizable last-sleeper deadlock detection via `carrier_state` + `carrier_wake_seq`
    /// (drained atomically inside `on_wake` before any waker returns).
    pub(crate) fn wait_doorbell_untimed_checked(
        &self,
        seen_epoch: u64,
        mut can_deadlock: impl FnMut() -> bool,
    ) -> Result<(), Trap> {
        flush_carrier_deferred_handoffs(&self.waits);
        let (lock, cv) = &*self.coop_doorbell;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 != seen_epoch {
            return Ok(());
        }
        state.1 = state.1.saturating_add(1);
        let cur = self.carrier_state.fetch_add(1, Ordering::SeqCst) + 1;
        let live = (cur >> 32) as u32;
        let blocked = cur as u32;
        if live > 0 && blocked >= live {
            loop {
                let seq1 = self.carrier_wake_seq.load(Ordering::SeqCst);
                let snap = self.carrier_state.load(Ordering::SeqCst);
                let s_live = (snap >> 32) as u32;
                let s_blocked = snap as u32;
                if state.0 != seen_epoch || s_live == 0 || s_blocked < s_live {
                    break;
                }
                if !can_deadlock() {
                    if self.is_external_wake() && !self.waits.has_pending_wakes() {
                        // All live carriers are parked waiting on an external event (e.g.
                        // `SIGCONT`, external offer, or `stdin`): stay blocked on `cv.wait`
                        // (preserving `blocked >= live`) and wake the embedder's `ParallelRun`
                        // pump so it observes `ParallelStep::Idle` instead of busy-spinning.
                        self.notify_pump();
                        break;
                    }
                    state.0 = state.0.wrapping_add(1);
                    let drained = std::mem::take(&mut state.1);
                    if drained > 0 {
                        self.carrier_wake_seq.fetch_add(1, Ordering::SeqCst);
                        self.carrier_state
                            .fetch_sub(u64::from(drained), Ordering::SeqCst);
                    }
                    cv.notify_all();
                    break;
                }
                let seq2 = self.carrier_wake_seq.load(Ordering::SeqCst);
                let snap2 = self.carrier_state.load(Ordering::SeqCst);
                if seq2 == seq1 && snap2 == snap && state.0 == seen_epoch {
                    state.1 = state.1.saturating_sub(1);
                    self.carrier_wake_seq.fetch_add(1, Ordering::SeqCst);
                    self.carrier_state.fetch_sub(1, Ordering::SeqCst);
                    drop(state);
                    self.abort_all_domains_deadlock();
                    return Err(Trap::ThreadFault);
                }
            }
        }
        while state.0 == seen_epoch {
            state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        Ok(())
    }

    /// Block the cooperative Carrier until either the doorbell advances past `seen_epoch` or
    /// `dur` elapses. On `wasm32 +atomics` (off the browser main thread, `#2576`), `Condvar::wait_timeout`
    /// lowers to `memory.atomic.wait32` with a relative nanosecond timeout without calling `Instant::now`.
    pub(crate) fn wait_doorbell_timeout(&self, seen_epoch: u64, dur: std::time::Duration) {
        flush_carrier_deferred_handoffs(&self.waits);
        #[cfg(any(not(target_family = "wasm"), target_feature = "atomics"))]
        {
            let (lock, cv) = &*self.coop_doorbell;
            let state = lock.lock().unwrap_or_else(|e| e.into_inner());
            if state.0 == seen_epoch {
                let _ = cv.wait_timeout(state, dur);
            }
        }
        #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
        {
            let _ = dur;
            self.wait_doorbell(seen_epoch);
        }
    }

    fn push_domain_thread_inner(
        &self,
        dom: Option<DomainId>,
        jh: crate::parallel::CarrierJoinHandle,
    ) {
        let finished: Vec<_> = {
            let mut g = self
                .process_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut done = Vec::new();
            let mut i = 0;
            while i < g.len() {
                if g[i].1.is_finished() {
                    done.push(g.swap_remove(i).1);
                } else {
                    i += 1;
                }
            }
            g.push((dom, jh));
            done
        };
        for h in finished {
            h.join();
        }
    }

    pub(crate) fn push_process_thread(&self, jh: crate::parallel::CarrierJoinHandle) {
        self.push_domain_thread_inner(None, jh);
    }

    pub(crate) fn push_child_domain_thread(
        &self,
        dom: DomainId,
        jh: crate::parallel::CarrierJoinHandle,
    ) {
        self.push_domain_thread_inner(Some(dom), jh);
    }

    /// Spawn a parallel carrier thread through [`ParallelPlatform`] if installed, otherwise via
    /// OS `std::thread::spawn` on native targets.
    pub(crate) fn spawn_carrier(
        &self,
        window: Option<crate::SpawnWindow>,
        f: impl FnOnce() + Send + 'static,
    ) -> Result<crate::parallel::CarrierJoinHandle, ()> {
        if let Some(p) = self.parallel_platform.get() {
            let pair = Arc::new((Mutex::new(false), Condvar::new()));
            let guard = crate::parallel::FlagJoinGuard::new(Arc::clone(&pair));
            let start: crate::parallel::ThreadStart = Box::new(move || {
                let _guard = guard;
                f();
            });
            (p.spawn)(start, window)?;
            return Ok(crate::parallel::CarrierJoinHandle::Flag(pair));
        }
        #[cfg(not(target_family = "wasm"))]
        {
            std::thread::Builder::new()
                .spawn(f)
                .map(crate::parallel::CarrierJoinHandle::Os)
                .map_err(|_| ())
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = (window, f);
            Err(())
        }
    }

    /// Compute a monotonic [`crate::driver::Deadline`] `ns` nanoseconds from now. Uses
    /// [`VirtualClock`] first when installed (`#3381`), then [`Self::wall_clock_fn`] (`ParallelPlatform`
    /// or `RunConfig::wall_clock`, `#2576`), falling back to `Instant::now()` on native and the
    /// virtual `wasm_clock_ns` on clockless `wasm32`.
    pub(crate) fn deadline_after(&self, ns: u64) -> crate::driver::Deadline {
        if let Some(vc) = self.virtual_clock.get() {
            return crate::driver::Deadline::ClockNs(vc.now_ns().saturating_add(ns));
        }
        if let Some(now_ns) = self.wall_clock_fn() {
            return crate::driver::Deadline::ClockNs(now_ns().saturating_add(ns));
        }
        #[cfg(not(target_family = "wasm"))]
        {
            crate::driver::Deadline::Instant(
                std::time::Instant::now() + std::time::Duration::from_nanos(ns),
            )
        }
        #[cfg(target_family = "wasm")]
        {
            crate::driver::Deadline::ClockNs(
                self.wasm_clock_ns
                    .load(Ordering::Relaxed)
                    .saturating_add(ns),
            )
        }
    }

    #[cfg(target_family = "wasm")]
    pub(crate) fn has_parallel_clock(&self) -> bool {
        self.parallel_platform.get().is_some()
    }

    #[cfg(target_family = "wasm")]
    pub(crate) fn advance_wasm_clock_to(&self, abs_ns: u64) {
        self.wasm_clock_ns.fetch_max(abs_ns, Ordering::Relaxed);
    }

    #[cfg(target_family = "wasm")]
    pub(crate) fn advance_wasm_clock_by(&self, delta_ns: u64) {
        self.wasm_clock_ns.fetch_add(delta_ns, Ordering::Relaxed);
    }

    /// True if `dl` has elapsed according to the active clock.
    pub(crate) fn deadline_expired(&self, dl: crate::driver::Deadline) -> bool {
        match dl {
            crate::driver::Deadline::ClockNs(abs) => {
                if let Some(vc) = self.virtual_clock.get() {
                    return vc.now_ns() >= abs;
                }
                if let Some(now_ns) = self.wall_clock_fn() {
                    return now_ns() >= abs;
                }
                #[cfg(target_family = "wasm")]
                {
                    self.wasm_clock_ns.load(Ordering::Relaxed) >= abs
                }
                #[cfg(not(target_family = "wasm"))]
                {
                    false
                }
            }
            #[cfg(not(target_family = "wasm"))]
            crate::driver::Deadline::Instant(t) => std::time::Instant::now() >= t,
        }
    }

    /// Remaining duration until `dl` (zero once elapsed).
    pub(crate) fn deadline_remaining(&self, dl: crate::driver::Deadline) -> std::time::Duration {
        match dl {
            crate::driver::Deadline::ClockNs(abs) => {
                if let Some(vc) = self.virtual_clock.get() {
                    return std::time::Duration::from_nanos(abs.saturating_sub(vc.now_ns()));
                }
                if let Some(now_ns) = self.wall_clock_fn() {
                    return std::time::Duration::from_nanos(abs.saturating_sub(now_ns()));
                }
                #[cfg(target_family = "wasm")]
                {
                    let now = self.wasm_clock_ns.load(Ordering::Relaxed);
                    std::time::Duration::from_nanos(abs.saturating_sub(now))
                }
                #[cfg(not(target_family = "wasm"))]
                {
                    std::time::Duration::ZERO
                }
            }
            #[cfg(not(target_family = "wasm"))]
            crate::driver::Deadline::Instant(t) => {
                t.saturating_duration_since(std::time::Instant::now())
            }
        }
    }

    /// Wait on `slot` until woken or `dl` elapses. When a [`VirtualClock`] is installed (#3381),
    /// avoids wall-clock sleeping: single-carrier auto-advancing runs jump directly to `dl`, while
    /// manual/multi-carrier runs poll until either `slot` wakes or `vc.now_ns() >= abs`.
    pub(crate) fn wait_slot_deadline(
        &self,
        slot: &temen_kernel::WaitSlot,
        dl: crate::driver::Deadline,
    ) -> Option<WakeReason> {
        if let (Some(vc), crate::driver::Deadline::ClockNs(abs)) = (self.virtual_clock.get(), dl) {
            flush_carrier_deferred_handoffs(&self.waits);
            let _wait_guard = vc.enter_wait();
            loop {
                if let Some(r) = slot.poll() {
                    return Some(r);
                }
                if vc.now_ns() >= abs {
                    return None;
                }
                if vc.auto_advance() {
                    let live = (self.carrier_state.load(Ordering::Acquire) >> 32) as u32;
                    if live <= 1 {
                        vc.advance_to(abs);
                        return slot.poll();
                    }
                }
                #[cfg(not(target_family = "wasm"))]
                if let Some(r) = slot.wait_timeout_blocking(std::time::Duration::from_millis(1)) {
                    return Some(r);
                }
                #[cfg(target_family = "wasm")]
                return slot.poll();
            }
        }
        let rem = self.deadline_remaining(dl);
        self.wait_slot_timeout(slot, rem)
    }

    /// Wait on `slot` with `timeout`, using [`Self::wall_clock_fn`] when configured so
    /// `wasm32 + atomics` never calls `std::time::Instant::now()`.
    pub(crate) fn wait_slot_timeout(
        &self,
        slot: &temen_kernel::WaitSlot,
        timeout: std::time::Duration,
    ) -> Option<WakeReason> {
        flush_carrier_deferred_handoffs(&self.waits);
        if let Some(now_ns) = self.wall_clock_fn() {
            return slot.wait_timeout_blocking_with_clock(timeout, now_ns);
        }
        #[cfg(not(target_family = "wasm"))]
        {
            slot.wait_timeout_blocking(timeout)
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = timeout;
            slot.poll()
        }
    }

    /// Terminate any remaining live domains in this runtime (called on root exit so orphaned
    /// background processes cannot outlive the root run or hang `join_process_threads`).
    pub(crate) fn shutdown_all_domains(&self) {
        let live: Vec<Arc<Domain>> = {
            let map = self.domains.lock().unwrap_or_else(|e| e.into_inner());
            map.values().filter_map(Weak::upgrade).collect()
        };
        for dom in live {
            if dom.terminal_exit().is_none() {
                let ctl = temen_kernel::DomainControl::new(dom, Arc::clone(&self.waits));
                ctl.kill();
            }
        }
    }

    /// Terminate any non-root active child domains in this runtime and refund their resources when
    /// a persistent session call returns while keeping `root_id` and its passive library domains
    /// (`GrantKind::PassiveOffer`, `#3375`) alive for subsequent calls.
    pub(crate) fn shutdown_child_domains(&self, root_id: DomainId) {
        let mut keep_ids: Vec<DomainId> = vec![root_id];
        let child_worlds: Vec<Arc<DomainWorld>> = {
            let map = self.worlds.lock().unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            for (&id, w) in map.iter() {
                if id == root_id {
                    continue;
                }
                if let Some(world) = Weak::upgrade(w) {
                    if world.passive.get().is_some() {
                        keep_ids.push(id);
                    } else {
                        out.push(world);
                    }
                }
            }
            out
        };
        for w in child_worlds {
            w.finish_domain(ContextExit::Trapped(Trap::Killed));
        }
        let live: Vec<Arc<Domain>> = {
            let map = self.domains.lock().unwrap_or_else(|e| e.into_inner());
            map.iter()
                .filter(|(&id, _)| !keep_ids.contains(&id))
                .filter_map(|(_, w)| Weak::upgrade(w))
                .collect()
        };
        for dom in live {
            if dom.terminal_exit().is_none() {
                let ctl = temen_kernel::DomainControl::new(dom, Arc::clone(&self.waits));
                ctl.kill();
            }
        }
        self.coop_inbox
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Non-blocking stop of every live domain with `Trap::OutOfFuel` (for `RunDoor::stop` on the
    /// browser main thread). Returns `false` if any internal lock was contended (caller retries).
    pub(crate) fn try_stop_all_domains(&self) -> bool {
        let mut all_done = true;
        let live_doms: Option<Vec<Arc<Domain>>> = match self.domains.try_lock() {
            Ok(map) => Some(map.values().filter_map(Weak::upgrade).collect()),
            Err(std::sync::TryLockError::Poisoned(p)) => {
                Some(p.into_inner().values().filter_map(Weak::upgrade).collect())
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                all_done = false;
                None
            }
        };
        if let Some(doms) = live_doms {
            for dom in doms {
                if dom
                    .try_record_terminal(ContextExit::Trapped(Trap::OutOfFuel))
                    .is_none()
                {
                    all_done = false;
                }
            }
        }
        if !self.waits.try_wake_all(WakeReason::Revoked) {
            all_done = false;
        }
        all_done
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) fn join_domain_thread(&self, dom: DomainId) -> bool {
        let matched: Vec<_> = {
            let mut g = self
                .process_threads
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::new();
            let mut i = 0;
            while i < g.len() {
                if g[i].0 == Some(dom) {
                    out.push(g.swap_remove(i).1);
                } else {
                    i += 1;
                }
            }
            out
        };
        let any = !matched.is_empty();
        for h in matched {
            h.join();
        }
        any
    }

    pub(crate) fn join_process_threads(&self) {
        self.join_process_threads_inner(true);
    }

    pub(crate) fn join_process_threads_preserve_fibers(&self) {
        self.join_process_threads_inner(false);
    }

    fn join_process_threads_inner(&self, clear_fibers: bool) {
        loop {
            let handles: Vec<_> = {
                let mut g = self
                    .process_threads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut *g)
            };
            let worlds: Vec<Arc<DomainWorld>> = {
                let map = self.worlds.lock().unwrap_or_else(|e| e.into_inner());
                map.values().filter_map(Weak::upgrade).collect()
            };
            let mut joined_any = !handles.is_empty();
            for (_, h) in handles {
                h.join();
            }
            for w in worlds {
                if w.join_all_os_threads_nonempty() {
                    joined_any = true;
                }
                if clear_fibers {
                    w.clear_fibers();
                }
            }
            if !joined_any {
                break;
            }
        }
    }

    pub fn alloc_domain_id(&self) -> DomainId {
        DomainId(self.next_domain.fetch_add(1, Ordering::Relaxed))
    }

    /// Allocate a monotonic process ID (`2, 3, ...`; root is `1`).
    pub fn alloc_pid(&self) -> i32 {
        self.next_pid.fetch_add(1, Ordering::Relaxed) as i32
    }

    pub fn alloc_waitable(&self) -> WaitableId {
        WaitableId(self.next_waitable.fetch_add(1, Ordering::Relaxed))
    }

    pub fn alloc_mem_space(&self) -> MemSpaceId {
        MemSpaceId(self.next_mem_space.fetch_add(1, Ordering::Relaxed))
    }

    /// Allocate a process-global monotonic `SharedRegion` ID so embedder-minted regions never
    /// collide with guest-minted regions across runtimes (R4 cut-closure + durable codec).
    pub fn alloc_region_id(&self) -> u64 {
        GLOBAL_REGION_ID.fetch_add(1, Ordering::Relaxed)
    }

    /// Allocate a process-global monotonic `MemSpaceId` for a `SharedRegion` (high bit space
    /// `>= 2^48`, disjoint from per-runtime domain `MemSpaceId`s).
    pub fn alloc_shared_mem_space(&self) -> MemSpaceId {
        MemSpaceId(GLOBAL_SHARED_MEM_SPACE.fetch_add(1, Ordering::Relaxed))
    }

    pub fn alloc_pipe_id(&self) -> u64 {
        self.next_pipe_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Allocate a fresh embedder-supplied §13 `SharedRegion` registered with a unique `region_id`
    /// and canonical `MemSpaceId`.
    pub fn alloc_shared_region(
        &self,
        len: u64,
        outside_writers: bool,
    ) -> Result<Arc<RuntimeSharedRegion>, i64> {
        let rid = self.alloc_region_id();
        let space = self.alloc_shared_mem_space();
        RuntimeSharedRegion::try_new_embedder(len, rid, space, outside_writers)
    }

    /// Allocate an embedder-supplied §13 `SharedRegion` seeded from `bytes` using the process-
    /// global `region_id` and `MemSpaceId` allocators (without requiring a live `Runtime`).
    pub fn new_shared_region_from_bytes(
        bytes: &[u8],
        outside_writers: bool,
    ) -> Result<Arc<RuntimeSharedRegion>, i64> {
        let rid = GLOBAL_REGION_ID.fetch_add(1, Ordering::Relaxed);
        let space = MemSpaceId(GLOBAL_SHARED_MEM_SPACE.fetch_add(1, Ordering::Relaxed));
        RuntimeSharedRegion::from_bytes(bytes, rid, space, outside_writers)
    }

    pub fn register_domain(&self, dom: &Arc<Domain>) {
        self.domains
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(dom.id, Arc::downgrade(dom));
    }

    pub fn unregister_domain(&self, id: DomainId) {
        self.domains
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id);
        self.worlds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id);
    }

    pub fn intern_iface(&self, ops: &[(String, FuncType)]) -> u32 {
        self.ifaces
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .intern(ops)
    }

    pub fn iface_ops(&self, id: u32) -> Option<Vec<(String, FuncType)>> {
        self.ifaces
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ops_for_id(id)
            .map(<[(String, FuncType)]>::to_vec)
    }

    pub(crate) fn register_wait_check(&self, key: WaitKey, check: WaitCheck) {
        self.wait_checks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, check);
    }

    pub(crate) fn unregister_wait_check(&self, key: WaitKey) {
        self.wait_checks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
    }

    pub(crate) fn still_waiting(&self, key: WaitKey) -> Option<bool> {
        let check = self
            .wait_checks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned();
        if let Some(c) = check {
            return Some(c.still_waiting());
        }
        // Any `WaitableId` in the runtime-owned high namespace that has already been unregistered
        // belonged to an ended child or closed/completed serve waitable — never wait on it and
        // never fall through to an embedder's `CapHandler::still_waiting`.
        if matches!(key, WaitKey::Object(w) if w.0 >= RUNTIME_WAITABLE_BASE) {
            return Some(false);
        }
        None
    }
}

/// Explicit per-slot manifest binding rule for embedders with custom `Imports` tables.
#[derive(Clone, Debug)]
pub enum ImportSlotRule {
    /// Bind manifest slot `i` to the capability registered under `grant_name` with explicit op `op`.
    NamedOp { grant_name: String, op: u32 },
    /// Declare manifest slot `i` as an empty `rebindable` template expecting `(type_id, op)` via
    /// `import.attach`.
    Template { type_id: u32, op: u32 },
}

/// Per-domain capability powerbox and import bindings.
#[derive(Clone)]
pub struct Powerbox {
    pub caps: Table<CapEntry>,
    pub names: HashMap<String, i32>,
    pub import_bindings: Vec<Option<(i32, Vec<u32>)>>,
    /// Per-slot `(type_id, op)` template for single-op `rebindable` imports (`import.attach`).
    pub import_templates: Vec<Option<(u32, u32)>>,
    /// Non-detached children killed automatically when this domain ends (Invariant 6).
    pub owned_children: Vec<Arc<DomainWorld>>,
    /// Cached `ExportHandle` handles per `impl_exports` index.
    pub self_export_handles: HashMap<u32, i32>,
    /// Named empty grants (`VM_EMPTY` / `GRANT_EMPTY`, #2219): exact import names or `prefix*`
    /// patterns intentionally left unbound (never resolved by `self.resolve`, never listed).
    pub empty_grants: Vec<String>,
    /// True if any initial grant or runtime grant has populated this powerbox.
    pub active: bool,
    /// When `true`, forged handles always trap `CapFault` instead of falling through to `caps`.
    pub strict: bool,
}

impl Powerbox {
    pub fn new(n_imports: usize) -> Powerbox {
        Powerbox {
            caps: Table::new(),
            names: HashMap::new(),
            import_bindings: vec![None; n_imports],
            import_templates: vec![None; n_imports],
            owned_children: Vec::new(),
            self_export_handles: HashMap::new(),
            empty_grants: Vec::new(),
            active: false,
            strict: false,
        }
    }

    /// Build a powerbox whose handle table starts with pre-existing `generations` (so already
    /// retired slots read as `Named::Spent` rather than `Named::Forged`, `#2667`).
    pub fn from_generations(n_imports: usize, generations: &[u32]) -> Powerbox {
        Powerbox {
            caps: Table::from_generations(generations),
            names: HashMap::new(),
            import_bindings: vec![None; n_imports],
            import_templates: vec![None; n_imports],
            owned_children: Vec::new(),
            self_export_handles: HashMap::new(),
            empty_grants: Vec::new(),
            active: !generations.is_empty(),
            strict: false,
        }
    }

    /// True if an explicit `GRANT_EMPTY` record (`name` or trailing-`*` prefix) covers `import_name`.
    pub fn empty_grant_covers(&self, import_name: &str) -> bool {
        self.empty_grants.iter().any(|pat| {
            if let Some(prefix) = pat.strip_suffix('*') {
                import_name.starts_with(prefix)
            } else {
                pat == import_name
            }
        })
    }

    /// Issue a capability into this powerbox, optionally registering a lookup `name`.
    pub fn insert(&mut self, entry: CapEntry, name: Option<&str>) -> Result<i32, i64> {
        let handle = self.caps.issue(entry).map_err(|_| errno::EMFILE)?;
        self.active = true;
        if let Some(n) = name {
            self.names.insert(n.to_string(), handle);
        }
        Ok(handle)
    }

    /// Pin a capability live at exact `slot` under its pre-populated generation counter (or
    /// generation 1 if fresh). Fails closed (`-EMFILE`) if `slot >= SLOTS` or already live (`#2919`).
    pub fn pin_at(&mut self, slot: usize, entry: CapEntry, name: Option<&str>) -> Result<i32, i64> {
        let handle = self
            .caps
            .pin_with_gen(slot, 1, entry)
            .map_err(|_| errno::EMFILE)?;
        self.active = true;
        if let Some(n) = name {
            self.names.insert(n.to_string(), handle);
        }
        Ok(handle)
    }

    /// Issue a capability into the lowest free slot not in `reserved` (used on thaw so host
    /// `initial_grants` never squat on slots pinned by `TAG_HANDLES`, `#3373`).
    pub(crate) fn insert_avoiding(
        &mut self,
        entry: CapEntry,
        name: Option<&str>,
        reserved: &std::collections::HashSet<usize>,
    ) -> Result<i32, i64> {
        for slot in 0..temen_ir::handles::SLOTS {
            if !reserved.contains(&slot) && self.caps.get(slot).is_none() {
                return self.pin_at(slot, entry, name);
            }
        }
        Err(errno::EMFILE)
    }

    /// Pin `entry` at the exact `(slot, generation)` of `handle` if free, otherwise allocate a
    /// fresh slot, and register `name` if present (`#3373`, `#2919`).
    pub(crate) fn pin_exact(
        &mut self,
        handle: i32,
        entry: CapEntry,
        name: Option<&str>,
    ) -> Result<i32, i64> {
        let slot = temen_ir::handles::slot_of(handle);
        let gen = temen_ir::handles::generation_of(handle).max(1);
        let pinned_h = if handle >= 0 {
            match self.caps.pin_with_gen(slot, gen, entry) {
                Ok(h) => {
                    self.active = true;
                    h
                }
                Err(entry) => self.insert(entry, None)?,
            }
        } else {
            self.insert(entry, None)?
        };
        if let Some(n) = name {
            self.names.insert(n.to_string(), pinned_h);
        }
        Ok(pinned_h)
    }

    /// Mark `handle`'s slot as retired/spent (`generation > generation_of(handle)`, `entry = None`)
    /// so post-thaw calls on the old handle return `-EBADF` (`Named::Spent`) cleanly without
    /// trapping `CapFault` (`#3548`, `#2919`).
    pub(crate) fn mark_spent(&mut self, handle: i32) {
        if handle < 0 {
            return;
        }
        let slot = temen_ir::handles::slot_of(handle);
        let gen = temen_ir::handles::generation_of(handle).max(1);
        if self.caps.mark_spent(slot, gen) {
            self.active = true;
        }
    }

    /// Register `(alias, target)` name aliases pointing at the same capability handle if `target`
    /// is registered and `alias` is not already taken (first registration wins).
    pub fn apply_aliases(&mut self, aliases: &[(String, String)]) {
        for (alias, target) in aliases {
            if !self.names.contains_key(alias) {
                if let Some(&h) = self.names.get(target) {
                    self.names.insert(alias.clone(), h);
                }
            }
        }
    }

    /// True if this domain currently holds a live `cap_id::FREEZE_AUTHORITY` grant (Invariant 14 R1).
    pub fn holds_freeze_authority(&self) -> bool {
        self.caps
            .live()
            .any(|(_, e)| matches!(e.kind, CapKind::FreezeAuthority))
    }

    /// Auto-bind all declared module `imports` from named grants or vtable-equipped host
    /// capabilities already in this powerbox. Returns `Err(unbound_name)` if any
    /// `ImportMode::Required` import lacks a covering grant.
    pub fn bind_imports(&mut self, engine: &Engine) -> Result<(), String> {
        self.bind_imports_with_rules(engine, &[])
    }

    /// Unified manifest import binder supporting optional per-slot [`ImportSlotRule`] overrides
    /// alongside automatic named offer, grouped `HostVtable`, canonical §3e stream/exit/clock,
    /// Check and bind a single import `im` against this powerbox, returning `Ok(Some(binding))`
    /// when bound, `Ok(None)` when unbound, or `Err(())` when an explicit `Template` rule rejects
    /// a non-rebindable import or the import's type index is malformed.
    fn resolve_import_slot(
        &mut self,
        i: usize,
        im: &Import,
        types: &[TypeEntry],
        rules: &[Option<ImportSlotRule>],
    ) -> Result<Option<(i32, Vec<u32>)>, ()> {
        // 0. Explicit per-slot rule (from custom `Imports` registry).
        if let Some(Some(rule)) = rules.get(i) {
            match rule {
                ImportSlotRule::Template { type_id, op } => {
                    if im.mode != ImportMode::Rebindable {
                        return Err(());
                    }
                    self.import_templates[i] = Some((*type_id, *op));
                    return Ok(None);
                }
                ImportSlotRule::NamedOp { grant_name, op } => {
                    if let Some(&h) = self.names.get(grant_name) {
                        if let Some((_, entry)) = self.caps.get_live(h) {
                            if im.mode == ImportMode::Rebindable {
                                self.import_templates[i] = Some((entry.type_id, *op));
                            }
                            return Ok(Some((h, vec![*op])));
                        }
                    }
                    return Ok(None);
                }
            }
        }

        let req_ops = import_named_ops_from_types(im, types).ok_or(())?;
        // 1. Direct named offer or grouped `HostVtable` match (`names[im.name]`), or flat
        //    single-op `Host` seam (DAP `hostCaps`) bound at base op 0.
        let mut bound = self.names.get(&im.name).copied().and_then(|h| {
            let (_, entry) = self.caps.get_live(h)?;
            if let Some(remap) = entry_covers_ops(entry, &req_ops) {
                return Some((h, remap));
            }
            if matches!(im.shape, temen_ir::ImportShape::Func(_))
                && req_ops.len() == 1
                && entry_offer_ops(entry)
                    .is_some_and(|ops| ops.len() == 1 && ops[0].1 == req_ops[0].1)
            {
                return Some((h, vec![0]));
            }
            if req_ops.len() == 1
                && matches!(
                    entry.kind,
                    CapKind::Host { vtable: None, .. }
                        if !matches!(
                            entry.type_id,
                            cap_id::STREAM | cap_id::EXIT | cap_id::CLOCK
                        )
                )
            {
                return Some((h, vec![0]));
            }
            None
        });
        // 2. Host vtable match (e.g. `temen-posix`'s `__px_*` op vtable on `HOST_PROC`).
        if bound.is_none() && req_ops.len() == 1 {
            let (ref req_name, ref req_sig) = req_ops[0];
            for (h, entry) in self.caps.iter_live() {
                if let CapKind::Host {
                    vtable: Some(ref vt),
                    ..
                } = entry.kind
                {
                    if let Some(op_idx) =
                        vt.0.iter()
                            .zip(vt.1.iter())
                            .position(|(n, s)| n == req_name && s == req_sig)
                    {
                        bound = Some((h, vec![op_idx as u32]));
                        break;
                    }
                }
            }
        }
        // 3. Canonical §3e / §13 / §22 fixed powerbox names via the single canonical resolver
        //    (`temen_ir::default_cap_resolver`, Invariant 15) plus explicit `stdout`/`stdin`/`clock`.
        if bound.is_none() {
            let resolved = temen_ir::default_cap_resolver(&im.name).or(match im.name.as_str() {
                "stdout" => Some(temen_ir::ResolvedCap {
                    type_id: cap_id::STREAM,
                    op: 1,
                }),
                "stdin" => Some(temen_ir::ResolvedCap {
                    type_id: cap_id::STREAM,
                    op: 0,
                }),
                "clock" | "clock_now" => Some(temen_ir::ResolvedCap {
                    type_id: cap_id::CLOCK,
                    op: 0,
                }),
                _ => None,
            });
            if let Some(rc) = resolved {
                // #1524: flat function-symbol imports whose arity disagrees with the pinned
                // built-in op (e.g. C-ABI functions carrying a leading data-SP parameter) must
                // not bind to the capability.
                let shape_ok =
                    temen_ir::canonical_op_arity_matches(im.shape, types, rc.type_id, rc.op);
                if shape_ok {
                    let h_opt = match rc.type_id {
                        cap_id::STREAM => {
                            let target = if im.name == "stderr" {
                                "stderr"
                            } else if rc.op == 0 {
                                "stdin"
                            } else {
                                "stdout"
                            };
                            self.names
                                .get(target)
                                .copied()
                                .filter(|&h| self.caps.get_live(h).is_some())
                        }
                        cap_id::EXIT => self
                            .names
                            .get("exit")
                            .copied()
                            .filter(|&h| self.caps.get_live(h).is_some()),
                        cap_id::CLOCK => self
                            .names
                            .get("clock")
                            .copied()
                            .filter(|&h| self.caps.get_live(h).is_some()),
                        cap_id::ADDRESS_SPACE => self
                            .caps
                            .iter_live()
                            .find(|(_, e)| matches!(e.kind, CapKind::AddressSpace { .. }))
                            .map(|(h, _)| h),
                        cap_id::JIT => self
                            .caps
                            .iter_live()
                            .find(|(_, e)| matches!(e.kind, CapKind::Jit { .. }))
                            .map(|(h, _)| h),
                        _ => None,
                    };
                    if let Some(h) = h_opt {
                        bound = Some((h, vec![rc.op]));
                    }
                }
            }
        }
        Ok(bound)
    }

    /// `AddressSpace`, and §22 `Jit` binding (Invariant 15).
    pub fn bind_imports_with_rules(
        &mut self,
        engine: &Engine,
        rules: &[Option<ImportSlotRule>],
    ) -> Result<(), String> {
        self.bind_imports_with_rules_from(engine.imports(), engine.types(), rules)
    }

    /// Single import binder shared by standalone engines and Stage 4 linked PIC domains
    /// (Invariant 15).
    pub fn bind_imports_with_rules_from(
        &mut self,
        imports: &[temen_ir::Import],
        types: &[temen_ir::TypeEntry],
        rules: &[Option<ImportSlotRule>],
    ) -> Result<(), String> {
        self.import_bindings = vec![None; imports.len()];
        self.import_templates = vec![None; imports.len()];
        for (i, im) in imports.iter().enumerate() {
            match self.resolve_import_slot(i, im, types, rules) {
                Ok(Some(b)) => {
                    self.import_bindings[i] = Some(b);
                }
                Ok(None) => {
                    if im.mode == ImportMode::Required
                        && self.import_templates[i].is_none()
                        && !self.empty_grant_covers(&im.name)
                    {
                        return Err(im.name.clone());
                    }
                }
                Err(()) => return Err(im.name.clone()),
            }
        }
        Ok(())
    }

    /// Non-short-circuiting import probe over raw IR `(imports, types)` sharing the single
    /// [`Self::resolve_import_slot`] binder (Invariant 15): returns `true` for each import that
    /// this powerbox binds.
    pub fn probe_imports(
        &mut self,
        imports: &[Import],
        types: &[TypeEntry],
        rules: &[Option<ImportSlotRule>],
    ) -> Vec<bool> {
        self.import_bindings = vec![None; imports.len()];
        self.import_templates = vec![None; imports.len()];
        imports
            .iter()
            .enumerate()
            .map(|(i, im)| matches!(self.resolve_import_slot(i, im, types, rules), Ok(Some(_))))
            .collect()
    }

    /// Clone capability grants and import bindings for a `fork()` twin (child starts with empty
    /// `children` / `owned_children` since existing children belong to the parent). Preserves
    /// exact slot indices and generation counters verbatim so every handle held in guest memory,
    /// registers, and personality tables (such as `CorePipeToken`) stays valid in the twin.
    pub fn clone_for_fork(&self) -> Powerbox {
        Powerbox {
            caps: self.caps.clone(),
            names: self.names.clone(),
            import_bindings: self.import_bindings.clone(),
            import_templates: self.import_templates.clone(),
            owned_children: Vec::new(),
            self_export_handles: HashMap::new(),
            empty_grants: self.empty_grants.clone(),
            active: self.active,
            strict: self.strict,
        }
    }

    /// Rebind any live `CapKind::Host { msg: Some(_) }` and matching `CapKind::SharedRegion`
    /// handles in place, preserving exact handle slots and generations (`#2970`).
    pub(crate) fn remap_host_msg_bindings(&mut self, remaps: &HashMap<u64, Arc<HostMsgBinding>>) {
        if remaps.is_empty() {
            return;
        }
        let handles: Vec<i32> = self.caps.iter_live().map(|(h, _)| h).collect();
        for h in handles {
            if let Named::Live(slot) = self.caps.name(h) {
                if let Some(entry) = self.caps.get_mut(slot) {
                    match &mut entry.kind {
                        CapKind::Host { msg: Some(b), .. } => {
                            if let Some(twin) = remaps.get(&b.region.region_id()) {
                                *b = Arc::clone(twin);
                            }
                        }
                        CapKind::SharedRegion { region, .. } => {
                            if let Some(twin) = remaps.get(&region.region_id()) {
                                *region = Arc::clone(&twin.region);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    /// Build a fresh `Powerbox` for a committed `execve` / `pspawn`, carrying all non-ephemeral
    /// capabilities plus any handle explicitly listed in `keep_handles`, and returning
    /// `(old_handle, new_handle)` remap pairs for every carried capability.
    pub fn carry_for_exec(
        &self,
        keep_handles: Option<&[i32]>,
        n_imports: usize,
    ) -> (Powerbox, Vec<(i32, i32)>) {
        let mut next = Powerbox::new(n_imports);
        let mut pairs: Vec<(i32, i32)> = Vec::new();
        let mut remap: HashMap<i32, i32> = HashMap::new();
        for (old_h, entry) in self.caps.iter_live() {
            if matches!(
                entry.kind,
                CapKind::Code(CodeCap::JitUnit { .. } | CodeCap::StagedJit(_))
            ) {
                continue;
            }
            let carry = match keep_handles {
                None => true,
                Some(keeps) => match &entry.kind {
                    CapKind::PipeEnd(_) => keeps.contains(&old_h),
                    _ => true,
                },
            };
            if !carry {
                continue;
            }
            let mut cloned = entry.clone();
            if let CapKind::Jit {
                ref mut table_idx, ..
            } = cloned.kind
            {
                *table_idx = u32::MAX;
            }
            if let Ok(new_h) = next.caps.issue(cloned) {
                next.active = true;
                remap.insert(old_h, new_h);
                pairs.push((old_h, new_h));
            }
        }
        for (name, &old_h) in &self.names {
            if let Some(&new_h) = remap.get(&old_h) {
                next.names.insert(name.clone(), new_h);
            }
        }
        next.empty_grants = self.empty_grants.clone();
        next.strict = self.strict;
        (next, pairs)
    }
}

/// Extract named `(op_name, FuncType)` list from a `CapEntry` if it is a guest offer.
fn entry_offer_ops(entry: &CapEntry) -> Option<&[(String, FuncType)]> {
    match &entry.kind {
        CapKind::PureOffer(p) => Some(&p.ops),
        CapKind::LiveOffer(l) => Some(&l.ops),
        CapKind::RevokedOffer(ops) => Some(ops),
        _ => None,
    }
}

/// Check if `entry` structurally covers `req_ops`, returning the consumer->provider op remap.
pub(crate) fn entry_covers_ops(
    entry: &CapEntry,
    req_ops: &[(String, FuncType)],
) -> Option<Vec<u32>> {
    if let Some(prov_ops) = entry_offer_ops(entry) {
        return coverage_remap(req_ops, prov_ops);
    }
    if let CapKind::Host {
        vtable: Some(ref vt),
        ..
    } = entry.kind
    {
        let prov_ops: Vec<(String, FuncType)> =
            vt.0.iter().cloned().zip(vt.1.iter().cloned()).collect();
        return coverage_remap(req_ops, &prov_ops);
    }
    if let Some((_, prov_ops)) = builtin_iface_shapes()
        .into_iter()
        .find(|(tid, _)| *tid == entry.type_id)
    {
        return coverage_remap(req_ops, &prov_ops);
    }
    None
}

pub(crate) fn interface_named_ops_from_types(
    types: &[TypeEntry],
    ty_idx: u32,
) -> Option<Vec<(String, FuncType)>> {
    match types.get(ty_idx as usize)? {
        TypeEntry::Interface(iface) => {
            let mut out = Vec::with_capacity(iface.len());
            for op in iface {
                match types.get(op.ty as usize)? {
                    TypeEntry::Func(ft) => out.push((op.name.clone(), ft.clone())),
                    TypeEntry::Interface(_) => return None,
                }
            }
            Some(out)
        }
        TypeEntry::Func(_) => None,
    }
}

pub(crate) fn import_named_ops_from_types(
    im: &Import,
    types: &[TypeEntry],
) -> Option<Vec<(String, FuncType)>> {
    match im.shape {
        ImportShape::Func(t) => match types.get(t as usize)? {
            TypeEntry::Func(ft) => Some(vec![(im.name.clone(), ft.clone())]),
            TypeEntry::Interface(_) => None,
        },
        ImportShape::Interface(t) => interface_named_ops_from_types(types, t),
    }
}

// ---- Engine metadata helpers (uniform across Bytecode and Cranelift) ---------------------------

impl Engine {
    pub fn types(&self) -> &[TypeEntry] {
        match self {
            Engine::Bytecode(c) => &c.types,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => &c.types,
        }
    }

    pub fn imports(&self) -> &[Import] {
        match self {
            Engine::Bytecode(c) => &c.imports,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => &c.imports,
        }
    }

    pub fn impl_exports(&self) -> &[ImplExport] {
        match self {
            Engine::Bytecode(c) => &c.impl_exports,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => &c.impl_exports,
        }
    }

    pub fn memory_size_log2(&self) -> Option<u8> {
        match self {
            Engine::Bytecode(c) => c.memory_size_log2,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => c.memory_size_log2,
        }
    }

    pub fn export_func(&self, name: &str) -> Option<u32> {
        match self {
            Engine::Bytecode(c) => c.export_func(name),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => c
                .exports
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, idx)| *idx),
        }
    }

    /// Default entry function when spawned as a §14 child (`0`).
    pub fn child_entry_func(&self) -> u32 {
        // #2219: §14 child images and POSIX exec/pspawn images always enter at function 0,
        // never a non-zero `"main"` / `"_start"` export.
        0
    }

    /// §2.2: true iff `impl_exports[export_idx]` is a pager export with exact interface
    /// `{ page: (i64) -> (i64) }`.
    pub fn is_pager_export(&self, export_idx: u32) -> bool {
        let Some(imp) = self.impl_exports().get(export_idx as usize) else {
            return false;
        };
        let Some(ops) = self.interface_named_ops(imp.interface) else {
            return false;
        };
        matches!(
            ops.as_slice(),
            [(name, ft)]
                if name == "page"
                    && ft.params == [temen_ir::ValType::I64]
                    && ft.results == [temen_ir::ValType::I64]
        )
    }

    /// True if this module's child entry function satisfies `temen_ir::child_entry_ok`.
    pub fn child_entry_ok(&self) -> bool {
        match self {
            Engine::Bytecode(c) => c.child_entry_ok,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => c.child_entry_ok,
        }
    }

    /// Number of parameters declared by function `fidx` (`0` if out of range).
    pub fn func_num_params(&self, fidx: u32) -> usize {
        match self {
            Engine::Bytecode(c) => c
                .funcs
                .get(fidx as usize)
                .map_or(0, |f| usize::from(f.num_params)),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => c
                .func_arities
                .get(fidx as usize)
                .map_or(0, |(p, _)| usize::from(*p)),
        }
    }

    /// Declared result [`temen_ir::ValType`]s of function `fidx` (used by `RunOutput::result_types`
    /// so embedders preserve exact value types after an in-place `execve` image replacement).
    pub fn func_result_types(&self, fidx: u32) -> Vec<temen_ir::ValType> {
        let src = match self {
            Engine::Bytecode(c) => c.source_module.as_deref(),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => c.source_module.as_deref(),
        };
        if let Some(m) = src {
            if let Some(f) = m.funcs.get(fidx as usize) {
                return f.results.clone();
            }
        }
        let n = match self {
            Engine::Bytecode(c) => c
                .funcs
                .get(fidx as usize)
                .map_or(0, |f| usize::from(f.num_results)),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => c
                .func_arities
                .get(fidx as usize)
                .map_or(0, |(_, r)| usize::from(*r)),
        };
        vec![temen_ir::ValType::I64; n]
    }

    /// Resolve `TypeEntry::Interface(ty_idx)` into its `(name, FuncType)` op list.
    pub fn interface_named_ops(&self, ty_idx: u32) -> Option<Vec<(String, FuncType)>> {
        interface_named_ops_from_types(self.types(), ty_idx)
    }

    /// Resolve declared `imports[import_idx]` into its required `(name, FuncType)` op list.
    pub fn import_named_ops(&self, import_idx: u32) -> Option<Vec<(String, FuncType)>> {
        let im = self.imports().get(import_idx as usize)?;
        import_named_ops_from_types(im, self.types())
    }

    /// Compile `module` using the same backend flavor as `self` (used by `ModuleLoader.from_bytes`).
    pub fn compile_same(&self, module: &temen_ir::Module) -> Result<Engine, BuildError> {
        match self {
            Engine::Bytecode(_) => compile_bytecode(module),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => crate::compile_cranelift_with_mode(module, c.bound_mode),
        }
    }

    /// Compile `module` using the same backend flavor as `self`, consulting `cache` if present.
    pub fn compile_same_cached(
        &self,
        module: &temen_ir::Module,
        cache: Option<&Arc<crate::CodeCache>>,
    ) -> Result<Engine, BuildError> {
        match cache {
            Some(c) => c.get_or_compile_same(self, module),
            None => self.compile_same(module),
        }
    }

    /// Compile `module` using `self`'s backend flavor, consulting `runtime.code_cache()`
    /// (used by `ModuleLoader.from_bytes`, `execve`, and `pspawn`).
    pub(crate) fn compile_same_for_runtime(
        &self,
        module: &temen_ir::Module,
        runtime: &Runtime,
    ) -> Result<Engine, BuildError> {
        self.compile_same_cached(module, Some(runtime.code_cache()))
    }
}

/// Build [`CapEntry`] items from an [`InitialGrant`] inside `runtime` under `parent_budget`.
/// Most grants emit one entry under `grant.name`; [`GrantKind::HostVtableWithMsg`] emits both
/// `<slot>` and its companion writable `<slot>.msg` `SharedRegion`.
pub(crate) fn materialize_grant(
    runtime: &Arc<Runtime>,
    parent_budget: BudgetId,
    grant: &InitialGrant,
    default_cfg: &RunConfig,
    pipes: &mut HashMap<u64, Arc<PipeState>>,
    out: &mut Vec<(String, CapEntry)>,
) -> Result<(), Trap> {
    let trust = TrustLabel::for_host_name(&grant.name);
    let (entry, extra) = materialize_grant_kind(
        runtime,
        parent_budget,
        &grant.name,
        &grant.kind,
        trust,
        default_cfg,
        pipes,
    )?;
    out.push((grant.name.clone(), entry));
    if let Some(companion) = extra {
        out.push(companion);
    }
    Ok(())
}

fn materialize_grant_kind(
    runtime: &Arc<Runtime>,
    parent_budget: BudgetId,
    name: &str,
    kind: &GrantKind,
    trust: TrustLabel,
    default_cfg: &RunConfig,
    pipes: &mut HashMap<u64, Arc<PipeState>>,
) -> Result<(CapEntry, Option<(String, CapEntry)>), Trap> {
    let label = Some(name.to_string());
    match kind {
        GrantKind::WithTrust {
            inner,
            trust: override_trust,
        } => materialize_grant_kind(
            runtime,
            parent_budget,
            name,
            inner,
            override_trust.clone(),
            default_cfg,
            pipes,
        ),
        GrantKind::HostVtableWithMsg {
            type_id,
            vtable,
            msg_size,
            make,
        } => {
            let region = RuntimeSharedRegion::try_new_embedder(
                *msg_size,
                runtime.alloc_region_id(),
                runtime.alloc_shared_mem_space(),
                false,
            )
            .map_err(|_| Trap::MemoryFault)?;
            let handler = make(Arc::clone(&region) as Arc<dyn SharedBacking>);
            let pool = temen_kernel::CapPool::new(Arc::clone(&runtime.budgets), parent_budget);
            let _ = handler.bind_pool(pool);
            let entry_type_id = if temen_ir::is_non_builtin_iface(*type_id) && !vtable.0.is_empty()
            {
                let ops: Vec<(String, FuncType)> = vtable
                    .0
                    .iter()
                    .cloned()
                    .zip(vtable.1.iter().cloned())
                    .collect();
                runtime.intern_iface(&ops)
            } else {
                *type_id
            };
            let cap_vtable = if vtable.0.is_empty() {
                None
            } else {
                Some(Arc::clone(vtable))
            };
            let binding = Arc::new(HostMsgBinding {
                region: Arc::clone(&region),
                make: Arc::clone(make),
                handler,
            });
            let msg_name = format!("{name}.msg");
            let msg_entry = CapEntry {
                type_id: cap_id::SHARED_REGION,
                label: Some(msg_name.clone()),
                kind: CapKind::SharedRegion {
                    region,
                    writable: true,
                },
                trust: TrustLabel::for_host_name(&msg_name),
            };
            Ok((
                CapEntry {
                    type_id: entry_type_id,
                    label,
                    kind: CapKind::Host {
                        type_id: *type_id,
                        inner_handle: -1,
                        vtable: cap_vtable,
                        msg: Some(binding),
                    },
                    trust,
                },
                Some((msg_name, msg_entry)),
            ))
        }
        _ => materialize_grant_single(
            runtime,
            parent_budget,
            name,
            kind,
            trust,
            default_cfg,
            pipes,
        )
        .map(|e| (e, None)),
    }
}

fn materialize_grant_single(
    runtime: &Arc<Runtime>,
    parent_budget: BudgetId,
    name: &str,
    kind: &GrantKind,
    trust: TrustLabel,
    default_cfg: &RunConfig,
    pipes: &mut HashMap<u64, Arc<PipeState>>,
) -> Result<CapEntry, Trap> {
    let label = Some(name.to_string());
    match kind {
        GrantKind::WithTrust { .. } | GrantKind::HostVtableWithMsg { .. } => unreachable!(),
        GrantKind::Instantiator => Ok(CapEntry {
            type_id: cap_id::INSTANTIATOR,
            label,
            kind: CapKind::Instantiator,
            trust,
        }),
        GrantKind::ModuleLoader => Ok(CapEntry {
            type_id: cap_id::MODULE_LOADER,
            label,
            kind: CapKind::ModuleLoader,
            trust,
        }),
        GrantKind::Module(engine) => Ok(CapEntry {
            type_id: cap_id::CODE,
            label,
            kind: CapKind::Code(CodeCap::Module {
                engine: engine.clone(),
                durable_attested: true,
                loader_minted: false,
                _code_lease: None,
            }),
            trust,
        }),
        GrantKind::NonDurableModule(engine) => Ok(CapEntry {
            type_id: cap_id::CODE,
            label,
            kind: CapKind::Code(CodeCap::Module {
                engine: engine.clone(),
                durable_attested: false,
                loader_minted: false,
                _code_lease: None,
            }),
            trust,
        }),
        GrantKind::CompiledLibrary(lib) => Ok(CapEntry {
            type_id: cap_id::CODE,
            label,
            kind: CapKind::Code(CodeCap::CompiledLibrary(lib.clone())),
            trust,
        }),
        GrantKind::LinkedProgram(prog) => Ok(CapEntry {
            type_id: cap_id::CODE,
            label,
            kind: CapKind::Code(CodeCap::LinkedProgram(Arc::clone(prog))),
            trust,
        }),
        GrantKind::Budget(bid) => {
            let bref = BudgetTree::hold(&runtime.budgets, *bid).ok_or(Trap::CapFault)?;
            Ok(CapEntry {
                type_id: cap_id::BUDGET,
                label,
                kind: CapKind::Budget(bref),
                trust,
            })
        }
        GrantKind::OwnBudget => {
            let bref = BudgetTree::hold(&runtime.budgets, parent_budget).ok_or(Trap::CapFault)?;
            Ok(CapEntry {
                type_id: cap_id::BUDGET,
                label,
                kind: CapKind::Budget(bref),
                trust,
            })
        }
        GrantKind::BudgetLimits(limits) => {
            let bref = BudgetTree::split_ref(&runtime.budgets, parent_budget, *limits)
                .ok_or(Trap::CapFault)?;
            Ok(CapEntry {
                type_id: cap_id::BUDGET,
                label,
                kind: CapKind::Budget(bref),
                trust,
            })
        }
        GrantKind::AddressSpace { base, size } => Ok(CapEntry {
            type_id: cap_id::ADDRESS_SPACE,
            label,
            kind: CapKind::AddressSpace {
                base: *base,
                size: *size,
            },
            trust,
        }),
        GrantKind::SharedRegion(reg) => Ok(CapEntry {
            type_id: cap_id::SHARED_REGION,
            label,
            kind: CapKind::SharedRegion {
                region: Arc::clone(reg),
                writable: true,
            },
            trust,
        }),
        GrantKind::SharedRegionReadOnly(reg) => Ok(CapEntry {
            type_id: cap_id::SHARED_REGION,
            label,
            kind: CapKind::SharedRegion {
                region: Arc::clone(reg),
                writable: false,
            },
            trust,
        }),
        GrantKind::RegionPost { region, off, badge } => {
            let lease = region.acquire_post_lease().map_err(|_| Trap::CapFault)?;
            Ok(CapEntry {
                type_id: cap_id::POST,
                label,
                kind: CapKind::RegionPost {
                    region: Arc::clone(region),
                    off: *off,
                    badge: *badge,
                    lease,
                },
                trust,
            })
        }
        GrantKind::FreezeAuthority => Ok(CapEntry {
            type_id: cap_id::FREEZE_AUTHORITY,
            label,
            kind: CapKind::FreezeAuthority,
            trust,
        }),
        GrantKind::Attester(set) => Ok(CapEntry {
            type_id: cap_id::ATTESTER,
            label,
            kind: CapKind::Attester(set.clone()),
            trust,
        }),
        GrantKind::Jit(cfg) => Ok(CapEntry {
            type_id: cap_id::JIT,
            label,
            kind: CapKind::Jit {
                table_idx: u32::MAX,
                config: *cfg,
            },
            trust,
        }),
        GrantKind::JitCode {
            jit_name,
            blob,
            symtab,
        } => Ok(CapEntry {
            type_id: cap_id::CODE,
            label,
            kind: CapKind::Code(CodeCap::StagedJit(Box::new(StagedJitUnit {
                jit_name: jit_name.clone(),
                blob: blob.clone(),
                symtab: symtab.clone(),
            }))),
            trust,
        }),
        GrantKind::RestoredJit { table_idx, config } => Ok(CapEntry {
            type_id: cap_id::JIT,
            label,
            kind: CapKind::Jit {
                table_idx: *table_idx,
                config: *config,
            },
            trust,
        }),
        GrantKind::RestoredJitCode {
            table_idx,
            unit_idx,
        } => Ok(CapEntry {
            type_id: cap_id::CODE,
            label,
            kind: CapKind::Code(CodeCap::JitUnit {
                table_idx: *table_idx,
                unit_idx: *unit_idx,
            }),
            trust,
        }),
        GrantKind::Host {
            type_id,
            inner_handle,
        } => Ok(CapEntry {
            type_id: *type_id,
            label,
            kind: CapKind::Host {
                type_id: *type_id,
                inner_handle: *inner_handle,
                vtable: None,
                msg: None,
            },
            trust,
        }),
        GrantKind::HostVtable {
            type_id,
            inner_handle,
            vtable,
        } => {
            let entry_type_id = if temen_ir::is_non_builtin_iface(*type_id) {
                let ops: Vec<(String, FuncType)> = vtable
                    .0
                    .iter()
                    .cloned()
                    .zip(vtable.1.iter().cloned())
                    .collect();
                runtime.intern_iface(&ops)
            } else {
                *type_id
            };
            Ok(CapEntry {
                type_id: entry_type_id,
                label,
                kind: CapKind::Host {
                    type_id: *type_id,
                    inner_handle: *inner_handle,
                    vtable: Some(Arc::clone(vtable)),
                    msg: None,
                },
                trust,
            })
        }
        GrantKind::PureOffer { engine, export_idx } => {
            let imp = engine
                .impl_exports()
                .get(*export_idx as usize)
                .ok_or(Trap::CapFault)?;
            let ops = engine
                .interface_named_ops(imp.interface)
                .ok_or(Trap::CapFault)?;
            let type_id = runtime.intern_iface(&ops);
            Ok(CapEntry {
                type_id,
                label,
                kind: CapKind::PureOffer(Arc::new(PureOffer {
                    engine: engine.clone(),
                    export_idx: *export_idx,
                    type_id,
                    ops,
                    func_indices: imp.ops.clone(),
                })),
                trust,
            })
        }
        GrantKind::PassiveOffer {
            engine,
            export_idx,
            policy,
            limits,
        } => {
            let imp = engine
                .impl_exports()
                .get(*export_idx as usize)
                .ok_or(Trap::CapFault)?;
            let ops = engine
                .interface_named_ops(imp.interface)
                .ok_or(Trap::CapFault)?;
            let type_id = runtime.intern_iface(&ops);
            let resolved_policy = policy.unwrap_or(if imp.threaded {
                OfferPolicy::Threaded
            } else {
                OfferPolicy::Single
            });
            let prov_budget = if let Some(lim) = limits {
                runtime
                    .budgets
                    .split(parent_budget, *lim)
                    .ok_or(Trap::MemoryFault)?
            } else {
                parent_budget
            };
            let prov_world = DomainWorld::new_in_runtime(
                Arc::clone(runtime),
                engine.clone(),
                prov_budget,
                None,
                default_cfg.fuel_chunk,
                default_cfg.quantum,
                default_cfg.reserved_size_log2,
                Arc::clone(&default_cfg.hooks),
                Arc::clone(&default_cfg.caps),
                Vec::new(),
            )?;
            prov_world.set_passive(resolved_policy);
            Ok(CapEntry {
                type_id,
                label,
                kind: CapKind::LiveOffer(Arc::new(LiveOffer {
                    target: prov_world,
                    export_idx: *export_idx,
                    type_id,
                    ops,
                    func_indices: imp.ops.clone(),
                    inline_self: false,
                })),
                trust,
            })
        }
        GrantKind::PipeEnd {
            pipe_group,
            is_write,
            cap,
        } => {
            let pipe = pipes
                .entry(*pipe_group)
                .or_insert_with(|| {
                    let pipe_id = runtime.alloc_pipe_id();
                    let r_wid = runtime.alloc_waitable();
                    let w_wid = runtime.alloc_waitable();
                    let cap_bytes = if *cap == 0 { DEFAULT_PIPE_CAP } else { *cap };
                    let pipe = PipeState::new(
                        pipe_id,
                        cap_bytes,
                        r_wid,
                        w_wid,
                        Arc::clone(&runtime.waits),
                    );
                    if let Some(obs) = runtime.observer() {
                        obs.register_pipe(&pipe);
                    }
                    pipe
                })
                .clone();
            Ok(CapEntry {
                type_id: cap_id::STREAM,
                label,
                kind: CapKind::PipeEnd(PipeEndHandle::new(pipe, *is_write)),
                trust,
            })
        }
        GrantKind::SharedPipeEnd(end) => Ok(CapEntry {
            type_id: cap_id::STREAM,
            label,
            kind: CapKind::PipeEnd(end.clone()),
            trust,
        }),
        GrantKind::LiveOffer(h) => {
            let mut entry = make_live_offer_entry(runtime, &h.target, h.export_idx, label)
                .map_err(|_| Trap::CapFault)?;
            entry.trust = trust;
            Ok(entry)
        }
    }
}

/// Build a [`CapEntry`] representing a `LiveOffer` over `target`'s `impl_exports[export_idx]`.
fn make_live_offer_entry(
    runtime: &Arc<Runtime>,
    target: &Arc<DomainWorld>,
    export_idx: u32,
    label: Option<String>,
) -> Result<CapEntry, i64> {
    make_live_offer_entry_inner(runtime, target, export_idx, label, false)
}

pub(crate) fn make_live_offer_entry_inner(
    runtime: &Arc<Runtime>,
    target: &Arc<DomainWorld>,
    export_idx: u32,
    label: Option<String>,
    inline_self: bool,
) -> Result<CapEntry, i64> {
    let eng = target.engine();
    let imp = eng
        .impl_exports()
        .get(export_idx as usize)
        .ok_or(errno::EINVAL)?;
    let ops = eng
        .interface_named_ops(imp.interface)
        .ok_or(errno::EINVAL)?;
    let type_id = runtime.intern_iface(&ops);
    if target.passive.get().is_none() {
        target.serve.register_client();
    }
    Ok(CapEntry {
        type_id,
        label,
        kind: CapKind::LiveOffer(Arc::new(LiveOffer {
            target: Arc::clone(target),
            export_idx,
            type_id,
            ops,
            func_indices: imp.ops.clone(),
            inline_self,
        })),
        // Guest-implemented offers are always untrusted by default until explicitly attested.
        trust: TrustLabel::Untrusted,
    })
}

/// Classify a `Step::CallCap` for deterministic debugger replay (`RuntimeDebugSession`):
/// returns `true` when the capability must be re-executed on replay (vs replayed from `CapTape`).
pub(crate) fn classify_cap_for_replay(
    world: &DomainWorld,
    handle: i32,
    type_id: u32,
    op: u32,
) -> bool {
    if type_id == CAP_SELF_TYPE_ID
        || type_id == CAP_ATTEST_TYPE_ID
        || type_id == CAP_IMPORT_ATTACH_TYPE_ID
        || type_id == CAP_DYN_TYPE_ID
    {
        return true;
    }
    let resolved: Option<(CapKind, u32, u32)> = if type_id == CAP_IMPORT_TYPE_ID {
        let import_idx = (op & 0xFFFF) as usize;
        let op_idx = (op >> 16) as usize;
        let pb = world.powerbox.lock_read();
        pb.import_bindings
            .get(import_idx)
            .and_then(|b| b.as_ref())
            .and_then(|(h, remap)| {
                let &mapped = remap.get(op_idx)?;
                let (_, entry) = pb.caps.get_live(*h)?;
                Some((entry.kind.clone(), entry.type_id, mapped))
            })
    } else {
        let pb = world.powerbox.lock_read();
        pb.caps
            .get_live(handle)
            .map(|(_, entry)| (entry.kind.clone(), entry.type_id, op))
    };
    match resolved {
        Some((
            CapKind::Host {
                inner_handle, msg, ..
            },
            tid,
            mapped_op,
        )) => match msg {
            Some(b) => b.handler.reexec_on_replay(inner_handle, tid, mapped_op),
            None => world.caps.reexec_on_replay(inner_handle, tid, mapped_op),
        },
        Some(_) => true,
        None => world.caps.reexec_on_replay(handle, type_id, op),
    }
}

// ---- Lock-free epoch-validated capability fast cache (`#2954`) --------------------------------

const CAP_CACHE_LEN: usize = 16;

const CACHE_EMPTY: u8 = 0;
const CACHE_HOST_HANDLE: u8 = 1;
const CACHE_FALLTHROUGH: u8 = 2;
const CACHE_HOST_IMPORT: u8 = 3;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
const CACHE_JIT_INVOKE: u8 = 4;

const TAG_HOST_HANDLE: u32 = (CACHE_HOST_HANDLE as u32) << 24;
const TAG_FALLTHROUGH: u32 = (CACHE_FALLTHROUGH as u32) << 24;
const TAG_HOST_IMPORT: u32 = (CACHE_HOST_IMPORT as u32) << 24;

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[inline(always)]
const fn jit_invoke_tag(nargs: usize, nresults: u8) -> u32 {
    ((CACHE_JIT_INVOKE as u32) << 24) | ((nargs as u32) << 8) | (nresults as u32)
}

/// Unified direct-mapped `Copy`-only TLS cache slot for lock-free capability dispatch (`#2954`).
///
/// Keyed on `(pb_id, epoch, key0, tag)` where `pb_id >= 1` is `EpochLock::id()` (never
/// `DomainId`, which sequential runtimes reuse) and `epoch` is an even `EpochLock` mutation epoch.
/// Stores zero `Arc`s so no domain state is ever pinned past domain drop.
#[derive(Clone, Copy)]
struct CapCacheSlot {
    pb_id: u64,
    epoch: u64,
    key0: u64,
    val0: u64,
    /// `(kind << 24) | subkey` (`subkey` = `(args.len() << 8) | nresults` for `CACHE_JIT_INVOKE`).
    tag: u32,
    /// `mapped_op` for `CACHE_HOST_IMPORT`; `0` otherwise.
    aux_u32: u32,
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    got: temen_jit::kernel_engine::KernelGotHandle,
}

impl CapCacheSlot {
    const EMPTY: Self = Self {
        pb_id: 0,
        epoch: 0,
        key0: 0,
        val0: 0,
        tag: (CACHE_EMPTY as u32) << 24,
        aux_u32: 0,
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        got: temen_jit::kernel_engine::KernelGotHandle::NULL,
    };
}

#[inline(always)]
const fn pack_i32_u32(lo: i32, hi: u32) -> u64 {
    ((lo as u32) as u64) | ((hi as u64) << 32)
}

#[inline(always)]
const fn unpack_i32(v: u64) -> i32 {
    (v as u32) as i32
}

#[inline(always)]
const fn unpack_u32(v: u64) -> u32 {
    (v >> 32) as u32
}

#[inline(always)]
const fn cap_cache_idx(key0: u64) -> usize {
    let x = (key0 as usize) ^ ((key0 >> 16) as usize) ^ ((key0 >> 32) as usize).wrapping_mul(17);
    x & (CAP_CACHE_LEN - 1)
}

/// Sentinel stored in [`HotCapMru::op`] for explicit `call.cap` handles (`TAG_HOST_HANDLE` /
/// `TAG_FALLTHROUGH`), distinguishing them from `TAG_HOST_IMPORT` mapped ops (`< 0x10000`).
const HOT_CAP_MRU_EXPLICIT_OP: u32 = u32::MAX;

/// Single-slot split-`Cell` MRU in front of `CAP_FAST_CACHE` (`#3286`): one TLS address lookup
/// (`mov %fs:0x0`), zero hashing, zero 56-byte `CapCacheSlot` copy on repeat calls to the same
/// `(pb_id, epoch, handle, type_id)`.
struct HotCapMru {
    pb: Cell<u64>,
    epoch: Cell<u64>,
    key: Cell<u64>,
    /// Packed `(inner_handle: i32, host_tid: u32)`.
    val: Cell<u64>,
    /// Mapped op for `TAG_HOST_IMPORT` (`< u32::MAX`), or [`HOT_CAP_MRU_EXPLICIT_OP`] otherwise.
    op: Cell<u32>,
}

impl HotCapMru {
    const fn new() -> Self {
        Self {
            pb: Cell::new(0),
            epoch: Cell::new(0),
            key: Cell::new(0),
            val: Cell::new(0),
            op: Cell::new(HOT_CAP_MRU_EXPLICIT_OP),
        }
    }
}

thread_local! {
    /// Per-carrier `Cell`-based fast cache (zero `RefCell` borrow checks, re-entrant across
    /// nested host/domain invocations, `#![forbid(unsafe_code)]`, wasm32-clean).
    static CAP_FAST_CACHE: [Cell<CapCacheSlot>; CAP_CACHE_LEN] =
        const { [const { Cell::new(CapCacheSlot::EMPTY) }; CAP_CACHE_LEN] };
    static HOT_CAP_MRU: HotCapMru = const { HotCapMru::new() };
    /// Per-carrier 16-slot cache for Universal B `CapKind::Host { msg: Some(binding) }` handlers
    /// (`#3577`): keyed by `(pb_id, epoch, hot_cap_mru_key)` so repeated `fs`/`exec`/`<slot>.msg`
    /// calls skip `powerbox.lock_read()` and `Arc::clone` while borrowing `&dyn CapHandler` via
    /// `try_borrow()` (panic-free under nested `domain_exec`) and clearing on carrier/domain exit
    /// so no handler `Arc` outlives a run.
    static HOST_MSG_CACHE: RefCell<[HostMsgSlot; HOST_MSG_CACHE_LEN]> =
        const { RefCell::new([const { HostMsgSlot::EMPTY }; HOST_MSG_CACHE_LEN]) };
}

const HOST_MSG_CACHE_LEN: usize = 16;

struct HostMsgSlot {
    pb_id: u64,
    epoch: u64,
    key: u64,
    bound_handle: i32,
    host_tid: u32,
    /// Mapped op for `CAP_IMPORT_TYPE_ID`, or [`HOT_CAP_MRU_EXPLICIT_OP`] for explicit `call.cap`.
    mapped_op: u32,
    handler: Option<Arc<dyn CapHandler>>,
}

impl HostMsgSlot {
    const EMPTY: Self = Self {
        pb_id: 0,
        epoch: 0,
        key: 0,
        bound_handle: 0,
        host_tid: 0,
        mapped_op: HOT_CAP_MRU_EXPLICIT_OP,
        handler: None,
    };
}

#[inline(always)]
const fn host_msg_cache_idx(key: u64) -> usize {
    let x = (key as usize) ^ ((key >> 16) as usize) ^ ((key >> 32) as usize);
    x & (HOST_MSG_CACHE_LEN - 1)
}

/// Drop all cached Universal B handler `Arc`s on this thread (called on carrier exit and domain
/// finish so host resources such as `HostFs` directory handles never outlive a run).
pub(crate) fn clear_host_msg_cache() {
    HOST_MSG_CACHE.with(|c| {
        if let Ok(mut table) = c.try_borrow_mut() {
            for slot in table.iter_mut() {
                slot.pb_id = 0;
                slot.handler = None;
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn host_msg_cache_put(
    pb_id: u64,
    epoch: u64,
    handle: i32,
    type_id: u32,
    op: u32,
    bound_handle: i32,
    host_tid: u32,
    mapped_op: u32,
    handler: Arc<dyn CapHandler>,
) {
    if (epoch & 1) != 0 {
        return;
    }
    let key = hot_cap_mru_key(handle, type_id, op);
    let idx = host_msg_cache_idx(key);
    HOST_MSG_CACHE.with(|c| {
        if let Ok(mut table) = c.try_borrow_mut() {
            let s = &mut table[idx];
            s.pb_id = pb_id;
            s.epoch = epoch;
            s.key = key;
            s.bound_handle = bound_handle;
            s.host_tid = host_tid;
            s.mapped_op = mapped_op;
            s.handler = Some(handler);
        }
    });
}

/// Lock-free, zero-`Arc::clone` dispatch for cached Universal B `CapKind::Host { msg: Some(_) }`
/// capabilities (`#3577`), shared by Cranelift's `cap_call_fast` and [`dispatch_cap_call`].
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dispatch_host_msg_cached(
    pb_id: u64,
    cur_epoch: u64,
    domain_id: temen_kernel::DomainId,
    ctx: ContextId,
    handle: i32,
    type_id: u32,
    op: u32,
    args: &[i64],
) -> Option<CapResult> {
    let key = hot_cap_mru_key(handle, type_id, op);
    let idx = host_msg_cache_idx(key);
    HOST_MSG_CACHE.with(|c| {
        let table = c.try_borrow().ok()?;
        let s = &table[idx];
        if ((s.pb_id ^ pb_id) | (s.epoch ^ cur_epoch) | (s.key ^ key)) == 0 {
            if let Some(ref handler) = s.handler {
                let eff_op = if s.mapped_op == HOT_CAP_MRU_EXPLICIT_OP {
                    op
                } else {
                    s.mapped_op
                };
                return Some(handler.call_ex(
                    domain_id,
                    ctx,
                    s.bound_handle,
                    s.host_tid,
                    eff_op,
                    args,
                    None,
                ));
            }
        }
        None
    })
}

/// Resolved Universal B `CapKind::Host { msg: Some(binding) }` entry returned by
/// [`resolve_host_msg_cap`].
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) struct ResolvedHostMsg {
    pub(crate) bound_handle: i32,
    pub(crate) host_tid: u32,
    pub(crate) eff_op: u32,
    pub(crate) mapped_op: u32,
    pub(crate) epoch: u64,
    pub(crate) handler: Arc<dyn CapHandler>,
}

/// Cold resolution of a Universal B `CapKind::Host { msg: Some(binding) }` capability for
/// `CraneliftBridge::cap_call_fast_miss` (`#3577`).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[cold]
#[inline(never)]
pub(crate) fn resolve_host_msg_cap(
    world: &DomainWorld,
    handle: i32,
    type_id: u32,
    op: u32,
) -> Option<ResolvedHostMsg> {
    if type_id == CAP_IMPORT_TYPE_ID {
        let import_idx = (op & 0xFFFF) as usize;
        let op_idx = (op >> 16) as usize;
        let pb = world.powerbox.lock_read();
        let ep = pb.epoch();
        let (bound_handle, remap) = pb.import_bindings.get(import_idx)?.as_ref()?;
        let &mapped = remap.get(op_idx)?;
        let (_, entry) = pb.caps.get_live(*bound_handle)?;
        if let CapKind::Host {
            type_id: host_tid,
            msg: Some(binding),
            ..
        } = &entry.kind
        {
            return Some(ResolvedHostMsg {
                bound_handle: *bound_handle,
                host_tid: *host_tid,
                eff_op: mapped,
                mapped_op: mapped,
                epoch: ep,
                handler: Arc::clone(&binding.handler),
            });
        }
        return None;
    }
    if matches!(
        type_id,
        CAP_SELF_TYPE_ID
            | CAP_ATTEST_TYPE_ID
            | CAP_IMPORT_ATTACH_TYPE_ID
            | CAP_DYN_TYPE_ID
            | cap_id::INSTANTIATOR
            | cap_id::CODE
            | cap_id::JIT
    ) {
        return None;
    }
    let pb = world.powerbox.lock_read();
    let ep = pb.epoch();
    let (_, entry) = pb.caps.get_live(handle)?;
    let non_builtin_generic =
        type_id == cap_id::GUEST_IMPL_BASE && temen_ir::is_non_builtin_iface(entry.type_id);
    if entry.type_id != type_id && !non_builtin_generic {
        return None;
    }
    if let CapKind::Host {
        type_id: host_tid,
        msg: Some(binding),
        ..
    } = &entry.kind
    {
        return Some(ResolvedHostMsg {
            bound_handle: handle,
            host_tid: *host_tid,
            eff_op: op,
            mapped_op: HOT_CAP_MRU_EXPLICIT_OP,
            epoch: ep,
            handler: Arc::clone(&binding.handler),
        });
    }
    None
}

/// Immutable per-domain snapshot of a Universal B `CapKind::Host { msg: Some(_) }` import slot
/// held directly on `CraneliftBridge` (`#3577`): avoids TLS lookup, `RefCell` borrow, and
/// `powerbox.lock_read()` on every `call.import` while `powerbox.epoch()` stays unchanged.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) struct CachedImportMsg {
    pub(crate) bound_handle: i32,
    pub(crate) host_tid: u32,
    pub(crate) remap: Box<[u32]>,
    pub(crate) handler: Arc<dyn CapHandler>,
    pub(crate) has_fast: bool,
}

/// Snapshot Universal B `CapKind::Host { msg: Some(_) }` import bindings for `CraneliftBridge`.
/// Returns `None` if no Universal B import bindings are present (zero allocation for compute /
/// non-msg domains) or if a powerbox mutation is in flight.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) fn snapshot_import_msg_bindings(
    world: &DomainWorld,
) -> Option<(u64, Box<[Option<CachedImportMsg>]>)> {
    let pb = world.powerbox.lock_read();
    let ep = pb.epoch();
    if (ep & 1) != 0 || pb.import_bindings.is_empty() {
        return None;
    }
    let mut any = false;
    let mut out = Vec::with_capacity(pb.import_bindings.len());
    for slot in &pb.import_bindings {
        let entry = slot.as_ref().and_then(|(h, remap)| {
            let (_, cap) = pb.caps.get_live(*h)?;
            if let CapKind::Host {
                type_id,
                msg: Some(binding),
                ..
            } = &cap.kind
            {
                let has_fast = binding.handler.supports_call_fast();
                Some(CachedImportMsg {
                    bound_handle: *h,
                    host_tid: *type_id,
                    remap: remap.clone().into_boxed_slice(),
                    handler: Arc::clone(&binding.handler),
                    has_fast,
                })
            } else {
                None
            }
        });
        if entry.is_some() {
            any = true;
        }
        out.push(entry);
    }
    any.then(|| (ep, out.into_boxed_slice()))
}

#[inline(always)]
fn hot_cap_mru_put(pb_id: u64, epoch: u64, mru_key: u64, val0: u64, mapped_op: u32) {
    HOT_CAP_MRU.with(|m| {
        m.pb.set(pb_id);
        m.epoch.set(epoch);
        m.key.set(mru_key);
        m.val.set(val0);
        m.op.set(mapped_op);
    });
}

#[inline(always)]
const fn hot_cap_mru_key(handle: i32, type_id: u32, op: u32) -> u64 {
    let lo = if type_id == CAP_IMPORT_TYPE_ID {
        op
    } else {
        handle as u32
    };
    (lo as u64) | ((type_id as u64) << 32)
}

/// L1-only MRU lookup with zero cold calls inside the inline path (`#3297`).
///
/// Using a single bitwise XOR/OR check collapses 3 separate branches and avoids spilling
/// caller-saved registers across an L2 fallback in `cap_fast_tramp_for::<CraneliftBridge>`.
#[inline(always)]
pub(crate) fn resolve_host_cap_mru_only(
    pb_id: u64,
    cur_epoch: u64,
    handle: i32,
    type_id: u32,
    op: u32,
) -> Option<(i32, u32, u32)> {
    let mru_key = hot_cap_mru_key(handle, type_id, op);
    HOT_CAP_MRU.with(|m| {
        if ((m.key.get() ^ mru_key) | (m.epoch.get() ^ cur_epoch) | (m.pb.get() ^ pb_id)) == 0 {
            let val = m.val.get();
            let host_tid = unpack_u32(val);
            let mapped = m.op.get();
            let eff_op = if mapped == HOT_CAP_MRU_EXPLICIT_OP {
                op
            } else {
                mapped
            };
            if host_tid != cap_id::STREAM || eff_op != 2 {
                return Some((unpack_i32(val), host_tid, eff_op));
            }
        }
        None
    })
}

/// Lock-free L1 MRU + L2 64-slot host capability resolution shared by Cranelift's register-ABI
/// fast path (`CraneliftBridge::cap_call_fast_miss`) and [`dispatch_cap_call`] (`#3286`).
///
/// Returns `Some((inner_handle, host_tid, eff_op))` for ready host-handled calls
/// (`TAG_HOST_HANDLE`, `TAG_FALLTHROUGH`, `TAG_HOST_IMPORT`), excluding `Stream.close` (`op == 2`).
#[inline(always)]
pub(crate) fn resolve_host_cap_fast(
    pb_id: u64,
    cur_epoch: u64,
    handle: i32,
    type_id: u32,
    op: u32,
) -> Option<(i32, u32, u32)> {
    if let Some(hit) = resolve_host_cap_mru_only(pb_id, cur_epoch, handle, type_id, op) {
        return Some(hit);
    }
    let mru_key = hot_cap_mru_key(handle, type_id, op);
    let (val, hit_op) = resolve_host_cap_fast_l2(pb_id, cur_epoch, handle, type_id, op, mru_key);
    if hit_op != 0 {
        Some((unpack_i32(val), unpack_u32(val), hit_op as u32))
    } else {
        None
    }
}

/// Cold L2 lookup in the 64-slot `CAP_FAST_CACHE`, returning `(packed_val, eff_op | (1 << 32))`
/// in `(rax, rdx)` (16 bytes, zero `sret` stack spill) or `(0, 0)` on miss.
#[cold]
#[inline(never)]
fn resolve_host_cap_fast_l2(
    pb_id: u64,
    cur_epoch: u64,
    handle: i32,
    type_id: u32,
    op: u32,
    mru_key: u64,
) -> (u64, u64) {
    if type_id == CAP_IMPORT_TYPE_ID {
        if let Some(hit) = cap_cache_get(pb_id, cur_epoch, u64::from(op)) {
            if hit.tag == TAG_HOST_IMPORT {
                let host_tid = unpack_u32(hit.val0);
                if host_tid != cap_id::STREAM || hit.aux_u32 != 2 {
                    hot_cap_mru_put(pb_id, cur_epoch, mru_key, hit.val0, hit.aux_u32);
                    return (hit.val0, u64::from(hit.aux_u32) | (1u64 << 32));
                }
            }
        }
        return (0, 0);
    }
    if type_id == CAP_SELF_TYPE_ID
        || type_id == CAP_ATTEST_TYPE_ID
        || type_id == CAP_IMPORT_ATTACH_TYPE_ID
        || type_id == CAP_DYN_TYPE_ID
    {
        return (0, 0);
    }
    if let Some(hit) = cap_cache_get(pb_id, cur_epoch, mru_key) {
        match hit.tag {
            TAG_HOST_HANDLE => {
                let host_tid = unpack_u32(hit.val0);
                if !(host_tid == cap_id::STREAM && op == 2) {
                    hot_cap_mru_put(pb_id, cur_epoch, mru_key, hit.val0, HOT_CAP_MRU_EXPLICIT_OP);
                    return (hit.val0, u64::from(op) | (1u64 << 32));
                }
            }
            TAG_FALLTHROUGH => {
                let val = pack_i32_u32(handle, type_id);
                hot_cap_mru_put(pb_id, cur_epoch, mru_key, val, HOT_CAP_MRU_EXPLICIT_OP);
                return (val, u64::from(op) | (1u64 << 32));
            }
            _ => {}
        }
    }
    (0, 0)
}

#[inline(always)]
fn cap_cache_get(pb_id: u64, epoch: u64, key0: u64) -> Option<CapCacheSlot> {
    CAP_FAST_CACHE.with(|table| {
        let slot = table[cap_cache_idx(key0)].get();
        if slot.pb_id == pb_id && slot.epoch == epoch && slot.key0 == key0 {
            Some(slot)
        } else {
            None
        }
    })
}

#[inline]
fn cap_cache_put(slot: CapCacheSlot) {
    CAP_FAST_CACHE.with(|table| {
        table[cap_cache_idx(slot.key0)].set(slot);
    });
    match slot.tag {
        TAG_HOST_HANDLE => hot_cap_mru_put(
            slot.pb_id,
            slot.epoch,
            slot.key0,
            slot.val0,
            HOT_CAP_MRU_EXPLICIT_OP,
        ),
        TAG_FALLTHROUGH => hot_cap_mru_put(
            slot.pb_id,
            slot.epoch,
            slot.key0,
            slot.key0,
            HOT_CAP_MRU_EXPLICIT_OP,
        ),
        TAG_HOST_IMPORT => hot_cap_mru_put(
            slot.pb_id,
            slot.epoch,
            pack_i32_u32(slot.key0 as i32, CAP_IMPORT_TYPE_ID),
            slot.val0,
            slot.aux_u32,
        ),
        _ => {}
    }
}

#[inline(always)]
fn write_ready_out(src: &[i64], nres: usize, out: &mut [i64]) {
    let n = src.len().min(nres);
    if n == 1 && nres == 1 {
        out[0] = src[0];
    } else {
        out[..n].copy_from_slice(&src[..n]);
        if n < nres {
            out[n..nres].fill(0);
        }
    }
}

/// Write a ready `CapResult` directly into the caller's `out` buffer, keeping hot replies inside
/// the compact `<= 24`-byte [`DispatchOutcome`].
#[inline(always)]
fn deliver_cap_result(
    world: &Arc<DomainWorld>,
    res: CapResult,
    nresults: u8,
    out: &mut [i64],
) -> DispatchOutcome {
    let nres = usize::from(nresults);
    if nres <= out.len() {
        match res {
            CapResult::Ready0 => {
                if nres > 0 {
                    out[..nres].fill(0);
                }
                return DispatchOutcome::Ready;
            }
            CapResult::Ready1(v) => {
                if nres == 1 {
                    out[0] = v;
                } else if nres > 0 {
                    out[0] = v;
                    out[1..nres].fill(0);
                }
                return DispatchOutcome::Ready;
            }
            CapResult::Ready2(a, b) => {
                write_ready_out(&[a, b], nres, out);
                return DispatchOutcome::Ready;
            }
            CapResult::Kernel(CapOutcome::Ready(vals)) => {
                write_ready_out(&vals, nres, out);
                return DispatchOutcome::Ready;
            }
            CapResult::Kernel(CapOutcome::Trap(t)) => return DispatchOutcome::Trap(t),
            other => return deliver_cap_result_cold(world, other, nres, out),
        }
    }
    deliver_cap_result_cold(world, res, nres, out)
}

#[cold]
#[inline(never)]
fn deliver_cap_result_cold(
    world: &Arc<DomainWorld>,
    res: CapResult,
    nres: usize,
    out: &mut [i64],
) -> DispatchOutcome {
    match finish_host_cap_result(world, res) {
        CapResult::Ready0 if nres <= out.len() => {
            if nres > 0 {
                out[..nres].fill(0);
            }
            DispatchOutcome::Ready
        }
        CapResult::Ready1(v) if nres <= out.len() => {
            write_ready_out(&[v], nres, out);
            DispatchOutcome::Ready
        }
        CapResult::Ready2(a, b) if nres <= out.len() => {
            write_ready_out(&[a, b], nres, out);
            DispatchOutcome::Ready
        }
        CapResult::Kernel(CapOutcome::Ready(vals)) if nres <= out.len() => {
            write_ready_out(&vals, nres, out);
            DispatchOutcome::Ready
        }
        CapResult::Kernel(CapOutcome::Trap(t)) => DispatchOutcome::Trap(t),
        other => DispatchOutcome::Slow(Box::new(SlowDispatchOutcome::Result(other))),
    }
}

/// Unified capability dispatch entry point shared by BOTH `Engine::Bytecode` (`driver.rs`,
/// `debug.rs`) and `Engine::Cranelift` (`cranelift.rs`) (Invariant 15, `#2954`).
///
/// Hot hits (`CapKind::Host`, non-strict fallthrough, bound host imports, and Cranelift
/// `Jit.invoke`) resolve lock-free via [`CAP_FAST_CACHE`] and write ready replies directly into
/// `out`. Cache misses, `Stream.close`, and cold built-in ops tail-call
/// [`dispatch_cap_call_slow`].
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn dispatch_cap_call(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    handle: i32,
    type_id: u32,
    op: u32,
    args: &[i64],
    nresults: u8,
    out: &mut [i64],
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
    mem: Option<&dyn GuestMem>,
) -> DispatchOutcome {
    if let Some(ref stats) = world.observe_stats {
        stats.add_cap_call();
    }
    if !world.has_external_powerbox && usize::from(nresults) <= out.len() {
        let pb_id = world.powerbox.id();
        let cur_epoch = world.powerbox.epoch();
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if type_id == cap_id::JIT && op == 1 {
            if let Some(&raw_code_h) = args.first() {
                if args.len() <= usize::from(u16::MAX) {
                    let key0 = pack_i32_u32(handle, (raw_code_h as i32) as u32);
                    if let Some(hit) = cap_cache_get(pb_id, cur_epoch, key0) {
                        if hit.tag == jit_invoke_tag(args.len(), nresults) && hit.val0 != 0 {
                            return DispatchOutcome::InvokeJitFast {
                                tramp: hit.val0 as usize,
                                got: hit.got,
                            };
                        }
                    }
                }
            }
        }
        if let Some((inner_handle, host_tid, eff_op)) =
            resolve_host_cap_fast(pb_id, cur_epoch, handle, type_id, op)
        {
            let res = world.caps.call_ex(
                world.domain.id,
                ctx,
                inner_handle,
                host_tid,
                eff_op,
                args,
                mem,
            );
            if world.observe_stats.is_some() {
                observe_stream_write_cold(world, inner_handle, host_tid, eff_op, args, mem, &res);
            }
            return deliver_cap_result(world, res, nresults, out);
        }
        if let Some(res) = dispatch_host_msg_cached(
            pb_id,
            cur_epoch,
            world.domain.id,
            ctx,
            handle,
            type_id,
            op,
            args,
        ) {
            return deliver_cap_result(world, res, nresults, out);
        }
    }
    dispatch_cap_call_slow(
        world, carrier_id, ctx, kind, handle, type_id, op, args, nresults, out, fuel, tls,
        parallel, mem,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dispatch_cap_call_slow(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    handle: i32,
    type_id: u32,
    op: u32,
    args: &[i64],
    nresults: u8,
    out: &mut [i64],
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
    mem: Option<&dyn GuestMem>,
) -> DispatchOutcome {
    match dispatch_cap_call_slow_inner(
        world, carrier_id, ctx, kind, handle, type_id, op, args, nresults, fuel, tls, parallel, mem,
    ) {
        SlowDispatchOutcome::Result(res) => deliver_cap_result(world, res, nresults, out),
        other => DispatchOutcome::Slow(Box::new(other)),
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_cap_call_slow_inner(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    handle: i32,
    type_id: u32,
    op: u32,
    args: &[i64],
    nresults: u8,
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
    mem: Option<&dyn GuestMem>,
) -> SlowDispatchOutcome {
    // 0. Embedder-owned external powerbox bridge (`temen-run` Stage 2e cutover).
    if world.has_external_powerbox
        && !(type_id == CAP_SELF_TYPE_ID && op == self_op::FUEL_REMAINING)
        && type_id != CAP_ATTEST_TYPE_ID
    {
        return SlowDispatchOutcome::Result(call_host_cap(
            world, ctx, handle, type_id, op, args, mem,
        ));
    }

    // #2361: enforce exact result count and minimum arg count for every engine-served op before
    // running the op (`temen_ir::served_contract`).
    if let Some((req_args, req_results)) = temen_ir::served_contract(type_id, op) {
        if args.len() < req_args.len() || usize::from(nresults) != req_results.len() {
            return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                Trap::CapFault,
            )));
        }
    }

    // 1. Reflection & self-service (`CAP_SELF_TYPE_ID`).
    if type_id == CAP_SELF_TYPE_ID {
        if op == self_op::EXEC_MODULE {
            return SlowDispatchOutcome::Result(dispatch_self_exec(world, kind, args));
        }
        return SlowDispatchOutcome::Result(CapResult::Kernel(dispatch_self(
            world, carrier_id, ctx, kind, op, args, fuel, tls, parallel,
        )));
    }

    // 1b. Non-interposable platform attestation & trust queries (`CAP_ATTEST_TYPE_ID`, `#3263`).
    if type_id == CAP_ATTEST_TYPE_ID {
        return SlowDispatchOutcome::Result(CapResult::Kernel(dispatch_attest(world, op, args)));
    }

    // 2. Runtime rebind (`Inst::ImportAttach`).
    if type_id == CAP_IMPORT_ATTACH_TYPE_ID {
        return SlowDispatchOutcome::Result(CapResult::Kernel(dispatch_import_attach(
            world, op, args,
        )));
    }

    // 3. Bound import call (`Inst::CallImport` / `Inst::CallSym`).
    if type_id == CAP_IMPORT_TYPE_ID {
        let import_idx = (op & 0xFFFF) as usize;
        let op_idx = (op >> 16) as usize;
        enum BoundLookup {
            Host {
                bound_handle: i32,
                type_id: u32,
                inner_handle: i32,
                mapped_op: u32,
                epoch: u64,
            },
            HostMsg {
                bound_handle: i32,
                type_id: u32,
                mapped_op: u32,
                epoch: u64,
                handler: Arc<dyn CapHandler>,
            },
            Other {
                bound_handle: i32,
                cap_kind: CapKind,
                mapped_op: u32,
            },
            Missing,
        }
        let binding = {
            let pb = world.powerbox.lock_read();
            let ep = pb.epoch();
            pb.import_bindings
                .get(import_idx)
                .and_then(|b| b.as_ref())
                .and_then(|(h, remap)| {
                    let &mapped = remap.get(op_idx)?;
                    let (_, entry) = pb.caps.get_live(*h)?;
                    Some(match &entry.kind {
                        CapKind::Host {
                            type_id,
                            inner_handle,
                            msg: None,
                            ..
                        } => BoundLookup::Host {
                            bound_handle: *h,
                            type_id: *type_id,
                            inner_handle: *inner_handle,
                            mapped_op: mapped,
                            epoch: ep,
                        },
                        CapKind::Host {
                            type_id,
                            msg: Some(binding),
                            ..
                        } => BoundLookup::HostMsg {
                            bound_handle: *h,
                            type_id: *type_id,
                            mapped_op: mapped,
                            epoch: ep,
                            handler: Arc::clone(&binding.handler),
                        },
                        other => BoundLookup::Other {
                            bound_handle: *h,
                            cap_kind: other.clone(),
                            mapped_op: mapped,
                        },
                    })
                })
                .unwrap_or(BoundLookup::Missing)
        };
        return match binding {
            BoundLookup::Host {
                bound_handle,
                type_id: host_tid,
                inner_handle,
                mapped_op,
                epoch,
            } => {
                if !(host_tid == cap_id::STREAM && mapped_op == 2) {
                    cap_cache_put(CapCacheSlot {
                        pb_id: world.powerbox.id(),
                        epoch,
                        key0: u64::from(op),
                        val0: pack_i32_u32(inner_handle, host_tid),
                        tag: TAG_HOST_IMPORT,
                        aux_u32: mapped_op,
                        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                        got: temen_jit::kernel_engine::KernelGotHandle::NULL,
                    });
                }
                SlowDispatchOutcome::Result(dispatch_host_cap(
                    world,
                    ctx,
                    bound_handle,
                    host_tid,
                    inner_handle,
                    mapped_op,
                    args,
                    mem,
                ))
            }
            BoundLookup::HostMsg {
                bound_handle,
                type_id: host_tid,
                mapped_op,
                epoch,
                handler,
            } => {
                let res = handler.call_ex(
                    world.domain.id,
                    ctx,
                    bound_handle,
                    host_tid,
                    mapped_op,
                    args,
                    None,
                );
                if world.powerbox.epoch() == epoch {
                    host_msg_cache_put(
                        world.powerbox.id(),
                        epoch,
                        handle,
                        type_id,
                        op,
                        bound_handle,
                        host_tid,
                        mapped_op,
                        handler,
                    );
                }
                SlowDispatchOutcome::Result(finish_host_cap_result(world, res))
            }
            BoundLookup::Other {
                bound_handle,
                cap_kind,
                mapped_op,
            } => dispatch_powerbox_entry(
                world,
                carrier_id,
                ctx,
                kind,
                bound_handle,
                &cap_kind,
                mapped_op,
                args,
                nresults,
                fuel,
                tls,
                parallel,
                mem,
            ),
            BoundLookup::Missing => {
                SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(Trap::CapFault)))
            }
        };
    }

    // 4. Dynamic handle call (`Inst::CallImportDyn`).
    if type_id == CAP_DYN_TYPE_ID {
        let ty_idx = op & 0xFFFF;
        let op_idx = (op >> 16) as usize;
        let img = world.image();
        let Some(req_ops) = img.interface_named_ops(ty_idx) else {
            return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                Trap::CapFault,
            )));
        };
        let resolved = {
            let pb = world.powerbox.lock_read();
            match pb.caps.name(handle) {
                Named::Live(slot) => {
                    let entry = pb.caps.get(slot).unwrap();
                    entry_covers_ops(entry, &req_ops).and_then(|remap| {
                        remap.get(op_idx).copied().map(|m| (entry.kind.clone(), m))
                    })
                }
                Named::Spent | Named::Forged => None,
            }
        };
        let Some((cap_kind, mapped_op)) = resolved else {
            return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                Trap::CapFault,
            )));
        };
        return dispatch_powerbox_entry(
            world, carrier_id, ctx, kind, handle, &cap_kind, mapped_op, args, nresults, fuel, tls,
            parallel, mem,
        );
    }

    // 5. Powerbox lookup for explicit `call.cap` handles.
    // Fast-path `CapKind::Host` and `CapKind::Jit` into copyable scalars so hot misses never
    // clone/drop `CapKind` and populate `CAP_FAST_CACHE`.
    enum CapLookup {
        Host {
            type_id: u32,
            inner_handle: i32,
            epoch: u64,
        },
        HostMsg {
            type_id: u32,
            epoch: u64,
            handler: Arc<dyn CapHandler>,
        },
        Jit {
            table_idx: u32,
        },
        Live(CapKind),
        TypeMismatch,
        Spent,
        Forged {
            active: bool,
            strict: bool,
            epoch: u64,
        },
    }
    let lookup = {
        let pb = world.powerbox.lock_read();
        let ep = pb.epoch();
        match pb.caps.name(handle) {
            Named::Live(slot) => match pb.caps.get(slot) {
                Some(entry) => {
                    let non_builtin_generic = type_id == cap_id::GUEST_IMPL_BASE
                        && temen_ir::is_non_builtin_iface(entry.type_id);
                    if entry.type_id == type_id || non_builtin_generic {
                        match &entry.kind {
                            CapKind::Host {
                                type_id: host_tid,
                                inner_handle,
                                msg: None,
                                ..
                            } => CapLookup::Host {
                                type_id: *host_tid,
                                inner_handle: *inner_handle,
                                epoch: ep,
                            },
                            CapKind::Host {
                                type_id: host_tid,
                                msg: Some(binding),
                                ..
                            } => CapLookup::HostMsg {
                                type_id: *host_tid,
                                epoch: ep,
                                handler: Arc::clone(&binding.handler),
                            },
                            CapKind::Jit { table_idx, .. } => CapLookup::Jit {
                                table_idx: *table_idx,
                            },
                            other => CapLookup::Live(other.clone()),
                        }
                    } else {
                        CapLookup::TypeMismatch
                    }
                }
                None => CapLookup::TypeMismatch,
            },
            Named::Spent => CapLookup::Spent,
            Named::Forged => CapLookup::Forged {
                active: pb.active,
                strict: pb.strict,
                epoch: ep,
            },
        }
    };

    // Never cache `type_id`s that have `temen_ir::served_contract` entries so cache hits can skip
    // the contract check unconditionally.
    let cacheable_type_id = !matches!(type_id, cap_id::INSTANTIATOR | cap_id::CODE | cap_id::JIT);

    match lookup {
        CapLookup::Host {
            type_id: host_tid,
            inner_handle,
            epoch,
        } => {
            if cacheable_type_id {
                cap_cache_put(CapCacheSlot {
                    pb_id: world.powerbox.id(),
                    epoch,
                    key0: pack_i32_u32(handle, type_id),
                    val0: pack_i32_u32(inner_handle, host_tid),
                    tag: TAG_HOST_HANDLE,
                    aux_u32: 0,
                    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                    got: temen_jit::kernel_engine::KernelGotHandle::NULL,
                });
            }
            SlowDispatchOutcome::Result(dispatch_host_cap(
                world,
                ctx,
                handle,
                host_tid,
                inner_handle,
                op,
                args,
                mem,
            ))
        }
        CapLookup::HostMsg {
            type_id: host_tid,
            epoch,
            handler,
        } => {
            let res = handler.call_ex(world.domain.id, ctx, handle, host_tid, op, args, None);
            if cacheable_type_id && world.powerbox.epoch() == epoch {
                host_msg_cache_put(
                    world.powerbox.id(),
                    epoch,
                    handle,
                    type_id,
                    op,
                    handle,
                    host_tid,
                    HOT_CAP_MRU_EXPLICIT_OP,
                    handler,
                );
            }
            SlowDispatchOutcome::Result(finish_host_cap_result(world, res))
        }
        CapLookup::Jit { table_idx } => {
            dispatch_jit_cap(world, handle, table_idx as usize, op, args, nresults)
        }
        CapLookup::Live(cap_kind) => dispatch_powerbox_entry(
            world, carrier_id, ctx, kind, handle, &cap_kind, op, args, nresults, fuel, tls,
            parallel, mem,
        ),
        CapLookup::TypeMismatch => {
            SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(Trap::CapFault)))
        }
        CapLookup::Spent => SlowDispatchOutcome::Result(CapResult::ready1(errno::EBADF)),
        CapLookup::Forged {
            active,
            strict,
            epoch,
        } => {
            if strict {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                    Trap::CapFault,
                )));
            }
            let is_builtin = matches!(
                type_id,
                cap_id::INSTANTIATOR
                    | cap_id::MODULE_LOADER
                    | cap_id::CODE
                    | cap_id::BUDGET
                    | cap_id::SHARED_REGION
                    | cap_id::POST
                    | cap_id::FREEZE_AUTHORITY
                    | cap_id::JIT
                    | cap_id::ATTESTER
            );
            if active && is_builtin {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                    Trap::CapFault,
                )));
            }
            if cacheable_type_id {
                cap_cache_put(CapCacheSlot {
                    pb_id: world.powerbox.id(),
                    epoch,
                    key0: pack_i32_u32(handle, type_id),
                    val0: 0,
                    tag: TAG_FALLTHROUGH,
                    aux_u32: 0,
                    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                    got: temen_jit::kernel_engine::KernelGotHandle::NULL,
                });
            }
            // Fall through to embedder-provided `RunConfig::caps` (preserves all direct-CapHandler
            // tests and custom host capabilities).
            SlowDispatchOutcome::Result(call_host_cap(world, ctx, handle, type_id, op, args, mem))
        }
    }
}

/// Shared host-capability invocation path (Invariant 15).
#[allow(clippy::too_many_arguments)]
#[inline]
fn dispatch_host_cap(
    world: &Arc<DomainWorld>,
    ctx: ContextId,
    handle: i32,
    type_id: u32,
    inner_handle: i32,
    op: u32,
    args: &[i64],
    mem: Option<&dyn GuestMem>,
) -> CapResult {
    let res = call_host_cap(world, ctx, inner_handle, type_id, op, args, mem);
    if type_id == cap_id::STREAM && op == 2 {
        let closed_ok = match &res {
            CapResult::Ready0 => true,
            CapResult::Ready1(v) | CapResult::Ready2(v, _) => *v == 0,
            CapResult::Kernel(CapOutcome::Ready(v)) => v.first().copied().unwrap_or(0) == 0,
            _ => false,
        };
        if closed_ok {
            let slot = temen_ir::handles::slot_of(handle);
            world.powerbox.lock_mut().caps.retire(slot);
        }
    }
    res
}

/// When `observe_domains` is enabled, attribute successful host `Stream::write` (`op == 1`) bytes
/// to the calling domain (`stdout` vs `stderr`) so every `DomainCard` shows its own output (#3423).
#[cold]
#[inline(never)]
fn observe_stream_write_cold(
    world: &Arc<DomainWorld>,
    inner_handle: i32,
    type_id: u32,
    op: u32,
    args: &[i64],
    mem: Option<&dyn GuestMem>,
    res: &CapResult,
) {
    if type_id != cap_id::STREAM || op != 1 {
        return;
    }
    let Some(obs) = world.runtime.observer() else {
        return;
    };
    let written = match res {
        CapResult::Ready1(n) | CapResult::Ready2(n, _) if *n > 0 => *n as usize,
        CapResult::Kernel(CapOutcome::Ready(v)) => match v.first().copied() {
            Some(n) if n > 0 => n as usize,
            _ => return,
        },
        _ => return,
    };
    let Some(&ptr_raw) = args.first() else {
        return;
    };
    if ptr_raw < 0 {
        return;
    }
    let count = written.min(crate::observe::DOMAIN_IO_TAP_LIMIT);
    let mut buf = vec![0u8; count];
    let ok = if let Some(m) = mem {
        m.read_bytes(ptr_raw as u64, &mut buf).is_ok()
    } else if let Some(m) = world.guest_mem_arc() {
        m.read_bytes(ptr_raw as u64, &mut buf).is_ok()
    } else {
        false
    };
    if !ok {
        return;
    }
    let is_stderr = {
        let pb = world.powerbox.lock_read();
        let found = pb.caps.live().find_map(|(_, entry)| match &entry.kind {
            CapKind::Host {
                inner_handle: h, ..
            } if *h == inner_handle => Some(entry.label.as_deref() == Some("stderr")),
            _ => None,
        });
        found.unwrap_or(inner_handle == 2)
    };
    obs.record_stream_write(world.domain.id.0, is_stderr, &buf);
}

/// Invoke `world.caps.call_ex` and finish any host-side powerbox mutation results.
#[inline]
fn call_host_cap(
    world: &Arc<DomainWorld>,
    ctx: ContextId,
    handle: i32,
    type_id: u32,
    op: u32,
    args: &[i64],
    mem: Option<&dyn GuestMem>,
) -> CapResult {
    let res = world
        .caps
        .call_ex(world.domain.id, ctx, handle, type_id, op, args, mem);
    if world.observe_stats.is_some() {
        observe_stream_write_cold(world, handle, type_id, op, args, mem, &res);
    }
    finish_host_cap_result(world, res)
}

/// Convert host-side capability results that mint or retire a powerbox entry
/// (`MintSharedRegion`, `CloseHandleAndReturn`) into the return value before reaching the driver.
#[inline]
pub(crate) fn finish_host_cap_result(world: &Arc<DomainWorld>, res: CapResult) -> CapResult {
    match res {
        CapResult::MintSharedRegion {
            mem,
            outside_writers,
        } => mint_shared_region_cap(world, *mem, outside_writers),
        CapResult::MintHostCap(handler) => mint_host_cap(world, handler),
        CapResult::CloseHandleAndReturn { handle, result } => {
            close_handle_and_return(world, handle, result)
        }
        other => other,
    }
}

#[cold]
#[inline(never)]
fn mint_host_cap(world: &Arc<DomainWorld>, handler: Arc<dyn CapHandler>) -> CapResult {
    let mut pb = world.powerbox.lock_mut();
    let entry = CapEntry {
        type_id: cap_id::GUEST_IMPL_BASE,
        label: None,
        kind: CapKind::HostObj(handler),
        trust: TrustLabel::Untrusted,
    };
    let ret = match pb.insert(entry, None) {
        Ok(h) => i64::from(h),
        Err(e) => e,
    };
    CapResult::Ready1(ret)
}

#[cold]
#[inline(never)]
fn close_handle_and_return(world: &Arc<DomainWorld>, handle: i32, result: i64) -> CapResult {
    let retired = {
        let mut pb = world.powerbox.lock_mut();
        if let Named::Live(slot) = pb.caps.name(handle) {
            pb.caps.retire(slot)
        } else {
            None
        }
    };
    drop(retired);
    CapResult::Kernel(CapOutcome::Ready(vec![result]))
}

#[cold]
#[inline(never)]
fn mint_shared_region_cap(
    world: &Arc<DomainWorld>,
    mem: temen_mem::SharedMem,
    outside_writers: bool,
) -> CapResult {
    let rid = world.runtime.alloc_region_id();
    let space = world.runtime.alloc_shared_mem_space();
    let reg = RuntimeSharedRegion::from_shared_mem(mem, rid, space, outside_writers);
    let mut pb = world.powerbox.lock_mut();
    let entry = CapEntry {
        type_id: cap_id::SHARED_REGION,
        label: None,
        kind: CapKind::SharedRegion {
            region: reg,
            writable: true,
        },
        trust: TrustLabel::Untrusted,
    };
    let ret = match pb.insert(entry, None) {
        Ok(h) => i64::from(h),
        Err(e) => e,
    };
    CapResult::Kernel(CapOutcome::Ready(vec![ret]))
}

// ---- `CAP_SELF_TYPE_ID` reflection & live-callee serving (`svc.poll` / `svc.wait`) -------------

/// FORK.md §8.6 — `CAP_SELF` op 14 (`exec_module(module_h, grants_ptr, grants_n, entry, size_log2)`):
/// replace the calling domain's image in place with the granted `Module` handle, carrying over the
/// powerbox args region packed at `temen_ir::module_args_base()` (`[argc, envc, strings...]`).
/// Returns `-errno` on refusal; never returns on success.
fn dispatch_self_exec(world: &Arc<DomainWorld>, kind: ContextKind, args: &[i64]) -> CapResult {
    if kind != ContextKind::Root || world.is_durable_run() {
        return CapResult::Kernel(CapOutcome::Ready(vec![errno::EINVAL]));
    }
    let module_h = *args.first().unwrap_or(&-1) as i32;
    let grants_ptr = *args.get(1).unwrap_or(&0) as u64;
    let grants_n = *args.get(2).unwrap_or(&0) as u64;
    let Some(mem) = world.guest_mem_arc() else {
        return CapResult::Kernel(CapOutcome::Ready(vec![errno::EINVAL]));
    };

    let (keep_handles, named_grants) = if grants_n > 0 {
        if grants_n > 256 {
            return CapResult::Kernel(CapOutcome::Ready(vec![errno::EINVAL]));
        }
        let Some(byte_len) = grants_n.checked_mul(16).map(|n| n as usize) else {
            return CapResult::Kernel(CapOutcome::Ready(vec![errno::EINVAL]));
        };
        let mut raw = vec![0u8; byte_len];
        if mem.read_bytes(grants_ptr, &mut raw).is_err() {
            return CapResult::Kernel(CapOutcome::Ready(vec![errno::EINVAL]));
        }
        let mut keeps = Vec::with_capacity(grants_n as usize);
        let mut named = Vec::with_capacity(grants_n as usize);
        for chunk in raw.chunks_exact(16) {
            let name_ptr = u32::from_le_bytes(chunk[0..4].try_into().unwrap()) as u64;
            let name_len = u32::from_le_bytes(chunk[4..8].try_into().unwrap()) as usize;
            let h = i32::from_le_bytes(chunk[8..12].try_into().unwrap());
            if name_len > MAX_GRANT_NAME {
                return CapResult::Kernel(CapOutcome::Ready(vec![errno::EINVAL]));
            }
            let mut nbuf = vec![0u8; name_len];
            if name_len > 0 && mem.read_bytes(name_ptr, &mut nbuf).is_err() {
                return CapResult::Kernel(CapOutcome::Ready(vec![errno::EINVAL]));
            }
            let Ok(name) = String::from_utf8(nbuf) else {
                return CapResult::Kernel(CapOutcome::Ready(vec![errno::EINVAL]));
            };
            keeps.push(h);
            named.push((name, h));
        }
        (Some(keeps), Some(named))
    } else {
        (None, None)
    };

    // Carry over the caller-packed `{argc: u32, envc: u32, NUL-strings...}` args region from
    // `[module_args_base(), module_args_end())` (#801 / #1094). Scan the exact packed length from
    // `argc + envc` NUL-terminated strings so we never overwrite unrelated pages past the blob.
    let args_base = temen_ir::module_args_base();
    let args_end = temen_ir::module_args_end().min(mem.window_size());
    let mut carried_args = None;
    if args_end > args_base + 8 {
        let max_len = (args_end - args_base) as usize;
        let mut buf = vec![0u8; max_len];
        if mem.read_bytes(args_base, &mut buf).is_ok() {
            let argc = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
            let envc = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
            let total_strs = argc.saturating_add(envc);
            let mut pos = 8usize;
            let mut found = 0usize;
            while found < total_strs && pos < buf.len() {
                if buf[pos] == 0 {
                    found += 1;
                }
                pos += 1;
            }
            if total_strs > 0 && found == total_strs {
                buf.truncate(pos);
                carried_args = Some(buf);
            } else if total_strs == 0 {
                buf.truncate(8);
                carried_args = Some(buf);
            } else {
                carried_args = Some(buf);
            }
        }
    }

    let caps = Arc::clone(&world.caps);
    CapResult::ReplaceImage(Box::new(ReplaceImagePlan {
        source: ExecImageSource::GrantedHandle(module_h),
        args_blob: carried_args,
        keep_handles,
        named_grants,
        on_commit: Box::new(move |remap| caps.on_exec_commit(remap)),
        on_rollback: None,
    }))
}

fn val_type_schema_code(t: temen_ir::ValType) -> u8 {
    match t {
        temen_ir::ValType::I32 => 0,
        temen_ir::ValType::I64 => 1,
        temen_ir::ValType::F32 => 2,
        temen_ir::ValType::F64 => 3,
        temen_ir::ValType::Ref => 4,
        temen_ir::ValType::Cap => 5,
        temen_ir::ValType::V128 => 6,
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_self(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    op: u32,
    args: &[i64],
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
) -> CapOutcome {
    match op {
        // op 0: `self.count() -> i32`
        0 => {
            let pb = world.powerbox.lock_read();
            let count = pb.caps.live().count() as i64;
            CapOutcome::Ready(vec![count])
        }
        // op 1: `self.get(idx) -> (handle, type_id)` (OOB -> `Trap::Malformed`, matching oracle)
        1 => {
            let idx = *args.first().unwrap_or(&-1);
            if idx < 0 {
                return CapOutcome::Trap(Trap::Malformed);
            }
            let pb = world.powerbox.lock_read();
            let res = if let Some((slot, entry)) = pb.caps.live().nth(idx as usize) {
                let h = pb.caps.handle(slot);
                CapOutcome::Ready(vec![i64::from(h), i64::from(entry.type_id)])
            } else {
                CapOutcome::Trap(Trap::Malformed)
            };
            res
        }
        // op 2: `self.resolve(ptr, len) -> handle | -EINVAL | -EFAULT`
        2 => {
            let Some(mem) = world.guest_mem_arc() else {
                return CapOutcome::Ready(vec![errno::EFAULT]);
            };
            let ptr = *args.first().unwrap_or(&0) as u64;
            let len = *args.get(1).unwrap_or(&0) as u64;
            if len > MAX_GRANT_NAME as u64 {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let mut buf = vec![0u8; len as usize];
            if mem.read_bytes(ptr, &mut buf).is_err() {
                return CapOutcome::Ready(vec![errno::EFAULT]);
            }
            let Ok(name) = std::str::from_utf8(&buf) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let pb = world.powerbox.lock_read();
            let res = pb
                .names
                .get(name)
                .copied()
                .filter(|&h| pb.caps.get_live(h).is_some())
                .map_or(errno::EINVAL, i64::from);
            CapOutcome::Ready(vec![res])
        }
        // op 3: `self.label(h, ptr, cap) -> len | 0 | -EFAULT`
        3 => {
            let h = *args.first().unwrap_or(&0) as i32;
            let ptr = *args.get(1).unwrap_or(&0) as u64;
            let cap = *args.get(2).unwrap_or(&0) as u64;
            let label = {
                let pb = world.powerbox.lock_read();
                pb.caps.get_live(h).and_then(|(_, e)| e.label.clone())
            };
            let Some(label) = label else {
                return CapOutcome::Ready(vec![0]);
            };
            let len = label.len() as u64;
            if len <= cap {
                let Some(mem) = world.guest_mem_arc() else {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                };
                if mem.write_bytes(ptr, label.as_bytes()).is_err() {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                }
            }
            CapOutcome::Ready(vec![len as i64])
        }
        // op 4 (`self_op::LIST`): `self.list(ptr, cap) -> len | -EFAULT` (packed `{h:i32, tid:u32, len:u32, bytes}`)
        self_op::LIST => {
            let ptr = *args.first().unwrap_or(&0) as u64;
            let cap = *args.get(1).unwrap_or(&0) as u64;
            let mut rows: Vec<(i32, u32, String)> = {
                let pb = world.powerbox.lock_read();
                pb.names
                    .iter()
                    .filter_map(|(name, &h)| {
                        let (_, entry) = pb.caps.get_live(h)?;
                        Some((h, entry.type_id, name.clone()))
                    })
                    .collect()
            };
            rows.sort_by(|a, b| a.2.cmp(&b.2));
            let mut buf = Vec::new();
            for (h, tid, name) in &rows {
                buf.extend_from_slice(&h.to_le_bytes());
                buf.extend_from_slice(&tid.to_le_bytes());
                buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
                buf.extend_from_slice(name.as_bytes());
            }
            let len = buf.len() as u64;
            if len <= cap {
                let Some(mem) = world.guest_mem_arc() else {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                };
                if mem.write_bytes(ptr, &buf).is_err() {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                }
            }
            CapOutcome::Ready(vec![len as i64])
        }
        // op 5 (`self_op::SCHEMA`): `self.schema(tid, ptr, cap) -> len | -EINVAL | -EFAULT`
        self_op::SCHEMA => {
            let tid = *args.first().unwrap_or(&0) as u32;
            let ptr = *args.get(1).unwrap_or(&0) as u64;
            let cap = *args.get(2).unwrap_or(&0) as u64;
            let Some(ops) = world.runtime.iface_ops(tid) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let mut buf = Vec::new();
            for (name, sig) in &ops {
                buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
                buf.extend_from_slice(name.as_bytes());
                buf.extend_from_slice(&(sig.params.len() as u32).to_le_bytes());
                for &p in &sig.params {
                    buf.push(val_type_schema_code(p));
                }
                buf.extend_from_slice(&(sig.results.len() as u32).to_le_bytes());
                for &r in &sig.results {
                    buf.push(val_type_schema_code(r));
                }
            }
            let len = buf.len() as u64;
            if len <= cap {
                let Some(mem) = world.guest_mem_arc() else {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                };
                if mem.write_bytes(ptr, &buf).is_err() {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                }
            }
            CapOutcome::Ready(vec![len as i64])
        }
        // op 9 (`self_op::SVC_WAIT`): `svc.wait([timeout_ns]) -> count | 0 | -EBADF`
        // `timeout_ns == Some(0)` is non-blocking poll (subsumes retired `svc.poll`).
        self_op::SVC_WAIT => {
            if matches!(kind, ContextKind::ServeHandler(_)) {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let timeout_ns = args.first().copied();
            let wait = timeout_ns != Some(0);
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            if matches!(world.engine(), Engine::Cranelift(_)) {
                return crate::cranelift::run_cranelift_serve(
                    world, carrier_id, ctx, kind, wait, timeout_ns, fuel, tls,
                );
            }
            let mut served = 0i64;
            loop {
                if world.is_frame_freezing() {
                    return CapOutcome::Ready(vec![0]);
                }
                let handoff_n = world.serve.take_handoff_served();
                if handoff_n > 0 {
                    served = served.saturating_add(handoff_n.min(i64::MAX as u64) as i64);
                }
                match world.serve.try_pop() {
                    Ok(Some(req)) => {
                        match run_serve_request(world, carrier_id, req, fuel, tls, parallel) {
                            Err(StartServeErr::Skipped) => continue,
                            Ok(CapOutcome::Ready(ref v)) if v.as_slice() == [1] => {
                                served += 1;
                            }
                            Ok(CapOutcome::Ready(v)) => {
                                // Durable unwind returns `[0]`; propagate immediately so unwind finishes.
                                if v.as_slice() == [0] {
                                    return CapOutcome::Ready(v);
                                }
                                return CapOutcome::Ready(if served > 0 {
                                    vec![served]
                                } else {
                                    v
                                });
                            }
                            Ok(other) => return other,
                        }
                    }
                    Err(e) => {
                        return CapOutcome::Ready(vec![if served > 0 { served } else { e }]);
                    }
                    Ok(None) => {
                        if !wait || served > 0 {
                            return CapOutcome::Ready(vec![served]);
                        }
                        if world.serve.take_client_gone() {
                            return CapOutcome::Ready(vec![0]);
                        }
                        let deadline = timeout_ns.and_then(|ns| (ns > 0).then_some(ns as u64));
                        let key = WaitKey::Object(world.serve.inbox_waitable());
                        world.runtime.register_wait_check(
                            key,
                            WaitCheck::ServeInbox(Arc::clone(&world.serve)),
                        );
                        return CapOutcome::Park {
                            key,
                            deadline,
                            interruptible: true,
                        };
                    }
                }
            }
        }
        // op 10 (`self_op::CLONE_CALLER`): `self.clone_caller([reply_orig,] reply_twin) -> twin_pid | -EINVAL` (FORK.md §9.2)
        self_op::CLONE_CALLER => {
            let ContextKind::ServeHandler(call_id) = kind else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let (reply_orig, reply_twin) = if args.len() >= 2 {
                (Some(args[0]), args[1])
            } else {
                (None, args.first().copied().unwrap_or(0))
            };
            let req_info = {
                let mut active = world
                    .active_serve_reqs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                active.get_mut(&call_id).and_then(|r| {
                    if r.replied {
                        None
                    } else {
                        r.replied = true;
                        Some((r.reply_waitable, Arc::clone(&r.reply_slot), r.caller_domain))
                    }
                })
            };
            let Some((reply_waitable, reply_slot, caller_domain)) = req_info else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let twin_domain = world.runtime.alloc_domain_id();
            let pid = twin_domain.0 as i32;
            world
                .serve_twins
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(
                    pid,
                    ServeTwin::Pending {
                        parent: caller_domain,
                    },
                );
            let dummy_req = SvcRequest {
                call_id,
                export_idx: 0,
                op: 0,
                args: Vec::new(),
                reply_waitable,
                reply_waits: None,
                reply: reply_slot,
                page_sink_id: None,
                caller_domain,
            };
            world.serve.complete(
                &world.waits,
                &dummy_req,
                SvcReply::CloneCaller {
                    server: world.domain.id,
                    twin_domain,
                    reply_orig,
                    reply_twin,
                },
            );
            CapOutcome::Ready(vec![i64::from(pid)])
        }
        // op 11 (`self_op::REAP`): `self.reap(pid[, flags]) -> status | 0 | -ECHILD | -EAGAIN | -EINVAL` (FORK.md §8.6)
        self_op::REAP => {
            let ContextKind::ServeHandler(call_id) = kind else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let caller_domain = world
                .active_serve_reqs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&call_id)
                .and_then(|r| r.caller_domain);
            let pid = args.first().copied().unwrap_or(-1);
            let nohang = (args.get(1).copied().unwrap_or(0) & 1) != 0;
            let mut twins = world.serve_twins.lock().unwrap_or_else(|e| e.into_inner());
            let target_pid = if pid == -1 {
                // Any child of this caller: prefer an already-exited twin, else any live/pending twin.
                if let Some((&p, _)) = twins.iter().find(|(_, st)| {
                    st.parent() == caller_domain
                        && matches!(st, ServeTwin::Live { world, .. } if world.child_join_exit().is_some())
                }) {
                    Some(p)
                } else {
                    twins
                        .iter()
                        .find(|(_, st)| st.parent() == caller_domain)
                        .map(|(&p, _)| p)
                }
            } else if pid > 0 {
                let p = pid as i32;
                twins
                    .get(&p)
                    .is_some_and(|st| st.parent() == caller_domain)
                    .then_some(p)
            } else {
                None
            };
            let Some(p) = target_pid else {
                return CapOutcome::Ready(vec![errno::ECHILD]);
            };
            match twins.get(&p).cloned() {
                None => CapOutcome::Ready(vec![errno::ECHILD]),
                Some(ServeTwin::Pending { .. }) => CapOutcome::Ready(vec![errno::EAGAIN]),
                Some(ServeTwin::Live {
                    world: twin_world,
                    join_waitable,
                    ..
                }) => {
                    if let Some(exit) = twin_world.child_join_exit() {
                        twins.remove(&p);
                        drop(twins);
                        CapOutcome::Ready(vec![reap_exit_status(&exit)])
                    } else if nohang {
                        drop(twins);
                        CapOutcome::Ready(vec![0])
                    } else {
                        drop(twins);
                        let req_info = {
                            let mut active = world
                                .active_serve_reqs
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            active.get_mut(&call_id).and_then(|r| {
                                if r.replied {
                                    None
                                } else {
                                    r.replied = true;
                                    Some((
                                        r.reply_waitable,
                                        Arc::clone(&r.reply_slot),
                                        r.caller_domain,
                                    ))
                                }
                            })
                        };
                        let Some((reply_waitable, reply_slot, caller_domain)) = req_info else {
                            return CapOutcome::Ready(vec![errno::EINVAL]);
                        };
                        let dummy_req = SvcRequest {
                            call_id,
                            export_idx: 0,
                            op: 0,
                            args: Vec::new(),
                            reply_waitable,
                            reply_waits: None,
                            reply: reply_slot,
                            page_sink_id: None,
                            caller_domain,
                        };
                        world.serve.complete(
                            &world.waits,
                            &dummy_req,
                            SvcReply::WaitTwin {
                                server: world.domain.id,
                                pid: p,
                                join_waitable,
                            },
                        );
                        CapOutcome::Ready(vec![0])
                    }
                }
            }
        }
        // op 12 (`self_op::FUEL_REMAINING`): `fuel.remaining() -> i64`
        self_op::FUEL_REMAINING => {
            if !world.metered {
                return CapOutcome::Ready(vec![i64::MAX]);
            }
            let budget_rem = world
                .budgets
                .remaining(world.domain.budget)
                .map_or(0, |l| l.fuel);
            let total = budget_rem.saturating_add(fuel.remaining);
            CapOutcome::Ready(vec![total.min(i64::MAX as u64) as i64])
        }
        // op 14 (`self_op::PIPE`): `self.pipe(fds_ptr) -> 0 | -EFAULT | -EMFILE | -ENOMEM`
        self_op::PIPE => {
            let Some(mem) = world.guest_mem_arc() else {
                return CapOutcome::Ready(vec![errno::EFAULT]);
            };
            let fds_ptr = *args.first().unwrap_or(&0) as u64;
            let pipe_id = world.runtime.alloc_pipe_id();
            let r_wid = world.runtime.alloc_waitable();
            let w_wid = world.runtime.alloc_waitable();
            let pipe = match PipeState::try_new_charged(
                pipe_id,
                DEFAULT_PIPE_CAP,
                r_wid,
                w_wid,
                Arc::clone(&world.waits),
                &world.budgets,
                world.domain.budget,
            ) {
                Ok(p) => p,
                Err(e) => return CapOutcome::Ready(vec![e]),
            };
            if let Some(obs) = world.runtime.observer() {
                obs.register_pipe(&pipe);
            }
            let (r_h, w_h) = {
                let mut pb = world.powerbox.lock_mut();
                let Ok(r_h) = pb.insert(
                    CapEntry {
                        type_id: cap_id::STREAM,
                        label: None,
                        kind: CapKind::PipeEnd(PipeEndHandle::new(Arc::clone(&pipe), false)),
                        trust: TrustLabel::Untrusted,
                    },
                    None,
                ) else {
                    return CapOutcome::Ready(vec![errno::EMFILE]);
                };
                let Ok(w_h) = pb.insert(
                    CapEntry {
                        type_id: cap_id::STREAM,
                        label: None,
                        kind: CapKind::PipeEnd(PipeEndHandle::new(pipe, true)),
                        trust: TrustLabel::Untrusted,
                    },
                    None,
                ) else {
                    if let Named::Live(slot) = pb.caps.name(r_h) {
                        pb.caps.retire(slot);
                    }
                    return CapOutcome::Ready(vec![errno::EMFILE]);
                };
                (r_h, w_h)
            };
            let mut out = [0u8; 8];
            out[0..4].copy_from_slice(&r_h.to_le_bytes());
            out[4..8].copy_from_slice(&w_h.to_le_bytes());
            if mem.write_bytes(fds_ptr, &out).is_err() {
                let mut pb = world.powerbox.lock_mut();
                if let Named::Live(slot) = pb.caps.name(r_h) {
                    pb.caps.retire(slot);
                }
                if let Named::Live(slot) = pb.caps.name(w_h) {
                    pb.caps.retire(slot);
                }
                return CapOutcome::Ready(vec![errno::EFAULT]);
            }
            CapOutcome::Ready(vec![0])
        }
        // op 15 (`self_op::PARALLELISM`): `self.parallelism() -> i64` (driver worker count bounded by D66 lane ceiling)
        self_op::PARALLELISM => {
            let cap = world.budgets.lanes_cap(world.domain.budget);
            let workers: u32 = match world.runtime.mode {
                RunMode::Cooperative => 1,
                RunMode::Parallel => {
                    if let Some(n) = world.runtime.workers() {
                        n.clamp(1, 32) as u32
                    } else {
                        #[cfg(not(target_family = "wasm"))]
                        {
                            std::thread::available_parallelism()
                                .map(|n| n.get())
                                .unwrap_or(1)
                                .clamp(1, 32) as u32
                        }
                        #[cfg(target_family = "wasm")]
                        {
                            1
                        }
                    }
                }
            };
            CapOutcome::Ready(vec![i64::from(cap.min(workers))])
        }
        // op 16 (`self_op::SVC_NOTIFY`) and op 17 (`self_op::FIBER_NOTIFY`):
        // Register (or clear with `-1`) a `cap_id::POST` doorbell signalled whenever `world.serve`
        // receives a call/client-gone/close (`#3270`) or any parked guest fiber wakes (`#2497`).
        self_op::SVC_NOTIFY | self_op::FIBER_NOTIFY => {
            let raw = *args.first().unwrap_or(&-1);
            let notifier: Option<Arc<RegionPostNotifier>> =
                if raw == -1 || raw == i64::from(u32::MAX) {
                    None
                } else {
                    let post_h = raw as i32;
                    let pb = world.powerbox.lock_read();
                    match pb.caps.name(post_h) {
                        Named::Forged => return CapOutcome::Trap(Trap::CapFault),
                        Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
                        Named::Live(slot) => match &pb.caps.get(slot).unwrap().kind {
                            CapKind::RegionPost {
                                region,
                                off,
                                badge,
                                lease,
                            } => Some(Arc::new(RegionPostNotifier {
                                region: Arc::clone(region),
                                off: *off,
                                badge: *badge,
                                _lease: lease.clone(),
                            })),
                            _ => return CapOutcome::Trap(Trap::CapFault),
                        },
                    }
                };
            let kernel_notifier = notifier
                .as_ref()
                .map(|n| Arc::clone(n) as Arc<dyn SvcNotifier>);
            if op == self_op::SVC_NOTIFY {
                *world
                    .svc_notify_post
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = notifier;
                world.serve.set_notifier(&world.waits, kernel_notifier);
            } else {
                *world
                    .fiber_notify_post
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = notifier;
                world
                    .domain
                    .set_fiber_notifier(&world.waits, kernel_notifier);
            }
            CapOutcome::Ready(vec![0])
        }
        // op 18 (`self_op::FIBER_READY_POP`): `self.fiber_ready_pop() -> fiber_handle | -1` (`#2497`).
        // Pops one deduplicated `WakeReady` guest-fiber handle (returns `-1` when empty, since
        // handle `0` is a valid live handle `(slot=0, gen=0)`).
        self_op::FIBER_READY_POP => {
            CapOutcome::Ready(vec![world.domain.pop_ready_fiber().unwrap_or(-1)])
        }
        // Packed reflection ops: low byte 6 (`type_id`), 7 (`covers`), 8 (`export.handle`)
        packed => match packed & 0xFF {
            self_op::TYPE_ID => {
                let ty = packed >> 8;
                let img = world.image();
                let Some(ops) = img.interface_named_ops(ty) else {
                    return CapOutcome::Trap(Trap::CapFault);
                };
                let id = world.runtime.intern_iface(&ops);
                CapOutcome::Ready(vec![i64::from(id)])
            }
            self_op::COVERS => {
                let ty = packed >> 8;
                let h = *args.first().unwrap_or(&0) as i32;
                let img = world.image();
                let Some(req_ops) = img.interface_named_ops(ty) else {
                    return CapOutcome::Trap(Trap::CapFault);
                };
                let pb = world.powerbox.lock_read();
                let covers = match pb.caps.name(h) {
                    Named::Live(slot) => {
                        let entry = pb.caps.get(slot).unwrap();
                        i64::from(entry_covers_ops(entry, &req_ops).is_some())
                    }
                    Named::Spent | Named::Forged => errno::EBADF,
                };
                CapOutcome::Ready(vec![covers])
            }
            self_op::EXPORT_HANDLE => {
                let export_idx = packed >> 8;
                let mut pb = world.powerbox.lock_mut();
                if let Some(&h) = pb.self_export_handles.get(&export_idx) {
                    if pb.caps.get_live(h).is_some() {
                        return CapOutcome::Ready(vec![i64::from(h)]);
                    }
                }
                let entry = match make_live_offer_entry_inner(
                    &world.runtime,
                    world,
                    export_idx,
                    None,
                    true,
                ) {
                    Ok(e) => e,
                    Err(e) => return CapOutcome::Ready(vec![e]),
                };
                match pb.insert(entry, None) {
                    Ok(h) => {
                        pb.self_export_handles.insert(export_idx, h);
                        CapOutcome::Ready(vec![i64::from(h)])
                    }
                    Err(e) => CapOutcome::Ready(vec![e]),
                }
            }
            0..=5 => CapOutcome::Trap(Trap::Malformed),
            _ => {
                let _ = ctx;
                CapOutcome::Trap(Trap::CapFault)
            }
        },
    }
}

/// Read and validate a canonical trust path (`[A-Za-z0-9_-]+` dot-separated, `1..=128` bytes)
/// from guest memory. Fails closed with `-EFAULT` on unreadable memory or `-EINVAL` on bad syntax.
fn read_trust_path(world: &DomainWorld, ptr: u64, len: u64) -> Result<String, i64> {
    if len == 0 || len > temen_kernel::trust::MAX_TRUST_PATH_LEN as u64 {
        return Err(errno::EINVAL);
    }
    let Some(mem) = world.guest_mem_arc() else {
        return Err(errno::EFAULT);
    };
    let mut buf = vec![0u8; len as usize];
    if mem.read_bytes(ptr, &mut buf).is_err() {
        return Err(errno::EFAULT);
    }
    let Ok(s) = String::from_utf8(buf) else {
        return Err(errno::EINVAL);
    };
    if !is_valid_trust_path(&s) {
        return Err(errno::EINVAL);
    }
    Ok(s)
}

/// Non-interposable platform attestation & trust query dispatch (`CAP_ATTEST_TYPE_ID`, `#3263`).
fn dispatch_attest(world: &Arc<DomainWorld>, op: u32, args: &[i64]) -> CapOutcome {
    match op {
        // op 0 (`attest_op::SELF_EXPOSURE`): `() -> i32` (`tier | window_exposed<<8 | freeze_exposed<<9`)
        attest_op::SELF_EXPOSURE => {
            CapOutcome::Ready(vec![i64::from(world.domain.attestation().packed())])
        }
        // op 1 (`attest_op::IS_TRUSTED`): `(handle, path_ptr, path_len) -> 0 | 1 | -errno`
        attest_op::IS_TRUSTED => {
            let h = *args.first().unwrap_or(&0) as i32;
            let ptr = *args.get(1).unwrap_or(&0) as u64;
            let len = *args.get(2).unwrap_or(&0) as u64;
            let path = match read_trust_path(world, ptr, len) {
                Ok(p) => p,
                Err(e) => return CapOutcome::Ready(vec![e]),
            };
            let pb = world.powerbox.lock_read();
            match pb.caps.name(h) {
                Named::Live(slot) => {
                    let entry = pb.caps.get(slot).unwrap();
                    CapOutcome::Ready(vec![i64::from(entry.trust.is_trusted_for(&path))])
                }
                Named::Spent => CapOutcome::Ready(vec![errno::EBADF]),
                Named::Forged => CapOutcome::Trap(Trap::CapFault),
            }
        }
        // op 2 (`attest_op::IMPORT_TRUSTED`): `(import_idx) -> 0 | 1 | -EINVAL`
        attest_op::IMPORT_TRUSTED => {
            let idx = *args.first().unwrap_or(&-1);
            if idx < 0 {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let img = world.image();
            let Some(im) = img.imports().get(idx as usize) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            if !is_valid_trust_path(&im.name) {
                return CapOutcome::Ready(vec![0]);
            }
            let pb = world.powerbox.lock_read();
            let trusted = pb
                .import_bindings
                .get(idx as usize)
                .and_then(|b| b.as_ref())
                .and_then(|(h, _)| pb.caps.get_live(*h))
                .is_some_and(|(_, entry)| entry.trust.is_trusted_for(&im.name));
            CapOutcome::Ready(vec![i64::from(trusted)])
        }
        _ => CapOutcome::Trap(Trap::CapFault),
    }
}

/// Failure outcome from [`start_serve_request`].
pub(crate) enum StartServeErr {
    /// Request had an unknown export/op or wrong argument arity and was answered `-EINVAL`
    /// immediately; does not increment the `svc.poll` / `svc.wait` served count.
    Skipped,
}

/// Prepare a popped [`SvcRequest`] for execution inside `world` as `ContextKind::ServeHandler`:
/// resolve its export op function, register its `ActiveServeReq`, and register its context.
/// Returns `Err(StartServeErr)` if the request was immediately answered/failed.
pub(crate) fn start_serve_request(
    world: &Arc<DomainWorld>,
    req: SvcRequest,
) -> Result<(SvcRequest, u32, ContextId), StartServeErr> {
    let eng = world.engine();
    let func_idx = eng
        .impl_exports()
        .get(req.export_idx as usize)
        .and_then(|ie| ie.ops.get(req.op as usize).copied());
    let Some(func_idx) = func_idx else {
        if let Some(sink_id) = req.page_sink_id {
            let _ = world.take_page_sink(sink_id);
        }
        world
            .serve
            .complete(&world.waits, &req, SvcReply::Err(errno::EINVAL));
        return Err(StartServeErr::Skipped);
    };
    if req.args.len() != eng.func_num_params(func_idx) {
        if let Some(sink_id) = req.page_sink_id {
            let _ = world.take_page_sink(sink_id);
        }
        world
            .serve
            .complete(&world.waits, &req, SvcReply::Err(errno::EINVAL));
        return Err(StartServeErr::Skipped);
    }

    let ctx_kind = ContextKind::ServeHandler(req.call_id);
    world
        .active_serve_reqs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            req.call_id,
            ActiveServeReq {
                export_idx: req.export_idx,
                op: req.op,
                reply_waitable: req.reply_waitable,
                reply_slot: Arc::clone(&req.reply),
                caller_domain: req.caller_domain,
                replied: false,
            },
        );
    let handler_ctx = world.domain.register_context(ctx_kind);
    Ok((req, func_idx, handler_ctx))
}

/// Complete a [`ServeHandler`] started by [`start_serve_request`] and deliver its [`SvcReply`] back
/// to the parked caller.
pub(crate) fn finish_serve_request(
    world: &Arc<DomainWorld>,
    req: &SvcRequest,
    func_idx: u32,
    handler_ctx: ContextId,
    outcome: InlineOutcome,
) -> CapOutcome {
    let already_replied = world
        .active_serve_reqs
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&req.call_id)
        .is_some_and(|r| r.replied);
    if world.is_frame_freezing() {
        if let Some(sink_id) = req.page_sink_id {
            let _ = world.take_page_sink(sink_id);
        }
        return CapOutcome::Ready(vec![0]);
    }
    world.domain.finish_context(handler_ctx);
    match outcome {
        InlineOutcome::Returned(mut vals) => {
            for (v, ty) in vals
                .iter_mut()
                .zip(world.image().engine.func_result_types(func_idx))
            {
                if ty == temen_ir::ValType::I32 {
                    *v = i64::from(*v as i32);
                }
            }
            if !already_replied {
                if let Some(sink_id) = req.page_sink_id {
                    let reply_val = vals.first().copied().unwrap_or(errno::EFAULT);
                    let settled = if let Some(sink) = world.take_page_sink(sink_id) {
                        let pm = world.guest_mem_arc();
                        sink.supply(reply_val, pm.as_deref())
                    } else {
                        errno::EFAULT
                    };
                    if settled < 0 {
                        world
                            .serve
                            .complete(&world.waits, req, SvcReply::Err(settled));
                        return CapOutcome::Ready(vec![1]);
                    }
                    if let Some(first) = vals.first_mut() {
                        *first = settled;
                    }
                }
                world.serve.complete(&world.waits, req, SvcReply::Ok(vals));
            }
            CapOutcome::Ready(vec![1])
        }
        InlineOutcome::Trapped(t) => {
            if let Some(sink_id) = req.page_sink_id {
                let _ = world.take_page_sink(sink_id);
            }
            if !already_replied {
                world
                    .serve
                    .complete(&world.waits, req, SvcReply::Trapped(t));
            }
            // Invariant 6: a trap inside a ServeHandler ends the server domain (caller gets -EBADF).
            world.finish_domain(ContextExit::Trapped(t));
            CapOutcome::Trap(t)
        }
        InlineOutcome::Parked { .. } => {
            // `allow_park_handback = false` for ServeHandler.
            unreachable!("ServeHandler ran with allow_park_handback = false")
        }
    }
}

/// Execute one popped [`SvcRequest`] inside `world` as `ContextKind::ServeHandler(req.call_id)`
/// and deliver its [`SvcReply`] back to the parked caller.
fn run_serve_request(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    req: SvcRequest,
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
) -> Result<CapOutcome, StartServeErr> {
    let (req, func_idx, handler_ctx) = start_serve_request(world, req)?;
    let ctx_kind = ContextKind::ServeHandler(req.call_id);
    let outcome = run_inline_func(
        world,
        world,
        handler_ctx,
        func_idx,
        &req.args,
        fuel,
        tls,
        carrier_id,
        parallel,
        None,
        ctx_kind,
        false,
    );
    Ok(finish_serve_request(
        world,
        &req,
        func_idx,
        handler_ctx,
        outcome,
    ))
}

/// RAII guard owning exclusive `ServeQueue::handoff_active` across a §10.2 direct-handoff
/// dispatch (`#2490` / `#2852`). Defaults to `served_delta = 0, force_wake = true` so traps or
/// unexpected unwinds always wake the server promptly; normal completion updates `served_delta = 1`
/// and `force_wake = false` to permit `#2852` deferred wakes.
struct ActiveHandoffGuard<'a> {
    serve: &'a Arc<ServeQueue>,
    waits: &'a WaitIndex,
    served_delta: u64,
    force_wake: bool,
    tls: i64,
    released: bool,
}

impl ActiveHandoffGuard<'_> {
    #[inline]
    fn finish(mut self, served_delta: u64, force_wake: bool, tls: i64) {
        self.released = true;
        let deferred = self
            .serve
            .release_handoff(self.waits, served_delta, force_wake, tls);
        if deferred {
            record_deferred_handoff(self.serve);
        }
    }
}

impl Drop for ActiveHandoffGuard<'_> {
    fn drop(&mut self) {
        if !self.released {
            let deferred = self.serve.release_handoff(
                self.waits,
                self.served_delta,
                self.force_wake,
                self.tls,
            );
            if deferred {
                record_deferred_handoff(self.serve);
            }
        }
    }
}

/// Unified §10.2 direct-handoff executor shared by live-offer calls (`invoke_live_offer`) and
/// demand-page faults (`enqueue_page_fault`) across both `Engine::Cranelift` and `Engine::Bytecode`
/// (`#2490` / `#2852`, Invariant 15).
///
/// Returns `None` when direct handoff is disabled or ineligible (caller falls back to the queued
/// `ServeQueue` path). When claimed, runs `func_idx` inline on the caller's carrier burning
/// `target_world`'s fuel, invokes `on_return` while `target_world` is still exclusively held
/// (Invariant 6), and releases the handoff with `#2852` deferred-wake batching.
#[allow(clippy::too_many_arguments)]
fn try_direct_handoff_with<R, F>(
    caller_world: &Arc<DomainWorld>,
    target_world: &Arc<DomainWorld>,
    func_idx: u32,
    args: &[i64],
    result_types: Option<&[ValType]>,
    carrier_id: CarrierId,
    parallel: bool,
    on_return: F,
) -> Option<Result<R, Trap>>
where
    F: FnOnce(&Arc<DomainWorld>, Vec<i64>) -> R,
{
    if !caller_world.runtime.handoff()
        || target_world.domain.id == caller_world.domain.id
        || target_world.is_frame_freezing()
        || target_world.has_external_powerbox
        || target_world.has_pager()
        || !target_world.handler_never_parks(func_idx)
        || !target_world.domain.poll_flags().is_empty()
    {
        return None;
    }
    let server_tls = target_world.serve.try_claim_handoff()?;
    let guard = ActiveHandoffGuard {
        serve: &target_world.serve,
        waits: &target_world.waits,
        served_delta: 0,
        force_wake: true,
        tls: server_tls,
        released: false,
    };

    let mut handler_fuel = if target_world.metered {
        let mut fc = FuelCell::metered(0);
        if !target_world.draw_fuel(&mut fc) {
            target_world.finish_domain(ContextExit::Trapped(Trap::OutOfFuel));
            guard.finish(0, true, server_tls);
            return Some(Err(Trap::OutOfFuel));
        }
        fc
    } else {
        FuelCell::unlimited()
    };

    let mut handler_tls = server_tls;
    let outcome = run_inline_func(
        target_world,
        target_world,
        ContextId(0),
        func_idx,
        args,
        &mut handler_fuel,
        &mut handler_tls,
        carrier_id,
        parallel,
        None,
        ContextKind::ServeHandler(temen_kernel::CallId(0)),
        false,
    );

    if target_world.metered {
        target_world.refund_fuel(&mut handler_fuel);
    }

    match outcome {
        InlineOutcome::Returned(mut vals) => {
            if !vals.is_empty() {
                if let Some(tys) = result_types {
                    for (v, &ty) in vals.iter_mut().zip(tys) {
                        if ty == ValType::I32 {
                            *v = i64::from(*v as i32);
                        }
                    }
                } else {
                    let img = target_world.image();
                    for (v, ty) in vals.iter_mut().zip(img.engine.func_result_types(func_idx)) {
                        if ty == ValType::I32 {
                            *v = i64::from(*v as i32);
                        }
                    }
                }
            }
            let out = on_return(target_world, vals);
            guard.finish(1, false, handler_tls);
            Some(Ok(out))
        }
        InlineOutcome::Trapped(t) => {
            // Invariant 6: a trap inside a ServeHandler ends the server domain.
            target_world.finish_domain(ContextExit::Trapped(t));
            guard.finish(0, true, handler_tls);
            Some(Err(t))
        }
        InlineOutcome::Parked { .. } => {
            unreachable!("handler_never_parks handler parked during direct handoff")
        }
    }
}

/// Result of attempting to route a child's §2.2 recoverable page fault to its bound pager.
pub(crate) enum PageFaultEnqueue {
    /// Pager supplied the faulted page inline via §10.2 direct handoff (`#2490`).
    Supplied,
    /// Request enqueued on the pager's `ServeQueue`; caller blocks until `reply_slot` settles.
    Parked(WaitKey, Arc<SvcReplySlot>),
    /// Pager's `ServeQueue` is momentarily full (`-EAGAIN` backpressure); yield and retry.
    Retry,
}

/// §2.2: route a recoverable demand-page fault at child-relative `addr` to `child_world`'s
/// bound pager domain — taking §10.2 direct handoff (`#2490`) when `handoff_ctx` is provided and
/// the pager is parked in an empty untimed `svc.wait`, otherwise registering its [`PageSink`]
/// before enqueue so `run_serve_request` can never miss the sink. Returns `Err(Trap::MemoryFault)`
/// if the child has no pager, `addr` is outside `[null_guard, demand_limit)`, or the pager domain
/// has ended (`-EPIPE`) or refused the page.
pub(crate) fn enqueue_page_fault(
    child_world: &Arc<DomainWorld>,
    addr: u64,
    handoff_ctx: Option<(CarrierId, bool)>,
) -> Result<PageFaultEnqueue, Trap> {
    let Some((pager_world, export_idx)) = child_world.pager_target() else {
        return Err(Trap::MemoryFault);
    };
    let demand_limit = child_world.demand_limit();
    let null_guard = temen_ir::module_null_guard();
    let Some(mem) = child_world.guest_mem_arc() else {
        return Err(Trap::MemoryFault);
    };
    let page = mem.page_size();
    if demand_limit == 0 || addr < null_guard || addr >= demand_limit {
        return Err(Trap::MemoryFault);
    }
    let page_base = (addr / page) * page;
    let page_len = page.min(demand_limit - page_base);
    let page_off = addr - page_base;

    if let Some((carrier_id, parallel)) = handoff_ctx {
        let pager_func = pager_world
            .image()
            .engine
            .impl_exports()
            .get(export_idx as usize)
            .and_then(|imp| imp.ops.first().copied());
        if let Some(func_idx) = pager_func {
            let fault_args = [addr as i64];
            if let Some(res) = try_direct_handoff_with(
                child_world,
                &pager_world,
                func_idx,
                &fault_args,
                Some(&[ValType::I64]),
                carrier_id,
                parallel,
                |pw, vals| {
                    let reply_val = vals.first().copied().unwrap_or(errno::EFAULT);
                    let sink = PageSink {
                        child_world: Arc::downgrade(child_world),
                        page_base,
                        page_len,
                        page_off,
                    };
                    let pm = pw.guest_mem_arc();
                    sink.supply(reply_val, pm.as_deref())
                },
            ) {
                return match res {
                    Ok(settled) if settled >= 0 => Ok(PageFaultEnqueue::Supplied),
                    Ok(_) | Err(_) => Err(Trap::MemoryFault),
                };
            }
        }
    }

    let reply_waitable = child_world.runtime.alloc_waitable();
    let sink_id = reply_waitable.0;
    pager_world.register_page_sink(
        sink_id,
        PageSink {
            child_world: Arc::downgrade(child_world),
            page_base,
            page_len,
            page_off,
        },
    );
    match pager_world.serve.enqueue_with_sink(
        &pager_world.waits,
        export_idx,
        0,
        vec![addr as i64],
        reply_waitable,
        Some(sink_id),
    ) {
        Ok((_call_id, reply_slot)) => {
            let key = WaitKey::Object(reply_waitable);
            child_world
                .runtime
                .register_wait_check(key, WaitCheck::ServeReply(Arc::clone(&reply_slot)));
            Ok(PageFaultEnqueue::Parked(key, reply_slot))
        }
        Err(e) if e == errno::EAGAIN => {
            let _ = pager_world.take_page_sink(sink_id);
            Ok(PageFaultEnqueue::Retry)
        }
        Err(_) => {
            let _ = pager_world.take_page_sink(sink_id);
            Err(Trap::MemoryFault)
        }
    }
}

// ---- `CAP_IMPORT_ATTACH_TYPE_ID` ---------------------------------------------------------------

fn dispatch_import_attach(world: &Arc<DomainWorld>, import_idx: u32, args: &[i64]) -> CapOutcome {
    let slot = import_idx as usize;
    let img = world.image();
    let Some(im) = img.imports().get(slot) else {
        return CapOutcome::Trap(Trap::CapFault);
    };
    if im.mode != ImportMode::Rebindable {
        return CapOutcome::Trap(Trap::CapFault);
    }
    let Some(req_ops) = img.import_named_ops(import_idx) else {
        return CapOutcome::Trap(Trap::CapFault);
    };
    let new_handle = *args.first().unwrap_or(&0) as i32;
    let mut pb = world.powerbox.lock_mut();
    let Some((_, entry)) = pb.caps.get_live(new_handle) else {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    };
    let remap = if let Some(r) = entry_covers_ops(entry, &req_ops) {
        r
    } else if let Some(Some((req_tid, req_op))) = pb.import_templates.get(slot).copied() {
        if entry.type_id == req_tid {
            vec![req_op]
        } else {
            return CapOutcome::Ready(vec![errno::EINVAL]);
        }
    } else {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    };
    if pb.import_bindings.len() <= slot {
        pb.import_bindings.resize(slot + 1, None);
    }
    pb.import_bindings[slot] = Some((new_handle, remap));
    CapOutcome::Ready(vec![0])
}

// ---- Built-in capability dispatch (`Instantiator`, `ModuleLoader`, `Module`, `Budget`, `Host`) -

#[allow(clippy::too_many_arguments)]
fn dispatch_powerbox_entry(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    handle: i32,
    cap_kind: &CapKind,
    op: u32,
    args: &[i64],
    nresults: u8,
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
    mem: Option<&dyn GuestMem>,
) -> SlowDispatchOutcome {
    match cap_kind {
        CapKind::Instantiator => SlowDispatchOutcome::Result(CapResult::Kernel(
            dispatch_instantiator(world, op, args, fuel),
        )),
        CapKind::DomainExit => {
            if op != 0 {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                    Trap::CapFault,
                )));
            }
            let Some(&raw_code) = args.first() else {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                    Trap::Malformed,
                )));
            };
            let code = raw_code as i32;
            // `#2755`: end this child domain (and all of its threads) cleanly with
            // `ContextExit::Exited(code)` so parent `join` observes `(0, code)`.
            world.finish_domain(ContextExit::Exited(code));
            SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(Trap::Exit(code))))
        }
        CapKind::ModuleLoader => {
            SlowDispatchOutcome::Result(CapResult::Kernel(dispatch_module_loader(world, op, args)))
        }
        CapKind::Code(code) => {
            SlowDispatchOutcome::Result(CapResult::Kernel(dispatch_code_cap(world, code, op, args)))
        }
        CapKind::Budget(bid) => SlowDispatchOutcome::Result(CapResult::Kernel(dispatch_budget(
            world,
            handle,
            bid.id(),
            op,
            args,
        ))),
        CapKind::AddressSpace { base, size } => SlowDispatchOutcome::Result(CapResult::Kernel(
            dispatch_address_space(world, *base, *size, op, args),
        )),
        CapKind::SharedRegion { region, writable } => SlowDispatchOutcome::Result(
            dispatch_shared_region(world, handle, region, *writable, op, args),
        ),
        CapKind::RegionPost {
            region, off, badge, ..
        } => SlowDispatchOutcome::Result(dispatch_region_post(
            world, handle, region, *off, *badge, op, args,
        )),
        CapKind::FreezeAuthority => {
            SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![errno::EINVAL])))
        }
        CapKind::Attester(set) => {
            SlowDispatchOutcome::Result(CapResult::Kernel(dispatch_attester(world, set, op, args)))
        }
        CapKind::Jit { table_idx, .. } => {
            dispatch_jit_cap(world, handle, *table_idx as usize, op, args, nresults)
        }
        CapKind::PipeEnd(end) => SlowDispatchOutcome::Result(CapResult::Kernel(dispatch_pipe_end(
            world,
            handle,
            end.pipe(),
            end.is_write(),
            op,
            args,
        ))),
        CapKind::Host {
            type_id,
            inner_handle,
            msg,
            ..
        } => {
            if let Some(binding) = msg {
                let res =
                    binding
                        .handler
                        .call_ex(world.domain.id, ctx, handle, *type_id, op, args, None);
                SlowDispatchOutcome::Result(finish_host_cap_result(world, res))
            } else {
                SlowDispatchOutcome::Result(dispatch_host_cap(
                    world,
                    ctx,
                    handle,
                    *type_id,
                    *inner_handle,
                    op,
                    args,
                    mem,
                ))
            }
        }
        CapKind::HostObj(handler) => {
            let res = handler.call_ex(
                world.domain.id,
                ctx,
                handle,
                cap_id::GUEST_IMPL_BASE,
                op,
                args,
                mem,
            );
            SlowDispatchOutcome::Result(finish_host_cap_result(world, res))
        }
        CapKind::PureOffer(_) | CapKind::LiveOffer(_) | CapKind::RevokedOffer(_) => {
            invoke_offer_entry(
                world, carrier_id, ctx, kind, cap_kind, op, args, nresults, fuel, tls, parallel,
            )
        }
    }
}

// ---- §22 Guest-JIT capability dispatch (`cap_id::JIT` = 9, `cap_id::CODE` = 8) -----------------

fn read_guest_slice(mem: Option<&dyn GuestMem>, ptr: u64, len: u64) -> Result<Vec<u8>, i64> {
    if len == 0 {
        if let Some(m) = mem {
            let mut empty = [];
            m.read_bytes(ptr, &mut empty).map_err(|_| errno::EFAULT)?;
        }
        return Ok(Vec::new());
    }
    let Some(m) = mem else {
        return Err(errno::EFAULT);
    };
    let end = ptr.checked_add(len).ok_or(errno::EFAULT)?;
    if end > m.window_size() {
        return Err(errno::EFAULT);
    }
    let mut buf = vec![0u8; len as usize];
    m.read_bytes(ptr, &mut buf).map_err(|_| errno::EFAULT)?;
    Ok(buf)
}

/// Resolve a `cap_id::CODE` handle for `Jit.invoke` / `Jit.install` on `table_idx`:
/// - `CodeCap::JitUnit` bound to `table_idx`: fast path returning `unit_idx`.
/// - `CodeCap::CompiledLibrary`: links the already-compiled Stage 4 PIC library with an empty
///   symbol table and zero recompilation (`#3273`).
/// - `CodeCap::Module`: validates memory match / imports / quota and compiles into `table_idx`
///   through the single [`jit_compile_bytes`] pipeline (fail-closed `Trap::CapFault` on mismatch).
fn resolve_code_for_jit(
    world: &Arc<DomainWorld>,
    table_idx: usize,
    code_h: i32,
) -> Result<u32, Trap> {
    enum Resolved {
        Unit(u32),
        Module(Engine),
        Library(CompiledLibrary),
    }
    let resolved = {
        let pb = world.powerbox.lock_read();
        match pb.caps.get_live(code_h) {
            Some((
                _,
                CapEntry {
                    kind:
                        CapKind::Code(CodeCap::JitUnit {
                            table_idx: code_tbl,
                            unit_idx,
                        }),
                    ..
                },
            )) if (*code_tbl as usize) == table_idx => Resolved::Unit(*unit_idx),
            Some((
                _,
                CapEntry {
                    kind: CapKind::Code(CodeCap::Module { engine, .. }),
                    ..
                },
            )) => Resolved::Module(engine.clone()),
            Some((
                _,
                CapEntry {
                    kind: CapKind::Code(CodeCap::CompiledLibrary(lib)),
                    ..
                },
            )) => Resolved::Library(lib.clone()),
            _ => return Err(Trap::CapFault),
        }
    };
    match resolved {
        Resolved::Unit(u) => Ok(u),
        Resolved::Module(eng) => {
            let Some(module) = eng.source_module() else {
                return Err(Trap::CapFault);
            };
            let ir = temen_encode::encode_module(module);
            jit_compile_bytes(world, table_idx, &ir, &[], false).map_err(|_| Trap::CapFault)
        }
        Resolved::Library(lib) => {
            jit_link_library_bytes(world, table_idx, &lib, &[]).map_err(|_| Trap::CapFault)
        }
    }
}

fn jit_link_library_bytes(
    world: &Arc<DomainWorld>,
    table_idx: usize,
    lib: &CompiledLibrary,
    sym: &[u8],
) -> Result<u32, i64> {
    let mem_arc = world.guest_mem_arc();
    let domain_is_durable = world.is_durable_run();
    let sym_len = sym.len() as u64;
    let (mem_log2, hosts_threads) = {
        let jit = world.jit.read().unwrap_or_else(|e| e.into_inner());
        let Some(tbl) = jit.tables.get(table_idx) else {
            return Err(errno::EINVAL);
        };
        if domain_is_durable && tbl.durable_mode == JitDurableMode::Disabled {
            return Err(errno::EINVAL);
        }
        if tbl.units_left == 0 || sym_len > tbl.bytes_left {
            return Err(errno::ENOMEM);
        }
        (tbl.mem_log2, tbl.hosts_threads)
    };
    let table = if sym.is_empty() {
        temen_ir::SymbolTable::default()
    } else {
        temen_encode::decode_symbol_table(sym).ok_or(errno::EINVAL)?
    };
    let engine = world.engine();
    match crate::jit::link_compiled_library_into_jit(
        &world.jit,
        table_idx,
        &engine,
        mem_arc.as_deref(),
        lib,
        &table,
        lib.raw_unit_ir().to_vec(),
        sym.to_vec(),
        mem_log2,
        hosts_threads,
    )? {
        crate::jit::PicCompileAttempt::Compiled(unit_idx) => Ok(unit_idx),
        crate::jit::PicCompileAttempt::Fallback => Err(errno::EINVAL),
    }
}

fn dispatch_jit_cap(
    world: &Arc<DomainWorld>,
    #[cfg_attr(
        not(all(feature = "cranelift", not(target_family = "wasm"))),
        allow(unused_variables)
    )]
    jit_handle: i32,
    table_idx: usize,
    op: u32,
    args: &[i64],
    nresults: u8,
) -> SlowDispatchOutcome {
    let arg = |i: usize| *args.get(i).unwrap_or(&0) as u64;
    match op {
        // op 0: `compile(ir_ptr, ir_len) -> code_h | -errno`
        0 => SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![
            jit_compile_impl(world, table_idx, arg(0), arg(1), 0, 0, false),
        ]))),

        // op 1: `invoke(code_h, args...) -> results...` (Decision 31 #3155)
        1 => {
            let Some(&raw_code_h) = args.first() else {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                    Trap::CapFault,
                )));
            };
            let code_h = raw_code_h as i32;
            let unit_idx = match resolve_code_for_jit(world, table_idx, code_h) {
                Ok(u) => u,
                Err(t) => {
                    return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(t)))
                }
            };
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            let (unit, got) = {
                let jit = world.jit.read().unwrap_or_else(|e| e.into_inner());
                let unit = jit
                    .tables
                    .get(table_idx)
                    .and_then(|t| t.units.get(unit_idx as usize))
                    .and_then(|u| u.as_ref())
                    .cloned();
                let got = unit
                    .as_ref()
                    .and_then(|u| jit.kernel_fn_table.as_ref().map(|t| t.unit_got(u.unit_id)))
                    .unwrap_or(temen_jit::kernel_engine::KernelGotHandle::NULL);
                (unit, got)
            };
            #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
            let unit = {
                let jit = world.jit.read().unwrap_or_else(|e| e.into_inner());
                jit.tables
                    .get(table_idx)
                    .and_then(|t| t.units.get(unit_idx as usize))
                    .and_then(|u| u.as_ref())
                    .cloned()
            };
            let Some(unit) = unit else {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                    Trap::CapFault,
                )));
            };
            let (nparams, unit_nresults) = unit.code.entry_arity();
            if args.len() != 1 + (nparams as usize) || nresults != unit_nresults {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                    Trap::CapFault,
                )));
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            if let Some(tramp) = unit
                .code
                .as_cranelift()
                .map(|c| c.entry_trampoline_addr())
                .filter(|&a| a != 0)
            {
                // Stamp with the exact even powerbox epoch observed when verifying BOTH
                // `jit_handle` and `code_h` together under `lock_read()`, so an in-flight
                // `Jit.release`, `replace_image`, or `compact_jit` never leaves a stale slot.
                let pb_epoch = {
                    let pb = world.powerbox.lock_read();
                    let jit_live = matches!(
                        pb.caps.get_live(jit_handle),
                        Some((
                            _,
                            CapEntry {
                                type_id: cap_id::JIT,
                                kind: CapKind::Jit { table_idx: t, .. },
                                ..
                            }
                        )) if (*t as usize) == table_idx
                    );
                    let code_live = matches!(
                        pb.caps.get_live(code_h),
                        Some((
                            _,
                            CapEntry {
                                kind: CapKind::Code(CodeCap::JitUnit {
                                    table_idx: code_tbl,
                                    unit_idx: u,
                                }),
                                ..
                            }
                        )) if (*code_tbl as usize) == table_idx && *u == unit_idx
                    );
                    (jit_live && code_live).then(|| pb.epoch())
                };
                if let Some(epoch) = pb_epoch {
                    if args.len() <= usize::from(u16::MAX) {
                        cap_cache_put(CapCacheSlot {
                            pb_id: world.powerbox.id(),
                            epoch,
                            key0: pack_i32_u32(jit_handle, code_h as u32),
                            val0: tramp as u64,
                            tag: jit_invoke_tag(args.len(), unit_nresults),
                            aux_u32: 0,
                            got,
                        });
                    }
                }
            }
            SlowDispatchOutcome::InvokeJitUnit {
                unit,
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                got,
            }
        }

        // op 2: `release(code_h) -> 0 | -EINVAL` (revokes handle; live frames keep code alive)
        2 => {
            let Some(&raw_code_h) = args.first() else {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![
                    errno::EINVAL,
                ])));
            };
            let code_h = raw_code_h as i32;
            let mut pb = world.powerbox.lock_mut();
            let ok = match pb.caps.name(code_h) {
                Named::Live(slot) => match pb.caps.get(slot).map(|e| &e.kind) {
                    Some(CapKind::Code(CodeCap::JitUnit {
                        table_idx: code_tbl,
                        ..
                    })) if (*code_tbl as usize) == table_idx => {
                        pb.caps.retire(slot);
                        true
                    }
                    _ => false,
                },
                Named::Spent | Named::Forged => false,
            };
            let res = if ok { 0 } else { errno::EINVAL };
            SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![res])))
        }

        // op 3: `install(code_h) -> slot | -ENOSPC`
        3 => {
            let Some(&raw_code_h) = args.first() else {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                    Trap::CapFault,
                )));
            };
            let code_h = raw_code_h as i32;
            let unit_idx = match resolve_code_for_jit(world, table_idx, code_h) {
                Ok(u) => u,
                Err(t) => {
                    return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(t)))
                }
            };
            let mut jit = world.jit.write().unwrap_or_else(|e| e.into_inner());
            let res = match jit.install_unit(table_idx, unit_idx) {
                Some(slot) => i64::from(slot),
                None => errno::ENOSPC,
            };
            SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![res])))
        }

        // op 4: `uninstall(slot) -> 0 | -EINVAL`
        4 => {
            let slot_raw = *args.first().unwrap_or(&-1);
            let res = if slot_raw < 0 || slot_raw > i64::from(u32::MAX) {
                errno::EINVAL
            } else {
                let mut jit = world.jit.write().unwrap_or_else(|e| e.into_inner());
                if jit.uninstall_slot(table_idx, slot_raw as u32) {
                    0
                } else {
                    errno::EINVAL
                }
            };
            SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![res])))
        }

        // op 5: `compile_linked(ir_ptr, ir_len, sym_ptr, sym_len) -> code_h | -errno`
        5 => SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![
            jit_compile_impl(world, table_idx, arg(0), arg(1), arg(2), arg(3), true),
        ]))),

        // op 6: `unit_info(ir_ptr, ir_len, buf_ptr, buf_cap) -> len | -errno`
        6 => {
            let mem_arc = world.guest_mem_arc();
            let ir = match read_guest_slice(mem_arc.as_deref(), arg(0), arg(1)) {
                Ok(b) => b,
                Err(e) => {
                    return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(
                        vec![e],
                    )));
                }
            };
            let Ok(info) = temen_encode::unit_info(&ir) else {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![
                    errno::EINVAL,
                ])));
            };
            let buf_ptr = arg(2);
            let buf_cap = arg(3);
            if (info.len() as u64) <= buf_cap {
                let Some(ref m) = mem_arc else {
                    return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(
                        vec![errno::EFAULT],
                    )));
                };
                if m.write_bytes(buf_ptr, &info).is_err() {
                    return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(
                        vec![errno::EFAULT],
                    )));
                }
            }
            SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![
                info.len() as i64
            ])))
        }

        // op 7: `link_library(code_h, sym_ptr, sym_len) -> unit_code_h | -errno` (`#3273`)
        // Links a granted Stage 4 `CompiledLibrary` handle into this domain's `Jit` table with a
        // fresh per-domain GOT and own-data relocation, performing zero IR decode or compilation.
        7 => {
            let Some(&raw_code_h) = args.first() else {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                    Trap::CapFault,
                )));
            };
            let code_h = raw_code_h as i32;
            let lib = {
                let pb = world.powerbox.lock_read();
                match pb.caps.name(code_h) {
                    Named::Forged => {
                        return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                            Trap::CapFault,
                        )));
                    }
                    Named::Spent => {
                        return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(
                            vec![errno::EBADF],
                        )));
                    }
                    Named::Live(slot) => match &pb.caps.get(slot).unwrap().kind {
                        CapKind::Code(CodeCap::CompiledLibrary(lib)) => lib.clone(),
                        _ => {
                            return SlowDispatchOutcome::Result(CapResult::Kernel(
                                CapOutcome::Trap(Trap::CapFault),
                            ));
                        }
                    },
                }
            };
            let sym_ptr = arg(1);
            let sym_len = arg(2);
            let mem_arc = world.guest_mem_arc();
            let window_size = mem_arc.as_deref().map_or(0, |m| m.window_size());
            if sym_len > 0 && sym_ptr.checked_add(sym_len).is_none_or(|e| e > window_size) {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![
                    errno::EFAULT,
                ])));
            }
            let sym = if sym_len == 0 {
                Vec::new()
            } else {
                match read_guest_slice(mem_arc.as_deref(), sym_ptr, sym_len) {
                    Ok(b) => b,
                    Err(e) => {
                        return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(
                            vec![e],
                        )));
                    }
                }
            };
            let unit_idx = match jit_link_library_bytes(world, table_idx, &lib, &sym) {
                Ok(u) => u,
                Err(e) => {
                    return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(
                        vec![e],
                    )));
                }
            };
            let mut pb = world.powerbox.lock_mut();
            let res = match pb.insert(
                CapEntry {
                    type_id: cap_id::CODE,
                    label: None,
                    kind: CapKind::Code(CodeCap::JitUnit {
                        table_idx: table_idx as u32,
                        unit_idx,
                    }),
                    trust: TrustLabel::Untrusted,
                },
                None,
            ) {
                Ok(h) => i64::from(h),
                Err(e) => e,
            };
            SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![res])))
        }

        // op 8: `compact() -> reclaimed_units` (`#3325`)
        // Guest-driven §22 compaction: drops dead compiled units (neither held by a live code
        // handle, occupying any live dispatch slot, nor referenced on any active or parked stack),
        // freeing their executable memory and refunding their unit/byte quota up to the table's
        // granted ceiling. Returns 0 without dropping native code while sibling OS threads are
        // actively running in the domain.
        8 => {
            let reclaimed = compact_jit_world(world, true);
            SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![
                reclaimed as i64,
            ])))
        }

        _ => SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(Trap::CapFault))),
    }
}

/// Shared §22 compaction for both host-driven `DomainSession::compact_jit` (`guest_initiated =
/// false`) and guest-driven `Jit.compact` (op 8, `guest_initiated = true`, `#3325`; Invariant 15).
pub(crate) fn compact_jit_world(world: &DomainWorld, guest_initiated: bool) -> usize {
    if guest_initiated && world.domain.has_live_threads() {
        return 0;
    }
    let mut live_handles: std::collections::BTreeSet<(usize, u32)> =
        std::collections::BTreeSet::new();
    {
        let pb = world.powerbox.lock_read();
        for (_slot, entry) in pb.caps.live() {
            if let CapKind::Code(CodeCap::JitUnit {
                table_idx,
                unit_idx,
            }) = entry.kind
            {
                live_handles.insert((table_idx as usize, unit_idx));
            }
        }
    }

    // On Cranelift, an untrusted guest could call `Jit.uninstall(self); Jit.compact()` from
    // inside a dynamic unit or while a parked fiber has frames inside an uninstalled unit.
    // Conservatively scan all active and parked guest stacks for return addresses inside any
    // candidate dead Cranelift unit's code arena and pin those units so executable pages are
    // never unmapped out from under a live frame.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let mut candidates: Vec<(usize, u32, (usize, usize))> = Vec::new();
        {
            let jit = world.jit.read().unwrap_or_else(|e| e.into_inner());
            for (ti, tbl) in jit.tables.iter().enumerate() {
                let installed: std::collections::BTreeSet<u32> =
                    tbl.installed.values().copied().collect();
                let live_ref_units: std::collections::BTreeSet<u32> =
                    tbl.ref_slots.values().copied().collect();
                for (ui, slot) in tbl.units.iter().enumerate() {
                    let ui32 = ui as u32;
                    if live_handles.contains(&(ti, ui32))
                        || installed.contains(&ui32)
                        || live_ref_units.contains(&ui32)
                    {
                        continue;
                    }
                    if let Some(unit) = slot.as_ref() {
                        if let crate::jit::CompiledJitCode::Cranelift(ref cm) = unit.code {
                            candidates.push((ti, ui32, cm.code_range()));
                        }
                    }
                }
            }
        }
        if !candidates.is_empty() {
            let ranges: Vec<(usize, usize)> = candidates.iter().map(|c| c.2).collect();
            let hits = world.fibers.with_all_slots(|fiber_guards| {
                let serve_guard = world
                    .parked_serve_handlers
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let mut parked_slices: Vec<&[u8]> = Vec::new();
                for g in fiber_guards {
                    if let Some((_, ref rec)) = **g {
                        if let Some(ref kf) = rec.kfiber {
                            if let Some(sl) = kf.parked_stack_slice() {
                                parked_slices.push(sl);
                            }
                        }
                    }
                }
                for vec in serve_guard.values() {
                    for psh in vec {
                        if let Some(sl) = psh.kfiber.parked_stack_slice() {
                            parked_slices.push(sl);
                        }
                    }
                }
                temen_jit::kernel_engine::scan_live_stacks_for_ranges(&ranges, &parked_slices)
            });
            for ((ti, ui32, _), hit) in candidates.into_iter().zip(hits) {
                if hit {
                    live_handles.insert((ti, ui32));
                }
            }
        }
    }

    let reclaimed = world
        .jit
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .compact(&live_handles);
    if reclaimed > 0 {
        let _ = world.powerbox.lock_mut();
    }
    reclaimed
}

fn jit_compile_bytes(
    world: &Arc<DomainWorld>,
    table_idx: usize,
    ir: &[u8],
    sym: &[u8],
    linked: bool,
) -> Result<u32, i64> {
    let mem_arc = world.guest_mem_arc();
    let domain_is_durable = world.is_durable_run();
    let ir_len = ir.len() as u64;
    let sym_len = sym.len() as u64;

    let (mem_log2, hosts_threads) = {
        let mut jit = world.jit.write().unwrap_or_else(|e| e.into_inner());
        let Some(tbl) = jit.tables.get_mut(table_idx) else {
            return Err(errno::EINVAL);
        };
        if domain_is_durable && tbl.durable_mode == JitDurableMode::Disabled {
            return Err(errno::EINVAL);
        }
        let attempt_bytes = if linked {
            ir_len.saturating_add(sym_len)
        } else {
            ir_len
        };
        if tbl.units_left == 0 || attempt_bytes > tbl.bytes_left {
            return Err(errno::ENOMEM);
        }
        tbl.bytes_left -= ir_len;
        (tbl.mem_log2, tbl.hosts_threads)
    };

    let engine = world.engine();
    if linked && world.runtime.jit_wasm_emitter().is_none() {
        match crate::jit::try_compile_linked_pic(
            &world.jit,
            table_idx,
            &engine,
            world.runtime.code_cache(),
            mem_arc.as_deref(),
            ir,
            sym,
            mem_log2,
            hosts_threads,
        )? {
            crate::jit::PicCompileAttempt::Compiled(unit_idx) => return Ok(unit_idx),
            crate::jit::PicCompileAttempt::Fallback => {}
        }
    }
    let (module, data) = validate_and_link_unit(ir, mem_log2, sym)?;

    if !hosts_threads && crate::jit::unit_uses_threads(&module.funcs) {
        return Err(errno::EINVAL);
    }
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    if matches!(engine, Engine::Cranelift(_))
        && crate::jit::unit_uses_setjmp(&module.funcs)
        && (crate::jit::unit_uses_fibers(&module.funcs)
            || crate::jit::unit_uses_threads(&module.funcs))
    {
        return Err(errno::EINVAL);
    }

    let uses_ref = unit_uses_ref_func(&module.funcs);
    let unit_ir = temen_encode::encode_module(&module);

    let mut jit = world.jit.write().unwrap_or_else(|e| e.into_inner());
    if jit.tables.get(table_idx).is_none_or(|t| t.units_left == 0) {
        return Err(errno::ENOMEM);
    }
    let ref_slots = if uses_ref {
        let Some(slots) = jit.reserve_ref_slots(module.funcs.len()) else {
            return Err(errno::ENOSPC);
        };
        Some(slots)
    } else {
        None
    };
    let unit_id = jit.next_unit_id();
    let code = match compile_unit_for_engine(&engine, &module, unit_id, ref_slots.as_deref()) {
        Ok(c) => c,
        Err(e) => {
            if let Some(ref slots) = ref_slots {
                jit.cancel_ref_slots(slots);
            }
            return Err(e);
        }
    };
    let code_lease = {
        let arena_bytes = code.code_arena_bytes();
        if arena_bytes > 0 {
            match crate::region::BudgetRefund::try_charge(
                &world.budgets,
                world.domain.budget,
                &world.runtime.host_caps,
                arena_bytes,
            ) {
                Ok(lease) => Some(Arc::new(lease)),
                Err(e) => {
                    if let Some(ref slots) = ref_slots {
                        jit.cancel_ref_slots(slots);
                    }
                    return Err(e);
                }
            }
        } else {
            None
        }
    };
    if let Some(ref image) = data {
        let ok = mem_arc
            .as_deref()
            .is_some_and(|m| write_data_image(m, image).is_ok());
        if !ok {
            if let Some(ref slots) = ref_slots {
                jit.cancel_ref_slots(slots);
            }
            return Err(errno::EFAULT);
        }
    }
    jit.tables[table_idx].units_left -= 1;
    let geom = crate::JitEmitGeometry {
        win_log2: mem_log2,
        table_log2: (jit.table_log2 > 0).then_some(jit.table_log2),
    };
    let unit = Arc::new(RuntimeJitUnit::new(
        unit_id,
        unit_ir,
        ref_slots,
        &module,
        code,
        world.runtime.jit_wasm_emitter(),
        geom,
    ));
    let unit_idx = jit.commit_unit(table_idx, unit);
    if let Some(lease) = code_lease {
        jit.record_code_lease(unit_id, lease);
    }
    Ok(unit_idx)
}

fn jit_compile_impl(
    world: &Arc<DomainWorld>,
    table_idx: usize,
    ir_ptr: u64,
    ir_len: u64,
    sym_ptr: u64,
    sym_len: u64,
    linked: bool,
) -> i64 {
    let mem_arc = world.guest_mem_arc();
    let window_size = mem_arc.as_deref().map_or(0, |m| m.window_size());
    if ir_len > 0 && ir_ptr.checked_add(ir_len).is_none_or(|e| e > window_size) {
        return errno::EFAULT;
    }
    if linked && sym_len > 0 && sym_ptr.checked_add(sym_len).is_none_or(|e| e > window_size) {
        return errno::EFAULT;
    }

    // Pre-check byte quota before allocating guest-sized Vecs (Invariant 3 DoS guard).
    {
        let jit = world.jit.read().unwrap_or_else(|e| e.into_inner());
        let Some(tbl) = jit.tables.get(table_idx) else {
            return errno::EINVAL;
        };
        let attempt_bytes = if linked {
            ir_len.saturating_add(sym_len)
        } else {
            ir_len
        };
        if tbl.units_left == 0 || attempt_bytes > tbl.bytes_left {
            return errno::ENOMEM;
        }
    }

    let ir = match read_guest_slice(mem_arc.as_deref(), ir_ptr, ir_len) {
        Ok(b) => b,
        Err(e) => return e,
    };
    let sym = if linked {
        match read_guest_slice(mem_arc.as_deref(), sym_ptr, sym_len) {
            Ok(b) => b,
            Err(e) => return e,
        }
    } else {
        Vec::new()
    };

    let unit_idx = match jit_compile_bytes(world, table_idx, &ir, &sym, linked) {
        Ok(u) => u,
        Err(e) => return e,
    };

    let mut pb = world.powerbox.lock_mut();
    match pb.insert(
        CapEntry {
            type_id: cap_id::CODE,
            label: None,
            kind: CapKind::Code(CodeCap::JitUnit {
                table_idx: table_idx as u32,
                unit_idx,
            }),
            trust: TrustLabel::Untrusted,
        },
        None,
    ) {
        Ok(h) => i64::from(h),
        Err(e) => e,
    }
}

// ---- `AddressSpace` (cap_id 5), `SharedRegion` / `RegionPost` (cap_id 4), `Blocking` (10), `Pipe` -

fn decode_as_prot(bits: i64) -> Option<PageProt> {
    match bits {
        0 => Some(PageProt::None),
        1 => Some(PageProt::Ro),
        2 | 3 => Some(PageProt::Rw),
        _ => None,
    }
}

/// Optional exclusive flag bit (`PROT_EXCL = 0x10`) accepted by `AddressSpace` op 0 (`map`):
/// rejects `-EEXIST` when any page in the target range is already mapped (private anon or
/// `SharedRegion`) or overlaps an active `PROT_NONE` VA reservation (`#3443`).
const AS_PROT_EXCL: i64 = 0x10;

fn decode_as_prot_and_excl(bits: i64) -> Option<(PageProt, bool)> {
    let excl = (bits & AS_PROT_EXCL) != 0;
    let prot = decode_as_prot(bits & !AS_PROT_EXCL)?;
    Some((prot, excl))
}

fn confine_subrange(base: u64, size: u64, off: u64, len: u64) -> Option<u64> {
    let end = off.checked_add(len)?;
    if end > size {
        return None;
    }
    base.checked_add(off)
}

fn dispatch_address_space(
    world: &Arc<DomainWorld>,
    base: u64,
    size: u64,
    op: u32,
    args: &[i64],
) -> CapOutcome {
    match op {
        // op 0: `map(off, len, prot) -> 0 | -errno` (`prot | 0x10` = `PROT_EXCL`)
        0 => {
            let Some(mem) = world.guest_mem_arc() else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let off = *args.first().unwrap_or(&0) as u64;
            let len = *args.get(1).unwrap_or(&0) as u64;
            let Some((prot, excl)) = decode_as_prot_and_excl(*args.get(2).unwrap_or(&3)) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let Some(at) = confine_subrange(base, size, off, len) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let declared = world.image().initial_mem_bytes;
            let mut grown = world
                .grown_mem_bytes
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let old_run_n = mem.page_run_count();
            let proj_runs = mem.projected_page_run_count(at, len, prot);
            let extra_maps = proj_runs.saturating_sub(old_run_n);
            if extra_maps > 0 && !world.runtime.host_caps.try_charge_maps(extra_maps) {
                return CapOutcome::Ready(vec![errno::ENOMEM]);
            }
            let needed = if prot == PageProt::None {
                0
            } else {
                mem.tail_unheld_bytes(declared, at, len)
            };
            if needed > 0 && !world.budgets.charge_mem(world.domain.budget, needed) {
                if extra_maps > 0 {
                    world.runtime.host_caps.refund_maps(extra_maps);
                }
                return CapOutcome::Ready(vec![errno::ENOMEM]);
            }
            let res = if excl {
                mem.map_anon_excl(at, len, prot)
            } else {
                mem.map_anon(at, len, prot)
            };
            let actual_runs = mem.page_run_count();
            let map_refund = old_run_n
                .saturating_add(extra_maps)
                .saturating_sub(actual_runs);
            if map_refund > 0 {
                world.runtime.host_caps.refund_maps(map_refund);
            }
            let after = mem.tail_anon_bytes(declared);
            let refund = grown.saturating_add(needed).saturating_sub(after);
            if refund > 0 {
                world.budgets.refund_mem(world.domain.budget, refund);
            }
            *grown = after;
            match res {
                Ok(()) => CapOutcome::Ready(vec![0]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }
        // op 1: `unmap(off, len) -> 0 | -errno`
        1 => {
            let Some(mem) = world.guest_mem_arc() else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let off = *args.first().unwrap_or(&0) as u64;
            let len = *args.get(1).unwrap_or(&0) as u64;
            let Some(at) = confine_subrange(base, size, off, len) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let declared = world.image().initial_mem_bytes;
            let mut grown = world
                .grown_mem_bytes
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let old_run_n = mem.page_run_count();
            let proj_runs = mem.projected_page_run_count(at, len, PageProt::None);
            let extra_maps = proj_runs.saturating_sub(old_run_n);
            if extra_maps > 0 && !world.runtime.host_caps.try_charge_maps(extra_maps) {
                return CapOutcome::Ready(vec![errno::ENOMEM]);
            }
            let res = mem.unmap_range(at, len);
            let actual_runs = mem.page_run_count();
            let map_refund = old_run_n
                .saturating_add(extra_maps)
                .saturating_sub(actual_runs);
            if map_refund > 0 {
                world.runtime.host_caps.refund_maps(map_refund);
            }
            let after = mem.tail_anon_bytes(declared);
            let refund = grown.saturating_sub(after);
            if refund > 0 {
                world.budgets.refund_mem(world.domain.budget, refund);
            }
            *grown = after;
            match res {
                Ok(()) => CapOutcome::Ready(vec![0]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }
        // op 2: `protect(off, len, prot) -> 0 | -errno`
        2 => {
            let Some(mem) = world.guest_mem_arc() else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let off = *args.first().unwrap_or(&0) as u64;
            let len = *args.get(1).unwrap_or(&0) as u64;
            let Some(prot) = decode_as_prot(*args.get(2).unwrap_or(&0)) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let Some(at) = confine_subrange(base, size, off, len) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let declared = world.image().initial_mem_bytes;
            let mut grown = world
                .grown_mem_bytes
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let old_run_n = mem.page_run_count();
            let proj_runs = mem.projected_page_run_count(at, len, prot);
            let extra_maps = proj_runs.saturating_sub(old_run_n);
            if extra_maps > 0 && !world.runtime.host_caps.try_charge_maps(extra_maps) {
                return CapOutcome::Ready(vec![errno::ENOMEM]);
            }
            let needed = if prot == PageProt::None {
                0
            } else {
                mem.tail_unheld_bytes(declared, at, len)
            };
            if needed > 0 && !world.budgets.charge_mem(world.domain.budget, needed) {
                if extra_maps > 0 {
                    world.runtime.host_caps.refund_maps(extra_maps);
                }
                return CapOutcome::Ready(vec![errno::ENOMEM]);
            }
            let res = mem.protect_range(at, len, prot);
            let actual_runs = mem.page_run_count();
            let map_refund = old_run_n
                .saturating_add(extra_maps)
                .saturating_sub(actual_runs);
            if map_refund > 0 {
                world.runtime.host_caps.refund_maps(map_refund);
            }
            let after = mem.tail_anon_bytes(declared);
            let refund = grown.saturating_add(needed).saturating_sub(after);
            if refund > 0 {
                world.budgets.refund_mem(world.domain.budget, refund);
            }
            *grown = after;
            match res {
                Ok(()) => CapOutcome::Ready(vec![0]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }
        // op 3: `page_size() -> i64`
        3 => {
            let ps = world
                .guest_mem_arc()
                .map_or_else(temen_mem::host_page_size, |m| m.page_size());
            CapOutcome::Ready(vec![ps as i64])
        }
        // op 4: `create_region(len) -> handle | -EINVAL | -ENOMEM | -EMFILE`
        4 => {
            let len_i64 = *args.first().unwrap_or(&0);
            if len_i64 <= 0 {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let rid = world.runtime.alloc_region_id();
            let space = world.runtime.alloc_shared_mem_space();
            let reg = match RuntimeSharedRegion::try_mint_charged(
                len_i64 as u64,
                rid,
                space,
                &world.budgets,
                world.domain.budget,
                &world.runtime.host_caps,
                world.runtime.region_factory(),
            ) {
                Ok(r) => r,
                Err(e) => return CapOutcome::Ready(vec![e]),
            };
            let mut pb = world.powerbox.lock_mut();
            let entry = CapEntry {
                type_id: cap_id::SHARED_REGION,
                label: None,
                kind: CapKind::SharedRegion {
                    region: reg,
                    writable: true,
                },
                trust: TrustLabel::Untrusted,
            };
            match pb.insert(entry, None) {
                Ok(h) => CapOutcome::Ready(vec![i64::from(h)]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }
        // op 5: `map_any(len, align, prot) -> +off | -errno` (`#3443`)
        5 => {
            let Some(mem) = world.guest_mem_arc() else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let len_i64 = *args.first().unwrap_or(&0);
            let align_i64 = *args.get(1).unwrap_or(&0);
            if len_i64 <= 0 || align_i64 < 0 {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let len = len_i64 as u64;
            let align = align_i64 as u64;
            let Some(prot) = decode_as_prot(*args.get(2).unwrap_or(&3)) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let page = mem.page_size();
            let eff_align = if align == 0 { page } else { align };
            if !eff_align.is_power_of_two() || eff_align < page {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let Some(span_len) = len.checked_add(page - 1).map(|x| x & !(page - 1)) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let search_lo = base;
            let search_hi = base.saturating_add(size);
            let declared = world.image().initial_mem_bytes;
            let mut grown = world
                .grown_mem_bytes
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if prot == PageProt::None {
                return match mem.map_anon_any(search_lo, search_hi, span_len, eff_align, prot) {
                    Ok(addr) => CapOutcome::Ready(vec![(addr - base) as i64]),
                    Err(e) => CapOutcome::Ready(vec![e]),
                };
            }
            let Some(cand) = mem.find_free_va(search_lo, search_hi, span_len, eff_align) else {
                return CapOutcome::Ready(vec![errno::ENOMEM]);
            };
            let old_run_n = mem.page_run_count();
            let proj_runs = mem.projected_page_run_count(cand, span_len, prot);
            let extra_maps = proj_runs.saturating_sub(old_run_n);
            if extra_maps > 0 && !world.runtime.host_caps.try_charge_maps(extra_maps) {
                return CapOutcome::Ready(vec![errno::ENOMEM]);
            }
            let needed = mem.tail_unheld_bytes(declared, cand, span_len);
            if needed > 0 && !world.budgets.charge_mem(world.domain.budget, needed) {
                if extra_maps > 0 {
                    world.runtime.host_caps.refund_maps(extra_maps);
                }
                return CapOutcome::Ready(vec![errno::ENOMEM]);
            }
            let res = mem.map_anon_any(search_lo, search_hi, span_len, eff_align, prot);
            let actual_runs = mem.page_run_count();
            let map_refund = old_run_n
                .saturating_add(extra_maps)
                .saturating_sub(actual_runs);
            if map_refund > 0 {
                world.runtime.host_caps.refund_maps(map_refund);
            }
            let after = mem.tail_anon_bytes(declared);
            let refund = grown.saturating_add(needed).saturating_sub(after);
            if refund > 0 {
                world.budgets.refund_mem(world.domain.budget, refund);
            }
            *grown = after;
            match res {
                Ok(addr) => CapOutcome::Ready(vec![(addr - base) as i64]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }
        _ => CapOutcome::Ready(vec![errno::EINVAL]),
    }
}

fn dispatch_shared_region(
    world: &Arc<DomainWorld>,
    handle: i32,
    region: &Arc<RuntimeSharedRegion>,
    cap_writable: bool,
    op: u32,
    args: &[i64],
) -> CapResult {
    match op {
        // op 0: `map(win_off, region_off, len, prot) -> 0 | -errno`
        0 => {
            let Some(mem) = world.guest_mem_arc() else {
                return CapResult::ready1(errno::EINVAL);
            };
            let win_off = *args.first().unwrap_or(&0) as u64;
            let region_off = *args.get(1).unwrap_or(&0) as u64;
            let len = *args.get(2).unwrap_or(&0) as u64;
            let prot = *args.get(3).unwrap_or(&0) as i32;
            const PROT_READ: i32 = 1;
            const PROT_WRITE: i32 = 2;
            if (prot & PROT_READ) == 0 || (prot & !(PROT_READ | PROT_WRITE)) != 0 {
                return CapResult::ready1(errno::EINVAL);
            }
            let writable = (prot & PROT_WRITE) != 0;
            if writable && !cap_writable {
                return CapResult::ready1(errno::EACCES);
            }
            let backing: Arc<dyn SharedBacking> = Arc::clone(region) as Arc<dyn SharedBacking>;
            match mem.map_region(win_off, region_off, len, writable, backing) {
                Ok(()) => CapResult::ready1(0),
                Err(e) => CapResult::ready1(e),
            }
        }
        // op 1: `unmap(win_off, len) -> 0 | -errno`
        1 => {
            let Some(mem) = world.guest_mem_arc() else {
                return CapResult::ready1(errno::EINVAL);
            };
            let win_off = *args.first().unwrap_or(&0) as u64;
            let len = *args.get(1).unwrap_or(&0) as u64;
            match mem.unmap_region(win_off, len) {
                Ok(()) => CapResult::ready1(0),
                Err(e) => CapResult::ready1(e),
            }
        }
        // op 2: `len() -> i64`
        2 => CapResult::ready1(region.len() as i64),
        // op 3: `page_size() -> i64` (shared-region mapping granularity)
        3 => {
            let gran = world
                .guest_mem_arc()
                .map_or_else(temen_mem::host_region_granularity, |m| m.region_page_size());
            CapResult::ready1(gran as i64)
        }
        // op 4: `close() -> 0 | -EBUSY`
        4 => {
            if world
                .guest_mem_arc()
                .is_some_and(|m| m.maps_region(region.region_id()))
            {
                return CapResult::ready1(errno::EBUSY);
            }
            let mut pb = world.powerbox.lock_mut();
            if let Named::Live(slot) = pb.caps.name(handle) {
                pb.caps.retire(slot);
            }
            CapResult::ready1(0)
        }
        // op 5: `post(off, badge) -> post_handle | -EACCES | -EINVAL | -EMFILE` (mints `cap_id::POST`)
        5 => {
            if !cap_writable {
                return CapResult::ready1(errno::EACCES);
            }
            let off = *args.first().unwrap_or(&0) as u64;
            let badge = *args.get(1).unwrap_or(&0) as u64;
            if badge == 0 || !region.post_fits(off) {
                return CapResult::ready1(errno::EINVAL);
            }
            let lease = match region.acquire_post_lease() {
                Ok(l) => l,
                Err(e) => return CapResult::ready1(e),
            };
            let mut pb = world.powerbox.lock_mut();
            let entry = CapEntry {
                type_id: cap_id::POST,
                label: None,
                kind: CapKind::RegionPost {
                    region: Arc::clone(region),
                    off: off as u32,
                    badge,
                    lease,
                },
                trust: TrustLabel::Untrusted,
            };
            match pb.insert(entry, None) {
                Ok(h) => CapResult::ready1(i64::from(h)),
                Err(e) => CapResult::ready1(e),
            }
        }
        // op 6: `readonly() -> ro_region_handle | -EMFILE` (monotonic read-only attenuation, `#3272`)
        6 => {
            let mut pb = world.powerbox.lock_mut();
            let entry = CapEntry {
                type_id: cap_id::SHARED_REGION,
                label: None,
                kind: CapKind::SharedRegion {
                    region: Arc::clone(region),
                    writable: false,
                },
                trust: TrustLabel::Untrusted,
            };
            match pb.insert(entry, None) {
                Ok(h) => CapResult::ready1(i64::from(h)),
                Err(e) => CapResult::ready1(e),
            }
        }
        // op 7: `seal_write() -> 0 | -EACCES | -EBUSY` (`F_SEAL_WRITE` semantics, `#3272`)
        7 => {
            if !cap_writable {
                return CapResult::ready1(errno::EACCES);
            }
            match region.try_seal_write() {
                Ok(()) => CapResult::ready1(0),
                Err(e) => CapResult::ready1(e),
            }
        }
        // op 8: `notify_and_wait(notify_off, wake_count, wait_off, expected, timeout_ns) -> wait_status | -EINVAL`
        // Fused data-plane ring doorbell crossing (`#3312`): wakes up to `wake_count` waiters on
        // `(region, notify_off)` and atomically compares/parks on `(region, wait_off) == expected`
        // under a single `WaitIndex` lock acquisition.
        8 => {
            let notify_off = *args.first().unwrap_or(&0) as u64;
            let wake_count = *args.get(1).unwrap_or(&0) as u32;
            let wait_off = *args.get(2).unwrap_or(&0) as u64;
            let expected = *args.get(3).unwrap_or(&0) as i32;
            let timeout_ns = *args.get(4).unwrap_or(&-1);
            let len = region.len();
            if !notify_off.is_multiple_of(4)
                || notify_off.checked_add(4).is_none_or(|e| e > len)
                || !wait_off.is_multiple_of(4)
                || wait_off.checked_add(4).is_none_or(|e| e > len)
            {
                return CapResult::ready1(errno::EINVAL);
            }
            let space = region.mem_space();
            CapResult::FusedFutexWait(Box::new(crate::FusedFutexWaitPlan {
                notify_key: WaitKey::Futex {
                    space,
                    offset: notify_off,
                },
                notify_count: wake_count,
                wait_key: WaitKey::Futex {
                    space,
                    offset: wait_off,
                },
                wait_source: crate::FusedWaitSource::SharedRegion {
                    region: Arc::clone(region),
                    offset: wait_off,
                },
                expected,
                timeout_ns,
            }))
        }
        // op 9: `map_any(region_off, len, prot, repeat) -> +win_off | -errno` (`#3443`)
        9 => {
            let Some(mem) = world.guest_mem_arc() else {
                return CapResult::ready1(errno::EINVAL);
            };
            let region_off_i64 = *args.first().unwrap_or(&0);
            let len_i64 = *args.get(1).unwrap_or(&0);
            let prot = *args.get(2).unwrap_or(&0) as i32;
            let repeat_i64 = *args.get(3).unwrap_or(&1);
            if region_off_i64 < 0 || len_i64 <= 0 || repeat_i64 <= 0 || repeat_i64 > 16 {
                return CapResult::ready1(errno::EINVAL);
            }
            const PROT_READ: i32 = 1;
            const PROT_WRITE: i32 = 2;
            if (prot & PROT_READ) == 0 || (prot & !(PROT_READ | PROT_WRITE)) != 0 {
                return CapResult::ready1(errno::EINVAL);
            }
            let writable = (prot & PROT_WRITE) != 0;
            if writable && !cap_writable {
                return CapResult::ready1(errno::EACCES);
            }
            let backing: Arc<dyn SharedBacking> = Arc::clone(region) as Arc<dyn SharedBacking>;
            match mem.map_region_any(
                0,
                mem.reserved_size(),
                region_off_i64 as u64,
                len_i64 as u64,
                writable,
                repeat_i64 as u32,
                backing,
            ) {
                Ok(win_off) => CapResult::ready1(win_off as i64),
                Err(e) => CapResult::ready1(e),
            }
        }
        _ => CapResult::ready1(errno::EINVAL),
    }
}

fn signal_region_post(region: &Arc<RuntimeSharedRegion>, off: u32, badge: u64, waits: &WaitIndex) {
    region.atomic_rmw(u64::from(off), 8, 3 /* Or */, badge);
    region.atomic_rmw(u64::from(off) + 8, 4, 0 /* Add */, 1);
    waits.notify(
        WaitKey::Futex {
            space: region.mem_space(),
            offset: u64::from(off) + 8,
        },
        u32::MAX,
        WakeReason::Ready,
    );
}

/// `SvcNotifier` adapter signalling a `cap_id::POST` doorbell when `ServeQueue` becomes ready (`#3270`).
pub(crate) struct RegionPostNotifier {
    pub(crate) region: Arc<RuntimeSharedRegion>,
    pub(crate) off: u32,
    pub(crate) badge: u64,
    pub(crate) _lease: RegionPostLease,
}

impl SvcNotifier for RegionPostNotifier {
    fn notify(&self, waits: &WaitIndex) {
        signal_region_post(&self.region, self.off, self.badge, waits);
    }
}

fn dispatch_region_post(
    world: &Arc<DomainWorld>,
    handle: i32,
    region: &Arc<RuntimeSharedRegion>,
    off: u32,
    badge: u64,
    op: u32,
    args: &[i64],
) -> CapResult {
    match op {
        // op 0: `signal() -> 0` (atomic OR badge at `off`, atomic +1 seq at `off + 8`, wake futex)
        0 => {
            signal_region_post(region, off, badge, &world.waits);
            CapResult::ready1(0)
        }
        // op 1: `close() -> 0`
        1 => {
            let mut pb = world.powerbox.lock_mut();
            if let Named::Live(slot) = pb.caps.name(handle) {
                pb.caps.retire(slot);
            }
            CapResult::ready1(0)
        }
        // op 2: `signal_and_wait(wait_addr, expected, timeout_ns) -> wait_status | -EINVAL | -EFAULT`
        // Fused doorbell signal + futex wait (`#3312`): validates `wait_addr` BEFORE mutating the
        // peer's post block, then atomically ORs `badge`, increments `seq`, wakes peer waiters,
        // and parks on `wait_addr == expected` under a single `WaitIndex` lock acquisition.
        2 => {
            let wait_addr = *args.first().unwrap_or(&0) as u64;
            let expected = *args.get(1).unwrap_or(&0) as i32;
            let timeout_ns = *args.get(2).unwrap_or(&-1);
            if !wait_addr.is_multiple_of(4) {
                return CapResult::ready1(errno::EINVAL);
            }
            let Some(mem) = world.guest_mem_arc() else {
                return CapResult::ready1(errno::EFAULT);
            };
            let mut probe = [0u8; 4];
            if mem.read_bytes(wait_addr, &mut probe).is_err() {
                return CapResult::ready1(errno::EFAULT);
            }
            // Wait address validated — publish badge + seq and hand off to fused wait execution.
            region.atomic_rmw(u64::from(off), 8, 3 /* Or */, badge);
            region.atomic_rmw(u64::from(off) + 8, 4, 0 /* Add */, 1);
            let wait_key = world.futex_key(wait_addr);
            CapResult::FusedFutexWait(Box::new(crate::FusedFutexWaitPlan {
                notify_key: WaitKey::Futex {
                    space: region.mem_space(),
                    offset: u64::from(off) + 8,
                },
                notify_count: u32::MAX,
                wait_key,
                wait_source: crate::FusedWaitSource::GuestAddr(wait_addr),
                expected,
                timeout_ns,
            }))
        }
        _ => CapResult::ready1(errno::EINVAL),
    }
}

/// Trust-delegation capability dispatch (`cap_id::ATTESTER = 12`, `#3263`).
fn dispatch_attester(
    world: &Arc<DomainWorld>,
    set: &TrustSet,
    op: u32,
    args: &[i64],
) -> CapOutcome {
    match op {
        // op 0: `attest(h, path_ptr, path_len) -> attested_h | -EINVAL | -EPERM | -EBADF | -EFAULT | -EMFILE`
        // Mints a NEW immutable handle with `TrustLabel::Trusted(Exact(path))`, never mutating `h`.
        0 => {
            let h = *args.first().unwrap_or(&0) as i32;
            let ptr = *args.get(1).unwrap_or(&0) as u64;
            let len = *args.get(2).unwrap_or(&0) as u64;
            let path = match read_trust_path(world, ptr, len) {
                Ok(p) => p,
                Err(e) => return CapOutcome::Ready(vec![e]),
            };
            if !set.covers_path(&path) {
                return CapOutcome::Ready(vec![errno::EPERM]);
            }
            let mut pb = world.powerbox.lock_mut();
            let mut attested = match pb.caps.name(h) {
                Named::Live(slot) => pb.caps.get(slot).unwrap().clone(),
                Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
                Named::Forged => return CapOutcome::Trap(Trap::CapFault),
            };
            attested.label = None;
            attested.trust = TrustLabel::Trusted(TrustPattern::Exact(path));
            match pb.insert(attested, None) {
                Ok(new_h) => CapOutcome::Ready(vec![i64::from(new_h)]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }
        // op 1: `narrow(patterns_ptr, patterns_len) -> new_attester_h | -EINVAL | -EPERM | -EFAULT | -EMFILE`
        1 => {
            let ptr = *args.first().unwrap_or(&0) as u64;
            let len = *args.get(1).unwrap_or(&0) as u64;
            if len == 0 || len > temen_kernel::trust::MAX_TRUST_LIST_BYTES as u64 {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let Some(mem) = world.guest_mem_arc() else {
                return CapOutcome::Ready(vec![errno::EFAULT]);
            };
            let mut buf = vec![0u8; len as usize];
            if mem.read_bytes(ptr, &mut buf).is_err() {
                return CapOutcome::Ready(vec![errno::EFAULT]);
            }
            let Some(requested) = TrustSet::parse_lines(&buf) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let Some(narrowed) = set.narrow(&requested) else {
                return CapOutcome::Ready(vec![errno::EPERM]);
            };
            let mut pb = world.powerbox.lock_mut();
            let entry = CapEntry {
                type_id: cap_id::ATTESTER,
                label: None,
                kind: CapKind::Attester(narrowed),
                trust: TrustLabel::Untrusted,
            };
            match pb.insert(entry, None) {
                Ok(new_h) => CapOutcome::Ready(vec![i64::from(new_h)]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }
        // op 2: `patterns(buf_ptr, buf_cap) -> len | -EFAULT`
        2 => {
            let ptr = *args.first().unwrap_or(&0) as u64;
            let cap = *args.get(1).unwrap_or(&0) as u64;
            let encoded = set.encode_lines();
            let len = encoded.len() as u64;
            if len <= cap {
                let Some(mem) = world.guest_mem_arc() else {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                };
                if mem.write_bytes(ptr, encoded.as_bytes()).is_err() {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                }
            }
            CapOutcome::Ready(vec![len as i64])
        }
        // op 3: `covers(path_ptr, path_len) -> 0 | 1 | -EINVAL | -EFAULT`
        3 => {
            let ptr = *args.first().unwrap_or(&0) as u64;
            let len = *args.get(1).unwrap_or(&0) as u64;
            let path = match read_trust_path(world, ptr, len) {
                Ok(p) => p,
                Err(e) => return CapOutcome::Ready(vec![e]),
            };
            CapOutcome::Ready(vec![i64::from(set.covers_path(&path))])
        }
        _ => CapOutcome::Trap(Trap::CapFault),
    }
}

fn dispatch_pipe_end(
    world: &Arc<DomainWorld>,
    handle: i32,
    pipe: &Arc<PipeState>,
    is_write: bool,
    op: u32,
    args: &[i64],
) -> CapOutcome {
    match (is_write, op) {
        // read(ptr, len) -> n | 0 (EOF) | -EFAULT | Park
        (false, 0) => {
            if args.len() < 2 {
                return CapOutcome::Trap(Trap::Malformed);
            }
            let Some(mem) = world.guest_mem_arc() else {
                return CapOutcome::Ready(vec![errno::EFAULT]);
            };
            let ptr = args[0] as u64;
            let len = args[1].max(0) as usize;
            if len == 0 {
                return CapOutcome::Ready(vec![0]);
            }
            let mut buf = vec![0u8; len.min(DEFAULT_PIPE_CAP)];
            match pipe.try_read(&mut buf) {
                Some(n) => {
                    if n > 0 {
                        if mem.write_bytes(ptr, &buf[..n]).is_err() {
                            return CapOutcome::Ready(vec![errno::EFAULT]);
                        }
                        world.waits.notify(
                            WaitKey::Object(pipe.writable_waitable),
                            u32::MAX,
                            WakeReason::Ready,
                        );
                    }
                    CapOutcome::Ready(vec![n as i64])
                }
                None => {
                    let key = WaitKey::Object(pipe.readable_waitable);
                    world
                        .runtime
                        .register_wait_check(key, WaitCheck::PipeReadable(Arc::downgrade(pipe)));
                    CapOutcome::Park {
                        key,
                        deadline: None,
                        interruptible: true,
                    }
                }
            }
        }
        // write(ptr, len) -> n | -EPIPE | -EFAULT | Park
        (true, 1) => {
            if args.len() < 2 {
                return CapOutcome::Trap(Trap::Malformed);
            }
            let Some(mem) = world.guest_mem_arc() else {
                return CapOutcome::Ready(vec![errno::EFAULT]);
            };
            let ptr = args[0] as u64;
            let len = args[1].max(0) as usize;
            if len == 0 {
                return CapOutcome::Ready(vec![0]);
            }
            let mut buf = vec![0u8; len.min(DEFAULT_PIPE_CAP)];
            if mem.read_bytes(ptr, &mut buf).is_err() {
                return CapOutcome::Ready(vec![errno::EFAULT]);
            }
            match pipe.try_write(&buf) {
                Ok(n) => {
                    if n > 0 {
                        world.waits.notify(
                            WaitKey::Object(pipe.readable_waitable),
                            u32::MAX,
                            WakeReason::Ready,
                        );
                    }
                    CapOutcome::Ready(vec![n as i64])
                }
                Err(true) => CapOutcome::Ready(vec![errno::EPIPE]),
                Err(false) => {
                    let key = WaitKey::Object(pipe.writable_waitable);
                    world
                        .runtime
                        .register_wait_check(key, WaitCheck::PipeWritable(Arc::downgrade(pipe)));
                    CapOutcome::Park {
                        key,
                        deadline: None,
                        interruptible: true,
                    }
                }
            }
        }
        // close() -> 0
        (_, 2) => {
            let retired = {
                let mut pb = world.powerbox.lock_mut();
                if let Named::Live(slot) = pb.caps.name(handle) {
                    pb.caps.retire(slot)
                } else {
                    None
                }
            };
            drop(retired);
            CapOutcome::Ready(vec![0])
        }
        (true, 0) | (false, 1) => CapOutcome::Ready(vec![errno::EINVAL]),
        _ => CapOutcome::Ready(vec![errno::EBADF]),
    }
}

// ---- `ModuleLoader` (cap_id 7) & `Module` (cap_id 8) -------------------------------------------

fn dispatch_module_loader(world: &Arc<DomainWorld>, op: u32, args: &[i64]) -> CapOutcome {
    if op != 0 {
        return CapOutcome::Trap(Trap::CapFault);
    }
    let Some(mem) = world.guest_mem_arc() else {
        return CapOutcome::Ready(vec![errno::EFAULT]);
    };
    let ptr = *args.first().unwrap_or(&0) as u64;
    let len = *args.get(1).unwrap_or(&0) as u64;
    if len == 0 || len > 16 * 1024 * 1024 {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    }
    let mut bytes = vec![0u8; len as usize];
    if mem.read_bytes(ptr, &mut bytes).is_err() {
        return CapOutcome::Ready(vec![errno::EFAULT]);
    }
    let Ok(module) = decode_ir(&bytes) else {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    };
    let eng = world.engine();
    let Ok(compiled) = eng.compile_same_for_runtime(&module, &world.runtime) else {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    };
    let code_lease = {
        let arena_bytes = compiled.code_arena_bytes();
        if arena_bytes > 0 {
            match crate::region::BudgetRefund::try_charge(
                &world.budgets,
                world.domain.budget,
                &world.runtime.host_caps,
                arena_bytes,
            ) {
                Ok(lease) => Some(Arc::new(lease)),
                Err(e) => return CapOutcome::Ready(vec![e]),
            }
        } else {
            None
        }
    };
    let mut pb = world.powerbox.lock_mut();
    let entry = CapEntry {
        type_id: cap_id::CODE,
        label: None,
        kind: CapKind::Code(CodeCap::Module {
            engine: compiled,
            durable_attested: true,
            loader_minted: true,
            _code_lease: code_lease,
        }),
        trust: TrustLabel::Untrusted,
    };
    match pb.insert(entry, None) {
        Ok(h) => CapOutcome::Ready(vec![i64::from(h)]),
        Err(e) => CapOutcome::Ready(vec![e]),
    }
}

/// Parsed §14 spawn grant list shared by `Instantiator.spawn` (op 0) and
/// `Code.unbound` (op 1) (Invariant 15).
struct ParsedSpawnGrants {
    grants: Vec<(String, CapEntry)>,
    empty_grants: Vec<String>,
    end_post: Option<(Arc<RuntimeSharedRegion>, u32, u64, Option<RegionPostLease>)>,
}

/// Parse `grants_n` 16-byte grant records at `grants_ptr` from `mem` against `world`'s powerbox.
/// Reading out of bounds or from an absent page traps `MemoryFault`; malformed counts/names/forged
/// handles trap `CapFault`; a spent handle completes with `-EBADF` (`Ok(Err(errno))`).
fn parse_spawn_grants(
    world: &Arc<DomainWorld>,
    mem: &dyn temen_kernel::GuestMem,
    grants_ptr: u64,
    grants_n: u64,
) -> Result<ParsedSpawnGrants, CapOutcome> {
    if grants_n > MAX_SPAWN_GRANTS {
        return Err(CapOutcome::Trap(Trap::CapFault));
    }
    let mut grants: Vec<(String, CapEntry)> = Vec::with_capacity(grants_n as usize);
    let mut empty_grants: Vec<String> = Vec::new();
    let mut end_post: Option<(Arc<RuntimeSharedRegion>, u32, u64, Option<RegionPostLease>)> = None;
    for i in 0..grants_n {
        let Some(off) = i.checked_mul(16).and_then(|d| grants_ptr.checked_add(d)) else {
            return Err(CapOutcome::Trap(Trap::MemoryFault));
        };
        let mut raw = [0u8; 16];
        if mem.read_bytes(off, &mut raw).is_err() {
            return Err(CapOutcome::Trap(Trap::MemoryFault));
        }
        let name_off = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as u64;
        let name_len = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
        if name_len > MAX_GRANT_NAME {
            return Err(CapOutcome::Trap(Trap::CapFault));
        }
        let g_handle = i32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let mut name_buf = vec![0u8; name_len];
        if mem.read_bytes(name_off, &mut name_buf).is_err() {
            return Err(CapOutcome::Trap(Trap::MemoryFault));
        }
        let Ok(name) = String::from_utf8(name_buf) else {
            return Err(CapOutcome::Trap(Trap::CapFault));
        };
        // #1936: `"end"` names the child's end post — must be a live `RegionPost`, at most one,
        // and stays outside the child's powerbox / name directory.
        if name == "end" {
            if end_post.is_some()
                || g_handle as u32 == GRANT_EMPTY
                || (g_handle as u32) & 0xC000_0000 == GRANT_SERVE_LIVE_TAG
            {
                return Err(CapOutcome::Trap(Trap::CapFault));
            }
            let pb = world.powerbox.lock_read();
            match pb.caps.name(g_handle) {
                Named::Live(slot) => match &pb.caps.get(slot).unwrap().kind {
                    CapKind::RegionPost {
                        region,
                        off,
                        badge,
                        lease,
                    } => {
                        end_post = Some((Arc::clone(region), *off, *badge, Some(lease.clone())));
                    }
                    _ => return Err(CapOutcome::Trap(Trap::CapFault)),
                },
                Named::Forged | Named::Spent => return Err(CapOutcome::Trap(Trap::CapFault)),
            }
            continue;
        }
        if let Some(star) = name.find('*') {
            if g_handle as u32 != GRANT_EMPTY || star + 1 != name.len() {
                return Err(CapOutcome::Trap(Trap::CapFault));
            }
        }
        if g_handle as u32 == GRANT_EMPTY {
            empty_grants.push(name);
            continue;
        }
        let entry = if (g_handle as u32) & 0xC000_0000 == GRANT_SERVE_LIVE_TAG {
            let export_idx = (g_handle as u32) & 0x3FFF_FFFF;
            match make_live_offer_entry(&world.runtime, world, export_idx, Some(name.clone())) {
                Ok(e) => e,
                Err(_) => return Err(CapOutcome::Trap(Trap::CapFault)),
            }
        } else {
            let mut cloned = {
                let pb = world.powerbox.lock_read();
                match pb.caps.name(g_handle) {
                    Named::Forged => return Err(CapOutcome::Trap(Trap::CapFault)),
                    Named::Spent => return Err(CapOutcome::Ready(vec![errno::EBADF])),
                    Named::Live(slot) => {
                        let cloned = pb.caps.get(slot).unwrap().clone();
                        match cloned.kind {
                            CapKind::Code(CodeCap::JitUnit { .. } | CodeCap::StagedJit(_)) => {
                                return Err(CapOutcome::Ready(vec![errno::EINVAL]));
                            }
                            ref other if !can_regrant_kind(other) => {
                                return Err(CapOutcome::Trap(Trap::CapFault));
                            }
                            _ => {}
                        }
                        cloned
                    }
                }
            };
            // `#1296`: attenuate `CapKind::Jit` to the parent's remaining quota strictly
            // outside `world.powerbox` lock (preserving lock ordering).
            attenuate_jit_cap(world, &mut cloned);
            // Preserve `cloned.trust` verbatim (unwrapped host pass-through keeps its
            // original host-name trust label, blocking name-substitution attacks).
            cloned.label = Some(name.clone());
            cloned
        };
        grants.push((name, entry));
    }
    Ok(ParsedSpawnGrants {
        grants,
        empty_grants,
        end_post,
    })
}

/// Attenuate a cloned `CapKind::Jit` entry to `src`'s remaining quota (`units_left`,
/// `bytes_left`) before re-granting it to another domain (`#1296`, Invariant 3), and reset
/// `table_idx = u32::MAX` so the recipient allocates its own domain-local table.
///
/// Acquires `src.jit.read()`; callers MUST NOT hold `src.powerbox` across this call.
fn attenuate_jit_cap(src: &DomainWorld, entry: &mut CapEntry) {
    if let CapKind::Jit {
        ref mut table_idx,
        ref mut config,
    } = entry.kind
    {
        if *table_idx != u32::MAX {
            let jit = src.jit.read().unwrap_or_else(|e| e.into_inner());
            if let Some(tbl) = jit.tables.get(*table_idx as usize) {
                config.max_units = config.max_units.min(tbl.units_left);
                config.max_blob_bytes = config.max_blob_bytes.min(tbl.bytes_left);
            }
        }
        *table_idx = u32::MAX;
    }
}

fn dispatch_code_cap(
    world: &Arc<DomainWorld>,
    code: &CodeCap,
    op: u32,
    args: &[i64],
) -> CapOutcome {
    match op {
        // op 0: `window() -> size_log2 | -EINVAL`
        0 => match code {
            CodeCap::Module { engine, .. } => CapOutcome::Ready(vec![engine
                .memory_size_log2()
                .map_or(errno::EINVAL, i64::from)]),
            CodeCap::JitUnit { table_idx, .. } => {
                let jit = world.jit.read().unwrap_or_else(|e| e.into_inner());
                let log2 = jit
                    .tables
                    .get(*table_idx as usize)
                    .and_then(|t| t.mem_log2)
                    .map_or(errno::EINVAL, i64::from);
                CapOutcome::Ready(vec![log2])
            }
            CodeCap::StagedJit(_) => CapOutcome::Ready(vec![errno::EINVAL]),
            CodeCap::CompiledLibrary(lib) => CapOutcome::Ready(vec![lib
                .memory_size_log2()
                .map_or(errno::EINVAL, i64::from)]),
            CodeCap::LinkedProgram(prog) => CapOutcome::Ready(vec![prog
                .memory_size_log2()
                .map_or(errno::EINVAL, i64::from)]),
        },
        // op 1: `unbound(grants_ptr, grants_n, buf_ptr, buf_cap) -> name_len | 0 | -errno` (#2864)
        1 => {
            if args.len() < 4 {
                return CapOutcome::Trap(Trap::CapFault);
            }
            let grants_ptr = args[0] as u64;
            let grants_n = args[1] as u64;
            let buf_ptr = args[2] as u64;
            let buf_cap = args[3] as u64;
            let Some(mem) = world.guest_mem_arc() else {
                return CapOutcome::Trap(Trap::MemoryFault);
            };
            let parsed = match parse_spawn_grants(world, mem.as_ref(), grants_ptr, grants_n) {
                Ok(p) => p,
                Err(out) => return out,
            };
            let (imports, types) = match code {
                CodeCap::Module { engine, .. } => (engine.imports(), engine.types()),
                CodeCap::LinkedProgram(prog) => (prog.merged_imports(), prog.merged_types()),
                CodeCap::JitUnit { .. } | CodeCap::StagedJit(_) | CodeCap::CompiledLibrary(_) => {
                    // Linked JIT units and standalone PIC libraries carry zero unresolved manifest imports.
                    return CapOutcome::Ready(vec![0]);
                }
            };
            // Build a transient child powerbox identical to spawn (including starter grants) so
            // `bind_imports_with_rules_from` gives the exact same answer as spawn, then drop it so
            // any cloned pipe ends are immediately released.
            let mut pb = Powerbox::new(imports.len());
            let _ = pb.insert(
                CapEntry {
                    type_id: cap_id::INSTANTIATOR,
                    label: Some("instantiator".into()),
                    kind: CapKind::Instantiator,
                    trust: TrustLabel::for_host_name("instantiator"),
                },
                Some("instantiator"),
            );
            let _ = pb.insert(
                CapEntry {
                    type_id: cap_id::ADDRESS_SPACE,
                    label: Some("addrspace".into()),
                    kind: CapKind::AddressSpace { base: 0, size: 0 },
                    trust: TrustLabel::for_host_name("addrspace"),
                },
                Some("addrspace"),
            );
            if let Some(bref) = BudgetTree::hold(&world.budgets, world.domain.budget) {
                let _ = pb.insert(
                    CapEntry {
                        type_id: cap_id::BUDGET,
                        label: Some("budget".into()),
                        kind: CapKind::Budget(bref),
                        trust: TrustLabel::for_host_name("budget"),
                    },
                    Some("budget"),
                );
            }
            let has_exit_grant = parsed.grants.iter().any(|(n, _)| n == "exit")
                || parsed.empty_grants.iter().any(|n| n == "exit");
            if !has_exit_grant {
                let _ = pb.insert(
                    CapEntry {
                        type_id: cap_id::EXIT,
                        label: Some("exit".into()),
                        kind: CapKind::DomainExit,
                        trust: TrustLabel::for_host_name("exit"),
                    },
                    Some("exit"),
                );
            }
            for (name, entry) in parsed.grants {
                if pb.insert(entry, Some(&name)).is_err() {
                    return CapOutcome::Trap(Trap::CapFault);
                }
            }
            pb.apply_aliases(&[("memory".to_string(), "addrspace".to_string())]);
            pb.empty_grants.extend(parsed.empty_grants);
            match pb.bind_imports_with_rules_from(imports, types, &[]) {
                Ok(()) => CapOutcome::Ready(vec![0]),
                Err(missing) => {
                    let bytes = missing.as_bytes();
                    let n = (bytes.len() as u64).min(buf_cap) as usize;
                    if n > 0 && mem.write_bytes(buf_ptr, &bytes[..n]).is_err() {
                        return CapOutcome::Ready(vec![errno::EFAULT]);
                    }
                    CapOutcome::Ready(vec![bytes.len() as i64])
                }
            }
        }
        _ => CapOutcome::Trap(Trap::CapFault),
    }
}

// ---- `Budget` (cap_id 10) ----------------------------------------------------------------------

fn dispatch_budget(
    world: &Arc<DomainWorld>,
    handle: i32,
    bid: BudgetId,
    op: u32,
    args: &[i64],
) -> CapOutcome {
    match op {
        // op 0: `split(fuel, mem, tasks[, lanes]) -> handle | -errno`
        0 => {
            let opt_u64 = |i: usize| -> u64 {
                let v = *args.get(i).unwrap_or(&-1);
                if v < 0 {
                    u64::MAX
                } else {
                    v as u64
                }
            };
            let lanes = args.get(3).copied().map_or(u32::MAX, |v| {
                if v < 0 {
                    u32::MAX
                } else {
                    (v as u64).min(u64::from(u32::MAX)) as u32
                }
            });
            let req = Limits {
                fuel: opt_u64(0),
                mem: opt_u64(1),
                tasks: opt_u64(2),
                lanes,
            };
            let Some(child_bref) = BudgetTree::split_ref(&world.budgets, bid, req) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let mut pb = world.powerbox.lock_mut();
            let entry = CapEntry {
                type_id: cap_id::BUDGET,
                label: None,
                kind: CapKind::Budget(child_bref),
                trust: TrustLabel::Untrusted,
            };
            match pb.insert(entry, None) {
                Ok(h) => CapOutcome::Ready(vec![i64::from(h)]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }
        // op 1: `read(field) -> room | -EINVAL` (`0` fuel, `1` mem, `2` tasks, `3` lanes; `-1` unbounded)
        1 => {
            let field = *args.first().unwrap_or(&-1);
            let Some(room) = world.budgets.read_guest(bid) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let fmt_u64 = |v: u64| {
                if v == u64::MAX {
                    -1
                } else {
                    v.min(i64::MAX as u64) as i64
                }
            };
            let val = match field {
                0 => fmt_u64(room.fuel),
                1 => fmt_u64(room.mem),
                2 => fmt_u64(room.tasks),
                3 => {
                    if room.lanes == u32::MAX {
                        -1
                    } else {
                        i64::from(room.lanes)
                    }
                }
                _ => errno::EINVAL,
            };
            CapOutcome::Ready(vec![val])
        }
        // op 2: `transfer(dst_h, fuel, mem, tasks[, lanes]) -> 0 | -errno`
        2 => {
            let dst_h = *args.first().unwrap_or(&0) as i32;
            let target_bid = {
                let pb = world.powerbox.lock_read();
                match pb.caps.name(dst_h) {
                    Named::Live(slot) => match &pb.caps.get(slot).unwrap().kind {
                        CapKind::Budget(b) => Some(b.id()),
                        _ => return CapOutcome::Ready(vec![errno::EINVAL]),
                    },
                    Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
                    Named::Forged => return CapOutcome::Trap(Trap::CapFault),
                }
            };
            let target_bid = target_bid.unwrap();
            let opt_u64 = |i: usize| -> u64 {
                let v = *args.get(i).unwrap_or(&0);
                if v < 0 {
                    u64::MAX
                } else {
                    v as u64
                }
            };
            let lanes = args.get(4).copied().map_or(0, |v| {
                if v < 0 {
                    u32::MAX
                } else {
                    (v as u64).min(u64::from(u32::MAX)) as u32
                }
            });
            let lim = Limits {
                fuel: opt_u64(1),
                mem: opt_u64(2),
                tasks: opt_u64(3),
                lanes,
            };
            if world.budgets.transfer_add(bid, target_bid, lim) {
                CapOutcome::Ready(vec![0])
            } else {
                CapOutcome::Ready(vec![errno::EINVAL])
            }
        }
        // op 3: `close() -> 0 | -EINVAL`
        3 => {
            if !world.budgets.close(bid) {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let mut pb = world.powerbox.lock_mut();
            if let Named::Live(slot) = pb.caps.name(handle) {
                pb.caps.retire(slot);
            }
            CapOutcome::Ready(vec![0])
        }
        _ => CapOutcome::Ready(vec![errno::EINVAL]),
    }
}

// ---- `Instantiator` (cap_id 6 — §14 detached children) -----------------------------------------

fn dispatch_instantiator(
    world: &Arc<DomainWorld>,
    op: u32,
    args: &[i64],
    fuel: &mut FuelCell,
) -> CapOutcome {
    match op {
        // op 0: `spawn(rec_ptr) -> child_handle | -errno`
        0 => {
            let Some(&rec_ptr) = args.first() else {
                return CapOutcome::Trap(Trap::CapFault);
            };
            dispatch_instantiate_rec(world, rec_ptr as u64, fuel)
        }

        // op 1: `join(child_or_thread) -> (status, value)` (#2043 unified handle table)
        1 => {
            let Some(&raw_child) = args.first() else {
                return CapOutcome::Trap(Trap::CapFault);
            };
            let child_h = raw_child as i32;
            match world.lookup_thread_join(child_h) {
                crate::driver::ThreadJoinLookup::FinishedChild(exit) => {
                    let (status, val) = crate::driver::child_exit_join_pair(&exit);
                    CapOutcome::Ready(vec![status, val])
                }
                crate::driver::ThreadJoinLookup::FinishedThread(exit) => match exit {
                    ContextExit::Returned(v) => {
                        CapOutcome::Ready(vec![0i64, v.first().copied().unwrap_or(0)])
                    }
                    ContextExit::Trapped(t) => CapOutcome::Trap(t),
                    ContextExit::Exited(code) => CapOutcome::Trap(Trap::Exit(code)),
                },
                crate::driver::ThreadJoinLookup::Spent => CapOutcome::Ready(vec![errno::EBADF, 0]),
                crate::driver::ThreadJoinLookup::Fault => CapOutcome::Trap(Trap::ThreadFault),
                crate::driver::ThreadJoinLookup::Running(waitable, opt_child) => {
                    let key = WaitKey::Object(waitable);
                    let check = match opt_child {
                        Some(cw) => WaitCheck::ChildJoinExit(cw),
                        None => WaitCheck::ThreadExit {
                            world: Arc::clone(world),
                            handle: child_h,
                        },
                    };
                    world.runtime.register_wait_check(key, check);
                    CapOutcome::Park {
                        key,
                        deadline: None,
                        interruptible: true,
                    }
                }
            }
        }

        // op 2: `poll(child_or_thread) -> 0 (running) | 1 (returned) | 2 (trapped) | -EBADF`
        2 => {
            flush_carrier_deferred_handoffs(&world.waits);
            let child_h = *args.first().unwrap_or(&0) as i32;
            world.poll_child_or_thread(child_h)
        }

        // op 3: `detach(child_or_thread) -> 0 | -EBADF`
        3 => {
            let child_h = *args.first().unwrap_or(&0) as i32;
            world.detach_child_or_thread(child_h)
        }

        // op 4: `kill(child) -> 0 | -EBADF`
        4 => {
            let child_h = *args.first().unwrap_or(&0) as i32;
            match world.lookup_child_domain(child_h) {
                Ok(child_world) => {
                    child_world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
                    CapOutcome::Ready(vec![0])
                }
                Err(outcome) => outcome,
            }
        }

        // op 5: `child_offer(child, export_idx) -> handle | -errno`
        5 => {
            if args.len() < 2 {
                return CapOutcome::Trap(Trap::CapFault);
            }
            let child_h = args[0] as i32;
            let export_idx = args[1];
            if export_idx < 0 || export_idx > i64::from(u32::MAX) {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let Ok(child_world) = world.lookup_child_domain(child_h) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let entry = match make_live_offer_entry(
                &world.runtime,
                &child_world,
                export_idx as u32,
                None,
            ) {
                Ok(e) => e,
                Err(e) => return CapOutcome::Ready(vec![e]),
            };
            let mut pb = world.powerbox.lock_mut();
            match pb.insert(entry, None) {
                Ok(h) => CapOutcome::Ready(vec![i64::from(h)]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }

        // op 6: `grant(child, handle, name_ptr, name_len) -> child_handle | -errno`
        // (Invariant 3 subset attenuation, #3372: every cross-domain grant carries a name)
        6 => {
            let child_h = *args.first().unwrap_or(&0) as i32;
            let cap_h = *args.get(1).unwrap_or(&0) as i32;
            let name_ptr = *args.get(2).unwrap_or(&0) as u64;
            let name_len_i64 = *args.get(3).unwrap_or(&0);
            // #2220: validate the granted handle BEFORE inspecting the child or name, so a forged
            // or non-regrantable handle traps `CapFault` regardless of child state.
            let mut cap_entry = if (cap_h as u32) & 0xC000_0000 == GRANT_SERVE_LIVE_TAG {
                let export_idx = (cap_h as u32) & 0x3FFF_FFFF;
                match make_live_offer_entry(&world.runtime, world, export_idx, None) {
                    Ok(e) => e,
                    Err(_) => return CapOutcome::Trap(Trap::CapFault),
                }
            } else {
                let pb = world.powerbox.lock_read();
                match pb.caps.name(cap_h) {
                    Named::Forged | Named::Spent => return CapOutcome::Trap(Trap::CapFault),
                    Named::Live(slot) => {
                        let entry = pb.caps.get(slot).unwrap();
                        if !can_regrant_kind(&entry.kind) {
                            return CapOutcome::Trap(Trap::CapFault);
                        }
                        entry.clone()
                    }
                }
            };
            if name_len_i64 <= 0 || (name_len_i64 as u64) > MAX_GRANT_NAME as u64 {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let name = {
                let Some(mem) = world.guest_mem_arc() else {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                };
                let mut buf = vec![0u8; name_len_i64 as usize];
                if mem.read_bytes(name_ptr, &mut buf).is_err() {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                }
                match String::from_utf8(buf) {
                    Ok(s) => s,
                    Err(_) => return CapOutcome::Ready(vec![errno::EINVAL]),
                }
            };
            let Ok(child_world) = world.lookup_child_domain(child_h) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            if child_world.child_join_exit().is_some() {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            // `#1296`: attenuate `CapKind::Jit` to the parent's remaining quota and allocate a
            // fresh per-child JIT table strictly outside `child_world.powerbox` lock.
            attenuate_jit_cap(world, &mut cap_entry);
            if let CapKind::Jit {
                ref mut table_idx,
                config,
            } = cap_entry.kind
            {
                *table_idx = child_world.alloc_jit_table(config);
            }
            cap_entry.label = Some(name.clone());
            let mut child_pb = child_world.powerbox.lock_mut();
            match child_pb.insert(cap_entry, Some(&name)) {
                Ok(h) => CapOutcome::Ready(vec![i64::from(h)]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }

        // op 7: `freeze_child(child_h, flags, base_digest_ptr, out_region_h, out_off, out_cap) -> bytes_written | -errno` (#3548)
        7 => dispatch_instantiator_freeze_child(world, args),

        // op 8: `thaw_child(rec_ptr, artifact_region_h, artifact_off, artifact_len) -> child_h | -errno` (#3548)
        8 => dispatch_instantiator_thaw_child(world, args),

        // op 9: `pause_child(child_h, paused) -> 0 | -errno` (#3548)
        9 => dispatch_instantiator_pause_child(world, args),

        _ => CapOutcome::Trap(Trap::CapFault),
    }
}

/// Whether a capability in a parent's powerbox may be re-granted into a §14 child (via spawn
/// grants or `Instantiator.grant`). Window-coordinate and domain-local authorities
/// (`AddressSpace`, `Instantiator`, `DomainExit`, `ModuleLoader`, `Budget`, domain-bound
/// `CodeCap::JitUnit`) cannot be re-granted. `Attester` CAN be re-granted (typically after `narrow`).
fn can_regrant_kind(kind: &CapKind) -> bool {
    !matches!(
        kind,
        CapKind::Instantiator
            | CapKind::DomainExit
            | CapKind::ModuleLoader
            | CapKind::Budget(_)
            | CapKind::AddressSpace { .. }
            | CapKind::Code(CodeCap::JitUnit { .. } | CodeCap::StagedJit(_))
    )
}

fn dispatch_instantiate_rec(
    world: &Arc<DomainWorld>,
    rec_ptr: u64,
    fuel: &mut FuelCell,
) -> CapOutcome {
    let Some(mem) = world.guest_mem_arc() else {
        return CapOutcome::Trap(Trap::MemoryFault);
    };
    let mut rec_bytes = [0u8; SPAWN_REC_LEN];
    if mem.read_bytes(rec_ptr, &mut rec_bytes).is_err() {
        return CapOutcome::Trap(Trap::MemoryFault);
    }
    let Some(rec) = SpawnRec::parse(&rec_bytes) else {
        return CapOutcome::Trap(Trap::CapFault);
    };
    if rec.grants_n > MAX_SPAWN_GRANTS {
        return CapOutcome::Trap(Trap::CapFault);
    }

    // §2.2 / #744: validate optional pager export before touching budgets or grants.
    let pager_export = if rec.pager == u32::MAX {
        None
    } else if world.engine().is_pager_export(rec.pager) {
        Some(rec.pager)
    } else {
        return CapOutcome::Trap(Trap::CapFault);
    };

    // 1. Resolve code handle FIRST (#2338: forged code handle traps CapFault even beside a bad payload).
    enum SpawnCode {
        Module(Engine, bool),
        JitUnit(u32, u32),
        LinkedProgram(Arc<LinkedProgram>),
    }
    let (spawn_code, parent_freeze) = {
        let pb = world.powerbox.lock_read();
        let sc = match pb.caps.name(rec.modh) {
            Named::Forged => return CapOutcome::Trap(Trap::CapFault),
            Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
            Named::Live(slot) => match &pb.caps.get(slot).unwrap().kind {
                CapKind::Code(CodeCap::Module {
                    engine,
                    durable_attested,
                    ..
                }) => SpawnCode::Module(engine.clone(), *durable_attested),
                CapKind::Code(CodeCap::JitUnit {
                    table_idx,
                    unit_idx,
                }) => SpawnCode::JitUnit(*table_idx, *unit_idx),
                CapKind::Code(CodeCap::LinkedProgram(prog)) => {
                    SpawnCode::LinkedProgram(Arc::clone(prog))
                }
                _ => return CapOutcome::Trap(Trap::CapFault),
            },
        };
        (sc, pb.holds_freeze_authority())
    };
    let (mut child_engine, durable_attested, linked_prog) = match spawn_code {
        SpawnCode::Module(eng, attested) => (Some(eng), attested, None),
        SpawnCode::JitUnit(table_idx, unit_idx) => {
            let unit_ir = {
                let jit = world.jit.read().unwrap_or_else(|e| e.into_inner());
                jit.tables
                    .get(table_idx as usize)
                    .and_then(|t| t.units.get(unit_idx as usize))
                    .and_then(|u| u.as_ref())
                    .map(|u| u.snapshot_ir())
            };
            let Some(ir) = unit_ir else {
                return CapOutcome::Trap(Trap::CapFault);
            };
            let Ok(module) = decode_ir(&ir) else {
                return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
            };
            let Ok(compiled) = world
                .engine()
                .compile_same_for_runtime(&module, &world.runtime)
            else {
                return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
            };
            (Some(compiled), false, None)
        }
        SpawnCode::LinkedProgram(prog) => {
            let backend_matches = match world.engine() {
                Engine::Bytecode(_) => prog.is_bytecode(),
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                Engine::Cranelift(_) => prog.is_cranelift(),
            };
            if !backend_matches {
                return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
            }
            (None, false, Some(prog))
        }
    };

    // 2. Parse & validate the grant list BEFORE any budget/record refusal (#2864: a forged grant or
    //    unreadable grant list traps on every engine regardless of budget room).
    let parsed_grants = match parse_spawn_grants(world, mem.as_ref(), rec.grants_ptr, rec.grants_n)
    {
        Ok(p) => p,
        Err(out) => return out,
    };

    // 3. Validate args length BEFORE reading a byte (#2338), then read payload (MemoryFault on bad read).
    let args_payload: Vec<u8> = if rec.args.1 > 0 {
        if !temen_ir::spawn_args_fit(rec.args.1) {
            return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Record.errno()]);
        }
        let mut buf = vec![0u8; rec.args.1 as usize];
        if mem.read_bytes(rec.args.0, &mut buf).is_err() {
            return CapOutcome::Trap(Trap::MemoryFault);
        }
        buf
    } else {
        Vec::new()
    };

    // 4. Entry signature & Invariant 14 R1 durable detached-spawn checks (#2864 order: Module before Record).
    let entry_ok = match (&child_engine, &linked_prog) {
        (Some(eng), None) => eng.child_entry_ok(),
        (None, Some(prog)) => prog.child_entry_ok(),
        _ => unreachable!(),
    };
    if !entry_ok {
        return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
    }
    let parent_durable = world.is_durable_run();
    if parent_durable && !durable_attested {
        return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
    }
    if parent_durable && !parent_freeze {
        return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Authority.errno()]);
    }

    let child_decl_log2 = match (&child_engine, &linked_prog) {
        (Some(eng), None) => eng.memory_size_log2(),
        (None, Some(prog)) => prog.memory_size_log2(),
        _ => unreachable!(),
    };

    // 5. Validate window size override (exact declared window: #2864 / Invariant #13) before Budget.
    let size_override = if rec.size_log2 == 0 {
        None
    } else if (12..=32).contains(&rec.size_log2) {
        let req_log2 = rec.size_log2 as u8;
        match child_decl_log2 {
            Some(decl) if req_log2 == decl => Some(req_log2),
            _ => return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Record.errno()]),
        }
    } else {
        return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Record.errno()]);
    };

    // 6. Resolve optional budget handle & optional pre-map SharedRegion.
    let (child_budget_ref, premap_region) = {
        let pb = world.powerbox.lock_read();
        let bref = match pb.caps.name(rec.budget) {
            Named::Live(slot) => match &pb.caps.get(slot).unwrap().kind {
                CapKind::Budget(b) => b.clone(),
                _ => return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Budget.errno()]),
            },
            Named::Spent | Named::Forged => {
                return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Budget.errno()])
            }
        };
        let premap = if rec.region == -1 {
            None
        } else {
            match pb.caps.name(rec.region) {
                Named::Live(slot) => match &pb.caps.get(slot).unwrap().kind {
                    CapKind::SharedRegion { region, writable } => {
                        Some((Arc::clone(region), *writable))
                    }
                    _ => return CapOutcome::Trap(Trap::CapFault),
                },
                Named::Forged | Named::Spent => return CapOutcome::Trap(Trap::CapFault),
            }
        };
        (bref, premap)
    };
    let child_budget = child_budget_ref.id();

    if let Some((ref reg, _)) = premap_region {
        let Some(child_log2) = size_override.or(child_decl_log2) else {
            return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Record.errno()]);
        };
        let Some(child_size) = 1u64.checked_shl(u32::from(child_log2)) else {
            return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Record.errno()]);
        };
        let gran = mem.region_page_size();
        let len = reg.len();
        if len == 0
            || !rec.child_off.is_multiple_of(gran)
            || rec.child_off < temen_ir::module_null_guard()
            || rec
                .child_off
                .checked_add(len)
                .is_none_or(|end| end > child_size)
        {
            return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Record.errno()]);
        }
    }

    // §2.2: if a pager export is bound, ensure the child engine carries demand-page checks
    // (no-op for Engine::Bytecode; compiles/fetches demand_paged Cranelift artifact for JIT).
    if pager_export.is_some() {
        let Some(eng) = child_engine.as_ref() else {
            return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
        };
        let cache = Some(world.runtime.code_cache().as_ref());
        match eng.compile_demand_paged(cache, size_override) {
            Ok(paged_eng) => child_engine = Some(paged_eng),
            Err(e) => {
                world
                    .runtime
                    .record_note(format!("demand-paged compile refused: {e}"));
                return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
            }
        }
    }

    // 7. Enforce D66 parallelism lane ceiling before spawning child (INVARIANTS #3 D66):
    //    refuse if lanes_cap == 0 or the child budget's requested lane is wider than the spawner's.
    let spawner_lanes = world.runtime.budgets.lanes_cap(world.domain.budget);
    let child_req_lanes = world.runtime.budgets.requested_lanes(child_budget);
    if spawner_lanes == 0
        || world.runtime.budgets.lanes_cap(child_budget) == 0
        || (child_req_lanes != u32::MAX
            && spawner_lanes != u32::MAX
            && child_req_lanes > spawner_lanes)
    {
        return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Lanes.errno()]);
    }
    let lane_guard: Option<LaneGuard> = None;

    // 8. Mint starter capabilities (`instantiator`, `addrspace`/`memory`, `budget`) and append
    //    parsed named grants.
    let child_log2 = size_override.or(child_decl_log2);
    let default_res = temen_ir::default_reserved_log2();
    let child_res_log2 = Some(default_res);
    let child_res_bytes = child_log2
        .map(|l| {
            let r = default_res.max(l);
            1u64.checked_shl(u32::from(r)).unwrap_or(u64::MAX)
        })
        .unwrap_or(u64::MAX);
    let mut child_grants: Vec<(String, CapEntry)> =
        Vec::with_capacity(3 + parsed_grants.grants.len());
    child_grants.push((
        "instantiator".into(),
        CapEntry {
            type_id: cap_id::INSTANTIATOR,
            label: Some("instantiator".into()),
            kind: CapKind::Instantiator,
            trust: TrustLabel::for_host_name("instantiator"),
        },
    ));
    child_grants.push((
        "addrspace".into(),
        CapEntry {
            type_id: cap_id::ADDRESS_SPACE,
            label: Some("addrspace".into()),
            kind: CapKind::AddressSpace {
                base: 0,
                size: child_res_bytes,
            },
            trust: TrustLabel::for_host_name("addrspace"),
        },
    ));
    child_grants.push((
        "budget".into(),
        CapEntry {
            type_id: cap_id::BUDGET,
            label: Some("budget".into()),
            kind: CapKind::Budget(child_budget_ref),
            trust: TrustLabel::for_host_name("budget"),
        },
    ));
    let starter_handles = (temen_ir::handles::pack(0, 1), temen_ir::handles::pack(1, 1));
    // Universal B (`#3570`): when a parent grants a host capability carrying a `<slot>.msg`
    // binding without explicitly granting `<slot>.msg`, derive an isolated per-child
    // `SharedRegion` (charged to `child_budget`) and fresh handler bound to the child's
    // `CapPool`. If the parent explicitly grants a *different* `SharedRegion` as `<slot>.msg`,
    // rebind the child's host handler to that region; if it passes its own `<slot>.msg`, keep
    // the passthrough binding verbatim.
    let explicit_msg_regions: HashMap<String, Option<Arc<RuntimeSharedRegion>>> = parsed_grants
        .grants
        .iter()
        .filter(|(g_name, _)| g_name.ends_with(".msg"))
        .map(|(g_name, entry)| {
            let reg = match &entry.kind {
                CapKind::SharedRegion { region, .. } => Some(Arc::clone(region)),
                _ => None,
            };
            (g_name.clone(), reg)
        })
        .collect();
    let mut extra_msg_grants: Vec<(String, CapEntry)> = Vec::new();
    for (g_name, mut entry) in parsed_grants.grants {
        if let CapKind::Host {
            msg: Some(ref mut binding),
            ..
        } = entry.kind
        {
            let msg_name = format!("{g_name}.msg");
            match explicit_msg_regions.get(&msg_name) {
                None => {
                    let Ok(child_region) = RuntimeSharedRegion::try_mint_charged(
                        binding.region.len(),
                        world.runtime.alloc_region_id(),
                        world.runtime.alloc_shared_mem_space(),
                        &world.budgets,
                        child_budget,
                        &world.runtime.host_caps,
                        world.runtime.region_factory(),
                    ) else {
                        return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Room.errno()]);
                    };
                    let child_handler =
                        (binding.make)(Arc::clone(&child_region) as Arc<dyn SharedBacking>);
                    let _ = child_handler.bind_pool(temen_kernel::CapPool::new(
                        Arc::clone(&world.budgets),
                        child_budget,
                    ));
                    *binding = Arc::new(HostMsgBinding {
                        region: Arc::clone(&child_region),
                        make: Arc::clone(&binding.make),
                        handler: child_handler,
                    });
                    extra_msg_grants.push((
                        msg_name.clone(),
                        CapEntry {
                            type_id: cap_id::SHARED_REGION,
                            label: Some(msg_name.clone()),
                            kind: CapKind::SharedRegion {
                                region: child_region,
                                writable: true,
                            },
                            trust: TrustLabel::for_host_name(&msg_name),
                        },
                    ));
                }
                Some(Some(custom_region))
                    if custom_region.region_id() != binding.region.region_id() =>
                {
                    let child_handler =
                        (binding.make)(Arc::clone(custom_region) as Arc<dyn SharedBacking>);
                    let _ = child_handler.bind_pool(temen_kernel::CapPool::new(
                        Arc::clone(&world.budgets),
                        child_budget,
                    ));
                    *binding = Arc::new(HostMsgBinding {
                        region: Arc::clone(custom_region),
                        make: Arc::clone(&binding.make),
                        handler: child_handler,
                    });
                }
                Some(_) => {}
            }
        }
        child_grants.push((g_name, entry));
    }
    child_grants.extend(extra_msg_grants);
    let child_empty_grants = parsed_grants.empty_grants;
    // `#2755`: detached children get their own `exit` authority by default (like `addrspace`),
    // unless the parent explicitly wrapped or denied `"exit"` via a spawn grant or empty grant.
    let has_exit_grant = child_grants.iter().any(|(n, _)| n == "exit")
        || child_empty_grants.iter().any(|n| n == "exit");
    if !has_exit_grant {
        child_grants.push((
            "exit".into(),
            CapEntry {
                type_id: cap_id::EXIT,
                label: Some("exit".into()),
                kind: CapKind::DomainExit,
                trust: TrustLabel::for_host_name("exit"),
            },
        ));
    }
    let child_end_post = parsed_grants.end_post;

    // 9. Construct child DomainWorld sharing this Runtime & BudgetTree.
    let (child_engine, linked_seed, linked_entry, child_digest) = match (child_engine, linked_prog)
    {
        (Some(eng), None) => {
            #[allow(clippy::infallible_destructuring_match)]
            let digest = match &eng {
                Engine::Bytecode(c) => c.module_digest.or_else(|| {
                    c.source_module
                        .as_deref()
                        .map(crate::durable::module_digest)
                }),
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                Engine::Cranelift(_) => eng.source_module().map(crate::durable::module_digest),
            };
            (eng, None, None, digest)
        }
        (None, Some(prog)) => {
            let (entry_lib, entry_func) = prog.entry();
            let child_jit_table_log2 = child_grants
                .iter()
                .filter_map(|(_, entry)| match entry.kind {
                    CapKind::Jit { config, .. } => Some(config.table_log2),
                    _ => None,
                })
                .max()
                .unwrap_or(0);
            let Ok(seed) =
                prog.materialize_domain_seed(entry_lib, entry_func, child_jit_table_log2)
            else {
                return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
            };
            let eng = seed.engine.clone();
            (
                eng,
                Some(seed),
                Some((entry_lib as u32, entry_func)),
                Some(prog.digest()),
            )
        }
        _ => unreachable!(),
    };
    let join_waitable = world.runtime.alloc_waitable();
    let child_aliases = [("memory".to_string(), "addrspace".to_string())];
    let child_world = match DomainWorld::new_in_runtime_full(
        Arc::clone(&world.runtime),
        child_engine,
        child_budget,
        size_override,
        world.fuel_chunk,
        world.quantum,
        child_res_log2,
        child_digest,
        None,
        Arc::clone(world.domain.hooks()),
        Arc::clone(&world.caps),
        child_grants,
        &child_aliases,
        &[],
        &child_empty_grants,
        linked_seed,
    ) {
        Ok(w) => w,
        Err(Trap::MemoryFault | Trap::ThreadFault) => {
            return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Room.errno()])
        }
        Err(Trap::CapFault) => return CapOutcome::Ready(vec![errno::ENOENT]),
        Err(_) => return CapOutcome::Ready(vec![errno::EINVAL]),
    };
    child_world.set_durable_run(Some(parent_durable));
    child_world.set_wasm_freeze_unwind(world.wasm_freeze_unwind());
    let parent_att = world.domain.attestation();
    child_world.domain.set_attestation(Attestation {
        tier: parent_att.tier,
        window_exposed: pager_export.is_some(),
        freeze_exposed: parent_durable && parent_freeze,
    });
    if !args_payload.is_empty() {
        let write_res = child_world
            .guest_mem_arc()
            .ok_or(errno::EINVAL)
            .and_then(|cm| {
                cm.write_bytes(temen_ir::module_args_base(), &args_payload)
                    .map_err(|_| errno::EFAULT)
            });
        if let Err(e) = write_res {
            child_world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
            return CapOutcome::Ready(vec![e]);
        }
    }
    // 6a. §2.2 demand paging: mark the declared window `PageProt::None` and attach pager binding
    //     AFTER seeding args and BEFORE mapping any pre-mapped `SharedRegion`.
    if let Some(export_idx) = pager_export {
        if !child_world.enable_demand_paging() {
            child_world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
            return CapOutcome::Ready(vec![errno::ENOMEM]);
        }
        child_world.attach_pager(PagerBinding::new(Arc::clone(world), export_idx));
    }
    // 6b. Stage & map pre-mapped `SharedRegion` into child window before launch.
    if let Some((reg, cap_writable)) = premap_region {
        let map_writable = cap_writable && !reg.is_write_sealed();
        let map_res = child_world
            .guest_mem_arc()
            .ok_or(errno::EINVAL)
            .and_then(|cm| {
                let backing: Arc<dyn SharedBacking> = Arc::clone(&reg) as Arc<dyn SharedBacking>;
                cm.map_region(rec.child_off, 0, reg.len(), map_writable, backing)
            });
        if let Err(e) = map_res {
            child_world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
            return CapOutcome::Ready(vec![e]);
        }
        let mut cpb = child_world.powerbox.lock_mut();
        let _ = cpb.insert(
            CapEntry {
                type_id: cap_id::SHARED_REGION,
                label: None,
                kind: CapKind::SharedRegion {
                    region: reg,
                    writable: cap_writable,
                },
                trust: TrustLabel::Untrusted,
            },
            None,
        );
    }
    child_world.set_join_waitable(join_waitable);
    if let Some(obs) = world.runtime.observer() {
        obs.register_domain(
            &child_world,
            Some(world.domain.id.0),
            (!args_payload.is_empty()).then_some(args_payload.as_slice()),
        );
    }

    // 7. Register child handle in parent's unified child/thread table (#2043) before launching.
    let child_handle = match world.alloc_child_handle(Arc::clone(&child_world), join_waitable) {
        Ok(h) => {
            world
                .powerbox
                .lock_mut()
                .owned_children
                .push(Arc::clone(&child_world));
            h
        }
        Err(_) => {
            child_world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
            return CapOutcome::Ready(vec![errno::EMFILE]);
        }
    };

    // Attach #1936 end post strictly after all fallible setup succeeded so refused spawns never
    // signal the end post.
    child_world.set_end_post(child_end_post);

    // #1760: if the parent is already freezing, start the newly spawned detached child
    // freezing immediately so it quiesces at its first safepoint instead of racing.
    if world.is_frame_freezing() {
        let _ = child_world.trigger_frame_freeze();
    }

    // `#3012`: refund parent's unspent local `FuelCell` batch into the shared `BudgetTree`
    // before spawning the child's OS thread (matching `thread.spawn`), preventing spurious
    // `OutOfFuel` on `RunMode::Parallel` / Cranelift under tight shared budgets.
    if world.metered {
        world.refund_fuel(fuel);
    }

    // 8. Launch child domain (cooperative queue or OS thread with D66 LaneGuard).
    spawn_child_domain(
        world,
        child_world,
        lane_guard,
        starter_handles,
        linked_entry,
    );
    CapOutcome::Ready(vec![i64::from(child_handle)])
}

/// Hard DoS ceiling on a single `Instantiator.thaw_child` artifact buffer (256 MiB).
const MAX_THAW_ARTIFACT_BYTES: u64 = 256 << 20;

/// Op 7: `freeze_child(child_h, flags, base_digest_ptr, out_region_h, out_off, out_cap) -> bytes_written | -errno` (`#3548`).
fn dispatch_instantiator_freeze_child(world: &Arc<DomainWorld>, args: &[i64]) -> CapOutcome {
    use temen_ir::instantiator_freeze_flags as ff;

    if args.len() < 6 {
        return CapOutcome::Trap(Trap::CapFault);
    }
    if !world.powerbox.lock_read().holds_freeze_authority() {
        return CapOutcome::Ready(vec![errno::EACCES]);
    }

    let child_h = args[0] as i32;
    let flags = args[1] as u64;
    let base_digest_ptr = args[2] as u64;
    let out_region_h = args[3] as i32;
    let out_off_i64 = args[4];
    let out_cap_i64 = args[5];

    if (flags & !ff::VALID_MASK) != 0 || out_off_i64 < 0 || out_cap_i64 < 0 {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    }
    let out_off = out_off_i64 as u64;
    let out_cap = out_cap_i64 as u64;

    let child_world = match world.lookup_child_domain(child_h) {
        Ok(w) => w,
        Err(out) => return out,
    };
    if child_world.domain.terminal_exit().is_some() {
        let mut cf = child_world
            .child_freeze
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cf.in_progress = false;
        cf.quiesced = false;
        cf.pending_artifact = None;
        cf.pending_checkpoint_base = None;
        return CapOutcome::Ready(vec![errno::EBADF]);
    }

    let base_digest = if (flags & ff::DELTA) != 0 {
        let Some(mem) = world.guest_mem_arc() else {
            return CapOutcome::Trap(Trap::MemoryFault);
        };
        let mut digest = [0u8; 32];
        if mem.read_bytes(base_digest_ptr, &mut digest).is_err() {
            return CapOutcome::Trap(Trap::MemoryFault);
        }
        Some(digest)
    } else {
        None
    };

    // Validate output destination BEFORE disturbing the child.
    let out_region = if out_region_h == -1 {
        if world.guest_mem_arc().is_none() {
            return CapOutcome::Trap(Trap::MemoryFault);
        }
        None
    } else {
        let pb = world.powerbox.lock_read();
        match pb.caps.name(out_region_h) {
            Named::Forged => return CapOutcome::Trap(Trap::CapFault),
            Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
            Named::Live(slot) => match &pb.caps.get(slot).unwrap().kind {
                CapKind::SharedRegion { region, writable } => {
                    if !*writable || region.is_write_sealed() {
                        return CapOutcome::Ready(vec![errno::EACCES]);
                    }
                    if out_off
                        .checked_add(out_cap)
                        .is_none_or(|end| end > region.len())
                    {
                        return CapOutcome::Ready(vec![errno::EINVAL]);
                    }
                    Some(Arc::clone(region))
                }
                _ => return CapOutcome::Trap(Trap::CapFault),
            },
        }
    };

    let stop = (flags & ff::STOP) != 0;
    let revoke_ext = (flags & ff::REVOKE_EXTERNAL_REGIONS) != 0;

    let need_park_waitable = {
        let mut cf = child_world
            .child_freeze
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !cf.in_progress {
            if let Some(req_base) = base_digest {
                if !cf
                    .last_checkpoint
                    .as_ref()
                    .is_some_and(|p| p.digest == req_base)
                {
                    return CapOutcome::Ready(vec![errno::ENOENT]);
                }
            }
            cf.freeze_epoch = cf.freeze_epoch.wrapping_add(1);
            cf.in_progress = true;
            cf.quiesced = false;
            cf.live_checkpoint = !stop;
            cf.resume_after_wait = false;
            cf.revoke_external_regions = revoke_ext;
            cf.was_paused = child_world.domain.is_paused();
            cf.pending_artifact = None;
            cf.pending_checkpoint_base = None;
            Some((cf.waitable, true))
        } else if !cf.quiesced {
            Some((cf.waitable, false))
        } else {
            None
        }
    };

    if let Some((waitable, initiated)) = need_park_waitable {
        if initiated && !child_world.trigger_frame_freeze() {
            child_world.complete_parent_child_freeze(false, false);
            return CapOutcome::Ready(vec![errno::EACCES]);
        }
        let key = WaitKey::Object(waitable);
        world.runtime.register_wait_check(
            key,
            WaitCheck::ChildFreezeQuiesced(Arc::clone(&child_world)),
        );
        return CapOutcome::Park {
            key,
            deadline: None,
            interruptible: true,
        };
    }

    // Child is quiesced: capture (or serve cached retry artifact) and write to destination.
    let bytes = match child_world.capture_parent_child_freeze_bytes(flags, base_digest) {
        Ok(b) => b,
        Err(e) => {
            child_world.complete_parent_child_freeze(false, false);
            return CapOutcome::Ready(vec![e]);
        }
    };
    if (bytes.len() as u64) > out_cap {
        if !stop {
            child_world.complete_parent_child_freeze(false, false);
        }
        return CapOutcome::Ready(vec![errno::ENOSPC]);
    }
    if let Some(region) = out_region {
        region.write_from(out_off, &bytes);
    } else {
        let Some(mem) = world.guest_mem_arc() else {
            if !stop {
                child_world.complete_parent_child_freeze(false, false);
            }
            return CapOutcome::Trap(Trap::MemoryFault);
        };
        if mem.write_bytes(out_off, &bytes).is_err() {
            if !stop {
                child_world.complete_parent_child_freeze(false, false);
            }
            return CapOutcome::Trap(Trap::MemoryFault);
        }
    }
    child_world.complete_parent_child_freeze(stop, true);
    CapOutcome::Ready(vec![bytes.len() as i64])
}

/// Op 8: `thaw_child(rec_ptr, artifact_region_h, artifact_off, artifact_len) -> child_h | -errno` (`#3548`).
fn dispatch_instantiator_thaw_child(world: &Arc<DomainWorld>, args: &[i64]) -> CapOutcome {
    if args.len() < 4 {
        return CapOutcome::Trap(Trap::CapFault);
    }
    if !world.powerbox.lock_read().holds_freeze_authority() {
        return CapOutcome::Ready(vec![errno::EACCES]);
    }

    let rec_ptr = args[0] as u64;
    let artifact_region_h = args[1] as i32;
    let artifact_off_i64 = args[2];
    let artifact_len_i64 = args[3];

    if artifact_off_i64 < 0
        || artifact_len_i64 <= 0
        || (artifact_len_i64 as u64) > MAX_THAW_ARTIFACT_BYTES
    {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    }
    let artifact_off = artifact_off_i64 as u64;
    let artifact_len = artifact_len_i64 as usize;

    let Some(mem) = world.guest_mem_arc() else {
        return CapOutcome::Trap(Trap::MemoryFault);
    };
    let mut rec_bytes = [0u8; SPAWN_REC_LEN];
    if mem.read_bytes(rec_ptr, &mut rec_bytes).is_err() {
        return CapOutcome::Trap(Trap::MemoryFault);
    }
    let Some(rec) = SpawnRec::parse(&rec_bytes) else {
        return CapOutcome::Trap(Trap::CapFault);
    };
    if rec.grants_n > MAX_SPAWN_GRANTS {
        return CapOutcome::Trap(Trap::CapFault);
    }
    if rec.pager != u32::MAX || rec.region != -1 || rec.args.1 != 0 {
        return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Record.errno()]);
    }

    // 1. Resolve code handle (Module or LinkedProgram).
    enum ThawCode {
        Module(Engine, bool),
        LinkedProgram(Arc<LinkedProgram>),
    }
    let spawn_code = {
        let pb = world.powerbox.lock_read();
        match pb.caps.name(rec.modh) {
            Named::Forged => return CapOutcome::Trap(Trap::CapFault),
            Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
            Named::Live(slot) => match &pb.caps.get(slot).unwrap().kind {
                CapKind::Code(CodeCap::Module {
                    engine,
                    durable_attested,
                    ..
                }) => ThawCode::Module(engine.clone(), *durable_attested),
                CapKind::Code(CodeCap::LinkedProgram(prog)) => {
                    ThawCode::LinkedProgram(Arc::clone(prog))
                }
                _ => return CapOutcome::Trap(Trap::CapFault),
            },
        }
    };

    // 2. Parse & validate grants before budget/artifact checks.
    let parsed_grants = match parse_spawn_grants(world, mem.as_ref(), rec.grants_ptr, rec.grants_n)
    {
        Ok(p) => p,
        Err(out) => return out,
    };

    // 3. Resolve child budget and D66 lane ceiling.
    let child_budget_ref = {
        let pb = world.powerbox.lock_read();
        match pb.caps.name(rec.budget) {
            Named::Live(slot) => match &pb.caps.get(slot).unwrap().kind {
                CapKind::Budget(b) => b.clone(),
                _ => return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Budget.errno()]),
            },
            Named::Spent | Named::Forged => {
                return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Budget.errno()])
            }
        }
    };
    let child_budget = child_budget_ref.id();
    let spawner_lanes = world.runtime.budgets.lanes_cap(world.domain.budget);
    let child_req_lanes = world.runtime.budgets.requested_lanes(child_budget);
    if spawner_lanes == 0
        || world.runtime.budgets.lanes_cap(child_budget) == 0
        || (child_req_lanes != u32::MAX
            && spawner_lanes != u32::MAX
            && child_req_lanes > spawner_lanes)
    {
        return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Lanes.errno()]);
    }

    // 4. Materialize engine + canonical module digest.
    let (child_engine, child_digest) = match spawn_code {
        ThawCode::Module(eng, durable_attested) => {
            if world.is_durable_run() && !durable_attested {
                return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
            }
            if !eng.child_entry_ok() {
                return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
            }
            let Some(digest) = eng.source_module().map(crate::durable::module_digest) else {
                return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
            };
            (eng, digest)
        }
        ThawCode::LinkedProgram(prog) => {
            let backend_matches = match world.engine() {
                Engine::Bytecode(_) => prog.is_bytecode(),
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                Engine::Cranelift(_) => prog.is_cranelift(),
            };
            if !backend_matches || !prog.child_entry_ok() {
                return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
            }
            let (entry_lib, entry_func) = prog.entry();
            let child_jit_table_log2 = parsed_grants
                .grants
                .iter()
                .filter_map(|(_, entry)| match entry.kind {
                    CapKind::Jit { config, .. } => Some(config.table_log2),
                    _ => None,
                })
                .max()
                .unwrap_or(0);
            let Ok(seed) =
                prog.materialize_domain_seed(entry_lib, entry_func, child_jit_table_log2)
            else {
                return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
            };
            (seed.engine, prog.digest())
        }
    };

    // 5. Read artifact bytes from caller linear memory or SharedRegion.
    let mut artifact_bytes = vec![0u8; artifact_len];
    if artifact_region_h == -1 {
        if mem.read_bytes(artifact_off, &mut artifact_bytes).is_err() {
            return CapOutcome::Trap(Trap::MemoryFault);
        }
    } else {
        let region = {
            let pb = world.powerbox.lock_read();
            match pb.caps.name(artifact_region_h) {
                Named::Forged => return CapOutcome::Trap(Trap::CapFault),
                Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
                Named::Live(slot) => match &pb.caps.get(slot).unwrap().kind {
                    CapKind::SharedRegion { region, .. } => Arc::clone(region),
                    _ => return CapOutcome::Trap(Trap::CapFault),
                },
            }
        };
        if artifact_off
            .checked_add(artifact_len as u64)
            .is_none_or(|end| end > region.len())
        {
            return CapOutcome::Ready(vec![errno::EINVAL]);
        }
        region.read_into(artifact_off, &mut artifact_bytes);
    }

    // 6. Decode and verify artifact digest matches the resolved code handle fail-closed.
    let Ok(art) = temen_snapshot::runtime::decode_runtime_artifact(&artifact_bytes) else {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    };
    if art.module_digest != child_digest {
        return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Module.errno()]);
    }

    // 7. Build starter grants + caller grants and restore child domain cut.
    let child_log2 = child_engine.memory_size_log2();
    let default_res = temen_ir::default_reserved_log2();
    let child_res_bytes = child_log2
        .map(|l| {
            let r = default_res.max(l);
            1u64.checked_shl(u32::from(r)).unwrap_or(u64::MAX)
        })
        .unwrap_or(u64::MAX);
    let mut child_grants: Vec<(String, CapEntry)> =
        Vec::with_capacity(3 + parsed_grants.grants.len());
    child_grants.push((
        "instantiator".into(),
        CapEntry {
            type_id: cap_id::INSTANTIATOR,
            label: Some("instantiator".into()),
            kind: CapKind::Instantiator,
            trust: TrustLabel::for_host_name("instantiator"),
        },
    ));
    child_grants.push((
        "addrspace".into(),
        CapEntry {
            type_id: cap_id::ADDRESS_SPACE,
            label: Some("addrspace".into()),
            kind: CapKind::AddressSpace {
                base: 0,
                size: child_res_bytes,
            },
            trust: TrustLabel::for_host_name("addrspace"),
        },
    ));
    child_grants.push((
        "budget".into(),
        CapEntry {
            type_id: cap_id::BUDGET,
            label: Some("budget".into()),
            kind: CapKind::Budget(child_budget_ref),
            trust: TrustLabel::for_host_name("budget"),
        },
    ));
    let has_exit_grant = parsed_grants.grants.iter().any(|(n, _)| n == "exit")
        || parsed_grants.empty_grants.iter().any(|n| n == "exit");
    child_grants.extend(parsed_grants.grants);
    if !has_exit_grant {
        child_grants.push((
            "exit".into(),
            CapEntry {
                type_id: cap_id::EXIT,
                label: Some("exit".into()),
                kind: CapKind::DomainExit,
                trust: TrustLabel::for_host_name("exit"),
            },
        ));
    }
    let child_end_post = parsed_grants.end_post;

    let restored = match crate::driver::restore_child_from_artifact(
        world,
        child_engine,
        child_digest,
        child_budget,
        child_grants,
        &art,
    ) {
        Ok(r) => r,
        Err(temen_snapshot::runtime::RuntimeSnapshotError::BudgetRefused(_)) => {
            return CapOutcome::Ready(vec![temen_ir::SpawnRefusal::Room.errno()]);
        }
        Err(_) => return CapOutcome::Ready(vec![errno::EINVAL]),
    };

    // 8. Register join waitable, child handle, end post BEFORE launching.
    let child_world = Arc::clone(&restored.world);
    let join_waitable = world.runtime.alloc_waitable();
    child_world.set_join_waitable(join_waitable);
    if let Some(obs) = world.runtime.observer() {
        obs.register_domain(&child_world, Some(world.domain.id.0), None);
    }
    let child_handle = match world.alloc_child_handle(Arc::clone(&child_world), join_waitable) {
        Ok(h) => {
            world
                .powerbox
                .lock_mut()
                .owned_children
                .push(Arc::clone(&child_world));
            h
        }
        Err(_) => {
            child_world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
            return CapOutcome::Ready(vec![errno::EMFILE]);
        }
    };
    child_world.set_end_post(child_end_post);
    if world.is_frame_freezing() {
        let _ = child_world.trigger_frame_freeze();
    }

    if crate::driver::launch_restored_child_cut(world, restored).is_err() {
        child_world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
        return CapOutcome::Ready(vec![errno::EINVAL]);
    }
    CapOutcome::Ready(vec![i64::from(child_handle)])
}

/// Op 9: `pause_child(child_h, paused) -> 0 | -errno` (`#3548`).
fn dispatch_instantiator_pause_child(world: &Arc<DomainWorld>, args: &[i64]) -> CapOutcome {
    if args.len() < 2 {
        return CapOutcome::Trap(Trap::CapFault);
    }
    if !world.powerbox.lock_read().holds_freeze_authority() {
        return CapOutcome::Ready(vec![errno::EACCES]);
    }
    let child_h = args[0] as i32;
    let paused = args[1] != 0;
    let child_world = match world.lookup_child_domain(child_h) {
        Ok(w) => w,
        Err(out) => return out,
    };
    if child_world.domain.terminal_exit().is_some() {
        return CapOutcome::Ready(vec![errno::EBADF]);
    }
    child_world.set_paused_subtree(paused);
    CapOutcome::Ready(vec![0])
}

// ---- Offer Invocation (`PureOffer`, `AnimatedOffer`, `LiveOffer`) ------------------------------

/// RAII release guard for `OfferPolicy::Single`'s `busy` gate.
struct SingleBusyGuard {
    busy: Arc<AtomicBool>,
    armed: bool,
}

impl SingleBusyGuard {
    fn try_enter(busy: &Arc<AtomicBool>) -> Option<SingleBusyGuard> {
        if busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            Some(SingleBusyGuard {
                busy: Arc::clone(busy),
                armed: true,
            })
        } else {
            None
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for SingleBusyGuard {
    fn drop(&mut self) {
        if self.armed {
            self.busy.store(false, Ordering::Release);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn invoke_offer_entry(
    caller_world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    cap_kind: &CapKind,
    mapped_op: u32,
    args: &[i64],
    nresults: u8,
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
) -> SlowDispatchOutcome {
    match cap_kind {
        CapKind::Host {
            type_id,
            inner_handle,
            msg,
            ..
        } => {
            if let Some(binding) = msg {
                let res = binding.handler.call_ex(
                    caller_world.domain.id,
                    ctx,
                    -1,
                    *type_id,
                    mapped_op,
                    args,
                    None,
                );
                SlowDispatchOutcome::Result(finish_host_cap_result(caller_world, res))
            } else {
                let mem_arc = caller_world.guest_mem_arc();
                SlowDispatchOutcome::Result(call_host_cap(
                    caller_world,
                    ctx,
                    *inner_handle,
                    *type_id,
                    mapped_op,
                    args,
                    mem_arc.as_deref(),
                ))
            }
        }
        CapKind::HostObj(handler) => {
            let mem_arc = caller_world.guest_mem_arc();
            let res = handler.call_ex(
                caller_world.domain.id,
                ctx,
                -1,
                cap_id::GUEST_IMPL_BASE,
                mapped_op,
                args,
                mem_arc.as_deref(),
            );
            SlowDispatchOutcome::Result(finish_host_cap_result(caller_world, res))
        }

        CapKind::PureOffer(pure) => {
            let Some(&func_idx) = pure.func_indices.get(mapped_op as usize) else {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                    Trap::CapFault,
                )));
            };
            let op_sig = pure.ops.get(mapped_op as usize).map(|(_, ft)| ft);
            // Pure offer: stateless fresh domain world per call, caller pays fuel.
            let pure_world = match DomainWorld::new_in_runtime(
                Arc::clone(&caller_world.runtime),
                pure.engine.clone(),
                caller_world.domain.budget,
                None,
                caller_world.fuel_chunk,
                caller_world.quantum,
                caller_world.reserved_size_log2,
                Arc::clone(caller_world.domain.hooks()),
                Arc::clone(&caller_world.caps),
                Vec::new(),
            ) {
                Ok(w) => w,
                Err(_) => {
                    return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(
                        vec![errno::ENOMEM],
                    )));
                }
            };
            let mut call_args = args.to_vec();
            if let Some(ft) = op_sig {
                if let Err(err) =
                    translate_cap_slots(caller_world, &pure_world, &ft.params, &mut call_args)
                {
                    pure_world.finish_domain(ContextExit::Returned(Vec::new()));
                    return SlowDispatchOutcome::Result(CapResult::Kernel(translate_cap_err(
                        op_sig, nresults, err,
                    )));
                }
            }
            let out = run_inline_func(
                &pure_world,
                caller_world,
                ctx,
                func_idx,
                &call_args,
                fuel,
                tls,
                carrier_id,
                parallel,
                None,
                kind,
                false,
            );
            let outcome = match out {
                InlineOutcome::Returned(mut vals) => {
                    if let Some(ft) = op_sig {
                        if let Err(err) =
                            translate_cap_slots(&pure_world, caller_world, &ft.results, &mut vals)
                        {
                            pure_world.finish_domain(ContextExit::Returned(Vec::new()));
                            return SlowDispatchOutcome::Result(CapResult::Kernel(
                                translate_cap_err(op_sig, nresults, err),
                            ));
                        }
                    }
                    CapOutcome::Ready(vals)
                }
                InlineOutcome::Trapped(Trap::OutOfFuel) => CapOutcome::Trap(Trap::OutOfFuel),
                InlineOutcome::Trapped(_) => CapOutcome::Ready(vec![errno::EBADF]),
                InlineOutcome::Parked { .. } => CapOutcome::Ready(vec![errno::EAGAIN]),
            };
            pure_world.finish_domain(ContextExit::Returned(Vec::new()));
            SlowDispatchOutcome::Result(CapResult::Kernel(outcome))
        }

        CapKind::LiveOffer(live) => {
            if let Some(obs) = caller_world.runtime.observer() {
                obs.record_offer_call(
                    live.target.domain.id.0,
                    live.export_idx,
                    caller_world.domain.id.0,
                );
            }
            invoke_live_offer(
                caller_world,
                carrier_id,
                ctx,
                kind,
                live,
                mapped_op,
                args,
                nresults,
                fuel,
                tls,
                parallel,
            )
        }

        CapKind::RevokedOffer(ops) => {
            let Some((_, ft)) = ops.get(mapped_op as usize) else {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                    Trap::CapFault,
                )));
            };
            SlowDispatchOutcome::Result(CapResult::Kernel(live_offer_err(
                Some(ft),
                nresults,
                errno::EBADF,
            )))
        }

        _ => SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(Trap::CapFault))),
    }
}

#[allow(clippy::too_many_arguments)]
fn invoke_passive_live_offer(
    caller_world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    live: &Arc<LiveOffer>,
    passive: &PassiveServeState,
    func_idx: u32,
    op_sig: Option<&FuncType>,
    args: &[i64],
    nresults: u8,
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
) -> CapOutcome {
    if live.target.domain.terminal_exit().is_some() {
        return live_offer_err(op_sig, nresults, errno::EBADF);
    }

    // Check if this context is resuming a previously parked passive call (`OfferParked`).
    let resumed_exec = caller_world
        .pending_passive
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&ctx);

    // Two-phase freeze barrier (#3374): if the caller's cut is freezing and this is a fresh
    // passive-offer call, park BEFORE entering the target domain so the caller rewinds cleanly.
    if resumed_exec.is_none()
        && (caller_world.is_frame_freezing()
            || caller_world
                .domain
                .poll_flags()
                .contains(temen_kernel::PollFlags::FREEZE))
    {
        return CapOutcome::Park {
            key: WaitKey::Object(caller_world.serve.inbox_waitable()),
            deadline: None,
            interruptible: true,
        };
    }

    let mut busy_guard = if passive.policy == OfferPolicy::Single {
        match SingleBusyGuard::try_enter(&passive.busy) {
            Some(g) => Some(g),
            None => {
                // Put paused execution back if we were resuming an OfferParked call.
                if let Some(pa) = resumed_exec {
                    caller_world
                        .pending_passive
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(ctx, pa);
                }
                return live_offer_err(op_sig, nresults, errno::EAGAIN);
            }
        }
    } else {
        None
    };

    let single_busy = (passive.policy == OfferPolicy::Single).then_some(Arc::clone(&passive.busy));
    let allow_park_handback = !parallel || kind == ContextKind::GuestFiber;

    let outcome = if let Some(mut pa) = resumed_exec {
        caller_world.runtime.unregister_wait_check(pa.key);
        // Resume the paused Bytecode ExecState from where it parked.
        match pa.park_kind {
            InlineParkKind::Futex => {
                // Deliver WAIT_OK (`0`) as the woken futex status before continuing.
                pa.exec.deliver_i32(temen_kernel::WAIT_OK);
            }
            InlineParkKind::Reexec => {}
            InlineParkKind::PageFault { addr, reply } => {
                if !matches!(reply.take(), Some(temen_kernel::SvcReply::Ok(_))) {
                    live.target.record_fault_addr(addr);
                    live.target
                        .finish_domain(ContextExit::Trapped(Trap::MemoryFault));
                    return live_offer_err(op_sig, nresults, errno::EBADF);
                }
            }
        }
        crate::driver::resume_inline_bytecode(
            &live.target,
            caller_world,
            ctx,
            pa.exec,
            fuel,
            tls,
            carrier_id,
            parallel,
            single_busy.as_ref(),
            kind,
            allow_park_handback,
        )
    } else {
        let mut call_args = args.to_vec();
        if let Some(ft) = op_sig {
            if let Err(err) =
                translate_cap_slots(caller_world, &live.target, &ft.params, &mut call_args)
            {
                return translate_cap_err(op_sig, nresults, err);
            }
        }
        run_inline_func(
            &live.target,
            caller_world,
            ctx,
            func_idx,
            &call_args,
            fuel,
            tls,
            carrier_id,
            parallel,
            single_busy.as_ref(),
            kind,
            allow_park_handback,
        )
    };

    match outcome {
        InlineOutcome::Returned(mut vals) => {
            if let Some(ft) = op_sig {
                if let Err(err) =
                    translate_cap_slots(&live.target, caller_world, &ft.results, &mut vals)
                {
                    return translate_cap_err(op_sig, nresults, err);
                }
            }
            CapOutcome::Ready(vals)
        }
        InlineOutcome::Trapped(Trap::OutOfFuel) => {
            // Caller ran out of its own fuel (caller-pays): do not terminate target; trap caller.
            CapOutcome::Trap(Trap::OutOfFuel)
        }
        InlineOutcome::Trapped(t) => {
            // Passive domain trapped (e.g. MemoryFault / DivByZero): permanently terminate it so
            // all LiveOffer handles targeting it observe `CAP_REVOKED` (`-EBADF`, DESIGN.md §2278
            // / Invariant 5 / #3158 / #3375).
            live.target.finish_domain(ContextExit::Trapped(t));
            live_offer_err(op_sig, nresults, errno::EBADF)
        }
        InlineOutcome::Parked {
            exec,
            key,
            deadline,
            interruptible,
            park_kind,
        } => {
            // Mid-run `OfferParked` handback: release `Single` busy gate while parked so another
            // caller/thread can wake the passive domain's futex without deadlocking!
            if let Some(ref mut g) = busy_guard {
                passive.busy.store(false, Ordering::Release);
                g.disarm();
            }
            caller_world
                .pending_passive
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(
                    ctx,
                    PendingPassiveCall {
                        target: Arc::clone(&live.target),
                        exec: *exec,
                        key,
                        park_kind,
                    },
                );
            CapOutcome::Park {
                key,
                deadline,
                interruptible,
            }
        }
    }
}

enum TranslateCapError {
    Trap(Trap),
    TableFull,
}

fn translate_cap_err(
    op_sig: Option<&FuncType>,
    nresults: u8,
    err: TranslateCapError,
) -> CapOutcome {
    match err {
        TranslateCapError::Trap(t) => CapOutcome::Trap(t),
        TranslateCapError::TableFull => live_offer_err(op_sig, nresults, errno::EMFILE),
    }
}

/// §3.5 / Invariant 8 `cap` boundary translation (`#3269`):
/// - `handle == -1` (`CAP_NONE`, encoded as `-1i64` or zero-extended `u32::MAX`) passes through as
///   `-1` without lookup so optional/error-path `ValType::Cap` slots do not trap.
/// - Every other `ValType::Cap` slot must name a live, re-grantable capability (`can_regrant_kind`,
///   Invariant 3 / Invariant 15) in `src`'s powerbox; forged, spent, or non-regrantable handles
///   fail closed with `Trap::CapFault` before mutating `dst`.
/// - Destination table capacity is checked atomically before inserting any slot so table exhaustion
///   returns `TranslateCapError::TableFull` (`-EMFILE`, Invariant 5) with zero partial grants.
fn translate_cap_slots(
    src: &Arc<DomainWorld>,
    dst: &Arc<DomainWorld>,
    types: &[temen_ir::ValType],
    slots: &mut [i64],
) -> Result<Vec<i32>, TranslateCapError> {
    if src.domain.id == dst.domain.id || !types.contains(&temen_ir::ValType::Cap) {
        return Ok(Vec::new());
    }

    // Pass 1: validate every `ValType::Cap` slot under `src.powerbox` before touching `dst`.
    let mut none_indices: Vec<usize> = Vec::new();
    let mut entries: Vec<(usize, CapEntry)> = Vec::new();
    {
        let src_pb = src.powerbox.lock_read();
        for (slot_idx, (&raw, &ty)) in slots.iter().zip(types.iter()).enumerate() {
            if ty != temen_ir::ValType::Cap {
                continue;
            }
            if raw == -1 || raw == i64::from(u32::MAX) {
                none_indices.push(slot_idx);
                continue;
            }
            let handle = raw as i32;
            match src_pb.caps.name(handle) {
                Named::Live(idx) => {
                    let mut cloned = src_pb.caps.get(idx).unwrap().clone();
                    if !can_regrant_kind(&cloned.kind) {
                        return Err(TranslateCapError::Trap(Trap::CapFault));
                    }
                    cloned.label = None;
                    entries.push((slot_idx, cloned));
                }
                Named::Spent | Named::Forged => {
                    return Err(TranslateCapError::Trap(Trap::CapFault));
                }
            }
        }
    }

    // Pass 2: atomically check destination capacity and insert every translated entry.
    let mut inserted: Vec<i32> = Vec::with_capacity(entries.len());
    if !entries.is_empty() {
        let mut translated: Vec<(usize, i32)> = Vec::with_capacity(entries.len());
        // `#1296`: attenuate every transferred `CapKind::Jit` to `src`'s remaining quota before
        // locking `dst.powerbox` (preserving `powerbox -> jit` lock discipline).
        for (_, entry) in &mut entries {
            attenuate_jit_cap(src, entry);
        }
        let mut jit_patch: Vec<(usize, JitGrantConfig)> = Vec::new();
        {
            let mut dst_pb = dst.powerbox.lock_mut();
            if dst_pb.caps.free_slots() < entries.len() {
                return Err(TranslateCapError::TableFull);
            }
            for (slot_idx, entry) in entries {
                let jit_cfg = if let CapKind::Jit { config, .. } = entry.kind {
                    Some(config)
                } else {
                    None
                };
                let h = dst_pb
                    .insert(entry, None)
                    .map_err(|_| TranslateCapError::TableFull)?;
                if let Some(cfg) = jit_cfg {
                    jit_patch.push((temen_ir::handles::slot_of(h), cfg));
                }
                translated.push((slot_idx, h));
            }
        }
        // Allocate per-domain JIT tables strictly outside `dst.powerbox` lock.
        if !jit_patch.is_empty() {
            let allocs: Vec<(usize, u32)> = jit_patch
                .into_iter()
                .map(|(cap_slot, cfg)| (cap_slot, dst.alloc_jit_table(cfg)))
                .collect();
            let mut dst_pb = dst.powerbox.lock_mut();
            for (cap_slot, tidx) in allocs {
                if let Some(CapEntry {
                    kind: CapKind::Jit { table_idx, .. },
                    ..
                }) = dst_pb.caps.get_mut(cap_slot)
                {
                    *table_idx = tidx;
                }
            }
        }
        for (slot_idx, h) in translated {
            slots[slot_idx] = i64::from(h);
            inserted.push(h);
        }
    }

    for slot_idx in none_indices {
        slots[slot_idx] = -1;
    }
    Ok(inserted)
}

/// Retire capability handles freshly inserted by [`translate_cap_slots`] when a subsequent enqueue
/// fails (`-EAGAIN` / concurrent `-EBADF`), preventing destination powerbox leaks.
fn retire_translated_caps(dst: &Arc<DomainWorld>, handles: &[i32]) {
    if handles.is_empty() {
        return;
    }
    let mut dst_pb = dst.powerbox.lock_mut();
    for &h in handles {
        if let Named::Live(slot) = dst_pb.caps.name(h) {
            dst_pb.caps.retire(slot);
        }
    }
}

/// Format an errno reply for a failed live-offer call (`CAP_REVOKED`, `-EAGAIN`, etc.).
/// Traps `CapFault` when the op's first result is missing or not an integer (`ValType::I32`/`I64`),
/// matching `temen-interp` (`a_failed_call_without_an_integer_first_result_traps`).
/// Secondary `ValType::Cap` result slots are initialized to `-1` (`CAP_NONE`).
fn live_offer_err(op_sig: Option<&FuncType>, nresults: u8, err: i64) -> CapOutcome {
    let first_is_int = op_sig
        .and_then(|ft| ft.results.first().copied())
        .is_some_and(|t| matches!(t, temen_ir::ValType::I32 | temen_ir::ValType::I64));
    if nresults == 0 || !first_is_int {
        return CapOutcome::Trap(Trap::CapFault);
    }
    let mut vals = vec![0i64; usize::from(nresults)];
    vals[0] = err;
    if let Some(ft) = op_sig {
        for (slot, &ty) in vals.iter_mut().zip(ft.results.iter()).skip(1) {
            if ty == temen_ir::ValType::Cap {
                *slot = -1;
            }
        }
    }
    CapOutcome::Ready(vals)
}

#[allow(clippy::too_many_arguments)]
fn invoke_live_offer(
    caller_world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    live: &Arc<LiveOffer>,
    mapped_op: u32,
    args: &[i64],
    nresults: u8,
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
) -> SlowDispatchOutcome {
    let Some(&func_idx) = live.func_indices.get(mapped_op as usize) else {
        return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(Trap::CapFault)));
    };
    let op_sig = live.ops.get(mapped_op as usize).map(|(_, ft)| ft);
    if let Some(ft) = op_sig {
        if args.len() != ft.params.len() || usize::from(nresults) != ft.results.len() {
            return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Trap(
                Trap::CapFault,
            )));
        }
    }

    // Caller-driven passive library domain (`GrantKind::PassiveOffer`, `#3375`): run inline on
    // the caller's Carrier with caller-pays fuel instead of queuing on `ServeQueue`.
    if let Some(passive) = live.target.passive.get() {
        return SlowDispatchOutcome::Result(CapResult::Kernel(invoke_passive_live_offer(
            caller_world,
            carrier_id,
            ctx,
            kind,
            live,
            passive,
            func_idx,
            op_sig,
            args,
            nresults,
            fuel,
            tls,
            parallel,
        )));
    }

    // Held domain target (`RunConfig::held = true`, `#2695`): run the handler directly on the
    // caller's thread through the target's shared `HeldGate`, supporting both child-to-parent
    // calls (waiting for `rested` + `Single` gate) and nested re-entrant self-calls.
    // Exception (`#3164`): a `GuestFiber` resumed inside an activation of `live.target` must NOT
    // run inline under the enclosing activation's `HeldGate::busy` (nor drop it); instead it parks
    // (`FIBER_PARKED`) while a tracked OS thread serializes through `HeldGate` once the enclosing
    // activation releases the gate.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    if live.target.held.is_some() && matches!(live.target.engine(), Engine::Cranelift(_)) {
        let is_self = live.target.domain.id == caller_world.domain.id;
        let existing_held = {
            let pending = caller_world
                .pending_live_calls
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match pending.get(&ctx) {
                Some(PendingLiveCall::AwaitingReply {
                    reply_waitable,
                    reply_slot,
                    ..
                }) => Some((*reply_waitable, Arc::clone(reply_slot))),
                _ => None,
            }
        };
        let defer_for_fiber = existing_held.is_some()
            || (matches!(kind, ContextKind::GuestFiber)
                && crate::cranelift::is_in_held_activation(live.target.domain.id));
        if defer_for_fiber {
            if let Some((reply_waitable, reply_slot)) = existing_held {
                if let Some(reply) = reply_slot.take() {
                    caller_world
                        .pending_live_calls
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .remove(&ctx);
                    caller_world
                        .runtime
                        .unregister_wait_check(WaitKey::Object(reply_waitable));
                    return SlowDispatchOutcome::Result(CapResult::Kernel(match reply {
                        SvcReply::Ok(mut vals) => {
                            if !is_self {
                                if let Some(ft) = op_sig {
                                    if let Err(err) = translate_cap_slots(
                                        &live.target,
                                        caller_world,
                                        &ft.results,
                                        &mut vals,
                                    ) {
                                        return SlowDispatchOutcome::Result(CapResult::Kernel(
                                            translate_cap_err(op_sig, nresults, err),
                                        ));
                                    }
                                }
                            }
                            CapOutcome::Ready(vals)
                        }
                        SvcReply::Err(e) => live_offer_err(op_sig, nresults, e),
                        SvcReply::Trapped(t) => {
                            if is_self {
                                CapOutcome::Trap(t)
                            } else {
                                live_offer_err(op_sig, nresults, errno::EBADF)
                            }
                        }
                        SvcReply::CloneCaller { .. } | SvcReply::WaitTwin { .. } => {
                            live_offer_err(op_sig, nresults, errno::EBADF)
                        }
                    }));
                }
                let key = WaitKey::Object(reply_waitable);
                caller_world
                    .runtime
                    .register_wait_check(key, WaitCheck::ServeReply(reply_slot));
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Park {
                    key,
                    deadline: None,
                    interruptible: true,
                }));
            }

            let mut call_args = args.to_vec();
            let inserted = if !is_self {
                if let Some(ft) = op_sig {
                    match translate_cap_slots(
                        caller_world,
                        &live.target,
                        &ft.params,
                        &mut call_args,
                    ) {
                        Ok(h) => h,
                        Err(err) => {
                            return SlowDispatchOutcome::Result(CapResult::Kernel(
                                translate_cap_err(op_sig, nresults, err),
                            ));
                        }
                    }
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            let Some(os_guard) = live.target.try_begin_os_spawn() else {
                retire_translated_caps(&live.target, &inserted);
                return SlowDispatchOutcome::Result(CapResult::Kernel(if is_self {
                    CapOutcome::Trap(Trap::Killed)
                } else {
                    live_offer_err(op_sig, nresults, errno::EBADF)
                }));
            };
            let reply_w = caller_world.runtime.alloc_waitable();
            let reply_slot = temen_kernel::SvcReplySlot::new();
            caller_world
                .pending_live_calls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(
                    ctx,
                    PendingLiveCall::AwaitingReply {
                        target_world: Arc::clone(&live.target),
                        call_id: temen_kernel::CallId(0),
                        reply_waitable: reply_w,
                        reply_slot: Arc::clone(&reply_slot),
                    },
                );
            let target = Arc::clone(&live.target);
            let caller = Arc::clone(caller_world);
            let slot_for_thread = Arc::clone(&reply_slot);
            let jh = std::thread::spawn(move || {
                let out = crate::cranelift::run_cranelift_held_deferred_from_fiber(
                    &target, &caller, func_idx, &call_args,
                );
                let (reply, reason) = match out {
                    crate::cranelift::HeldGuestOutcome::Returned(vals) => {
                        (SvcReply::Ok(vals), WakeReason::Ready)
                    }
                    crate::cranelift::HeldGuestOutcome::TargetEnded => {
                        if is_self {
                            (SvcReply::Trapped(Trap::Killed), WakeReason::Revoked)
                        } else {
                            (SvcReply::Err(errno::EBADF), WakeReason::Revoked)
                        }
                    }
                    crate::cranelift::HeldGuestOutcome::CallerUnwind => {
                        (SvcReply::Trapped(Trap::Killed), WakeReason::Revoked)
                    }
                };
                slot_for_thread.set(reply);
                caller.waits.notify_all(WaitKey::Object(reply_w), reason);
            });
            os_guard.commit(crate::parallel::CarrierJoinHandle::Os(jh));
            let key = WaitKey::Object(reply_w);
            caller_world
                .runtime
                .register_wait_check(key, WaitCheck::ServeReply(reply_slot));
            return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Park {
                key,
                deadline: None,
                interruptible: true,
            }));
        }

        let mut call_args = args.to_vec();
        if !is_self {
            if let Some(ft) = op_sig {
                if let Err(err) =
                    translate_cap_slots(caller_world, &live.target, &ft.params, &mut call_args)
                {
                    return SlowDispatchOutcome::Result(CapResult::Kernel(translate_cap_err(
                        op_sig, nresults, err,
                    )));
                }
            }
        }
        return SlowDispatchOutcome::Result(CapResult::Kernel(
            match crate::cranelift::run_cranelift_held_from_guest(
                &live.target,
                caller_world,
                func_idx,
                &call_args,
                fuel,
            ) {
                crate::cranelift::HeldGuestOutcome::Returned(mut vals) => {
                    if !is_self {
                        if let Some(ft) = op_sig {
                            if let Err(err) = translate_cap_slots(
                                &live.target,
                                caller_world,
                                &ft.results,
                                &mut vals,
                            ) {
                                return SlowDispatchOutcome::Result(CapResult::Kernel(
                                    translate_cap_err(op_sig, nresults, err),
                                ));
                            }
                        }
                    }
                    CapOutcome::Ready(vals)
                }
                crate::cranelift::HeldGuestOutcome::TargetEnded => {
                    if is_self {
                        CapOutcome::Trap(Trap::Killed)
                    } else {
                        live_offer_err(op_sig, nresults, errno::EBADF)
                    }
                }
                crate::cranelift::HeldGuestOutcome::CallerUnwind => CapOutcome::Trap(Trap::Killed),
            },
        ));
    }

    // Re-entrant self-call via `export.handle` (`inline_self == true`): execute synchronously
    // inline. Explicit `child_offer` / `GRANT_SERVE_LIVE_TAG` offers (`inline_self == false`)
    // route through `live.target.serve.enqueue` so a single-vCPU self-call deadlocks and a
    // handler calling its own domain is served by its serve loop (#2742).
    if live.inline_self && Arc::ptr_eq(&live.target, caller_world) {
        let self_kind = ContextKind::ServeHandler(temen_kernel::CallId(0));
        let handler_ctx = caller_world.domain.register_context(self_kind);
        let outcome = run_inline_func(
            caller_world,
            caller_world,
            handler_ctx,
            func_idx,
            args,
            fuel,
            tls,
            carrier_id,
            parallel,
            None,
            self_kind,
            false,
        );
        if caller_world.is_frame_freezing() {
            return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![0])));
        }
        caller_world.domain.finish_context(handler_ctx);
        return SlowDispatchOutcome::Result(CapResult::Kernel(match outcome {
            InlineOutcome::Returned(vals) => CapOutcome::Ready(vals),
            InlineOutcome::Trapped(t) => CapOutcome::Trap(t),
            InlineOutcome::Parked { .. } => CapOutcome::Ready(vec![errno::EAGAIN]),
        }));
    }

    // Cross-domain live call: check if we already have an in-flight call (Invariant 7 re-exec).
    let existing = {
        let pending = caller_world
            .pending_live_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        pending.get(&ctx).map(|p| match p {
            PendingLiveCall::AwaitingReply {
                target_world,
                call_id,
                reply_waitable,
                reply_slot,
            } => PendingLiveCall::AwaitingReply {
                target_world: Arc::clone(target_world),
                call_id: *call_id,
                reply_waitable: *reply_waitable,
                reply_slot: Arc::clone(reply_slot),
            },
            PendingLiveCall::WaitingTwin {
                server,
                pid,
                join_waitable,
            } => PendingLiveCall::WaitingTwin {
                server: *server,
                pid: *pid,
                join_waitable: *join_waitable,
            },
        })
    };

    if let Some(PendingLiveCall::WaitingTwin {
        server,
        pid,
        join_waitable,
    }) = existing
    {
        return wait_or_reap_serve_twin(caller_world, ctx, server, pid, join_waitable);
    }

    let newly_enqueued = !matches!(existing, Some(PendingLiveCall::AwaitingReply { .. }));
    let (reply_waitable, reply_slot) = match existing {
        Some(PendingLiveCall::AwaitingReply {
            reply_waitable,
            reply_slot,
            ..
        }) => (reply_waitable, reply_slot),
        _ => {
            // Two-phase freeze barrier (#3373): if the caller's cut is freezing, block NEW
            // live-offer dispatches (both external and cut-internal) BEFORE handoff/enqueue so
            // the caller rewinds PC before the call and freezes cleanly (the call executes once
            // after thaw instead of racing into `target.serve.queue`).
            let caller_freezing = caller_world.is_frame_freezing()
                || caller_world
                    .domain
                    .poll_flags()
                    .contains(temen_kernel::PollFlags::FREEZE);
            if caller_freezing {
                return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Park {
                    key: WaitKey::Object(caller_world.serve.inbox_waitable()),
                    deadline: None,
                    interruptible: true,
                }));
            }

            let same_runtime = Arc::ptr_eq(&caller_world.waits, &live.target.waits);
            let has_cap_params = op_sig.is_some_and(|ft| ft.params.contains(&ValType::Cap));
            let allow_handoff = same_runtime && !matches!(kind, ContextKind::GuestFiber);
            let res_tys = op_sig.map(|ft| ft.results.as_slice());

            let finish_handoff = |res: Result<Vec<i64>, Trap>| -> SlowDispatchOutcome {
                SlowDispatchOutcome::Result(match res {
                    Ok(mut vals) => {
                        if let Some(ft) = op_sig {
                            if ft.results.contains(&ValType::Cap) {
                                if let Err(err) = translate_cap_slots(
                                    &live.target,
                                    caller_world,
                                    &ft.results,
                                    &mut vals,
                                ) {
                                    return SlowDispatchOutcome::Result(CapResult::Kernel(
                                        translate_cap_err(op_sig, nresults, err),
                                    ));
                                }
                            }
                        }
                        if vals.len() == 1 {
                            CapResult::ready1(vals[0])
                        } else {
                            CapResult::Kernel(CapOutcome::Ready(vals))
                        }
                    }
                    Err(_) => CapResult::Kernel(live_offer_err(op_sig, nresults, errno::EBADF)),
                })
            };

            // Fast §10.2 direct handoff when no `ValType::Cap` parameters need translation
            // (zero `Vec` clone and skips redundant `is_closed()` lock on the hot path, `#2490` / `#2852`).
            if allow_handoff && !has_cap_params {
                if let Some(res) = try_direct_handoff_with(
                    caller_world,
                    &live.target,
                    func_idx,
                    args,
                    res_tys,
                    carrier_id,
                    parallel,
                    |_, vals| vals,
                ) {
                    return finish_handoff(res);
                }
            }

            if live.target.serve.is_closed() {
                return SlowDispatchOutcome::Result(CapResult::Kernel(live_offer_err(
                    op_sig,
                    nresults,
                    errno::EBADF,
                )));
            }

            // Translate `ValType::Cap` argument handles from caller into callee's table (Invariant 8).
            let mut call_args = args.to_vec();
            let inserted = if has_cap_params {
                let ft = op_sig.expect("has_cap_params implies op_sig");
                match translate_cap_slots(caller_world, &live.target, &ft.params, &mut call_args) {
                    Ok(h) => h,
                    Err(err) => {
                        return SlowDispatchOutcome::Result(CapResult::Kernel(translate_cap_err(
                            op_sig, nresults, err,
                        )));
                    }
                }
            } else {
                Vec::new()
            };

            if allow_handoff && has_cap_params {
                if let Some(res) = try_direct_handoff_with(
                    caller_world,
                    &live.target,
                    func_idx,
                    &call_args,
                    res_tys,
                    carrier_id,
                    parallel,
                    |_, vals| vals,
                ) {
                    return finish_handoff(res);
                }
            }

            let reply_w = caller_world.runtime.alloc_waitable();
            let reply_waits = (!same_runtime).then(|| Arc::clone(&caller_world.waits));
            match live.target.serve.enqueue_from_domain_with_waits(
                &live.target.waits,
                reply_waits,
                caller_world.domain.id,
                live.export_idx,
                mapped_op,
                call_args,
                reply_w,
            ) {
                Ok((cid, slot)) => {
                    caller_world
                        .pending_live_calls
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(
                            ctx,
                            PendingLiveCall::AwaitingReply {
                                target_world: Arc::clone(&live.target),
                                call_id: cid,
                                reply_waitable: reply_w,
                                reply_slot: Arc::clone(&slot),
                            },
                        );
                    (reply_w, slot)
                }
                Err(e) => {
                    retire_translated_caps(&live.target, &inserted);
                    return SlowDispatchOutcome::Result(CapResult::Kernel(live_offer_err(
                        op_sig, nresults, e,
                    )));
                }
            }
        }
    };

    // #2742: a fresh cross-domain live call from a `GuestFiber` always parks the fiber once so a
    // non-blocking `cont.resume` observes `FIBER_PARKED` even when the server OS thread replied
    // immediately after `serve.enqueue`. On re-exec (`!newly_enqueued`) or for non-fiber callers,
    // consume an already-delivered reply directly.
    if !(newly_enqueued && matches!(kind, ContextKind::GuestFiber)) {
        if let Some(reply) = reply_slot.take() {
            caller_world
                .pending_live_calls
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&ctx);
            caller_world
                .runtime
                .unregister_wait_check(WaitKey::Object(reply_waitable));
            return match reply {
                SvcReply::Ok(mut vals) => {
                    // Translate `ValType::Cap` result handles from callee into caller's table (Invariant 8).
                    if let Some(ft) = op_sig {
                        if let Err(err) =
                            translate_cap_slots(&live.target, caller_world, &ft.results, &mut vals)
                        {
                            return SlowDispatchOutcome::Result(CapResult::Kernel(
                                translate_cap_err(op_sig, nresults, err),
                            ));
                        }
                    }
                    SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vals)))
                }
                SvcReply::Err(e) => SlowDispatchOutcome::Result(CapResult::Kernel(live_offer_err(
                    op_sig, nresults, e,
                ))),
                SvcReply::Trapped(_) => SlowDispatchOutcome::Result(CapResult::Kernel(
                    live_offer_err(op_sig, nresults, errno::EBADF),
                )),
                SvcReply::CloneCaller {
                    server,
                    twin_domain,
                    reply_orig,
                    reply_twin,
                } => SlowDispatchOutcome::CloneCaller {
                    server,
                    twin_domain,
                    reply_orig,
                    reply_twin,
                },
                SvcReply::WaitTwin {
                    server,
                    pid,
                    join_waitable,
                } => wait_or_reap_serve_twin(caller_world, ctx, server, pid, join_waitable),
            };
        }
    }

    let key = WaitKey::Object(reply_waitable);
    caller_world
        .runtime
        .register_wait_check(key, WaitCheck::ServeReply(reply_slot));
    SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Park {
        key,
        deadline: None,
        interruptible: true,
    }))
}

fn wait_or_reap_serve_twin(
    caller_world: &Arc<DomainWorld>,
    ctx: ContextId,
    server: DomainId,
    pid: i32,
    join_waitable: WaitableId,
) -> SlowDispatchOutcome {
    let key = WaitKey::Object(join_waitable);
    let Some(srv) = caller_world.runtime.world_of(server) else {
        caller_world
            .pending_live_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&ctx);
        caller_world.runtime.unregister_wait_check(key);
        return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![
            errno::ECHILD,
        ])));
    };
    if let Some(status) = srv.try_reap_serve_twin(pid) {
        caller_world
            .pending_live_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&ctx);
        caller_world.runtime.unregister_wait_check(key);
        return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![status])));
    }
    let twin_world = {
        let twins = srv.serve_twins.lock().unwrap_or_else(|e| e.into_inner());
        match twins.get(&pid) {
            Some(ServeTwin::Live { world, .. }) => Some(Arc::clone(world)),
            _ => None,
        }
    };
    let Some(twin_world) = twin_world else {
        caller_world
            .pending_live_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&ctx);
        caller_world.runtime.unregister_wait_check(key);
        return SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Ready(vec![
            errno::ECHILD,
        ])));
    };
    caller_world
        .pending_live_calls
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(
            ctx,
            PendingLiveCall::WaitingTwin {
                server,
                pid,
                join_waitable,
            },
        );
    caller_world
        .runtime
        .register_wait_check(key, WaitCheck::ChildJoinExit(twin_world));
    SlowDispatchOutcome::Result(CapResult::Kernel(CapOutcome::Park {
        key,
        deadline: None,
        interruptible: true,
    }))
}

// ---- Stage 2c (#3202): Transactional Process Ops (`execve`, `fork`, `pspawn`) ------------------

impl Engine {
    pub(crate) fn func_param_count(&self, func_idx: u32) -> Option<usize> {
        match self {
            Engine::Bytecode(c) => c
                .funcs
                .get(func_idx as usize)
                .map(|f| f.num_params as usize),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => c
                .func_arities
                .get(func_idx as usize)
                .map(|&(p, _)| usize::from(p)),
        }
    }
}

/// Phase-1 validated replacement image ready to commit atomically on `execve` or `pspawn`.
pub(crate) struct PreparedExecImage {
    pub image: DomainImage,
    pub powerbox: Powerbox,
    pub remap_pairs: Vec<(i32, i32)>,
    pub entry_func: u32,
    pub entry_args: Vec<i64>,
}

/// Resolve entry arguments for an exec'd / spawned module (`()` -> `[]`; `(i64)` -> `[host_proc_h]`).
fn resolve_exec_entry_args(
    engine: &Engine,
    powerbox: &Powerbox,
    entry_func: u32,
) -> Result<Vec<i64>, i64> {
    match engine.func_param_count(entry_func) {
        Some(0) => Ok(Vec::new()),
        Some(1) => {
            let h = powerbox
                .caps
                .iter_live()
                .find_map(|(h, e)| {
                    matches!(
                        e.kind,
                        CapKind::Host { type_id, .. } if temen_ir::is_non_builtin_iface(type_id)
                    )
                    .then_some(h)
                })
                .unwrap_or(0);
            Ok(vec![i64::from(h)])
        }
        _ => Err(errno::ENOEXEC),
    }
}

/// Phase 1 of transactional `execve` / `pspawn`: resolve target image, enforce `ModuleLoader`
/// confinement, validate window fit, build fresh carried `Powerbox` + strict import bindings,
/// allocate & seed guest memory (with optional `args_blob`), and charge memory budget.
///
/// Touches **zero** live state of `caller_world` — on `Err(errno)`, the caller is completely
/// unchanged (after invoking `plan.on_rollback` if present).
pub(crate) fn prepare_exec_image(
    caller_world: &Arc<DomainWorld>,
    source: &ExecImageSource,
    args_blob: Option<&[u8]>,
    keep_handles: Option<&[i32]>,
    named_grants: Option<&[(String, i32)]>,
    charge_budget: bool,
) -> Result<PreparedExecImage, i64> {
    let caller_eng = caller_world.engine();
    // 1. Resolve & compile target `Engine`, ensuring its backend flavor matches `caller_eng`
    //    because `exec` replaces the image in-place inside the caller's active runner loop.
    let raw_target = match source {
        ExecImageSource::GrantedHandle(h) => {
            let pb = caller_world.powerbox.lock_read();
            match pb.caps.get_live(*h) {
                Some((_, entry)) => match &entry.kind {
                    CapKind::Code(CodeCap::Module { engine, .. }) => engine.clone(),
                    _ => return Err(errno::ENOENT),
                },
                None => return Err(errno::ENOENT),
            }
        }
        ExecImageSource::EncodedBytes(bytes) => {
            let has_loader = {
                let pb = caller_world.powerbox.lock_read();
                let found = pb
                    .caps
                    .iter_live()
                    .any(|(_, e)| matches!(e.kind, CapKind::ModuleLoader));
                found
            };
            if !has_loader {
                return Err(errno::EACCES);
            }
            let module = decode_ir(bytes).map_err(|_| errno::ENOEXEC)?;
            caller_eng
                .compile_same_for_runtime(&module, &caller_world.runtime)
                .map_err(|_| errno::ENOEXEC)?
        }
        ExecImageSource::Compiled(eng) => eng.clone(),
        ExecImageSource::Module(module) => caller_eng
            .compile_same_for_runtime(module, &caller_world.runtime)
            .map_err(|_| errno::ENOEXEC)?,
    };
    let target_engine =
        if std::mem::discriminant(&caller_eng) == std::mem::discriminant(&raw_target) {
            raw_target
        } else {
            let Some(src) = raw_target.source_module() else {
                return Err(errno::ENOEXEC);
            };
            caller_eng
                .compile_same_for_runtime(src, &caller_world.runtime)
                .map_err(|_| errno::ENOEXEC)?
        };

    // 2. Validate window fit against caller's reservation / current window size (`-E2BIG`).
    let caller_cap_bytes = caller_world
        .guest_mem_arc()
        .map_or(u64::MAX, |m| m.reserved_size().max(m.window_size()));
    if let Some(cmd_log2) = target_engine.memory_size_log2() {
        let cmd_bytes = 1u64.checked_shl(u32::from(cmd_log2)).ok_or(errno::E2BIG)?;
        if cmd_bytes > caller_cap_bytes {
            return Err(errno::E2BIG);
        }
    }

    // 3. Build carried `Powerbox` + strict import binding (`-EINVAL` on unbound required import).
    let (mut new_pb, remap_pairs) = {
        let pb = caller_world.powerbox.lock_read();
        pb.carry_for_exec(keep_handles, target_engine.imports().len())
    };
    if let Some(grants) = named_grants {
        for (name, old_h) in grants {
            let Some(&(_, new_h)) = remap_pairs.iter().find(|&&(o, _)| o == *old_h) else {
                return Err(errno::EINVAL);
            };
            new_pb.names.insert(name.clone(), new_h);
        }
    }
    // Universal B (`#3570`): when `exec_module` / `pspawn` carries a `CapKind::Host { msg: Some(_) }`
    // grant under `name` without an explicit `<name>.msg` entry, automatically carry its companion
    // message region under `<name>.msg` so the new image can resolve `<name>.msg`.
    let missing_msgs: Vec<(String, Arc<RuntimeSharedRegion>)> = new_pb
        .names
        .iter()
        .filter_map(|(name, &h)| {
            let msg_name = format!("{name}.msg");
            if new_pb.names.contains_key(&msg_name) {
                return None;
            }
            match new_pb.caps.get_live(h).map(|(_, e)| &e.kind) {
                Some(CapKind::Host { msg: Some(b), .. }) => Some((msg_name, Arc::clone(&b.region))),
                _ => None,
            }
        })
        .collect();
    for (msg_name, region) in missing_msgs {
        if let Ok(mh) = new_pb.caps.issue(CapEntry {
            type_id: cap_id::SHARED_REGION,
            label: Some(msg_name.clone()),
            kind: CapKind::SharedRegion {
                region,
                writable: true,
            },
            trust: TrustLabel::for_host_name(&msg_name),
        }) {
            new_pb.names.insert(msg_name, mh);
        }
    }
    if new_pb.bind_imports(&target_engine).is_err() {
        return Err(errno::EINVAL);
    }

    if !target_engine.child_entry_ok() {
        return Err(errno::EINVAL);
    }
    let entry_func = target_engine.child_entry_func();
    let entry_args = resolve_exec_entry_args(&target_engine, &new_pb, entry_func)?;

    // 4. Allocate fresh guest memory and write optional `args_blob` at `module_args_base()`.
    let budget = caller_world.domain.budget;
    let mut bytecode_mem = None;
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    let mut kernel_mem = None;
    let mut mem_bytes = 0u64;

    match &target_engine {
        Engine::Bytecode(code) => {
            if let Some(size_log2) = code.memory_size_log2 {
                let bytes = 1u64.checked_shl(u32::from(size_log2)).ok_or(errno::E2BIG)?;
                if charge_budget && !caller_world.budgets.charge_mem(budget, bytes) {
                    return Err(errno::ENOMEM);
                }
                mem_bytes = bytes;
                let res_log2 = caller_world
                    .reserved_size_log2
                    .unwrap_or(size_log2)
                    .max(size_log2);
                let mem_res = match caller_world.runtime.child_window() {
                    Some(make) => match make(size_log2) {
                        Some(region) => BytecodeMem::new_over_region(
                            region,
                            size_log2,
                            res_log2,
                            &code.initial_data,
                        ),
                        None => Err(Trap::MemoryFault),
                    },
                    None => BytecodeMem::new(size_log2, res_log2, &code.initial_data),
                };
                match mem_res {
                    Ok(m) => {
                        if let Some(blob) = args_blob {
                            if m.write_bytes(temen_ir::module_args_base(), blob).is_err() {
                                if charge_budget {
                                    caller_world.budgets.refund_mem(budget, bytes);
                                }
                                return Err(errno::E2BIG);
                            }
                        }
                        bytecode_mem = Some(m);
                    }
                    Err(_) => {
                        if charge_budget {
                            caller_world.budgets.refund_mem(budget, bytes);
                        }
                        return Err(errno::ENOMEM);
                    }
                }
            }
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        Engine::Cranelift(compiled) => {
            if let Some(size_log2) = compiled.memory_size_log2 {
                let bytes = 1u64.checked_shl(u32::from(size_log2)).ok_or(errno::E2BIG)?;
                if charge_budget && !caller_world.budgets.charge_mem(budget, bytes) {
                    return Err(errno::ENOMEM);
                }
                mem_bytes = bytes;
                let res_log2 = caller_world
                    .reserved_size_log2
                    .unwrap_or(size_log2)
                    .max(size_log2);
                let Some(kmem) = temen_jit::kernel_engine::KernelMemory::try_new_growable(
                    size_log2,
                    res_log2,
                    &compiled.initial_data,
                ) else {
                    if charge_budget {
                        caller_world.budgets.refund_mem(budget, bytes);
                    }
                    return Err(errno::ENOMEM);
                };
                if let Some(blob) = args_blob {
                    if kmem
                        .write_bytes(temen_ir::module_args_base(), blob)
                        .is_err()
                    {
                        if charge_budget {
                            caller_world.budgets.refund_mem(budget, bytes);
                        }
                        return Err(errno::E2BIG);
                    }
                }
                kernel_mem = Some(kmem);
            }
        }
    }

    Ok(PreparedExecImage {
        image: DomainImage::new(
            target_engine,
            bytecode_mem,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            kernel_mem,
            mem_bytes,
            None,
            None,
        ),
        powerbox: new_pb,
        remap_pairs,
        entry_func,
        entry_args,
    })
}

/// Execute transactional 2-phase `execve` on `world`. On `Ok((entry_func, entry_args))`, Phase 2
/// has committed (new engine/memory/powerbox installed and `plan.on_commit` invoked); on
/// `Err(errno)`, `plan.on_rollback` ran and `world` is completely untouched.
pub(crate) fn execute_replace_image(
    world: &Arc<DomainWorld>,
    plan: ReplaceImagePlan,
) -> Result<(u32, Vec<i64>), i64> {
    let ReplaceImagePlan {
        source,
        args_blob,
        keep_handles,
        named_grants,
        on_commit,
        on_rollback,
    } = plan;
    // Charge delta carefully: charge new memory during Phase 1, then refund old memory on commit.
    // If the budget is tight enough that old + new wouldn't fit simultaneously, fall back to
    // charging only the positive delta (safe because Phase 1 frees on rollback).
    let old_bytes = world.image().initial_mem_bytes;
    let prepared = match prepare_exec_image(
        world,
        &source,
        args_blob.as_deref(),
        keep_handles.as_deref(),
        named_grants.as_deref(),
        false,
    ) {
        Ok(p) => p,
        Err(e) => {
            if let Some(rb) = on_rollback {
                rb();
            }
            return Err(e);
        }
    };
    let new_bytes = prepared.image.initial_mem_bytes;
    if new_bytes > old_bytes
        && !world
            .budgets
            .charge_mem(world.domain.budget, new_bytes - old_bytes)
    {
        if let Some(rb) = on_rollback {
            rb();
        }
        return Err(errno::ENOMEM);
    }
    // Phase 2 — infallible commit!
    on_commit(&prepared.remap_pairs);
    world.commit_exec_image(
        prepared.image,
        prepared.powerbox,
        old_bytes,
        new_bytes,
        prepared.entry_func,
    );
    Ok((prepared.entry_func, prepared.entry_args))
}

/// Execute `pspawn` uniformly across `Engine::Bytecode` (Cooperative & Parallel) and
/// `Engine::Cranelift`: Phase-1 validates & builds the child image first, mints the child domain
/// via `fork_factory`, commits `image.on_commit`, and launches the child domain.
pub(crate) fn execute_spawn_process(parent: &Arc<DomainWorld>, plan: SpawnProcessPlan) -> i64 {
    let SpawnProcessPlan {
        fork_factory,
        image,
        child_pid,
    } = plan;
    let ReplaceImagePlan {
        source,
        args_blob,
        keep_handles,
        named_grants,
        on_commit,
        on_rollback,
    } = image;

    let budget = parent.domain.budget;
    // 1. Reserve task budget first (if full, no child is minted: `-EAGAIN`).
    if !parent.budgets.charge_tasks(budget, 1) {
        if let Some(rb) = on_rollback {
            rb();
        }
        return errno::EAGAIN;
    }

    // 2. Validate & build child image. Under POSIX `posix_spawn` semantics, once the personality
    //    staged the child process, an engine-level image refusal (corrupt image, missing
    //    `ModuleLoader`, invalid entry signature) yields a spawned child that exits `127`.
    let mut prepared = match prepare_exec_image(
        parent,
        &source,
        args_blob.as_deref(),
        keep_handles.as_deref(),
        named_grants.as_deref(),
        true,
    ) {
        Ok(p) => p,
        Err(_) => {
            parent.budgets.refund_tasks(budget, 1);
            let pid = child_pid.unwrap_or_else(|| parent.runtime.alloc_pid());
            let late_hooks = LateHooks::new();
            let hooks_dyn: Arc<dyn temen_kernel::LifecycleHooks> = late_hooks.clone();
            let child_id = parent.runtime.alloc_domain_id();
            let child_dom = Domain::new(child_id, budget, hooks_dyn);
            let child_ctl =
                temen_kernel::DomainControl::new(Arc::clone(&child_dom), Arc::clone(&parent.waits));
            let Some(twin) = fork_factory(pid, child_id, child_ctl, Arc::clone(&parent.waits))
            else {
                if let Some(rb) = on_rollback {
                    rb();
                }
                return errno::EAGAIN;
            };
            twin.hooks
                .on_domain_exit(child_id, &ContextExit::Exited(127));
            return i64::from(pid);
        }
    };
    let mem_bytes = prepared.image.initial_mem_bytes;
    if fork_isolate_msg_regions(parent, &mut prepared.powerbox, budget).is_err() {
        parent.budgets.refund_tasks(budget, 1);
        parent.budgets.refund_mem(budget, mem_bytes);
        if let Some(rb) = on_rollback {
            rb();
        }
        return errno::ENOMEM;
    }
    let needs_lane = match parent.runtime.mode {
        RunMode::Cooperative => false,
        RunMode::Parallel => true,
    };
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    let needs_lane = needs_lane || matches!(prepared.image.engine, Engine::Cranelift(_));
    let lane_guard = if needs_lane {
        match LaneGuard::acquire(&parent.budgets, budget) {
            Some(g) => Some(g),
            None => {
                parent.budgets.refund_tasks(budget, 1);
                parent.budgets.refund_mem(budget, mem_bytes);
                if let Some(rb) = on_rollback {
                    rb();
                }
                return errno::EAGAIN;
            }
        }
    } else {
        None
    };

    // 3. Mint child `Domain` with `LateHooks`, call `fork_factory`, install twin hooks/caps.
    let pid = child_pid.unwrap_or_else(|| parent.runtime.alloc_pid());
    let late_hooks = LateHooks::new();
    let hooks_dyn: Arc<dyn temen_kernel::LifecycleHooks> = late_hooks.clone();
    let child_id = parent.runtime.alloc_domain_id();
    let child_dom = Domain::new(child_id, budget, hooks_dyn);
    child_dom.set_attestation(parent.domain.attestation());
    parent.runtime.register_domain(&child_dom);
    let child_ctl =
        temen_kernel::DomainControl::new(Arc::clone(&child_dom), Arc::clone(&parent.waits));

    let Some(twin) = fork_factory(pid, child_id, child_ctl.clone(), Arc::clone(&parent.waits))
    else {
        parent.runtime.unregister_domain(child_id);
        drop(lane_guard);
        parent.budgets.refund_tasks(budget, 1);
        parent.budgets.refund_mem(budget, mem_bytes);
        if let Some(rb) = on_rollback {
            rb();
        }
        return errno::EAGAIN;
    };
    late_hooks.set(twin.hooks);

    // 4. Commit staged spawn state on the twin, build `DomainWorld`, and launch!
    on_commit(&prepared.remap_pairs);
    let child_world = DomainWorld::from_prepared(
        Arc::clone(&parent.runtime),
        child_dom,
        child_ctl,
        prepared.image,
        prepared.powerbox,
        parent.fuel_chunk,
        parent.quantum,
        parent.reserved_size_log2,
        twin.caps,
        None,
    );
    // Launch child running `prepared.entry_func(prepared.entry_args)`.
    crate::driver::spawn_process_domain(
        parent,
        child_world,
        prepared.entry_func,
        prepared.entry_args,
        lane_guard,
    );
    i64::from(pid)
}

/// Encode a twin's [`ContextExit`] into the `self.reap` status word (FORK.md §8.6 / `#1057`).
pub(crate) fn reap_exit_status(exit: &ContextExit) -> i64 {
    match exit {
        ContextExit::Returned(vals) => vals.first().copied().unwrap_or(0),
        ContextExit::Exited(code) | ContextExit::Trapped(Trap::Exit(code)) => {
            i64::from(*code) & 0xff
        }
        ContextExit::Trapped(_) => 128,
    }
}

/// Shared bytecode domain-clone helper backing both POSIX `fork` and `self.clone_caller`
/// (Invariant 15): charges budgets/lanes, clones memory + powerbox + JIT + `ExecState` with
/// `reply_twin` delivered to the twin, and constructs the ready-to-launch child [`DomainWorld`].
fn clone_bytecode_domain_inner(
    parent: &Arc<DomainWorld>,
    parent_exec: &ExecState,
    child_id: DomainId,
    pid: i32,
    reply_twin: i64,
    fork_factory: crate::TwinFactory,
) -> Result<(Arc<DomainWorld>, ExecState, Option<LaneGuard>), i64> {
    let parent_img = parent.image();
    #[allow(clippy::infallible_destructuring_match)]
    let code = match &parent_img.engine {
        Engine::Bytecode(c) => c,
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        Engine::Cranelift(_) => return Err(temen_ir::errno::ENOSYS),
    };
    let budget = parent.domain.budget;
    let mem_bytes = parent_img.initial_mem_bytes;

    // 1. Charge tasks, memory, and (in Parallel mode) D66 lane before calling `fork_factory`.
    if !parent.budgets.charge_tasks(budget, 1) {
        return Err(errno::EAGAIN);
    }
    if mem_bytes > 0 && !parent.budgets.charge_mem(budget, mem_bytes) {
        parent.budgets.refund_tasks(budget, 1);
        return Err(errno::EAGAIN);
    }
    let needs_lane = match parent.runtime.mode {
        RunMode::Cooperative => false,
        RunMode::Parallel => true,
    };
    let lane_guard = if needs_lane {
        match LaneGuard::acquire(&parent.budgets, budget) {
            Some(g) => Some(g),
            None => {
                parent.budgets.refund_mem(budget, mem_bytes);
                parent.budgets.refund_tasks(budget, 1);
                return Err(errno::EAGAIN);
            }
        }
    } else {
        None
    };

    // 2. Clone memory snapshot, powerbox, and execution state (`reply_twin` delivered to twin).
    let mut child_pb = parent.powerbox.lock_read().clone_for_fork();
    let msg_remaps = match fork_isolate_msg_regions(parent, &mut child_pb, budget) {
        Ok(r) => r,
        Err(e) => {
            drop(lane_guard);
            parent.budgets.refund_mem(budget, mem_bytes);
            parent.budgets.refund_tasks(budget, 1);
            return Err(e);
        }
    };
    let child_bmem = match parent_img.bytecode_mem.as_ref() {
        Some(m) => match parent.runtime.child_window() {
            Some(make) => {
                let sz_log2 = m
                    .mapped()
                    .max(m.page_size())
                    .next_power_of_two()
                    .trailing_zeros() as u8;
                let Some(region) = make(sz_log2) else {
                    drop(lane_guard);
                    parent.budgets.refund_mem(budget, mem_bytes);
                    parent.budgets.refund_tasks(budget, 1);
                    return Err(errno::ENOMEM);
                };
                let cloned = m.clone_snapshot_into(region);
                cloned.remap_aliased_regions(&msg_remaps);
                Some(cloned)
            }
            None => {
                let cloned = m.clone_snapshot();
                cloned.remap_aliased_regions(&msg_remaps);
                Some(cloned)
            }
        },
        None => None,
    };
    let mut child_exec = parent_exec.clone();
    child_exec.deliver_results(&[reply_twin]);

    // 3. Mint child `Domain` with `LateHooks` and invoke `fork_factory`.
    let late_hooks = LateHooks::new();
    let hooks_dyn: Arc<dyn temen_kernel::LifecycleHooks> = late_hooks.clone();
    let child_dom = Domain::new(child_id, budget, hooks_dyn);
    child_dom.set_attestation(parent.domain.attestation());
    parent.runtime.register_domain(&child_dom);
    let child_ctl =
        temen_kernel::DomainControl::new(Arc::clone(&child_dom), Arc::clone(&parent.waits));

    let Some(twin) = fork_factory(pid, child_id, child_ctl.clone(), Arc::clone(&parent.waits))
    else {
        parent.runtime.unregister_domain(child_id);
        drop(lane_guard);
        parent.budgets.refund_mem(budget, mem_bytes);
        parent.budgets.refund_tasks(budget, 1);
        return Err(errno::EAGAIN);
    };
    late_hooks.set(twin.hooks);

    let child_image = DomainImage::new(
        Engine::Bytecode(Arc::clone(code)),
        child_bmem,
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        None,
        mem_bytes,
        None,
        None,
    );
    let child_world = DomainWorld::from_prepared(
        Arc::clone(&parent.runtime),
        child_dom,
        child_ctl,
        child_image,
        child_pb,
        parent.fuel_chunk,
        parent.quantum,
        parent.reserved_size_log2,
        twin.caps,
        None,
    );
    {
        let child_eng = child_world.engine();
        let cloned_jit = parent
            .jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone_for_fork(&child_eng);
        child_world.replace_jit_state(cloned_jit);
    }
    // Keep `abandon` unused on success path (only invoked if pre-launch failed).
    let _ = twin.abandon;
    Ok((child_world, child_exec, lane_guard))
}

type RegionRemaps = Vec<(u64, Arc<dyn SharedBacking>)>;

/// Isolate Universal B `<slot>.msg` regions for a forked twin (`#2970`):
/// for every live `CapKind::Host { msg: Some(b), .. }` in `child_pb`, mint a fresh
/// `RuntimeSharedRegion` charged to `budget`, copy the parent's current bytes into it so any
/// pre-fork staged contents survive, build a fresh handler via `(b.make)(twin_region)` bound to
/// `budget`'s `CapPool`, rebind all matching `CapKind::Host` and `CapKind::SharedRegion` entries
/// in `child_pb` in place (preserving handle slots/generations), and return
/// `(old_region_id, new_backing)` pairs so the caller can re-alias already-mapped pages.
fn fork_isolate_msg_regions(
    parent: &Arc<DomainWorld>,
    child_pb: &mut Powerbox,
    budget: BudgetId,
) -> Result<RegionRemaps, i64> {
    let sources: Vec<Arc<HostMsgBinding>> = child_pb
        .caps
        .iter_live()
        .filter_map(|(_, e)| match &e.kind {
            CapKind::Host { msg: Some(b), .. } => Some(Arc::clone(b)),
            _ => None,
        })
        .collect();
    if sources.is_empty() {
        return Ok(Vec::new());
    }
    let mut remaps: HashMap<u64, Arc<HostMsgBinding>> = HashMap::new();
    let mut buf = [0u8; 16 * 1024];
    for b in sources {
        let old_id = b.region.region_id();
        if remaps.contains_key(&old_id) {
            continue;
        }
        let len = b.region.len();
        let twin_region = RuntimeSharedRegion::try_mint_charged(
            len,
            parent.runtime.alloc_region_id(),
            parent.runtime.alloc_shared_mem_space(),
            &parent.budgets,
            budget,
            &parent.runtime.host_caps,
            parent.runtime.region_factory(),
        )?;
        let mut off = 0u64;
        while off < len {
            let step = ((len - off) as usize).min(buf.len());
            b.region.read_into(off, &mut buf[..step]);
            twin_region.write_from(off, &buf[..step]);
            off += step as u64;
        }
        let twin_handler = (b.make)(Arc::clone(&twin_region) as Arc<dyn SharedBacking>);
        let _ = twin_handler.bind_pool(temen_kernel::CapPool::new(
            Arc::clone(&parent.budgets),
            budget,
        ));
        remaps.insert(
            old_id,
            Arc::new(HostMsgBinding {
                region: twin_region,
                make: Arc::clone(&b.make),
                handler: twin_handler,
            }),
        );
    }
    child_pb.remap_host_msg_bindings(&remaps);
    Ok(remaps
        .into_iter()
        .map(|(old_id, b)| (old_id, Arc::clone(&b.region) as Arc<dyn SharedBacking>))
        .collect())
}

/// Execute `fork` on `Engine::Bytecode` (Cooperative & Parallel): clones memory, powerbox, and
/// `ExecState`, invokes `fork_factory` with `abandon` rollback, launches the twin returning `0`,
/// and returns `child_pid` to the parent.
pub(crate) fn execute_fork_bytecode(
    parent: &Arc<DomainWorld>,
    parent_exec: &ExecState,
    parent_tls: i64,
    plan: CloneDomainPlan,
) -> i64 {
    let CloneDomainPlan {
        fork_factory,
        child_pid,
    } = plan;
    let pid = child_pid.unwrap_or_else(|| parent.runtime.alloc_pid());
    let child_id = parent.runtime.alloc_domain_id();
    match clone_bytecode_domain_inner(parent, parent_exec, child_id, pid, 0, fork_factory) {
        Ok((child_world, child_exec, lane_guard)) => {
            parent.record_fork_twin(pid, Arc::clone(&child_world));
            crate::driver::spawn_forked_bytecode_domain(
                parent,
                child_world,
                child_exec,
                parent_tls,
                lane_guard,
            );
            i64::from(pid)
        }
        Err(e) => e,
    }
}

/// Execute FORK.md §9.2 `self.clone_caller` on `Engine::Bytecode`: clones `caller` into
/// pre-allocated `twin_domain`, registers the twin under `server` for `self.reap`, launches
/// the twin with `reply_twin`, and returns `reply_orig` (or `twin_domain.0` in pid mode).
pub(crate) fn execute_clone_caller_bytecode(
    caller: &Arc<DomainWorld>,
    caller_exec: &ExecState,
    caller_tls: i64,
    server: DomainId,
    twin_domain: DomainId,
    reply_orig: Option<i64>,
    reply_twin: i64,
) -> i64 {
    let pid = twin_domain.0 as i32;
    let hooks = Arc::clone(caller.domain.hooks());
    let caps = Arc::clone(&caller.caps);
    let factory: crate::TwinFactory = Box::new(move |_pid, _did, _ctl, _waits| {
        Some(crate::ForkedTwin {
            hooks,
            caps,
            abandon: None,
        })
    });
    match clone_bytecode_domain_inner(caller, caller_exec, twin_domain, pid, reply_twin, factory) {
        Ok((twin_world, twin_exec, lane_guard)) => {
            let join_waitable = caller.runtime.alloc_waitable();
            twin_world.set_join_waitable(join_waitable);
            if let Some(srv) = caller.runtime.world_of(server) {
                srv.register_serve_twin(pid, Arc::clone(&twin_world), join_waitable);
            }
            crate::driver::spawn_forked_bytecode_domain(
                caller, twin_world, twin_exec, caller_tls, lane_guard,
            );
            reply_orig.unwrap_or(i64::from(pid))
        }
        Err(e) => {
            if let Some(srv) = caller.runtime.world_of(server) {
                srv.abandon_serve_twin(pid);
            }
            reply_orig.unwrap_or(e)
        }
    }
}

/// Shared Cranelift domain-cloning helper for un-instrumented `FrameSnap` `fork()` and
/// `self.clone_caller` (`#2855`, `#3319`). Clones `KernelMemory` (`PageImage` + shared-region
/// aliases), powerbox, and §22 JIT state onto a fresh child `DomainWorld` with budgets/lane
/// charged up front.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
fn clone_cranelift_domain_frames_inner(
    parent: &Arc<DomainWorld>,
    child_id: DomainId,
    pid: i32,
    fork_factory: crate::TwinFactory,
) -> Result<(Arc<DomainWorld>, LaneGuard), i64> {
    use temen_kernel::GuestMem;

    let parent_img = parent.image();
    let compiled = match &parent_img.engine {
        Engine::Cranelift(c) => Arc::clone(c),
        Engine::Bytecode(_) => return Err(errno::ENOSYS),
    };
    let Some(ref parent_kmem) = parent_img.kernel_mem else {
        return Err(errno::ENOSYS);
    };
    let budget = parent.domain.budget;
    let mem_bytes = parent_kmem.window_size();

    if !parent.budgets.charge_tasks(budget, 1) {
        return Err(errno::EAGAIN);
    }
    if mem_bytes > 0 && !parent.budgets.charge_mem(budget, mem_bytes) {
        parent.budgets.refund_tasks(budget, 1);
        return Err(errno::ENOMEM);
    }
    let Some(lane_guard) = LaneGuard::acquire(&parent.budgets, budget) else {
        parent.budgets.refund_mem(budget, mem_bytes);
        parent.budgets.refund_tasks(budget, 1);
        return Err(errno::EAGAIN);
    };

    let mut child_pb = parent.powerbox.lock_read().clone_for_fork();
    let msg_remaps = match fork_isolate_msg_regions(parent, &mut child_pb, budget) {
        Ok(r) => r,
        Err(e) => {
            drop(lane_guard);
            parent.budgets.refund_mem(budget, mem_bytes);
            parent.budgets.refund_tasks(budget, 1);
            return Err(e);
        }
    };

    let (mapped, pages) = crate::durable::snapshot_guest_mem(parent_kmem.as_ref(), &[]);
    let res_log2 = parent_kmem.reserved_size().trailing_zeros() as u8;
    let init_log2 = compiled
        .memory_size_log2
        .unwrap_or_else(|| mapped.max(4096).next_power_of_two().trailing_zeros() as u8)
        .min(res_log2);
    let Some(child_kmem) =
        temen_jit::kernel_engine::KernelMemory::try_new_growable(init_log2, res_log2, &[])
    else {
        drop(lane_guard);
        parent.budgets.refund_mem(budget, mem_bytes);
        parent.budgets.refund_tasks(budget, 1);
        return Err(errno::ENOMEM);
    };
    if crate::durable::restore_guest_mem(child_kmem.as_ref(), mapped, &pages, &[]).is_err()
        || parent_kmem
            .clone_aliases_into_with(&child_kmem, &msg_remaps)
            .is_err()
    {
        drop(lane_guard);
        parent.budgets.refund_mem(budget, mem_bytes);
        parent.budgets.refund_tasks(budget, 1);
        return Err(errno::ENOMEM);
    }
    let cached_bc = parent_img.thaw_bytecode.get().cloned();
    drop(parent_img);

    let late_hooks = LateHooks::new();
    let hooks_dyn: Arc<dyn temen_kernel::LifecycleHooks> = late_hooks.clone();
    let child_dom = Domain::new(child_id, budget, hooks_dyn);
    child_dom.set_attestation(parent.domain.attestation());
    parent.runtime.register_domain(&child_dom);
    let child_ctl =
        temen_kernel::DomainControl::new(Arc::clone(&child_dom), Arc::clone(&parent.waits));

    let Some(twin) = fork_factory(pid, child_id, child_ctl.clone(), Arc::clone(&parent.waits))
    else {
        parent.runtime.unregister_domain(child_id);
        drop(lane_guard);
        parent.budgets.refund_mem(budget, mem_bytes);
        parent.budgets.refund_tasks(budget, 1);
        return Err(errno::EAGAIN);
    };
    late_hooks.set(twin.hooks);

    let child_image = DomainImage::new(
        Engine::Cranelift(compiled),
        None,
        Some(child_kmem),
        mem_bytes,
        None,
        None,
    );
    if let Some(bc) = cached_bc {
        let _ = child_image.thaw_bytecode.set(bc);
    }
    let child_world = DomainWorld::from_prepared(
        Arc::clone(&parent.runtime),
        child_dom,
        child_ctl,
        child_image,
        child_pb,
        parent.fuel_chunk,
        parent.quantum,
        parent.reserved_size_log2,
        twin.caps,
        None,
    );
    {
        let child_eng = child_world.engine();
        let cloned_jit = parent
            .jit
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone_for_fork(&child_eng);
        child_world.replace_jit_state(cloned_jit);
    }
    let _ = twin.abandon;
    Ok((child_world, lane_guard))
}

/// Execute canonical un-instrumented `fork()` on `Engine::Cranelift` via `FrameSnap` (`#3319`).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) fn execute_fork_cranelift_frames(
    parent: &Arc<DomainWorld>,
    child_exec: ExecState,
    parent_tls: i64,
    plan: CloneDomainPlan,
) -> i64 {
    let CloneDomainPlan {
        fork_factory,
        child_pid,
    } = plan;
    let pid = child_pid.unwrap_or_else(|| parent.runtime.alloc_pid());
    let child_id = parent.runtime.alloc_domain_id();
    let (child_world, lane_guard) =
        match clone_cranelift_domain_frames_inner(parent, child_id, pid, fork_factory) {
            Ok(pair) => pair,
            Err(e) => return e,
        };
    parent.record_fork_twin(pid, Arc::clone(&child_world));
    let carrier_guard = parent.enter_spawned_carrier();
    let jh = std::thread::spawn(move || {
        let _carrier = carrier_guard;
        let mut unwind_guard = crate::driver::DomainUnwindGuard::new(Arc::clone(&child_world));
        let _ = crate::cranelift::run_cranelift_resumed_entry(
            &child_world,
            child_exec,
            parent_tls,
            Some(lane_guard),
        );
        unwind_guard.disarm();
    });
    parent
        .runtime
        .push_process_thread(crate::parallel::CarrierJoinHandle::Os(jh));
    i64::from(pid)
}

/// Execute server-initiated `self.clone_caller` on `Engine::Cranelift` via `FrameSnap`
/// (`#2855`, `#3319`).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) fn execute_clone_caller_cranelift(
    caller: &Arc<DomainWorld>,
    twin_exec: ExecState,
    caller_tls: i64,
    server: DomainId,
    twin_domain: DomainId,
    reply_orig: Option<i64>,
) -> i64 {
    let pid = twin_domain.0 as i32;
    let hooks = Arc::clone(caller.domain.hooks());
    let caps = Arc::clone(&caller.caps);
    let factory: crate::TwinFactory = Box::new(move |_pid, _did, _ctl, _waits| {
        Some(crate::ForkedTwin {
            hooks,
            caps,
            abandon: None,
        })
    });
    match clone_cranelift_domain_frames_inner(caller, twin_domain, pid, factory) {
        Ok((twin_world, lane_guard)) => {
            let join_waitable = caller.runtime.alloc_waitable();
            twin_world.set_join_waitable(join_waitable);
            if let Some(srv) = caller.runtime.world_of(server) {
                srv.register_serve_twin(pid, Arc::clone(&twin_world), join_waitable);
            }
            let carrier_guard = caller.enter_spawned_carrier();
            let jh = std::thread::spawn(move || {
                let _carrier = carrier_guard;
                let mut unwind_guard =
                    crate::driver::DomainUnwindGuard::new(Arc::clone(&twin_world));
                let _ = crate::cranelift::run_cranelift_resumed_entry(
                    &twin_world,
                    twin_exec,
                    caller_tls,
                    Some(lane_guard),
                );
                unwind_guard.disarm();
            });
            caller
                .runtime
                .push_process_thread(crate::parallel::CarrierJoinHandle::Os(jh));
            reply_orig.unwrap_or(i64::from(pid))
        }
        Err(e) => {
            if let Some(srv) = caller.runtime.world_of(server) {
                srv.abandon_serve_twin(pid);
            }
            reply_orig.unwrap_or(e)
        }
    }
}
