//! Canonical engine-neutral snapshot codec for `temen-runtime` (`FORMAT_VERSION = 63`, `#3374`).
//!
//! Pure `#![forbid(unsafe_code)]`, wasm32-clean, zero `temen-interp` dependency.
//! Uses the unified `WIRE.md` `KIND_SNAPSHOT` container with `FORMAT_VERSION` and ascending
//! canonical TLV sections:
//! - `0`: Header (module digest, window geometry, root TLS, informational attestation)
//! - `1`: Sparse `PageMap` (`ReadWrite` with zero-page elision, `ReadOnly`, `Unmapped`, `Backed` — `#2628`)
//! - `2`: Active contexts (threads, fibers with exact `(slot, gen)`, `ServeHandler`s — `#2533`, `#3374`)
//! - `3`: 3-dim + fuel/lanes `BudgetTree` (`#2533`, untrusted ceilings validated on thaw per Invariant 3 `#3100`)
//! - `4`: Cut-internal `SharedRegion`s (`#2533`)
//! - `5`: Cut-internal `Pipe`s with buffered bytes & closure flags (`#2533`)
//! - `6`: Recursive §14 detached children (`#2533`, capped at `MAX_DETACHED_DEPTH = 64`)
//! - `7`: Live fork twins (`#2533`)
//! - `8`: Durable capability handles (`#3191`, `#3373`)
//! - `9`: §22 Guest-JIT tables, compiled unit IR, and installed dispatch slots (`#3191`)
//! - `10`: Named host-capability state blobs
//! - `11`: Canonical host-captured IR execution frames (`TAG_FRAMES`, `#3318`)
//! - `12`: Optional incremental delta parent reference (`TAG_DELTA_BASE`, `#3314`)
//! - `13`: Cut-internal exclusive passive `DomainWorld`s (`TAG_PASSIVE_DOMAINS`, `#3373`, `#3375`)
//! - `14`: Cut-internal `self.svc_notify` doorbell (`TAG_SVC_NOTIFY`, `#3374`)
//! - `15`: Unread queued cut-internal `LiveOffer` RPCs (`TAG_PENDING_SVC_REQS`, `#3374`)
//! - `16`: Caller-side in-flight cut-internal `LiveOffer` links (`TAG_PENDING_CALLS`, `#3374`)
//! - `17`: Caller-side parked cut-internal passive-offer frames (`TAG_PENDING_PASSIVE`, `#3374`, `#3375`)
//! - `18`: Uncommitted `PROT_NONE` virtual-address reservations (`TAG_VA_RESERVATIONS`, `#3444`)

use crate::{FORMAT_VERSION, PAGE};
use temen_encode::wire;

/// Wire header flag bit distinguishing the Stage 2d `temen-runtime` TLV layout from the legacy
/// `temen-interp` layout during the Stage 2 transition (deleted in Stage 3 `#3191`).
const RUNTIME_HEADER_FLAGS: u32 = 0x0001;

/// Maximum recursive detached-child / twin nesting depth (DoS guard).
pub const MAX_DETACHED_DEPTH: usize = 64;

/// Maximum fiber slot index accepted in an untrusted snapshot (DoS guard against OOM table resize).
pub const MAX_FIBER_SLOTS: u32 = 65_536;

/// Maximum call-frame stack depth accepted in a [`ContextFramesSnap`] (DoS guard).
pub const MAX_FRAME_DEPTH: usize = 4096;

/// Maximum non-zero register values accepted in one [`FrameSnap`] or [`SetJmpSnap`] (DoS guard).
pub const MAX_FRAME_VALUES: usize = 65_536;

/// Maximum `setjmp` checkpoints accepted in one [`ContextFramesSnap`] (DoS guard).
pub const MAX_SETJMPS: usize = 1024;

/// Maximum host-captured contexts accepted in `TAG_FRAMES` (DoS guard).
pub const MAX_CONTEXT_FRAMES: usize = 4096;

/// Maximum incremental delta chain depth accepted by the decoder (DoS guard, `#3314`).
pub const MAX_DELTA_CHAIN_DEPTH: u32 = 1024;

/// Maximum ops accepted in a single `DurableHandleKind::ExternalOffer` interface (DoS guard).
pub const MAX_OFFER_OPS: usize = 4096;

/// Maximum UTF-8 byte length of a single `ExternalOffer` op name (DoS guard).
pub const MAX_OP_NAME_LEN: usize = 256;

/// Maximum parameter or result count on a single `ExternalOffer` op signature (DoS guard).
pub const MAX_OP_SIG_LEN: usize = 256;

/// Maximum cut-internal passive `DomainWorld` entries in `TAG_PASSIVE_DOMAINS` (DoS guard).
pub const MAX_PASSIVE_DOMAINS: usize = 4096;

/// Maximum unread queued RPCs accepted in `TAG_PENDING_SVC_REQS` per domain (DoS guard, `#3374`).
pub const MAX_PENDING_SVC_REQS: usize = 65_536;

/// Maximum i64 argument words on a single `PendingSvcReqSnap` (DoS guard, `#3374`).
pub const MAX_SVC_REQ_ARGS: usize = 256;

/// Maximum in-flight caller RPC links accepted in `TAG_PENDING_CALLS` per domain (DoS guard, `#3374`).
pub const MAX_PENDING_CALLS: usize = 4096;

/// Maximum parked mid-call passive-offer frames accepted in `TAG_PENDING_PASSIVE` per domain
/// (DoS guard, `#3374`, `#3375`).
pub const MAX_PENDING_PASSIVE: usize = 4096;

/// Maximum disjoint uncommitted `PROT_NONE` VA reservations accepted in `TAG_VA_RESERVATIONS`
/// per domain (DoS guard, `#3444`; matches `temen_kernel::MAX_VA_RESERVATIONS`).
pub const MAX_VA_RESERVATIONS: usize = 4096;

const TAG_HEADER: u64 = 0;
const TAG_PAGES: u64 = 1;
const TAG_CONTEXTS: u64 = 2;
const TAG_BUDGETS: u64 = 3;
const TAG_REGIONS: u64 = 4;
const TAG_PIPES: u64 = 5;
const TAG_DETACHED: u64 = 6;
const TAG_TWINS: u64 = 7;
const TAG_HANDLES: u64 = 8;
const TAG_JIT: u64 = 9;
const TAG_HOST_CAPS: u64 = 10;
const TAG_FRAMES: u64 = 11;
const TAG_DELTA_BASE: u64 = 12;
const TAG_PASSIVE_DOMAINS: u64 = 13;
const TAG_SVC_NOTIFY: u64 = 14;
const TAG_PENDING_SVC_REQS: u64 = 15;
const TAG_PENDING_CALLS: u64 = 16;
const TAG_PENDING_PASSIVE: u64 = 17;
const TAG_VA_RESERVATIONS: u64 = 18;
const TAG_FIBER_NOTIFY: u64 = 19;
const TAG_DEMAND_PAGER: u64 = 20;

const FVAL_I32: u8 = 0;
const FVAL_I64: u8 = 1;
const FVAL_F32: u8 = 2;
const FVAL_F64: u8 = 3;
const FVAL_V128: u8 = 4;

const CTX_FRAME_ROOT: u8 = 0;
const CTX_FRAME_THREAD: u8 = 1;
const CTX_FRAME_FIBER: u8 = 2;
const CTX_FRAME_SERVE: u8 = 3;

const HANDLE_ADDRESS_SPACE: u8 = 0;
const HANDLE_SHARED_REGION: u8 = 1;
const HANDLE_REGION_POST: u8 = 2;
const HANDLE_FREEZE_AUTHORITY: u8 = 3;
const HANDLE_BUDGET: u8 = 4;
const HANDLE_PIPE_END: u8 = 5;
const HANDLE_JIT: u8 = 6;
const HANDLE_JIT_CODE: u8 = 7;
const HANDLE_COMPILED_LIBRARY: u8 = 8;
const HANDLE_LINKED_PROGRAM: u8 = 9;
const HANDLE_EXTERNAL_OFFER: u8 = 10;
const HANDLE_LIVE_OFFER: u8 = 11;
const HANDLE_REVOKED_OFFER: u8 = 13;
const HANDLE_MODULE_LOADER: u8 = 14;
const HANDLE_MODULE: u8 = 15;
const HANDLE_SPENT: u8 = 16;

/// Canonical `OfferPolicy::Single` wire tag for `PassiveDomainSnap`.
pub const OFFER_POLICY_SINGLE: u8 = 0;
/// Canonical `OfferPolicy::Threaded` wire tag for `PassiveDomainSnap`.
pub const OFFER_POLICY_THREADED: u8 = 1;

const PAGE_RW: u8 = 0;
const PAGE_RO: u8 = 1;
const PAGE_UNMAPPED: u8 = 2;
const PAGE_BACKED: u8 = 3;
const PAGE_HAS_BYTES: u8 = 0x80;

/// Errors returned by [`decode_runtime_artifact`] and delta-chain materialization (`#3314`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuntimeSnapshotError {
    BadMagic,
    UnsupportedVersion(u16),
    Truncated,
    Malformed(&'static str),
    DepthExceeded,
    DigestMismatch,
    BudgetRefused(&'static str),
    NonDurable(&'static str),
    /// A delta artifact was passed to [`decode_runtime_artifact`] without resolving its parent chain.
    DeltaRequiresParent(Box<[u8; 32]>),
    /// A delta artifact's `parent_digest` does not match the preceding artifact's wire digest.
    ParentDigestMismatch,
}

impl core::fmt::Display for RuntimeSnapshotError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BadMagic => write!(f, "bad snapshot magic or kind"),
            Self::UnsupportedVersion(v) => {
                write!(
                    f,
                    "unsupported snapshot version {v} (expected {FORMAT_VERSION})"
                )
            }
            Self::Truncated => write!(f, "truncated snapshot artifact"),
            Self::Malformed(msg) => write!(f, "malformed snapshot artifact: {msg}"),
            Self::DepthExceeded => write!(f, "snapshot detached-child nesting depth exceeded"),
            Self::DigestMismatch => write!(f, "snapshot module digest mismatch"),
            Self::BudgetRefused(msg) => write!(f, "snapshot budget ceiling refused: {msg}"),
            Self::NonDurable(msg) => write!(f, "non-durable resource blocks snapshot: {msg}"),
            Self::DeltaRequiresParent(_) => {
                write!(
                    f,
                    "incremental delta artifact requires its parent snapshot chain"
                )
            }
            Self::ParentDigestMismatch => {
                write!(f, "incremental delta artifact parent digest mismatch")
            }
        }
    }
}

impl std::error::Error for RuntimeSnapshotError {}

/// Per-4KiB-page state captured in [`RuntimeArtifact::pages`] (`#2628`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PageSnapState {
    /// Read-write page (`None` = all-zero elided page; `Some(4096B)` = non-zero content).
    ReadWrite(Option<Vec<u8>>),
    /// Read-only page (`None` = all-zero; `Some(4096B)` = non-zero content).
    ReadOnly(Option<Vec<u8>>),
    /// Unmapped / `PROT_NONE` hole.
    Unmapped,
    /// Page aliased to cut-internal `SharedRegion` `region_idx` at `offset`.
    Backed {
        region_idx: u32,
        offset: u64,
        writable: bool,
    },
}

/// One sparse 4 KiB page entry (`page_idx` is in 4 KiB units).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageSnap {
    pub page_idx: u64,
    pub state: PageSnapState,
}

/// Outcome of a completed-but-unjoined thread or §14 detached child captured across freeze/thaw.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompletedExitSnap {
    Returned(i64),
    Trapped(i64),
    Exited(i32),
}

/// Captured live or completed-unjoined spawned thread context (`#2533`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreadSnap {
    pub ctx_id: u32,
    pub entry_func: u32,
    pub arg: i64,
    pub arg1: i64,
    pub tls: i64,
    pub completed: Option<CompletedExitSnap>,
}

/// Captured live `GuestFiber` context preserving its exact generational handle `(slot, gen)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FiberSnap {
    pub slot: u32,
    pub gen: u32,
    pub entry_func: u32,
    pub arg0: i64,
    pub tls: i64,
    /// `#1538`: whether the fiber's park was already consumed by its resumer before the freeze
    /// (`true` ⇒ fiber was suspended at `suspend` waiting for the next `cont.resume` arg;
    /// `false` ⇒ fiber was unstarted or yielding to a re-issued `cont.resume`).
    pub consumed: bool,
}

/// Captured live `ServeHandler` context (`#3374`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServeHandlerSnap {
    pub ticket: u64,
    pub func_idx: u32,
    pub tls: i64,
    /// Export index on the serving domain that owns this RPC (`#3374`).
    pub export_idx: u32,
    /// Op index within `export_idx` (`#3374`).
    pub op: u32,
    /// Cut-wide DFS pre-order domain index of the caller (`None` if reply is discarded /
    /// unlinked; when `Some(idx)` and `!replied`, pairs 1-to-1 with a [`PendingLiveCallSnap`]
    /// on domain `idx` targeting `(server_idx, ticket)`).
    pub caller_domain_idx: Option<u32>,
    /// True iff the handler already invoked `self.svc_reply` before the freeze (`#3374`).
    pub replied: bool,
}

/// Captured 3-dim (`mem`, `channel`, `spawn`) + `fuel` + D66 `lanes` budget node (`#2533`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetNodeSnap {
    pub id: u32,
    pub parent: Option<u32>,
    pub mem_cap: u64,
    pub mem_used: u64,
    pub channel_cap: u64,
    pub channel_used: u64,
    pub spawn_cap: u32,
    pub spawn_used: u32,
    pub fuel_cap: u64,
    pub fuel_used: u64,
    pub lane_cap: u32,
}

/// Captured cut-internal `SharedRegion` (`#2533`, `#3272`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionSnap {
    pub id: u64,
    pub bytes: Vec<u8>,
    /// True once `SharedRegion.seal_write()` (`F_SEAL_WRITE`) has permanently sealed writes.
    pub sealed_write: bool,
}

/// Captured cut-internal `Pipe` (`#2533`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipeSnap {
    pub id: u64,
    pub cap: u32,
    pub buffered: Vec<u8>,
    pub read_closed: bool,
    pub write_closed: bool,
}

/// Durable capability binding kind carried in `TAG_HANDLES` (`#3191`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DurableHandleKind {
    AddressSpace {
        base: u64,
        size: u64,
    },
    SharedRegion {
        region_idx: u32,
        /// `false` for read-only attenuated handles minted via `SharedRegion.readonly()` (`#3272`).
        writable: bool,
    },
    RegionPost {
        region_idx: u32,
        off: u32,
        badge: u64,
    },
    FreezeAuthority,
    Budget {
        budget_id: u32,
    },
    PipeEnd {
        pipe_idx: u32,
        is_write: bool,
    },
    Jit {
        table_idx: u32,
    },
    JitCode {
        table_idx: u32,
        unit_idx: u32,
    },
    /// Stage 4 compile-once PIC shared library handle (`#3345`), matched fail-closed by canonical
    /// `link_unit_digest` against the restoring host's granted libraries on thaw.
    CompiledLibrary {
        digest: [u8; 32],
    },
    /// Stage 4 compile-once PIC linked program handle (`#3345`), matched fail-closed by canonical
    /// program digest against the restoring host's granted linked programs on thaw.
    LinkedProgram {
        digest: [u8; 32],
    },
    /// Cut-external offer (`LiveOffer` to an active or shared passive domain outside `Cut`, or
    /// `PureOffer`, `#3373`, `#3375`). Re-bound by non-empty `name` on thaw via structural
    /// superset matching (`entry_covers_ops`) against the restoring host's `initial_grants`.
    ExternalOffer {
        ops: Vec<(String, temen_ir::FuncType)>,
    },
    /// Cut-internal `LiveOffer` pointing at domain `target_domain_idx` (unified cut-wide index:
    /// `0` = root, `1..active_count` = DFS detached children/twins,
    /// `active_count..` = exclusive passive domains in `passive_domains`, `#3373`, `#3375`).
    LiveOffer {
        target_domain_idx: u32,
        export_idx: u32,
        inline_self: bool,
    },
    /// Permanently revoked offer (`LiveOffer` whose target domain exited/closed its `ServeQueue`
    /// or passive domain trapped, `#1681`, `#3375`). Requires no name and restores as a revoked
    /// handle whose valid ops return `-EBADF` (Invariant #5) and out-of-range ops trap `CapFault`.
    RevokedOffer {
        ops: Vec<(String, temen_ir::FuncType)>,
    },
    /// Coordinate-free `ModuleLoader` authority (`#1682`). Restored only when the restoring host
    /// re-grants `GrantKind::ModuleLoader`; fails closed on thaw otherwise (INVARIANTS #3).
    ModuleLoader,
    /// Durable standalone `CodeCap::Module` handle (`#1682`). Re-resolves on thaw by `digest`
    /// against the restoring host's `GrantKind::Module` grants (or root digest), or — when
    /// `module_ir` was minted by `ModuleLoader.from_bytes` and the restoring host re-grants
    /// `ModuleLoader` — re-verifies `module_ir`, confirms its digest matches, and compiles it for
    /// the restoring engine.
    Module {
        digest: [u8; 32],
        module_ir: Option<Vec<u8>>,
    },
    /// Handle slot revoked during freeze (e.g., cut-external `SharedRegion` or `RegionPost`
    /// under `REVOKE_EXTERNAL_REGIONS`, `#3548`). Restores as a retired slot (`Named::Spent`) so
    /// post-thaw calls return `-EBADF` cleanly without trapping `CapFault`.
    Spent,
}

/// Captured live durable capability handle in a domain's powerbox (`#3191`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DurableHandleSnap {
    pub handle: i32,
    pub name: Option<String>,
    pub kind: DurableHandleKind,
}

/// Captured compiled §22 guest-JIT unit (`TAG_JIT`, `#3191`).
///
/// Stores the validated, linked canonical IR bytes (`unit_ir`) so thaw always re-decodes and
/// re-verifies against the domain's memory size and recompiles for whichever engine (`Bytecode` or
/// `Cranelift`) thaws the artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JitUnitSnap {
    pub unit_ir: Vec<u8>,
    /// Reserved per-function `ref.func` dispatch slots (`slots[fi]` for each function in
    /// `unit_ir`), if the unit used `Inst::RefFunc`.
    pub ref_slots: Option<Vec<u32>>,
}

/// Captured §22 `JitTable` state (`TAG_JIT`, `#3191`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JitTableSnap {
    pub mem_log2: Option<u8>,
    pub units_left: u32,
    pub bytes_left: u64,
    /// `0` = Disabled, `1` = Strict (transformed), `2` = AssumeConfined (transformed).
    pub durable_mode: u8,
    pub units: Vec<JitUnitSnap>,
    /// Live `(slot, unit_idx)` entries installed via `Jit.install` (canonical ascending `slot`).
    pub installed: Vec<(u32, u32)>,
    /// Live `(slot, unit_idx)` unit-own `ref.func` entries still occupied in the dispatch table
    /// (canonical ascending `slot`, `#2327`). Distinguishes live `ref_slots` from individually
    /// uninstalled ones so thawed tables reproduce exact occupancy without false collisions.
    pub live_ref_slots: Vec<(u32, u32)>,
}

/// One typed SSA register value in a host-captured [`FrameSnap`] (`#3318`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameVal {
    I32(i32),
    I64(i64),
    F32(u32),
    F64(u64),
    V128([u8; 16]),
}

/// One host-captured IR call frame (`#3318`).
///
/// Registers omitted from `values` are zero (`0` / `0.0` / `[0; 16]`). `values` is carried in
/// strictly ascending `reg_idx` order and validated against the verified function's SSA register
/// types on thaw (`#3034`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameSnap {
    /// `0` = domain's base module; `>= 1` = §22 guest-JIT unit or Stage 4 linked library.
    pub unit_id: u32,
    /// Function index within `unit_id`.
    pub func: u32,
    /// IR block index (`pc_to_ir` block).
    pub block: u32,
    /// IR instruction index within `block` (`block.insts.len()` for terminators).
    pub inst: u32,
    /// Frame invocation barrier flags (`0x01` = `Jit.invoke` frame floor).
    pub invoke_flags: u8,
    /// Non-zero `(reg_idx, val)` pairs in strictly ascending `reg_idx` order.
    pub values: Vec<(u32, FrameVal)>,
}

/// One intra-context `setjmp` checkpoint captured in a [`ContextFramesSnap`] (`#3318`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetJmpSnap {
    pub token: u64,
    /// 1-indexed frame depth (`1..=frames.len()`) of the frame owning this `setjmp`.
    pub frame_depth: u32,
    /// IR block of the `Inst::SetJmp` instruction (`resume_pc` is derived on thaw).
    pub block: u32,
    /// IR instruction index of the `Inst::SetJmp` instruction.
    pub inst: u32,
    /// Saved register `(reg_idx, val)` pairs in strictly ascending `reg_idx` order.
    pub saved_values: Vec<(u32, FrameVal)>,
}

/// Which execution context a [`ContextFramesSnap`] belongs to (`#3318`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ContextFramesKind {
    /// Domain root task.
    Root,
    /// Live spawned thread identified by `ThreadSnap::ctx_id`.
    Thread(u32),
    /// Live `GuestFiber` identified by `FiberSnap::slot`.
    Fiber(u32),
    /// Live `ServeHandler` identified by `ServeHandlerSnap::ticket`.
    ServeHandler(u64),
}

/// Complete host-captured execution state of one context (`TAG_FRAMES`, `#3318`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextFramesSnap {
    pub kind: ContextFramesKind,
    /// Call stack from bottom (entry frame, index `0`) to top (active frame).
    pub frames: Vec<FrameSnap>,
    pub setjmps: Vec<SetJmpSnap>,
    pub next_setjmp_token: u64,
    /// 1-indexed `frames` depths of live injected async upcall frames (strictly ascending).
    pub upcall_depths: Vec<u32>,
    /// True iff the top frame is parked at `Inst::Suspend` with its result pending on resume.
    pub pending_resume: bool,
    /// True iff the entry safepoint of the current frame has not yet been charged.
    pub entry_pending_safepoint: bool,
    /// True iff this context drives a `GuestFiber`.
    pub is_fiber: bool,
}

/// Captured live or completed-unjoined §14 detached child domain (`#2533`, `#3098`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetachedChildSnap {
    pub child_handle: i32,
    pub budget_id: u32,
    pub entry_func: u32,
    pub completed: Option<CompletedExitSnap>,
    pub artifact: Option<Box<RuntimeArtifact>>,
    /// Optional encoded canonical IR module bytes when the child runs a different module than its
    /// parent (`artifact.module_digest != parent.module_digest`); re-verified on thaw (`#3098`).
    pub module_ir: Option<Vec<u8>>,
}

/// Captured live fork twin process domain (`#2533`, `#3098`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwinSnap {
    pub pid: i32,
    pub entry_func: u32,
    pub artifact: Box<RuntimeArtifact>,
    /// Optional encoded canonical IR module bytes when the twin `exec`d a different module than
    /// its parent (`artifact.module_digest != parent.module_digest`); re-verified on thaw (`#3098`).
    pub module_ir: Option<Vec<u8>>,
}

/// Parent reference carried in `TAG_DELTA_BASE` on an incremental delta snapshot artifact (`#3314`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaBaseSnap {
    /// `temen_encode::digest256` of the parent snapshot artifact's wire bytes.
    pub parent_digest: [u8; 32],
    /// Number of delta hops from the root self-contained base snapshot (`>= 1`).
    pub chain_depth: u32,
}

/// Captured cut-internal exclusive passive `DomainWorld` state (`TAG_PASSIVE_DOMAINS`, `#3373`,
/// `#3375`). Passive domains have no resident serve-loop vCPU and are addressed through regular
/// `DurableHandleKind::LiveOffer` handles at domain indices `active_domain_count..`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassiveDomainSnap {
    /// [`OFFER_POLICY_SINGLE`] (`0`) or [`OFFER_POLICY_THREADED`] (`1`).
    pub policy: u8,
    /// Idle `DomainWorld` snapshot of the passive domain (mutated window, handles, etc.).
    pub artifact: Box<RuntimeArtifact>,
    /// Optional encoded canonical IR module bytes when the passive domain runs a different module
    /// than the cut's root (`artifact.module_digest != root.module_digest`); re-verified on thaw.
    pub module_ir: Option<Vec<u8>>,
}

/// Captured cut-internal `self.svc_notify` doorbell (`TAG_SVC_NOTIFY`, `#3374`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SvcNotifySnap {
    pub region_idx: u32,
    pub off: u32,
    pub badge: u64,
}

/// Captured unread queued cut-internal `LiveOffer` RPC waiting in `ServeQueue` in FIFO order
/// (`TAG_PENDING_SVC_REQS`, `#3374`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingSvcReqSnap {
    pub call_id: u64,
    pub export_idx: u32,
    pub op: u32,
    pub args: Vec<i64>,
    /// Cut-wide DFS pre-order domain index of the caller (`None` if reply is discarded).
    pub caller_domain_idx: Option<u32>,
}

/// Already-delivered `SvcReply` sitting in a caller's `SvcReplySlot` when the caller froze
/// before stepping `call.import`/`call.cap` to consume it (`#3374`). Preserving it avoids both
/// duplicate RPC re-execution and server/caller freeze races.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SettledSvcReplySnap {
    Ok(Vec<i64>),
    Err(i64),
    Trapped(i64),
}

/// Captured caller-side in-flight cut-internal `LiveOffer` RPC link (`TAG_PENDING_CALLS`,
/// `#3374`). Re-attaches `ctx_kind` to `(target_domain_idx, call_id)`'s `SvcReplySlot` on thaw
/// without re-executing `call.import` / `call.cap`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingLiveCallSnap {
    pub ctx_kind: ContextFramesKind,
    pub target_domain_idx: u32,
    pub call_id: u64,
    /// `None` while the RPC is still open on `target_domain_idx` (enforced 1-to-1 with
    /// `pending_svc_reqs` / unreplied `serve_handlers`); `Some` when the server already delivered
    /// the reply before the caller stepped to consume it.
    pub settled_reply: Option<SettledSvcReplySnap>,
}

/// Captured caller-side parked cut-internal passive `LiveOffer` call (`TAG_PENDING_PASSIVE`,
/// `#3374`, `#3375`). Holds the paused callee IR frames inside passive domain `target_domain_idx`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingPassiveCallSnap {
    pub caller_ctx_kind: ContextFramesKind,
    pub target_domain_idx: u32,
    pub frames: ContextFramesSnap,
}

/// Captured uncommitted `PROT_NONE` virtual-address reservation (`TAG_VA_RESERVATIONS`,
/// `#3444`). Reserves `[start, start + len)` at zero `Budget.mem` cost across freeze/thaw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaReservationSnap {
    pub start: u64,
    pub len: u64,
}

/// Complete engine-neutral durable snapshot artifact for `temen-runtime`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeArtifact {
    pub module_digest: [u8; 32],
    pub reserved_log2: u8,
    pub mapped_bytes: u64,
    pub root_tls: i64,
    /// Informational self-exposure snapshot at freeze time. **Never trusted on thaw** (`#3263`,
    /// Invariant #3): the restoring host always recomputes the domain's attestation from its own
    /// execution tier, window exposure, and freeze authority.
    pub attestation: i32,
    pub pages: Vec<PageSnap>,
    pub threads: Vec<ThreadSnap>,
    pub fibers: Vec<FiberSnap>,
    pub serve_handlers: Vec<ServeHandlerSnap>,
    pub budgets: Vec<BudgetNodeSnap>,
    pub regions: Vec<RegionSnap>,
    pub pipes: Vec<PipeSnap>,
    pub detached_children: Vec<DetachedChildSnap>,
    pub twins: Vec<TwinSnap>,
    pub handles: Vec<DurableHandleSnap>,
    pub jit_table_log2: u8,
    pub jit_tables: Vec<JitTableSnap>,
    /// Optional named host-capability state blobs (e.g., reactor `keyboard`/`mouse`/`fs`/`vm_fs`).
    pub host_caps: Vec<(String, Vec<u8>)>,
    /// Canonical host-captured IR execution frames (`TAG_FRAMES`, `#3318`).
    pub context_frames: Vec<ContextFramesSnap>,
    /// Optional parent reference for incremental delta artifacts (`TAG_DELTA_BASE`, `#3314`).
    /// `None` on every self-contained full `FORMAT_VERSION = 66` snapshot.
    pub delta_base: Option<DeltaBaseSnap>,
    /// Cut-internal exclusive passive `DomainWorld`s (`TAG_PASSIVE_DOMAINS`, root depth only,
    /// `#3373`, `#3375`). Indexed at `active_domain_count..` in the cut's unified domain table.
    pub passive_domains: Vec<PassiveDomainSnap>,
    /// Cut-internal `self.svc_notify` doorbell (`TAG_SVC_NOTIFY`, `#3374`).
    pub svc_notify: Option<SvcNotifySnap>,
    /// Unread queued cut-internal `LiveOffer` RPCs waiting in `ServeQueue` in FIFO order
    /// (`TAG_PENDING_SVC_REQS`, `#3374`).
    pub pending_svc_reqs: Vec<PendingSvcReqSnap>,
    /// Caller-side in-flight cut-internal `LiveOffer` RPC links (`TAG_PENDING_CALLS`, `#3374`).
    pub pending_calls: Vec<PendingLiveCallSnap>,
    /// Caller-side parked cut-internal passive-offer frames (`TAG_PENDING_PASSIVE`, `#3374`,
    /// `#3375`).
    pub pending_passive: Vec<PendingPassiveCallSnap>,
    /// Uncommitted `PROT_NONE` virtual-address reservations (`TAG_VA_RESERVATIONS`, `#3444`).
    pub va_reservations: Vec<VaReservationSnap>,
    /// Cut-internal `self.fiber_notify` doorbell (`TAG_FIBER_NOTIFY`, `#2497`).
    pub fiber_notify: Option<SvcNotifySnap>,
    /// §2.2 demand-pager binding on a paged §14 child (`TAG_DEMAND_PAGER`, `#2489`).
    pub demand_pager: Option<DemandPagerSnap>,
}

/// §2.2 demand-pager binding on a paged §14 child domain (`TAG_DEMAND_PAGER`, `#2489`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DemandPagerSnap {
    /// Pager export index on the spawner (parent) domain.
    pub pager_export: u32,
    /// Child-relative byte ceiling below which unsupplied (`PageProt::None`) pages fault to
    /// the pager (`> 0`).
    pub demand_limit: u64,
}

impl RuntimeArtifact {
    /// True if this artifact carries host-captured IR execution frames (`TAG_FRAMES`).
    #[inline]
    pub fn has_frames(&self) -> bool {
        !self.context_frames.is_empty()
    }

    /// True if this artifact is an incremental delta referencing a parent snapshot (`#3314`).
    #[inline]
    pub fn is_delta(&self) -> bool {
        self.delta_base.is_some()
    }
}

// ---- Canonical LEB128 / TLV primitives ---------------------------------------------------------

fn put_uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_uleb(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn put_section(out: &mut Vec<u8>, tag: u64, body_fn: impl FnOnce(&mut Vec<u8>)) {
    let mut body = Vec::new();
    body_fn(&mut body);
    put_uleb(out, tag);
    put_uleb(out, body.len() as u64);
    out.extend_from_slice(&body);
}

fn put_frame_val(out: &mut Vec<u8>, v: &FrameVal) {
    match *v {
        FrameVal::I32(x) => {
            out.push(FVAL_I32);
            out.extend_from_slice(&x.to_le_bytes());
        }
        FrameVal::I64(x) => {
            out.push(FVAL_I64);
            put_i64(out, x);
        }
        FrameVal::F32(bits) => {
            out.push(FVAL_F32);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        FrameVal::F64(bits) => {
            out.push(FVAL_F64);
            put_u64(out, bits);
        }
        FrameVal::V128(bytes) => {
            out.push(FVAL_V128);
            out.extend_from_slice(&bytes);
        }
    }
}

fn put_frame_values(out: &mut Vec<u8>, values: &[(u32, FrameVal)]) {
    let mut sorted = values.to_vec();
    sorted.sort_by_key(|&(reg, _)| reg);
    put_uleb(out, sorted.len() as u64);
    for (reg, val) in &sorted {
        put_uleb(out, u64::from(*reg));
        put_frame_val(out, val);
    }
}

fn put_completed_exit(out: &mut Vec<u8>, exit: Option<&CompletedExitSnap>) {
    match exit {
        None => out.push(0),
        Some(CompletedExitSnap::Returned(v)) => {
            out.push(1);
            put_i64(out, *v);
        }
        Some(CompletedExitSnap::Trapped(code)) => {
            out.push(2);
            put_i64(out, *code);
        }
        Some(CompletedExitSnap::Exited(code)) => {
            out.push(3);
            put_i64(out, i64::from(*code));
        }
    }
}

fn put_context_frames_kind(out: &mut Vec<u8>, kind: ContextFramesKind) {
    match kind {
        ContextFramesKind::Root => out.push(CTX_FRAME_ROOT),
        ContextFramesKind::Thread(id) => {
            out.push(CTX_FRAME_THREAD);
            put_uleb(out, u64::from(id));
        }
        ContextFramesKind::Fiber(slot) => {
            out.push(CTX_FRAME_FIBER);
            put_uleb(out, u64::from(slot));
        }
        ContextFramesKind::ServeHandler(ticket) => {
            out.push(CTX_FRAME_SERVE);
            put_uleb(out, ticket);
        }
    }
}

fn put_context_frames_snap(out: &mut Vec<u8>, ctx: &ContextFramesSnap) {
    put_context_frames_kind(out, ctx.kind);
    let flags = u8::from(ctx.pending_resume)
        | (u8::from(ctx.entry_pending_safepoint) << 1)
        | (u8::from(ctx.is_fiber) << 2);
    out.push(flags);
    put_u64(out, ctx.next_setjmp_token);
    put_uleb(out, ctx.frames.len() as u64);
    for fr in &ctx.frames {
        put_uleb(out, u64::from(fr.unit_id));
        put_uleb(out, u64::from(fr.func));
        put_uleb(out, u64::from(fr.block));
        put_uleb(out, u64::from(fr.inst));
        out.push(fr.invoke_flags);
        put_frame_values(out, &fr.values);
    }
    put_uleb(out, ctx.setjmps.len() as u64);
    for sj in &ctx.setjmps {
        put_u64(out, sj.token);
        put_uleb(out, u64::from(sj.frame_depth));
        put_uleb(out, u64::from(sj.block));
        put_uleb(out, u64::from(sj.inst));
        put_frame_values(out, &sj.saved_values);
    }
    put_uleb(out, ctx.upcall_depths.len() as u64);
    for &d in &ctx.upcall_depths {
        put_uleb(out, u64::from(d));
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn at_end(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], RuntimeSnapshotError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(RuntimeSnapshotError::Truncated)?;
        if end > self.buf.len() {
            return Err(RuntimeSnapshotError::Truncated);
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, RuntimeSnapshotError> {
        Ok(self.take(1)?[0])
    }

    fn u32_le(&mut self) -> Result<u32, RuntimeSnapshotError> {
        let mut b = [0u8; 4];
        b.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(b))
    }

    fn i32_le(&mut self) -> Result<i32, RuntimeSnapshotError> {
        let mut b = [0u8; 4];
        b.copy_from_slice(self.take(4)?);
        Ok(i32::from_le_bytes(b))
    }

    fn u64_le(&mut self) -> Result<u64, RuntimeSnapshotError> {
        let mut b = [0u8; 8];
        b.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(b))
    }

    fn i64_le(&mut self) -> Result<i64, RuntimeSnapshotError> {
        let mut b = [0u8; 8];
        b.copy_from_slice(self.take(8)?);
        Ok(i64::from_le_bytes(b))
    }

    fn uleb(&mut self) -> Result<u64, RuntimeSnapshotError> {
        let mut acc: u64 = 0;
        let mut shift: u32 = 0;
        loop {
            let b = self.u8()?;
            if shift == 63 && b > 1 {
                return Err(RuntimeSnapshotError::Malformed("uleb overflow"));
            }
            acc |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                // Canonical minimal LEB128: multi-byte encoding must not have trailing zero byte.
                if shift > 0 && b == 0 {
                    return Err(RuntimeSnapshotError::Malformed("non-canonical uleb"));
                }
                return Ok(acc);
            }
            shift += 7;
            if shift > 63 {
                return Err(RuntimeSnapshotError::Malformed("uleb too long"));
            }
        }
    }

    fn u32_uleb(&mut self) -> Result<u32, RuntimeSnapshotError> {
        u32::try_from(self.uleb()?).map_err(|_| RuntimeSnapshotError::Malformed("u32 overflow"))
    }

    fn usize_uleb(&mut self) -> Result<usize, RuntimeSnapshotError> {
        usize::try_from(self.uleb()?)
            .map_err(|_| RuntimeSnapshotError::Malformed("length overflow"))
    }

    /// Decode a section item count with 32-bit-clean overflow checking and remaining-byte DoS
    /// bounding (`min_item_bytes` is the minimum encoded size of one item in bytes).
    fn count(&mut self, min_item_bytes: usize) -> Result<usize, RuntimeSnapshotError> {
        let n = self.usize_uleb()?;
        if n.checked_mul(min_item_bytes)
            .is_none_or(|need| need > self.remaining())
        {
            return Err(RuntimeSnapshotError::Truncated);
        }
        Ok(n)
    }

    fn bytes(&mut self) -> Result<&'a [u8], RuntimeSnapshotError> {
        let len = self.usize_uleb()?;
        self.take(len)
    }

    fn frame_val(&mut self) -> Result<FrameVal, RuntimeSnapshotError> {
        match self.u8()? {
            FVAL_I32 => Ok(FrameVal::I32(self.i32_le()?)),
            FVAL_I64 => Ok(FrameVal::I64(self.i64_le()?)),
            FVAL_F32 => Ok(FrameVal::F32(self.u32_le()?)),
            FVAL_F64 => Ok(FrameVal::F64(self.u64_le()?)),
            FVAL_V128 => {
                let mut b = [0u8; 16];
                b.copy_from_slice(self.take(16)?);
                Ok(FrameVal::V128(b))
            }
            _ => Err(RuntimeSnapshotError::Malformed("unknown frame value tag")),
        }
    }

    fn frame_values(&mut self) -> Result<Vec<(u32, FrameVal)>, RuntimeSnapshotError> {
        let n = self.count(6)?;
        if n > MAX_FRAME_VALUES {
            return Err(RuntimeSnapshotError::Malformed(
                "frame values exceed MAX_FRAME_VALUES",
            ));
        }
        let mut out = Vec::with_capacity(n.min(256));
        let mut prev: Option<u32> = None;
        for _ in 0..n {
            let reg = self.u32_uleb()?;
            if prev.is_some_and(|p| reg <= p) {
                return Err(RuntimeSnapshotError::Malformed(
                    "non-ascending frame reg_idx",
                ));
            }
            prev = Some(reg);
            let val = self.frame_val()?;
            out.push((reg, val));
        }
        Ok(out)
    }

    fn completed_exit(&mut self) -> Result<Option<CompletedExitSnap>, RuntimeSnapshotError> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(CompletedExitSnap::Returned(self.i64_le()?))),
            2 => Ok(Some(CompletedExitSnap::Trapped(self.i64_le()?))),
            3 => {
                let code = i32::try_from(self.i64_le()?)
                    .map_err(|_| RuntimeSnapshotError::Malformed("exit code overflow"))?;
                Ok(Some(CompletedExitSnap::Exited(code)))
            }
            _ => Err(RuntimeSnapshotError::Malformed(
                "unknown completed_exit tag",
            )),
        }
    }

    fn expect_end(&self) -> Result<(), RuntimeSnapshotError> {
        if self.at_end() {
            Ok(())
        } else {
            Err(RuntimeSnapshotError::Malformed("trailing section bytes"))
        }
    }
}

/// Encode a [`RuntimeArtifact`] into canonical `FORMAT_VERSION = 56` `KIND_SNAPSHOT` wire bytes.
pub fn encode_runtime_artifact(art: &RuntimeArtifact) -> Vec<u8> {
    encode_at(art, 0)
}

fn encode_at(art: &RuntimeArtifact, depth: usize) -> Vec<u8> {
    let mut out = Vec::new();
    wire::write_header(
        &mut out,
        wire::KIND_SNAPSHOT,
        FORMAT_VERSION,
        RUNTIME_HEADER_FLAGS,
    );

    // Section 0 — Header.
    put_section(&mut out, TAG_HEADER, |b| {
        b.extend_from_slice(&art.module_digest);
        b.push(art.reserved_log2);
        put_uleb(b, art.mapped_bytes);
        put_i64(b, art.root_tls);
        b.extend_from_slice(&art.attestation.to_le_bytes());
    });

    // Section 1 — Sparse PageMap (`#2628`).
    put_section(&mut out, TAG_PAGES, |b| {
        let mut sorted = art.pages.clone();
        sorted.sort_by_key(|p| p.page_idx);
        put_uleb(b, sorted.len() as u64);
        for p in &sorted {
            put_uleb(b, p.page_idx);
            match &p.state {
                PageSnapState::ReadWrite(None) => b.push(PAGE_RW),
                PageSnapState::ReadWrite(Some(bytes)) => {
                    if bytes.iter().all(|&x| x == 0) {
                        b.push(PAGE_RW);
                    } else {
                        b.push(PAGE_RW | PAGE_HAS_BYTES);
                        debug_assert_eq!(bytes.len(), PAGE);
                        b.extend_from_slice(bytes);
                    }
                }
                PageSnapState::ReadOnly(None) => b.push(PAGE_RO),
                PageSnapState::ReadOnly(Some(bytes)) => {
                    if bytes.iter().all(|&x| x == 0) {
                        b.push(PAGE_RO);
                    } else {
                        b.push(PAGE_RO | PAGE_HAS_BYTES);
                        debug_assert_eq!(bytes.len(), PAGE);
                        b.extend_from_slice(bytes);
                    }
                }
                PageSnapState::Unmapped => b.push(PAGE_UNMAPPED),
                PageSnapState::Backed {
                    region_idx,
                    offset,
                    writable,
                } => {
                    b.push(PAGE_BACKED);
                    put_uleb(b, u64::from(*region_idx));
                    put_uleb(b, *offset);
                    b.push(u8::from(*writable));
                }
            }
        }
    });

    // Section 2 — Active contexts (threads, fibers, ServeHandlers).
    if !art.threads.is_empty() || !art.fibers.is_empty() || !art.serve_handlers.is_empty() {
        put_section(&mut out, TAG_CONTEXTS, |b| {
            put_uleb(b, art.threads.len() as u64);
            for t in &art.threads {
                put_uleb(b, u64::from(t.ctx_id));
                put_uleb(b, u64::from(t.entry_func));
                put_i64(b, t.arg);
                put_i64(b, t.arg1);
                put_i64(b, t.tls);
                put_completed_exit(b, t.completed.as_ref());
            }
            put_uleb(b, art.fibers.len() as u64);
            for f in &art.fibers {
                put_uleb(b, u64::from(f.slot));
                put_uleb(b, u64::from(f.gen));
                put_uleb(b, u64::from(f.entry_func));
                put_i64(b, f.arg0);
                put_i64(b, f.tls);
                b.push(u8::from(f.consumed));
            }
            put_uleb(b, art.serve_handlers.len() as u64);
            for h in &art.serve_handlers {
                put_uleb(b, h.ticket);
                put_uleb(b, u64::from(h.func_idx));
                put_i64(b, h.tls);
                put_uleb(b, u64::from(h.export_idx));
                put_uleb(b, u64::from(h.op));
                match h.caller_domain_idx {
                    None => b.push(0),
                    Some(c) => {
                        b.push(1);
                        put_uleb(b, u64::from(c));
                    }
                }
                b.push(u8::from(h.replied));
            }
        });
    }

    // Section 3 — 3-dim + fuel/lanes BudgetTree (root depth only).
    if depth == 0 && !art.budgets.is_empty() {
        put_section(&mut out, TAG_BUDGETS, |b| {
            put_uleb(b, art.budgets.len() as u64);
            for n in &art.budgets {
                put_uleb(b, u64::from(n.id));
                match n.parent {
                    Some(p) => {
                        b.push(1);
                        put_uleb(b, u64::from(p));
                    }
                    None => b.push(0),
                }
                put_uleb(b, n.mem_cap);
                put_uleb(b, n.mem_used);
                put_uleb(b, n.channel_cap);
                put_uleb(b, n.channel_used);
                put_uleb(b, u64::from(n.spawn_cap));
                put_uleb(b, u64::from(n.spawn_used));
                put_uleb(b, n.fuel_cap);
                put_uleb(b, n.fuel_used);
                put_uleb(b, u64::from(n.lane_cap));
            }
        });
    }

    // Section 4 — Cut-internal SharedRegions (root depth only).
    if depth == 0 && !art.regions.is_empty() {
        put_section(&mut out, TAG_REGIONS, |b| {
            put_uleb(b, art.regions.len() as u64);
            for r in &art.regions {
                put_uleb(b, r.id);
                put_bytes(b, &r.bytes);
                b.push(u8::from(r.sealed_write));
            }
        });
    }

    // Section 5 — Cut-internal Pipes.
    if !art.pipes.is_empty() {
        put_section(&mut out, TAG_PIPES, |b| {
            put_uleb(b, art.pipes.len() as u64);
            for p in &art.pipes {
                put_uleb(b, p.id);
                put_uleb(b, u64::from(p.cap));
                put_bytes(b, &p.buffered);
                b.push(u8::from(p.read_closed) | (u8::from(p.write_closed) << 1));
            }
        });
    }

    // Section 6 — Recursive §14 detached children.
    if !art.detached_children.is_empty() {
        put_section(&mut out, TAG_DETACHED, |b| {
            put_uleb(b, art.detached_children.len() as u64);
            for c in &art.detached_children {
                put_i64(b, i64::from(c.child_handle));
                put_uleb(b, u64::from(c.budget_id));
                put_uleb(b, u64::from(c.entry_func));
                put_completed_exit(b, c.completed.as_ref());
                match &c.artifact {
                    Some(child_art) => {
                        b.push(1);
                        let child_bytes = encode_at(child_art, depth + 1);
                        put_bytes(b, &child_bytes);
                    }
                    None => b.push(0),
                }
                match &c.module_ir {
                    Some(ir) => {
                        b.push(1);
                        put_bytes(b, ir);
                    }
                    None => b.push(0),
                }
            }
        });
    }

    // Section 7 — Live fork twins.
    if !art.twins.is_empty() {
        put_section(&mut out, TAG_TWINS, |b| {
            put_uleb(b, art.twins.len() as u64);
            for tw in &art.twins {
                put_i64(b, i64::from(tw.pid));
                put_uleb(b, u64::from(tw.entry_func));
                let twin_bytes = encode_at(&tw.artifact, depth + 1);
                put_bytes(b, &twin_bytes);
                match &tw.module_ir {
                    Some(ir) => {
                        b.push(1);
                        put_bytes(b, ir);
                    }
                    None => b.push(0),
                }
            }
        });
    }

    // Section 8 — Durable capability handles (`#3191`).
    if !art.handles.is_empty() {
        put_section(&mut out, TAG_HANDLES, |b| {
            put_uleb(b, art.handles.len() as u64);
            for h in &art.handles {
                put_uleb(b, u64::from(h.handle.max(0) as u32));
                match &h.name {
                    Some(name) => {
                        b.push(1);
                        put_bytes(b, name.as_bytes());
                    }
                    None => b.push(0),
                }
                match &h.kind {
                    DurableHandleKind::AddressSpace { base, size } => {
                        b.push(HANDLE_ADDRESS_SPACE);
                        put_uleb(b, *base);
                        put_uleb(b, *size);
                    }
                    DurableHandleKind::SharedRegion {
                        region_idx,
                        writable,
                    } => {
                        b.push(HANDLE_SHARED_REGION);
                        put_uleb(b, u64::from(*region_idx));
                        b.push(u8::from(*writable));
                    }
                    DurableHandleKind::RegionPost {
                        region_idx,
                        off,
                        badge,
                    } => {
                        b.push(HANDLE_REGION_POST);
                        put_uleb(b, u64::from(*region_idx));
                        put_uleb(b, u64::from(*off));
                        put_u64(b, *badge);
                    }
                    DurableHandleKind::FreezeAuthority => {
                        b.push(HANDLE_FREEZE_AUTHORITY);
                    }
                    DurableHandleKind::Budget { budget_id } => {
                        b.push(HANDLE_BUDGET);
                        put_uleb(b, u64::from(*budget_id));
                    }
                    DurableHandleKind::PipeEnd { pipe_idx, is_write } => {
                        b.push(HANDLE_PIPE_END);
                        put_uleb(b, u64::from(*pipe_idx));
                        b.push(u8::from(*is_write));
                    }
                    DurableHandleKind::Jit { table_idx } => {
                        b.push(HANDLE_JIT);
                        put_uleb(b, u64::from(*table_idx));
                    }
                    DurableHandleKind::JitCode {
                        table_idx,
                        unit_idx,
                    } => {
                        b.push(HANDLE_JIT_CODE);
                        put_uleb(b, u64::from(*table_idx));
                        put_uleb(b, u64::from(*unit_idx));
                    }
                    DurableHandleKind::CompiledLibrary { digest } => {
                        b.push(HANDLE_COMPILED_LIBRARY);
                        b.extend_from_slice(digest);
                    }
                    DurableHandleKind::LinkedProgram { digest } => {
                        b.push(HANDLE_LINKED_PROGRAM);
                        b.extend_from_slice(digest);
                    }
                    DurableHandleKind::ExternalOffer { ops } => {
                        b.push(HANDLE_EXTERNAL_OFFER);
                        encode_offer_ops(b, ops);
                    }
                    DurableHandleKind::LiveOffer {
                        target_domain_idx,
                        export_idx,
                        inline_self,
                    } => {
                        b.push(HANDLE_LIVE_OFFER);
                        put_uleb(b, u64::from(*target_domain_idx));
                        put_uleb(b, u64::from(*export_idx));
                        b.push(u8::from(*inline_self));
                    }
                    DurableHandleKind::RevokedOffer { ops } => {
                        b.push(HANDLE_REVOKED_OFFER);
                        encode_offer_ops(b, ops);
                    }
                    DurableHandleKind::ModuleLoader => {
                        b.push(HANDLE_MODULE_LOADER);
                    }
                    DurableHandleKind::Module { digest, module_ir } => {
                        b.push(HANDLE_MODULE);
                        b.extend_from_slice(digest);
                        match module_ir {
                            None => b.push(0),
                            Some(ir) => {
                                b.push(1);
                                put_uleb(b, ir.len() as u64);
                                b.extend_from_slice(ir);
                            }
                        }
                    }
                    DurableHandleKind::Spent => {
                        b.push(HANDLE_SPENT);
                    }
                }
            }
        });
    }

    // Section 9 — §22 Guest-JIT tables, compiled unit IR, and installed dispatch slots (`#3191`).
    if art.jit_table_log2 != 0 || !art.jit_tables.is_empty() {
        put_section(&mut out, TAG_JIT, |b| {
            b.push(art.jit_table_log2);
            put_uleb(b, art.jit_tables.len() as u64);
            for t in &art.jit_tables {
                match t.mem_log2 {
                    Some(m) => {
                        b.push(1);
                        b.push(m);
                    }
                    None => b.push(0),
                }
                put_uleb(b, u64::from(t.units_left));
                put_uleb(b, t.bytes_left);
                b.push(t.durable_mode);
                put_uleb(b, t.units.len() as u64);
                for u in &t.units {
                    put_bytes(b, &u.unit_ir);
                    match &u.ref_slots {
                        Some(slots) => {
                            b.push(1);
                            put_uleb(b, slots.len() as u64);
                            for &s in slots {
                                put_uleb(b, u64::from(s));
                            }
                        }
                        None => b.push(0),
                    }
                }
                let mut sorted_installed = t.installed.clone();
                sorted_installed.sort_by_key(|&(slot, _)| slot);
                put_uleb(b, sorted_installed.len() as u64);
                for (slot, unit_idx) in sorted_installed {
                    put_uleb(b, u64::from(slot));
                    put_uleb(b, u64::from(unit_idx));
                }
                let mut sorted_live_refs = t.live_ref_slots.clone();
                sorted_live_refs.sort_by_key(|&(slot, _)| slot);
                put_uleb(b, sorted_live_refs.len() as u64);
                for (slot, unit_idx) in sorted_live_refs {
                    put_uleb(b, u64::from(slot));
                    put_uleb(b, u64::from(unit_idx));
                }
            }
        });
    }

    // Section 10 — Optional named host-capability state blobs (`#1455`/`#1458`).
    if !art.host_caps.is_empty() {
        put_section(&mut out, TAG_HOST_CAPS, |b| {
            put_uleb(b, art.host_caps.len() as u64);
            for (name, state) in &art.host_caps {
                put_bytes(b, name.as_bytes());
                put_bytes(b, state);
            }
        });
    }

    // Section 11 — Canonical host-captured IR execution frames (`TAG_FRAMES`, `#3318`).
    if !art.context_frames.is_empty() {
        put_section(&mut out, TAG_FRAMES, |b| {
            let mut sorted = art.context_frames.clone();
            sorted.sort_by_key(|c| c.kind);
            put_uleb(b, sorted.len() as u64);
            for ctx in &sorted {
                put_context_frames_snap(b, ctx);
            }
        });
    }

    // Section 12 — Optional incremental delta parent reference (root depth only, `#3314`).
    if depth == 0 {
        if let Some(db) = art.delta_base {
            put_section(&mut out, TAG_DELTA_BASE, |b| {
                b.extend_from_slice(&db.parent_digest);
                put_uleb(b, u64::from(db.chain_depth));
            });
        }
    }

    // Section 13 — Cut-internal exclusive passive `DomainWorld`s (root depth only, `#3373`, `#3375`).
    if depth == 0 && !art.passive_domains.is_empty() {
        put_section(&mut out, TAG_PASSIVE_DOMAINS, |b| {
            put_uleb(b, art.passive_domains.len() as u64);
            for pd in &art.passive_domains {
                b.push(pd.policy);
                let inner = encode_at(&pd.artifact, depth + 1);
                put_bytes(b, &inner);
                match &pd.module_ir {
                    Some(ir) => {
                        b.push(1);
                        put_bytes(b, ir);
                    }
                    None => b.push(0),
                }
            }
        });
    }

    // Section 14 — Cut-internal `self.svc_notify` doorbell (`TAG_SVC_NOTIFY`, `#3374`).
    if let Some(ref sn) = art.svc_notify {
        put_section(&mut out, TAG_SVC_NOTIFY, |b| {
            put_uleb(b, u64::from(sn.region_idx));
            put_uleb(b, u64::from(sn.off));
            put_u64(b, sn.badge);
        });
    }

    // Section 15 — Unread queued cut-internal `LiveOffer` RPCs in FIFO order (`#3374`).
    if !art.pending_svc_reqs.is_empty() {
        put_section(&mut out, TAG_PENDING_SVC_REQS, |b| {
            put_uleb(b, art.pending_svc_reqs.len() as u64);
            for req in &art.pending_svc_reqs {
                put_uleb(b, req.call_id);
                put_uleb(b, u64::from(req.export_idx));
                put_uleb(b, u64::from(req.op));
                match req.caller_domain_idx {
                    None => b.push(0),
                    Some(c) => {
                        b.push(1);
                        put_uleb(b, u64::from(c));
                    }
                }
                put_uleb(b, req.args.len() as u64);
                for &arg in &req.args {
                    put_i64(b, arg);
                }
            }
        });
    }

    // Section 16 — Caller-side in-flight cut-internal `LiveOffer` links (`#3374`).
    if !art.pending_calls.is_empty() {
        put_section(&mut out, TAG_PENDING_CALLS, |b| {
            let mut sorted = art.pending_calls.clone();
            sorted.sort_by_key(|pc| pc.ctx_kind);
            put_uleb(b, sorted.len() as u64);
            for pc in &sorted {
                put_context_frames_kind(b, pc.ctx_kind);
                put_uleb(b, u64::from(pc.target_domain_idx));
                put_uleb(b, pc.call_id);
                match &pc.settled_reply {
                    None => b.push(0),
                    Some(SettledSvcReplySnap::Ok(vals)) => {
                        b.push(1);
                        put_uleb(b, vals.len() as u64);
                        for &v in vals {
                            put_i64(b, v);
                        }
                    }
                    Some(SettledSvcReplySnap::Err(e)) => {
                        b.push(2);
                        put_i64(b, *e);
                    }
                    Some(SettledSvcReplySnap::Trapped(code)) => {
                        b.push(3);
                        put_i64(b, *code);
                    }
                }
            }
        });
    }

    // Section 17 — Caller-side parked cut-internal passive-offer frames (`#3374`, `#3375`).
    if !art.pending_passive.is_empty() {
        put_section(&mut out, TAG_PENDING_PASSIVE, |b| {
            let mut sorted = art.pending_passive.clone();
            sorted.sort_by_key(|pa| pa.caller_ctx_kind);
            put_uleb(b, sorted.len() as u64);
            for pa in &sorted {
                put_context_frames_kind(b, pa.caller_ctx_kind);
                put_uleb(b, u64::from(pa.target_domain_idx));
                put_context_frames_snap(b, &pa.frames);
            }
        });
    }

    // Section 18 — Uncommitted `PROT_NONE` VA reservations (`#3444`).
    if !art.va_reservations.is_empty() {
        put_section(&mut out, TAG_VA_RESERVATIONS, |b| {
            let mut sorted = art.va_reservations.clone();
            sorted.sort_by_key(|r| r.start);
            put_uleb(b, sorted.len() as u64);
            for r in &sorted {
                put_uleb(b, r.start);
                put_uleb(b, r.len);
            }
        });
    }

    // Section 19 — Cut-internal `self.fiber_notify` doorbell (`TAG_FIBER_NOTIFY`, `#2497`).
    if let Some(ref fn_snap) = art.fiber_notify {
        put_section(&mut out, TAG_FIBER_NOTIFY, |b| {
            put_uleb(b, u64::from(fn_snap.region_idx));
            put_uleb(b, u64::from(fn_snap.off));
            put_u64(b, fn_snap.badge);
        });
    }

    // Section 20 — §2.2 demand-pager binding on a paged §14 child (`TAG_DEMAND_PAGER`, `#2489`).
    if let Some(dp) = art.demand_pager {
        put_section(&mut out, TAG_DEMAND_PAGER, |b| {
            put_uleb(b, u64::from(dp.pager_export));
            put_uleb(b, dp.demand_limit);
        });
    }

    out
}

#[inline]
fn valtype_to_u8(t: temen_ir::ValType) -> u8 {
    use temen_ir::ValType;
    match t {
        ValType::I32 => 0,
        ValType::I64 => 1,
        ValType::F32 => 2,
        ValType::F64 => 3,
        ValType::V128 => 4,
        ValType::Ref => 5,
        ValType::Cap => 6,
    }
}

#[inline]
fn u8_to_valtype(b: u8) -> Result<temen_ir::ValType, RuntimeSnapshotError> {
    use temen_ir::ValType;
    match b {
        0 => Ok(ValType::I32),
        1 => Ok(ValType::I64),
        2 => Ok(ValType::F32),
        3 => Ok(ValType::F64),
        4 => Ok(ValType::V128),
        5 => Ok(ValType::Ref),
        6 => Ok(ValType::Cap),
        _ => Err(RuntimeSnapshotError::Malformed("unknown offer ValType")),
    }
}

/// Strictly decode and validate an untrusted self-contained `FORMAT_VERSION = 65`
/// [`RuntimeArtifact`]. Fails closed with [`RuntimeSnapshotError::DeltaRequiresParent`] if passed
/// an incremental delta artifact without resolving its parent chain (`#3314`).
pub fn decode_runtime_artifact(bytes: &[u8]) -> Result<RuntimeArtifact, RuntimeSnapshotError> {
    let art = decode_runtime_artifact_or_delta(bytes)?;
    if let Some(db) = art.delta_base {
        return Err(RuntimeSnapshotError::DeltaRequiresParent(Box::new(
            db.parent_digest,
        )));
    }
    Ok(art)
}

/// Strictly decode and validate either a self-contained [`RuntimeArtifact`] or an incremental
/// delta artifact carrying `TAG_DELTA_BASE` (`#3314`).
pub fn decode_runtime_artifact_or_delta(
    bytes: &[u8],
) -> Result<RuntimeArtifact, RuntimeSnapshotError> {
    let art = decode_at(bytes, 0)?;
    validate_root_artifact(&art)?;
    Ok(art)
}

fn validate_root_artifact(art: &RuntimeArtifact) -> Result<(), RuntimeSnapshotError> {
    use std::collections::BTreeMap;

    let active_domain_count = count_cut_domains(art)?;
    let passive_count = u32::try_from(art.passive_domains.len())
        .map_err(|_| RuntimeSnapshotError::Malformed("passive domain count overflow"))?;
    let total_domain_count = active_domain_count
        .checked_add(passive_count)
        .ok_or(RuntimeSnapshotError::Malformed("cut domain count overflow"))?;
    let mut cursor = 0u32;
    let mut server_open_rpcs: BTreeMap<(u32, u64), u32> = BTreeMap::new();
    let mut caller_pending_rpcs: BTreeMap<(u32, u64), u32> = BTreeMap::new();
    validate_cut_refs(
        art,
        &art.regions,
        &art.budgets,
        active_domain_count,
        total_domain_count,
        false,
        Some(&mut cursor),
        &mut server_open_rpcs,
        &mut caller_pending_rpcs,
    )?;
    if server_open_rpcs != caller_pending_rpcs {
        return Err(RuntimeSnapshotError::Malformed(
            "in-flight live offer RPC caller/server mismatch",
        ));
    }
    for pd in &art.passive_domains {
        if pd.artifact.has_frames()
            || !pd.artifact.threads.is_empty()
            || !pd.artifact.fibers.is_empty()
            || !pd.artifact.serve_handlers.is_empty()
            || !pd.artifact.detached_children.is_empty()
            || !pd.artifact.twins.is_empty()
            || pd.artifact.svc_notify.is_some()
            || !pd.artifact.pending_svc_reqs.is_empty()
            || !pd.artifact.pending_calls.is_empty()
            || !pd.artifact.pending_passive.is_empty()
        {
            return Err(RuntimeSnapshotError::Malformed(
                "passive domain artifact is not idle",
            ));
        }
        let mut pd_server = BTreeMap::new();
        let mut pd_caller = BTreeMap::new();
        validate_cut_refs(
            &pd.artifact,
            &art.regions,
            &art.budgets,
            active_domain_count,
            total_domain_count,
            true,
            None,
            &mut pd_server,
            &mut pd_caller,
        )?;
    }
    Ok(())
}

fn decode_at(bytes: &[u8], depth: usize) -> Result<RuntimeArtifact, RuntimeSnapshotError> {
    use std::collections::BTreeSet;

    if depth > MAX_DETACHED_DEPTH {
        return Err(RuntimeSnapshotError::DepthExceeded);
    }
    let (hdr, payload) = wire::read_header(bytes).map_err(|e| match e {
        wire::HeaderError::Truncated => RuntimeSnapshotError::Truncated,
        wire::HeaderError::BadMagic => RuntimeSnapshotError::BadMagic,
    })?;
    if hdr.kind != wire::KIND_SNAPSHOT {
        return Err(RuntimeSnapshotError::BadMagic);
    }
    if hdr.version != FORMAT_VERSION {
        return Err(RuntimeSnapshotError::UnsupportedVersion(hdr.version));
    }
    if hdr.flags != RUNTIME_HEADER_FLAGS {
        return Err(RuntimeSnapshotError::Malformed("unexpected snapshot flags"));
    }

    let mut r = Reader::new(payload);
    let mut prev_tag: Option<u64> = None;
    let mut header_seen = false;

    let mut module_digest = [0u8; 32];
    let mut reserved_log2 = 0u8;
    let mut mapped_bytes = 0u64;
    let mut root_tls = 0i64;
    let mut attestation = 1i32;
    let mut pages = Vec::new();
    let mut threads = Vec::new();
    let mut fibers = Vec::new();
    let mut serve_handlers = Vec::new();
    let mut budgets = Vec::new();
    let mut regions = Vec::new();
    let mut pipes = Vec::new();
    let mut detached_children = Vec::new();
    let mut twins = Vec::new();
    let mut handles = Vec::new();
    let mut jit_table_log2 = 0u8;
    let mut jit_tables = Vec::new();
    let mut host_caps = Vec::new();
    let mut context_frames = Vec::new();
    let mut delta_base: Option<DeltaBaseSnap> = None;
    let mut passive_domains = Vec::new();
    let mut svc_notify: Option<SvcNotifySnap> = None;
    let mut pending_svc_reqs = Vec::new();
    let mut pending_calls = Vec::new();
    let mut pending_passive = Vec::new();
    let mut va_reservations = Vec::new();
    let mut fiber_notify: Option<SvcNotifySnap> = None;
    let mut demand_pager: Option<DemandPagerSnap> = None;

    while !r.at_end() {
        let tag = r.uleb()?;
        if tag > TAG_DEMAND_PAGER || prev_tag.is_some_and(|p| tag <= p) {
            return Err(RuntimeSnapshotError::Malformed(
                "unknown or non-ascending section tag",
            ));
        }
        prev_tag = Some(tag);
        let body = r.bytes()?;
        let mut sr = Reader::new(body);

        match tag {
            TAG_HEADER => {
                module_digest.copy_from_slice(sr.take(32)?);
                reserved_log2 = sr.u8()?;
                if reserved_log2 > 56 {
                    return Err(RuntimeSnapshotError::Malformed("reserved_log2 > 56"));
                }
                mapped_bytes = sr.uleb()?;
                if mapped_bytes > 0 && mapped_bytes > (1u64 << reserved_log2) {
                    return Err(RuntimeSnapshotError::Malformed(
                        "mapped_bytes exceeds 1 << reserved_log2",
                    ));
                }
                root_tls = sr.i64_le()?;
                let att_bytes = sr.take(4)?;
                attestation =
                    i32::from_le_bytes([att_bytes[0], att_bytes[1], att_bytes[2], att_bytes[3]]);
                sr.expect_end()?;
                header_seen = true;
            }
            TAG_PAGES => {
                if !header_seen {
                    return Err(RuntimeSnapshotError::Malformed("pages before header"));
                }
                let count = sr.count(2)?;
                let max_pages = mapped_bytes.div_ceil(PAGE as u64);
                let mut prev_page: Option<u64> = None;
                for _ in 0..count {
                    let page_idx = sr.uleb()?;
                    if prev_page.is_some_and(|p| page_idx <= p) {
                        return Err(RuntimeSnapshotError::Malformed("non-ascending page_idx"));
                    }
                    if page_idx >= max_pages || page_idx.checked_mul(PAGE as u64).is_none() {
                        return Err(RuntimeSnapshotError::Malformed(
                            "page_idx past mapped_bytes",
                        ));
                    }
                    prev_page = Some(page_idx);
                    let tag_b = sr.u8()?;
                    let has_bytes = tag_b & PAGE_HAS_BYTES != 0;
                    let kind = tag_b & !PAGE_HAS_BYTES;
                    let state = match kind {
                        PAGE_RW => {
                            if has_bytes {
                                let raw = sr.take(PAGE)?;
                                if raw.iter().all(|&x| x == 0) {
                                    return Err(RuntimeSnapshotError::Malformed(
                                        "non-canonical all-zero inline page",
                                    ));
                                }
                                PageSnapState::ReadWrite(Some(raw.to_vec()))
                            } else {
                                PageSnapState::ReadWrite(None)
                            }
                        }
                        PAGE_RO => {
                            if has_bytes {
                                let raw = sr.take(PAGE)?;
                                if raw.iter().all(|&x| x == 0) {
                                    return Err(RuntimeSnapshotError::Malformed(
                                        "non-canonical all-zero inline page",
                                    ));
                                }
                                PageSnapState::ReadOnly(Some(raw.to_vec()))
                            } else {
                                PageSnapState::ReadOnly(None)
                            }
                        }
                        PAGE_UNMAPPED => {
                            if has_bytes {
                                return Err(RuntimeSnapshotError::Malformed(
                                    "unmapped page carries bytes",
                                ));
                            }
                            PageSnapState::Unmapped
                        }
                        PAGE_BACKED => {
                            if has_bytes {
                                return Err(RuntimeSnapshotError::Malformed(
                                    "backed page carries inline bytes",
                                ));
                            }
                            let region_idx = sr.u32_uleb()?;
                            let offset = sr.uleb()?;
                            let w = sr.u8()?;
                            if w > 1 {
                                return Err(RuntimeSnapshotError::Malformed("bad writable bit"));
                            }
                            PageSnapState::Backed {
                                region_idx,
                                offset,
                                writable: w != 0,
                            }
                        }
                        _ => return Err(RuntimeSnapshotError::Malformed("unknown page prot tag")),
                    };
                    pages.push(PageSnap { page_idx, state });
                }
                sr.expect_end()?;
            }
            TAG_CONTEXTS => {
                let mut seen_thread_ids: BTreeSet<u32> = BTreeSet::new();
                let mut seen_fiber_slots: BTreeSet<u32> = BTreeSet::new();
                let mut seen_tickets: BTreeSet<u64> = BTreeSet::new();

                let nthreads = sr.count(27)?;
                for _ in 0..nthreads {
                    let ctx_id = sr.u32_uleb()?;
                    let entry_func = sr.u32_uleb()?;
                    let arg = sr.i64_le()?;
                    let arg1 = sr.i64_le()?;
                    let tls = sr.i64_le()?;
                    let completed = sr.completed_exit()?;
                    if !seen_thread_ids.insert(ctx_id) {
                        return Err(RuntimeSnapshotError::Malformed("duplicate thread ctx_id"));
                    }
                    threads.push(ThreadSnap {
                        ctx_id,
                        entry_func,
                        arg,
                        arg1,
                        tls,
                        completed,
                    });
                }
                let nfibers = sr.count(20)?;
                for _ in 0..nfibers {
                    let slot = sr.u32_uleb()?;
                    let gen = sr.u32_uleb()?;
                    let entry_func = sr.u32_uleb()?;
                    let arg0 = sr.i64_le()?;
                    let tls = sr.i64_le()?;
                    let c = sr.u8()?;
                    if c > 1 {
                        return Err(RuntimeSnapshotError::Malformed("bad fiber consumed bit"));
                    }
                    if slot >= MAX_FIBER_SLOTS {
                        return Err(RuntimeSnapshotError::Malformed(
                            "fiber slot exceeds MAX_FIBER_SLOTS",
                        ));
                    }
                    if !seen_fiber_slots.insert(slot) {
                        return Err(RuntimeSnapshotError::Malformed("duplicate fiber slot"));
                    }
                    fibers.push(FiberSnap {
                        slot,
                        gen,
                        entry_func,
                        arg0,
                        tls,
                        consumed: c != 0,
                    });
                }
                let nhandlers = sr.count(14)?;
                for _ in 0..nhandlers {
                    let ticket = sr.uleb()?;
                    if ticket == 0 {
                        return Err(RuntimeSnapshotError::Malformed("zero serve_handler ticket"));
                    }
                    let func_idx = sr.u32_uleb()?;
                    let tls = sr.i64_le()?;
                    let export_idx = sr.u32_uleb()?;
                    let op = sr.u32_uleb()?;
                    let caller_domain_idx = match sr.u8()? {
                        0 => None,
                        1 => Some(sr.u32_uleb()?),
                        _ => {
                            return Err(RuntimeSnapshotError::Malformed(
                                "bad serve_handler caller_domain flag",
                            ));
                        }
                    };
                    let replied = match sr.u8()? {
                        0 => false,
                        1 => true,
                        _ => {
                            return Err(RuntimeSnapshotError::Malformed(
                                "bad serve_handler replied flag",
                            ));
                        }
                    };
                    if !seen_tickets.insert(ticket) {
                        return Err(RuntimeSnapshotError::Malformed(
                            "duplicate serve_handler ticket",
                        ));
                    }
                    serve_handlers.push(ServeHandlerSnap {
                        ticket,
                        func_idx,
                        tls,
                        export_idx,
                        op,
                        caller_domain_idx,
                        replied,
                    });
                }
                if nthreads == 0 && nfibers == 0 && nhandlers == 0 {
                    return Err(RuntimeSnapshotError::Malformed("empty contexts section"));
                }
                sr.expect_end()?;
            }
            TAG_BUDGETS => {
                if depth != 0 {
                    return Err(RuntimeSnapshotError::Malformed("budgets at depth > 0"));
                }
                let n = sr.count(10)?;
                if n == 0 {
                    return Err(RuntimeSnapshotError::Malformed("empty budgets section"));
                }
                for idx in 0..n {
                    let id = sr.u32_uleb()?;
                    let parent = match sr.u8()? {
                        0 => None,
                        1 => Some(sr.u32_uleb()?),
                        _ => return Err(RuntimeSnapshotError::Malformed("bad budget parent flag")),
                    };
                    if id as usize != idx {
                        return Err(RuntimeSnapshotError::Malformed(
                            "non-contiguous budget node id",
                        ));
                    }
                    if idx == 0 {
                        if parent.is_some() {
                            return Err(RuntimeSnapshotError::Malformed(
                                "root budget node must have no parent",
                            ));
                        }
                    } else if parent.is_none_or(|p| p >= id) {
                        return Err(RuntimeSnapshotError::Malformed(
                            "budget node parent out of order",
                        ));
                    }
                    budgets.push(BudgetNodeSnap {
                        id,
                        parent,
                        mem_cap: sr.uleb()?,
                        mem_used: sr.uleb()?,
                        channel_cap: sr.uleb()?,
                        channel_used: sr.uleb()?,
                        spawn_cap: sr.u32_uleb()?,
                        spawn_used: sr.u32_uleb()?,
                        fuel_cap: sr.uleb()?,
                        fuel_used: sr.uleb()?,
                        lane_cap: sr.u32_uleb()?,
                    });
                }
                sr.expect_end()?;
            }
            TAG_REGIONS => {
                if depth != 0 {
                    return Err(RuntimeSnapshotError::Malformed("regions at depth > 0"));
                }
                let n = sr.count(3)?;
                if n == 0 {
                    return Err(RuntimeSnapshotError::Malformed("empty regions section"));
                }
                for _ in 0..n {
                    let id = sr.uleb()?;
                    let bytes = sr.bytes()?.to_vec();
                    let sealed_write = match sr.u8()? {
                        0 => false,
                        1 => true,
                        _ => {
                            return Err(RuntimeSnapshotError::Malformed(
                                "bad region sealed_write flag",
                            ))
                        }
                    };
                    regions.push(RegionSnap {
                        id,
                        bytes,
                        sealed_write,
                    });
                }
                sr.expect_end()?;
            }
            TAG_PIPES => {
                let n = sr.count(4)?;
                if n == 0 {
                    return Err(RuntimeSnapshotError::Malformed("empty pipes section"));
                }
                for _ in 0..n {
                    let id = sr.uleb()?;
                    let cap = sr.u32_uleb()?;
                    let buffered = sr.bytes()?.to_vec();
                    if buffered.len() > cap as usize {
                        return Err(RuntimeSnapshotError::Malformed(
                            "pipe buffered bytes exceed capacity",
                        ));
                    }
                    let flags = sr.u8()?;
                    if flags > 3 {
                        return Err(RuntimeSnapshotError::Malformed("bad pipe flags"));
                    }
                    pipes.push(PipeSnap {
                        id,
                        cap,
                        buffered,
                        read_closed: flags & 1 != 0,
                        write_closed: flags & 2 != 0,
                    });
                }
                sr.expect_end()?;
            }
            TAG_DETACHED => {
                let n = sr.count(13)?;
                if n == 0 {
                    return Err(RuntimeSnapshotError::Malformed("empty detached section"));
                }
                for _ in 0..n {
                    let child_handle = i32::try_from(sr.i64_le()?)
                        .map_err(|_| RuntimeSnapshotError::Malformed("child_handle overflow"))?;
                    let budget_id = sr.u32_uleb()?;
                    let entry_func = sr.u32_uleb()?;
                    let completed = sr.completed_exit()?;
                    let artifact = match sr.u8()? {
                        0 => None,
                        1 => {
                            let sub = sr.bytes()?;
                            Some(Box::new(decode_at(sub, depth + 1)?))
                        }
                        _ => {
                            return Err(RuntimeSnapshotError::Malformed(
                                "bad detached artifact flag",
                            ))
                        }
                    };
                    let module_ir = match sr.u8()? {
                        0 => None,
                        1 => Some(sr.bytes()?.to_vec()),
                        _ => {
                            return Err(RuntimeSnapshotError::Malformed(
                                "bad detached module_ir flag",
                            ))
                        }
                    };
                    if completed.is_some() == artifact.is_some() {
                        return Err(RuntimeSnapshotError::Malformed(
                            "detached child must be either completed or carry an artifact",
                        ));
                    }
                    if completed.is_some() && module_ir.is_some() {
                        return Err(RuntimeSnapshotError::Malformed(
                            "completed detached child carries module_ir",
                        ));
                    }
                    detached_children.push(DetachedChildSnap {
                        child_handle,
                        budget_id,
                        entry_func,
                        completed,
                        artifact,
                        module_ir,
                    });
                }
                sr.expect_end()?;
            }
            TAG_TWINS => {
                let n = sr.count(11)?;
                if n == 0 {
                    return Err(RuntimeSnapshotError::Malformed("empty twins section"));
                }
                for _ in 0..n {
                    let pid = i32::try_from(sr.i64_le()?)
                        .map_err(|_| RuntimeSnapshotError::Malformed("twin pid overflow"))?;
                    let entry_func = sr.u32_uleb()?;
                    let sub = sr.bytes()?;
                    let artifact = Box::new(decode_at(sub, depth + 1)?);
                    let module_ir = match sr.u8()? {
                        0 => None,
                        1 => Some(sr.bytes()?.to_vec()),
                        _ => {
                            return Err(RuntimeSnapshotError::Malformed("bad twin module_ir flag"))
                        }
                    };
                    twins.push(TwinSnap {
                        pid,
                        entry_func,
                        artifact,
                        module_ir,
                    });
                }
                sr.expect_end()?;
            }
            TAG_HANDLES => {
                let n = sr.count(3)?;
                if n == 0 {
                    return Err(RuntimeSnapshotError::Malformed("empty handles section"));
                }
                let mut seen_handles: BTreeSet<i32> = BTreeSet::new();
                for _ in 0..n {
                    let raw_handle = sr.u32_uleb()?;
                    let handle = i32::try_from(raw_handle).map_err(|_| {
                        RuntimeSnapshotError::Malformed("durable handle exceeds i32::MAX")
                    })?;
                    if !seen_handles.insert(handle) {
                        return Err(RuntimeSnapshotError::Malformed("duplicate durable handle"));
                    }
                    let has_name = sr.u8()?;
                    let name = match has_name {
                        0 => None,
                        1 => {
                            let raw = sr.bytes()?;
                            let s = core::str::from_utf8(raw).map_err(|_| {
                                RuntimeSnapshotError::Malformed("non-utf8 handle name")
                            })?;
                            Some(s.to_string())
                        }
                        _ => return Err(RuntimeSnapshotError::Malformed("bad handle name flag")),
                    };
                    let kind_tag = sr.u8()?;
                    let kind = match kind_tag {
                        HANDLE_ADDRESS_SPACE => DurableHandleKind::AddressSpace {
                            base: sr.uleb()?,
                            size: sr.uleb()?,
                        },
                        HANDLE_SHARED_REGION => {
                            let region_idx = sr.u32_uleb()?;
                            let writable = match sr.u8()? {
                                0 => false,
                                1 => true,
                                _ => {
                                    return Err(RuntimeSnapshotError::Malformed(
                                        "bad shared region writable flag",
                                    ))
                                }
                            };
                            DurableHandleKind::SharedRegion {
                                region_idx,
                                writable,
                            }
                        }
                        HANDLE_REGION_POST => {
                            let region_idx = sr.u32_uleb()?;
                            let off = sr.u32_uleb()?;
                            let badge = sr.u64_le()?;
                            if badge == 0 || !off.is_multiple_of(8) {
                                return Err(RuntimeSnapshotError::Malformed("invalid region post"));
                            }
                            DurableHandleKind::RegionPost {
                                region_idx,
                                off,
                                badge,
                            }
                        }
                        HANDLE_FREEZE_AUTHORITY => DurableHandleKind::FreezeAuthority,
                        HANDLE_BUDGET => DurableHandleKind::Budget {
                            budget_id: sr.u32_uleb()?,
                        },
                        HANDLE_PIPE_END => {
                            let pipe_idx = sr.u32_uleb()?;
                            let is_write = match sr.u8()? {
                                0 => false,
                                1 => true,
                                _ => {
                                    return Err(RuntimeSnapshotError::Malformed(
                                        "bad pipe end flag",
                                    ));
                                }
                            };
                            DurableHandleKind::PipeEnd { pipe_idx, is_write }
                        }
                        HANDLE_JIT => DurableHandleKind::Jit {
                            table_idx: sr.u32_uleb()?,
                        },
                        HANDLE_JIT_CODE => DurableHandleKind::JitCode {
                            table_idx: sr.u32_uleb()?,
                            unit_idx: sr.u32_uleb()?,
                        },
                        HANDLE_COMPILED_LIBRARY => {
                            let mut digest = [0u8; 32];
                            digest.copy_from_slice(sr.take(32)?);
                            DurableHandleKind::CompiledLibrary { digest }
                        }
                        HANDLE_LINKED_PROGRAM => {
                            let mut digest = [0u8; 32];
                            digest.copy_from_slice(sr.take(32)?);
                            DurableHandleKind::LinkedProgram { digest }
                        }
                        HANDLE_EXTERNAL_OFFER | HANDLE_LIVE_OFFER | HANDLE_REVOKED_OFFER => {
                            decode_offer_handle_kind(kind_tag, &mut sr)?
                        }
                        HANDLE_MODULE_LOADER => DurableHandleKind::ModuleLoader,
                        HANDLE_MODULE => {
                            let mut digest = [0u8; 32];
                            digest.copy_from_slice(sr.take(32)?);
                            let module_ir = match sr.u8()? {
                                0 => None,
                                1 => {
                                    let len = sr.usize_uleb()?;
                                    if len == 0 || len > 16 * 1024 * 1024 {
                                        return Err(RuntimeSnapshotError::Malformed(
                                            "module handle module_ir length out of range",
                                        ));
                                    }
                                    Some(sr.take(len)?.to_vec())
                                }
                                _ => {
                                    return Err(RuntimeSnapshotError::Malformed(
                                        "bad module handle ir flag",
                                    ));
                                }
                            };
                            DurableHandleKind::Module { digest, module_ir }
                        }
                        HANDLE_SPENT => DurableHandleKind::Spent,
                        _ => return Err(RuntimeSnapshotError::Malformed("unknown handle kind")),
                    };
                    handles.push(DurableHandleSnap { handle, name, kind });
                }
                sr.expect_end()?;
            }
            TAG_JIT => {
                jit_table_log2 = sr.u8()?;
                if jit_table_log2 > temen_ir::MAX_TABLE_LOG2 {
                    return Err(RuntimeSnapshotError::Malformed(
                        "jit_table_log2 exceeds MAX_TABLE_LOG2",
                    ));
                }
                let ntables = sr.count(6)?;
                if jit_table_log2 == 0 && ntables == 0 {
                    return Err(RuntimeSnapshotError::Malformed("empty jit section"));
                }
                for _ in 0..ntables {
                    let mem_log2 = match sr.u8()? {
                        0 => None,
                        1 => {
                            let m = sr.u8()?;
                            if m > 56 {
                                return Err(RuntimeSnapshotError::Malformed("jit mem_log2 > 56"));
                            }
                            Some(m)
                        }
                        _ => return Err(RuntimeSnapshotError::Malformed("bad jit mem_log2 flag")),
                    };
                    let units_left = sr.u32_uleb()?;
                    let bytes_left = sr.uleb()?;
                    let durable_mode = sr.u8()?;
                    if durable_mode > 2 {
                        return Err(RuntimeSnapshotError::Malformed("bad jit durable_mode"));
                    }
                    let nunits = sr.count(2)?;
                    let mut units = Vec::with_capacity(nunits.min(1024));
                    for _ in 0..nunits {
                        let unit_ir = sr.bytes()?.to_vec();
                        let ref_slots = match sr.u8()? {
                            0 => None,
                            1 => {
                                let nslots = sr.count(1)?;
                                let mut slots = Vec::with_capacity(nslots.min(1024));
                                for _ in 0..nslots {
                                    slots.push(sr.u32_uleb()?);
                                }
                                Some(slots)
                            }
                            _ => {
                                return Err(RuntimeSnapshotError::Malformed(
                                    "bad jit ref_slots flag",
                                ));
                            }
                        };
                        units.push(JitUnitSnap { unit_ir, ref_slots });
                    }
                    let ninstalled = sr.count(2)?;
                    let mut installed = Vec::with_capacity(ninstalled.min(1024));
                    let mut prev_slot: Option<u32> = None;
                    for _ in 0..ninstalled {
                        let slot = sr.u32_uleb()?;
                        if prev_slot.is_some_and(|p| slot <= p) {
                            return Err(RuntimeSnapshotError::Malformed(
                                "non-ascending jit installed slot",
                            ));
                        }
                        prev_slot = Some(slot);
                        let unit_idx = sr.u32_uleb()?;
                        if (unit_idx as usize) >= units.len() {
                            return Err(RuntimeSnapshotError::Malformed(
                                "jit installed unit_idx out of range",
                            ));
                        }
                        installed.push((slot, unit_idx));
                    }
                    let nlive_refs = sr.count(2)?;
                    let mut live_ref_slots = Vec::with_capacity(nlive_refs.min(1024));
                    let mut prev_ref_slot: Option<u32> = None;
                    for _ in 0..nlive_refs {
                        let slot = sr.u32_uleb()?;
                        if prev_ref_slot.is_some_and(|p| slot <= p) {
                            return Err(RuntimeSnapshotError::Malformed(
                                "non-ascending jit live_ref_slots slot",
                            ));
                        }
                        prev_ref_slot = Some(slot);
                        let unit_idx = sr.u32_uleb()?;
                        if (unit_idx as usize) >= units.len() {
                            return Err(RuntimeSnapshotError::Malformed(
                                "jit live_ref_slots unit_idx out of range",
                            ));
                        }
                        live_ref_slots.push((slot, unit_idx));
                    }
                    jit_tables.push(JitTableSnap {
                        mem_log2,
                        units_left,
                        bytes_left,
                        durable_mode,
                        units,
                        installed,
                        live_ref_slots,
                    });
                }
                sr.expect_end()?;
            }
            TAG_HOST_CAPS => {
                let n = sr.count(2)?;
                if n == 0 {
                    return Err(RuntimeSnapshotError::Malformed("empty host_caps section"));
                }
                for _ in 0..n {
                    let name_bytes = sr.bytes()?;
                    let name = core::str::from_utf8(name_bytes)
                        .map_err(|_| RuntimeSnapshotError::Malformed("host_cap name not UTF-8"))?
                        .to_string();
                    let state = sr.bytes()?.to_vec();
                    host_caps.push((name, state));
                }
                sr.expect_end()?;
            }
            TAG_FRAMES => {
                context_frames = decode_frames_section(&mut sr)?;
            }
            TAG_DELTA_BASE => {
                if !header_seen {
                    return Err(RuntimeSnapshotError::Malformed("delta_base before header"));
                }
                if depth > 0 {
                    return Err(RuntimeSnapshotError::Malformed(
                        "delta_base in nested child",
                    ));
                }
                let mut parent_digest = [0u8; 32];
                parent_digest.copy_from_slice(sr.take(32)?);
                let chain_depth = sr.u32_uleb()?;
                if chain_depth == 0 || chain_depth > MAX_DELTA_CHAIN_DEPTH {
                    return Err(RuntimeSnapshotError::Malformed("invalid delta chain_depth"));
                }
                sr.expect_end()?;
                delta_base = Some(DeltaBaseSnap {
                    parent_digest,
                    chain_depth,
                });
            }
            TAG_PASSIVE_DOMAINS => {
                if !header_seen {
                    return Err(RuntimeSnapshotError::Malformed(
                        "passive_domains before header",
                    ));
                }
                if depth > 0 {
                    return Err(RuntimeSnapshotError::Malformed(
                        "passive_domains in nested child",
                    ));
                }
                passive_domains = decode_passive_domains_section(&mut sr, depth)?;
            }
            TAG_SVC_NOTIFY => {
                if !header_seen {
                    return Err(RuntimeSnapshotError::Malformed("svc_notify before header"));
                }
                svc_notify = Some(decode_svc_notify_section(&mut sr)?);
            }
            TAG_PENDING_SVC_REQS => {
                if !header_seen {
                    return Err(RuntimeSnapshotError::Malformed(
                        "pending_svc_reqs before header",
                    ));
                }
                pending_svc_reqs = decode_pending_svc_reqs_section(&mut sr)?;
            }
            TAG_PENDING_CALLS => {
                if !header_seen {
                    return Err(RuntimeSnapshotError::Malformed(
                        "pending_calls before header",
                    ));
                }
                pending_calls = decode_pending_calls_section(&mut sr)?;
            }
            TAG_PENDING_PASSIVE => {
                if !header_seen {
                    return Err(RuntimeSnapshotError::Malformed(
                        "pending_passive before header",
                    ));
                }
                pending_passive = decode_pending_passive_section(&mut sr)?;
            }
            TAG_VA_RESERVATIONS => {
                if !header_seen {
                    return Err(RuntimeSnapshotError::Malformed(
                        "va_reservations before header",
                    ));
                }
                va_reservations = decode_va_reservations_section(&mut sr, reserved_log2)?;
            }
            TAG_FIBER_NOTIFY => {
                if !header_seen {
                    return Err(RuntimeSnapshotError::Malformed(
                        "fiber_notify before header",
                    ));
                }
                fiber_notify = Some(decode_svc_notify_section(&mut sr)?);
            }
            TAG_DEMAND_PAGER => {
                if !header_seen {
                    return Err(RuntimeSnapshotError::Malformed(
                        "demand_pager before header",
                    ));
                }
                let pager_export = u32::try_from(sr.uleb()?)
                    .map_err(|_| RuntimeSnapshotError::Malformed("pager_export overflow"))?;
                let demand_limit = sr.uleb()?;
                if !sr.at_end() || demand_limit == 0 {
                    return Err(RuntimeSnapshotError::Malformed(
                        "malformed demand_pager section",
                    ));
                }
                demand_pager = Some(DemandPagerSnap {
                    pager_export,
                    demand_limit,
                });
            }
            _ => unreachable!(),
        }
    }

    if !header_seen {
        return Err(RuntimeSnapshotError::Malformed("missing header section"));
    }

    // Cross-check `TAG_CONTEXTS` against `TAG_FRAMES`:
    // Every `ContextFramesSnap` must name a live context, and every live thread, fiber, and
    // serve_handler must carry a matching `ContextFramesSnap` (`#3319`).
    let mut frame_kinds: BTreeSet<ContextFramesKind> = BTreeSet::new();
    for cf in &context_frames {
        frame_kinds.insert(cf.kind);
        match cf.kind {
            ContextFramesKind::Root => {}
            ContextFramesKind::Thread(id) => {
                if !threads
                    .iter()
                    .any(|t| t.ctx_id == id && t.completed.is_none())
                {
                    return Err(RuntimeSnapshotError::Malformed(
                        "context_frames thread does not match a live thread",
                    ));
                }
            }
            ContextFramesKind::Fiber(slot) => {
                if !fibers.iter().any(|f| f.slot == slot) {
                    return Err(RuntimeSnapshotError::Malformed(
                        "context_frames fiber does not match a live fiber",
                    ));
                }
            }
            ContextFramesKind::ServeHandler(ticket) => {
                if !serve_handlers.iter().any(|h| h.ticket == ticket) {
                    return Err(RuntimeSnapshotError::Malformed(
                        "context_frames serve_handler does not match a live handler",
                    ));
                }
            }
        }
    }
    for t in &threads {
        if t.completed.is_none() && !frame_kinds.contains(&ContextFramesKind::Thread(t.ctx_id)) {
            return Err(RuntimeSnapshotError::Malformed(
                "live thread missing context_frames",
            ));
        }
    }
    for f in &fibers {
        if !frame_kinds.contains(&ContextFramesKind::Fiber(f.slot)) {
            return Err(RuntimeSnapshotError::Malformed(
                "live fiber missing context_frames",
            ));
        }
    }
    for h in &serve_handlers {
        if !frame_kinds.contains(&ContextFramesKind::ServeHandler(h.ticket)) {
            return Err(RuntimeSnapshotError::Malformed(
                "live serve_handler missing context_frames",
            ));
        }
    }

    // Cross-check domain-local RPC tables (`#3374`, `#3375`):
    // - Queued `pending_svc_reqs` and active `serve_handlers` must have disjoint `call_id`s.
    // - Every `pending_calls` and `pending_passive` entry must reference a live captured context,
    //   and a context cannot be simultaneously parked in both `pending_calls` and `pending_passive`.
    if !pending_svc_reqs.is_empty() && !serve_handlers.is_empty() {
        let mut active_ids: BTreeSet<u64> = BTreeSet::new();
        for h in &serve_handlers {
            active_ids.insert(h.ticket);
        }
        for req in &pending_svc_reqs {
            if active_ids.contains(&req.call_id) {
                return Err(RuntimeSnapshotError::Malformed(
                    "pending_svc_req call_id collides with active serve_handler",
                ));
            }
        }
    }
    let mut parked_call_ctxs: BTreeSet<ContextFramesKind> = BTreeSet::new();
    for pc in &pending_calls {
        if !frame_kinds.contains(&pc.ctx_kind) {
            return Err(RuntimeSnapshotError::Malformed(
                "pending_call ctx_kind does not match a live context",
            ));
        }
        parked_call_ctxs.insert(pc.ctx_kind);
    }
    for pa in &pending_passive {
        if !frame_kinds.contains(&pa.caller_ctx_kind) {
            return Err(RuntimeSnapshotError::Malformed(
                "pending_passive caller_ctx_kind does not match a live context",
            ));
        }
        if parked_call_ctxs.contains(&pa.caller_ctx_kind) {
            return Err(RuntimeSnapshotError::Malformed(
                "context parked in both pending_calls and pending_passive",
            ));
        }
    }

    // Fail closed if any domain-local handle references a missing pipe or JIT table/unit.
    for h in &handles {
        match h.kind {
            DurableHandleKind::PipeEnd { pipe_idx, .. } => {
                if (pipe_idx as usize) >= pipes.len() {
                    return Err(RuntimeSnapshotError::Malformed(
                        "pipe handle pipe_idx out of range",
                    ));
                }
            }
            DurableHandleKind::Jit { table_idx } => {
                if (table_idx as usize) >= jit_tables.len() {
                    return Err(RuntimeSnapshotError::Malformed(
                        "jit handle table_idx out of range",
                    ));
                }
            }
            DurableHandleKind::JitCode {
                table_idx,
                unit_idx,
            } => {
                let Some(tbl) = jit_tables.get(table_idx as usize) else {
                    return Err(RuntimeSnapshotError::Malformed(
                        "jit_code handle table_idx out of range",
                    ));
                };
                if (unit_idx as usize) >= tbl.units.len() {
                    return Err(RuntimeSnapshotError::Malformed(
                        "jit_code handle unit_idx out of range",
                    ));
                }
            }
            _ => {}
        }
    }

    Ok(RuntimeArtifact {
        module_digest,
        reserved_log2,
        mapped_bytes,
        root_tls,
        attestation,
        pages,
        threads,
        fibers,
        serve_handlers,
        budgets,
        regions,
        pipes,
        detached_children,
        twins,
        handles,
        jit_table_log2,
        jit_tables,
        host_caps,
        context_frames,
        delta_base,
        passive_domains,
        svc_notify,
        pending_svc_reqs,
        pending_calls,
        pending_passive,
        va_reservations,
        fiber_notify,
        demand_pager,
    })
}

fn encode_offer_ops(b: &mut Vec<u8>, ops: &[(String, temen_ir::FuncType)]) {
    put_uleb(b, ops.len() as u64);
    for (op_name, ft) in ops {
        put_bytes(b, op_name.as_bytes());
        put_uleb(b, ft.params.len() as u64);
        for &t in &ft.params {
            b.push(valtype_to_u8(t));
        }
        put_uleb(b, ft.results.len() as u64);
        for &t in &ft.results {
            b.push(valtype_to_u8(t));
        }
    }
}

fn decode_offer_ops(
    sr: &mut Reader<'_>,
) -> Result<Vec<(String, temen_ir::FuncType)>, RuntimeSnapshotError> {
    let nops = sr.count(3)?;
    if nops > MAX_OFFER_OPS {
        return Err(RuntimeSnapshotError::Malformed(
            "offer op count exceeds MAX_OFFER_OPS",
        ));
    }
    let mut ops = Vec::with_capacity(nops);
    for _ in 0..nops {
        let raw_name = sr.bytes()?;
        if raw_name.is_empty() || raw_name.len() > MAX_OP_NAME_LEN {
            return Err(RuntimeSnapshotError::Malformed(
                "invalid offer op name length",
            ));
        }
        let op_name = core::str::from_utf8(raw_name)
            .map_err(|_| RuntimeSnapshotError::Malformed("non-utf8 offer op name"))?
            .to_string();
        let nparams = sr.count(1)?;
        if nparams > MAX_OP_SIG_LEN {
            return Err(RuntimeSnapshotError::Malformed(
                "offer op params exceed MAX_OP_SIG_LEN",
            ));
        }
        let mut params = Vec::with_capacity(nparams);
        for _ in 0..nparams {
            params.push(u8_to_valtype(sr.u8()?)?);
        }
        let nresults = sr.count(1)?;
        if nresults > MAX_OP_SIG_LEN {
            return Err(RuntimeSnapshotError::Malformed(
                "offer op results exceed MAX_OP_SIG_LEN",
            ));
        }
        let mut results = Vec::with_capacity(nresults);
        for _ in 0..nresults {
            results.push(u8_to_valtype(sr.u8()?)?);
        }
        ops.push((op_name, temen_ir::FuncType { params, results }));
    }
    Ok(ops)
}

#[inline(never)]
fn decode_offer_handle_kind(
    kind_tag: u8,
    sr: &mut Reader<'_>,
) -> Result<DurableHandleKind, RuntimeSnapshotError> {
    match kind_tag {
        HANDLE_EXTERNAL_OFFER => Ok(DurableHandleKind::ExternalOffer {
            ops: decode_offer_ops(sr)?,
        }),
        HANDLE_REVOKED_OFFER => Ok(DurableHandleKind::RevokedOffer {
            ops: decode_offer_ops(sr)?,
        }),
        HANDLE_LIVE_OFFER => {
            let target_domain_idx = sr.u32_uleb()?;
            let export_idx = sr.u32_uleb()?;
            let inline_self = match sr.u8()? {
                0 => false,
                1 => true,
                _ => {
                    return Err(RuntimeSnapshotError::Malformed(
                        "bad live offer inline_self flag",
                    ));
                }
            };
            Ok(DurableHandleKind::LiveOffer {
                target_domain_idx,
                export_idx,
                inline_self,
            })
        }
        _ => unreachable!(),
    }
}

#[inline(never)]
fn decode_passive_domains_section(
    sr: &mut Reader<'_>,
    depth: usize,
) -> Result<Vec<PassiveDomainSnap>, RuntimeSnapshotError> {
    let n = sr.count(3)?;
    if n == 0 {
        return Err(RuntimeSnapshotError::Malformed(
            "empty passive_domains section",
        ));
    }
    if n > MAX_PASSIVE_DOMAINS {
        return Err(RuntimeSnapshotError::Malformed(
            "passive_domains count exceeds MAX_PASSIVE_DOMAINS",
        ));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let policy = sr.u8()?;
        if policy != OFFER_POLICY_SINGLE && policy != OFFER_POLICY_THREADED {
            return Err(RuntimeSnapshotError::Malformed("bad passive domain policy"));
        }
        let inner_bytes = sr.bytes()?;
        let artifact = Box::new(decode_at(inner_bytes, depth + 1)?);
        let has_ir = sr.u8()?;
        let module_ir = match has_ir {
            0 => None,
            1 => Some(sr.bytes()?.to_vec()),
            _ => {
                return Err(RuntimeSnapshotError::Malformed(
                    "bad passive domain module_ir flag",
                ));
            }
        };
        out.push(PassiveDomainSnap {
            policy,
            artifact,
            module_ir,
        });
    }
    sr.expect_end()?;
    Ok(out)
}

#[inline(never)]
fn decode_context_frames_kind(
    sr: &mut Reader<'_>,
) -> Result<ContextFramesKind, RuntimeSnapshotError> {
    match sr.u8()? {
        CTX_FRAME_ROOT => Ok(ContextFramesKind::Root),
        CTX_FRAME_THREAD => Ok(ContextFramesKind::Thread(sr.u32_uleb()?)),
        CTX_FRAME_FIBER => Ok(ContextFramesKind::Fiber(sr.u32_uleb()?)),
        CTX_FRAME_SERVE => Ok(ContextFramesKind::ServeHandler(sr.uleb()?)),
        _ => Err(RuntimeSnapshotError::Malformed(
            "unknown context_frames kind",
        )),
    }
}

#[inline(never)]
fn decode_context_frames_snap(
    sr: &mut Reader<'_>,
) -> Result<ContextFramesSnap, RuntimeSnapshotError> {
    let kind = decode_context_frames_kind(sr)?;
    let flags = sr.u8()?;
    if flags > 7 {
        return Err(RuntimeSnapshotError::Malformed("bad context_frames flags"));
    }
    let pending_resume = (flags & 1) != 0;
    let entry_pending_safepoint = (flags & 2) != 0;
    let is_fiber = (flags & 4) != 0;
    let next_setjmp_token = sr.u64_le()?;
    let nframes = sr.count(6)?;
    if nframes == 0 || nframes > MAX_FRAME_DEPTH {
        return Err(RuntimeSnapshotError::Malformed("invalid frame stack depth"));
    }
    let mut frames = Vec::with_capacity(nframes.min(64));
    for _ in 0..nframes {
        let unit_id = sr.u32_uleb()?;
        let func = sr.u32_uleb()?;
        let block = sr.u32_uleb()?;
        let inst = sr.u32_uleb()?;
        let invoke_flags = sr.u8()?;
        if invoke_flags > 1 {
            return Err(RuntimeSnapshotError::Malformed("bad frame invoke_flags"));
        }
        let values = sr.frame_values()?;
        frames.push(FrameSnap {
            unit_id,
            func,
            block,
            inst,
            invoke_flags,
            values,
        });
    }
    let nsetjmps = sr.count(12)?;
    if nsetjmps > MAX_SETJMPS {
        return Err(RuntimeSnapshotError::Malformed(
            "setjmps exceed MAX_SETJMPS",
        ));
    }
    let mut setjmps = Vec::with_capacity(nsetjmps.min(16));
    for _ in 0..nsetjmps {
        let token = sr.u64_le()?;
        let frame_depth = sr.u32_uleb()?;
        if frame_depth == 0 || (frame_depth as usize) > frames.len() {
            return Err(RuntimeSnapshotError::Malformed(
                "setjmp frame_depth out of range",
            ));
        }
        let block = sr.u32_uleb()?;
        let inst = sr.u32_uleb()?;
        let saved_values = sr.frame_values()?;
        setjmps.push(SetJmpSnap {
            token,
            frame_depth,
            block,
            inst,
            saved_values,
        });
    }
    let nupcalls = sr.count(1)?;
    if nupcalls > MAX_FRAME_DEPTH {
        return Err(RuntimeSnapshotError::Malformed("too many upcall depths"));
    }
    let mut upcall_depths = Vec::with_capacity(nupcalls.min(16));
    let mut prev_upcall: Option<u32> = None;
    for _ in 0..nupcalls {
        let d = sr.u32_uleb()?;
        if d < 2 || (d as usize) > frames.len() {
            return Err(RuntimeSnapshotError::Malformed("upcall depth out of range"));
        }
        if prev_upcall.is_some_and(|p| d <= p) {
            return Err(RuntimeSnapshotError::Malformed(
                "non-ascending upcall_depths",
            ));
        }
        prev_upcall = Some(d);
        upcall_depths.push(d);
    }
    Ok(ContextFramesSnap {
        kind,
        frames,
        setjmps,
        next_setjmp_token,
        upcall_depths,
        pending_resume,
        entry_pending_safepoint,
        is_fiber,
    })
}

#[inline(never)]
fn decode_frames_section(
    sr: &mut Reader<'_>,
) -> Result<Vec<ContextFramesSnap>, RuntimeSnapshotError> {
    let nctx = sr.count(13)?;
    if nctx == 0 {
        return Err(RuntimeSnapshotError::Malformed("empty frames section"));
    }
    if nctx > MAX_CONTEXT_FRAMES {
        return Err(RuntimeSnapshotError::Malformed(
            "context_frames exceeds MAX_CONTEXT_FRAMES",
        ));
    }
    let mut context_frames = Vec::with_capacity(nctx.min(64));
    let mut prev_kind: Option<ContextFramesKind> = None;
    for _ in 0..nctx {
        let snap = decode_context_frames_snap(sr)?;
        if prev_kind.is_some_and(|p| snap.kind <= p) {
            return Err(RuntimeSnapshotError::Malformed(
                "non-ascending context_frames kind",
            ));
        }
        prev_kind = Some(snap.kind);
        context_frames.push(snap);
    }
    sr.expect_end()?;
    Ok(context_frames)
}

#[inline(never)]
fn decode_svc_notify_section(sr: &mut Reader<'_>) -> Result<SvcNotifySnap, RuntimeSnapshotError> {
    let region_idx = sr.u32_uleb()?;
    let off = sr.u32_uleb()?;
    let badge = sr.u64_le()?;
    if badge == 0 || !off.is_multiple_of(8) {
        return Err(RuntimeSnapshotError::Malformed("invalid svc_notify post"));
    }
    sr.expect_end()?;
    Ok(SvcNotifySnap {
        region_idx,
        off,
        badge,
    })
}

#[inline(never)]
fn decode_pending_svc_reqs_section(
    sr: &mut Reader<'_>,
) -> Result<Vec<PendingSvcReqSnap>, RuntimeSnapshotError> {
    use std::collections::BTreeSet;

    let n = sr.count(5)?;
    if n == 0 {
        return Err(RuntimeSnapshotError::Malformed(
            "empty pending_svc_reqs section",
        ));
    }
    if n > MAX_PENDING_SVC_REQS {
        return Err(RuntimeSnapshotError::Malformed(
            "pending_svc_reqs exceeds MAX_PENDING_SVC_REQS",
        ));
    }
    let mut out = Vec::with_capacity(n.min(256));
    let mut seen_ids: BTreeSet<u64> = BTreeSet::new();
    for _ in 0..n {
        let call_id = sr.uleb()?;
        if call_id == 0 {
            return Err(RuntimeSnapshotError::Malformed(
                "zero pending_svc_req call_id",
            ));
        }
        if !seen_ids.insert(call_id) {
            return Err(RuntimeSnapshotError::Malformed(
                "duplicate pending_svc_req call_id",
            ));
        }
        let export_idx = sr.u32_uleb()?;
        let op = sr.u32_uleb()?;
        let caller_domain_idx = match sr.u8()? {
            0 => None,
            1 => Some(sr.u32_uleb()?),
            _ => {
                return Err(RuntimeSnapshotError::Malformed(
                    "bad pending_svc_req caller_domain flag",
                ));
            }
        };
        let nargs = sr.count(8)?;
        if nargs > MAX_SVC_REQ_ARGS {
            return Err(RuntimeSnapshotError::Malformed(
                "pending_svc_req args exceed MAX_SVC_REQ_ARGS",
            ));
        }
        let mut args = Vec::with_capacity(nargs);
        for _ in 0..nargs {
            args.push(sr.i64_le()?);
        }
        out.push(PendingSvcReqSnap {
            call_id,
            export_idx,
            op,
            args,
            caller_domain_idx,
        });
    }
    sr.expect_end()?;
    Ok(out)
}

#[inline(never)]
fn decode_pending_calls_section(
    sr: &mut Reader<'_>,
) -> Result<Vec<PendingLiveCallSnap>, RuntimeSnapshotError> {
    let n = sr.count(4)?;
    if n == 0 {
        return Err(RuntimeSnapshotError::Malformed(
            "empty pending_calls section",
        ));
    }
    if n > MAX_PENDING_CALLS {
        return Err(RuntimeSnapshotError::Malformed(
            "pending_calls exceeds MAX_PENDING_CALLS",
        ));
    }
    let mut out = Vec::with_capacity(n.min(64));
    let mut prev_kind: Option<ContextFramesKind> = None;
    for _ in 0..n {
        let ctx_kind = decode_context_frames_kind(sr)?;
        if prev_kind.is_some_and(|p| ctx_kind <= p) {
            return Err(RuntimeSnapshotError::Malformed(
                "non-ascending pending_calls ctx_kind",
            ));
        }
        prev_kind = Some(ctx_kind);
        let target_domain_idx = sr.u32_uleb()?;
        let call_id = sr.uleb()?;
        if call_id == 0 {
            return Err(RuntimeSnapshotError::Malformed("zero pending_call call_id"));
        }
        let settled_reply = match sr.u8()? {
            0 => None,
            1 => {
                let nvals = sr.count(8)?;
                if nvals > MAX_SVC_REQ_ARGS {
                    return Err(RuntimeSnapshotError::Malformed(
                        "pending_call settled_reply vals exceed MAX_SVC_REQ_ARGS",
                    ));
                }
                let mut vals = Vec::with_capacity(nvals);
                for _ in 0..nvals {
                    vals.push(sr.i64_le()?);
                }
                Some(SettledSvcReplySnap::Ok(vals))
            }
            2 => Some(SettledSvcReplySnap::Err(sr.i64_le()?)),
            3 => Some(SettledSvcReplySnap::Trapped(sr.i64_le()?)),
            _ => {
                return Err(RuntimeSnapshotError::Malformed(
                    "bad pending_call settled_reply tag",
                ));
            }
        };
        out.push(PendingLiveCallSnap {
            ctx_kind,
            target_domain_idx,
            call_id,
            settled_reply,
        });
    }
    sr.expect_end()?;
    Ok(out)
}

#[inline(never)]
fn decode_pending_passive_section(
    sr: &mut Reader<'_>,
) -> Result<Vec<PendingPassiveCallSnap>, RuntimeSnapshotError> {
    let n = sr.count(15)?;
    if n == 0 {
        return Err(RuntimeSnapshotError::Malformed(
            "empty pending_passive section",
        ));
    }
    if n > MAX_PENDING_PASSIVE {
        return Err(RuntimeSnapshotError::Malformed(
            "pending_passive exceeds MAX_PENDING_PASSIVE",
        ));
    }
    let mut out = Vec::with_capacity(n.min(64));
    let mut prev_kind: Option<ContextFramesKind> = None;
    for _ in 0..n {
        let caller_ctx_kind = decode_context_frames_kind(sr)?;
        if prev_kind.is_some_and(|p| caller_ctx_kind <= p) {
            return Err(RuntimeSnapshotError::Malformed(
                "non-ascending pending_passive caller_ctx_kind",
            ));
        }
        prev_kind = Some(caller_ctx_kind);
        let target_domain_idx = sr.u32_uleb()?;
        let frames = decode_context_frames_snap(sr)?;
        if frames.kind != ContextFramesKind::Root || frames.is_fiber || frames.frames.is_empty() {
            return Err(RuntimeSnapshotError::Malformed(
                "invalid pending_passive callee frames",
            ));
        }
        out.push(PendingPassiveCallSnap {
            caller_ctx_kind,
            target_domain_idx,
            frames,
        });
    }
    sr.expect_end()?;
    Ok(out)
}

#[inline(never)]
fn decode_va_reservations_section(
    sr: &mut Reader<'_>,
    reserved_log2: u8,
) -> Result<Vec<VaReservationSnap>, RuntimeSnapshotError> {
    let n = sr.count(2)?;
    if n == 0 {
        return Err(RuntimeSnapshotError::Malformed(
            "empty va_reservations section",
        ));
    }
    if n > MAX_VA_RESERVATIONS {
        return Err(RuntimeSnapshotError::Malformed(
            "va_reservations exceeds MAX_VA_RESERVATIONS",
        ));
    }
    let reserved = if reserved_log2 == 0 {
        0u64
    } else {
        1u64 << reserved_log2
    };
    let page = PAGE as u64;
    let mut out = Vec::with_capacity(n.min(64));
    let mut prev_end: Option<u64> = None;
    for _ in 0..n {
        let start = sr.uleb()?;
        let len = sr.uleb()?;
        if len == 0 || start % page != 0 || len % page != 0 {
            return Err(RuntimeSnapshotError::Malformed(
                "unaligned or empty va_reservation",
            ));
        }
        if start < page {
            return Err(RuntimeSnapshotError::Malformed(
                "va_reservation overlaps null guard",
            ));
        }
        let end = start
            .checked_add(len)
            .ok_or(RuntimeSnapshotError::Malformed("va_reservation overflow"))?;
        if end > reserved {
            return Err(RuntimeSnapshotError::Malformed(
                "va_reservation exceeds reserved window",
            ));
        }
        if prev_end.is_some_and(|pe| start < pe) {
            return Err(RuntimeSnapshotError::Malformed(
                "overlapping or non-ascending va_reservations",
            ));
        }
        prev_end = Some(end);
        out.push(VaReservationSnap { start, len });
    }
    sr.expect_end()?;
    Ok(out)
}

fn count_cut_domains(art: &RuntimeArtifact) -> Result<u32, RuntimeSnapshotError> {
    let mut n = 1u32;
    for ch in &art.detached_children {
        if let Some(ref child_art) = ch.artifact {
            n = n
                .checked_add(count_cut_domains(child_art)?)
                .ok_or(RuntimeSnapshotError::Malformed("cut domain count overflow"))?;
        }
    }
    for tw in &art.twins {
        n = n
            .checked_add(count_cut_domains(&tw.artifact)?)
            .ok_or(RuntimeSnapshotError::Malformed("cut domain count overflow"))?;
    }
    Ok(n)
}

/// Cut-wide cross-reference validation run once at depth 0 after decoding (`#3034`, `#3145`,
/// `#3373`, `#3374`, `#3375`): verifies every `Backed` page, `SharedRegion`/`RegionPost`/`Budget`
/// handle, `ExternalOffer`/`LiveOffer` handle, `svc_notify` doorbell, in-flight cut-internal
/// `LiveOffer` RPC link, `pending_passive` target domain index, and live `DetachedChildSnap`
/// budget reference points within the root cut's tables.
#[allow(clippy::too_many_arguments)]
fn validate_cut_refs(
    art: &RuntimeArtifact,
    root_regions: &[RegionSnap],
    root_budgets: &[BudgetNodeSnap],
    active_domain_count: u32,
    total_domain_count: u32,
    is_passive_inner: bool,
    mut domain_cursor: Option<&mut u32>,
    server_open_rpcs: &mut std::collections::BTreeMap<(u32, u64), u32>,
    caller_pending_rpcs: &mut std::collections::BTreeMap<(u32, u64), u32>,
) -> Result<(), RuntimeSnapshotError> {
    let self_domain_idx = if let Some(ref mut cur) = domain_cursor {
        let idx = **cur;
        **cur = idx
            .checked_add(1)
            .ok_or(RuntimeSnapshotError::Malformed("cut domain index overflow"))?;
        Some(idx)
    } else {
        None
    };

    for p in &art.pages {
        if let PageSnapState::Backed {
            region_idx,
            offset,
            writable,
        } = p.state
        {
            let Some(reg) = root_regions.get(region_idx as usize) else {
                return Err(RuntimeSnapshotError::Malformed("backed region_idx OOB"));
            };
            if writable && reg.sealed_write {
                return Err(RuntimeSnapshotError::Malformed(
                    "writable backed page on sealed region",
                ));
            }
            let end = offset
                .checked_add(PAGE as u64)
                .ok_or(RuntimeSnapshotError::Malformed("backed offset overflow"))?;
            if end > reg.bytes.len() as u64 {
                return Err(RuntimeSnapshotError::Malformed(
                    "backed span exceeds region bytes",
                ));
            }
        }
    }
    for h in &art.handles {
        match &h.kind {
            DurableHandleKind::SharedRegion { region_idx, .. } => {
                if (*region_idx as usize) >= root_regions.len() {
                    return Err(RuntimeSnapshotError::Malformed("handle region_idx OOB"));
                }
            }
            DurableHandleKind::RegionPost {
                region_idx, off, ..
            } => {
                let Some(reg) = root_regions.get(*region_idx as usize) else {
                    return Err(RuntimeSnapshotError::Malformed("post region_idx OOB"));
                };
                if reg.sealed_write {
                    return Err(RuntimeSnapshotError::Malformed(
                        "region post on sealed region",
                    ));
                }
                let end = u64::from(*off)
                    .checked_add(8)
                    .ok_or(RuntimeSnapshotError::Malformed("post offset overflow"))?;
                if end > reg.bytes.len() as u64 {
                    return Err(RuntimeSnapshotError::Malformed("post out of region bounds"));
                }
            }
            DurableHandleKind::Budget { budget_id } => {
                if root_budgets.is_empty() {
                    if *budget_id != 0 {
                        return Err(RuntimeSnapshotError::Malformed("handle budget_id OOB"));
                    }
                } else if (*budget_id as usize) >= root_budgets.len() {
                    return Err(RuntimeSnapshotError::Malformed("handle budget_id OOB"));
                }
            }
            DurableHandleKind::ExternalOffer { .. } => {
                if h.name.as_deref().is_none_or(str::is_empty) {
                    return Err(RuntimeSnapshotError::Malformed(
                        "unnamed external offer handle",
                    ));
                }
            }
            DurableHandleKind::LiveOffer {
                target_domain_idx,
                inline_self,
                ..
            } => {
                if *target_domain_idx >= total_domain_count {
                    return Err(RuntimeSnapshotError::Malformed(
                        "live offer target_domain_idx OOB",
                    ));
                }
                if is_passive_inner && *target_domain_idx >= active_domain_count {
                    return Err(RuntimeSnapshotError::Malformed(
                        "nested passive offer inside passive domain",
                    ));
                }
                if *inline_self && self_domain_idx != Some(*target_domain_idx) {
                    return Err(RuntimeSnapshotError::Malformed(
                        "inline_self live offer targets different domain",
                    ));
                }
            }
            _ => {}
        }
    }
    if let Some(ref sn) = art.svc_notify {
        let Some(reg) = root_regions.get(sn.region_idx as usize) else {
            return Err(RuntimeSnapshotError::Malformed("svc_notify region_idx OOB"));
        };
        if reg.sealed_write {
            return Err(RuntimeSnapshotError::Malformed(
                "svc_notify on sealed region",
            ));
        }
        let end = u64::from(sn.off)
            .checked_add(8)
            .ok_or(RuntimeSnapshotError::Malformed(
                "svc_notify offset overflow",
            ))?;
        if end > reg.bytes.len() as u64 {
            return Err(RuntimeSnapshotError::Malformed(
                "svc_notify out of region bounds",
            ));
        }
    }
    for h in &art.serve_handlers {
        if let Some(c_idx) = h.caller_domain_idx {
            if c_idx >= active_domain_count {
                return Err(RuntimeSnapshotError::Malformed(
                    "serve_handler caller_domain_idx OOB",
                ));
            }
            if !h.replied {
                if let Some(s_idx) = self_domain_idx {
                    if server_open_rpcs.insert((s_idx, h.ticket), c_idx).is_some() {
                        return Err(RuntimeSnapshotError::Malformed(
                            "duplicate open serve_handler call_id",
                        ));
                    }
                }
            }
        }
    }
    for req in &art.pending_svc_reqs {
        if let Some(c_idx) = req.caller_domain_idx {
            if c_idx >= active_domain_count {
                return Err(RuntimeSnapshotError::Malformed(
                    "pending_svc_req caller_domain_idx OOB",
                ));
            }
            if let Some(s_idx) = self_domain_idx {
                if server_open_rpcs
                    .insert((s_idx, req.call_id), c_idx)
                    .is_some()
                {
                    return Err(RuntimeSnapshotError::Malformed(
                        "duplicate open pending_svc_req call_id",
                    ));
                }
            }
        }
    }
    for pc in &art.pending_calls {
        if pc.target_domain_idx >= active_domain_count {
            return Err(RuntimeSnapshotError::Malformed(
                "pending_call target_domain_idx OOB",
            ));
        }
        if pc.settled_reply.is_none() {
            if let Some(c_idx) = self_domain_idx {
                if caller_pending_rpcs
                    .insert((pc.target_domain_idx, pc.call_id), c_idx)
                    .is_some()
                {
                    return Err(RuntimeSnapshotError::Malformed(
                        "duplicate pending_call target",
                    ));
                }
            }
        }
    }
    for pa in &art.pending_passive {
        if pa.target_domain_idx < active_domain_count || pa.target_domain_idx >= total_domain_count
        {
            return Err(RuntimeSnapshotError::Malformed(
                "pending_passive target_domain_idx OOB",
            ));
        }
    }
    for ch in &art.detached_children {
        if ch.completed.is_none()
            && !root_budgets.is_empty()
            && (ch.budget_id as usize) >= root_budgets.len()
        {
            return Err(RuntimeSnapshotError::Malformed(
                "detached child budget_id OOB",
            ));
        }
        if let Some(ref child_art) = ch.artifact {
            validate_cut_refs(
                child_art,
                root_regions,
                root_budgets,
                active_domain_count,
                total_domain_count,
                is_passive_inner,
                domain_cursor.as_deref_mut(),
                server_open_rpcs,
                caller_pending_rpcs,
            )?;
        }
    }
    for tw in &art.twins {
        validate_cut_refs(
            &tw.artifact,
            root_regions,
            root_budgets,
            active_domain_count,
            total_domain_count,
            is_passive_inner,
            domain_cursor.as_deref_mut(),
            server_open_rpcs,
            caller_pending_rpcs,
        )?;
    }
    Ok(())
}

// ---- Incremental PageImage delta artifacts & bounded run folding (`#3314`) ---------------------

/// Canonical 32-byte digest of an encoded snapshot or delta artifact's wire bytes.
#[inline]
pub fn artifact_digest(bytes: &[u8]) -> [u8; 32] {
    temen_encode::digest256(bytes)
}

fn canonicalize_page_state(state: &PageSnapState) -> Option<PageSnapState> {
    match state {
        PageSnapState::ReadWrite(None) => None,
        PageSnapState::ReadWrite(Some(b)) if b.iter().all(|&x| x == 0) => None,
        PageSnapState::ReadOnly(Some(b)) if b.iter().all(|&x| x == 0) => {
            Some(PageSnapState::ReadOnly(None))
        }
        other => Some(other.clone()),
    }
}

/// Compute the minimal canonical 4 KiB [`PageSnap`] delta transforming `(base_mapped, base_pages)`
/// into `(next_mapped, next_pages)` (`#3314`).
///
/// - Unchanged pages are omitted (`O(|dirty|)` encoded size).
/// - Pages that were non-default in `base` and became all-zero `ReadWrite` in `next` (within
///   `next_mapped`) are emitted as `PageSnapState::ReadWrite(None)` tombstones so applying the
///   delta clears them back to canonical zero-elided `ReadWrite`.
/// - Pages at or beyond `next_mapped.div_ceil(PAGE)` are implicitly dropped by `next_mapped`.
pub fn diff_page_snaps(
    base_mapped: u64,
    base_pages: &[PageSnap],
    next_mapped: u64,
    next_pages: &[PageSnap],
) -> Vec<PageSnap> {
    use std::collections::BTreeMap;

    let base_max = base_mapped.div_ceil(PAGE as u64);
    let next_max = next_mapped.div_ceil(PAGE as u64);

    let mut base_map: BTreeMap<u64, PageSnapState> = BTreeMap::new();
    for p in base_pages {
        if p.page_idx < base_max {
            if let Some(st) = canonicalize_page_state(&p.state) {
                base_map.insert(p.page_idx, st);
            }
        }
    }

    let mut next_map: BTreeMap<u64, PageSnapState> = BTreeMap::new();
    for p in next_pages {
        if p.page_idx < next_max {
            if let Some(st) = canonicalize_page_state(&p.state) {
                next_map.insert(p.page_idx, st);
            }
        }
    }

    let mut delta = Vec::new();
    // 1. Emit every page present in `next` whose state differs from `base`.
    for (&pg, next_st) in &next_map {
        if base_map.get(&pg) != Some(next_st) {
            delta.push(PageSnap {
                page_idx: pg,
                state: next_st.clone(),
            });
        }
    }
    // 2. Emit `ReadWrite(None)` tombstones for pages present in `base` (< `next_max`) that
    //    became all-zero `ReadWrite` (absent) in `next`.
    for &pg in base_map.keys() {
        if pg < next_max && !next_map.contains_key(&pg) {
            delta.push(PageSnap {
                page_idx: pg,
                state: PageSnapState::ReadWrite(None),
            });
        }
    }
    delta.sort_by_key(|p| p.page_idx);
    delta
}

/// Apply a canonical [`PageSnap`] delta onto `(base_mapped, base_pages)`, producing the sorted,
/// zero-elided [`PageSnap`] table for `delta_mapped` (`#3314`).
///
/// Fails closed on any out-of-bounds `page_idx` or malformed page payload length.
pub fn apply_page_delta(
    base_mapped: u64,
    base_pages: &[PageSnap],
    delta_mapped: u64,
    delta_pages: &[PageSnap],
) -> Result<Vec<PageSnap>, RuntimeSnapshotError> {
    use std::collections::BTreeMap;

    let base_max = base_mapped.div_ceil(PAGE as u64);
    let next_max = delta_mapped.div_ceil(PAGE as u64);

    let mut map: BTreeMap<u64, PageSnapState> = BTreeMap::new();
    for p in base_pages {
        if p.page_idx < base_max && p.page_idx < next_max {
            if let Some(st) = canonicalize_page_state(&p.state) {
                map.insert(p.page_idx, st);
            }
        }
    }

    for p in delta_pages {
        let off = p
            .page_idx
            .checked_mul(PAGE as u64)
            .ok_or(RuntimeSnapshotError::Malformed("delta page_idx overflow"))?;
        if p.page_idx >= next_max || off >= delta_mapped {
            return Err(RuntimeSnapshotError::Malformed(
                "delta page_idx past mapped_bytes",
            ));
        }
        match &p.state {
            PageSnapState::ReadWrite(None) => {
                map.remove(&p.page_idx);
            }
            PageSnapState::ReadWrite(Some(b)) => {
                if b.len() != PAGE {
                    return Err(RuntimeSnapshotError::Malformed("bad RW delta page len"));
                }
                if b.iter().all(|&x| x == 0) {
                    map.remove(&p.page_idx);
                } else {
                    map.insert(p.page_idx, PageSnapState::ReadWrite(Some(b.clone())));
                }
            }
            PageSnapState::ReadOnly(opt) => {
                if let Some(b) = opt {
                    if b.len() != PAGE {
                        return Err(RuntimeSnapshotError::Malformed("bad RO delta page len"));
                    }
                    if b.iter().all(|&x| x == 0) {
                        map.insert(p.page_idx, PageSnapState::ReadOnly(None));
                    } else {
                        map.insert(p.page_idx, PageSnapState::ReadOnly(Some(b.clone())));
                    }
                } else {
                    map.insert(p.page_idx, PageSnapState::ReadOnly(None));
                }
            }
            PageSnapState::Unmapped => {
                map.insert(p.page_idx, PageSnapState::Unmapped);
            }
            PageSnapState::Backed {
                region_idx,
                offset,
                writable,
            } => {
                if off
                    .checked_add(PAGE as u64)
                    .is_none_or(|e| e > delta_mapped)
                {
                    return Err(RuntimeSnapshotError::Malformed(
                        "backed delta page past mapped_bytes",
                    ));
                }
                map.insert(
                    p.page_idx,
                    PageSnapState::Backed {
                        region_idx: *region_idx,
                        offset: *offset,
                        writable: *writable,
                    },
                );
            }
        }
    }

    Ok(map
        .into_iter()
        .map(|(page_idx, state)| PageSnap { page_idx, state })
        .collect())
}

/// Encode `next_art` as an incremental delta artifact against `parent_bytes` / `parent_art`
/// (`#3314`), writing only the 4 KiB pages that changed relative to `parent_art`.
pub fn encode_delta_artifact(
    parent_bytes: &[u8],
    parent_art: &RuntimeArtifact,
    next_art: &RuntimeArtifact,
) -> Result<Vec<u8>, RuntimeSnapshotError> {
    let parent_depth = parent_art.delta_base.map_or(0, |d| d.chain_depth);
    let delta_pages = diff_page_snaps(
        parent_art.mapped_bytes,
        &parent_art.pages,
        next_art.mapped_bytes,
        &next_art.pages,
    );
    encode_delta_artifact_with_pages(parent_bytes, parent_depth, next_art, delta_pages)
}

/// Encode `next_art` as an incremental delta artifact using a caller-precomputed canonical
/// `delta_pages` diff (for example from `PageImage::diff_against` using `Arc::ptr_eq`, `#3314`).
pub fn encode_delta_artifact_with_pages(
    parent_bytes: &[u8],
    parent_chain_depth: u32,
    next_art: &RuntimeArtifact,
    delta_pages: Vec<PageSnap>,
) -> Result<Vec<u8>, RuntimeSnapshotError> {
    let next_depth = parent_chain_depth
        .checked_add(1)
        .filter(|&d| d <= MAX_DELTA_CHAIN_DEPTH)
        .ok_or(RuntimeSnapshotError::DepthExceeded)?;
    let mut delta_art = next_art.clone();
    delta_art.pages = delta_pages;
    delta_art.delta_base = Some(DeltaBaseSnap {
        parent_digest: artifact_digest(parent_bytes),
        chain_depth: next_depth,
    });
    Ok(encode_runtime_artifact(&delta_art))
}

/// Materialize an ordered chain `[base, delta_1, ..., delta_k]` (oldest to newest) into one
/// canonical self-contained [`RuntimeArtifact`] (`delta_base = None`, `#3314`).
///
/// Fails closed if `chain` is empty, `chain[0]` is itself a delta, any `delta_i`'s `parent_digest`
/// fails to match `artifact_digest(chain[i - 1])`, `chain_depth` is non-contiguous, or any delta
/// page or cut-wide cross-reference is invalid.
pub fn materialize_artifact_chain(
    chain: &[&[u8]],
) -> Result<RuntimeArtifact, RuntimeSnapshotError> {
    let Some((&first, rest)) = chain.split_first() else {
        return Err(RuntimeSnapshotError::Malformed("empty delta chain"));
    };
    if rest.len() > MAX_DELTA_CHAIN_DEPTH as usize {
        return Err(RuntimeSnapshotError::DepthExceeded);
    }
    let mut acc = decode_runtime_artifact(first)?;
    let mut prev_digest = artifact_digest(first);
    let mut prev_depth = 0u32;

    for &delta_bytes in rest {
        let delta = decode_runtime_artifact_or_delta(delta_bytes)?;
        let Some(db) = delta.delta_base else {
            return Err(RuntimeSnapshotError::Malformed(
                "non-delta artifact in delta chain tail",
            ));
        };
        if db.parent_digest != prev_digest {
            return Err(RuntimeSnapshotError::ParentDigestMismatch);
        }
        if db.chain_depth != prev_depth + 1 {
            return Err(RuntimeSnapshotError::Malformed(
                "non-contiguous delta chain_depth",
            ));
        }
        let merged_pages = apply_page_delta(
            acc.mapped_bytes,
            &acc.pages,
            delta.mapped_bytes,
            &delta.pages,
        )?;
        let mut next = delta;
        next.pages = merged_pages;
        next.delta_base = None;
        acc = next;
        prev_digest = artifact_digest(delta_bytes);
        prev_depth = db.chain_depth;
    }

    validate_root_artifact(&acc)?;
    Ok(acc)
}

/// Bounded run-folding policy for [`DeltaArchive`] (`#3314`, Garden K5/K6 bounded read amplification).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaFoldPolicy {
    /// Maximum consecutive delta hops before folding (`>= 1`; default `8`).
    /// Every checkpoint resolves in at most `max_chain_len + 1` artifact reads.
    pub max_chain_len: u32,
    /// When folding a chain that hit `max_chain_len`, emit a single depth-1 folded delta directly
    /// against the root base whenever the folded delta's page count is `<= max_delta_ratio_pct%`
    /// of the full checkpoint's page count (and strictly smaller); otherwise promote to a fresh
    /// self-contained full base (`chain_depth = 0`). Set `0` to always fold into a full base.
    pub max_delta_ratio_pct: u8,
}

impl Default for DeltaFoldPolicy {
    fn default() -> Self {
        Self {
            max_chain_len: 8,
            max_delta_ratio_pct: 50,
        }
    }
}

/// How [`DeltaArchive::append`] encoded a checkpoint under its [`DeltaFoldPolicy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeltaEmitKind {
    /// Initial self-contained full snapshot (`chain_depth = 0`).
    Base,
    /// Incremental delta against the immediately preceding checkpoint (`1 <= chain_depth <= max_chain_len`).
    Delta,
    /// Folded delta directly against the current root base (`chain_depth = 1`), collapsing prior runs.
    FoldedDelta,
    /// Fresh self-contained full base emitted when a folded delta exceeded `max_delta_ratio_pct`
    /// (`chain_depth = 0`).
    FoldedBase,
}

/// One content-addressed checkpoint record produced by [`DeltaArchive`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaRecord {
    pub digest: [u8; 32],
    pub parent_digest: Option<[u8; 32]>,
    pub chain_depth: u32,
    pub kind: DeltaEmitKind,
    pub bytes: Vec<u8>,
}

type PageSnapMap = std::collections::BTreeMap<u64, PageSnapState>;

struct DeltaState {
    digest: [u8; 32],
    mapped_bytes: u64,
    pages: PageSnapMap,
    chain_depth: u32,
}

/// Content-addressed incremental checkpoint archive with bounded run folding (`#3314`).
///
/// Guarantees:
/// - Incremental checkpoints write `O(|dirty|)` bytes instead of re-emitting all non-zero pages.
/// - [`Self::append_with_tip_delta`] updates the archive in `O(|dirty|)` time and memory without
///   requiring the caller to serialize or clone unchanged pages.
/// - Read amplification on [`Self::resolve`] is strictly bounded to `<= policy.max_chain_len + 1`
///   artifacts regardless of total checkpoint count (50, 500, or 50,000 checkpoints).
/// - Every resolved artifact is byte-equivalent to the corresponding full `FORMAT_VERSION = 61`
///   snapshot.
pub struct DeltaArchive {
    policy: DeltaFoldPolicy,
    blobs: std::collections::BTreeMap<[u8; 32], Vec<u8>>,
    /// Current root self-contained base (`chain_depth == 0`).
    base: Option<DeltaState>,
    /// Most recently appended checkpoint.
    tip: Option<DeltaState>,
}

fn page_map_from_snaps(
    mapped_bytes: u64,
    pages: &[PageSnap],
) -> std::collections::BTreeMap<u64, PageSnapState> {
    let max_pg = mapped_bytes.div_ceil(PAGE as u64);
    let mut map = std::collections::BTreeMap::new();
    for p in pages {
        if p.page_idx < max_pg {
            if let Some(st) = canonicalize_page_state(&p.state) {
                map.insert(p.page_idx, st);
            }
        }
    }
    map
}

fn diff_page_maps(
    base_mapped: u64,
    base_map: &std::collections::BTreeMap<u64, PageSnapState>,
    next_mapped: u64,
    next_map: &std::collections::BTreeMap<u64, PageSnapState>,
) -> Vec<PageSnap> {
    let base_max = base_mapped.div_ceil(PAGE as u64);
    let next_max = next_mapped.div_ceil(PAGE as u64);
    let mut delta = Vec::new();
    for (&pg, next_st) in next_map {
        if pg < next_max && base_map.get(&pg) != Some(next_st) {
            delta.push(PageSnap {
                page_idx: pg,
                state: next_st.clone(),
            });
        }
    }
    for &pg in base_map.keys() {
        if pg < base_max && pg < next_max && !next_map.contains_key(&pg) {
            delta.push(PageSnap {
                page_idx: pg,
                state: PageSnapState::ReadWrite(None),
            });
        }
    }
    delta.sort_by_key(|p| p.page_idx);
    delta
}

fn apply_delta_to_map(
    map: &mut std::collections::BTreeMap<u64, PageSnapState>,
    next_mapped: u64,
    delta_pages: &[PageSnap],
) -> Result<(), RuntimeSnapshotError> {
    let next_max = next_mapped.div_ceil(PAGE as u64);
    for p in delta_pages {
        let off = p
            .page_idx
            .checked_mul(PAGE as u64)
            .ok_or(RuntimeSnapshotError::Malformed("delta page_idx overflow"))?;
        if p.page_idx >= next_max || off >= next_mapped {
            return Err(RuntimeSnapshotError::Malformed(
                "delta page_idx past mapped_bytes",
            ));
        }
        match &p.state {
            PageSnapState::ReadWrite(Some(b)) if b.len() != PAGE => {
                return Err(RuntimeSnapshotError::Malformed("bad RW delta page len"));
            }
            PageSnapState::ReadOnly(Some(b)) if b.len() != PAGE => {
                return Err(RuntimeSnapshotError::Malformed("bad RO delta page len"));
            }
            PageSnapState::Backed { .. }
                if off.checked_add(PAGE as u64).is_none_or(|e| e > next_mapped) =>
            {
                return Err(RuntimeSnapshotError::Malformed(
                    "backed delta page past mapped_bytes",
                ));
            }
            _ => {}
        }
    }
    map.retain(|&pg, _| pg < next_max);
    for p in delta_pages {
        match canonicalize_page_state(&p.state) {
            None => {
                map.remove(&p.page_idx);
            }
            Some(st) => {
                map.insert(p.page_idx, st);
            }
        }
    }
    Ok(())
}

fn encode_with_pages(
    template: &RuntimeArtifact,
    pages: Vec<PageSnap>,
    delta_base: Option<DeltaBaseSnap>,
) -> Vec<u8> {
    let art = RuntimeArtifact {
        module_digest: template.module_digest,
        reserved_log2: template.reserved_log2,
        mapped_bytes: template.mapped_bytes,
        root_tls: template.root_tls,
        attestation: template.attestation,
        pages,
        threads: template.threads.clone(),
        fibers: template.fibers.clone(),
        serve_handlers: template.serve_handlers.clone(),
        budgets: template.budgets.clone(),
        regions: template.regions.clone(),
        pipes: template.pipes.clone(),
        detached_children: template.detached_children.clone(),
        twins: template.twins.clone(),
        handles: template.handles.clone(),
        jit_table_log2: template.jit_table_log2,
        jit_tables: template.jit_tables.clone(),
        host_caps: template.host_caps.clone(),
        context_frames: template.context_frames.clone(),
        delta_base,
        passive_domains: template.passive_domains.clone(),
        svc_notify: template.svc_notify.clone(),
        pending_svc_reqs: template.pending_svc_reqs.clone(),
        pending_calls: template.pending_calls.clone(),
        pending_passive: template.pending_passive.clone(),
        va_reservations: template.va_reservations.clone(),
        fiber_notify: template.fiber_notify.clone(),
        demand_pager: template.demand_pager,
    };
    encode_runtime_artifact(&art)
}

impl DeltaArchive {
    pub fn new(policy: DeltaFoldPolicy) -> Self {
        Self {
            policy: DeltaFoldPolicy {
                max_chain_len: policy.max_chain_len.clamp(1, MAX_DELTA_CHAIN_DEPTH),
                max_delta_ratio_pct: policy.max_delta_ratio_pct.min(100),
            },
            blobs: std::collections::BTreeMap::new(),
            base: None,
            tip: None,
        }
    }

    #[inline]
    pub fn policy(&self) -> DeltaFoldPolicy {
        self.policy
    }

    /// Look up raw wire bytes of a stored base or delta artifact by its digest.
    #[inline]
    pub fn get(&self, digest: &[u8; 32]) -> Option<&[u8]> {
        self.blobs.get(digest).map(Vec::as_slice)
    }

    /// Total wire bytes stored across all base and delta records in this archive.
    pub fn total_bytes(&self) -> usize {
        self.blobs.values().map(Vec::len).sum()
    }

    /// Number of stored records.
    #[inline]
    pub fn len(&self) -> usize {
        self.blobs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.blobs.is_empty()
    }

    /// Append a canonical full checkpoint `next_art`, emitting a `Base`, incremental `Delta`,
    /// `FoldedDelta`, or `FoldedBase` according to [`DeltaFoldPolicy`].
    pub fn append(
        &mut self,
        next_art: &RuntimeArtifact,
    ) -> Result<DeltaRecord, RuntimeSnapshotError> {
        self.append_inner(next_art, None)
    }

    /// Append an incremental checkpoint using a caller-precomputed canonical `tip_delta_pages`
    /// diff relative to the previous tip (e.g. from `PageImage::diff_against` using `Arc::ptr_eq`,
    /// `#3314`).
    ///
    /// Once a `Base` has been appended, `next_meta.pages` may be empty — `DeltaArchive` updates
    /// its internal sparse page table in-place in `O(|dirty|)` without allocating or cloning
    /// unchanged pages!
    pub fn append_with_tip_delta(
        &mut self,
        next_meta: &RuntimeArtifact,
        tip_delta_pages: Vec<PageSnap>,
    ) -> Result<DeltaRecord, RuntimeSnapshotError> {
        self.append_inner(next_meta, Some(tip_delta_pages))
    }

    fn append_inner(
        &mut self,
        next_art: &RuntimeArtifact,
        precomputed_tip_delta: Option<Vec<PageSnap>>,
    ) -> Result<DeltaRecord, RuntimeSnapshotError> {
        if next_art.is_delta() {
            return Err(RuntimeSnapshotError::Malformed(
                "DeltaArchive::append requires a non-delta RuntimeArtifact",
            ));
        }

        // First checkpoint: always a full self-contained Base.
        if self.tip.is_none() {
            let bytes = encode_runtime_artifact(next_art);
            let digest = artifact_digest(&bytes);
            let pages = page_map_from_snaps(next_art.mapped_bytes, &next_art.pages);
            self.blobs.insert(digest, bytes.clone());
            self.base = Some(DeltaState {
                digest,
                mapped_bytes: next_art.mapped_bytes,
                pages: pages.clone(),
                chain_depth: 0,
            });
            self.tip = Some(DeltaState {
                digest,
                mapped_bytes: next_art.mapped_bytes,
                pages,
                chain_depth: 0,
            });
            return Ok(DeltaRecord {
                digest,
                parent_digest: None,
                chain_depth: 0,
                kind: DeltaEmitKind::Base,
                bytes,
            });
        }

        let mut tip = self.tip.take().unwrap();
        let tip_delta = match precomputed_tip_delta {
            Some(delta) => {
                if let Err(e) = apply_delta_to_map(&mut tip.pages, next_art.mapped_bytes, &delta) {
                    self.tip = Some(tip);
                    return Err(e);
                }
                delta
            }
            None => {
                let next_map = page_map_from_snaps(next_art.mapped_bytes, &next_art.pages);
                let delta = diff_page_maps(
                    tip.mapped_bytes,
                    &tip.pages,
                    next_art.mapped_bytes,
                    &next_map,
                );
                tip.pages = next_map;
                delta
            }
        };

        // Fast incremental path: chain still under `max_chain_len`.
        if tip.chain_depth < self.policy.max_chain_len {
            let parent_bytes = self
                .blobs
                .get(&tip.digest)
                .ok_or(RuntimeSnapshotError::Malformed("missing tip blob"))?;
            let next_depth = tip.chain_depth + 1;
            let bytes = encode_with_pages(
                next_art,
                tip_delta,
                Some(DeltaBaseSnap {
                    parent_digest: artifact_digest(parent_bytes),
                    chain_depth: next_depth,
                }),
            );
            let digest = artifact_digest(&bytes);
            let parent_digest = tip.digest;
            self.blobs.insert(digest, bytes.clone());
            self.tip = Some(DeltaState {
                digest,
                mapped_bytes: next_art.mapped_bytes,
                pages: tip.pages,
                chain_depth: next_depth,
            });
            return Ok(DeltaRecord {
                digest,
                parent_digest: Some(parent_digest),
                chain_depth: next_depth,
                kind: DeltaEmitKind::Delta,
                bytes,
            });
        }

        // Bounded run folding: chain reached `max_chain_len`.
        // Compute a single depth-1 folded delta directly against the root `base`.
        let base = self
            .base
            .as_ref()
            .ok_or(RuntimeSnapshotError::Malformed("missing base artifact"))?;
        let base_digest = base.digest;
        let folded_pages = diff_page_maps(
            base.mapped_bytes,
            &base.pages,
            next_art.mapped_bytes,
            &tip.pages,
        );
        let full_count = tip.pages.len();
        let can_fold_delta = self.policy.max_delta_ratio_pct > 0
            && folded_pages.len() < full_count
            && folded_pages.len().saturating_mul(100)
                <= full_count.saturating_mul(usize::from(self.policy.max_delta_ratio_pct));

        if can_fold_delta {
            let base_bytes = self
                .blobs
                .get(&base_digest)
                .ok_or(RuntimeSnapshotError::Malformed("missing base blob"))?;
            let bytes = encode_with_pages(
                next_art,
                folded_pages,
                Some(DeltaBaseSnap {
                    parent_digest: artifact_digest(base_bytes),
                    chain_depth: 1,
                }),
            );
            let digest = artifact_digest(&bytes);
            self.blobs.insert(digest, bytes.clone());
            self.tip = Some(DeltaState {
                digest,
                mapped_bytes: next_art.mapped_bytes,
                pages: tip.pages,
                chain_depth: 1,
            });
            Ok(DeltaRecord {
                digest,
                parent_digest: Some(base_digest),
                chain_depth: 1,
                kind: DeltaEmitKind::FoldedDelta,
                bytes,
            })
        } else {
            let full_pages: Vec<PageSnap> = tip
                .pages
                .iter()
                .map(|(&page_idx, state)| PageSnap {
                    page_idx,
                    state: state.clone(),
                })
                .collect();
            let bytes = encode_with_pages(next_art, full_pages, None);
            let digest = artifact_digest(&bytes);
            self.blobs.insert(digest, bytes.clone());
            self.base = Some(DeltaState {
                digest,
                mapped_bytes: next_art.mapped_bytes,
                pages: tip.pages.clone(),
                chain_depth: 0,
            });
            self.tip = Some(DeltaState {
                digest,
                mapped_bytes: next_art.mapped_bytes,
                pages: tip.pages,
                chain_depth: 0,
            });
            Ok(DeltaRecord {
                digest,
                parent_digest: None,
                chain_depth: 0,
                kind: DeltaEmitKind::FoldedBase,
                bytes,
            })
        }
    }

    /// Return the ordered list of artifact digests `[base, ..., tip_digest]` required to
    /// materialize `tip_digest` (guaranteed length `<= policy.max_chain_len + 1`).
    pub fn chain_for(&self, tip_digest: [u8; 32]) -> Result<Vec<[u8; 32]>, RuntimeSnapshotError> {
        let mut rev = Vec::new();
        let mut cur = tip_digest;
        let limit = (MAX_DELTA_CHAIN_DEPTH as usize) + 1;
        for _ in 0..limit {
            let bytes = self
                .blobs
                .get(&cur)
                .ok_or(RuntimeSnapshotError::Malformed("missing delta chain blob"))?;
            let art = decode_runtime_artifact_or_delta(bytes)?;
            rev.push(cur);
            match art.delta_base {
                None => {
                    rev.reverse();
                    return Ok(rev);
                }
                Some(db) => {
                    cur = db.parent_digest;
                }
            }
        }
        Err(RuntimeSnapshotError::DepthExceeded)
    }

    /// Resolve any stored checkpoint `tip_digest` back into a canonical self-contained
    /// [`RuntimeArtifact`] ready for `thaw` (`#3314`).
    pub fn resolve(&self, tip_digest: [u8; 32]) -> Result<RuntimeArtifact, RuntimeSnapshotError> {
        let digests = self.chain_for(tip_digest)?;
        let slices: Vec<&[u8]> = digests.iter().map(|d| self.blobs[d].as_slice()).collect();
        materialize_artifact_chain(&slices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_artifact_canonical_roundtrip_and_fail_closed() {
        let mut page_data = vec![0u8; PAGE];
        page_data[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());

        let art = RuntimeArtifact {
            module_digest: [0xAB; 32],
            reserved_log2: 18,
            mapped_bytes: 131_072,
            root_tls: 77,
            attestation: 1 | (1 << 9),
            pages: vec![
                PageSnap {
                    page_idx: 0,
                    state: PageSnapState::Unmapped,
                },
                PageSnap {
                    page_idx: 4,
                    state: PageSnapState::ReadWrite(Some(page_data.clone())),
                },
                PageSnap {
                    page_idx: 8,
                    state: PageSnapState::ReadOnly(Some(page_data)),
                },
                PageSnap {
                    page_idx: 12,
                    state: PageSnapState::Backed {
                        region_idx: 0,
                        offset: 4096,
                        writable: true,
                    },
                },
            ],
            threads: vec![ThreadSnap {
                ctx_id: 1,
                entry_func: 2,
                arg: 99,
                arg1: 7,
                tls: 123,
                completed: None,
            }],
            fibers: vec![FiberSnap {
                slot: 0,
                gen: 3,
                entry_func: 4,
                arg0: 55,
                tls: 0,
                consumed: true,
            }],
            serve_handlers: vec![ServeHandlerSnap {
                ticket: 7,
                func_idx: 5,
                tls: 0,
                export_idx: 0,
                op: 1,
                caller_domain_idx: Some(0),
                replied: false,
            }],
            budgets: vec![BudgetNodeSnap {
                id: 0,
                parent: None,
                mem_cap: 1 << 20,
                mem_used: 131_072,
                channel_cap: 1 << 16,
                channel_used: 4096,
                spawn_cap: 8,
                spawn_used: 2,
                fuel_cap: 100_000,
                fuel_used: 500,
                lane_cap: 4,
            }],
            regions: vec![RegionSnap {
                id: 1,
                bytes: vec![0xEE; 2 * PAGE],
                sealed_write: false,
            }],
            pipes: vec![PipeSnap {
                id: 1,
                cap: 4096,
                buffered: b"hello".to_vec(),
                read_closed: false,
                write_closed: true,
            }],
            detached_children: vec![],
            twins: vec![],
            handles: vec![
                DurableHandleSnap {
                    handle: 0,
                    name: Some("memory".into()),
                    kind: DurableHandleKind::AddressSpace {
                        base: 0,
                        size: u64::MAX,
                    },
                },
                DurableHandleSnap {
                    handle: 1,
                    name: Some("freeze".into()),
                    kind: DurableHandleKind::FreezeAuthority,
                },
                DurableHandleSnap {
                    handle: 2,
                    name: Some("ring".into()),
                    kind: DurableHandleKind::SharedRegion {
                        region_idx: 0,
                        writable: true,
                    },
                },
                DurableHandleSnap {
                    handle: 3,
                    name: None,
                    kind: DurableHandleKind::RegionPost {
                        region_idx: 0,
                        off: 16,
                        badge: 0x04,
                    },
                },
                DurableHandleSnap {
                    handle: 4,
                    name: Some("jit".into()),
                    kind: DurableHandleKind::Jit { table_idx: 0 },
                },
                DurableHandleSnap {
                    handle: 5,
                    name: None,
                    kind: DurableHandleKind::JitCode {
                        table_idx: 0,
                        unit_idx: 0,
                    },
                },
                DurableHandleSnap {
                    handle: 6,
                    name: Some("alloc_lib".into()),
                    kind: DurableHandleKind::CompiledLibrary { digest: [0xA5; 32] },
                },
                DurableHandleSnap {
                    handle: 7,
                    name: Some("worker_prog".into()),
                    kind: DurableHandleKind::LinkedProgram { digest: [0x5A; 32] },
                },
                DurableHandleSnap {
                    handle: 8,
                    name: Some("loader".into()),
                    kind: DurableHandleKind::ModuleLoader,
                },
                DurableHandleSnap {
                    handle: 9,
                    name: Some("host_mod".into()),
                    kind: DurableHandleKind::Module {
                        digest: [0x11; 32],
                        module_ir: None,
                    },
                },
                DurableHandleSnap {
                    handle: 10,
                    name: None,
                    kind: DurableHandleKind::Module {
                        digest: [0x22; 32],
                        module_ir: Some(b"ir-bytes".to_vec()),
                    },
                },
            ],
            jit_table_log2: 6,
            jit_tables: vec![JitTableSnap {
                mem_log2: Some(18),
                units_left: 4095,
                bytes_left: (1 << 26) - 128,
                durable_mode: 1,
                units: vec![JitUnitSnap {
                    unit_ir: b"unit-ir-payload".to_vec(),
                    ref_slots: Some(vec![8, 9]),
                }],
                installed: vec![(10, 0)],
                live_ref_slots: vec![(8, 0), (9, 0)],
            }],
            host_caps: vec![("keyboard".into(), vec![1, 2, 3, 4])],
            context_frames: {
                let frame = FrameSnap {
                    unit_id: 0,
                    func: 0,
                    block: 0,
                    inst: 0,
                    invoke_flags: 0,
                    values: vec![],
                };
                vec![
                    ContextFramesSnap {
                        kind: ContextFramesKind::Root,
                        frames: vec![frame.clone()],
                        setjmps: vec![],
                        next_setjmp_token: 0,
                        upcall_depths: vec![],
                        pending_resume: false,
                        entry_pending_safepoint: false,
                        is_fiber: false,
                    },
                    ContextFramesSnap {
                        kind: ContextFramesKind::Thread(1),
                        frames: vec![frame.clone()],
                        setjmps: vec![],
                        next_setjmp_token: 0,
                        upcall_depths: vec![],
                        pending_resume: false,
                        entry_pending_safepoint: false,
                        is_fiber: false,
                    },
                    ContextFramesSnap {
                        kind: ContextFramesKind::Fiber(0),
                        frames: vec![frame.clone()],
                        setjmps: vec![],
                        next_setjmp_token: 0,
                        upcall_depths: vec![],
                        pending_resume: true,
                        entry_pending_safepoint: false,
                        is_fiber: true,
                    },
                    ContextFramesSnap {
                        kind: ContextFramesKind::ServeHandler(7),
                        frames: vec![frame],
                        setjmps: vec![],
                        next_setjmp_token: 0,
                        upcall_depths: vec![],
                        pending_resume: false,
                        entry_pending_safepoint: false,
                        is_fiber: false,
                    },
                ]
            },
            delta_base: None,
            passive_domains: vec![],
            svc_notify: Some(SvcNotifySnap {
                region_idx: 0,
                off: 24,
                badge: 0x10,
            }),
            pending_svc_reqs: vec![PendingSvcReqSnap {
                call_id: 8,
                export_idx: 0,
                op: 2,
                args: vec![11, -22],
                caller_domain_idx: Some(0),
            }],
            pending_calls: vec![
                PendingLiveCallSnap {
                    ctx_kind: ContextFramesKind::Root,
                    target_domain_idx: 0,
                    call_id: 7,
                    settled_reply: None,
                },
                PendingLiveCallSnap {
                    ctx_kind: ContextFramesKind::Thread(1),
                    target_domain_idx: 0,
                    call_id: 8,
                    settled_reply: None,
                },
            ],
            pending_passive: vec![],
            va_reservations: vec![VaReservationSnap {
                start: 1 << 17,
                len: 1 << 16,
            }],
            fiber_notify: Some(SvcNotifySnap {
                region_idx: 0,
                off: 32,
                badge: 0x20,
            }),
            demand_pager: Some(DemandPagerSnap {
                pager_export: 0,
                demand_limit: 65536,
            }),
        };

        let bytes = encode_runtime_artifact(&art);
        let decoded = decode_runtime_artifact(&bytes).expect("decode runtime artifact");
        assert_eq!(decoded, art);
        assert_eq!(
            encode_runtime_artifact(&decoded),
            bytes,
            "canonical re-encode must be byte-identical"
        );

        // Fail closed on wrong version or truncation.
        let mut bad_ver = bytes.clone();
        bad_ver[10] = 55;
        bad_ver[11] = 0;
        assert_eq!(
            decode_runtime_artifact(&bad_ver),
            Err(RuntimeSnapshotError::UnsupportedVersion(55))
        );
        assert_eq!(
            decode_runtime_artifact(&bytes[..bytes.len() - 1]),
            Err(RuntimeSnapshotError::Truncated)
        );

        // Fail closed on `jit_table_log2 > MAX_TABLE_LOG2` and out-of-range JIT handles.
        let mut bad_log2 = art.clone();
        bad_log2.jit_table_log2 = temen_ir::MAX_TABLE_LOG2 + 1;
        let bad_log2_bytes = encode_runtime_artifact(&bad_log2);
        assert!(matches!(
            decode_runtime_artifact(&bad_log2_bytes),
            Err(RuntimeSnapshotError::Malformed(_))
        ));

        let mut bad_handle = art;
        bad_handle.handles.push(DurableHandleSnap {
            handle: 6,
            name: None,
            kind: DurableHandleKind::JitCode {
                table_idx: 0,
                unit_idx: 99,
            },
        });
        let bad_handle_bytes = encode_runtime_artifact(&bad_handle);
        assert!(matches!(
            decode_runtime_artifact(&bad_handle_bytes),
            Err(RuntimeSnapshotError::Malformed(_))
        ));
    }
}
