//! Unified Temen runtime assembly crate (`#3187` / `#3196`).
//!
//! `temen-runtime` sits at the top of the acyclic runtime DAG:
//! `temen-kernel` (`#![forbid(unsafe_code)]`) -> engine crates (`temen-bytecode`, future Stage 1d
//! `temen-jit` / `temen-wasm-jit` / `OpOracle`) -> `temen-runtime`.
//!
//! It owns:
//! - The closed [`Engine`] dispatch enum (zero monomorphization bloat, mixed-engine domains).
//! - One [`driver::DomainWorld`] shared by both [`RunMode::Cooperative`] (single-threaded /
//!   wasm64-ready) and [`RunMode::Parallel`] (1:1 OS threads) Carriers (Invariant 15).
//! - Carrier-owned [`FuelCell`] chunking/refunding (Decision 30) and uniform `Context` execution
//!   across `Root`, `Thread`, and migratable `GuestFiber` (`FIBER_PARKED` status 3).

#![forbid(unsafe_code)]

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
mod cranelift;
pub mod debug;
pub mod driver;
pub mod durable;
pub mod jit;
pub mod ladder;
pub mod mem;
pub mod observe;
pub mod page_image;
pub mod parallel;
pub mod pic_link;
pub mod powerbox;
pub mod region;
pub mod std_caps;
pub mod tierup;

use std::sync::Arc;
use temen_bytecode::{compile_module, Code, CompileError};
use temen_ir::Module;
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, LifecycleHooks, Limits,
    NoopLifecycleHooks, Trap, WaitIndex,
};
use temen_verify::{verify_module, VerifyError};

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub use cranelift::{cranelift_osr_compiles, cranelift_v128_tierups};
pub use debug::{
    AccessSinkFn, BlockedOn, CapTape, CapTapeRecord, DebugStop, DebugThreadInfo, MemEvent,
    MemMapInfo, RewindEvent, RewindSinkFn, RuntimeDebugSession, SchedSinkFn, SchedTape,
    SchedTraceEvent, ScheduledWrite, StoppableTurn,
};
pub use driver::{
    probe_module_imports, validate_imports, validate_linked_imports, CoopPump, DomainSession,
    DomainWorld, PowerboxSlotKind, PowerboxSummary, PumpStep, RunOutput, SessionCheckpoint,
    TrapFrameLoc,
};
pub use durable::{module_digest, thaw, thaw_artifact, thaw_with_args, BackedMapping};
pub use jit::{
    unit_uses_ref_func, validate_and_link_unit, JitDurableMode, JitGrantConfig,
    DEFAULT_JIT_MAX_BLOB_BYTES, DEFAULT_JIT_MAX_UNITS,
};
pub use ladder::{CheckpointLadder, LadderRung};
pub use mem::BytecodeMem;
pub use mem::{SOFTMMU_PTE_READ, SOFTMMU_PTE_RW};
pub use observe::{
    BudgetNodeReport, DomainReport, DomainStateReport, DomainTreeReport, ExportedOfferReport,
    GrantReport, OfferEdgeReport, PipeEdgeReport, RegionEdgeReport,
};
pub use page_image::{LiveBackedPage, PageEntry, PageImage};
pub use parallel::{
    EmittedCall, EmittedTarget, ParallelPlatform, ParallelRun, ParallelStep, ParallelTier,
    ParallelTierRun, RunDoor, SpawnWindow, ThreadStart,
};
pub use pic_link::{
    alloc_library_unit, compile_library_bytecode, compile_library_from_wire_bytecode,
    gc_library_unit, link_libraries, link_libraries_closed, link_unit_digest, CompiledLibrary,
    LibraryLinkError, LinkedProgram, LIBTEMEN_ALLOC_BYTES, LIBTEMEN_GC_BYTES,
};
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub use pic_link::{
    compile_library_cranelift, compile_library_cranelift_cached,
    compile_library_cranelift_lazy_cached, compile_library_cranelift_with_opts,
    compile_library_from_wire_cranelift_with_opts, LibraryCompileOpts,
};
pub use powerbox::{
    CodeCap, GrantKind, HostMsgCapFactory, ImportSlotRule, InitialGrant, LiveOfferHandle,
    OfferPolicy, Runtime, VirtualClock,
};
pub use region::{PipeState, RuntimeSharedRegion, MAX_MINTED_REGION};
pub use std_caps::{
    CapRouter, DeclaredCapHub, DeclaredCapRequest, StdPowerbox, StdStreamSnapshot,
    STD_HANDLE_CLOCK, STD_HANDLE_EXIT, STD_HANDLE_MEMORY, STD_HANDLE_STDERR, STD_HANDLE_STDIN,
    STD_HANDLE_STDOUT,
};
pub use temen_bytecode::vm::BytecodeGotCall;
pub use temen_bytecode::Code as BytecodeCode;
#[cfg(feature = "callprof")]
pub use temen_bytecode::{callprof_reset, callprof_snapshot};
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub use temen_jit::CodeDir;
pub use temen_kernel;
pub use temen_kernel::trust::{TrustLabel, TrustPattern, TrustSet};
pub use temen_kernel::{Attestation, BackedRun, GuestMem, PageProt, PageRun, SharedBacking};
pub use temen_mem::Region;
pub use temen_snapshot::runtime::{
    apply_page_delta, artifact_digest, decode_runtime_artifact, decode_runtime_artifact_or_delta,
    diff_page_snaps, encode_delta_artifact, encode_delta_artifact_with_pages,
    encode_runtime_artifact, materialize_artifact_chain, ContextFramesKind, ContextFramesSnap,
    DeltaArchive, DeltaBaseSnap, DeltaEmitKind, DeltaFoldPolicy, DeltaRecord, DurableHandleKind,
    DurableHandleSnap, FrameSnap, FrameVal, JitTableSnap, JitUnitSnap, RuntimeArtifact,
    RuntimeSnapshotError, SetJmpSnap,
};
pub use tierup::{
    build_pagestate_table, build_pte_table_from_info, Footprint, Hotness, LeafEmitter, LeafOffer,
    LinkedEmitter, LinkedOffer, ModuleEmitter, ModuleOffer, OpParks, PageMapInfo, ProgramEmit,
    TierUpConfig, UnitSig,
};

/// Closed set of execution engines (Decision 5).
#[derive(Clone)]
pub enum Engine {
    Bytecode(Arc<Code>),
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    Cranelift(Arc<temen_jit::kernel_engine::CompiledKernelModule>),
}

impl Engine {
    /// Underlying verified IR module if retained on this compiled engine.
    pub(crate) fn source_module(&self) -> Option<&temen_ir::Module> {
        match self {
            Engine::Bytecode(c) => c.source_module.as_deref(),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => c.source_module.as_deref(),
        }
    }

    /// Synthesize an in-memory ELF64 + DWARF object for GDB/LLDB JIT registration (`#3203`).
    /// Empty for `Engine::Bytecode` or non-`-g` Cranelift modules.
    pub fn elf_object(&self) -> Vec<u8> {
        match self {
            Engine::Bytecode(_) => Vec::new(),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => c.elf_object(),
        }
    }

    /// Virtual address space / commit size of this engine's Cranelift JIT code arena (`#3006`,
    /// `0` for `Engine::Bytecode`).
    pub(crate) fn code_arena_bytes(&self) -> u64 {
        match self {
            Engine::Bytecode(_) => 0,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => c.code_arena_bytes(),
        }
    }

    /// Register `Engine::Cranelift` JIT code + DWARF with gdb/lldb via the GDB JIT interface
    /// (`#3203`). Unregisters cleanly when the returned guard is dropped.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn register_with_gdb(&self) -> Option<temen_jit::gdb::GdbRegistration> {
        match self {
            Engine::Bytecode(_) => None,
            Engine::Cranelift(c) => c.register_with_gdb(),
        }
    }

    /// Return a §2.2 demand-paged variant of this compiled module (reusing `cache` when supplied).
    /// `Engine::Bytecode` checks demand-paging dynamically via `MemView::demand_limit` so it
    /// returns `self.clone()` directly; `Engine::Cranelift` compiles/fetches its `demand_paged`
    /// artifact with inline access-table checks.
    pub fn compile_demand_paged(
        &self,
        #[allow(unused_variables)] cache: Option<&CodeCache>,
        #[allow(unused_variables)] size_override: Option<u8>,
    ) -> Result<Engine, BuildError> {
        match self {
            Engine::Bytecode(_) => Ok(self.clone()),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => {
                let effective_same_size =
                    size_override.is_none() || size_override == c.memory_size_log2;
                if c.demand_paged && effective_same_size {
                    return Ok(self.clone());
                }
                let Some(src) = c.source_module.as_deref() else {
                    return Err(BuildError::Cranelift(
                        temen_jit::kernel_engine::KernelCompileError::Unsupported(
                            "demand-paged compile requires base module source",
                        ),
                    ));
                };
                let owned_mod;
                let target_mod: &Module = if let Some(sz) = size_override {
                    if src.memory.map(|m| m.size_log2) != Some(sz) {
                        let mut m = src.clone();
                        if let Some(ref mut mc) = m.memory {
                            mc.size_log2 = sz;
                        }
                        owned_mod = m;
                        &owned_mod
                    } else {
                        src
                    }
                } else {
                    src
                };
                if let Some(cc) = cache {
                    cc.get_or_compile_cranelift_paged(target_mod, c.bound_mode)
                } else {
                    compile_cranelift_with_opts(target_mod, c.bound_mode, true)
                }
            }
        }
    }
}

/// How Carriers execute concurrent contexts in a domain.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunMode {
    /// Single-threaded cooperative round-robin Carrier (works identically on native and wasm64).
    Cooperative,
    /// Multi-threaded 1:1 OS-thread or custom-platform (e.g. Web Worker) Carriers sharing one
    /// `Domain` & `WaitIndex`.
    Parallel,
}

/// Source of the replacement executable image for a transactional `execve` / `pspawn`.
#[derive(Clone)]
pub enum ExecImageSource {
    /// Pre-granted `cap_id::MODULE` handle in the calling domain's powerbox.
    GrantedHandle(i32),
    /// Raw encoded `.temen` module bytes (e.g., a compiled memfs file); requires a
    /// `cap_id::MODULE_LOADER` capability in the calling domain's powerbox (else `-EACCES`).
    EncodedBytes(Arc<[u8]>),
    /// Pre-compiled [`Engine`] supplied directly by the personality / embedder.
    Compiled(Engine),
    /// Host-registered IR [`Module`] compiled on demand into the runtime's [`CodeCache`] (matching
    /// the calling domain's backend flavor, without requiring `ModuleLoader`).
    Module(Arc<Module>),
}

/// Callback invoked once on transactional image replacement commit with `(old_handle, new_handle)`
/// remap pairs.
pub type ExecCommitFn = Box<dyn FnOnce(&[(i32, i32)]) + Send>;

/// Callback invoked when a transactional process op rolls back before committing.
pub type RollbackFn = Box<dyn FnOnce() + Send>;

/// Two-phase transactional image replacement plan (`execve` / `pspawn` — `#3202`).
///
/// Phase 1 validates the target image, window fit, memory budget, carried handles, and strict
/// import bindings on fresh allocations without mutating the calling domain. Phase 2 invokes
/// `on_commit` with `(old_handle, new_handle)` remap pairs **only** once admission has succeeded;
/// on any failure `on_rollback` runs (if present) and the caller receives `-errno` unchanged.
pub struct ReplaceImagePlan {
    pub source: ExecImageSource,
    /// Optional packed args/envp blob written at `temen_ir::module_args_base()`.
    pub args_blob: Option<Vec<u8>>,
    /// Optional set of capability handles to keep across `execve`; `None` carries all handles.
    pub keep_handles: Option<Vec<i32>>,
    /// Optional explicit `(name, old_handle)` grants from `self.exec_module` (FORK.md §8.6),
    /// bound under `name` in the replacement image's powerbox for `self.resolve`.
    pub named_grants: Option<Vec<(String, i32)>>,
    /// Invoked once on commit with `(old_handle, new_handle)` pairs (rebases `brk`, clears
    /// handler mask stack, commits `argv`, remaps kept handles).
    pub on_commit: ExecCommitFn,
    /// Invoked if Phase 1 validation or admission fails before commit.
    pub on_rollback: Option<RollbackFn>,
}

/// Per-twin hooks and capability handler returned by a personality's `fork_factory` (`#3202`).
pub struct ForkedTwin {
    pub hooks: Arc<dyn LifecycleHooks>,
    pub caps: Arc<dyn CapHandler>,
    /// Invoked if the runtime fails to start the child after `fork_factory` ran (rollback).
    pub abandon: Option<RollbackFn>,
}

/// Factory signature minting per-process hooks/caps for a `fork` or `pspawn` child.
pub type TwinFactory =
    Box<dyn FnOnce(i32, DomainId, DomainControl, Arc<WaitIndex>) -> Option<ForkedTwin> + Send>;

/// Plan for cloning the calling domain (`fork` — `#3202`).
pub struct CloneDomainPlan {
    pub fork_factory: TwinFactory,
    /// Optional explicit child PID (`None` lets `Runtime` allocate monotonically starting at 2).
    pub child_pid: Option<i32>,
}

/// Plan for spawning a new process domain running a fresh image (`pspawn` — `#3202`).
pub struct SpawnProcessPlan {
    pub fork_factory: TwinFactory,
    pub image: ReplaceImagePlan,
    /// Optional explicit child PID (`None` lets `Runtime` allocate monotonically starting at 2).
    pub child_pid: Option<i32>,
}

pub use temen_mem::{host_page_size, host_region_granularity, SharedMem};

/// Target futex word read by [`FusedFutexWaitPlan`] during the Dekker-ordered equality check
/// (`#3312`).
#[derive(Clone)]
pub enum FusedWaitSource {
    /// 32-bit atomic word at `addr` in the caller's mapped guest memory window.
    GuestAddr(u64),
    /// 32-bit atomic word at `offset` directly inside a §13 `SharedRegion`.
    SharedRegion {
        region: Arc<crate::region::RuntimeSharedRegion>,
        offset: u64,
    },
}

/// Plan for a fused data-plane doorbell `notify+wait` / `signal+wait` crossing (`#3312`).
///
/// The engine executes [`temen_kernel::WaitIndex::notify_and_register_futex_checked`] once under
/// a single wait-table lock and delivers the futex wait status (`0` = `WAIT_OK`, `1` =
/// `WAIT_NOT_EQUAL`, `2` = `WAIT_TIMED_OUT`, `-EINTR` = interrupted) directly as the capability's
/// `i64` return value — never re-notifying on wakeup.
#[derive(Clone)]
pub struct FusedFutexWaitPlan {
    pub notify_key: temen_kernel::WaitKey,
    pub notify_count: u32,
    pub wait_key: temen_kernel::WaitKey,
    pub wait_source: FusedWaitSource,
    pub expected: i32,
    pub timeout_ns: i64,
}

/// Extended capability call outcome supporting `temen-runtime` domain process ops alongside
/// standard [`CapOutcome`].
pub enum CapResult {
    /// Zero-allocation empty ready reply (`[]`).
    Ready0,
    /// Zero-allocation single-scalar ready reply (`[v]`) — avoids 64-byte zero-fill and shrinks
    /// `CapResult` from 80 bytes to `<= 48` bytes (`#3286`).
    Ready1(i64),
    /// Zero-allocation two-scalar ready reply (`[a, b]`).
    Ready2(i64, i64),
    /// Standard kernel outcome (`Ready`, `Park`, `Trap`).
    Kernel(CapOutcome),
    /// Two-phase transactional image replacement (`execve`).
    ReplaceImage(Box<ReplaceImagePlan>),
    /// Clone the calling domain (`fork`): returns `child_pid` in parent, `0` in child.
    CloneDomain(Box<CloneDomainPlan>),
    /// Spawn a new process domain running a fresh image (`pspawn`): returns `child_pid`.
    SpawnProcess(Box<SpawnProcessPlan>),
    /// Mint a host-supplied [`temen_mem::SharedMem`] (e.g. `host_fs_mmap`'s `FS_MAP_REGION`) into
    /// the calling domain's powerbox as a §13 `SharedRegion` and return its handle.
    MintSharedRegion {
        mem: Box<temen_mem::SharedMem>,
        outside_writers: bool,
    },
    /// Mint a host-owned capability object directly into the calling domain's powerbox
    /// (`cap_id::GUEST_IMPL_BASE`) and return its handle (`#3330`). Re-grantable down the grant
    /// graph (`Instantiator.spawn`, `Instantiator.grant`, `ValType::Cap`, Invariant 3).
    MintHostCap(Arc<dyn CapHandler>),
    /// Retire a powerbox handle owned by the calling domain (dropping its [`CapEntry`] so e.g.
    /// `PipeEndHandle` refcounts decrement and wake EOF/EPIPE peers immediately) and deliver
    /// `result` as the capability return value (`#2885`).
    CloseHandleAndReturn { handle: i32, result: i64 },
    /// Fused doorbell `notify+wait` / `signal+wait` crossing (`#3312`).
    FusedFutexWait(Box<FusedFutexWaitPlan>),
}

const _: () = assert!(std::mem::size_of::<CapResult>() <= 48);

impl CapResult {
    /// Zero-allocation empty ready reply (`[]`).
    #[inline]
    pub const fn ready0() -> Self {
        Self::Ready0
    }

    /// Zero-allocation single-scalar ready reply (`[v]`).
    #[inline]
    pub const fn ready1(v: i64) -> Self {
        Self::Ready1(v)
    }

    /// Zero-allocation two-scalar ready reply (`[a, b]`).
    #[inline]
    pub const fn ready2(a: i64, b: i64) -> Self {
        Self::Ready2(a, b)
    }

    /// Build a ready reply from a slice, staying allocation-free for `<= 2` words.
    #[inline]
    pub fn ready_slice(vals: &[i64]) -> Self {
        match vals {
            [] => Self::Ready0,
            [a] => Self::Ready1(*a),
            [a, b] => Self::Ready2(*a, *b),
            many => Self::Kernel(CapOutcome::Ready(many.to_vec())),
        }
    }
}

/// Host capability dispatch hook for `call.cap`.
///
/// Receives the domain's safe [`GuestMem`] handle uniformly across both `Engine::Bytecode` and
/// `Engine::Cranelift` (`None` only for memoryless modules).
pub trait CapHandler: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    fn call(
        &self,
        domain: DomainId,
        ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapOutcome;

    /// Extended dispatch allowing personalities (`temen-posix`) to request domain-level process
    /// ops (`ReplaceImage` / `CloneDomain` / `SpawnProcess`). Defaults to [`Self::call`].
    #[allow(clippy::too_many_arguments)]
    fn call_ex(
        &self,
        domain: DomainId,
        ctx: ContextId,
        handle: i32,
        type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn GuestMem>,
    ) -> CapResult {
        CapResult::Kernel(self.call(domain, ctx, handle, type_id, op, args, mem))
    }

    /// Whether [`Self::call_fast`] handles hot synchronous scalar calls (`nargs <= 2`,
    /// `nresults <= 1`, no guest-memory access needed, `#3286`). Queried once per activation so
    /// handlers that only implement [`Self::call`]/[`Self::call_ex`] pay zero extra dispatch cost.
    #[inline]
    fn supports_call_fast(&self) -> bool {
        false
    }

    /// Optional register-ABI fast path for synchronous scalar calls (`nargs <= 2 && nresults <= 1`):
    /// all inputs pass in SysV integer registers (`rdi..r9`) and `Option<i64>` returns in
    /// `(rax, rdx)` with zero `sret`, zero stack spills, and zero `CapResult` construction.
    /// Return `Some(val)` on fast hit, or `None` to fall through to [`Self::call_ex`].
    #[inline]
    fn call_fast(&self, _handle: i32, _type_id: u32, _op: u32, _a0: i64, _a1: i64) -> Option<i64> {
        None
    }

    /// Optional pure-scalar direct function pointer (`(a0, a1) -> i64`, never traps, never parks,
    /// never mutates guest memory or fuel) for hot synchronous ops (`#3413`, D45).
    ///
    /// When returned for a verified host-terminated capability resolution (and no external
    /// powerbox interposition is active), `CraneliftBridge` caches it inline keyed by
    /// `(powerbox_epoch, handle, type_id, op)` so subsequent calls bypass both TLS MRU lookup and
    /// `dyn CapHandler` virtual dispatch.
    #[inline]
    fn direct_scalar_fn(
        &self,
        _handle: i32,
        _type_id: u32,
        _op: u32,
    ) -> Option<fn(i64, i64) -> i64> {
        None
    }

    /// Re-check whether a [`CapOutcome::Park`] wait on `key` is still unmet. Invoked under the
    /// `WaitIndex` shard lock before parking so a concurrent wake cannot be lost.
    fn still_waiting(&self, _key: temen_kernel::WaitKey) -> bool {
        true
    }

    /// Whether `domain` currently has an in-flight external/offloaded call whose completion will
    /// notify a waitable. Deadlock detection queries this per **live** domain so an ended domain's
    /// abandoned offload never suppresses deadlock detection (`#2480`).
    fn has_in_flight_for_domain(&self, _domain: DomainId) -> bool {
        false
    }

    /// Returns `true` when this [`CapHandler`] owns an external embedder powerbox / import table
    /// (e.g. `temen-run`'s Stage 2e cutover bridge), delegating `CAP_IMPORT_TYPE_ID` /
    /// `CAP_SELF_TYPE_ID` / `CAP_DYN_TYPE_ID` / `CAP_IMPORT_ATTACH_TYPE_ID` directly to
    /// [`Self::call_ex`]. Defaults to `false` (strict fail-closed `Powerbox` binding).
    fn handles_external_powerbox(&self) -> bool {
        false
    }

    /// Optional durability gate checked before both durable freeze (`validate_durable_cut`) and
    /// in-memory `DomainSession::capture_checkpoint` (`#3391`). Return `Err(reason)` if this
    /// handler owns non-serializable live host state (such as a live WebGPU device).
    fn check_durable(&self) -> Result<(), &'static str> {
        Ok(())
    }

    /// Optional durable host-capability state blobs carried in snapshot `TAG_HOST_CAPS`
    /// (`#1455`, `#1458`, `#3318`). Returned `(name, state_bytes)` pairs are sorted canonically
    /// by `name` on encode.
    fn snapshot_host_caps(&self) -> Vec<(String, Vec<u8>)> {
        Vec::new()
    }

    /// Restore host-capability state blobs from an untrusted snapshot's `TAG_HOST_CAPS`
    /// (`#3318`). Implementations MUST treat `caps` as untrusted and return `Err(reason)` on
    /// malformed data (causing thaw to fail closed).
    fn restore_host_caps(&self, _caps: &[(String, Vec<u8>)]) -> Result<(), &'static str> {
        Ok(())
    }

    /// Whether a call to `(handle, type_id, op)` must re-execute against rewound host/memory
    /// state during deterministic debugger replay (`true` for side-effecting or memory-writing
    /// capabilities like `Stream`, `MemFs`, `Exit`; `false` for scalar / host-answered
    /// inputs like `Clock` and `DeclaredCapHub` whose park spans and return values replay from
    /// `CapTape` (`#2558`).
    fn reexec_on_replay(&self, _handle: i32, _type_id: u32, _op: u32) -> bool {
        false
    }

    /// Invoked when a guest replaces its own image via `CAP_SELF` op 14 (`exec_module`), passing
    /// the `(old_handle, new_handle)` remap table of carried capabilities so personalities (e.g.
    /// `temen-posix`) can re-base their heap, clear handler masks, and remap `CorePipeToken`s.
    fn on_exec_commit(&self, _remap_pairs: &[(i32, i32)]) {}

    /// Leaf-tier-up parking classification for a call to `(handle, type_id)`.
    fn handler_parks(&self, _handle: i32, _type_id: u32) -> OpParks {
        OpParks::Never
    }

    /// Optional personality-specific parking classification for a named import bound to
    /// `(handle, type_id)` (e.g. `temen-posix` classifying `__px_read`/`__px_waitpid`).
    fn import_parks(&self, _handle: i32, _type_id: u32, _name: &str) -> Option<OpParks> {
        None
    }

    /// Optional per-op parking classification for a direct inline `call.cap` on a non-builtin
    /// interface (`>= cap_id::GUEST_IMPL_BASE`), returning `None` to fall back to
    /// [`Self::host_procs_park`].
    fn cap_op_parks(&self, _type_id: u32, _op: u32) -> Option<OpParks> {
        None
    }

    /// Conservative parking classification across all non-builtin host capability handlers
    /// reachable via dynamic inline `call.cap` handles (`>= cap_id::GUEST_IMPL_BASE`).
    fn host_procs_park(&self) -> OpParks {
        OpParks::Never
    }

    /// True if `Stream(In)` reads may park waiting for external input (blocking stdin).
    fn stdin_blocking(&self) -> bool {
        false
    }

    /// Bind this capability handler to the grantee domain's [`temen_kernel::CapPool`]
    /// (`Budget.mem`, `#2306`). Invoked once when the domain is created; returning `Err(errno)`
    /// refuses the grant.
    fn bind_pool(&self, _pool: temen_kernel::CapPool) -> Result<(), i64> {
        Ok(())
    }

    /// Bind this capability handler to the root domain's [`DomainControl`] before execution starts
    /// (and after thaw), so event-driven handlers returning [`CapOutcome::Park`] can wake parked
    /// guest contexts via [`DomainControl::notify_object_all`] from external host threads.
    fn bind_control(&self, _domain: DomainId, _ctl: DomainControl) {}
}

/// Default capability handler when no capabilities are granted: fails closed with `CapFault`.
pub struct NoopCapHandler;

impl CapHandler for NoopCapHandler {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        _op: u32,
        _args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        CapOutcome::Trap(Trap::CapFault)
    }
}

/// Callback invoked once when the root [`DomainWorld`] is constructed, handing the embedder /
/// personality its [`DomainControl`] before execution begins.
pub type OnDomainCreated = Arc<dyn Fn(DomainId, DomainControl) + Send + Sync>;

/// Factory minting a custom backing [`temen_mem::Region`] of `2^size_log2` initial bytes for each
/// detached child window (e.g. `browser/`'s `child_window`, which gives each child a growable
/// `WebAssembly.Memory` bounded by `temen_set_mem_grant`, `#1414 5d`). Returning `None` refuses
/// the child spawn.
pub type ChildWindowFactory = Arc<dyn Fn(u8) -> Option<Arc<temen_mem::Region>> + Send + Sync>;

/// Per-domain window and dispatch-table geometry passed to [`JitWasmEmitter`] (`#1296`) so a
/// §14 child compiling a §22 unit emits against its own `(win_log2, table_log2)` rather than the
/// root domain's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitEmitGeometry {
    pub win_log2: Option<u8>,
    pub table_log2: Option<u8>,
}

/// Optional browser wasm-JIT emitter invoked whenever a §22 guest-JIT unit is compiled, returning
/// emitted wasm bytes (`Some`) so `CoopPump` can surface `PumpStep::JitInvoke` on invoke.
/// Receives the unit IR, its reserved per-function `ref.func` dispatch-table slots (if any), and
/// the invoking domain's [`JitEmitGeometry`].
pub type JitWasmEmitter =
    Arc<dyn Fn(&Module, Option<&[u32]>, JitEmitGeometry) -> Option<Arc<[u8]>> + Send + Sync>;

/// Configuration for running a compiled [`Engine`] module in a [`DomainWorld`].
pub struct RunConfig {
    /// 3-dimension durable budget ceiling (`mem`, `fuel`, `tasks`) + D66 `lanes`.
    pub limits: Limits,
    /// Fuel chunk drawn per Carrier from `BudgetTree` (refunded on yield/park/exit — Decision 30).
    pub fuel_chunk: u64,
    /// Cooperative safepoint quantum before round-robin handoff (`RunMode::Cooperative`).
    pub quantum: u32,
    /// Execution Carrier mode (`Cooperative` or `Parallel`).
    pub mode: RunMode,
    /// Optional window size override (`log2` bytes) replacing the module's declared `memory.size_log2`.
    pub memory_size_log2: Option<u8>,
    /// Optional virtual-address reservation ceiling (`log2` bytes, `>= module.memory.size_log2`)
    /// so capabilities can extend guest memory via [`GuestMem::grow`].
    pub reserved_size_log2: Option<u8>,
    /// Optional low-window initial memory prefix seeded before entry (after `initial_data`, skipping
    /// the NULL guard page).
    pub init_mem: Option<Vec<u8>>,
    /// Optional §3e packed `argv`/`envp` blob seeded at `temen_ir::module_args_base()` before root
    /// entry.
    pub args_blob: Option<Vec<u8>>,
    /// Optional pre-allocated [`temen_mem::Region`] (e.g. `browser/` `Region::Foreign` or
    /// `Region::shared`) mounted directly as the backing window for `Engine::Bytecode`.
    pub external_region: Option<Arc<temen_mem::Region>>,
    /// When `external_region` is set, whether to copy `initial_data` segments into it (`true` by
    /// default; `false` for warm-snapshot restores whose bytes are already seeded).
    pub external_region_seed: bool,
    /// Optional initial page-map entries `(byte_offset, kind)` (`0 = Ro`, `1 = Rw`, `2 = Unmapped`)
    /// applied to `external_region` on open (warm-snapshot and reactor restores).
    pub external_region_page_map: Option<Vec<(u64, u8)>>,
    /// Optional factory minting a custom [`temen_mem::Region`] for each detached child window
    /// (inherited by all descendant domains in the runtime).
    pub child_window: Option<ChildWindowFactory>,
    /// Number of emitted-tier execution contexts reserved in each foreign detached child window
    /// header (`#2443`; slot `0` is the child's root task, slots `1..n` serve concurrent spawned
    /// child threads; defaults to `1`).
    pub child_window_contexts: u32,
    /// Optional wall-clock deadline enforced via `DomainControl::kill()` on native targets.
    #[cfg(not(target_family = "wasm"))]
    pub deadline: Option<std::time::Duration>,
    /// Optional injectable monotonic virtual clock (`#3381`) replacing real OS time for guest
    /// deadlines and (when attached to [`StdPowerbox`]) `Clock.now` reads.
    pub virtual_clock: Option<Arc<VirtualClock>>,
    /// Optional monotonic wall-clock hook (`() -> u64` nanoseconds) for `wasm32 +atomics` hosts
    /// running off the browser main thread (e.g., private-memory Web Workers, `#2576`) where
    /// blocking `Condvar::wait_timeout` (`memory.atomic.wait32`) is legal. Ignored when
    /// [`Self::virtual_clock`] is set or under non-blocking [`CoopPump`].
    pub wall_clock: Option<fn() -> u64>,
    /// Opt-in domain-tree and telemetry observation (`#3407`). When `true`, records every domain
    /// (root + §14 children), grants, offers, budgets, pipe-tap previews, and regular counters
    /// into [`RunOutput::domain_tree`] and live `domain_tree_report()` queries. Defaults to
    /// `false` (zero hot-path overhead).
    pub observe_domains: bool,
    /// 4 OS-neutral lifecycle hooks (default: [`NoopLifecycleHooks`]).
    pub hooks: Arc<dyn LifecycleHooks>,
    /// Capability handler for `call.cap` (default: [`NoopCapHandler`]).
    pub caps: Arc<dyn CapHandler>,
    /// Initial powerbox grants installed into the root domain (Stage 2b, `#3201`).
    pub initial_grants: Vec<InitialGrant>,
    /// Optional `(alias, target)` capability name aliases applied after `initial_grants` are
    /// inserted (e.g. canonical names `"stdout"` / `"stdin"` aliasing custom import names).
    pub grant_aliases: Vec<(String, String)>,
    /// Optional per-slot explicit manifest binding overrides (`ImportSlotRule::NamedOp` /
    /// `ImportSlotRule::Template`) matching `module.imports` order.
    pub import_slot_rules: Vec<Option<ImportSlotRule>>,
    /// Optional hook receiving `(root_domain_id, root_ctl)` before the root begins executing
    /// (lets personalities like `temen-posix` drive `set_paused`, `interrupt_parks`, `arm_upcall`,
    /// `kill`, and object notifications cleanly).
    pub on_domain_created: Option<OnDomainCreated>,
    /// When `true`, `RunMode::Cooperative` waits on the runtime doorbell instead of settling as a
    /// deadlock when all domains are parked/paused (used for interactive terminals / external
    /// signal feeders).
    pub external_wake: bool,
    /// Optional 32-byte module digest (`module_digest(&instrumented_module)`) bound into any
    /// captured durable snapshot artifact (`#3203`).
    pub module_digest: Option<[u8; 32]>,
    /// Optional shared [`CodeCache`] deduplicating module compilations across runs, `execve`,
    /// `ModuleLoader`, and §14 child spawns (inherited by all descendant domains in the runtime).
    pub code_cache: Option<Arc<CodeCache>>,
    /// Optional browser wasm-JIT emitter for §22 guest-JIT units (`PumpStep::JitInvoke`).
    pub jit_wasm_emitter: Option<JitWasmEmitter>,
    /// Minimum shared dispatch-table size (`log2`, `0` = default) for browser B2 tier-up.
    pub jit_table_log2: u8,
    /// Optional [`DeclaredCapHub`] for host-completed async capabilities (`PumpStep::CapPark`).
    pub declared_caps: Option<Arc<DeclaredCapHub>>,
    /// Optional custom platform for [`RunMode::Parallel`] (e.g. `wasm32 + atomics` Web Workers).
    pub parallel_platform: Option<ParallelPlatform>,
    /// Optional emitted-tier configuration for [`RunMode::Parallel`] (e.g. browser wasm-JIT on Workers).
    pub parallel_tier: Option<ParallelTier>,
    /// Optional non-blocking control door (`RunDoor::stop` / `RunDoor::wake`) for [`ParallelRun`].
    pub run_door: Option<Arc<RunDoor>>,
    /// Optional explicit worker count reported by `self.parallelism` (`CAP_SELF` op 19) in
    /// [`RunMode::Parallel`] (overrides `std::thread::available_parallelism` on wasm32 + atomics).
    pub workers: Option<usize>,
    /// When `true`, this domain is **held** (`#2695`): after its entry returns, it rests with a
    /// shared `Single` activation gate serving both external [`DomainSession::call_held`] calls and
    /// internal `CapKind::LiveOffer` calls on the caller's thread until explicitly finished.
    pub held: bool,
    /// Optional explicit [`Attestation`] stamped onto the root domain before entry (defaults to
    /// [`Attestation::default()`]).
    pub attestation: Option<Attestation>,
    /// Optional non-seed page protection / tail-page / premapped-region overlay applied onto the
    /// root window right after `init_mem` (used when starting from a captured `MemLayout`).
    pub init_pages: Option<InitPages>,
    /// Optional initial powerbox handle-table slot generations (preserving revoked handle
    /// tombstones and exact slot numbers when bridging a pre-populated powerbox).
    pub initial_slot_generations: Vec<u32>,
    /// Optional per-grant slot indices parallel to [`Self::initial_grants`] when
    /// [`Self::initial_slot_generations`] is non-empty.
    pub initial_grant_slots: Vec<u32>,
    /// Optional OS page-run / mapping ceiling enforced via `HostMemCaps` (`#2268`).
    pub max_mappings: Option<u64>,
    /// Optional pre-enqueued serve requests seeded into the root domain's `ServeQueue` before
    /// entry (`Host::svc_enqueue` bridge).
    pub initial_svc_requests: Vec<InitialSvcRequest>,
    /// Optional pre-populated §22 Guest-JIT tables (e.g. restored from a durable snapshot via
    /// `Host` bridge), reconstructed via [`DomainJitState::restore_from_snapshot`].
    pub initial_jit_tables: Vec<temen_snapshot::runtime::JitTableSnap>,
    /// Optional domain end-notification post (`#1936`) restored for a thawed detached child.
    pub initial_end_post: Option<(Arc<RuntimeSharedRegion>, u32, u64)>,
    /// Explicitly emptied capability grant names (`GRANT_EMPTY`, `#2219`) preserved across thaw.
    pub empty_grants: Vec<String>,
    /// Explicit durable-run override (`Some(false)` = non-durable run, `#2164`).
    pub durable_run: Option<bool>,
    /// `#3547`: true when the host drives `temen-wasm-jit` cooperative freeze unwind
    /// (`BounceHost::freezable == true` + `CoopPump::deliver_tierup_freeze`), lifting the `#3343`
    /// decline while `FreezeAuthority` is held. Defaults to `false` (fail-closed).
    pub wasm_freeze_unwind: bool,
    /// Optional embedder factory for guest-minted §13 `SharedRegion` backings
    /// (`AddressSpace.create_region`, `#2306`). When set, its `Err(errno)` (e.g. `-EMFILE` on
    /// process descriptor-pool exhaustion) is returned directly to the guest.
    pub region_factory: Option<RegionFactory>,
    /// When `true`, the domain's `Powerbox` is authoritative even if `initial_grants` is empty:
    /// any handle absent from the powerbox (`Named::Forged`) traps `CapFault` instead of falling
    /// through to `caps` (enforces I2 for `Host`-translated runs).
    pub strict_powerbox: bool,
    /// §10.2 direct handoff (`#2490` / `#2852`): when `true` (default), a live-offer call or
    /// demand-page fault targeting a server parked in an empty untimed `svc.wait` runs a
    /// statically proven never-parking handler inline on the caller's carrier instead of waking
    /// the server thread, deferring the `svc.wait` wake until `HANDOFF_WAKE_BOUND` or caller
    /// park/exit. Set `false` to force the queued transport for differential testing.
    pub handoff: bool,
    /// Bounded timeout for draining already-in-flight external `LiveOffer` RPCs during a
    /// `DrainingExternal` freeze barrier (`#3373`). Defaults to `Some(500ms)`; `Some(Duration::ZERO)`
    /// fails closed immediately if any external RPC is still open.
    #[cfg(not(target_family = "wasm"))]
    pub freeze_drain_timeout: Option<std::time::Duration>,
}

/// Optional factory for guest-minted §13 `SharedRegion` backings (`AddressSpace.create_region`).
pub type RegionFactory =
    Arc<dyn Fn(usize) -> Result<Arc<dyn temen_kernel::SharedBacking>, i64> + Send + Sync>;

/// Output cell receiving the [`temen_kernel::SvcReplySlot`] for a pre-enqueued serve request.
pub type SvcReplySlotCell = Arc<std::sync::Mutex<Option<Arc<temen_kernel::SvcReplySlot>>>>;

/// One pre-enqueued serve request seeded into a domain's `ServeQueue` before entry.
#[derive(Clone)]
pub struct InitialSvcRequest {
    pub export_idx: u32,
    pub op: u32,
    pub args: Vec<i64>,
    pub reply_slot: SvcReplySlotCell,
}

/// Non-seed page overlay applied to a fresh root window during [`DomainWorld::new`].
#[derive(Clone, Default)]
pub struct InitPages {
    /// Per-page protections over `[0, dense_prots.len() * page_size)`.
    pub dense_prots: Vec<temen_kernel::PageProt>,
    /// Sparse tail pages past the declared window: `(offset, prot, optional_bytes)`.
    pub tail_pages: Vec<(u64, temen_kernel::PageProt, Option<Vec<u8>>)>,
    /// Pre-mapped §13 shared-region ranges: `(win_off, region_off, len, writable, region)`.
    pub premap_regions: Vec<(u64, u64, u64, bool, Arc<RuntimeSharedRegion>)>,
}

/// Reply from a held-domain activation ([`DomainSession::call_held`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeldCallOutcome {
    /// Handler returned normally with these result words.
    Results(Vec<i64>),
    /// Call failed with a negative errno (`-EINVAL`, `-EBADF`/`CAP_REVOKED`, `-EAGAIN`).
    Failed(i64),
}

impl Default for RunConfig {
    fn default() -> RunConfig {
        RunConfig {
            limits: Limits::default(),
            fuel_chunk: 4096,
            quantum: 4096,
            mode: RunMode::Cooperative,
            memory_size_log2: None,
            reserved_size_log2: None,
            init_mem: None,
            args_blob: None,
            external_region: None,
            external_region_seed: true,
            external_region_page_map: None,
            child_window: None,
            child_window_contexts: 1,
            #[cfg(not(target_family = "wasm"))]
            deadline: None,
            virtual_clock: None,
            wall_clock: None,
            observe_domains: false,
            hooks: Arc::new(NoopLifecycleHooks),
            caps: Arc::new(NoopCapHandler),
            initial_grants: Vec::new(),
            grant_aliases: Vec::new(),
            import_slot_rules: Vec::new(),
            on_domain_created: None,
            external_wake: false,
            module_digest: None,
            code_cache: None,
            jit_wasm_emitter: None,
            jit_table_log2: 0,
            declared_caps: None,
            parallel_platform: None,
            parallel_tier: None,
            run_door: None,
            workers: None,
            held: false,
            attestation: None,
            init_pages: None,
            initial_slot_generations: Vec::new(),
            initial_grant_slots: Vec::new(),
            max_mappings: None,
            initial_svc_requests: Vec::new(),
            initial_jit_tables: Vec::new(),
            initial_end_post: None,
            empty_grants: Vec::new(),
            durable_run: None,
            wasm_freeze_unwind: false,
            region_factory: None,
            strict_powerbox: false,
            handoff: true,
            #[cfg(not(target_family = "wasm"))]
            freeze_drain_timeout: Some(std::time::Duration::from_millis(500)),
        }
    }
}

impl RunConfig {
    /// Grant the §22 Guest-JIT capability (`"jit"`, `cap_id::JIT`) with `table_log2` dispatch
    /// table reservation (`0` = no `install` room, `<= MAX_TABLE_LOG2`).
    pub fn with_jit(mut self, table_log2: u8) -> Self {
        self.initial_grants.push(InitialGrant {
            name: "jit".to_string(),
            kind: GrantKind::Jit(JitGrantConfig::new(table_log2)),
        });
        self
    }

    /// Grant §22 Guest-JIT with custom [`JitGrantConfig`] (custom quotas or durable mode).
    pub fn with_jit_config(mut self, config: JitGrantConfig) -> Self {
        self.initial_grants.push(InitialGrant {
            name: "jit".to_string(),
            kind: GrantKind::Jit(config),
        });
        self
    }

    /// Grant §22 Guest-JIT allowing freeze/thaw of verified guest-JIT units (`JitDurableMode::Strict`).
    pub fn with_jit_durable(self, table_log2: u8) -> Self {
        self.with_jit_config(
            JitGrantConfig::new(table_log2).with_durable_mode(JitDurableMode::Strict),
        )
    }

    /// Grant §22 Guest-JIT allowing freeze/thaw (`JitDurableMode::AssumeConfined`).
    pub fn with_jit_durable_confined(self, table_log2: u8) -> Self {
        self.with_jit_config(
            JitGrantConfig::new(table_log2).with_durable_mode(JitDurableMode::AssumeConfined),
        )
    }
}

/// Failure when verifying or compiling a [`Module`] into an [`Engine`].
#[derive(Debug)]
pub enum BuildError {
    Decode(temen_encode::DecodeError),
    Verify(VerifyError),
    Compile(CompileError),
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    Cranelift(temen_jit::kernel_engine::KernelCompileError),
}

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BuildError::Decode(e) => write!(f, "decode error: {e:?}"),
            BuildError::Verify(e) => write!(f, "verify error: {e:?}"),
            BuildError::Compile(e) => write!(f, "compile error: {e}"),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            BuildError::Cranelift(e) => write!(f, "cranelift compile error: {e}"),
        }
    }
}

impl std::error::Error for BuildError {}

/// Verify `module` and compile it to `Engine::Bytecode`.
pub fn compile_bytecode(module: &Module) -> Result<Engine, BuildError> {
    verify_module(module).map_err(BuildError::Verify)?;
    let code = compile_module(module).map_err(BuildError::Compile)?;
    Ok(Engine::Bytecode(Arc::new(code)))
}

/// Compile an already-verified, `Arc`-wrapped [`Module`] to `Engine::Bytecode` without re-verifying
/// or cloning the IR AST (`#3589`), optionally attaching a precomputed content digest for tier-up
/// program registration.
pub fn compile_bytecode_verified_arc(
    module: Arc<Module>,
    module_digest: Option<[u8; 32]>,
) -> Result<Engine, BuildError> {
    let mut code = temen_bytecode::compile_module_arc(module).map_err(BuildError::Compile)?;
    code.module_digest = module_digest;
    Ok(Engine::Bytecode(Arc::new(code)))
}

/// Decode, verify, and compile wire-encoded runnable module bytes to `Engine::Bytecode` (`#3470`,
/// `#3473` zero-clone `Arc<Module>` hand-off).
pub fn compile_bytecode_from_wire(wire: &[u8]) -> Result<Engine, BuildError> {
    let module = temen_encode::decode_module(wire).map_err(BuildError::Decode)?;
    verify_module(&module).map_err(BuildError::Verify)?;
    let code = temen_bytecode::compile_module_arc(Arc::new(module)).map_err(BuildError::Compile)?;
    Ok(Engine::Bytecode(Arc::new(code)))
}

/// Verify `module` and compile it to `Engine::Cranelift` with default entry-hoisted
/// `BoundMode::DynamicVmCtx` (Stage 1d `#3197`, Stage 4 PIC-ready).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_cranelift(module: &Module) -> Result<Engine, BuildError> {
    compile_cranelift_with_mode(module, temen_jit::kernel_engine::BoundMode::DynamicVmCtx)
}

/// Like [`compile_cranelift`], sharing the caller's `Arc<Module>` so the JIT does not clone the
/// IR AST into `source_module` / `LazyFuncSource::Ast` (`#2825`).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_cranelift_arc(module: &Arc<Module>) -> Result<Engine, BuildError> {
    compile_cranelift_with_kernel_opts(
        module,
        temen_jit::kernel_engine::KernelCompileOpts {
            bound_mode: temen_jit::kernel_engine::BoundMode::DynamicVmCtx,
            module_arc: Some(module),
            ..Default::default()
        },
    )
}

/// Verify `module` and compile it to `Engine::Cranelift` with an explicit [`BoundMode`].
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_cranelift_with_mode(
    module: &Module,
    mode: temen_jit::kernel_engine::BoundMode,
) -> Result<Engine, BuildError> {
    compile_cranelift_with_opts(module, mode, false)
}

/// Verify `module` and compile it to `Engine::Cranelift` with explicit `BoundMode` and §2.2
/// `demand_paged` inline access-table checks.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_cranelift_with_opts(
    module: &Module,
    mode: temen_jit::kernel_engine::BoundMode,
    demand_paged: bool,
) -> Result<Engine, BuildError> {
    compile_cranelift_with_opts_cached(module, mode, demand_paged, None)
}

/// Like [`compile_cranelift_with_opts`], additionally consulting an on-disk [`temen_jit::CodeDir`]
/// (temen#2452) to replay validated machine code across processes.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_cranelift_with_opts_cached(
    module: &Module,
    mode: temen_jit::kernel_engine::BoundMode,
    demand_paged: bool,
    code_dir: Option<&temen_jit::CodeDir>,
) -> Result<Engine, BuildError> {
    compile_cranelift_with_full_opts(module, mode, demand_paged, true, code_dir, None)
}

/// Verify and compile `module` to `Engine::Cranelift` with consolidated [`KernelCompileOpts`].
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_cranelift_with_kernel_opts(
    module: &Module,
    opts: temen_jit::kernel_engine::KernelCompileOpts<'_>,
) -> Result<Engine, BuildError> {
    verify_module(module).map_err(BuildError::Verify)?;
    let compiled = temen_jit::kernel_engine::compile_kernel_module_with_opts(module, opts)
        .map_err(BuildError::Cranelift)?;
    Ok(Engine::Cranelift(Arc::new(compiled)))
}

/// Scan and compile wire-encoded runnable module bytes directly to `Engine::Cranelift` without
/// upfront AST decoding or IR re-encoding (`#3470`).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_cranelift_from_wire_with_kernel_opts(
    wire: Arc<[u8]>,
    opts: temen_jit::kernel_engine::KernelCompileOpts<'_>,
) -> Result<Engine, BuildError> {
    let compiled = temen_jit::kernel_engine::compile_kernel_module_from_wire(wire, opts)
        .map_err(BuildError::Cranelift)?;
    Ok(Engine::Cranelift(Arc::new(compiled)))
}

/// Like [`compile_cranelift_with_opts_cached`], accepting an explicit `freezable` toggle (`#3411`)
/// and an optional `precomputed_digest` (`#3415`) so callers that already hashed `module` skip
/// re-encoding it on `CodeDir` lookups.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_cranelift_with_full_opts(
    module: &Module,
    mode: temen_jit::kernel_engine::BoundMode,
    demand_paged: bool,
    freezable: bool,
    code_dir: Option<&temen_jit::CodeDir>,
    precomputed_digest: Option<[u8; 32]>,
) -> Result<Engine, BuildError> {
    compile_cranelift_with_kernel_opts(
        module,
        temen_jit::kernel_engine::KernelCompileOpts {
            bound_mode: mode,
            demand_paged,
            freezable,
            lazy: false,
            min_reserved_log2: None,
            memory_size_log2: None,
            code_dir,
            precomputed_digest,
            module_arc: None,
            ..Default::default()
        },
    )
}

/// Fail-closed predicate determining whether a Cranelift compile of `module` under `cfg` needs
/// cold-path `TRAP_FREEZE` `FrameSnap` capture stubs (`#3411`, `#3319`).
///
/// Post-`#3334`, `TRAP_FREEZE` unwinds are used not only by durable snapshots (`FreezeController`),
/// but also by canonical `fork()` (`CloneDomain`) and server-initiated `self.clone_caller`.
/// Returns `false` only when all three hold:
/// 1. `cfg.durable_run == Some(false)` (explicit non-durable run),
/// 2. `cfg.on_domain_created` is `None` (no external controller can trigger an async freeze), and
/// 3. `module` does not contain any `CAP_SELF_TYPE_ID` `CLONE_CALLER`, non-builtin host cap call
///    (which may return `CapResult::CloneDomain` for `fork`), or `CallImport*`, and
///    `cfg.initial_grants` carries no `FreezeAuthority`.
pub fn module_needs_freeze_stubs(module: &Module, cfg: &RunConfig) -> bool {
    if cfg.durable_run != Some(false) || cfg.on_domain_created.is_some() {
        return true;
    }
    fn has_freeze_auth(kind: &GrantKind) -> bool {
        match kind {
            GrantKind::FreezeAuthority => true,
            GrantKind::WithTrust { inner, .. } => has_freeze_auth(inner),
            _ => false,
        }
    }
    if cfg.initial_grants.iter().any(|g| has_freeze_auth(&g.kind)) {
        return true;
    }
    for f in &module.funcs {
        for b in &f.blocks {
            for inst in f.insts_of(b) {
                match inst {
                    temen_ir::Inst::CapCall { idx, .. } => {
                        let c = f.cap_call(*idx);
                        let needs = if c.type_id == temen_ir::CAP_SELF_TYPE_ID {
                            (c.op & 0xFF) == temen_ir::self_op::CLONE_CALLER
                        } else {
                            c.type_id == temen_ir::cap_id::JIT
                                || c.type_id > temen_ir::cap_id::ATTESTER
                        };
                        if needs {
                            return true;
                        }
                    }
                    temen_ir::Inst::CallImport { .. } | temen_ir::Inst::CallImportDyn { .. } => {
                        return true;
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum CodeFlavor {
    Bytecode,
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    Cranelift {
        mode: u8,
        demand_paged: bool,
        freezable: bool,
        lazy: bool,
        min_reserved_log2: Option<u8>,
        memory_size_log2: Option<u8>,
    },
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
fn bound_mode_tag(mode: temen_jit::kernel_engine::BoundMode) -> u8 {
    match mode {
        temen_jit::kernel_engine::BoundMode::DynamicVmCtx => 0,
        temen_jit::kernel_engine::BoundMode::BakedImmediate => 1,
    }
}

type CodeCacheKey = ([u8; 32], CodeFlavor);
type CodeCacheSlot = Arc<std::sync::Mutex<Option<Engine>>>;
type LibCacheKey = ([u8; 32], bool, bool, bool);
type LibCacheSlot = Arc<std::sync::Mutex<Option<CompiledLibrary>>>;

/// Thread-safe, single-flight cache of compiled [`Engine`] and Stage 4 PIC [`CompiledLibrary`]
/// artifacts keyed by canonical digest and engine flavor (`Bytecode` / `Cranelift`).
///
/// Immutable `Engine` and `CompiledLibrary` artifacts carry zero per-domain state
/// (`BoundMode::DynamicVmCtx` on Cranelift, pure `Arc<Code>` on Bytecode), so sharing one
/// `CodeCache` across runs, `execve`, `ModuleLoader`, PIC library links, and §14 child spawns
/// compiles each distinct module or library strictly once.
#[derive(Clone)]
pub struct CodeCache {
    slots: Arc<std::sync::Mutex<std::collections::HashMap<CodeCacheKey, CodeCacheSlot>>>,
    lib_slots: Arc<std::sync::Mutex<std::collections::HashMap<LibCacheKey, LibCacheSlot>>>,
    disk_replays: Arc<std::sync::atomic::AtomicU64>,
    lazy: bool,
    freezable: bool,
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    disk_dir: Option<temen_jit::CodeDir>,
}

impl Default for CodeCache {
    fn default() -> Self {
        Self {
            slots: Arc::default(),
            lib_slots: Arc::default(),
            disk_replays: Arc::default(),
            lazy: false,
            freezable: true,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            disk_dir: None,
        }
    }
}

impl CodeCache {
    /// Create an empty [`CodeCache`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`CodeCache`] backed by an on-disk [`temen_jit::CodeDir`] (temen#2452) so
    /// validated Cranelift machine code replays across processes with zero recompilation.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn with_disk_dir(dir: temen_jit::CodeDir) -> Self {
        Self {
            slots: Arc::default(),
            lib_slots: Arc::default(),
            disk_replays: Arc::default(),
            lazy: false,
            freezable: true,
            disk_dir: Some(dir),
        }
    }

    /// Enable or disable lazy per-function compilation and batch-parallel `CodeDir` replay
    /// (`#3458`, `#3467`) for Cranelift modules and Stage 4 PIC libraries compiled through this
    /// cache handle.
    pub fn with_lazy(mut self, lazy: bool) -> Self {
        self.lazy = lazy;
        self
    }

    /// Enable or disable §12 cooperative freeze stubs (`#3467`) for Cranelift modules and Stage 4
    /// PIC libraries compiled through this cache handle (default `true`; set `false` for hosts
    /// that never freeze vats to cut machine code & `CodeDir` size ~3×).
    pub fn with_freezable(mut self, freezable: bool) -> Self {
        self.freezable = freezable;
        self
    }

    /// Flush any newly lazily compiled Cranelift functions in cached modules and PIC libraries to
    /// the on-disk [`temen_jit::CodeDir`] (`#3458`). No-op when clean, eager, or not disk-backed.
    pub fn flush_code_dir(&self) {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        {
            if self.disk_dir.is_none() {
                return;
            }
            let engines: Vec<Engine> = {
                let map = self.slots.lock().unwrap_or_else(|e| e.into_inner());
                map.values()
                    .filter_map(|slot| slot.try_lock().ok().and_then(|g| g.clone()))
                    .collect()
            };
            for eng in engines {
                if let Engine::Cranelift(ref m) = eng {
                    m.flush_code_dir();
                }
            }
            let libs: Vec<CompiledLibrary> = {
                let map = self.lib_slots.lock().unwrap_or_else(|e| e.into_inner());
                map.values()
                    .filter_map(|slot| slot.try_lock().ok().and_then(|g| g.clone()))
                    .collect()
            };
            for lib in libs {
                lib.flush_code_dir();
            }
        }
    }

    /// Number of finalized compiled modules currently held in this cache (in-flight compiles are
    /// not counted).
    pub fn compiled(&self) -> usize {
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|slot| slot.try_lock().is_ok_and(|g| g.is_some()))
            .count()
    }

    /// Number of finalized Stage 4 PIC compiled libraries currently held in this cache.
    pub fn compiled_libraries(&self) -> usize {
        self.lib_slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|slot| slot.try_lock().is_ok_and(|g| g.is_some()))
            .count()
    }

    /// Number of Cranelift modules loaded into this cache by replaying validated machine code from
    /// an on-disk [`temen_jit::CodeDir`] rather than compiling via Cranelift.
    pub fn disk_replays(&self) -> u64 {
        self.disk_replays.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn get_or_compile_lib_by_digest(
        &self,
        digest: [u8; 32],
        is_cranelift: bool,
        lazy: bool,
        freezable: bool,
        compile: impl FnOnce() -> Result<CompiledLibrary, BuildError>,
    ) -> Result<CompiledLibrary, BuildError> {
        let key = (digest, is_cranelift, lazy, freezable);
        let slot = {
            let mut map = self.lib_slots.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(
                map.entry(key)
                    .or_insert_with(|| Arc::new(std::sync::Mutex::new(None))),
            )
        };
        let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref lib) = *guard {
            return Ok(lib.clone());
        }
        let lib = compile()?;
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let CompiledLibrary::Cranelift(ref m) = lib {
            if m.replayed_from_disk {
                self.disk_replays
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        *guard = Some(lib.clone());
        Ok(lib)
    }

    fn get_or_compile_lib(
        &self,
        unit: &temen_ir::LinkUnit,
        is_cranelift: bool,
        lazy: bool,
        freezable: bool,
        compile: impl FnOnce() -> Result<CompiledLibrary, BuildError>,
    ) -> Result<CompiledLibrary, BuildError> {
        self.get_or_compile_lib_by_digest(
            crate::pic_link::link_unit_digest(unit),
            is_cranelift,
            lazy,
            freezable,
            compile,
        )
    }

    /// Look up or compile a Stage 4 PIC [`temen_ir::LinkUnit`] to `Engine::Bytecode`.
    pub fn get_or_compile_library_bytecode(
        &self,
        unit: &temen_ir::LinkUnit,
    ) -> Result<CompiledLibrary, BuildError> {
        self.get_or_compile_lib(unit, false, false, true, || compile_library_bytecode(unit))
    }

    /// Look up or compile a wire-encoded Stage 4 PIC unit (`.temeno` / PIC `.temen`) to
    /// `Engine::Bytecode` without re-encoding `raw_unit_ir` (`#3470`).
    pub fn get_or_compile_library_wire_bytecode(
        &self,
        wire: Arc<[u8]>,
    ) -> Result<CompiledLibrary, BuildError> {
        let digest = temen_encode::digest256(&wire);
        self.get_or_compile_lib_by_digest(digest, false, false, true, || {
            compile_library_from_wire_bytecode(wire)
        })
    }

    /// Look up or compile a Stage 4 PIC [`temen_ir::LinkUnit`] to `Engine::Cranelift`.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn get_or_compile_library_cranelift(
        &self,
        unit: &temen_ir::LinkUnit,
    ) -> Result<CompiledLibrary, BuildError> {
        self.get_or_compile_lib(unit, true, self.lazy, self.freezable, || {
            compile_library_cranelift_with_opts(
                unit,
                LibraryCompileOpts {
                    lazy: self.lazy,
                    freezable: self.freezable,
                    code_dir: self.disk_dir.as_ref(),
                },
            )
        })
    }

    /// Look up or compile a wire-encoded Stage 4 PIC unit (`.temeno` / PIC `.temen`) to
    /// `Engine::Cranelift` without upfront AST decoding or IR re-encoding (`#3470`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn get_or_compile_library_wire_cranelift(
        &self,
        wire: Arc<[u8]>,
    ) -> Result<CompiledLibrary, BuildError> {
        let digest = temen_encode::digest256(&wire);
        self.get_or_compile_lib_by_digest(digest, true, self.lazy, self.freezable, || {
            compile_library_from_wire_cranelift_with_opts(
                wire,
                LibraryCompileOpts {
                    lazy: self.lazy,
                    freezable: self.freezable,
                    code_dir: self.disk_dir.as_ref(),
                },
            )
        })
    }

    /// Look up or compile the standard Stage 4 PIC guest allocator (`libtemen_alloc`, `#3271`) to
    /// `Engine::Bytecode`, sharing one compiled artifact across every domain on this cache.
    pub fn get_or_compile_alloc_library_bytecode(&self) -> Result<CompiledLibrary, BuildError> {
        self.get_or_compile_library_bytecode(alloc_library_unit())
    }

    /// Look up or compile the standard Stage 4 PIC guest allocator (`libtemen_alloc`, `#3271`) to
    /// `Engine::Cranelift`, sharing one compiled artifact across every domain on this cache.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn get_or_compile_alloc_library_cranelift(&self) -> Result<CompiledLibrary, BuildError> {
        self.get_or_compile_library_wire_cranelift(Arc::from(LIBTEMEN_ALLOC_BYTES))
    }

    /// Look up or compile the standard Stage 4 PIC non-moving guest GC (`libtemen_gc`, `#3427`) to
    /// `Engine::Bytecode`, sharing one compiled artifact across every domain on this cache.
    pub fn get_or_compile_gc_library_bytecode(&self) -> Result<CompiledLibrary, BuildError> {
        self.get_or_compile_library_bytecode(gc_library_unit())
    }

    /// Look up or compile the standard Stage 4 PIC non-moving guest GC (`libtemen_gc`, `#3427`) to
    /// `Engine::Cranelift`, sharing one compiled artifact across every domain on this cache.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn get_or_compile_gc_library_cranelift(&self) -> Result<CompiledLibrary, BuildError> {
        self.get_or_compile_library_wire_cranelift(Arc::from(LIBTEMEN_GC_BYTES))
    }

    fn get_or_compile_by_digest(
        &self,
        digest: [u8; 32],
        flavor: CodeFlavor,
        compile: impl FnOnce([u8; 32]) -> Result<Engine, BuildError>,
    ) -> Result<Engine, BuildError> {
        let key = (digest, flavor);
        let slot = {
            let mut map = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(
                map.entry(key)
                    .or_insert_with(|| Arc::new(std::sync::Mutex::new(None))),
            )
        };
        let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref eng) = *guard {
            return Ok(eng.clone());
        }
        let eng = compile(digest)?;
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Engine::Cranelift(ref m) = eng {
            if m.replayed_from_disk {
                self.disk_replays
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        *guard = Some(eng.clone());
        Ok(eng)
    }

    fn get_or_compile(
        &self,
        module: &Module,
        flavor: CodeFlavor,
        compile: impl FnOnce([u8; 32]) -> Result<Engine, BuildError>,
    ) -> Result<Engine, BuildError> {
        let digest = crate::durable::module_digest(module);
        self.get_or_compile_by_digest(digest, flavor, compile)
    }

    /// Look up or compile `module` to `Engine::Bytecode`.
    pub fn get_or_compile_bytecode(&self, module: &Module) -> Result<Engine, BuildError> {
        self.get_or_compile(module, CodeFlavor::Bytecode, |_| compile_bytecode(module))
    }

    /// Look up or compile wire-encoded runnable module bytes to `Engine::Bytecode` (`#3470`).
    pub fn get_or_compile_wire_bytecode(&self, wire: &[u8]) -> Result<Engine, BuildError> {
        let digest = temen_encode::digest256(wire);
        self.get_or_compile_by_digest(digest, CodeFlavor::Bytecode, |_| {
            compile_bytecode_from_wire(wire)
        })
    }

    /// Look up or compile `module` to `Engine::Cranelift` with default `BoundMode::DynamicVmCtx`.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn get_or_compile_cranelift(&self, module: &Module) -> Result<Engine, BuildError> {
        self.get_or_compile_cranelift_with_mode(
            module,
            temen_jit::kernel_engine::BoundMode::DynamicVmCtx,
        )
    }

    /// Look up or compile wire-encoded runnable module bytes to `Engine::Cranelift` with default
    /// `BoundMode::DynamicVmCtx`, skipping upfront AST decoding and IR re-encoding (`#3470`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn get_or_compile_wire_cranelift(&self, wire: Arc<[u8]>) -> Result<Engine, BuildError> {
        self.get_or_compile_wire_cranelift_with_mode(
            wire,
            temen_jit::kernel_engine::BoundMode::DynamicVmCtx,
        )
    }

    /// Look up or compile wire-encoded runnable module bytes to `Engine::Cranelift` with
    /// `BoundMode::DynamicVmCtx` and an optional window `size_log2` override (`#3470`, `#3478`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn get_or_compile_wire_cranelift_with_window(
        &self,
        wire: Arc<[u8]>,
        memory_size_log2: Option<u8>,
    ) -> Result<Engine, BuildError> {
        self.get_or_compile_wire_cranelift_opts(
            wire,
            temen_jit::kernel_engine::BoundMode::DynamicVmCtx,
            false,
            self.freezable,
            None,
            memory_size_log2,
        )
    }

    /// Look up or compile wire-encoded runnable module bytes to `Engine::Cranelift` with an
    /// explicit [`BoundMode`] (`#3470`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn get_or_compile_wire_cranelift_with_mode(
        &self,
        wire: Arc<[u8]>,
        mode: temen_jit::kernel_engine::BoundMode,
    ) -> Result<Engine, BuildError> {
        self.get_or_compile_wire_cranelift_opts(wire, mode, false, self.freezable, None, None)
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) fn get_or_compile_wire_cranelift_opts(
        &self,
        wire: Arc<[u8]>,
        mode: temen_jit::kernel_engine::BoundMode,
        demand_paged: bool,
        freezable: bool,
        min_reserved_log2: Option<u8>,
        memory_size_log2: Option<u8>,
    ) -> Result<Engine, BuildError> {
        let digest = temen_encode::digest256(&wire);
        self.get_or_compile_by_digest(
            digest,
            CodeFlavor::Cranelift {
                mode: bound_mode_tag(mode),
                demand_paged,
                freezable,
                lazy: self.lazy,
                min_reserved_log2,
                memory_size_log2,
            },
            |digest| {
                compile_cranelift_from_wire_with_kernel_opts(
                    wire,
                    temen_jit::kernel_engine::KernelCompileOpts {
                        bound_mode: mode,
                        demand_paged,
                        freezable,
                        lazy: self.lazy,
                        min_reserved_log2,
                        memory_size_log2,
                        code_dir: self.disk_dir.as_ref(),
                        precomputed_digest: Some(digest),
                        module_arc: None,
                        ..Default::default()
                    },
                )
            },
        )
    }

    /// Look up or compile `module` to `Engine::Cranelift` with default `BoundMode::DynamicVmCtx`,
    /// sharing the caller's `Arc<Module>` so the JIT does not clone the IR AST (`#2825`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn get_or_compile_cranelift_arc(&self, module: &Arc<Module>) -> Result<Engine, BuildError> {
        self.get_or_compile_cranelift_opts_arc(
            module,
            Some(module),
            temen_jit::kernel_engine::BoundMode::DynamicVmCtx,
            false,
            self.freezable,
            None,
        )
    }

    /// Look up or compile `module` to `Engine::Cranelift` with an explicit [`BoundMode`].
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn get_or_compile_cranelift_with_mode(
        &self,
        module: &Module,
        mode: temen_jit::kernel_engine::BoundMode,
    ) -> Result<Engine, BuildError> {
        self.get_or_compile_cranelift_with_freezable(module, mode, false, self.freezable)
    }

    /// Look up or compile `module` to `Engine::Cranelift` with explicit `BoundMode`,
    /// `demand_paged`, and `freezable` (`#3411`), forwarding the precomputed digest to `CodeDir`
    /// (`#3415`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn get_or_compile_cranelift_with_freezable(
        &self,
        module: &Module,
        mode: temen_jit::kernel_engine::BoundMode,
        demand_paged: bool,
        freezable: bool,
    ) -> Result<Engine, BuildError> {
        self.get_or_compile_cranelift_opts(module, mode, demand_paged, freezable, None)
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) fn get_or_compile_cranelift_opts(
        &self,
        module: &Module,
        mode: temen_jit::kernel_engine::BoundMode,
        demand_paged: bool,
        freezable: bool,
        min_reserved_log2: Option<u8>,
    ) -> Result<Engine, BuildError> {
        self.get_or_compile_cranelift_opts_arc(
            module,
            None,
            mode,
            demand_paged,
            freezable,
            min_reserved_log2,
        )
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    fn get_or_compile_cranelift_opts_arc(
        &self,
        module: &Module,
        module_arc: Option<&Arc<Module>>,
        mode: temen_jit::kernel_engine::BoundMode,
        demand_paged: bool,
        freezable: bool,
        min_reserved_log2: Option<u8>,
    ) -> Result<Engine, BuildError> {
        self.get_or_compile(
            module,
            CodeFlavor::Cranelift {
                mode: bound_mode_tag(mode),
                demand_paged,
                freezable,
                lazy: self.lazy,
                min_reserved_log2,
                memory_size_log2: None,
            },
            |digest| {
                compile_cranelift_with_kernel_opts(
                    module,
                    temen_jit::kernel_engine::KernelCompileOpts {
                        bound_mode: mode,
                        demand_paged,
                        freezable,
                        lazy: self.lazy,
                        min_reserved_log2,
                        memory_size_log2: None,
                        code_dir: self.disk_dir.as_ref(),
                        precomputed_digest: Some(digest),
                        module_arc,
                        ..Default::default()
                    },
                )
            },
        )
    }

    /// Look up or compile a §2.2 demand-paged `Engine::Cranelift` artifact for `module`.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn get_or_compile_cranelift_paged(
        &self,
        module: &Module,
        mode: temen_jit::kernel_engine::BoundMode,
    ) -> Result<Engine, BuildError> {
        self.get_or_compile_cranelift_with_freezable(module, mode, true, self.freezable)
    }

    /// Look up or compile `module` matching the backend flavor of `template`.
    pub fn get_or_compile_same(
        &self,
        template: &Engine,
        module: &Module,
    ) -> Result<Engine, BuildError> {
        match template {
            Engine::Bytecode(_) => self.get_or_compile_bytecode(module),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(c) => self.get_or_compile_cranelift_with_mode(module, c.bound_mode),
        }
    }
}

impl std::fmt::Debug for CodeCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodeCache")
            .field("compiled", &self.compiled())
            .field("compiled_libraries", &self.compiled_libraries())
            .finish()
    }
}

/// Run `engine`'s function `entry_func` with `args` under `cfg` and return its [`RunOutput`].
pub fn run(engine: Engine, entry_func: u32, args: &[i64], cfg: RunConfig) -> RunOutput {
    driver::run_entry(engine, entry_func, args, cfg)
}

/// Like [`run`], invoking `on_ctl` with the domain's [`DomainControl`] before guest execution
/// starts and keeping the returned guard alive until the run finishes (for external kill doors).
pub fn run_with_ctl<G>(
    engine: Engine,
    entry_func: u32,
    args: &[i64],
    cfg: RunConfig,
    on_ctl: impl FnOnce(DomainControl) -> G,
) -> RunOutput {
    driver::run_entry_with_ctl(engine, entry_func, args, cfg, on_ctl)
}

/// Instantiate and run a Stage 4 compile-once PIC [`LinkedProgram`] at its default entry with
/// `args` under `cfg` without recompiling any library code (`#3192`).
pub fn run_linked(prog: &LinkedProgram, args: &[i64], cfg: RunConfig) -> RunOutput {
    let (entry_lib, entry_func) = prog.entry();
    driver::run_linked_with_ctl(prog, entry_lib, entry_func, args, cfg, |_| {})
}

/// Instantiate and run a Stage 4 compile-once PIC [`LinkedProgram`] at an explicit
/// `(entry_lib, entry_func)` with `args` under `cfg`.
pub fn run_linked_entry(
    prog: &LinkedProgram,
    entry_lib: usize,
    entry_func: u32,
    args: &[i64],
    cfg: RunConfig,
) -> RunOutput {
    driver::run_linked_with_ctl(prog, entry_lib, entry_func, args, cfg, |_| {})
}

/// Like [`run_linked_entry`], invoking `on_ctl` with the domain's [`DomainControl`] before guest
/// execution starts and keeping the returned guard alive until completion.
pub fn run_linked_with_ctl<G>(
    prog: &LinkedProgram,
    entry_lib: usize,
    entry_func: u32,
    args: &[i64],
    cfg: RunConfig,
    on_ctl: impl FnOnce(DomainControl) -> G,
) -> RunOutput {
    driver::run_linked_with_ctl(prog, entry_lib, entry_func, args, cfg, on_ctl)
}

/// Verify, compile to `Engine::Bytecode`, and run `entry_func(args)` with `cfg`.
pub fn run_module(
    module: &Module,
    entry_func: u32,
    args: &[i64],
    cfg: RunConfig,
) -> Result<RunOutput, BuildError> {
    let engine = compile_bytecode(module)?;
    Ok(run(engine, entry_func, args, cfg))
}

/// Best-effort minimum reservation (`log2`) for `run_cranelift` (`#3412`): honors an explicit
/// `cfg.reserved_size_log2`, or upgrades `ExtendI32U` (wasm32-style) modules to an 8 GiB virtual
/// reservation (`GUARDED_U32_RESERVED_LOG2`) when the host has `>= 4 TiB` of VA headroom (`va_pool`),
/// silently falling back to `None` on VA-constrained targets (e.g. 39-bit ARM64).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
fn preferred_min_reserved_log2(module: &Module, cfg: &RunConfig) -> Option<u8> {
    let mem = module.memory.as_ref()?;
    if let Some(res) = cfg.reserved_size_log2 {
        return (res > mem.size_log2).then_some(res);
    }
    if cfg.memory_size_log2.is_none()
        && temen_mem::va_pool::limit() >= (1u64 << 42)
        && temen_jit::kernel_engine::module_uses_u32_mem_addrs(module)
    {
        return Some(temen_jit::kernel_engine::GUARDED_U32_RESERVED_LOG2);
    }
    None
}

/// Verify, compile to `Engine::Cranelift`, and run `entry_func(args)` with `cfg`.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn run_cranelift(
    module: &Module,
    entry_func: u32,
    args: &[i64],
    cfg: RunConfig,
) -> Result<RunOutput, BuildError> {
    let freezable = module_needs_freeze_stubs(module, &cfg);
    let min_reserved_log2 = preferred_min_reserved_log2(module, &cfg);
    let engine = match cfg.code_cache.as_ref() {
        Some(cache) => cache.get_or_compile_cranelift_opts(
            module,
            temen_jit::kernel_engine::BoundMode::DynamicVmCtx,
            false,
            freezable,
            min_reserved_log2,
        )?,
        None => compile_cranelift_with_kernel_opts(
            module,
            temen_jit::kernel_engine::KernelCompileOpts {
                bound_mode: temen_jit::kernel_engine::BoundMode::DynamicVmCtx,
                demand_paged: false,
                freezable,
                lazy: false,
                min_reserved_log2,
                memory_size_log2: None,
                code_dir: None,
                precomputed_digest: None,
                module_arc: None,
                ..Default::default()
            },
        )?,
    };
    Ok(run(engine, entry_func, args, cfg))
}

/// Convenience helper: check if a [`ContextExit`] returned `vals`.
pub fn exit_values(exit: &ContextExit) -> Option<&[i64]> {
    match exit {
        ContextExit::Returned(v) => Some(v),
        _ => None,
    }
}

#[cfg(test)]
mod freezable_gate_tests {
    use super::*;
    use temen_ir::{Func, ValType};

    fn pure_compute_module() -> Module {
        let mut m = Module::default();
        let mut f = Func::new(vec![ValType::I64], vec![ValType::I64]);
        let ret = f.ret(&[0]);
        f.push_block(0, &[ValType::I64], &[], ret);
        m.funcs.push(f);
        m
    }

    #[test]
    fn module_needs_freeze_stubs_fails_closed() {
        let pure = pure_compute_module();
        assert!(module_needs_freeze_stubs(&pure, &RunConfig::default()));

        let non_durable = RunConfig {
            durable_run: Some(false),
            ..Default::default()
        };
        assert!(!module_needs_freeze_stubs(&pure, &non_durable));

        let with_hook = RunConfig {
            durable_run: Some(false),
            on_domain_created: Some(Arc::new(|_, _| {})),
            ..Default::default()
        };
        assert!(module_needs_freeze_stubs(&pure, &with_hook));

        let with_fa = RunConfig {
            durable_run: Some(false),
            initial_grants: vec![InitialGrant {
                name: "freeze".into(),
                kind: GrantKind::FreezeAuthority,
            }],
            ..Default::default()
        };
        assert!(module_needs_freeze_stubs(&pure, &with_fa));

        let mut with_clone = pure.clone();
        {
            let f = &mut with_clone.funcs[0];
            let inst = f.cap_call_inst(
                temen_ir::CAP_SELF_TYPE_ID,
                temen_ir::self_op::CLONE_CALLER,
                0,
                0,
                &[],
            );
            f.blocks[0].insts = f.push_insts(&[inst]);
        }
        assert!(module_needs_freeze_stubs(&with_clone, &non_durable));

        let mut with_host_cap = pure.clone();
        {
            let f = &mut with_host_cap.funcs[0];
            let inst = f.cap_call_inst(1000, 0, 0, 0, &[]);
            f.blocks[0].insts = f.push_insts(&[inst]);
        }
        assert!(module_needs_freeze_stubs(&with_host_cap, &non_durable));
    }

    #[cfg(feature = "cranelift")]
    #[test]
    fn direct_scalar_fn_bypasses_virtual_dispatch_and_handles_misses() {
        use std::sync::atomic::{AtomicU64, Ordering};

        static DIRECT_ADD_HITS: AtomicU64 = AtomicU64::new(0);
        static DIRECT_MUL_HITS: AtomicU64 = AtomicU64::new(0);
        fn direct_add(a: i64, b: i64) -> i64 {
            DIRECT_ADD_HITS.fetch_add(1, Ordering::Relaxed);
            a + b + 100
        }
        fn direct_mul(a: i64, b: i64) -> i64 {
            DIRECT_MUL_HITS.fetch_add(1, Ordering::Relaxed);
            a * b + 7
        }

        struct DirectTestCap {
            op0_fast_hits: AtomicU64,
            op1_fast_hits: AtomicU64,
            op2_fast_hits: AtomicU64,
            slow_hits: AtomicU64,
        }

        impl CapHandler for DirectTestCap {
            fn call(
                &self,
                _domain: DomainId,
                _ctx: ContextId,
                _handle: i32,
                _type_id: u32,
                op: u32,
                args: &[i64],
                _mem: Option<&dyn GuestMem>,
            ) -> CapOutcome {
                self.slow_hits.fetch_add(1, Ordering::Relaxed);
                let a = args.first().copied().unwrap_or(0);
                let b = args.get(1).copied().unwrap_or(0);
                match op {
                    0 => CapOutcome::Ready(vec![a + b + 100]),
                    2 => CapOutcome::Ready(vec![a * b + 7]),
                    _ => CapOutcome::Ready(vec![a - b]),
                }
            }

            fn supports_call_fast(&self) -> bool {
                true
            }

            fn call_fast(
                &self,
                _handle: i32,
                _type_id: u32,
                op: u32,
                a0: i64,
                a1: i64,
            ) -> Option<i64> {
                match op {
                    0 => {
                        self.op0_fast_hits.fetch_add(1, Ordering::Relaxed);
                        Some(a0 + a1 + 100)
                    }
                    2 => {
                        self.op2_fast_hits.fetch_add(1, Ordering::Relaxed);
                        Some(a0 * a1 + 7)
                    }
                    _ => {
                        self.op1_fast_hits.fetch_add(1, Ordering::Relaxed);
                        Some(a0 - a1)
                    }
                }
            }

            fn direct_scalar_fn(
                &self,
                _handle: i32,
                type_id: u32,
                op: u32,
            ) -> Option<fn(i64, i64) -> i64> {
                match (type_id, op) {
                    (500, 0) => Some(direct_add),
                    (500, 2) => Some(direct_mul),
                    _ => None,
                }
            }
        }

        // Loop 10 times alternating op 0 (direct_add), op 2 (direct_mul), and op 1 (call_fast
        // only): every op populates its own slot in FAST_SCALAR_CACHE on call 0 and hits cleanly
        // without evicting the other ops or falling back to call_ex.
        let src = "\
func (i32) -> (i64) {
block 0 (vh: i32) {
  vz = i64.const 0
  br 1 (vh, vz, vz)
}
block 1 (vh1: i32, vi: i64, vacc: i64) {
  vn = i64.const 10
  vdone = i64.ge_s vi vn
  br_if vdone 3 (vh1, vacc) 2 (vh1, vi, vacc)
}
block 2 (vh2: i32, vi2: i64, vacc2: i64) {
  vc = i64.const 1
  vt = i64.const 2
  vr0 = call.cap 500 0 (i64, i64) -> (i64) vh2 (vi2, vc)
  vr2 = call.cap 500 2 (i64, i64) -> (i64) vh2 (vi2, vt)
  vr1 = call.cap 500 1 (i64, i64) -> (i64) vh2 (vr0, vr2)
  vnacc = i64.add vacc2 vr1
  vni = i64.add vi2 vc
  br 1 (vh2, vni, vnacc)
}
block 3 (vh3: i32, vsum: i64) {
  return vsum
}
}
";
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let cap = Arc::new(DirectTestCap {
            op0_fast_hits: AtomicU64::new(0),
            op1_fast_hits: AtomicU64::new(0),
            op2_fast_hits: AtomicU64::new(0),
            slow_hits: AtomicU64::new(0),
        });
        DIRECT_ADD_HITS.store(0, Ordering::Relaxed);
        DIRECT_MUL_HITS.store(0, Ordering::Relaxed);

        let eng = compile_cranelift(&m).expect("compile");
        let cfg = RunConfig {
            caps: Arc::clone(&cap) as Arc<dyn CapHandler>,
            initial_grants: vec![InitialGrant {
                name: "direct".into(),
                kind: GrantKind::Host {
                    type_id: 500,
                    inner_handle: 1,
                },
            }],
            durable_run: Some(false),
            ..RunConfig::default()
        };
        let handle = temen_ir::handles::pack(0, 1);
        let out = run(eng, 0, &[i64::from(handle)], cfg);
        // sum_{i=0..10} ((i + 1 + 100) - (2*i + 7)) = sum_{i=0..10} (94 - i) = 940 - 45 = 895.
        assert_eq!(out.exit, ContextExit::Returned(vec![895]));
        assert_eq!(
            DIRECT_ADD_HITS.load(Ordering::Relaxed),
            9,
            "all 9 post-warmup op 0 calls should dispatch via direct_scalar_fn"
        );
        assert_eq!(
            DIRECT_MUL_HITS.load(Ordering::Relaxed),
            10,
            "all 10 op 2 calls should dispatch via direct_scalar_fn (handle already in L2)"
        );
        assert_eq!(
            cap.op0_fast_hits.load(Ordering::Relaxed),
            0,
            "direct_scalar_fn must bypass virtual call_fast on op 0"
        );
        assert_eq!(
            cap.op2_fast_hits.load(Ordering::Relaxed),
            0,
            "direct_scalar_fn must bypass virtual call_fast on op 2"
        );
        assert_eq!(
            cap.op1_fast_hits.load(Ordering::Relaxed),
            10,
            "all 10 op 1 calls should dispatch via call_fast (handle already in L2)"
        );
        assert_eq!(
            cap.slow_hits.load(Ordering::Relaxed),
            1,
            "only the first call on the handle takes a cold powerbox L2 fill"
        );

        // Run a second domain on the same thread with the exact same (handle, type_id, op)
        // mapping to a different direct function: `pb_id` isolation must prevent hitting the
        // first domain's cached function pointer and must update the slot cleanly.
        static DIRECT_ALT_HITS: AtomicU64 = AtomicU64::new(0);
        fn direct_alt(a: i64, b: i64) -> i64 {
            DIRECT_ALT_HITS.fetch_add(1, Ordering::Relaxed);
            a + b + 500
        }
        struct AltCap;
        impl CapHandler for AltCap {
            fn call(
                &self,
                _: DomainId,
                _: ContextId,
                _: i32,
                _: u32,
                op: u32,
                args: &[i64],
                _: Option<&dyn GuestMem>,
            ) -> CapOutcome {
                let a = args.first().copied().unwrap_or(0);
                let b = args.get(1).copied().unwrap_or(0);
                match op {
                    0 => CapOutcome::Ready(vec![a + b + 500]),
                    2 => CapOutcome::Ready(vec![a * b + 7]),
                    _ => CapOutcome::Ready(vec![a - b]),
                }
            }
            fn supports_call_fast(&self) -> bool {
                true
            }
            fn call_fast(&self, _: i32, _: u32, op: u32, a0: i64, a1: i64) -> Option<i64> {
                match op {
                    0 => Some(a0 + a1 + 500),
                    2 => Some(a0 * a1 + 7),
                    _ => Some(a0 - a1),
                }
            }
            fn direct_scalar_fn(
                &self,
                _: i32,
                type_id: u32,
                op: u32,
            ) -> Option<fn(i64, i64) -> i64> {
                (type_id == 500 && op == 0).then_some(direct_alt)
            }
        }
        DIRECT_ALT_HITS.store(0, Ordering::Relaxed);
        let eng2 = compile_cranelift(&m).expect("compile");
        let cfg2 = RunConfig {
            caps: Arc::new(AltCap),
            initial_grants: vec![InitialGrant {
                name: "direct".into(),
                kind: GrantKind::Host {
                    type_id: 500,
                    inner_handle: 1,
                },
            }],
            durable_run: Some(false),
            ..RunConfig::default()
        };
        let out2 = run(eng2, 0, &[i64::from(handle)], cfg2);
        // sum_{i=0..10} ((i + 1 + 500) - (2*i + 7)) = 895 + 10 * 400 = 4895.
        assert_eq!(out2.exit, ContextExit::Returned(vec![4895]));
        assert_eq!(
            DIRECT_ALT_HITS.load(Ordering::Relaxed),
            9,
            "second domain must overwrite FAST_SCALAR_CACHE slot with its own direct_scalar_fn"
        );
        assert_eq!(
            DIRECT_ADD_HITS.load(Ordering::Relaxed),
            9,
            "first domain's direct_scalar_fn must never be invoked by the second domain"
        );
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    #[test]
    fn host_msg_fast_cache_invalidates_and_clears_on_exit() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        // Two-op Universal B interface (3-arg op on `cap_call_fast` + 4-arg op on
        // `dispatch_cap_call`) so both fast-path tiers are exercised, plus a second domain to
        // prove `pb_id` isolation and `Arc::strong_count` check to prove `clear_host_msg_cache()`
        // drops cached handler `Arc`s immediately when `run()` exits (`#3577`).
        let src = r#"
memory 16
type 0 func (i64, i64, i64) -> (i64)
type 1 func (i64, i64, i64, i64) -> (i64)
type 2 interface { op3: 0, op4: 1 }
import 0 interface "svc" 2
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  v1 = i64.const 0
  br 1(v0, v1)
}
block 1 (v2: i64, v3: i64) {
  v4 = i64.const 8
  v5 = i64.ge_s v3 v4
  br_if v5 3(v2) 2(v2, v3)
}
block 2 (v6: i64, v7: i64) {
  v8 = i64.const 1
  v9 = i64.const 2
  v10 = call.import 0.op3 (v7, v8, v9)
  v11 = call.import 0.op4 (v7, v8, v9, v10)
  v12 = i64.add v6 v11
  v13 = i64.add v7 v8
  br 1(v12, v13)
}
block 3 (v14: i64) {
  return v14
}
}
"#;
        let m = temen_text::parse_module(src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");

        struct CountingMsgCap {
            bias: i64,
            calls: Arc<AtomicUsize>,
            _region: Arc<dyn SharedBacking>,
        }
        impl CapHandler for CountingMsgCap {
            fn call(
                &self,
                _: DomainId,
                _: ContextId,
                _: i32,
                _: u32,
                op: u32,
                args: &[i64],
                mem: Option<&dyn GuestMem>,
            ) -> CapOutcome {
                assert!(mem.is_none(), "Universal B handler must never see GuestMem");
                self.calls.fetch_add(1, Ordering::Relaxed);
                let sum: i64 = args.iter().copied().sum::<i64>() + self.bias + i64::from(op);
                CapOutcome::Ready(vec![sum])
            }
            fn call_ex(
                &self,
                _: DomainId,
                _: ContextId,
                _: i32,
                _: u32,
                op: u32,
                args: &[i64],
                mem: Option<&dyn GuestMem>,
            ) -> CapResult {
                assert!(mem.is_none(), "Universal B handler must never see GuestMem");
                self.calls.fetch_add(1, Ordering::Relaxed);
                let sum: i64 = args.iter().copied().sum::<i64>() + self.bias + i64::from(op);
                CapResult::ready1(sum)
            }
            fn handler_parks(&self, _: i32, _: u32) -> OpParks {
                OpParks::Never
            }
        }

        let vtable = Arc::new((
            vec!["op3".to_string(), "op4".to_string()],
            vec![
                temen_ir::FuncType {
                    params: vec![temen_ir::ValType::I64; 3],
                    results: vec![temen_ir::ValType::I64],
                },
                temen_ir::FuncType {
                    params: vec![temen_ir::ValType::I64; 4],
                    results: vec![temen_ir::ValType::I64],
                },
            ],
        ));
        let calls1 = Arc::new(AtomicUsize::new(0));
        let calls1_c = Arc::clone(&calls1);
        let cfg1 = RunConfig {
            initial_grants: vec![InitialGrant {
                name: "svc".into(),
                kind: GrantKind::HostVtableWithMsg {
                    type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                    vtable: Arc::clone(&vtable),
                    msg_size: 4096,
                    make: Arc::new(move |region| {
                        Arc::new(CountingMsgCap {
                            bias: 10,
                            calls: Arc::clone(&calls1_c),
                            _region: region,
                        })
                    }),
                },
            }],
            durable_run: Some(false),
            ..RunConfig::default()
        };
        let eng1 = compile_cranelift(&m).expect("compile");
        let out1 = run(eng1, 0, &[], cfg1);
        // Per iteration i in 0..8:
        // op3(i, 1, 2) = i + 3 + 10 + 0 = i + 13
        // op4(i, 1, 2, i + 13) = 2i + 16 + 10 + 1 = 2i + 27
        // sum_{i=0..8} (2i + 27) = 2*28 + 8*27 = 56 + 216 = 272.
        assert_eq!(out1.exit, ContextExit::Returned(vec![272]));
        assert_eq!(calls1.load(Ordering::Relaxed), 16);
        assert_eq!(
            Arc::strong_count(&calls1),
            1,
            "HOST_MSG_CACHE must drop cached Universal B handler Arcs on run exit"
        );

        // Second domain with different bias on the same thread must not hit domain 1's entry.
        let calls2 = Arc::new(AtomicUsize::new(0));
        let calls2_c = Arc::clone(&calls2);
        let cfg2 = RunConfig {
            initial_grants: vec![InitialGrant {
                name: "svc".into(),
                kind: GrantKind::HostVtableWithMsg {
                    type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                    vtable,
                    msg_size: 4096,
                    make: Arc::new(move |region| {
                        Arc::new(CountingMsgCap {
                            bias: 100,
                            calls: Arc::clone(&calls2_c),
                            _region: region,
                        })
                    }),
                },
            }],
            durable_run: Some(false),
            ..RunConfig::default()
        };
        let eng2 = compile_cranelift(&m).expect("compile");
        let out2 = run(eng2, 0, &[], cfg2);
        // op3 = i + 103, op4 = 2i + 207 -> sum_{i=0..8} = 56 + 1656 = 1712.
        assert_eq!(out2.exit, ContextExit::Returned(vec![1712]));
        assert_eq!(calls1.load(Ordering::Relaxed), 16);
        assert_eq!(calls2.load(Ordering::Relaxed), 16);
        assert_eq!(Arc::strong_count(&calls2), 1);
    }
}
