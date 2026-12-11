//! Canonical engine-neutral snapshot codec for `temen-runtime` (`FORMAT_VERSION = 56`, `#3203`).
//!
//! Pure `#![forbid(unsafe_code)]`, wasm32-clean, zero `temen-interp` dependency.
//! Uses the unified `WIRE.md` `KIND_SNAPSHOT` container with `FORMAT_VERSION` and ascending
//! canonical TLV sections:
//! - `0`: Header (module digest, window geometry, declared `ShadowArena`, root SP/TLS)
//! - `1`: Sparse `PageMap` (`ReadWrite` with zero-page elision, `ReadOnly`, `Unmapped`, `Backed` — `#2628`)
//! - `2`: Active contexts (threads, fibers with exact `(slot, gen)`, `ServeHandler`s — `#2804`, `#2533`)
//! - `3`: 3-dim + fuel/lanes `BudgetTree` (`#2533`, untrusted ceilings validated on thaw per Invariant 3 `#3100`)
//! - `4`: Cut-internal `SharedRegion`s (`#2533`)
//! - `5`: Cut-internal `Pipe`s with buffered bytes & closure flags (`#2533`)
//! - `6`: Recursive §14 detached children (`#2533`, capped at `MAX_DETACHED_DEPTH = 64`)
//! - `7`: Live fork twins (`#2533`)
//! - `8`: Durable capability handles (`#3191`)
//! - `9`: §22 Guest-JIT tables, compiled unit IR, and installed dispatch slots (`#3191`)

use crate::{FORMAT_VERSION, PAGE};
use temen_encode::wire;
use temen_ir::durable_abi::ShadowArena;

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

const PAGE_RW: u8 = 0;
const PAGE_RO: u8 = 1;
const PAGE_UNMAPPED: u8 = 2;
const PAGE_BACKED: u8 = 3;
const PAGE_HAS_BYTES: u8 = 0x80;

/// Errors returned by [`decode_runtime_artifact`].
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
    pub durable_slot: u32,
    pub sp: u64,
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
    pub durable_slot: u32,
    pub sp: u64,
    pub tls: i64,
    /// `#1538`: whether the fiber's park was already consumed by its resumer before the freeze
    /// (`true` ⇒ pre-rewind to `suspend` on thaw so the next `cont.resume` delivers the next arg;
    /// `false` ⇒ leave unstarted so the resumer's re-issued `cont.resume` rewinds and gets the yield).
    pub consumed: bool,
}

/// Captured live `ServeHandler` context with its uniform durable shadow slot (`#2804`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServeHandlerSnap {
    pub ticket: u64,
    pub func_idx: u32,
    pub durable_slot: u32,
    pub sp: u64,
    pub tls: i64,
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

/// Complete engine-neutral durable snapshot artifact for `temen-runtime`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeArtifact {
    pub module_digest: [u8; 32],
    pub reserved_log2: u8,
    pub mapped_bytes: u64,
    pub shadow: Option<ShadowArena>,
    pub root_sp: u64,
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
}

impl RuntimeArtifact {
    /// True if this artifact carries host-captured IR execution frames (`TAG_FRAMES`).
    #[inline]
    pub fn has_frames(&self) -> bool {
        !self.context_frames.is_empty()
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
        match art.shadow {
            Some(sh) => {
                b.push(1);
                put_uleb(b, sh.base);
                put_uleb(b, sh.end);
                put_uleb(b, sh.stride);
            }
            None => b.push(0),
        }
        put_u64(b, art.root_sp);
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

    // Section 2 — Active contexts (threads, fibers, ServeHandlers `#2804`).
    if !art.threads.is_empty() || !art.fibers.is_empty() || !art.serve_handlers.is_empty() {
        put_section(&mut out, TAG_CONTEXTS, |b| {
            put_uleb(b, art.threads.len() as u64);
            for t in &art.threads {
                put_uleb(b, u64::from(t.ctx_id));
                put_uleb(b, u64::from(t.entry_func));
                put_i64(b, t.arg);
                put_i64(b, t.arg1);
                put_uleb(b, u64::from(t.durable_slot));
                put_u64(b, t.sp);
                put_i64(b, t.tls);
                put_completed_exit(b, t.completed.as_ref());
            }
            put_uleb(b, art.fibers.len() as u64);
            for f in &art.fibers {
                put_uleb(b, u64::from(f.slot));
                put_uleb(b, u64::from(f.gen));
                put_uleb(b, u64::from(f.entry_func));
                put_i64(b, f.arg0);
                put_uleb(b, u64::from(f.durable_slot));
                put_u64(b, f.sp);
                put_i64(b, f.tls);
                b.push(u8::from(f.consumed));
            }
            put_uleb(b, art.serve_handlers.len() as u64);
            for h in &art.serve_handlers {
                put_uleb(b, h.ticket);
                put_uleb(b, u64::from(h.func_idx));
                put_uleb(b, u64::from(h.durable_slot));
                put_u64(b, h.sp);
                put_i64(b, h.tls);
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
                match ctx.kind {
                    ContextFramesKind::Root => b.push(CTX_FRAME_ROOT),
                    ContextFramesKind::Thread(id) => {
                        b.push(CTX_FRAME_THREAD);
                        put_uleb(b, u64::from(id));
                    }
                    ContextFramesKind::Fiber(slot) => {
                        b.push(CTX_FRAME_FIBER);
                        put_uleb(b, u64::from(slot));
                    }
                    ContextFramesKind::ServeHandler(ticket) => {
                        b.push(CTX_FRAME_SERVE);
                        put_uleb(b, ticket);
                    }
                }
                let flags = u8::from(ctx.pending_resume)
                    | (u8::from(ctx.entry_pending_safepoint) << 1)
                    | (u8::from(ctx.is_fiber) << 2);
                b.push(flags);
                put_u64(b, ctx.next_setjmp_token);
                put_uleb(b, ctx.frames.len() as u64);
                for fr in &ctx.frames {
                    put_uleb(b, u64::from(fr.unit_id));
                    put_uleb(b, u64::from(fr.func));
                    put_uleb(b, u64::from(fr.block));
                    put_uleb(b, u64::from(fr.inst));
                    b.push(fr.invoke_flags);
                    put_frame_values(b, &fr.values);
                }
                put_uleb(b, ctx.setjmps.len() as u64);
                for sj in &ctx.setjmps {
                    put_u64(b, sj.token);
                    put_uleb(b, u64::from(sj.frame_depth));
                    put_uleb(b, u64::from(sj.block));
                    put_uleb(b, u64::from(sj.inst));
                    put_frame_values(b, &sj.saved_values);
                }
                put_uleb(b, ctx.upcall_depths.len() as u64);
                for &d in &ctx.upcall_depths {
                    put_uleb(b, u64::from(d));
                }
            }
        });
    }

    out
}

/// Strictly decode and validate an untrusted `FORMAT_VERSION = 56` [`RuntimeArtifact`].
pub fn decode_runtime_artifact(bytes: &[u8]) -> Result<RuntimeArtifact, RuntimeSnapshotError> {
    let art = decode_at(bytes, 0)?;
    validate_cut_refs(&art, &art.regions, &art.budgets)?;
    Ok(art)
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
    let mut shadow = None;
    let mut root_sp = 0u64;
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

    while !r.at_end() {
        let tag = r.uleb()?;
        if tag > TAG_FRAMES || prev_tag.is_some_and(|p| tag <= p) {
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
                let has_shadow = sr.u8()?;
                shadow = match has_shadow {
                    0 => None,
                    1 => {
                        let base = sr.uleb()?;
                        let end = sr.uleb()?;
                        let stride = sr.uleb()?;
                        if stride == 0 || end < base {
                            return Err(RuntimeSnapshotError::Malformed("invalid shadow arena"));
                        }
                        Some(ShadowArena { base, end, stride })
                    }
                    _ => return Err(RuntimeSnapshotError::Malformed("bad shadow flag")),
                };
                root_sp = sr.u64_le()?;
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
                let mut seen_dslots: BTreeSet<u32> = BTreeSet::new();
                let mut seen_thread_ids: BTreeSet<u32> = BTreeSet::new();
                let mut seen_fiber_slots: BTreeSet<u32> = BTreeSet::new();
                let mut seen_tickets: BTreeSet<u64> = BTreeSet::new();

                let nthreads = sr.count(28)?;
                for _ in 0..nthreads {
                    let ctx_id = sr.u32_uleb()?;
                    let entry_func = sr.u32_uleb()?;
                    let arg = sr.i64_le()?;
                    let arg1 = sr.i64_le()?;
                    let durable_slot = sr.u32_uleb()?;
                    let sp = sr.u64_le()?;
                    let tls = sr.i64_le()?;
                    let completed = sr.completed_exit()?;
                    if !seen_thread_ids.insert(ctx_id) {
                        return Err(RuntimeSnapshotError::Malformed("duplicate thread ctx_id"));
                    }
                    if completed.is_none() {
                        if durable_slot != 0 && !seen_dslots.insert(durable_slot) {
                            return Err(RuntimeSnapshotError::Malformed(
                                "duplicate thread durable_slot",
                            ));
                        }
                    } else if durable_slot != 0 {
                        return Err(RuntimeSnapshotError::Malformed(
                            "completed thread carries non-zero durable_slot",
                        ));
                    }
                    threads.push(ThreadSnap {
                        ctx_id,
                        entry_func,
                        arg,
                        arg1,
                        durable_slot,
                        sp,
                        tls,
                        completed,
                    });
                }
                let nfibers = sr.count(21)?;
                for _ in 0..nfibers {
                    let slot = sr.u32_uleb()?;
                    let gen = sr.u32_uleb()?;
                    let entry_func = sr.u32_uleb()?;
                    let arg0 = sr.i64_le()?;
                    let durable_slot = sr.u32_uleb()?;
                    let sp = sr.u64_le()?;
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
                    if durable_slot != 0 && !seen_dslots.insert(durable_slot) {
                        return Err(RuntimeSnapshotError::Malformed(
                            "duplicate fiber durable_slot",
                        ));
                    }
                    fibers.push(FiberSnap {
                        slot,
                        gen,
                        entry_func,
                        arg0,
                        durable_slot,
                        sp,
                        tls,
                        consumed: c != 0,
                    });
                }
                let nhandlers = sr.count(19)?;
                for _ in 0..nhandlers {
                    let ticket = sr.uleb()?;
                    let func_idx = sr.u32_uleb()?;
                    let durable_slot = sr.u32_uleb()?;
                    let sp = sr.u64_le()?;
                    let tls = sr.i64_le()?;
                    if !seen_tickets.insert(ticket) {
                        return Err(RuntimeSnapshotError::Malformed(
                            "duplicate serve_handler ticket",
                        ));
                    }
                    if durable_slot != 0 && !seen_dslots.insert(durable_slot) {
                        return Err(RuntimeSnapshotError::Malformed(
                            "duplicate serve_handler durable_slot",
                        ));
                    }
                    serve_handlers.push(ServeHandlerSnap {
                        ticket,
                        func_idx,
                        durable_slot,
                        sp,
                        tls,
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
                let nctx = sr.count(13)?;
                if nctx == 0 {
                    return Err(RuntimeSnapshotError::Malformed("empty frames section"));
                }
                if nctx > MAX_CONTEXT_FRAMES {
                    return Err(RuntimeSnapshotError::Malformed(
                        "context_frames exceeds MAX_CONTEXT_FRAMES",
                    ));
                }
                let mut prev_kind: Option<ContextFramesKind> = None;
                for _ in 0..nctx {
                    let kind = match sr.u8()? {
                        CTX_FRAME_ROOT => ContextFramesKind::Root,
                        CTX_FRAME_THREAD => ContextFramesKind::Thread(sr.u32_uleb()?),
                        CTX_FRAME_FIBER => ContextFramesKind::Fiber(sr.u32_uleb()?),
                        CTX_FRAME_SERVE => ContextFramesKind::ServeHandler(sr.uleb()?),
                        _ => {
                            return Err(RuntimeSnapshotError::Malformed(
                                "unknown context_frames kind",
                            ))
                        }
                    };
                    if prev_kind.is_some_and(|p| kind <= p) {
                        return Err(RuntimeSnapshotError::Malformed(
                            "non-ascending context_frames kind",
                        ));
                    }
                    prev_kind = Some(kind);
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
                            return Err(RuntimeSnapshotError::Malformed(
                                "upcall depth out of range",
                            ));
                        }
                        if prev_upcall.is_some_and(|p| d <= p) {
                            return Err(RuntimeSnapshotError::Malformed(
                                "non-ascending upcall_depths",
                            ));
                        }
                        prev_upcall = Some(d);
                        upcall_depths.push(d);
                    }
                    context_frames.push(ContextFramesSnap {
                        kind,
                        frames,
                        setjmps,
                        next_setjmp_token,
                        upcall_depths,
                        pending_resume,
                        entry_pending_safepoint,
                        is_fiber,
                    });
                }
                sr.expect_end()?;
            }
            _ => unreachable!(),
        }
    }

    if !header_seen {
        return Err(RuntimeSnapshotError::Malformed("missing header section"));
    }

    // Cross-check `TAG_CONTEXTS` against `TAG_FRAMES`:
    // - ShadowArena-only artifacts (`context_frames.is_empty()`) require non-zero unique
    //   `durable_slot` on every live thread, fiber, and serve_handler.
    // - `TAG_FRAMES` artifacts allow `durable_slot == 0` for any context that carries a
    //   matching `ContextFramesSnap`, and fail closed on any dangling `ContextFramesKind`.
    if context_frames.is_empty() {
        for t in &threads {
            if t.completed.is_none() && t.durable_slot == 0 {
                return Err(RuntimeSnapshotError::Malformed(
                    "invalid or duplicate thread durable_slot",
                ));
            }
        }
        for f in &fibers {
            if f.durable_slot == 0 {
                return Err(RuntimeSnapshotError::Malformed(
                    "invalid or duplicate fiber durable_slot",
                ));
            }
        }
        for h in &serve_handlers {
            if h.durable_slot == 0 {
                return Err(RuntimeSnapshotError::Malformed(
                    "invalid or duplicate serve_handler durable_slot",
                ));
            }
        }
    } else {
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
            if t.completed.is_none()
                && t.durable_slot == 0
                && !frame_kinds.contains(&ContextFramesKind::Thread(t.ctx_id))
            {
                return Err(RuntimeSnapshotError::Malformed(
                    "live thread missing both durable_slot and context_frames",
                ));
            }
        }
        for f in &fibers {
            if f.durable_slot == 0 && !frame_kinds.contains(&ContextFramesKind::Fiber(f.slot)) {
                return Err(RuntimeSnapshotError::Malformed(
                    "live fiber missing both durable_slot and context_frames",
                ));
            }
        }
        for h in &serve_handlers {
            if h.durable_slot == 0
                && !frame_kinds.contains(&ContextFramesKind::ServeHandler(h.ticket))
            {
                return Err(RuntimeSnapshotError::Malformed(
                    "live serve_handler missing both durable_slot and context_frames",
                ));
            }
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
        shadow,
        root_sp,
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
    })
}

/// Cut-wide cross-reference validation run once at depth 0 after decoding (`#3034`, `#3145`):
/// verifies every `Backed` page, `SharedRegion`/`RegionPost`/`Budget` handle, and live
/// `DetachedChildSnap` budget reference points within the root cut's tables.
fn validate_cut_refs(
    art: &RuntimeArtifact,
    root_regions: &[RegionSnap],
    root_budgets: &[BudgetNodeSnap],
) -> Result<(), RuntimeSnapshotError> {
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
        match h.kind {
            DurableHandleKind::SharedRegion { region_idx, .. } => {
                if (region_idx as usize) >= root_regions.len() {
                    return Err(RuntimeSnapshotError::Malformed("handle region_idx OOB"));
                }
            }
            DurableHandleKind::RegionPost {
                region_idx, off, ..
            } => {
                let Some(reg) = root_regions.get(region_idx as usize) else {
                    return Err(RuntimeSnapshotError::Malformed("post region_idx OOB"));
                };
                if reg.sealed_write {
                    return Err(RuntimeSnapshotError::Malformed(
                        "region post on sealed region",
                    ));
                }
                let end = u64::from(off)
                    .checked_add(8)
                    .ok_or(RuntimeSnapshotError::Malformed("post offset overflow"))?;
                if end > reg.bytes.len() as u64 {
                    return Err(RuntimeSnapshotError::Malformed("post out of region bounds"));
                }
            }
            DurableHandleKind::Budget { budget_id } => {
                if root_budgets.is_empty() {
                    if budget_id != 0 {
                        return Err(RuntimeSnapshotError::Malformed("handle budget_id OOB"));
                    }
                } else if (budget_id as usize) >= root_budgets.len() {
                    return Err(RuntimeSnapshotError::Malformed("handle budget_id OOB"));
                }
            }
            _ => {}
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
            validate_cut_refs(child_art, root_regions, root_budgets)?;
        }
    }
    for tw in &art.twins {
        validate_cut_refs(&tw.artifact, root_regions, root_budgets)?;
    }
    Ok(())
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
            shadow: Some(ShadowArena::new(16384, 32768)),
            root_sp: 16480,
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
                durable_slot: 1,
                sp: 20528,
                tls: 123,
                completed: None,
            }],
            fibers: vec![FiberSnap {
                slot: 0,
                gen: 3,
                entry_func: 4,
                arg0: 55,
                durable_slot: 2,
                sp: 24624,
                tls: 0,
                consumed: true,
            }],
            serve_handlers: vec![ServeHandlerSnap {
                ticket: 7,
                func_idx: 5,
                durable_slot: 3,
                sp: 28720,
                tls: 0,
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
            context_frames: vec![],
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
