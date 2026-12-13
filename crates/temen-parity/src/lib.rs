//! # The pure-ISA op × backend parity matrix (`OPS_PARITY.md`, `#3355`)
//!
//! One **code-derived, test-checked** source of truth for how every IR op behaves across the four
//! pure-ISA positions (DESIGN.md §3, INVARIANTS.md #9, #14): `OpOracle` (`temen-spec`, the pure-op
//! mathematical spec), `Bytecode` (`temen-bytecode`, the canonical reference executor), `Cranelift`
//! (`temen-jit`), and `wasm-JIT` (`temen-wasm-jit`). Runtime capability, concurrency, durability,
//! and mode-composition compatibility live in [`compat`] (`COMPATIBILITY.md`).
//!
//! Two pieces, deliberately split so the classification cannot lie:
//!
//! * [`parity`] — an **exhaustive** classifier over [`temen_ir::Inst`]/[`temen_ir::Terminator`]. No
//!   wildcard arm, exactly like [`temen_ir::Inst::effects`]: a new op fails to compile until it is
//!   classified for all four backends. This is the anti-drift forcing function.
//! * [`catalog`] — the full **mnemonic** fan-out (every `i32.add`, `f64.sqrt`, `i8x16.add`, …),
//!   built from `temen-ir`'s own sub-op vocabulary so the row set tracks the IR.
//!
//! The **conformance test** (`tests/conformance.rs`) is the honesty pin: it builds a minimal module
//! for each catalogued op and checks the real backends' `compile` results against this manifest, so a
//! `Full`/`Declines` here that the backend contradicts is a hard test failure — not silent drift
//! (INVARIANTS.md #9). The human-readable [`render_markdown`] view (`OPS_PARITY.md`) is regenerated
//! from the same data by the `temen-parity-gen` bin and kept fresh by a golden test.

use temen_ir::*;

/// The four pure-ISA positions (DESIGN.md §3, INVARIANTS.md #9), in matrix-column order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    /// `temen-spec` (`OpOracle`) — pure-IR mathematical semantics oracle (replaces retired tree-walk).
    OpOracle,
    /// `temen-bytecode` — operand-resolved threaded bytecode. The canonical reference executor; runs every op.
    Bytecode,
    /// `temen-jit` — the Cranelift native speed path. Fail-closed: folds its non-subset to Bytecode.
    Cranelift,
    /// `temen-wasm-jit` — emits wasm for a host engine's optimizing tiers. A **leaf accelerator**
    /// (DESIGN.md §3): never runs concurrency / cap-call / fiber ops itself.
    WasmJit,
}

impl Backend {
    pub const ALL: [Backend; 4] = [
        Backend::OpOracle,
        Backend::Bytecode,
        Backend::Cranelift,
        Backend::WasmJit,
    ];

    /// The owner-facing short id / crate name — the matrix column header.
    pub fn short(self) -> &'static str {
        match self {
            Backend::OpOracle => "temen-spec",
            Backend::Bytecode => "temen-bytecode",
            Backend::Cranelift => "temen-jit",
            Backend::WasmJit => "temen-wasm-jit",
        }
    }
}

/// A backend's parity status for one op or runtime compatibility cell.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    /// Runs with **reference-identical** observable behavior — modulo the deliberately unpinned
    /// cross-backend deltas (float-NaN bit patterns on the JITs, backend-local handle/funcref index
    /// numbering; DESIGN.md §3/§3a). Parity **achieved**.
    Full,
    /// **Folds to `Engine::Bytecode` or declines by design** — parity is *not expected*. The op
    /// runs correctly on the reference executor, just never on *this* tier (e.g., a wasm-JIT
    /// concurrency/cap/fiber op, or scalar `fma` which has no core-wasm opcode).
    Declines,
    /// **Not yet lowered / implemented** — a real gap that should be closed; carries a cited
    /// GitHub issue (`#1234`).
    NotYet,
    /// **Target- or condition-dependent** — `Full` where the noted condition holds, `Declines`
    /// elsewhere (e.g., Cranelift fiber/thread/`setjmp` ops need `fiber_rt` / `setjmp_rt`).
    Conditional,
    /// **Not audited** — no conformance runner enforces this cell yet. Distinct from
    /// [`Status::NotYet`] (a known gap with a cited issue); this is an explicit admission of
    /// missing automated coverage.
    Unaudited,
}

impl Status {
    /// A compact glyph for the human-readable matrix.
    pub fn glyph(self) -> &'static str {
        match self {
            Status::Full => "✅",
            Status::Declines => "⛔",
            Status::NotYet => "🚧",
            Status::Conditional => "🔶",
            Status::Unaudited => "❔",
        }
    }

    /// A stable machine id for the JSON views (`ops_parity.json`, `compatibility.json`) — what
    /// `browser/web/parity.html` keys its filters and colours on.
    pub fn id(self) -> &'static str {
        match self {
            Status::Full => "full",
            Status::Declines => "declines",
            Status::NotYet => "notyet",
            Status::Conditional => "conditional",
            Status::Unaudited => "unaudited",
        }
    }
}

/// One cell verdict: a [`Status`] plus a short human note (reason / issue id / condition).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cell {
    pub status: Status,
    pub note: &'static str,
}

const fn cell(status: Status, note: &'static str) -> Cell {
    Cell { status, note }
}

/// `Full`, no note — the common case.
const F: Cell = cell(Status::Full, "");

/// Both `OpOracle` (`temen-spec`) and `Bytecode` (`temen-bytecode`) cover every pure IR op
/// (INVARIANTS.md #9). This helper fills the first two columns and takes the two JIT cells.
const fn row(cranelift: Cell, wasm_jit: Cell) -> [Cell; 4] {
    [F, F, cranelift, wasm_jit]
}

// ---- shared notes (kept as consts so identical reasons read identically across the matrix) --------

const LEAF: &str = "leaf accelerator: folds to Engine::Bytecode underneath (DESIGN §3)";
const HOST_OP: &str = "host cap/handle op — serviced by Engine::Bytecode, not emitted to wasm-JIT";
/// The `fiber_rt` target set, from `temen-jit/build.rs`: unix x86-64, unix aarch64 and Windows
/// x86-64 (`temen-fiber`'s stack switch). Elsewhere the JIT declines and Bytecode covers the op.
const FIBER_RT: &str =
    "Full on unix x86-64 / unix aarch64 / Windows x86-64 (fiber_rt); Declines to Bytecode \
     elsewhere";
/// `setjmp_rt` is `fiber_rt && unix` (`temen-jit/build.rs`): the JIT calls libc `_setjmp`/`_longjmp`
/// inline, which is a unix-only dep here, and Windows `setjmp` is SEH-coupled, so the JIT declines
/// there.
const SETJMP_RT: &str =
    "Full on unix x86-64 / unix aarch64 (setjmp_rt); Declines to Bytecode elsewhere";
const NO_WASM_OP: &str = "no core-wasm opcode (relaxed-SIMD / scalar-fma only)";
const SERVE: &str =
    "native serve-loop core (svc.poll/svc.wait) for a serve-qualified module; else folds to Bytecode";
const FUEL_BC: &str = "declines the module (folds to Bytecode) rather than adding a native op";
const EXEC_GAP: &str =
    "image-replace on Bytecode (Op::ExecModule); Cranelift declines the module (#2555, FORK.md §8.6)";

/// Reserved cap-interface ids and self-namespace op numbers that appear **directly** in `call.cap`
/// IR encoding. Pinned equal to `temen-ir`'s ABI constants by `tests/conformance.rs`.
pub mod capcall {
    /// `temen_ir::cap_id::INSTANTIATOR` — the §14 VM-in-VM interface.
    pub const INSTANTIATOR: u32 = temen_ir::cap_id::INSTANTIATOR;
    // The self-namespace ops ride `call.cap CAP_SELF_TYPE_ID <op>` (`temen_ir::CAP_SELF_TYPE_ID`).
    pub const SVC_WAIT: u32 = temen_ir::self_op::SVC_WAIT;
    pub const CLONE_CALLER: u32 = temen_ir::self_op::CLONE_CALLER;
    pub const REAP: u32 = temen_ir::self_op::REAP;
    pub const FUEL_REMAINING: u32 = temen_ir::self_op::FUEL_REMAINING;
    pub const EXEC: u32 = temen_ir::self_op::EXEC_MODULE;
    pub const PARALLELISM: u32 = temen_ir::self_op::PARALLELISM;
}

/// Classify a `call.cap` sub-op `(type_id, op)` across the four backends. The generic host-cap case
/// lowers on both interpreters and Cranelift and leaf-folds on the wasm-JIT; the process / serve /
/// fork self-namespace ops carve out their real, narrower parity (the load-bearing honesty fix — a
/// single `call.cap` row used to hide that the fork ops run only on the oracle).
fn parity_capcall(type_id: u32, op: u32) -> [Cell; 4] {
    let self_ty = temen_ir::CAP_SELF_TYPE_ID;
    let leaf = cell(Status::Declines, LEAF);
    match (type_id, op) {
        // §14 executor children — every live op (`temen_ir::served_contract`): spawn (0) /
        // join (1) / poll (2) / detach (3) / kill (4) / child_offer (5) / grant (6).
        (capcall::INSTANTIATOR, o)
            if temen_ir::served_contract(capcall::INSTANTIATOR, o).is_some() =>
        {
            [F, F, F, leaf]
        }

        // §3.6 service point — unified `svc.wait([timeout_ns])` (9; `timeout_ns = 0` is poll).
        (t, o) if t == self_ty && o == capcall::SVC_WAIT => [
            F,
            cell(Status::Full, SERVE),
            cell(Status::Full, SERVE),
            leaf,
        ],

        // FORK.md §9 / #2855 / #3319 — `clone_caller` (10) / `reap` (11): native on tree-walk,
        // bytecode, and un-instrumented Cranelift via `TRAP_FREEZE` + `FrameSnap`.
        (t, o) if t == self_ty && matches!(o, capcall::CLONE_CALLER | capcall::REAP) => {
            [F, F, F, leaf]
        }

        // `fuel.remaining` (12): Cranelift lowers it inline (it owns the fuel cell's address).
        (t, o) if t == self_ty && o == capcall::FUEL_REMAINING => {
            [F, cell(Status::NotYet, FUEL_BC), F, leaf]
        }

        // `exec_module` (13): `execve` image-replace.
        (t, o) if t == self_ty && o == capcall::EXEC => {
            [F, F, cell(Status::NotYet, EXEC_GAP), leaf]
        }

        // Generic host `call.cap` (Stream / Clock / Memory / host-fn / JIT-compile / …) and every
        // other cap sub-op: native on both interpreters and Cranelift's cap-call thunk; wasm leaf.
        _ => [F, F, F, leaf],
    }
}

/// **The manifest.** Classify one instruction across the four backends. Exhaustive by design — a new
/// [`Inst`] variant must be classified here (and rendered by [`catalog`]) before this crate compiles.
///
/// Ground truth for the two JIT columns: the Cranelift support gate (`temen_jit`'s `ensure_supported`)
/// and the wasm-JIT subset (`temen_wasm_jit`'s `block_value_types` typing pass). The conformance test
/// pins this against what those backends actually compile.
pub fn parity(inst: &Inst) -> [Cell; 4] {
    match inst {
        // ---- Pure scalar value ops: both JITs lower them natively. -----------------------------
        Inst::ConstI32(_)
        | Inst::ConstI64(_)
        | Inst::ConstF32(_)
        | Inst::ConstF64(_)
        | Inst::IntBin { .. }
        | Inst::IntCmp { .. }
        | Inst::IntBinImm { .. }
        | Inst::IntCmpImm { .. }
        | Inst::Eqz { .. }
        | Inst::Convert { .. }
        | Inst::Select { .. }
        | Inst::FBin { .. }
        | Inst::FUn { .. }
        | Inst::FCmp { .. }
        | Inst::FToISat { .. }
        | Inst::FToITrap { .. }
        | Inst::IToFConv { .. }
        | Inst::Cast { .. }
        | Inst::RefFunc { .. } => row(F, F),

        // Unary integer ops. wasm has `extend8_s`/`extend16_s` (both widths) and `i64.extend32_s`,
        // but **not** `i32.extend32_s` (it is the identity, so wasm defines no opcode) — the one
        // sub-op split in this family.
        Inst::IntUn {
            ty: IntTy::I32,
            op: IntUnOp::Extend32S,
            ..
        } => row(
            F,
            cell(
                Status::Declines,
                "i32.extend32_s is the identity; no wasm opcode",
            ),
        ),
        Inst::IntUn { .. } => row(F, F),

        // Scalar fused multiply-add: Cranelift has `fma`; core wasm has no scalar FMA opcode.
        Inst::Fma { .. } => row(F, cell(Status::Declines, NO_WASM_OP)),

        // ---- Guest linear memory: both JITs emit confined accesses / bulk memory. ---------------
        Inst::Load { .. }
        | Inst::Store { .. }
        | Inst::MemCopy { .. }
        | Inst::MemMove { .. }
        | Inst::MemFill { .. } => row(F, F),

        // ---- §12 atomics. Cranelift emits hardware atomics; so does the wasm-JIT over a shared
        // memory, and over an unshared one, where no other agent can touch the bytes, the plain
        // load/rmw/store sequence (#2608). ----------------------------------------------------------
        Inst::AtomicLoad { .. }
        | Inst::AtomicStore { .. }
        | Inst::AtomicRmw { .. }
        | Inst::AtomicCmpxchg { .. } => row(
            F,
            cell(
                Status::Full,
                "hardware atomic over a shared memory, plain sequence over an unshared one",
            ),
        ),
        // Standalone fence: both JITs handle it — Cranelift emits it; the wasm-JIT emits
        // `atomic.fence` over a shared memory and nothing over an unshared one (an observable no-op).
        Inst::AtomicFence { .. } => row(F, F),

        // ---- Calls. Direct/indirect calls lower on both JITs. -----------------------------------
        Inst::Call { .. } | Inst::CallIndirect(_) => row(F, F),
        // `call.cap` is a **family**, not one op: generic host caps lower on both interpreters and
        // Cranelift's cap-call thunk, but the process/serve/fork self-namespace ops (encoded as
        // `call.cap` sub-ops) have their own, narrower parity — the fork substrate runs only on the
        // tree-walk oracle today. Classify by `(type_id, op)`. (INVARIANTS.md #9; FORK.md §8.5;
        // ISSUES.md I36.)
        Inst::CapCall(c) => {
            let temen_ir::CapCall { type_id, op, .. } = &**c;
            parity_capcall(*type_id, *op)
        },
        // Other host-boundary calls / link forms: Cranelift emits a thunk (or `link` rewrites the
        // data-sym to an `i64.const` and the ref-sym to a `ref.func`); the wasm-JIT leaf-folds
        // every cap op underneath.
        Inst::CallImport(_)
        | Inst::CallImportDyn(_)
        | Inst::CallSym(_)
        | Inst::DataSym(_)
        | Inst::DataSelf { .. }
        | Inst::DataTop
        | Inst::RefSym { .. }
        | Inst::ExportHandle { .. }
        | Inst::ImportAttach { .. } => row(F, cell(Status::Declines, LEAF)),

        // ---- §3.5 capability reflection (`self.type_id`/`covers`): Cranelift services them via a
        // host thunk; the wasm-JIT leaf folds them to the interpreter. (`self.count`/`get`/
        // `resolve`/`label`/`attest` are now `call.cap CAP_SELF` — covered by the `CapCall` row.) ----
        Inst::CapSelfTypeId { .. } | Inst::CapSelfCovers { .. } => {
            row(F, cell(Status::Declines, HOST_OP))
        }

        // Per-vCPU TLS register: supported on every Cranelift target and lowered to the env cell's
        // `ENV_TLS_OFF` word on wasm-JIT (#1773).
        Inst::VcpuTlsGet | Inst::VcpuTlsSet { .. } => row(F, F),

        // ---- §12 fibers / threads / futex: Cranelift lowers them to host-runtime calls only where
        // the stack-switch substrate exists; the wasm-JIT (leaf) never runs concurrency itself. ---
        Inst::ContNew { .. }
        | Inst::ContResume { .. } // I48: the `block` flag is advisory scheduling only
        | Inst::Suspend { .. }
        | Inst::ThreadSpawn { .. }
        | Inst::ThreadJoin { .. }
        | Inst::MemoryWait { .. }
        | Inst::MemoryNotify { .. } => row(
            cell(Status::Conditional, FIBER_RT),
            cell(Status::Declines, LEAF),
        ),
        // setjmp/longjmp: Cranelift on the setjmp_rt targets; the wasm-JIT leaf folds them.
        Inst::SetJmp { .. } | Inst::LongJmp { .. } => row(
            cell(Status::Conditional, SETJMP_RT),
            cell(Status::Declines, LEAF),
        ),

        // ---- §17 SIMD (D58). The core lane ops lower on both JITs. -------------------------------
        Inst::ConstV128(_)
        | Inst::V128Load { .. }
        | Inst::V128Store { .. }
        | Inst::Splat { .. }
        | Inst::ExtractLane { .. }
        | Inst::ReplaceLane { .. }
        | Inst::VFloatCmp { .. }
        | Inst::VShift { .. }
        | Inst::VIntUn { .. }
        | Inst::VSatBin { .. }
        | Inst::VWiden { .. }
        | Inst::VNarrow { .. }
        | Inst::VConvert { .. }
        | Inst::VPMinMax { .. }
        | Inst::VPopcnt { .. }
        | Inst::VAvgr { .. }
        | Inst::VDot { .. }
        | Inst::VExtMul { .. }
        | Inst::VExtAddPairwise { .. }
        | Inst::VQ15MulrSat { .. }
        | Inst::VAnyTrue { .. }
        | Inst::VAllTrue { .. }
        | Inst::VBitmask { .. }
        | Inst::VFloatBin { .. }
        | Inst::VFloatUn { .. }
        | Inst::VBitBin { .. }
        | Inst::VNot { .. }
        | Inst::Bitselect { .. }
        | Inst::Shuffle { .. }
        | Inst::Swizzle { .. } => row(F, F),

        // `i64x2` min/max: Cranelift synthesizes it (per-lane compare + `bitselect`, since x86/aarch64
        // have no native `i64` vector min/max); wasm has no `i64x2` min/max opcode, so the wasm-JIT
        // folds it to the interp — the same treatment as `i8x16.mul`.
        Inst::VIntBin { shape, op, .. }
            if matches!(
                (*shape, *op),
                (
                    VShape::I64x2,
                    VIntBinOp::MinS | VIntBinOp::MinU | VIntBinOp::MaxS | VIntBinOp::MaxU
                )
            ) =>
        {
            row(F, cell(Status::Declines, "no i64x2 min/max op in wasm"))
        }
        // `i8x16.mul` has no wasm opcode (wasm omits byte-lane multiply); Cranelift synthesizes it
        // (widen → `i16x8` multiply → low-byte pack).
        Inst::VIntBin {
            shape: VShape::I8x16,
            op: VIntBinOp::Mul,
            ..
        } => row(F, cell(Status::Declines, "no i8x16.mul opcode in wasm")),
        Inst::VIntBin { .. } => row(F, F),

        // Lane integer compares. wasm omits the **unsigned `i64x2`** compares (`lt_u`/`gt_u`/`le_u`/
        // `ge_u`); Cranelift legalizes every shape.
        Inst::VIntCmp {
            shape: VShape::I64x2,
            op: VICmpOp::LtU | VICmpOp::GtU | VICmpOp::LeU | VICmpOp::GeU,
            ..
        } => row(
            F,
            cell(Status::Declines, "no unsigned i64x2 compare in wasm"),
        ),
        Inst::VIntCmp { .. } => row(F, F),

        // The two **relaxed-SIMD** ops (fused multiply-add, i8 dot): Cranelift picks the fused
        // behavior; core wasm has no opcode for either.
        Inst::VFma { .. } | Inst::VDotI8 { .. } => row(F, cell(Status::Declines, NO_WASM_OP)),
    }
}

/// Classify a [`Terminator`]. Every terminator lowers on all four backends today (irreducible
/// control flow is native; tail calls are lowered on both JITs), but the match stays exhaustive so a
/// new terminator forces a decision.
pub fn parity_term(term: &Terminator) -> [Cell; 4] {
    match term {
        Terminator::Br { .. }
        | Terminator::BrIf { .. }
        | Terminator::BrTable { .. }
        | Terminator::Return(_)
        | Terminator::ReturnCall { .. }
        | Terminator::ReturnCallIndirect { .. }
        | Terminator::Unreachable => row(F, F),
    }
}

/// Whether `backend` **runs `inst` itself** (`Full`, or target-conditional where its cfg holds) as
/// opposed to folding it to the oracle (`Declines`/`NotYet`). The single programmatic source of a
/// backend's supported-op set — the differential-test corpora consult it so their op selection can't
/// drift from the matrix (INVARIANTS.md #9: one shared predicate, one definition). `Conditional`
/// counts as supported because the harnesses that generate those ops run on the target where the
/// substrate exists.
pub fn supports(backend: Backend, inst: &Inst) -> bool {
    matches!(
        parity(inst)[backend as usize].status,
        Status::Full | Status::Conditional
    )
}

/// [`supports`] for a block terminator.
pub fn supports_term(backend: Backend, term: &Terminator) -> bool {
    matches!(
        parity_term(term)[backend as usize].status,
        Status::Full | Status::Conditional
    )
}

mod catalog;
pub use catalog::{catalog, Focus, Op};

pub mod compat;
pub mod probes;
mod render;
pub use render::{render_compat_json, render_compat_markdown, render_json, render_markdown};
