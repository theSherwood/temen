//! **Temen IR → WebAssembly emitter** — slice 1 of the browser wasm-JIT tier (`BROWSER.md`
//! § "wasm-JIT tier — design & implementation plan").
//!
//! Compiles a verified [`temen_ir::Module`]'s functions into one WebAssembly module (binary bytes,
//! hand-encoded — no dependencies, like the other escape-TCB-adjacent crates), so hot guest compute
//! can run on a wasm engine's optimizing tiers instead of the bytecode dispatch loop. **Fail-closed
//! like `temen-jit`**: anything outside the supported subset returns [`Error::Unsupported`] and the
//! caller keeps the function on the bytecode-interpreter tier.
//!
//! ## Emitted shape
//!
//! One exported wasm function `f{i}` per Temen function `i`. Each takes two prepended environment
//! params ahead of the Temen signature:
//!
//! - `win: i32` — the guest window's base address in linear memory (import `env.memory`);
//! - `env: i32` — the engine-side environment cell: cross-tier `call_interp` marshals its i64
//!   arg/result slots here (offset 16 on). Offset 0 is a legacy fuel slot the shipped emitter no
//!   longer debits (see below); it stays reserved so the scratch layout is unchanged.
//!
//! **Fuel is debited from a mutable wasm `i64` global** (exported `"fuel"`),
//! at the **IR-anchored safepoints** — one per function entry and one per taken back-edge — matching
//! the tree-walk/bytecode/Cranelift oracle exactly (INVARIANTS.md #9), so the emitted wasm traps
//! `OutOfFuel` at the *identical* safepoint for any budget (`tests/differential.rs` asserts exact
//! parity, not just the trap kind). A global (not a linear-memory cell) because no
//! guest memory store can alias it, so V8/TurboFan keeps the counter in a register across a hot
//! loop instead of reloading it every iteration — measured **1.5–2.8× on hot integer loops**, up to
//! the no-fuel bound (BROWSER.md § "Fuel in a global"). The global self-initializes to the standard
//! `1<<61` region budget, so a host that seeds the old `env`-cell no-ops harmlessly; a host wanting
//! a tighter bound (or to re-arm across regions on a reused instance) sets the `"fuel"` export
//! before the call. Fuel here is per-region/per-vCPU (as the linear-memory cell already was — the
//! threads tier allocates one budget per Worker); cross-thread preemption rides the separate
//! `epoch_cell` (temen-run), never this counter.
//!
//! ## Confinement (the load-bearing part)
//!
//! Every guest access lowers through the unified 1-level SoftMMU PTE table ([`softmmu`], `#3446`,
//! `INVARIANTS.md` #2): each virtual page `vpn = ea >> page_log2` maps to one host-maintained `u32`
//! PTE (`0 = PROT_NONE`, `phys_base | 1 = PROT_RO`, `phys_base | 3 = PROT_RW`) stored in host-only
//! linear memory at `global.get $pagestate + (vpn << 2)`. Every admitted access checks
//! `ea < va_limit`, `pte & perm != 0`, and page-boundary straddling, then accesses
//! `(pte & addr_mask) | (ea & page_mask)` directly with **no masking or clamping**.
//!
//! An out-of-window, unmapped, NULL-guard, or read-only-write access **faults at the offending
//! access** (`MemoryFault` with `ENV_FAULT_OFF = ea`) — it is never aliased back into the window.
//! TEMEN-specific traps (memory fault, fuel) route through the imported `env.trap(code)` (the host
//! records the code; the following `unreachable` aborts); div/rem-by-zero, signed-overflow, and
//! `unreachable` map to wasm's own identical traps.
//!
//! ## Control flow
//!
//! SSA values live in wasm locals (one per block-scoped value — block params first, then each
//! instruction's results, mirroring the verifier's numbering). A function's blocks **nest as
//! structured control flow** when its CFG is reducible (`Structure`: a `loop` per loop header, a
//! `block` per dominator-tree child, each edge one `br`). Otherwise, and in split functions, they run
//! under the **block dispatcher**: a `loop` re-dispatches on a `$next` local via `br_table` over one
//! wasm `block` per Temen block. The two differ only in how an edge reaches its target
//! (`FnCtx::transfer`). Branch arguments are pushed onto the operand stack *then* popped into the
//! target's param locals (reverse order), so a self-branch that permutes its own params can't read an
//! already-overwritten local; an argument already in its param's local is not moved.
//!
//! Structured control flow made nim's tools 1.5× faster in Chromium (#2099). It made no difference to
//! Lua's one giant interpreter loop (BROWSER.md); a program of many functions with multi-block loops
//! is what re-dispatching each block slows.
//!
//! Proven by `tests/differential.rs`: every kernel runs on the interpreter (the oracle) and on the
//! emitted wasm under `wasmi`, in both lowerings, comparing results **and trap kinds**.

#![forbid(unsafe_code)]

use temen_ir::cap_id;
use temen_ir::{
    AtomicRmwOp, BinOp, Block, Captured, CmpOp, ConvOp, Func, FuncType, Inst, IntTy, IntUnOp,
    LoadOp, Module, StoreOp, Terminator, TypeEntry, VBinOp, VReduceOp, VTernaryOp, VUnOp, ValType,
};

/// Resolve an interned call type index (#922) to its [`FuncType`] — the index a call variant
/// (`call.dyn`, `call.cap`, …) carries in place of an inline signature. A miss returns a
/// static empty signature so callers stay total (the module was already verified, so a well-formed
/// index always resolves to a `Func`).
fn sig_of(types: &[TypeEntry], t: u32) -> &FuncType {
    static EMPTY: FuncType = FuncType {
        params: Vec::new(),
        results: Vec::new(),
    };
    match types.get(t as usize) {
        Some(TypeEntry::Func(ft)) => ft,
        _ => &EMPTY,
    }
}

// The codes `env.trap` delivers are the one trap wire code ([`temen_ir::trap_code`]), so a host maps
// one straight to its trap (`Trap::from_code`) and a code means the same trap on every engine. They
// were 1/2/3 before #1735 — DivByZero/IntOverflow/BadConversion to every other engine.

/// Trap code delivered through `env.trap` when a `Terminator::Unreachable` executes (#2396).
pub const TRAP_UNREACHABLE: i32 = temen_ir::trap_code::UNREACHABLE as i32;
/// Trap code delivered through `env.trap` when the per-dispatch fuel counter goes negative.
pub const TRAP_OUT_OF_FUEL: i32 = temen_ir::trap_code::OUT_OF_FUEL as i32;
/// Trap code delivered through `env.trap` when an access fails the SoftMMU bounds or PTE check
/// (`last >= va_limit` or `pte & perm == 0` — the §4 `MemoryFault` at the offending access).
pub const TRAP_MEMORY_FAULT: i32 = temen_ir::trap_code::MEMORY_FAULT as i32;
/// Trap code delivered through `env.trap` when a #1627 spill push would run past the host's spill
/// region (`[ENV_SPILL_SP_OFF] + bytes > [ENV_SPILL_END_OFF]`) — the spill-mode analogue of the
/// interpreter's call-depth `StackOverflow`, which is how the host reports it.
pub const TRAP_SPILL_OVERFLOW: i32 = temen_ir::trap_code::STACK_OVERFLOW as i32;
/// Trap code matching `temen_ir::trap_code::FREEZE` for cooperative freeze unwind (`#3547`).
pub const TRAP_FREEZE: i32 = temen_ir::trap_code::FREEZE as i32;

/// Why a module was refused. Fail-closed: the caller runs the module on the interpreter tier.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Error {
    /// An instruction / terminator / type outside the v1 subset (the payload names it).
    Unsupported(&'static str),
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Error::Unsupported(what) => write!(f, "unsupported by the wasm tier: {what}"),
        }
    }
}

/// The wasm global index of the fuel counter — global 0, emitted first so the `mapped` global follows
/// it at index 1 (see [`MAPPED_GLOBAL_IDX`]).
const FUEL_GLOBAL_IDX: u32 = 0;
/// The fuel global's instantiation-time default — the standard per-region budget every host seed
/// site writes (`1 << 61`). Because the global self-initializes to this, an emitted module runs
/// with the usual generous bound even if the host never touches the `"fuel"` export; a host that
/// wants a *tighter* bound (or to re-arm the counter across regions on a reused instance) sets the
/// export to a smaller value before the call.
const FUEL_DEFAULT: i64 = 1 << 61;

/// The wasm global index of the **live virtual address limit (`va_limit`)** (#717 / #3446). The
/// SoftMMU bounds check compares `last >= va_limit` against this global (cached in a per-function
/// local across calls via [`emit_mem_state_load`]). It self-initializes to `1 << size_log2`, and
/// the host updates it whenever the guest grows/maps memory or updates the PTE table.
const MAPPED_GLOBAL_IDX: u32 = 1;

/// The wasm global index of the **live window base** (#1312) — kept at index 2 for ABI stability
/// with `env` / call-site reloads; SoftMMU derives physical addresses from per-page `u32` PTEs.
const WIN_GLOBAL_IDX: u32 = 2;

/// The wasm global index of the **SoftMMU `u32` PTE table base** (#3446) — always emitted at index
/// 3 and exported as `"pagestate"`. Read into `table_l` alongside `mapped_l` (`emit_mem_state_load`).
const PAGESTATE_GLOBAL_IDX: u32 = 3;

mod pic;
pub use pic::{
    compile_library_wasm, compute_linked_pic_eligibility, pic_got_word_count, LinkedPicEligibility,
    PicGotCallTarget, PicLibSummary, PicWasmLib, PIC_GOT_DATA_BASE_OFF, PIC_GOT_DATA_TOP_OFF,
    PIC_GOT_HEADER_BYTES, PIC_GOT_HEADER_WORDS, PIC_GOT_REF_FUNC_BASE_OFF, PIC_GOT_TABLE_MASK_OFF,
    PIC_GOT_TLS_BASE_OFF, PIC_IMPORT_BOUNCE_BASE, PIC_META_CODEC_VERSION,
};

mod freeze;
pub use freeze::{
    decode_freeze_frames, RawCapturedFrame, RawCapturedVal, FREEZE_ENTRY_BYTES,
    FREEZE_FRAME_HEADER_BYTES, FREEZE_STATE_NONE, FREEZE_STATE_OVERFLOW, FREEZE_STATE_UNWINDING,
};
mod softmmu;
pub use softmmu::{
    build_identity_pte_table, default_softmmu_page_log2, softmmu_pte_addr_mask, SOFTMMU_PAGE_LOG2,
    SOFTMMU_PAGE_SIZE, SOFTMMU_PTE_ADDR_MASK, SOFTMMU_PTE_DIRTY, SOFTMMU_PTE_READ, SOFTMMU_PTE_RW,
    SOFTMMU_PTE_WRITE,
};

// ---- wasm binary encoding primitives -------------------------------------------------------------

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn sleb64(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0);
        if done {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn sleb32(out: &mut Vec<u8>, v: i32) {
    sleb64(out, v as i64);
}

fn valtype_byte(t: ValType) -> Result<u8, Error> {
    match t {
        ValType::I32 => Ok(0x7f),
        ValType::I64 => Ok(0x7e),
        ValType::F32 => Ok(0x7d),
        ValType::F64 => Ok(0x7c),
        ValType::V128 => Ok(0x7b),
        // ref types are interpreter-tier (no funcref/externref values in the emitted subset).
        _ => Err(Error::Unsupported("ref value type")),
    }
}

// A handful of opcode groups the emitter uses; everything else is written as raw bytes at the
// emission site with a comment.
const OP_UNREACHABLE: u8 = 0x00;
const OP_LOOP: u8 = 0x03;
const OP_IF: u8 = 0x04;
const OP_ELSE: u8 = 0x05;
const OP_END: u8 = 0x0b;
const OP_BR: u8 = 0x0c;
const OP_BR_IF: u8 = 0x0d;
const OP_BR_TABLE: u8 = 0x0e;
const OP_RETURN: u8 = 0x0f;
const OP_CALL: u8 = 0x10;
// Tail-call proposal (shipped in V8 ≥ Chrome 112, wasmi ≥ 0.47, Wasmtime): a true tail call that
// **reuses the caller's frame** (O(1) stack), matching the interpreter's frame-reusing `Op::TailCall`.
const OP_RETURN_CALL: u8 = 0x12;
const OP_RETURN_CALL_INDIRECT: u8 = 0x13;
const OP_BLOCK: u8 = 0x02;
const OP_LOCAL_GET: u8 = 0x20;
const OP_LOCAL_SET: u8 = 0x21;
const OP_LOCAL_TEE: u8 = 0x22;
const OP_SELECT: u8 = 0x1b;
const OP_I32_CONST: u8 = 0x41;
const OP_I64_CONST: u8 = 0x42;
const BLOCKTYPE_VOID: u8 = 0x40;

/// Push an immediate operand of type `ty` ([`Inst::IntBinImm`]) as a wasm constant.
fn imm_const(code: &mut Vec<u8>, ty: IntTy, imm: i64) {
    match ty {
        IntTy::I32 => {
            code.push(OP_I32_CONST);
            sleb32(code, imm as i32);
        }
        IntTy::I64 => {
            code.push(OP_I64_CONST);
            sleb64(code, imm);
        }
    }
}

/// `IntBin` opcodes are contiguous in wasm in exactly [`BinOp`]'s declaration order.
fn intbin_opcode(ty: IntTy, op: BinOp) -> u8 {
    let idx = BinOp::ALL.iter().position(|o| *o == op).unwrap() as u8;
    match ty {
        IntTy::I32 => 0x6a + idx,
        IntTy::I64 => 0x7c + idx,
    }
}

fn intcmp_opcode(ty: IntTy, op: CmpOp) -> u8 {
    // wasm orders lt/gt before le/ge; CmpOp orders le before gt — map explicitly.
    let (i32op, i64op) = match op {
        CmpOp::Eq => (0x46, 0x51),
        CmpOp::Ne => (0x47, 0x52),
        CmpOp::LtS => (0x48, 0x53),
        CmpOp::LtU => (0x49, 0x54),
        CmpOp::LeS => (0x4c, 0x57),
        CmpOp::LeU => (0x4d, 0x58),
        CmpOp::GtS => (0x4a, 0x55),
        CmpOp::GtU => (0x4b, 0x56),
        CmpOp::GeS => (0x4e, 0x59),
        CmpOp::GeU => (0x4f, 0x5a),
    };
    match ty {
        IntTy::I32 => i32op,
        IntTy::I64 => i64op,
    }
}

/// Scalar unary integer opcode (`None` for `i32.extend32_s`, which is the identity).
fn intun_opcode(ty: IntTy, op: IntUnOp) -> Option<u8> {
    Some(match (ty, op) {
        (IntTy::I32, IntUnOp::Clz) => 0x67,
        (IntTy::I32, IntUnOp::Ctz) => 0x68,
        (IntTy::I32, IntUnOp::Popcnt) => 0x69,
        (IntTy::I32, IntUnOp::Extend8S) => 0xc0,
        (IntTy::I32, IntUnOp::Extend16S) => 0xc1,
        (IntTy::I32, IntUnOp::Extend32S) => return None,
        (IntTy::I64, IntUnOp::Clz) => 0x79,
        (IntTy::I64, IntUnOp::Ctz) => 0x7a,
        (IntTy::I64, IntUnOp::Popcnt) => 0x7b,
        (IntTy::I64, IntUnOp::Extend8S) => 0xc2,
        (IntTy::I64, IntUnOp::Extend16S) => 0xc3,
        (IntTy::I64, IntUnOp::Extend32S) => 0xc4,
    })
}

// ---- scalar float opcodes (all map 1:1 to core wasm; `Fma` has no core-wasm scalar op) ----------

fn fbin_opcode(ty: temen_ir::FloatTy, op: temen_ir::FBinOp) -> u8 {
    use temen_ir::FBinOp::*;
    // wasm f32 add..copysign are 0x92..0x98, f64 add..copysign 0xa0..0xa6, in FBinOp's exact order.
    let idx = match op {
        Add => 0,
        Sub => 1,
        Mul => 2,
        Div => 3,
        Min => 4,
        Max => 5,
        Copysign => 6,
    };
    match ty {
        temen_ir::FloatTy::F32 => 0x92 + idx,
        temen_ir::FloatTy::F64 => 0xa0 + idx,
    }
}

fn fun_opcode(ty: temen_ir::FloatTy, op: temen_ir::FUnOp) -> u8 {
    use temen_ir::FUnOp::*;
    // wasm orders abs neg ceil floor trunc nearest sqrt; FUnOp orders sqrt before ceil — map explicitly.
    let (f32op, f64op) = match op {
        Abs => (0x8b, 0x99),
        Neg => (0x8c, 0x9a),
        Ceil => (0x8d, 0x9b),
        Floor => (0x8e, 0x9c),
        Trunc => (0x8f, 0x9d),
        Nearest => (0x90, 0x9e),
        Sqrt => (0x91, 0x9f),
    };
    match ty {
        temen_ir::FloatTy::F32 => f32op,
        temen_ir::FloatTy::F64 => f64op,
    }
}

fn fcmp_opcode(ty: temen_ir::FloatTy, op: temen_ir::FCmpOp) -> u8 {
    use temen_ir::FCmpOp::*;
    // wasm orders eq ne lt gt le ge; FCmpOp orders le before gt — map explicitly.
    let (f32op, f64op) = match op {
        Eq => (0x5b, 0x61),
        Ne => (0x5c, 0x62),
        Lt => (0x5d, 0x63),
        Le => (0x5f, 0x65),
        Gt => (0x5e, 0x64),
        Ge => (0x60, 0x66),
    };
    match ty {
        temen_ir::FloatTy::F32 => f32op,
        temen_ir::FloatTy::F64 => f64op,
    }
}

/// #1856: turn a NaN `min`/`max` result into the IR's canonical quiet NaN, `0x7FC0_0000` (f32) /
/// `0x7FF8_0000_0000_0000` (f64). The IR defines `min`/`max` to yield it on any NaN input (the
/// interpreter's `fmin`/`fmax`, which the JIT's `canonicalize_nan` matches), but wasm's `min`/`max`
/// may return an input NaN with its payload and sign, and a reinterpret or a store makes those bits
/// observable. Expects the result on the stack and leaves the canonical value there, using `tmp` (the
/// result's own local) as scratch. `x != x` holds exactly on NaN: a flag for `select` on a scalar, a
/// lane mask for `v128.bitselect` when `lanes`.
fn emit_canonical_nan(code: &mut Vec<u8>, tmp: u32, ty: temen_ir::FloatTy, lanes: bool) {
    code.push(OP_LOCAL_SET);
    uleb(code, tmp as u64);
    let (canon, shape) = match ty {
        temen_ir::FloatTy::F32 => (0x7FC0_0000u32.to_le_bytes().to_vec(), VShape::F32x4),
        temen_ir::FloatTy::F64 => (
            0x7FF8_0000_0000_0000u64.to_le_bytes().to_vec(),
            VShape::F64x2,
        ),
    };
    if lanes {
        emit_simd(code, 12); // v128.const
        for _ in 0..16 / canon.len() {
            code.extend_from_slice(&canon);
        }
    } else {
        code.push(match ty {
            temen_ir::FloatTy::F32 => 0x43, // f32.const
            temen_ir::FloatTy::F64 => 0x44, // f64.const
        });
        code.extend_from_slice(&canon);
    }
    for _ in 0..3 {
        code.push(OP_LOCAL_GET);
        uleb(code, tmp as u64);
    }
    if lanes {
        emit_simd(
            code,
            vfloatcmp_sub(shape, VFCmpOp::Ne).expect("a float shape"),
        );
        emit_simd(code, 82); // v128.bitselect
    } else {
        code.push(fcmp_opcode(ty, temen_ir::FCmpOp::Ne));
        code.push(OP_SELECT);
    }
}

/// `i32/i64.trunc_sat_f32/f64_{s,u}` — the `0xFC` prefix + subopcode (saturating float→int).
fn ftoisat_subop(op: temen_ir::FToI) -> u8 {
    let (fty, ity, signed) = op.parts();
    // subopcode = (int:i32=0/i64=4) + (float:f32=0/f64=2) + (signed?0:1).
    let base = match ity {
        IntTy::I32 => 0,
        IntTy::I64 => 4,
    } + match fty {
        temen_ir::FloatTy::F32 => 0,
        temen_ir::FloatTy::F64 => 2,
    };
    base + if signed { 0 } else { 1 }
}

/// `i32/i64.trunc_f32/f64_{s,u}` — the trapping float→int opcodes (NaN / out-of-range trap).
fn ftoitrap_opcode(op: temen_ir::FToI) -> u8 {
    let (fty, ity, signed) = op.parts();
    match (ity, fty, signed) {
        (IntTy::I32, temen_ir::FloatTy::F32, true) => 0xa8,
        (IntTy::I32, temen_ir::FloatTy::F32, false) => 0xa9,
        (IntTy::I32, temen_ir::FloatTy::F64, true) => 0xaa,
        (IntTy::I32, temen_ir::FloatTy::F64, false) => 0xab,
        (IntTy::I64, temen_ir::FloatTy::F32, true) => 0xae,
        (IntTy::I64, temen_ir::FloatTy::F32, false) => 0xaf,
        (IntTy::I64, temen_ir::FloatTy::F64, true) => 0xb0,
        (IntTy::I64, temen_ir::FloatTy::F64, false) => 0xb1,
    }
}

/// `f32/f64.convert_i32/i64_{s,u}` — int→float.
fn itof_opcode(op: temen_ir::IToF) -> u8 {
    let (ity, fty, signed) = op.parts();
    match (fty, ity, signed) {
        (temen_ir::FloatTy::F32, IntTy::I32, true) => 0xb2,
        (temen_ir::FloatTy::F32, IntTy::I32, false) => 0xb3,
        (temen_ir::FloatTy::F32, IntTy::I64, true) => 0xb4,
        (temen_ir::FloatTy::F32, IntTy::I64, false) => 0xb5,
        (temen_ir::FloatTy::F64, IntTy::I32, true) => 0xb7,
        (temen_ir::FloatTy::F64, IntTy::I32, false) => 0xb8,
        (temen_ir::FloatTy::F64, IntTy::I64, true) => 0xb9,
        (temen_ir::FloatTy::F64, IntTy::I64, false) => 0xba,
    }
}

/// `demote`/`promote`/`reinterpret` cast opcode.
fn cast_opcode(op: temen_ir::CastOp) -> u8 {
    use temen_ir::CastOp::*;
    match op {
        Demote => 0xb6,
        Promote => 0xbb,
        ReinterpI32F32 => 0xbe,
        ReinterpF32I32 => 0xbc,
        ReinterpI64F64 => 0xbf,
        ReinterpF64I64 => 0xbd,
    }
}

/// `(opcode, access width, result type)` for a load.
fn load_op(op: LoadOp) -> Result<(u8, u64, ValType), Error> {
    Ok(match op {
        LoadOp::I32 => (0x28, 4, ValType::I32),
        LoadOp::I64 => (0x29, 8, ValType::I64),
        LoadOp::F32 => (0x2a, 4, ValType::F32),
        LoadOp::F64 => (0x2b, 8, ValType::F64),
        LoadOp::I32_8S => (0x2c, 1, ValType::I32),
        LoadOp::I32_8U => (0x2d, 1, ValType::I32),
        LoadOp::I32_16S => (0x2e, 2, ValType::I32),
        LoadOp::I32_16U => (0x2f, 2, ValType::I32),
        LoadOp::I64_8S => (0x30, 1, ValType::I64),
        LoadOp::I64_8U => (0x31, 1, ValType::I64),
        LoadOp::I64_16S => (0x32, 2, ValType::I64),
        LoadOp::I64_16U => (0x33, 2, ValType::I64),
        LoadOp::I64_32S => (0x34, 4, ValType::I64),
        LoadOp::I64_32U => (0x35, 4, ValType::I64),
        LoadOp::V128 => return Err(Error::Unsupported("v128.load uses emit_softmmu_v128_load")),
    })
}

/// `(plain-load opcode, plain-store opcode, access width)` for a §12 atomic of integer type `ty`.
/// Atomics are 4- or 8-byte only (`atomic_width`), so the plain `i32`/`i64` load/store carry them.
fn atomic_ops(ty: IntTy) -> (u8, u8, u64) {
    match ty {
        IntTy::I32 => (0x28, 0x36, 4), // i32.load, i32.store
        IntTy::I64 => (0x29, 0x37, 8), // i64.load, i64.store
    }
}

/// #2608 — a **hardware atomic** over a shared memory: the threads-proposal access `op` (its `i32`
/// opcode after the `0xFE` prefix; every `i64` form is the next one) for `ty`, with the confined
/// address and operands on the stack. Its memarg states the natural alignment, as an atomic's must.
/// The confined address is aligned whenever the guest's is, since every window base is 8-aligned
/// (a flat backing, a shared region by contract, a detached child's page-sized header), so the
/// natural-align trap that precedes it is the one that fires, as on the interpreter.
///
/// Over a shared memory another agent (a thread, or a process on another Worker) can touch the bytes
/// between a plain load and store, so only the hardware op is atomic. Over an unshared one nothing
/// can, so the plain load/(rmw)/store sequence is observably identical. It is also what `wasmi`,
/// which has no threads proposal, runs in the differentials. The memory import's type states which
/// it is, so an emit that disagrees with the memory it is given fails to link.
fn emit_atomic(code: &mut Vec<u8>, op: u8, ty: IntTy) {
    let (wide, align) = match ty {
        IntTy::I32 => (0, 2),
        IntTy::I64 => (1, 3),
    };
    code.extend_from_slice(&[0xFE, op + wide, align, 0x00]); // memarg: align, offset 0
}

/// The threads-proposal `i32` opcode of an atomic RMW ([`emit_atomic`]).
fn atomic_rmw_opcode(op: AtomicRmwOp) -> u8 {
    match op {
        AtomicRmwOp::Add => 0x1E,
        AtomicRmwOp::Sub => 0x25,
        AtomicRmwOp::And => 0x2C,
        AtomicRmwOp::Or => 0x33,
        AtomicRmwOp::Xor => 0x3A,
        AtomicRmwOp::Xchg => 0x41,
    }
}

/// The arithmetic/bitwise `BinOp` an atomic RMW applies (all but `Xchg`, handled separately).
fn rmw_binop(op: AtomicRmwOp) -> BinOp {
    match op {
        AtomicRmwOp::Add => BinOp::Add,
        AtomicRmwOp::Sub => BinOp::Sub,
        AtomicRmwOp::And => BinOp::And,
        AtomicRmwOp::Or => BinOp::Or,
        AtomicRmwOp::Xor => BinOp::Xor,
        AtomicRmwOp::Xchg => unreachable!("xchg is lowered without a binop"),
    }
}

/// `(opcode, access width)` for a store.
fn store_op(op: StoreOp) -> Result<(u8, u64), Error> {
    Ok(match op {
        StoreOp::I32 => (0x36, 4),
        StoreOp::I64 => (0x37, 8),
        StoreOp::F32 => (0x38, 4),
        StoreOp::F64 => (0x39, 8),
        StoreOp::I32_8 => (0x3a, 1),
        StoreOp::I32_16 => (0x3b, 2),
        StoreOp::I64_8 => (0x3c, 1),
        StoreOp::I64_16 => (0x3d, 2),
        StoreOp::I64_32 => (0x3e, 4),
        StoreOp::V128 => {
            return Err(Error::Unsupported(
                "v128.store uses emit_softmmu_v128_store",
            ))
        }
    })
}

// ---- §17 SIMD (v128) opcodes -------------------------------------------------------------------
//
// Every core-wasm SIMD op is the `0xFD` prefix + a uleb128 subopcode (many are ≥128, so 2 bytes).
// These helpers return the subopcode; [`emit_simd`] writes the prefix + uleb. The numbers are the
// finalized (fixed-128, non-relaxed) wasm SIMD assignments; the exhaustive `tests/simd.rs`
// differential re-derives every one against the bytecode oracle, so a wrong number can't slip
// through (wasmi rejects an invalid encoding, or the lane result diverges).
//
// Deferred to a later increment (fail-closed here → the module stays on the interpreter): the
// widening / reduction family (`extend`/`narrow`/`extmul`/`extadd_pairwise`/`dot`/`q15mulr`) and
// **relaxed** SIMD (`VFma`, `VDotI8` — no core-wasm opcode, like scalar `Fma`).

use temen_ir::{
    VFCmpOp, VFloatBinOp, VFloatUnOp, VICmpOp, VIntBinOp, VIntUnOp, VNarrowOp, VPMinMaxOp,
    VSatBinOp, VShape, VShiftOp, VWidenOp,
};

const OP_SIMD_PREFIX: u8 = 0xfd;

/// Write a SIMD instruction: the `0xFD` prefix + the uleb subopcode.
fn emit_simd(code: &mut Vec<u8>, sub: u32) {
    code.push(OP_SIMD_PREFIX);
    uleb(code, sub as u64);
}

/// `<shape>.splat` subopcode.
fn vsplat_sub(shape: VShape) -> u32 {
    match shape {
        VShape::I8x16 => 15,
        VShape::I16x8 => 16,
        VShape::I32x4 => 17,
        VShape::I64x2 => 18,
        VShape::F32x4 => 19,
        VShape::F64x2 => 20,
    }
}

/// `<shape>.extract_lane[_s/_u]` subopcode (narrow int shapes carry the sign choice).
fn vextract_sub(shape: VShape, signed: bool) -> u32 {
    match shape {
        VShape::I8x16 => {
            if signed {
                21
            } else {
                22
            }
        }
        VShape::I16x8 => {
            if signed {
                24
            } else {
                25
            }
        }
        VShape::I32x4 => 27,
        VShape::I64x2 => 29,
        VShape::F32x4 => 31,
        VShape::F64x2 => 33,
    }
}

/// `<shape>.replace_lane` subopcode.
fn vreplace_sub(shape: VShape) -> u32 {
    match shape {
        VShape::I8x16 => 23,
        VShape::I16x8 => 26,
        VShape::I32x4 => 28,
        VShape::I64x2 => 30,
        VShape::F32x4 => 32,
        VShape::F64x2 => 34,
    }
}

/// Lane-wise integer binary op subopcode (`None` for the holes wasm omits: `i8x16.mul`, `i64x2`
/// min/max).
fn vintbin_sub(shape: VShape, op: VIntBinOp) -> Option<u32> {
    use VIntBinOp::*;
    Some(match (shape, op) {
        (VShape::I8x16, Add) => 110,
        (VShape::I8x16, Sub) => 113,
        (VShape::I8x16, MinS) => 118,
        (VShape::I8x16, MinU) => 119,
        (VShape::I8x16, MaxS) => 120,
        (VShape::I8x16, MaxU) => 121,
        (VShape::I16x8, Add) => 142,
        (VShape::I16x8, Sub) => 145,
        (VShape::I16x8, Mul) => 149,
        (VShape::I16x8, MinS) => 150,
        (VShape::I16x8, MinU) => 151,
        (VShape::I16x8, MaxS) => 152,
        (VShape::I16x8, MaxU) => 153,
        (VShape::I32x4, Add) => 174,
        (VShape::I32x4, Sub) => 177,
        (VShape::I32x4, Mul) => 181,
        (VShape::I32x4, MinS) => 182,
        (VShape::I32x4, MinU) => 183,
        (VShape::I32x4, MaxS) => 184,
        (VShape::I32x4, MaxU) => 185,
        (VShape::I64x2, Add) => 206,
        (VShape::I64x2, Sub) => 209,
        (VShape::I64x2, Mul) => 213,
        // i8x16.mul and i64x2 min/max have no wasm opcode.
        _ => return None,
    })
}

/// Lane-wise integer comparison subopcode (`i64x2` has only signed `eq`/`ne`/`lt`/`gt`/`le`/`ge`).
fn vintcmp_sub(shape: VShape, op: VICmpOp) -> Option<u32> {
    use VICmpOp::*;
    let base = match shape {
        VShape::I8x16 => 35,
        VShape::I16x8 => 45,
        VShape::I32x4 => 55,
        VShape::I64x2 => {
            return Some(match op {
                Eq => 214,
                Ne => 215,
                LtS => 216,
                GtS => 217,
                LeS => 218,
                GeS => 219,
                // i64x2 has no unsigned lane compares in wasm.
                LtU | GtU | LeU | GeU => return None,
            });
        }
        VShape::F32x4 | VShape::F64x2 => return None,
    };
    Some(base + op.index() as u32)
}

/// Lane-wise float comparison subopcode.
fn vfloatcmp_sub(shape: VShape, op: VFCmpOp) -> Option<u32> {
    let base = match shape {
        VShape::F32x4 => 65,
        VShape::F64x2 => 71,
        _ => return None,
    };
    Some(base + op.index() as u32)
}

/// Lane-wise integer shift subopcode (integer shapes only).
fn vshift_sub(shape: VShape, op: VShiftOp) -> Option<u32> {
    let base = match shape {
        VShape::I8x16 => 107,
        VShape::I16x8 => 139,
        VShape::I32x4 => 171,
        VShape::I64x2 => 203,
        _ => return None,
    };
    Some(base + op.index() as u32)
}

/// Lane-wise unary integer op subopcode (`abs`/`neg`, every integer shape).
fn vintun_sub(shape: VShape, op: VIntUnOp) -> Option<u32> {
    let base = match shape {
        VShape::I8x16 => 96,
        VShape::I16x8 => 128,
        VShape::I32x4 => 160,
        VShape::I64x2 => 192,
        _ => return None,
    };
    Some(base + op.index() as u32) // Abs=+0, Neg=+1
}

/// Saturating add/sub subopcode (`i8x16`/`i16x8` only).
fn vsatbin_sub(shape: VShape, op: VSatBinOp) -> Option<u32> {
    use VSatBinOp::*;
    Some(match (shape, op) {
        (VShape::I8x16, AddS) => 111,
        (VShape::I8x16, AddU) => 112,
        (VShape::I8x16, SubS) => 114,
        (VShape::I8x16, SubU) => 115,
        (VShape::I16x8, AddS) => 143,
        (VShape::I16x8, AddU) => 144,
        (VShape::I16x8, SubS) => 146,
        (VShape::I16x8, SubU) => 147,
        _ => return None,
    })
}

/// `<shape>.avgr_u` subopcode (`i8x16`/`i16x8` only).
fn vavgr_sub(shape: VShape) -> Option<u32> {
    match shape {
        VShape::I8x16 => Some(123),
        VShape::I16x8 => Some(155),
        _ => None,
    }
}

/// `<shape>.all_true` subopcode (integer shapes).
fn valltrue_sub(shape: VShape) -> Option<u32> {
    match shape {
        VShape::I8x16 => Some(99),
        VShape::I16x8 => Some(131),
        VShape::I32x4 => Some(163),
        VShape::I64x2 => Some(195),
        _ => None,
    }
}

/// `<shape>.bitmask` subopcode (integer shapes).
fn vbitmask_sub(shape: VShape) -> Option<u32> {
    match shape {
        VShape::I8x16 => Some(100),
        VShape::I16x8 => Some(132),
        VShape::I32x4 => Some(164),
        VShape::I64x2 => Some(196),
        _ => None,
    }
}

/// Lane-wise binary float op subopcode.
fn vfloatbin_sub(shape: VShape, op: VFloatBinOp) -> Option<u32> {
    let base = match shape {
        VShape::F32x4 => 228,
        VShape::F64x2 => 240,
        _ => return None,
    };
    Some(base + op.index() as u32) // Add..Max contiguous
}

/// Lane-wise unary float op subopcode (abs/neg/sqrt regular; ceil/floor/trunc/nearest scattered).
fn vfloatun_sub(shape: VShape, op: VFloatUnOp) -> Option<u32> {
    use VFloatUnOp::*;
    Some(match (shape, op) {
        (VShape::F32x4, Abs) => 224,
        (VShape::F32x4, Neg) => 225,
        (VShape::F32x4, Sqrt) => 227,
        (VShape::F32x4, Ceil) => 103,
        (VShape::F32x4, Floor) => 104,
        (VShape::F32x4, Trunc) => 105,
        (VShape::F32x4, Nearest) => 106,
        (VShape::F64x2, Abs) => 236,
        (VShape::F64x2, Neg) => 237,
        (VShape::F64x2, Sqrt) => 239,
        (VShape::F64x2, Ceil) => 116,
        (VShape::F64x2, Floor) => 117,
        (VShape::F64x2, Trunc) => 122,
        (VShape::F64x2, Nearest) => 148,
        _ => return None,
    })
}

/// Lane-wise pseudo-min/max subopcode (float shapes).
fn vpminmax_sub(shape: VShape, op: VPMinMaxOp) -> Option<u32> {
    use VPMinMaxOp::*;
    Some(match (shape, op) {
        (VShape::F32x4, Pmin) => 234,
        (VShape::F32x4, Pmax) => 235,
        (VShape::F64x2, Pmin) => 246,
        (VShape::F64x2, Pmax) => 247,
        _ => return None,
    })
}

/// Whole-vector bitwise binary op subopcode.
fn vbitbin_sub(op: temen_ir::VBitBinOp) -> u32 {
    use temen_ir::VBitBinOp::*;
    match op {
        And => 78,
        Or => 80,
        Xor => 81,
        AndNot => 79,
    }
}

/// Int↔float / float↔float lane conversion subopcode (all in-subset).
fn vconvert_sub(op: temen_ir::VCvtOp) -> u32 {
    use temen_ir::VCvtOp::*;
    match op {
        F32x4ConvertI32x4S => 250,
        F32x4ConvertI32x4U => 251,
        I32x4TruncSatF32x4S => 248,
        I32x4TruncSatF32x4U => 249,
        F32x4DemoteF64x2Zero => 94,
        F64x2PromoteLowF32x4 => 95,
        F64x2ConvertLowI32x4S => 254,
        F64x2ConvertLowI32x4U => 255,
        I32x4TruncSatF64x2SZero => 252,
        I32x4TruncSatF64x2UZero => 253,
    }
}

// ---- deferred SIMD family (widening / reduction) — added in the simd2 slice ---------------------
//
// wasm lays these out as `{low_s, high_s, low_u, high_u}` contiguously per result shape (a different
// order than [`VWidenOp`]'s `{LowS, LowU, HighS, HighU}`), so map the op to that lane-order offset.
fn widen_lane_offset(op: VWidenOp) -> u32 {
    match op {
        VWidenOp::LowS => 0,
        VWidenOp::HighS => 1,
        VWidenOp::LowU => 2,
        VWidenOp::HighU => 3,
    }
}

/// Lane **widen** (`extend_low/high_<src>_s/u`) subopcode; `shape` is the wider **result** shape.
fn vwiden_sub(shape: VShape, op: VWidenOp) -> Option<u32> {
    let base = match shape {
        VShape::I16x8 => 135, // from i8x16
        VShape::I32x4 => 167, // from i16x8
        VShape::I64x2 => 199, // from i32x4
        _ => return None,
    };
    Some(base + widen_lane_offset(op))
}

/// Lane **narrow** (`narrow_<src>_s/u`) subopcode; `shape` is the narrow **result** shape.
fn vnarrow_sub(shape: VShape, op: VNarrowOp) -> Option<u32> {
    let base = match shape {
        VShape::I8x16 => 101, // from i16x8
        VShape::I16x8 => 133, // from i32x4
        _ => return None,
    };
    Some(base + op.index() as u32) // S=+0, U=+1
}

/// Extended (widening) multiply (`extmul_low/high_<src>_s/u`) subopcode; `shape` is the wide result.
fn vextmul_sub(shape: VShape, op: VWidenOp) -> Option<u32> {
    let base = match shape {
        VShape::I16x8 => 156, // from i8x16
        VShape::I32x4 => 188, // from i16x8
        VShape::I64x2 => 220, // from i32x4
        _ => return None,
    };
    Some(base + widen_lane_offset(op))
}

/// Extended pairwise add (`extadd_pairwise_<src>_s/u`) subopcode; `shape` is the wide result.
fn vextadd_sub(shape: VShape, signed: bool) -> Option<u32> {
    let base = match shape {
        VShape::I16x8 => 124, // from i8x16
        VShape::I32x4 => 126, // from i16x8
        _ => return None,
    };
    Some(base + if signed { 0 } else { 1 })
}

// ---- per-function value typing (mirrors the verifier's function-flat numbering, #3496) -----------

/// Flat value types for `f` (`1:1` with flat `ValIdx`).
fn func_value_types(m: &Module, f: &Func) -> Result<Vec<ValType>, Error> {
    func_value_types_inner(m, f, false)
}

fn func_value_types_inner(m: &Module, f: &Func, pic: bool) -> Result<Vec<ValType>, Error> {
    let mut types = Vec::new();
    for b in &f.blocks {
        append_block_value_types(m, f, b, &mut types, pic, |_| {})?;
    }
    Ok(types)
}

/// Append one block's value types (params then each instruction's results) onto flat `tys`.
/// `defined` hears after each instruction the total flat value count so far. Only the v1 subset
/// (plus Stage 4 PIC ops when `pic` is true) is typed; anything else is `Unsupported` (fail-closed).
fn append_block_value_types(
    m: &Module,
    f: &Func,
    b: &Block,
    tys: &mut Vec<ValType>,
    pic: bool,
    mut defined: impl FnMut(usize),
) -> Result<(), Error> {
    tys.extend_from_slice(f.params_of(b));
    for inst in f.insts_of(b) {
        // Gate instructions outside the v1 wasm-JIT subset (they stay on the interpreter tier).
        match inst {
            Inst::Fma { .. } => return Err(Error::Unsupported("scalar fma (no core-wasm op)")),
            Inst::Load { op, .. } if *op != LoadOp::V128 => {
                let _ = load_op(*op)?;
            }
            Inst::CallSym { import, .. } if pic => {
                let Some(ft) = pic::call_sym_sig(m, *import) else {
                    return Err(Error::Unsupported("non-func call.sym in PIC library"));
                };
                for &t in ft.params.iter().chain(&ft.results) {
                    let _ = valtype_byte(t)?;
                }
            }
            Inst::DataSym { .. } | Inst::DataSelf { .. } | Inst::DataTop | Inst::RefSym { .. }
                if pic => {}
            Inst::CapCall { .. }
            | Inst::CallImport { .. }
            | Inst::CallImportDyn { .. }
            | Inst::CallSym { .. }
            | Inst::ImportAttach { .. }
            | Inst::ExportHandle { .. }
            | Inst::CapSelfTypeId { .. }
            | Inst::CapSelfCovers { .. }
            | Inst::DataSym { .. }
            | Inst::DataSelf { .. }
            | Inst::DataTop
            | Inst::RefSym { .. }
            | Inst::ContNew { .. }
            | Inst::ContResume { .. }
            | Inst::Suspend { .. }
            | Inst::ThreadSpawn { .. }
            | Inst::ThreadJoin { .. }
            | Inst::MemoryWait { .. }
            | Inst::MemoryNotify { .. }
            | Inst::SetJmp { .. }
            | Inst::VTernary {
                op: VTernaryOp::Fma { .. },
                ..
            } => {
                return Err(Error::Unsupported("instruction outside the v1 subset"));
            }
            _ => {}
        }
        let res = inst
            .result_types(
                |func| m.funcs.get(func as usize).map(|f| f.results.as_slice()),
                &m.imports,
                &m.types,
                |a| tys.get(a as usize).copied(),
            )
            .ok_or(Error::Unsupported("instruction operand/signature"))?;
        res.append_to(tys);
        defined(tys.len());
    }
    Ok(())
}

/// Each value defined in `b` (`start..end` in flat `tys`), with its **slot**: its index in its
/// type's pool of locals ([`emit_func`]). Values whose live ranges are disjoint share a slot
/// (#2281): V8's baseline compiler walks every local at every merge, so a function that gave each
/// of its thousand values a local of its own compiled many times slower per byte.
///
/// One backward pass over the block. Values `pinned` names (those a later block reads directly,
/// #2454/#3496) take no pool slot: each lives in a colored local outside the pools
/// ([`lay_out_locals`]), and keeps [`PINNED`] here. Ancestor operands (`v < start`) are ignored
/// here because their locals belong to their defining block.
fn block_slots(
    m: &Module,
    f: &Func,
    b: &Block,
    tys: &mut Vec<ValType>,
    pinned: impl Iterator<Item = usize>,
    scratch: &mut SlotScratch,
    pic: bool,
) -> Result<Vec<u32>, Error> {
    let start = tys.len();
    let SlotScratch { ends, free } = scratch;
    ends.clear();
    append_block_value_types(m, f, b, tys, pic, |n| ends.push(n - start))?;
    let n = tys.len() - start;
    free.iter_mut().for_each(Vec::clear);
    let mut next = [0u32; NTYPES];
    let mut slot = vec![u32::MAX; n];
    for v in pinned {
        if v >= start && v - start < n {
            slot[v - start] = PINNED;
        }
    }
    let b_tys = &tys[start..];
    let mut take = |v: usize, slot: &mut [u32], free: &mut [Vec<u32>; NTYPES]| {
        if v < start {
            return; // dominating ancestor value: already has its own pinned local
        }
        let rel = v - start;
        if rel < n && slot[rel] == u32::MAX {
            let t = val_type_slot(b_tys[rel]);
            slot[rel] = free[t].pop().unwrap_or_else(|| {
                next[t] += 1;
                next[t] - 1
            });
        }
    };
    b.term.for_each_operand(&f.vals, &f.edges, &mut |v| {
        take(*v as usize, &mut slot, free)
    });
    for (j, inst) in f.insts_of(b).iter().enumerate().rev() {
        let defs = j.checked_sub(1).map_or(b.params.len(), |p| ends[p])..ends[j];
        inst.for_each_operand(&f.vals, &f.cap_calls, &mut |v| {
            take(*v as usize, &mut slot, free)
        });
        for r in defs.clone() {
            take(start + r, &mut slot, free); // a result nothing reads still writes its local
        }
        for r in defs.filter(|&r| slot[r] != PINNED) {
            free[val_type_slot(b_tys[r])].push(slot[r]);
        }
    }
    for v in 0..b.params.len() {
        take(start + v, &mut slot, free); // a param nothing reads is still written by every edge in
    }
    Ok(slot)
}

/// The slot of a value in no pool ([`block_slots`]).
const PINNED: u32 = u32::MAX - 1;

/// [`block_slots`]' buffers, reused across a function's blocks: where each instruction's results
/// end, and each pool's free slots.
#[derive(Default)]
struct SlotScratch {
    ends: Vec<usize>,
    free: [Vec<u32>; NTYPES],
}

/// One pool of locals per [`ValType`] variant: I32, I64, F32, F64, V128, Ref, Cap.
const NTYPES: usize = 7;

/// The pool a value of type `t` takes its local from.
fn val_type_slot(t: ValType) -> usize {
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

/// Each pool's type, by [`val_type_slot`].
const POOL_TYPES: [ValType; NTYPES] = [
    ValType::I32,
    ValType::I64,
    ValType::F32,
    ValType::F64,
    ValType::V128,
    ValType::Ref,
    ValType::Cap,
];

/// A function's values laid out in wasm locals ([`lay_out_locals`]).
struct Locals {
    /// Function-flat SSA value types (`0..total_vals`).
    types: Vec<ValType>,
    /// Starting flat `ValIdx` of each block, with a trailing sentinel `total_vals`
    /// (`block_starts.len() == f.blocks.len() + 1`).
    block_starts: Vec<usize>,
    /// `local_of[val]`: the wasm local holding flat SSA value `val`.
    local_of: Vec<u32>,
    /// The locals' types, in declaration order.
    decl: Vec<ValType>,
    /// Cross-block SSA values read outside their defining block (`#2454`, `#3496`).
    captured: Captured,
    /// The local, and type, of each captured definition in [`Captured::def`].
    pinned: Vec<(u32, ValType)>,
}

/// Lay out the values of `f`'s blocks in wasm locals from index `first` on, type by type: the type's
/// pool ([`emit_func`], [`block_slots`]), then a local for each cross-block definition of that
/// type. Only the blocks `laid_out` admits (one group's, in a split function) count towards a pool.
fn lay_out_locals(
    m: &Module,
    f: &Func,
    first: u32,
    pic: bool,
    laid_out: impl Fn(usize) -> bool,
) -> Result<Locals, Error> {
    let fn_results: Vec<usize> = m.funcs.iter().map(|ff| ff.results.len()).collect();
    let captured = f.captured(&fn_results, &m.imports, &m.types);
    let mut scratch = SlotScratch::default();
    let mut types: Vec<ValType> = Vec::new();
    let mut block_starts: Vec<usize> = Vec::with_capacity(f.blocks.len() + 1);
    let mut local_of: Vec<u32> = Vec::new();
    for (k, b) in f.blocks.iter().enumerate() {
        block_starts.push(types.len());
        let pinned = captured.def[captured.defined_in(k)].iter();
        let slots = block_slots(
            m,
            f,
            b,
            &mut types,
            pinned.map(|&v| v as usize),
            &mut scratch,
            pic,
        )?;
        local_of.extend_from_slice(&slots);
    }
    block_starts.push(types.len());

    // Pool size per type = the most slots of that type any laid-out block uses.
    let mut pool = [0u32; NTYPES];
    for k in 0..f.blocks.len() {
        if !laid_out(k) {
            continue;
        }
        let lo = block_starts[k];
        let hi = block_starts[k + 1];
        for (t, &s) in types[lo..hi].iter().zip(&local_of[lo..hi]) {
            if s != PINNED {
                let i = val_type_slot(*t);
                pool[i] = pool[i].max(s + 1);
            }
        }
    }
    let def_ty: Vec<ValType> = captured.def.iter().map(|&v| types[v as usize]).collect();
    let (color, npinned) = color_captured(&captured, &def_ty, f.blocks.len());
    // Lay the types out one after another, each its pool then its captured definitions' locals;
    // `base[t]` is the first local of type `t`.
    let mut base = [0u32; NTYPES];
    let mut decl = Vec::new();
    for (i, &t) in POOL_TYPES.iter().enumerate() {
        base[i] = first + decl.len() as u32;
        decl.resize(decl.len() + (pool[i] + npinned[i]) as usize, t);
    }
    let pinned: Vec<(u32, ValType)> = def_ty
        .iter()
        .zip(&color)
        .map(|(&t, &c)| {
            let i = val_type_slot(t);
            (base[i] + pool[i] + c, t)
        })
        .collect();
    for k in 0..f.blocks.len() {
        let lo = block_starts[k];
        let hi = block_starts[k + 1];
        if !laid_out(k) {
            local_of[lo..hi].fill(0);
            continue;
        }
        for v in lo..hi {
            let s = local_of[v];
            local_of[v] = if s != PINNED {
                base[val_type_slot(types[v])] + s
            } else {
                let d = captured.id(v as u32);
                pinned[d.expect("a value in no pool is captured")].0
            };
        }
    }
    Ok(Locals {
        types,
        block_starts,
        local_of,
        decl,
        captured,
        pinned,
    })
}

/// Share locals among a function's captured definitions (#2454): two that are never live at once
/// can hold one local. Returns each definition's colour, its index among its type's locals, and how
/// many each type needs.
///
/// One local each would be correct, but a large function captures thousands of values, and V8's
/// optimizing compiler slows with every local a loop assigns: QuickJS's interpreter loop compiled
/// eleven times slower. The definitions are SSA values, so of two live at once one is defined where
/// the other is live: colouring them in dominance order, each with the lowest colour of its type
/// that none live at its definition holds, needs only as many colours as are ever live at once.
/// Live where a definition is: those live at its block's entry ([`Captured::live_in`]), and every
/// one its block defines before it (the dead ones among them only cost a colour). A definition live
/// at a block's entry comes from a block above it, with a smaller index, so the definitions' order
/// (by block and value) is a dominance order.
fn color_captured(
    captured: &Captured,
    def_ty: &[ValType],
    nblocks: usize,
) -> (Vec<u32>, [u32; NTYPES]) {
    let mut color = vec![u32::MAX; captured.def.len()];
    let mut ncolors = [0u32; NTYPES];
    let mut busy: Vec<bool> = Vec::new();
    let mut live: Vec<usize> = Vec::new();
    for a in 0..nblocks {
        let here = captured.defined_in(a);
        if here.is_empty() {
            continue;
        }
        live.clear();
        live.extend(captured.live_in(a));
        for d in here.clone() {
            let t = val_type_slot(def_ty[d]);
            busy.clear();
            busy.resize(ncolors[t] as usize + 1, false);
            for e in live.iter().copied().chain(here.start..d) {
                if val_type_slot(def_ty[e]) == t {
                    debug_assert!(color[e] != u32::MAX, "a live definition is coloured first");
                    if let Some(b) = busy.get_mut(color[e] as usize) {
                        *b = true;
                    }
                }
            }
            color[d] = busy.iter().position(|&b| !b).expect("one colour is free") as u32;
            ncolors[t] = ncolors[t].max(color[d] + 1);
        }
    }
    (color, ncolors)
}

// ---- tiering analysis (slice 3): which functions the JIT tier emits vs. leaves to the interp ------

/// Per-function tiering classification for a module (`BROWSER.md` § "wasm-JIT tier", slice 3).
/// The JIT tier emits the **in-subset** functions and routes a call to an **interp-callable** one
/// through the engine (a cross-tier call); a guest is `mixed_ok` when func 0 and everything it
/// reaches is one or the other (and nothing reachable suspends — a JITted frame can't unwind, so
/// suspension anywhere forces the whole guest to the interpreter).
#[derive(Clone, Debug)]
pub struct Analysis {
    /// `in_subset[i]` — function `i` is entirely within the integer compute subset the emitter
    /// lowers directly (it becomes an emitted `f{i}`).
    pub in_subset: Vec<bool>,
    /// `interp_leaf[i]` — function `i` is **not** in-subset but is safe to run on the bytecode
    /// engine as a cross-tier leaf: a [`marshallable_sig`] signature (each arg/result fits the
    /// scratch — `i32`/`i64`/`f32`/`f64` one slot, `v128` two, #749), **memory-free**, makes no calls (a true
    /// leaf, so no transitive window/state to share), and no concurrency / capability / `gc.roots`
    /// ops (#1546 — a root-scan from inside a bounce cannot see the emitted caller's frame). A JITted
    /// caller reaches it via `env.call_interp`.
    pub interp_leaf: Vec<bool>,
    /// `reachable[i]` — function `i` is reachable from func 0 through call edges.
    pub reachable: Vec<bool>,
    /// Every reachable function is in-subset or an interp leaf, func 0 is in-subset, and nothing
    /// reachable uses concurrency — i.e. the guest can run on the JIT tier (with cross-tier calls).
    pub mixed_ok: bool,
}

/// A block terminator the emitter lowers. Tail calls (`return_call`/`return_call.dyn`) are
/// included: they lower to the ordinary call sequence (direct / cross-tier / indirect) leaving the
/// callee's results on the stack, followed by `return` — semantically identical, without frame reuse.
/// (`-O2` produces `return_call` for *any* function whose last statement is a call, so accepting them
/// keeps those hot functions — e.g. Doom's `I_FinishUpdate` — emittable rather than interpreter-tier.)
fn term_in_subset(t: &Terminator) -> bool {
    matches!(
        t,
        Terminator::Br { .. }
            | Terminator::BrIf { .. }
            | Terminator::BrTable { .. }
            | Terminator::Return(_)
            | Terminator::Unreachable
            | Terminator::ReturnCall { .. }
            | Terminator::ReturnCallIndirect { .. }
    )
}

/// Whether every instruction, terminator, and value type of `f` is in the emitter's integer compute
/// subset — reusing [`func_value_types`] (which errors on any out-of-subset instruction) as the
/// single source of truth, plus a type check (all values i32/i64) and the terminator check.
fn func_in_subset(m: &Module, f: &Func) -> bool {
    func_in_subset_inner(m, f, false)
}

pub(crate) fn func_in_subset_inner(m: &Module, f: &Func, pic: bool) -> bool {
    func_value_types_inner(m, f, pic)
        .is_ok_and(|types| types.iter().all(|t| valtype_byte(*t).is_ok()))
        && f.blocks.iter().all(|b| term_in_subset(&b.term))
}

/// Whether any function reaches an `ADDRESS_SPACE` page op at all — `map`/`unmap`/`protect`/`map_any` (iface 5
/// ops 0–2, 5). The browser's §14 codegen entry and its cooperative tier-up key their **paged** routing
/// on this (#1151 Slice 2c; the coop tier since #1919): a unit whose leaves can
/// remap pages must emit with the per-access page check, since a `map` inside a bounced leaf is
/// carried only by the post-bounce `"pagestate"`/`"mapped"` refresh (the mask-only tier's scalar
/// `"mapped"` cannot represent an `Ro`/hole state and would deny everything). A linked `vm_map` is
/// one of these: linking rewrites the `call.sym` to this `call.cap`.
pub fn module_uses_addr_space_page_ops(m: &Module) -> bool {
    m.funcs.iter().any(|f| {
        f.iter_insts().any(|i| {
            matches!(i, Inst::CapCall { idx, .. } if {
                let c = f.cap_call(*idx);
                matches!((c.type_id, c.op), (cap_id::ADDRESS_SPACE, 0..=2 | 5))
            })
        })
    })
}

/// Cap on the **estimated** emitted body size of a single function (bytes). wasm engines reject a
/// function body over a hard limit (V8: 7,654,321 bytes), which fails `WebAssembly.compile` for the
/// *whole* module. Set well under that so the conservative estimate below (which over-estimates on
/// the shipped guests) leaves margin. The one shipped case is the SQLite VDBE dispatcher, whose
/// bulk-memory body (~7.75 MB) rejoins the subset under #1004 — kept on the interpreter here.
const MAX_EST_EMITTED_FN_BYTES: usize = 6_500_000;

/// A conservative upper-bound estimate of `f`'s emitted wasm body size. Memory ops carry the fat
/// confine + NULL-guard sequence; every block is a `br_table` dispatch target whose edges shuffle
/// the target block's params ([`emit_edge`]). Calibrated to over-estimate on the shipped cards
/// (0.52–0.84 of the true body size), so `est ≤ cap` implies the real body clears the engine limit
/// with margin. Fail-safe both ways: an under-estimate merely lets an over-limit function through to
/// a graceful `WebAssembly.compile` fallback (as before #1004), an over-estimate keeps an emittable
/// function on the interpreter (a cross-tier leaf) — never an escape (§4 confinement is unaffected).
pub fn est_emitted_size(f: &Func) -> usize {
    let pcount = |t: u32| f.blocks.get(t as usize).map_or(0, |b| b.params.len());
    f.blocks
        .iter()
        .map(|b| {
            let insts: usize = f
                .insts_of(b)
                .iter()
                .map(|i| match i {
                    Inst::Load {
                        op: LoadOp::V128, ..
                    }
                    | Inst::Store {
                        op: StoreOp::V128, ..
                    } => 128,
                    Inst::Load { .. } | Inst::Store { .. } => 28,
                    Inst::MemCopy { .. } | Inst::MemFill { .. } => 256,
                    _ => 24,
                })
                .sum();
            let edges: usize = match &b.term {
                Terminator::BrTable {
                    targets, default, ..
                } => f
                    .edges(*targets)
                    .iter()
                    .chain(std::iter::once(default))
                    .map(|e| 8 + 6 * pcount(e.0))
                    .sum(),
                Terminator::BrIf {
                    then_blk, else_blk, ..
                } => 8 + 6 * (pcount(*then_blk) + pcount(*else_blk)),
                Terminator::Br { target, .. } => 8 + 6 * pcount(*target),
                _ => 8,
            };
            8 + insts + edges
        })
        .sum()
}

/// Drop functions whose estimated emitted body exceeds [`MAX_EST_EMITTED_FN_BYTES`] from `in_subset`
/// — they stay on the interpreter (a cross-tier leaf under the reactor/tier-up paths, exactly as the
/// pre-#1004 bulk-mem exclusion left the SQLite dispatcher). Shared by every subset computation so
/// the size valve is uniform.
fn cap_oversized(m: &Module, in_subset: &mut [bool]) {
    let cap = max_est_emitted_fn_bytes();
    for (i, f) in m.funcs.iter().enumerate() {
        if in_subset[i] && est_emitted_size(f) > cap {
            in_subset[i] = false;
        }
    }
}

/// The effective [`cap_oversized`] cap: [`MAX_EST_EMITTED_FN_BYTES`] unless overridden by
/// [`set_max_est_emitted_fn_bytes`] (`0` = default).
pub fn max_est_emitted_fn_bytes() -> usize {
    match MAX_EST_EMITTED_FN_BYTES_OVERRIDE.load(core::sync::atomic::Ordering::Relaxed) {
        0 => MAX_EST_EMITTED_FN_BYTES,
        n => n,
    }
}

/// Override the [`cap_oversized`] cap for subsequent emits (`0` restores the default). A **host
/// policy** knob (the browser's `temen_coop_set_emit_cap`): [`MAX_EST_EMITTED_FN_BYTES`] guards the
/// engine's hard per-function limit, but a host's *optimizer* can give up far below it — Chromium's
/// TurboFan dies with `V8 process OOM (Zone)` optimizing the JACL compiler's 0.5–0.8 MB
/// `br_table`-dispatch functions (#1384), crashing the renderer seconds after the run — so a host
/// that has measured its limit keeps such functions on the interpreter (cross-tier leaves) from here.
pub fn set_max_est_emitted_fn_bytes(bytes: usize) {
    MAX_EST_EMITTED_FN_BYTES_OVERRIDE.store(bytes, core::sync::atomic::Ordering::Relaxed);
}

static MAX_EST_EMITTED_FN_BYTES_OVERRIDE: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Cap on the **estimated** emitted size of the whole module (bytes) — the module-total analog of
/// [`MAX_EST_EMITTED_FN_BYTES`] (#1038). The wasm-compiled engine runs under a hard linear-memory
/// ceiling (1 GiB in the browser threads build), and an over-large emit runs out of memory *inside*
/// `emit_module` — Rust's OOM handler then aborts the whole engine instance, the one failure in the
/// tree that crashed instead of declining. Every emit entry now checks the [`est_emitted_size`] sum
/// of its emit set **before** allocating: the whole-program/reactor entries decline (`Unsupported` —
/// the open chain falls through to the tier-up driver), the tier-up entries degrade (drop the
/// largest-estimate functions to cross-tier leaves until the total fits), and the §22 unit emitter
/// declines (the invoke runs interpreted). Calibrated on the assets shipped then (reactor emit sets):
/// the largest legitimate card was nifler at 94 MiB (the LLVM-route build, since retired, #2028) —
/// which emitted and ran fine in the 1 GiB browser build — then nimsem 34 MiB, SQLite 24 MiB; the
/// known engine-killer (Postgres, 15 067 funcs) estimates 117 MiB. 104 MiB sits mid-gap: ~11%
/// headroom over the largest known-good emit and ~11% under the known-fatal size. Fail-safe like the per-function valve: a
/// decline/degrade only routes more code to the interpreter oracle, never an escape.
const MAX_EST_EMITTED_MODULE_BYTES: usize = 104 << 20;

/// The function indices `f` calls (direct `Call`s + tail-call terminators — the latter keeps the
/// reachability sound even though a tail call itself isn't emitted).
fn func_callees(f: &Func) -> Vec<u32> {
    let mut out = Vec::new();
    for b in &f.blocks {
        for inst in f.insts_of(b) {
            if let Inst::Call { func, .. } = inst {
                out.push(*func);
            }
        }
        if let Terminator::ReturnCall { func, .. } = &b.term {
            out.push(*func);
        }
    }
    out
}

/// Whether `f` makes an indirect call (`call.dyn`), which can dispatch to **any** function
/// through the identity funcref table — an edge direct-call reachability can't see.
fn func_uses_indirect(f: &Func) -> bool {
    f.iter_insts()
        .any(|i| matches!(i, Inst::CallIndirect { .. }))
        || f.blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::ReturnCallIndirect { .. }))
}

/// What a host's cross-tier bounce can do besides run its callee to its end, when it services
/// `env.call_interp` over the run's **live** window, powerbox and fuel (#888): the input
/// [`bounce_serviceable`] takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BounceHost {
    /// #1627 — it scans the words the emitted frames beneath it spilled, so a callee that reaches
    /// `gc.roots` sees every root. Needs the shared reserved table (B2): the local-table emit has
    /// no spill path.
    pub spill: bool,
    /// #2443 — it can wait for its task: a callee's thread, futex or child op stops the task from
    /// inside the bounce, as the op stops it interpreted. Executor 2's bounces can, each task
    /// owning a thread; the pump's region bounces cannot, its other tasks waiting behind them.
    pub parks: bool,
    /// `#3263` — true when the domain holds no `LiveOffer` / `AnimatedOffer` and no parking host
    /// capability, so calls through non-builtin interfaces (`>= cap_id::GUEST_IMPL_BASE`) complete
    /// synchronously inside a bounce without parking on a server domain. Defaults to `false`
    /// (fail-closed: assumes a `GUEST_IMPL_BASE..` call may reach a live server).
    pub sync_only_ifaces: bool,
    /// `#3510` — host-supplied import names whose implementation rewrites the caller's stack or
    /// process image and therefore cannot run inside a synchronous `call_interp` bounce beneath an
    /// emitted wasm frame. Kept generic here so `temen-wasm-jit` stays personality-agnostic; POSIX
    /// embedders pass `temen_posix::NON_BOUNCEABLE_IMPORTS`.
    pub non_bounceable_imports: &'static [&'static str],
    /// `#3547` — emit cold cooperative freeze safepoint & post-call unwind stubs so the host can
    /// preempt emitted wasm frames into canonical `FrameSnap` records without falling back to
    /// `Engine::Bytecode` while `FreezeAuthority` is held.
    pub freezable: bool,
}

/// Per function: can a cross-tier bounce *into* it be completed by the nested drive that services
/// `env.call_interp` (`temen-interp`'s `drive_nested`) for `host`? — #1370.
///
/// A bounce is a **synchronous** nested drive: one `Vm` plus its fibers, run to completion while the
/// emitted frame that called it is still on the stack. `drive_nested` therefore has arms for exactly
/// the outcomes that can finish without a scheduler — `Done`/`Suspended`/`CapPending`, the fiber ops
/// (`ContNew`/`ContResume`/`FiberSuspend`), and the §22 `Jit*` ops — and traps `CapFault` on anything
/// else, unless its host can wait for its task ([`BounceHost::parks`], #2443): then it hands a
/// scheduler op's stop back to that host, which applies it to the task. Three op families cannot
/// be served by a bounce that cannot wait, and each is then a *seed* below:
///
/// * **threads** (`thread.spawn`/`join`) — no peer vCPU exists inside a bounce;
/// * **futex** (`memory.wait`/`notify`) — a wait that matches can never be woken (every party that
///   could store is either parked here or blocked behind this bounce), and a notify cannot reach the
///   outer driver's waiters, which would be a lost wakeup rather than a trap;
/// * **child ops** ([`starts_or_joins`]) — a spawn has no task to start, and a join none to park.
///
/// Whatever its host:
///
/// * **`suspend`** — `drive_nested`'s `FiberSuspend` arm needs a resumer on its chain, and the chain
///   is empty at a bounce entry, so it `CapFault`s. `cont.new` is *not* a seed: the drive owns both
///   sides of the fibers it makes, and gating it would drop working coverage.
/// * **`cont.resume` / `cont.resume.block`** ([`resumes_a_fiber`], [`resumes_blocking`]):
///   - `cont.resume.block` can park the calling task if the fiber parks, so it counts as a
///     scheduler op (refused when `!host.parks`, serviced by `run_parallel_bounce` when
///     `host.parks`).
///   - Non-blocking `cont.resume` runs whatever function its funcref names, which the direct call
///     graph cannot follow. In the unified runtime (`temen-runtime`), `run_parallel_bounce`
///     (`host.parks = true`) runs the full parallel carrier loop, so a fiber that parks on a
///     futex, thread join, or child op cleanly returns `FIBER_PARKED` to the resumer and wakes
///     asynchronously; only server/serve ops (`refused`) keep `a_fiber_may_stop` true there. When
///     `!host.parks`, any `schedules` or `refused` op in the module keeps `cont.resume` refused.
///
/// The **`gc.roots`** seed (#1546) is here for a different and sharper reason than the ones
/// above. The bounce *can* run it — and that is the problem: it completes and returns an **incomplete
/// answer**. GC.md §3.1 requires coverage of "every fiber not actively executing guest mutator code
/// **+ the caller of `gc.roots`**", and at a bounce the caller chain runs down into the **emitted
/// frame** that called `env.call_interp`. That frame's live values are wasm locals and operand-stack
/// entries, which nothing can enumerate — not the guest, not the host (BROWSER.md: "on wasm even a
/// thunk can't see JITted locals"). A root held only there is silently omitted, and a non-moving
/// collector then frees a live object. Every other seed fails *closed* (a trap, or a decline); this
/// one would fail **open**, which is why it is a seed rather than a documented limitation.
///
/// The property is **transitive**: inside a bounce every callee runs on the same nested drive, so a
/// leaf is admissible only if its whole callee closure is. The fixpoint below propagates the seeds
/// backwards over direct call edges. A `call.dyn` can dispatch to any table slot, so once anything in
/// the module is unserviceable an indirect-calling function is conservatively unserviceable too —
/// the same fail-closed posture [`analyze_from`] takes for indirect reachability.
///
/// This gate matters only in the shared-reserved-table (B2) leaf set below, which admits any
/// [`marshallable_sig`] non-subset function. The strict [`interp_leaf`] set used with a local table
/// already excludes all of this via [`Func::uses_concurrency`]. Without it, a language runtime's
/// scheduler (the canonical shape — JACL's `jacl_sched_run_main`) becomes a cross-tier leaf, its
/// caller stays emitted, and the first futex op inside the bounce traps the whole run to the
/// interpreter. That breaks the tier-up contract that eligibility is "a pure acceleration, never a
/// correctness gate": the same call made *inline* completes fine. Marking the callee unserviceable
/// instead lets the emit fixpoint cascade its callers off, so a region is never emitted into a bounce
/// that cannot complete — and the rest of the module still tiers up.
///
/// The last seed, [`serves_or_calls_a_server`] (#744), holds whatever the host: a `svc.wait` or a
/// live call parks its task in a way a bounce's host does not take back.
///
/// **Keep the seeds in lockstep with `CoopPump::bounce` / `run_parallel_bounce`.** Widening those
/// loops to service an op is what earns dropping a seed here — not the reverse.
fn bounce_serviceable(m: &Module, host: BounceHost) -> Vec<bool> {
    // #1627: in spill mode every emitted frame beneath a bounce has pushed its live words, so a
    // bounce into `gc.roots` scans them (`CoopRun::bounce`'s `spill`) and that seed drops.
    let _ = host.spill;
    let refused = |f: &Func| {
        serves_or_calls_a_server(f, !host.sync_only_ifaces)
            || rewrites_stack_or_image(m, f, host.non_bounceable_imports)
    };
    let schedules =
        |f: &Func| f.uses_threads() || f.uses_futex() || starts_or_joins(f) || resumes_blocking(f);
    let a_fiber_may_stop = m
        .funcs
        .iter()
        .any(|f| refused(f) || (!host.parks && schedules(f)));
    reaches(m, |f| {
        f.uses_suspend()
            || refused(f)
            || (!host.parks && schedules(f))
            || (a_fiber_may_stop && resumes_a_fiber(f))
    })
    .into_iter()
    .map(|b| !b)
    .collect()
}

/// #2376 / #3510 — whether `f` rewrites the call stack or process image in a way an emitted wasm
/// frame beneath `call_interp` cannot survive: `setjmp`/`longjmp` (cannot unwind through emitted
/// wasm frames), core `self.clone_caller` / `self.exec_module`, or any host-declared
/// `non_bounceable_imports` (cloning or replacing `world.image` inside a bounce would leave an
/// emitted caller running over a truncated stack or a defunct image).
fn rewrites_stack_or_image(m: &Module, f: &Func, non_bounceable_imports: &[&str]) -> bool {
    if f.uses_setjmp() {
        return true;
    }
    f.iter_insts().any(|i| match i {
        Inst::CapCall { idx, .. } => {
            let c = f.cap_call(*idx);
            c.type_id == temen_ir::CAP_SELF_TYPE_ID
                && matches!(
                    c.op & 0xFF,
                    temen_ir::self_op::CLONE_CALLER | temen_ir::self_op::EXEC_MODULE
                )
        }
        Inst::CallImport { import, .. } => {
            !non_bounceable_imports.is_empty()
                && m.imports
                    .get(*import as usize)
                    .is_some_and(|imp| non_bounceable_imports.contains(&imp.name.as_str()))
        }
        _ => false,
    })
}

/// Whether `f` resumes a fiber (`cont.resume` or `cont.resume.block`), running code the call graph
/// does not name.
fn resumes_a_fiber(f: &Func) -> bool {
    f.iter_insts().any(|i| matches!(i, Inst::ContResume { .. }))
}

/// Whether `f` performs a blocking fiber resume (`cont.resume.block`), which can park the calling
/// task if the resumed fiber parks.
fn resumes_blocking(f: &Func) -> bool {
    f.iter_insts()
        .any(|i| matches!(i, Inst::ContResume { block: true, .. }))
}

/// #744 — whether `f` makes an `Instantiator` call: it starts a child, or joins, polls, detaches or
/// kills one, which only its task's scheduler can serve.
fn starts_or_joins(f: &Func) -> bool {
    f.iter_insts()
        .any(|i| matches!(i, Inst::CapCall { idx, .. } if f.cap_call(*idx).type_id == cap_id::INSTANTIATOR))
}

/// #744 — whether `f` serves calls or makes one to a server: `svc.wait` parks its task until a
/// client calls, and a call through a non-builtin interface (`>= cap_id::GUEST_IMPL_BASE`) may
/// reach a live offer and park its task unless `include_ifaces` is false (`sync_only_ifaces`).
fn serves_or_calls_a_server(f: &Func, include_ifaces: bool) -> bool {
    f.iter_insts().any(|i| match i {
        Inst::CapCall { idx, .. } => {
            let c = f.cap_call(*idx);
            (c.type_id == temen_ir::CAP_SELF_TYPE_ID && c.op == temen_ir::self_op::SVC_WAIT)
                || (include_ifaces && temen_ir::is_non_builtin_iface(c.type_id))
        }
        _ => false,
    })
}

/// Distinct `FuncType` signatures invoked by `CallIndirect` / `ReturnCallIndirect` in `f`.
fn func_indirect_sigs(m: &Module, f: &Func) -> Vec<FuncType> {
    let mut isigs: Vec<FuncType> = Vec::new();
    for b in &f.blocks {
        for inst in f.insts_of(b) {
            if let Inst::CallIndirect { ty, .. } = inst {
                let ft = sig_of(&m.types, *ty);
                if !isigs.contains(ft) {
                    isigs.push(ft.clone());
                }
            }
        }
        if let Terminator::ReturnCallIndirect { ty, .. } = &b.term {
            let ft = sig_of(&m.types, *ty);
            if !isigs.contains(ft) {
                isigs.push(ft.clone());
            }
        }
    }
    isigs
}

/// `out[i]` ⇔ function `i` can transitively reach a function satisfying `seed`: through a direct
/// call, or through a `call.dyn` whose signature matches a bad function (`IndirectCallType`
/// prevents any cross-signature dispatch on both wasm and the bytecode interpreter, `INVARIANTS.md`
/// #9).
fn reaches(m: &Module, seed: impl Fn(&Func) -> bool) -> Vec<bool> {
    let n = m.funcs.len();
    let mut bad: Vec<bool> = m.funcs.iter().map(seed).collect();
    let sigs: Vec<FuncType> = m
        .funcs
        .iter()
        .map(|f| FuncType {
            params: f.params.clone(),
            results: f.results.clone(),
        })
        .collect();
    let indirect_sigs: Vec<Vec<FuncType>> =
        m.funcs.iter().map(|f| func_indirect_sigs(m, f)).collect();
    let callees: Vec<Vec<u32>> = m.funcs.iter().map(func_callees).collect();
    let mut bad_sigs: std::collections::HashSet<&FuncType> = std::collections::HashSet::new();
    for i in 0..n {
        if bad[i] {
            bad_sigs.insert(&sigs[i]);
        }
    }
    // Monotone (only sets), so it converges in ≤ n passes.
    loop {
        let mut changed = false;
        for i in 0..n {
            if bad[i] {
                continue;
            }
            let reaches_bad = indirect_sigs[i].iter().any(|ft| bad_sigs.contains(ft))
                || callees[i]
                    .iter()
                    .any(|&c| (c as usize) < n && bad[c as usize]);
            if reaches_bad {
                bad[i] = true;
                bad_sigs.insert(&sigs[i]);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    bad
}

/// Whether `f` is safe to run as a cross-tier interpreter leaf (see [`Analysis::interp_leaf`]).
fn interp_leaf(f: &Func) -> bool {
    if !marshallable_sig(f) || f.uses_concurrency() {
        return false;
    }
    f.blocks.iter().all(|b| {
        !matches!(
            b.term,
            Terminator::ReturnCall { .. } | Terminator::ReturnCallIndirect { .. }
        )
    }) && f.iter_insts().all(|i| {
        !matches!(
            i,
            // memory ops (a leaf's fresh window would diverge from the shared one),
            Inst::Load { .. }
                | Inst::Store { .. }
                | Inst::MemCopy { .. }
                | Inst::MemFill { .. }
                | Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCmpxchg { .. }
                // calls (a true leaf only — transitive tiers are a later refinement),
                | Inst::Call { .. }
                | Inst::CallIndirect { .. }
                // host/capability ops (no powerbox in the cross-tier callback),
                | Inst::CapCall { .. }
                | Inst::CallImport { .. }
                | Inst::ImportAttach { .. }
        )
    })
}

/// Classify every function of a **verified** `m` for tiering rooted at func 0 (see [`Analysis`]).
/// Whether every param/result of `f` fits the cross-tier scratch — the ABI
/// [`emit_slot_store`]/[`emit_slot_load`] encode and every `env.call_interp` servicer decodes:
/// `i32` (widened), `i64`, `f32` (low 4 bytes), `f64` in one 8-byte slot each, and `v128` across
/// **two** consecutive slots (#749 — slot offsets are the running [`slot_off`] of the signature,
/// not `i*8`). Only `ref`/`cap` values stay unmarshallable (interpreter-tier only).
fn marshallable_sig(f: &Func) -> bool {
    f.params.iter().chain(&f.results).all(|t| {
        matches!(
            t,
            ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64 | ValType::V128
        )
    })
}

/// Scratch slots one cross-tier value occupies: `v128` spans two 8-byte slots (#749), all else one.
fn slots_of(ty: ValType) -> u64 {
    match ty {
        ValType::V128 => 2,
        _ => 1,
    }
}

/// Total scratch slots a signature side occupies — the arity the [`XCALL_MAX_SLOTS`] guards bound.
fn slot_count(types: &[ValType]) -> u64 {
    types.iter().map(|t| slots_of(*t)).sum()
}

/// Byte offset of value `i` in the cross-tier scratch: the slots of everything before it. Params
/// and results each start at offset 0 (results overlay the arg slots, as ever); both the emitter
/// and every `env.call_interp` servicer compute this same running layout from the signature.
fn slot_off(types: &[ValType], i: usize) -> u64 {
    types[..i].iter().map(|t| slots_of(*t) * 8).sum()
}

pub fn analyze(m: &Module) -> Analysis {
    analyze_from(m, 0)
}

/// Like [`analyze`] but reachability and `mixed_ok` are rooted at `entry` — the function the host
/// will call (the JIT entry). The cross-engine bench runs an arbitrary kernel function, not
/// necessarily func 0.
pub fn analyze_from(m: &Module, entry: u32) -> Analysis {
    let n = m.funcs.len();
    let mut in_subset: Vec<bool> = m.funcs.iter().map(|f| func_in_subset(m, f)).collect();
    // #1004: the bulk-memory span check carries the guard low bound ([`emit_span_check`]), so bulk-mem
    // functions stay in-subset and emit — the #964 exclusion is retired. (#1094: the guard is
    // unconditional now, so every module's span check carries it.)
    // The size valve then keeps a rare over-limit body (the SQLite VDBE dispatcher) off the wasm
    // tier so the whole-module emit clears the engine's per-function limit.
    cap_oversized(m, &mut in_subset);
    let interp_leaf: Vec<bool> = m
        .funcs
        .iter()
        .enumerate()
        .map(|(i, f)| !in_subset[i] && interp_leaf(f))
        .collect();

    // Reachability from `entry` through call edges.
    let mut reachable = vec![false; n];
    if (entry as usize) < n {
        let mut stack = vec![entry];
        reachable[entry as usize] = true;
        while let Some(fi) = stack.pop() {
            for c in func_callees(&m.funcs[fi as usize]) {
                if (c as usize) < n && !reachable[c as usize] {
                    reachable[c as usize] = true;
                    stack.push(c);
                }
            }
        }
    }

    // `call.dyn` dispatches through the identity funcref table and can reach **any** function —
    // an edge the direct-call walk above can't follow. If a reachable function makes an indirect
    // call, conservatively treat every function as reachable and require them **all** in-subset: the
    // emitted funcref table populates one slot per function, so an index the interpreter would run
    // must resolve to an emitted target rather than a null slot (which would trap). This is the
    // first-increment restriction (all indirect targets in-subset); cross-tier indirect is a later
    // refinement.
    let has_indirect = (0..n).any(|i| reachable[i] && func_uses_indirect(&m.funcs[i]));
    if has_indirect {
        reachable.iter_mut().for_each(|r| *r = true);
    }

    let mixed_ok = (entry as usize) < n
        && in_subset[entry as usize]
        && if has_indirect {
            (0..n).all(|i| in_subset[i])
        } else {
            (0..n).all(|i| !reachable[i] || in_subset[i] || interp_leaf[i])
        };

    Analysis {
        in_subset,
        interp_leaf,
        reachable,
        mixed_ok,
    }
}

// ---- the emitter ---------------------------------------------------------------------------------

/// Compile every function of a **verified** `m` into one wasm module (whole-module, all in-subset),
/// importing a **non-shared** `env.memory` — the differential/link helper. Pass `shared_memory` to
/// [`compile_module_with`] for the browser threads-build link target (shared `env.memory`); the
/// emitted code is otherwise byte-identical (only the memory-import limits differ), so the
/// `tests/differential.rs` run under `wasmi` — which has no shared memory — covers both.
pub fn compile_module(m: &Module) -> Result<Vec<u8>, Error> {
    compile_module_with(m, false)
}

/// Two imported functions precede every emitted function, so a defined function's wasm index is
/// `IMPORTED_FUNCS + its position among the emitted functions`.
const IMPORTED_FUNCS: u32 = 2;
/// `env.call_interp` scratch: the cross-tier call marshals its arg/result slots starting at
/// this byte offset in the `env` cell (past the `i64` fuel counter at 0). The host must allocate the
/// `env` cell at least [`ENV_CELL_BYTES`] large.
const ENV_SCRATCH_OFF: u64 = 16;
/// Max 8-byte slots the cross-tier scratch holds (a `v128` occupies two, #749; a call whose
/// params-or-results need more slots than this is refused — 64 is absurdly generous for a
/// function signature). Public so the host's shimmable-arity gate stays tied to the **call** scratch
/// capacity, not the whole (now larger, #1120 Slice 3) env cell.
pub const XCALL_MAX_SLOTS: usize = 64;
/// #1120 Slice 3 — inter-group split edges (`return_call` between block-group functions) marshal a
/// target block's live-in values through their **own** scratch region, laid out right after the 64-slot
/// cross-tier call scratch. It is separate so a group body can make a cross-tier call (which uses the
/// call scratch) and then take a group edge without the two clobbering, and so intra-function boundary
/// liveness is decoupled from cross-tier call arity. Sized to the max block-boundary liveness we outline:
/// QuickJS's `JS_CallInternal` peaks at ~227 live slots across a block edge, so 256 covers it with headroom.
const GROUP_SCRATCH_SLOTS: usize = 256;
/// Byte offset of the group-edge scratch in the `env` cell (past fuel + the call scratch).
const GROUP_SCRATCH_OFF: u64 = ENV_SCRATCH_OFF + (XCALL_MAX_SLOTS as u64) * 8;
/// #1627 — the **spill stack** cursor, past the group scratch: an `i32` linear-memory address the
/// emitted code bumps by each push and restores after the call ([`emit_spill_push`]). Read and
/// written only by modules compiled for a host that spills ([`BounceHost::spill`], the B2 tier-up
/// entries); the host points it at the base of a region outside the guest window before the
/// outermost entry into emitted code, and at a bounce hands `[base, cursor)` to `CoopRun::bounce`
/// as the emitted frames' live words.
pub const ENV_SPILL_SP_OFF: usize = GROUP_SCRATCH_OFF as usize + GROUP_SCRATCH_SLOTS * 8;
/// #1627 — the spill region's end (`i32`, exclusive). A push that would cross it traps
/// [`TRAP_SPILL_OVERFLOW`] instead of writing.
pub const ENV_SPILL_END_OFF: usize = ENV_SPILL_SP_OFF + 4;
/// #2126 — the **faulting address** of a `MemoryFault` raised by emitted code (`i64`, 8-aligned): the
/// function's fault block stores it here just before `env.trap(TRAP_MEMORY_FAULT)`
/// ([`emit_fault_block_close`]), so a host can report a segfault's address the way the interpreter
/// oracle does (`last_capture_fault_addr`). `-1` when the oracle records none for that fault (a
/// misaligned atomic). Read only after such a trap.
pub const ENV_FAULT_OFF: usize = ENV_SPILL_END_OFF + 4;
/// #1773 — the active vCPU's `vcpu.tls` word (`i64`, 8-aligned): synced from/to the runtime on
/// entry, around every `env.call_interp` bounce (and post-park resume), and on return/trap.
pub const ENV_TLS_OFF: usize = ENV_FAULT_OFF + 8;
/// #3547 — cooperative freeze unwind state (`i32`): `0` = running, `1` = unwinding frames into the
/// linear-memory freeze buffer, `2` = freeze buffer overflowed.
pub const ENV_FREEZE_STATE_OFF: usize = ENV_TLS_OFF + 8;
/// #3547 — current write cursor (`i32` linear-memory byte address) inside the host's freeze buffer.
pub const ENV_FREEZE_CUR_OFF: usize = ENV_FREEZE_STATE_OFF + 4;
/// #3547 — exclusive end (`i32` linear-memory byte address) of the host's freeze buffer.
pub const ENV_FREEZE_END_OFF: usize = ENV_FREEZE_CUR_OFF + 4;
/// Bytes the host must allocate for the `env` cell (8-byte aligned): the `i64` fuel counter + the
/// cross-tier call scratch + the group-edge scratch + the spill cursor pair + the fault address +
/// the vCPU TLS word + the `#3547` cooperative freeze state/cursor trio.
pub const ENV_CELL_BYTES: usize = ENV_FREEZE_END_OFF + 8;

/// Compile every function of a **verified** `m` into one wasm module (whole-module, all-integer).
/// Exports `f{i}` per Temen function; imports `env.memory` (shared iff `shared_memory`), `env.trap`,
/// and `env.call_interp`. Returns [`Error::Unsupported`] if *any* function is outside the v1 subset
/// — for a partly-emittable guest use the [`compile_jit`] front door.
pub fn compile_module_with(m: &Module, shared_memory: bool) -> Result<Vec<u8>, Error> {
    compile_module_with_opts(m, shared_memory, false)
}

/// Like [`compile_module_with`], with `#3547` cooperative freeze safepoint & multi-frame unwind
/// stubs enabled (`freezable = true`).
pub fn compile_module_freezable(m: &Module, shared_memory: bool) -> Result<Vec<u8>, Error> {
    compile_module_with_opts(m, shared_memory, true)
}

fn compile_module_with_opts(
    m: &Module,
    shared_memory: bool,
    freezable: bool,
) -> Result<Vec<u8>, Error> {
    let a = analyze(m);
    if !a.in_subset.iter().all(|&s| s) {
        return Err(Error::Unsupported(
            "a function is outside the integer subset",
        ));
    }
    // #1038: a module big enough to OOM the engine mid-emit declines instead — every caller of a
    // whole-module emit treats the error as "run interpreted", fail-closed.
    let est_total: usize = m.funcs.iter().map(est_emitted_size).sum();
    if est_total > MAX_EST_EMITTED_MODULE_BYTES {
        return Err(Error::Unsupported(
            "estimated emitted module exceeds the engine memory budget",
        ));
    }
    let n = m.funcs.len();
    let emitted: Vec<usize> = (0..n).collect();
    let wasm_of: Vec<Option<u32>> = (0..n).map(|i| Some(IMPORTED_FUNCS + i as u32)).collect();
    emit_module_inner(
        m,
        shared_memory,
        &emitted,
        &wasm_of,
        &a.interp_leaf,
        None,
        None,
        &[],
        &[],
        &[],
        &[],
        false,
        None,
        freezable,
    )
}

/// #1120 Slice 2c — like [`compile_module_with`] (a **local-table** whole-module emit: the module
/// declares and fills its own funcref table, so instantiation needs only `env.memory`/`env.trap`/
/// `env.call_interp` — the warm+JIT path's shape) but the one function `fidx` is emitted **split** into
/// `group_count` block-group wasm functions. The split's group functions are direct-called (not in the
/// table), so the local element segment still maps slot `fidx` → the wrapper; a `call.dyn` to `fidx`
/// lands in the wrapper, which marshals params and tail-calls the groups. If the split can't be
/// represented, the function emits whole. Correctness is the interp-vs-emitted differential (INVARIANTS #9).
pub fn compile_module_with_split(
    m: &Module,
    shared_memory: bool,
    fidx: usize,
    group_count: usize,
) -> Result<Vec<u8>, Error> {
    let a = analyze(m);
    if !a.in_subset.iter().all(|&s| s) {
        return Err(Error::Unsupported(
            "a function is outside the integer subset",
        ));
    }
    let n = m.funcs.len();
    if fidx >= n {
        return Err(Error::Unsupported("split function index out of range"));
    }
    let emitted: Vec<usize> = (0..n).collect();
    let wasm_of: Vec<Option<u32>> = (0..n).map(|i| Some(IMPORTED_FUNCS + i as u32)).collect();
    let mut split_plan: Vec<Option<Vec<usize>>> = vec![None; n];
    let nb = m.funcs[fidx].blocks.len();
    let k = group_count.clamp(1, nb.max(1));
    if nb >= 2 && k >= 2 {
        split_plan[fidx] = Some((0..nb).map(|i| i * k / nb).collect());
    }
    emit_module(
        m,
        shared_memory,
        &emitted,
        &wasm_of,
        &a.interp_leaf,
        None,
        None,
        &[],
        &split_plan,
        &[],
    )
}

/// Whole-module emit like [`compile_module_with`], but wired for **§22 Model B2**: instead of a
/// private table the module fills itself, it *imports* the domain's one shared funcref table
/// (`env.__indirect_function_table`, sized `1 << table_log2` = `Host::jit_table_log2`) and populates
/// nothing — the host writes every slot (own funcs + `install`ed units) via `table.set`, exactly as
/// the interpreter's `DomainTable` is host-populated. This is what makes an installed unit a funcref
/// another instance's `call.dyn` can reach (old→new) at native speed. The confinement mask stays
/// a compile-time constant `1<<table_log2` (invariant I2). `table_log2` must match the reservation the
/// domain was granted with (`grant_jit_with_table` / `DomainTable::new(_, table_log2)`).
pub fn compile_module_b2(
    m: &Module,
    shared_memory: bool,
    table_log2: u32,
) -> Result<Vec<u8>, Error> {
    compile_module_b2_with_ref_slots(m, shared_memory, table_log2, None)
}

/// Like [`compile_module_b2`], with an optional per-function dispatch-table slot map (`ref_slots`)
/// for §22 units that take `ref.func` of their own functions (`#2326`): `Inst::RefFunc { func }`
/// lowers to `i32.const ref_slots[func]` instead of `i32.const func` (module 0's function index).
pub fn compile_module_b2_with_ref_slots(
    m: &Module,
    shared_memory: bool,
    table_log2: u32,
    ref_slots: Option<&[u32]>,
) -> Result<Vec<u8>, Error> {
    let a = analyze(m);
    if !a.in_subset.iter().all(|&s| s) {
        return Err(Error::Unsupported(
            "a function is outside the integer subset",
        ));
    }
    // #1038: a guest-submitted unit big enough to OOM the engine mid-emit declines instead — the
    // §22 seam treats the error as "run this unit interpreted", fail-closed.
    let est_total: usize = m.funcs.iter().map(est_emitted_size).sum();
    if est_total > MAX_EST_EMITTED_MODULE_BYTES {
        return Err(Error::Unsupported(
            "estimated emitted module exceeds the engine memory budget",
        ));
    }
    let n = m.funcs.len();
    let emitted: Vec<usize> = (0..n).collect();
    let wasm_of: Vec<Option<u32>> = (0..n).map(|i| Some(IMPORTED_FUNCS + i as u32)).collect();
    emit_module_inner(
        m,
        shared_memory,
        &emitted,
        &wasm_of,
        &a.interp_leaf,
        Some(table_log2),
        None,
        &[],
        &[],
        &[],
        ref_slots.unwrap_or(&[]),
        false,
        None,
        false,
    )
}

/// #1120 Slice 2b — like [`compile_module_b2`] but the one function `fidx` is emitted **split** into
/// `group_count` block-group wasm functions (contiguous, count-balanced groups) plus an entry wrapper at
/// the function's normal index, so V8 TurboFans the (smaller) hot functions on the first Run instead of
/// waiting several Runs for the one giant function's TurboFan compile (#1120). Every other function emits
/// monolithically. The split is invisible to the interpreter oracle (it runs the original function) and to
/// the confinement lowering — each block emits the identical masked accesses — so correctness is the
/// existing interp-vs-emitted differential (INVARIANTS #9) and the mask stays constant (I2). If the split
/// can't be represented (too-wide entry-block params, empty group, <2 groups), the function emits whole.
pub fn compile_module_b2_split(
    m: &Module,
    shared_memory: bool,
    table_log2: u32,
    fidx: usize,
    group_count: usize,
) -> Result<Vec<u8>, Error> {
    let a = analyze(m);
    if !a.in_subset.iter().all(|&s| s) {
        return Err(Error::Unsupported(
            "a function is outside the integer subset",
        ));
    }
    let est_total: usize = m.funcs.iter().map(est_emitted_size).sum();
    if est_total > MAX_EST_EMITTED_MODULE_BYTES {
        return Err(Error::Unsupported(
            "estimated emitted module exceeds the engine memory budget",
        ));
    }
    let n = m.funcs.len();
    if fidx >= n {
        return Err(Error::Unsupported("split function index out of range"));
    }
    let emitted: Vec<usize> = (0..n).collect();
    let wasm_of: Vec<Option<u32>> = (0..n).map(|i| Some(IMPORTED_FUNCS + i as u32)).collect();
    // Contiguous, count-balanced groups for `fidx` (block i → group `i*k/nb`); no split elsewhere.
    let mut split_plan: Vec<Option<Vec<usize>>> = vec![None; n];
    let nb = m.funcs[fidx].blocks.len();
    let k = group_count.clamp(1, nb.max(1));
    if nb >= 2 && k >= 2 {
        split_plan[fidx] = Some((0..nb).map(|i| i * k / nb).collect());
    }
    emit_module(
        m,
        shared_memory,
        &emitted,
        &wasm_of,
        &a.interp_leaf,
        Some(table_log2),
        None,
        &[],
        &split_plan,
        &[],
    )
}

/// **#1110 emit-split prototype.** Emit ONE partition of a whole-program split: this module emits the
/// functions where `in_module[i]`, and shares the reserved funcref table `env.__indirect_function_table`
/// (sized `1 << table_log2`) with its sibling partition(s). A `Call`/`ReturnCall` to a function emitted
/// by a *sibling* (in-subset but not in this partition) lowers to a `call_indirect` through that table
/// at the callee's index; a function neither in this partition nor in-subset stays a cross-tier interp
/// leaf (`env.call_interp`), exactly as in the single-module emit.
///
/// The host links the partitions by instantiating each against one shared memory + the one shared table
/// and writing every slot `i` with the emitting instance's `f{i}` funcref (`table.set(i, inst.exports['f'+i])`)
/// — the same host-populates-every-slot contract as Model B2 ([`compile_module_b2`]). Callers pass the
/// **same** `m` and `table_log2` to every partition and complementary `in_module` masks; a slot's owner
/// is whichever partition has `in_module[i]`. The mask stays the compile-time constant `1<<table_log2`
/// (invariant I2), so confinement is identical to the single-module tier.
///
/// This is a measurement vehicle for whether a smaller emitted module lets V8 tier the hot path up to
/// TurboFan on the first Run (and at what cross-module-call cost); it is not yet wired into `compile_jit`.
pub fn compile_module_split(
    m: &Module,
    shared_memory: bool,
    table_log2: u32,
    in_module: &[bool],
) -> Result<Vec<u8>, Error> {
    let a = analyze(m);
    if !a.in_subset.iter().all(|&s| s) {
        return Err(Error::Unsupported(
            "a function is outside the integer subset",
        ));
    }
    let n = m.funcs.len();
    if in_module.len() != n {
        return Err(Error::Unsupported("split partition mask length mismatch"));
    }
    // #1038 budget guard on THIS partition's estimated emitted size — the split's whole point is smaller
    // modules, but decline (don't OOM) if a pathological partition still exceeds the engine budget.
    let est: usize = (0..n)
        .filter(|&i| in_module[i])
        .map(|i| est_emitted_size(&m.funcs[i]))
        .sum();
    if est > MAX_EST_EMITTED_MODULE_BYTES {
        return Err(Error::Unsupported(
            "estimated emitted partition exceeds the engine memory budget",
        ));
    }
    let emitted: Vec<usize> = (0..n).filter(|&i| in_module[i]).collect();
    // Each emitted func's wasm index = IMPORTED_FUNCS + its position among *this* partition's emitted
    // set (not its Temen index — the partition is a subset), matching the export/name-section layout.
    let mut wasm_of: Vec<Option<u32>> = vec![None; n];
    for (bi, &fi) in emitted.iter().enumerate() {
        wasm_of[fi] = Some(IMPORTED_FUNCS + bi as u32);
    }
    // A sibling-emitted callee (in-subset, not in this partition) is reached cross-module; an interp
    // leaf (`!in_subset`) is not cross_module and keeps its `env.call_interp` lowering.
    let cross_module: Vec<bool> = (0..n).map(|i| !in_module[i] && a.in_subset[i]).collect();
    emit_module(
        m,
        shared_memory,
        &emitted,
        &wasm_of,
        &a.interp_leaf,
        Some(table_log2),
        None,
        &cross_module,
        &[],
        &[],
    )
}

/// **Cap-call outlining** — hoist every inline `call.cap` into a synthetic single-block wrapper
/// function, rewriting the call site to a plain [`Inst::Call`]. Semantics-preserving (the wrapper
/// does the *identical* `call.cap`), but it moves the host-boundary op out of otherwise-emittable
/// functions: the wrapper has an all-integer signature (a capability handle is `i32`, its op args/
/// results are `i64`), so it is a **cross-tier callable** leaf, while the function that used to hold
/// the `call.cap` becomes pure compute + a `Call` and can now emit. This is the compiler doing, on the
/// IR, what a guest author would do by hand (moving `__vm_host_call` into a `noinline` shim) — so an
/// **unmodified** reactor whose hot `tick` interleaves compute with a once-per-frame `present`/`poll`
/// cap call runs its hot path on emitted wasm, bouncing to the interpreter only at the (rare) cap site.
///
/// Existing [`FuncIdx`](temen_ir::FuncIdx)es are unchanged — wrappers are **appended** — so exports,
/// call sites, the function table, and debug locs (all keyed by the original indices) stay valid. The
/// rewrite is **1:1** at each call site: a `Call` to a wrapper appends exactly the wrapper's results,
/// which equal the `call.cap`'s `sig.results`, so block-local value numbering is preserved (no
/// renumbering — the same property the linker-only [`temen_ir::resolve_imports_with`] relies on).
///
/// Named manifest imports are **not** rewritten here (or anywhere — the runtime binds each import
/// to a slot at instantiation; see `CallImport` below). The transformed module must be the one
/// **both** tiers use: the emitter reads it, and the host's `call_interp` runs the wrapper on the
/// interpreter — the wrapper only exists in the outlined module.
///
/// It outlines the host-boundary ops the same way: [`Inst::CapCall`], [`Inst::CallImport`] (an
/// executable manifest import, IMPORTS.md phase 3 — the wrapper carries the `call.import` to the
/// import-capable interpreter tier, so an import-bearing guest emits without resolution or rewrite),
/// and [`Inst::CallSym`]. The §7 runtime by-name capability lookup (`self.resolve`) rides through
/// the `CapCall` arm now (it is a `call.cap CAP_SELF op 2`): that matters for a `_start` that resolves
/// names at startup — otherwise pure compute + stores, so hoisting its handful of `self.resolve`s
/// into cross-tier wrappers makes func 0 itself emittable — the last thing keeping a QuickJS-scale
/// guest (whose hot interpreter loop is all in-subset) off the wasm tier.
///
/// #2443: it outlines the scheduler ops too ([`scheduler_op`]). A function that spawns, joins or
/// waits keeps its loop emitted where the host's bounce can wait for the op
/// ([`BounceHost::parks`]); elsewhere the wrapper is a seed of [`bounce_serviceable`], so the
/// function's eligibility is what it was.
pub fn outline_cap_calls(m: &mut Module) {
    let base = m.funcs.len() as u32;
    let mut wrappers: Vec<Func> = Vec::new();
    // #922: snapshot the type & import sections so call sigs resolve while `m.funcs` is borrowed mut.
    let imports = m.imports.clone();
    let types = m.types.clone();
    for f in &mut m.funcs {
        for idx in 0..f.insts.len() {
            match f.insts[idx] {
                Inst::CapCall { sig, idx: cidx } => {
                    let c = *f.cap_call(cidx);
                    let g = base + wrappers.len() as u32;
                    let ft = sig_of(&types, sig); // #922: resolve interned call type index
                                                  // Wrapper signature: (handle: i32, ...sig.params) -> sig.results.
                    let mut params = Vec::with_capacity(1 + ft.params.len());
                    params.push(ValType::I32);
                    params.extend(ft.params.iter().copied());
                    let nparams = params.len() as u32;
                    // Body: `call.cap` on the wrapper's own params (handle = val 0, args = vals 1..),
                    // then return its results (appended right after the params).
                    let wrapper_args: Vec<u32> = (1..nparams).collect();
                    let ret: Vec<u32> = (nparams..nparams + ft.results.len() as u32).collect();
                    let mut w = Func::new(params.clone(), ft.results.clone());
                    let cap_inst = w.cap_call_inst(c.type_id, c.op, sig, 0, &wrapper_args);
                    let term = w.ret(&ret);
                    w.push_block(0, &params, &[cap_inst], term);
                    wrappers.push(w);
                    // Rewrite the call site to invoke the wrapper: prepend the handle to the op args.
                    let mut call_args = Vec::with_capacity(1 + c.args.len());
                    call_args.push(c.handle);
                    call_args.extend_from_slice(f.vals(c.args));
                    f.insts[idx] = f.call(g, &call_args);
                }
                Inst::CallImport { import, op, args } => {
                    let g = base + wrappers.len() as u32;
                    let ft = temen_ir::import_op_sig_idx(&imports, &types, import, op)
                        .map(|(_, ft)| ft)
                        .unwrap_or_else(|| sig_of(&types, u32::MAX));
                    // Wrapper shape (v8): (...sig.params) -> sig.results — no handle operand;
                    // the import index is an immediate, so it stays baked into the wrapper body.
                    let params = ft.params.clone();
                    let nparams = params.len() as u32;
                    let wrapper_args: Vec<u32> = (0..nparams).collect();
                    let ret: Vec<u32> = (nparams..nparams + ft.results.len() as u32).collect();
                    let mut w = Func::new(params.clone(), ft.results.clone());
                    let imp_inst = w.call_import(import, op, &wrapper_args);
                    let term = w.ret(&ret);
                    w.push_block(0, &params, &[imp_inst], term);
                    wrappers.push(w);
                    // `CallImport` is overwritten in place, so `args` keeps its unique owner.
                    f.insts[idx] = Inst::Call { func: g, args };
                }
                Inst::CallSym {
                    import,
                    handle,
                    args,
                } => {
                    let g = base + wrappers.len() as u32;
                    let ft = temen_ir::import_op_sig_idx(&imports, &types, import, 0)
                        .map(|(_, ft)| ft)
                        .unwrap_or_else(|| sig_of(&types, u32::MAX));
                    // §7/§22 symbolic call: same shape as the old handle-carrying form —
                    // (handle: i32, ...sig.params) -> sig.results; the dispatch ignores the
                    // handle, but it is a live call-site register to thread through.
                    let mut params = Vec::with_capacity(1 + ft.params.len());
                    params.push(ValType::I32);
                    params.extend(ft.params.iter().copied());
                    let nparams = params.len() as u32;
                    let wrapper_args: Vec<u32> = (1..nparams).collect();
                    let ret: Vec<u32> = (nparams..nparams + ft.results.len() as u32).collect();
                    let mut w = Func::new(params.clone(), ft.results.clone());
                    let sym_inst = w.call_sym(import, 0, &wrapper_args);
                    let term = w.ret(&ret);
                    w.push_block(0, &params, &[sym_inst], term);
                    wrappers.push(w);
                    let mut call_args = Vec::with_capacity(1 + args.len());
                    call_args.push(handle);
                    call_args.extend_from_slice(f.vals(args));
                    f.insts[idx] = f.call(g, &call_args);
                }
                inst => {
                    if let Some((operands, op, FuncType { params, results })) = scheduler_op(&inst)
                    {
                        // #2443: the op over the wrapper's own params, its results returned.
                        let g = base + wrappers.len() as u32;
                        let nparams = params.len() as u32;
                        let ret: Vec<u32> = (nparams..nparams + results.len() as u32).collect();
                        let mut w = Func::new(params.clone(), results);
                        let term = w.ret(&ret);
                        w.push_block(0, &params, &[op], term);
                        wrappers.push(w);
                        f.insts[idx] = f.call(g, &operands);
                    }
                }
            }
        }
    }
    m.funcs.extend(wrappers);
}

/// #2443 / #1651 — a scheduler or fiber-host op [`outline_cap_calls`] hoists: `thread.spawn`,
/// `thread.join`, `memory.wait`, `memory.notify`, `cont.new`, `cont.resume`, or
/// `cont.resume.block`. Returns its operands, the same op over a wrapper's parameters, and the
/// wrapper's signature; `None` for any other op.
fn scheduler_op(inst: &Inst) -> Option<(Vec<u32>, Inst, FuncType)> {
    use ValType::{I32, I64};
    let sig = |params: Vec<ValType>, results: Vec<ValType>| FuncType { params, results };
    Some(match *inst {
        Inst::ThreadSpawn { func, arg0, arg1 } => (
            vec![arg0, arg1],
            Inst::ThreadSpawn {
                func,
                arg0: 0,
                arg1: 1,
            },
            sig(vec![I64, I64], vec![I32]),
        ),
        // `(status, value)` (#2667).
        Inst::ThreadJoin { handle } => (
            vec![handle],
            Inst::ThreadJoin { handle: 0 },
            sig(vec![I32], vec![I64, I64]),
        ),
        Inst::MemoryWait {
            ty,
            addr,
            expected,
            timeout,
        } => (
            vec![addr, expected, timeout],
            Inst::MemoryWait {
                ty,
                addr: 0,
                expected: 1,
                timeout: 2,
            },
            sig(vec![I64, ty.val(), I64], vec![I32]),
        ),
        Inst::MemoryNotify { addr, count } => (
            vec![addr, count],
            Inst::MemoryNotify { addr: 0, count: 1 },
            sig(vec![I64, I32], vec![I32]),
        ),
        // #1651: fiber creation & resumption stay outlined so fiber schedulers/hosts emit.
        Inst::ContNew { func, arg0 } => (
            vec![func, arg0],
            Inst::ContNew { func: 0, arg0: 1 },
            sig(vec![I32, I64], vec![I64]),
        ),
        Inst::ContResume { k, arg, block } => (
            vec![k, arg],
            Inst::ContResume {
                k: 0,
                arg: 1,
                block,
            },
            sig(vec![I64, I64], vec![I32, I64]),
        ),
        _ => return None,
    })
}

/// V8 rejects any single wasm function body larger than `kV8MaxWasmFunctionSize` (7,654,321 bytes) at
/// compile time, and one over-large body makes the **whole** module unloadable. A function whose
/// emitted body exceeds this cap is therefore pulled out of the emitted set and run as a cross-tier
/// interpreter leaf instead — it executes on the bytecode engine over the shared window (reached via
/// `env.call_interp`) while the rest of the module still JITs. The threshold sits below the hard limit
/// with margin: the measured length is the function payload alone, and re-routing a caller's direct
/// call to a now-excluded callee grows the *caller* by a few bytes, so we leave headroom rather than
/// emit right up to the wall. Discovered via nifler, whose linked-in (but never-run) Nim VM
/// `rawExecute` lowers to an ~8.5 MB body (#1011).
const MAX_EMITTED_FUNC_BYTES: usize = 7_000_000;

/// Decode a ULEB128 at `p[i..]`, returning `(value, next_index)`. The bytes come from our own
/// [`emit_module`] output, so the encoding is assumed well-formed (no overlong / truncation check).
fn read_uleb(p: &[u8], mut i: usize) -> (u64, usize) {
    let (mut val, mut shift) = (0u64, 0u32);
    loop {
        let b = p[i];
        i += 1;
        val |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return (val, i);
        }
        shift += 7;
    }
}

/// Byte length of each function body in the code section (id 10) of an assembled wasm module, in emit
/// order — the [`emit_module`] order (`emitted` first, then trampolines / trap stub). Used to find a
/// body that exceeds [`MAX_EMITTED_FUNC_BYTES`]. Input is our own well-formed output, so the section
/// walk is unchecked. Returns empty if there is no code section (a module with no emitted functions).
fn code_section_body_sizes(wasm: &[u8]) -> Vec<usize> {
    let mut i = 8; // skip the 8-byte "\0asm" + version preamble
    while i < wasm.len() {
        let id = wasm[i];
        i += 1;
        let (size, after_len) = read_uleb(wasm, i);
        i = after_len;
        if id == 10 {
            let (count, mut j) = read_uleb(wasm, i);
            let mut sizes = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let (blen, after) = read_uleb(wasm, j);
                sizes.push(blen as usize);
                j = after + blen as usize;
            }
            return sizes;
        }
        i += size as usize;
    }
    Vec::new()
}

/// Compile a **whole-module reactor** guest with **widened cross-tier calls** (Doom-perf): emit every
/// reachable in-subset function to wasm and route a **direct** `Call` to any reachable, non-emitted,
/// **integer-signature** function through `env.call_interp` — not just the strict memory-free/call-free
/// `interp_leaf`s the throwaway-window path allows. A cross-tier callee here may touch memory,
/// call other functions, and use capabilities, so the host's `call_interp` callback **must run it over
/// the SAME (shared) window + host** as the emitted code (a fresh window would lose its memory
/// effects) — the contract this mode adds over the leaf-only modes, which run leaves over a throwaway
/// window. This is what lets Doom's hot render path emit while its cold range-check / I/O helpers
/// (which make capability calls) stay on the interpreter.
///
/// A `call.dyn` may dispatch to a cross-tier target: an address-taken (`RefFunc`) function that
/// isn't emitted gets an identity-table slot holding a **trampoline** (a wasm function with the call
/// site's env-prepended signature that bounces to `env.call_interp`), so the indirect call reaches the
/// interpreter over the shared window just like a direct cross-tier call.
///
/// Returns the wasm plus a per-function **emitted** bitmap (`emitted[i]` ⇒ `f{i}` runs on wasm; the
/// rest are cross-tier). [`Error::Unsupported`] if the entry isn't in-subset, a reachable function has
/// a non-[`marshallable_sig`] signature (a `ref`/`cap` param/result can't be marshalled cross-tier —
/// `v128` marshals two-slot since #749), or an address-taken indirect target is itself
/// non-marshallable (can't be trampolined).
///
/// A function whose emitted body would exceed the V8 per-function byte cap ([`MAX_EMITTED_FUNC_BYTES`])
/// is pulled out of the emitted set and run as a cross-tier leaf too (#1011) — so a guest that links a
/// giant-but-cold function (nifler's ~8.5 MB Nim VM `rawExecute`) still JITs the rest of the module
/// instead of shipping a body V8 refuses to load. We can't know a body's size without emitting it, so
/// this emits, measures, excludes any over-large marshallable body, and re-emits until every emitted
/// body fits; the common case finds none and emits once. An over-large body that *can't* be crossed
/// (non-marshallable) forces [`Error::Unsupported`], dropping the guest to the fully-interpreted
/// artifact rather than an unloadable module.
pub fn compile_module_reactor(
    m: &Module,
    entry: u32,
    shared_memory: bool,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    compile_module_reactor_capped(m, entry, shared_memory, MAX_EMITTED_FUNC_BYTES)
}

/// [`compile_module_reactor`] with an explicit emitted-body byte cap. The public wrapper passes V8's
/// [`MAX_EMITTED_FUNC_BYTES`]; the parameter exists so the exclusion loop can be differential-tested
/// with a small cap (and a small module) instead of a genuine multi-megabyte function. `usize::MAX`
/// disables the size exclusion (an engine with no per-function cap).
#[doc(hidden)]
pub fn compile_module_reactor_capped(
    m: &Module,
    entry: u32,
    shared_memory: bool,
    cap: usize,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    compile_module_reactor_budgeted(m, entry, shared_memory, cap, MAX_EST_EMITTED_MODULE_BYTES)
}

/// [`compile_module_reactor_capped`] with an explicit **module-total** emit budget (#1038 — see
/// [`MAX_EST_EMITTED_MODULE_BYTES`], which the public entries pass). The parameter exists so the
/// budget decline can be tested with a small module instead of a genuine 104 MiB one.
#[doc(hidden)]
pub fn compile_module_reactor_budgeted(
    m: &Module,
    entry: u32,
    shared_memory: bool,
    cap: usize,
    module_budget: usize,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    compile_module_reactor_inner(m, entry, shared_memory, cap, module_budget, None)
}

/// #1201 — [`compile_module_reactor`] in **paged** mode (#750): the wasm-driven, entry-rooted emit whose
/// every access also consults the host-maintained page-state table, so a guest that `unmap`s/`protect`s
/// its own pages runs on the single-shot tier instead of declining to the interpreter. The driver
/// contract is [`compile_module_tierup_paged`]'s (refresh the table from the live map after each
/// bounce, `"mapped"` = its coverage); the page-op cap calls themselves ride the outlined cross-tier
/// wrappers (`outline_cap_calls`), interp-serviced. `SharedRegion` aliasing (iface 4) stays gated —
/// the caller ([`compile_jit_page_checked`]) checks it, as the paged tier-up entry does.
pub fn compile_module_reactor_paged(
    m: &Module,
    entry: u32,
    shared_memory: bool,
    page_log2: u8,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    // (`compile_module_reactor_inner` carries the #1546 `gc.roots` veto.)
    compile_module_reactor_inner(
        m,
        entry,
        shared_memory,
        MAX_EMITTED_FUNC_BYTES,
        MAX_EST_EMITTED_MODULE_BYTES,
        Some(page_log2),
    )
}

fn compile_module_reactor_inner(
    m: &Module,
    entry: u32,
    shared_memory: bool,
    cap: usize,
    module_budget: usize,
    paged: Option<u8>,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    // #1546: no wasm emit of a module that can reach `gc.roots`, from any entry — a rooted emit is
    // all emitted frames, the worst case for the op's scan (see [`module_uses_gc_roots`]). The
    // shape-deriving front doors ([`compile_jit`], [`compile_jit_page_checked`]) decline to the interpreter
    // before reaching here; this refuses the direct `compile_module_reactor*` callers too, so the
    // property is the crate's rather than each front door's.
    let n = m.funcs.len();
    let a = analyze_from(m, entry);
    // `oversized[i]` — an in-subset function pulled from the emitted set because its body exceeds the
    // V8 cap (#1011). Monotone: it only grows across re-emits, so the loop runs at most once per
    // over-large function and terminates. Empty on the first pass ⇒ byte-identical emit for every guest
    // that has no over-large body.
    let mut oversized = vec![false; n];
    loop {
        // Cross-tier: reachable, not emitted (not in-subset, or pulled for size), and marshallable
        // (fits the scratch slots). Runs on the interpreter over the shared window — so, unlike
        // `interp_leaf`, memory/calls/caps are fine.
        let cross: Vec<bool> = (0..n)
            .map(|i| {
                a.reachable[i] && (!a.in_subset[i] || oversized[i]) && marshallable_sig(&m.funcs[i])
            })
            .collect();
        let ok = (entry as usize) < n
            && a.in_subset[entry as usize]
            && !oversized[entry as usize] // a wasm-driven entry must itself be emitted
            // Every reachable function must be emittable or cross-tier-callable. When the guest makes an
            // indirect call, `analyze` marks **all** functions reachable, so this also guarantees every
            // possible indirect target (including a data-segment function pointer, which no `RefFunc` scan
            // sees) is either emitted or `cross` — hence gets an identity-table slot: the emitted wasm
            // function, or a trampoline that bounces to the interpreter (see `emit_module`).
            && (0..n).all(|i| !a.reachable[i] || (a.in_subset[i] && !oversized[i]) || cross[i]);
        if !ok {
            return Err(Error::Unsupported("guest not cross-tier reactor runnable"));
        }
        let mut wasm_of: Vec<Option<u32>> = vec![None; n];
        let mut emitted: Vec<usize> = Vec::new();
        let mut emitted_bitmap = vec![false; n];
        for i in 0..n {
            if a.reachable[i] && a.in_subset[i] && !oversized[i] {
                wasm_of[i] = Some(IMPORTED_FUNCS + emitted.len() as u32);
                emitted.push(i);
                emitted_bitmap[i] = true;
            }
        }
        // #1038: decline BEFORE emitting — an over-budget emit exhausts the wasm-compiled
        // engine's linear memory inside `emit_module`, aborting the instance instead of failing
        // closed. The open chain then falls through to the tier-up driver, whose emit set degrades
        // to fit (see `compile_module_tierup_inner`).
        let est_total: usize = emitted.iter().map(|&i| est_emitted_size(&m.funcs[i])).sum();
        if est_total > module_budget {
            return Err(Error::Unsupported(
                "estimated emitted module exceeds the engine memory budget",
            ));
        }
        let wasm = emit_module(
            m,
            shared_memory,
            &emitted,
            &wasm_of,
            &cross,
            None,
            paged,
            &[],
            &[],
            &[],
        )?;
        // Measure the emitted bodies and pull any over-large *marshallable* one out for a re-emit as a
        // cross-tier leaf. An over-large body that can't be crossed (non-marshallable sig) has nowhere
        // to go — fail closed so `compile_jit` drops to the interpreter rather than ship a module V8
        // rejects. `code_section_body_sizes` returns bodies in emit order, so `sizes[bi]` is `emitted[bi]`.
        let sizes = code_section_body_sizes(&wasm);
        let mut progressed = false;
        for (bi, &fi) in emitted.iter().enumerate() {
            if sizes[bi] > cap {
                if marshallable_sig(&m.funcs[fi]) {
                    oversized[fi] = true;
                    progressed = true;
                } else {
                    return Err(Error::Unsupported(
                        "emitted function exceeds the V8 body cap",
                    ));
                }
            }
        }
        if !progressed {
            return Ok((wasm, emitted_bitmap));
        }
    }
}

/// Like [`compile_module_reactor`], but emit only the functions in `keep` (plus any whose signature
/// can't be marshalled cross-tier, and the entry) — the rest of the reachable in-subset set falls back
/// to the interpreter via `env.call_interp`, exactly like a non-in-subset function. This is the
/// **subset / profile-guided emit** the tier-up break-even measurement drives: `keep` is the set a run
/// actually touches (the profiler showed ~12% of functions), so the emitted module carries only the hot
/// code. A dropped function that is later called still runs correctly (on the interp), just not on wasm.
/// `keep[i]` out of range defaults to *kept* (so an under-sized `keep` degrades to whole-module emit).
pub fn compile_module_reactor_keep(
    m: &Module,
    entry: u32,
    keep: &[bool],
    shared_memory: bool,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    // #1546 — the one reactor entry with its own emit/cross computation rather than the shared inner,
    // so it carries the `gc.roots` veto itself (see [`module_uses_gc_roots`]).
    let n = m.funcs.len();
    let a = analyze_from(m, entry);
    // Emit a reachable in-subset function iff it is the entry, kept, or has a signature that can't be
    // marshalled to the interpreter (so it *must* stay on wasm). Everything else reachable becomes
    // cross-tier (interp over the shared window) — the same fallback path non-in-subset functions use.
    let emitted_pred: Vec<bool> = (0..n)
        .map(|i| {
            a.reachable[i]
                && a.in_subset[i]
                && (i as u32 == entry
                    || keep.get(i).copied().unwrap_or(true)
                    || !marshallable_sig(&m.funcs[i]))
        })
        .collect();
    let cross: Vec<bool> = (0..n)
        .map(|i| a.reachable[i] && !emitted_pred[i] && marshallable_sig(&m.funcs[i]))
        .collect();
    let ok = (entry as usize) < n
        && emitted_pred[entry as usize]
        && (0..n).all(|i| !a.reachable[i] || emitted_pred[i] || cross[i]);
    if !ok {
        return Err(Error::Unsupported("keep-set not cross-tier runnable"));
    }
    let mut wasm_of: Vec<Option<u32>> = vec![None; n];
    let mut emitted: Vec<usize> = Vec::new();
    let mut emitted_bitmap = vec![false; n];
    for (i, &e) in emitted_pred.iter().enumerate() {
        if e {
            wasm_of[i] = Some(IMPORTED_FUNCS + emitted.len() as u32);
            emitted.push(i);
            emitted_bitmap[i] = true;
        }
    }
    // #1038: same module-total budget as the full reactor — a `keep` set can still be over-large.
    let est_total: usize = emitted.iter().map(|&i| est_emitted_size(&m.funcs[i])).sum();
    if est_total > MAX_EST_EMITTED_MODULE_BYTES {
        return Err(Error::Unsupported(
            "estimated emitted module exceeds the engine memory budget",
        ));
    }
    let wasm = emit_module(
        m,
        shared_memory,
        &emitted,
        &wasm_of,
        &cross,
        None,
        None,
        &[],
        &[],
        &[],
    )?;
    Ok((wasm, emitted_bitmap))
}

/// Compile a **tier-up** module for the browser threads tier (`BROWSER.md` § "wasm-JIT tier",
/// per-Worker JIT). Unlike the rooted, wasm-driven [`compile_module_reactor`], eligibility is **not** rooted at one
/// entry: the guest keeps running on the resumable interpreter (which drives `thread.spawn`/`join`,
/// atomics, `memory.wait`), and a direct `Call` to any emitted function surfaces as a *tier-up* the
/// host runs on the emitted region — so a pure compute leaf reachable **only** through
/// `thread.spawn` still emits, even though its caller (a concurrency orchestrator) never JITs.
///
/// Returns the emitted wasm plus the per-function eligibility bitmap: `eligible[i]` ⇒ `f{i}` is
/// exported and safe for the host to call. A function is emitted iff it is in-subset, and every
/// direct callee is itself emitted or a cross-tier interp leaf — a monotone fixpoint (start from
/// "every in-subset function", drop any whose emitted body would carry an unroutable `Call`). A
/// function that uses `call.dyn` is emitted only when the **whole** module is in-subset (so
/// every identity-table slot resolves to an emitted target); otherwise it is dropped, keeping the
/// emitted module table-free. [`Error::Unsupported`] only if the assembler itself rejects the set
/// (it never should, by construction) — an empty eligible set is a success with no `f{i}` exports.
pub fn compile_module_tierup(
    m: &Module,
    shared_memory: bool,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    compile_module_tierup_inner(
        m,
        shared_memory,
        None,
        None,
        MAX_EST_EMITTED_MODULE_BYTES,
        None,
        false,
    )
}

/// #880 — [`compile_module_tierup`] over the **shared reserved table** (§22 Model B2).
pub fn compile_module_tierup_b2(
    m: &Module,
    shared_memory: bool,
    table_log2: u32,
    host: BounceHost,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    compile_module_tierup_inner(
        m,
        shared_memory,
        None,
        Some(table_log2),
        MAX_EST_EMITTED_MODULE_BYTES,
        Some(host),
        false,
    )
}

/// [`compile_module_tierup_b2`] with an explicit **module-total** emit budget (#1038; the public
/// entries pass [`MAX_EST_EMITTED_MODULE_BYTES`]) — exists so the degrade loop can be tested with a
/// small module instead of a genuine 104 MiB one.
#[doc(hidden)]
pub fn compile_module_tierup_b2_budgeted(
    m: &Module,
    shared_memory: bool,
    table_log2: u32,
    module_budget: usize,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    compile_module_tierup_inner(
        m,
        shared_memory,
        None,
        Some(table_log2),
        module_budget,
        Some(BounceHost::default()),
        false,
    )
}

/// #1009 / #3446 — [`compile_module_tierup_b2`] with explicit SoftMMU `page_log2`.
pub fn compile_module_tierup_b2_paged(
    m: &Module,
    shared_memory: bool,
    table_log2: u32,
    page_log2: u8,
    host: BounceHost,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    compile_module_tierup_inner(
        m,
        shared_memory,
        Some(page_log2),
        Some(table_log2),
        MAX_EST_EMITTED_MODULE_BYTES,
        Some(host),
        false,
    )
}

/// #750 / #3446 — [`compile_module_tierup`] with explicit SoftMMU `page_log2`.
pub fn compile_module_tierup_paged(
    m: &Module,
    shared_memory: bool,
    page_log2: u8,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    compile_module_tierup_inner(
        m,
        shared_memory,
        Some(page_log2),
        None,
        MAX_EST_EMITTED_MODULE_BYTES,
        None,
        false,
    )
}

/// `#3445` spike/benchmark entry: compile `m` using the **64 KiB-page SoftMMU** lowering with
/// optional `assume_aligned` tuning knob.
pub fn compile_module_softmmu(
    m: &Module,
    shared_memory: bool,
    assume_aligned: bool,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    compile_module_tierup_inner(
        m,
        shared_memory,
        Some(SOFTMMU_PAGE_LOG2),
        None,
        MAX_EST_EMITTED_MODULE_BYTES,
        None,
        assume_aligned,
    )
}

/// Measurement entry kept for backwards compatibility with `null_guard.rs` and `paged_bench_emit`.
/// Under the unified SoftMMU lowering (`#3446`), the NULL guard is enforced directly via `pte == 0`
/// entries in the `"pagestate"` PTE table with zero extra emitted instructions, so `_guard` is
/// unused by the emitter.
pub fn compile_module_tierup_nullguard(
    m: &Module,
    shared_memory: bool,
    _guard: u64,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    compile_module_tierup_inner(
        m,
        shared_memory,
        None,
        None,
        MAX_EST_EMITTED_MODULE_BYTES,
        None,
        false,
    )
}

/// #2248 — [`compile_module_tierup`] for a host that services `env.call_interp` over the run's
/// **live** window, powerbox and fuel.
pub fn compile_module_tierup_live(
    m: &Module,
    shared_memory: bool,
    page_log2: Option<u8>,
    host: BounceHost,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    compile_module_tierup_inner(
        m,
        shared_memory,
        page_log2,
        None,
        MAX_EST_EMITTED_MODULE_BYTES,
        Some(host),
        false,
    )
}

#[allow(clippy::too_many_arguments)] // the one assembly point every public tier-up entry feeds
fn compile_module_tierup_inner(
    m: &Module,
    shared_memory: bool,
    paged: Option<u8>,
    reserved_table_log2: Option<u32>,
    module_budget: usize,
    bounce: Option<BounceHost>,
    assume_aligned: bool,
) -> Result<(Vec<u8>, Vec<bool>), Error> {
    let n = m.funcs.len();
    let mut in_subset: Vec<bool> = m.funcs.iter().map(|f| func_in_subset(m, f)).collect();
    // #1004 size valve (see `cap_oversized`): a body over the engine's per-function limit stays on
    // the interpreter — a cross-tier leaf here, since the tier-up `leaf` set below admits any
    // `marshallable_sig` non-subset function.
    cap_oversized(m, &mut in_subset);
    // #1038: the module-total budget — DEGRADE instead of OOM (see `MAX_EST_EMITTED_MODULE_BYTES`).
    let est: Vec<usize> = m.funcs.iter().map(est_emitted_size).collect();
    let mut est_total: usize = (0..n).filter(|&i| in_subset[i]).map(|i| est[i]).sum();
    while est_total > module_budget {
        let Some(worst) = (0..n).filter(|&i| in_subset[i]).max_by_key(|&i| est[i]) else {
            break;
        };
        in_subset[worst] = false;
        est_total -= est[worst];
    }
    let gc_veto = false;
    let gc_reach: Vec<bool> = Vec::new();
    let serviceable = bounce.map(|host| bounce_serviceable(m, host));
    let leaf: Vec<bool> = (0..n)
        .map(|i| {
            !in_subset[i]
                && match &serviceable {
                    Some(serviceable) => marshallable_sig(&m.funcs[i]) && serviceable[i],
                    None => interp_leaf(&m.funcs[i]),
                }
        })
        .collect();
    let base = IMPORTED_FUNCS;

    let mut emit: Vec<bool> = (0..n).map(|i| !gc_veto && in_subset[i]).collect();
    let local_table = reserved_table_log2.is_none();
    let sigs: Vec<FuncType> = if local_table {
        m.funcs
            .iter()
            .map(|f| FuncType {
                params: f.params.clone(),
                results: f.results.clone(),
            })
            .collect()
    } else {
        Vec::new()
    };
    let indirect_sigs: Vec<Vec<FuncType>> = if local_table {
        m.funcs.iter().map(|f| func_indirect_sigs(m, f)).collect()
    } else {
        Vec::new()
    };
    let callees: Vec<Vec<u32>> = m.funcs.iter().map(func_callees).collect();
    let mut unroutable_sigs: std::collections::HashSet<&FuncType> =
        std::collections::HashSet::new();
    if local_table {
        for j in 0..n {
            if !emit[j] && !leaf[j] {
                unroutable_sigs.insert(&sigs[j]);
            }
        }
    }
    // Fixpoint: drop any candidate that directly calls an unroutable function (`!emit && !leaf`),
    // or (under a local table) performs `CallIndirect` with a signature matching any unroutable
    // function (which would land on the local table's trap stub instead of the oracle target).
    loop {
        let mut changed = false;
        for i in 0..n {
            if !emit[i] {
                continue;
            }
            let direct_bad = callees[i].iter().any(|&c| {
                let c = c as usize;
                c >= n || (!emit[c] && !leaf[c])
            });
            let indirect_bad = local_table
                && indirect_sigs[i]
                    .iter()
                    .any(|ft| unroutable_sigs.contains(ft));
            if direct_bad || indirect_bad {
                emit[i] = false;
                if local_table && !leaf[i] {
                    unroutable_sigs.insert(&sigs[i]);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut wasm_of: Vec<Option<u32>> = vec![None; n];
    let mut emitted: Vec<usize> = Vec::new();
    for (i, e) in emit.iter().enumerate() {
        if *e {
            wasm_of[i] = Some(base + emitted.len() as u32);
            emitted.push(i);
        }
    }
    let freezable = bounce.is_some_and(|b| b.freezable);
    let wasm = emit_module_inner(
        m,
        shared_memory,
        &emitted,
        &wasm_of,
        &leaf,
        reserved_table_log2,
        paged,
        &[],
        &[],
        &gc_reach,
        &[],
        assume_aligned,
        None,
        freezable,
    )?;
    Ok((wasm, emit))
}

// ---- the unified front door -----------------------------------------------------------------------

/// The embedder's **invocation intent** — the one thing that is *not* derivable from the IR (two
/// guests can have byte-identical IR and differ only in how the host chooses to drive them). Everything
/// else — which functions emit, who owns the top-level frame, where the bytecode fallback kicks in — is
/// derived from the module by [`compile_jit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Run `entry` once to completion (a batch `_start`, or the cross-engine bench's kernel).
    Batch { entry: u32 },
    /// A long-lived reactor re-entered at `entry` (`tick`) each activation.
    Reactor { entry: u32 },
    /// A whole process image run once from `entry` by a host whose cross-tier bounces can park: it
    /// suspends the emitted frames beneath one (#1896's leaf with `parks`, under JSPI). A reachable
    /// `atomic.wait` then runs on the interpreter in such a bounce, which parks the process
    /// (#2050), instead of making the image interpreter-driven. Otherwise [`Shape::Batch`].
    Leaf { entry: u32 },
    /// Threaded / no single root — vCPUs enter through `thread.spawn`, so there is no top-level
    /// wasm frame the host can own; the interpreter must drive.
    Threaded,
}

/// How the host must drive the wasm [`Artifact::wasm`] — the strategy [`compile_jit`] picked from the
/// IR. The two variants are the irreducible fork (who owns the top-level stack frame), forced by
/// wasm's inability to unwind a frame across a suspension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriveMode {
    /// **Wasm owns the top-level frame:** the host calls `f{entry}` directly; a reachable function
    /// with `emitted[i] == false` is a cross-tier callee run on the bytecode interpreter over the
    /// shared window via `env.call_interp`. Chosen when the guest is rooted and nothing reachable can
    /// suspend (a wasm frame can't unwind for a stack switch).
    WasmDriven { entry: u32 },
    /// **The bytecode interpreter owns the top-level frame** and drives scheduling / suspension /
    /// threads; a direct `Call` to an `emitted[i]` function tiers up onto the emitted region. The
    /// universal fallback — it runs any guest, JIT-accelerating whatever compute it can (possibly
    /// nothing, i.e. a pure-bytecode run).
    InterpDriven,
}

/// A compiled guest plus how to drive it: the emitted wasm, the per-function **emitted** bitmap
/// (`emitted[i]` ⇒ `f{i}` is exported and runs as wasm; the rest are interpreter-serviced), and the
/// [`DriveMode`] the host must use.
pub struct Artifact {
    pub wasm: Vec<u8>,
    pub emitted: Vec<bool>,
    pub drive: DriveMode,
}

/// Whether any function reachable from `entry` uses a §12 concurrency op (`cont.*`/`suspend`/
/// `thread.*`/futex). Such a guest cannot be wasm-driven: the interpreter must own the stack so it can
/// unwind across a suspension / block a vCPU (a wasm frame can neither). With `waits_park`, a
/// `atomic.wait` does not count: the host's bounces park, and the wait runs in one ([`Shape::Leaf`]).
fn reachable_concurrency(m: &Module, entry: u32, waits_park: bool) -> bool {
    let a = analyze_from(m, entry);
    let blocks = |f: &Func| match waits_park {
        true => f.uses_concurrency_besides_wait(),
        false => f.uses_concurrency(),
    };
    (0..m.funcs.len()).any(|i| a.reachable[i] && blocks(&m.funcs[i]))
}

/// Whether any function reachable from `entry` uses `setjmp`/`longjmp` ([`Func::uses_setjmp`]). Such a
/// guest must **not** be wasm-driven: a `setjmp` at the root of the call chain (C `pcall`-style
/// protected calls — Lua's `lua_pcall`) declines to the interpreter, and under `WasmDriven` the
/// interpreter can't tier back up, so the whole hot path (even a fully-emitted `luaV_execute`) runs
/// interpreted. Interpreter-driven tier-up runs setjmp on the interpreter (called once, cheap) while
/// the hot functions tier up onto emitted wasm — the strictly better strategy here (#1081).
fn reachable_setjmp(m: &Module, entry: u32) -> bool {
    let a = analyze_from(m, entry);
    (0..m.funcs.len()).any(|i| a.reachable[i] && m.funcs[i].uses_setjmp())
}

/// **The single wasm-JIT front door.** Under the unified SoftMMU lowering (`#3446`), every emitted
/// module translates guest virtual addresses through the host-maintained `u32` PTE table
/// (`"pagestate"` / `"mapped"`), handling `vm_protect`, `vm_unmap`, `readonly` data segments, sparse
/// VA reservations, and `SharedRegion` aliases natively without declining to the interpreter.
pub fn compile_jit(m: &Module, shape: Shape, shared_memory: bool) -> Result<Artifact, Error> {
    compile_jit_page_checked(m, shape, shared_memory, default_softmmu_page_log2())
}

/// Whether `m` satisfies the wasm-drivability gate for `shape` (no reachable blocking concurrency
/// or `setjmp` from `shape`'s entry). Callers that only want a [`DriveMode::WasmDriven`] artifact
/// can check this before calling [`compile_module_reactor_paged`] so declined modules do not pay
/// for a full `compile_module_tierup_paged` fallback only to discard it.
pub fn can_drive_wasm(m: &Module, shape: Shape) -> bool {
    match shape {
        Shape::Threaded => false,
        Shape::Batch { entry } | Shape::Reactor { entry } | Shape::Leaf { entry } => {
            let waits_park = matches!(shape, Shape::Leaf { .. });
            !reachable_concurrency(m, entry, waits_park) && !reachable_setjmp(m, entry)
        }
    }
}

/// [`compile_jit`] with an explicit SoftMMU `page_log2` matching the runtime's `host_page_size()`.
pub fn compile_jit_page_checked(
    m: &Module,
    shape: Shape,
    shared_memory: bool,
    page_log2: u8,
) -> Result<Artifact, Error> {
    let interp_driven = |m: &Module| -> Result<Artifact, Error> {
        let (wasm, emitted) = compile_module_tierup_paged(m, shared_memory, page_log2)?;
        Ok(Artifact {
            wasm,
            emitted,
            drive: DriveMode::InterpDriven,
        })
    };
    match shape {
        Shape::Threaded => interp_driven(m),
        Shape::Batch { entry } | Shape::Reactor { entry } | Shape::Leaf { entry } => {
            // The same wasm-drivability gate: rooted, no suspension, no setjmp.
            if can_drive_wasm(m, shape) {
                if let Ok((wasm, emitted)) =
                    compile_module_reactor_paged(m, entry, shared_memory, page_log2)
                {
                    return Ok(Artifact {
                        wasm,
                        emitted,
                        drive: DriveMode::WasmDriven { entry },
                    });
                }
            }
            interp_driven(m)
        }
    }
}

/// Assemble the wasm module: emit the functions listed in `emitted` (Temen indices, in the order they
/// take wasm indices), routing each `Call` via `wasm_of` (a direct wasm call) or, for an interp
/// leaf, through `env.call_interp`. See the module docs for the emitted shape.
#[allow(clippy::too_many_arguments)]
fn emit_module(
    m: &Module,
    shared_memory: bool,
    emitted: &[usize],
    wasm_of: &[Option<u32>],
    interp_leaf: &[bool],
    reserved_table_log2: Option<u32>,
    paged: Option<u8>,
    cross_module: &[bool],
    split_plan: &[Option<Vec<usize>>],
    gc_reach: &[bool],
) -> Result<Vec<u8>, Error> {
    emit_module_inner(
        m,
        shared_memory,
        emitted,
        wasm_of,
        interp_leaf,
        reserved_table_log2,
        paged,
        cross_module,
        split_plan,
        gc_reach,
        &[],
        false,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_module_inner(
    m: &Module,
    shared_memory: bool,
    emitted: &[usize],
    wasm_of: &[Option<u32>],
    interp_leaf: &[bool],
    reserved_table_log2: Option<u32>,
    paged: Option<u8>,
    cross_module: &[bool],
    split_plan: &[Option<Vec<usize>>],
    gc_reach: &[bool],
    ref_slots: &[u32],
    assume_aligned: bool,
    pic: Option<&pic::PicEmitCtx<'_>>,
    freezable: bool,
) -> Result<Vec<u8>, Error> {
    let shared_table = reserved_table_log2.is_some() || pic.is_some();
    // #1120 Slice 2b intra-function split: `split_plan[fi] = Some(block_group)` ⇒ emit function `fi` as
    // its wrapper (at its normal index) plus K appended block-group functions. Empty ⇒ no splitting (the
    // behavior of every non-splitting caller). A per-block group id `block_group[b]` in `0..K`.
    let fn_split_plan = |fi: usize| split_plan.get(fi).and_then(|o| o.as_ref());
    // #1110 emit-split prototype: `cross_module[g]` ⇒ function `g` is emitted by a *sibling* module of
    // this partition, reached through the shared reserved funcref table (`env.__indirect_function_table`)
    // by a `call_indirect` on `g`'s env-prepended signature at table slot `g` — the host populates every
    // slot at link time (§22 Model B2), so the mask stays the compile-time constant `1<<table_log2`
    // (invariant I2). Empty ⇒ single-module emit (every `Call` target is in this module or an interp
    // leaf), the behavior of every non-split caller. Only meaningful in shared-reserved mode.
    let is_xmod = |i: usize| cross_module.get(i).copied().unwrap_or(false);
    // An import *manifest* is fine (IMPORTS.md phase 3): executable `call.import`s dispatch on the
    // import-capable interpreter tier, reached through outlined wrappers / cross-tier calls. What
    // must not happen is an import op surviving in a function this emitter actually lowers — the
    // tierability classifier excludes them, so this is a belt-and-braces check, not a filter.
    for &i in emitted {
        for inst in m.funcs[i].iter_insts() {
            if matches!(inst, Inst::CallImport { .. } | Inst::ImportAttach { .. }) {
                return Err(Error::Unsupported("import op in an emitted function"));
            }
        }
    }
    let mapped: u64 = match &m.memory {
        Some(mc) => 1u64 << mc.size_log2,
        None => 0,
    };
    let page_log2 = paged.unwrap_or_else(default_softmmu_page_log2);

    // Types: 0 = env.trap `(i32) -> ()`, 1 = env.call_interp `(i32 func, i32 args_ptr) -> ()`, then
    // one per emitted function (dedup'd).
    let mut types: Vec<(Vec<u8>, Vec<u8>)> = vec![(vec![0x7f], vec![]), (vec![0x7f, 0x7f], vec![])];
    let mut fn_type_idx: Vec<u32> = Vec::with_capacity(emitted.len());
    for &fi in emitted {
        let f = &m.funcs[fi];
        let mut params = vec![0x7f, 0x7f]; // win: i32, env: i32
        for p in &f.params {
            params.push(valtype_byte(*p)?);
        }
        let mut results = Vec::with_capacity(f.results.len());
        for r in &f.results {
            results.push(valtype_byte(*r)?);
        }
        let ty = (params, results);
        let idx = match types.iter().position(|t| *t == ty) {
            Some(i) => i,
            None => {
                types.push(ty);
                types.len() - 1
            }
        };
        fn_type_idx.push(idx as u32);
    }

    // `call.dyn` needs its (prepended-env) signature declared in the type section too; add any
    // not already present, and note whether the module needs a funcref table + element segment.
    let mut needs_table = false;
    for &fi in emitted {
        let f = &m.funcs[fi];
        for b in &f.blocks {
            // A `call.dyn` type shows up as an instruction; a `return_call.dyn` as the
            // block terminator — both dispatch through the table and need their signature declared.
            let indirect_ty = f
                .insts_of(b)
                .iter()
                .filter_map(|inst| match inst {
                    Inst::CallIndirect { ty, .. } => Some(ty),
                    _ => None,
                })
                .chain(match &b.term {
                    Terminator::ReturnCallIndirect { ty, .. } => Some(ty),
                    _ => None,
                });
            for ty in indirect_ty {
                needs_table = true;
                let key = indirect_type_bytes(sig_of(&m.types, *ty))?; // #922: resolve interned index
                if !types.contains(&key) {
                    types.push(key);
                }
            }
            if pic.is_some() {
                for inst in f.insts_of(b) {
                    if let Inst::CallSym { import, .. } = inst {
                        let ft = pic::call_sym_sig(m, *import)
                            .ok_or(Error::Unsupported("non-func call.sym in PIC library"))?;
                        let key = indirect_type_bytes(ft)?;
                        if !types.contains(&key) {
                            types.push(key);
                        }
                    }
                }
            }
            // #1110: a `Call`/`ReturnCall` to a sibling-emitted function lowers to a `call_indirect`
            // through the shared table, so its env-prepended signature must be declared too (exactly as
            // an explicit indirect target's is above). The mask uses `table_size`, so `needs_table` in
            // reserved mode is moot (the table is always imported), but declare the type either way.
            let xmod_target = f
                .insts_of(b)
                .iter()
                .filter_map(|inst| match inst {
                    Inst::Call { func, .. } if is_xmod(*func as usize) => Some(*func),
                    _ => None,
                })
                .chain(match &b.term {
                    Terminator::ReturnCall { func, .. } if is_xmod(*func as usize) => Some(*func),
                    _ => None,
                });
            for g in xmod_target {
                let callee = &m.funcs[g as usize];
                let key = indirect_type_bytes(&FuncType {
                    params: callee.params.clone(),
                    results: callee.results.clone(),
                })?;
                if !types.contains(&key) {
                    types.push(key);
                }
            }
        }
    }
    let table_size = match reserved_table_log2 {
        Some(log2) => 1u32 << log2,
        None => m.funcs.len().next_power_of_two().max(1) as u32,
    };

    let mut tramp_of: Vec<Option<u32>> = vec![None; m.funcs.len()];
    let mut extra_type_idx: Vec<u32> = Vec::new();
    let mut extra_bodies: Vec<Vec<u8>> = Vec::new();
    let mut trap_stub_widx: Option<u32> = None;
    if needs_table && !shared_table {
        let mut next_widx = IMPORTED_FUNCS + emitted.len() as u32;
        for fi in 0..m.funcs.len() {
            if wasm_of[fi].is_none() && interp_leaf[fi] {
                let f = &m.funcs[fi];
                let key = indirect_type_bytes(&FuncType {
                    params: f.params.clone(),
                    results: f.results.clone(),
                })?;
                let ti = match types.iter().position(|t| *t == key) {
                    Some(i) => i as u32,
                    None => {
                        types.push(key);
                        (types.len() - 1) as u32
                    }
                };
                extra_type_idx.push(ti);
                extra_bodies.push(emit_trampoline(f, fi as u32)?);
                tramp_of[fi] = Some(next_widx);
                next_widx += 1;
            }
        }
        // Any non-emitted, non-trampoline real slot needs the trap stub (`()->()`).
        let need_stub =
            (0..m.funcs.len()).any(|fi| wasm_of[fi].is_none() && tramp_of[fi].is_none());
        if need_stub {
            let key = (Vec::new(), Vec::new());
            let ti = match types.iter().position(|t| *t == key) {
                Some(i) => i as u32,
                None => {
                    types.push(key);
                    (types.len() - 1) as u32
                }
            };
            extra_type_idx.push(ti);
            extra_bodies.push(emit_trap_stub());
            trap_stub_widx = Some(next_widx);
        }
    }

    // #1120 Slice 2b: plan the intra-function splits. A split function's group functions take wasm indices
    // *after* all normal functions and the trampoline/trap-stub extras; lazily-emitted SoftMMU helpers follow.
    let first_widx = IMPORTED_FUNCS;
    let mut fn_splits: Vec<FnSplit> = Vec::new();
    let mut next_group_widx = first_widx + emitted.len() as u32 + extra_bodies.len() as u32;
    for &fi in emitted {
        if !freezable {
            if let Some(bg) = fn_split_plan(fi) {
                let f = split_form(m, &m.funcs[fi])?;
                if let Some(mut fs) = plan_fn_split(fi, f, bg, next_group_widx) {
                    next_group_widx += fs.group_blocks.len() as u32;
                    let mut gres = Vec::with_capacity(m.funcs[fi].results.len());
                    for r in &m.funcs[fi].results {
                        gres.push(valtype_byte(*r)?);
                    }
                    let gkey = (vec![0x7f, 0x7f, 0x7f], gres);
                    fs.group_type = match types.iter().position(|t| *t == gkey) {
                        Some(i) => i as u32,
                        None => {
                            types.push(gkey);
                            (types.len() - 1) as u32
                        }
                    };
                    fn_splits.push(fs);
                }
            }
        }
    }

    let mut softmmu_pool = emitted
        .iter()
        .any(|&fi| touches_memory_in(m, &m.funcs[fi], shared_memory))
        .then(|| {
            softmmu::SoftMmuPool::new(
                &mut types,
                next_group_widx,
                page_log2,
                assume_aligned,
                shared_memory,
            )
        });

    let group_body_count: usize = fn_splits.iter().map(|s| s.group_blocks.len()).sum();
    let mut bodies: Vec<Vec<u8>> =
        Vec::with_capacity(emitted.len() + extra_bodies.len() + group_body_count + 16);
    for &fi in emitted {
        if let Some(fs) = fn_splits.iter().find(|s| s.fi == fi) {
            // Split function: its normal slot is the entry wrapper; the K groups are appended below.
            bodies.push(emit_split_wrapper(
                &fs.func,
                fs.entry_ordinal[0],
                fs.group_widx[fs.block_group[0]],
            )?);
        } else {
            bodies.push(emit_func(
                m,
                fi as u32,
                &m.funcs[fi],
                wasm_of,
                interp_leaf,
                &types,
                table_size,
                shared_memory,
                cross_module,
                gc_reach,
                ref_slots,
                softmmu_pool.as_mut(),
                pic,
                freezable,
            )?);
        }
    }
    bodies.extend(extra_bodies);
    // Append each split function's K group functions, in the same order their wasm indices were assigned.
    let mut group_type_idx: Vec<u32> = Vec::with_capacity(group_body_count);
    for fs in &fn_splits {
        let split = SplitCtx {
            block_group: &fs.block_group,
            group_widx: &fs.group_widx,
            entry_ordinal: &fs.entry_ordinal,
        };
        for g in 0..fs.group_blocks.len() {
            bodies.push(emit_split_group(
                m,
                &fs.func,
                &split,
                &fs.group_blocks[g],
                &fs.entry_blocks[g],
                wasm_of,
                interp_leaf,
                &types,
                table_size,
                shared_memory,
                gc_reach,
                softmmu_pool.as_mut(),
            )?);
            group_type_idx.push(fs.group_type);
        }
    }
    let (softmmu_type_idx, softmmu_bodies) =
        softmmu_pool.map_or_else(Default::default, |p| p.into_parts());
    bodies.extend(softmmu_bodies);

    // ---- assemble the module ----
    let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]; // \0asm v1

    let mut sec = Vec::new(); // type section (1)
    uleb(&mut sec, types.len() as u64);
    for (params, results) in &types {
        sec.push(0x60);
        uleb(&mut sec, params.len() as u64);
        sec.extend_from_slice(params);
        uleb(&mut sec, results.len() as u64);
        sec.extend_from_slice(results);
    }
    section(&mut out, 1, &sec);

    // Import section (2): env.memory, env.trap (type 0), env.call_interp (type 1); plus — in
    // shared-reserved (B2) or Stage 4 PIC mode — the shared funcref table.
    let mut sec = Vec::new();
    let n_imports = 3 + shared_table as u64;
    uleb(&mut sec, n_imports);
    import_name(&mut sec, "env", "memory");
    sec.push(0x02); // memory
    if shared_memory {
        sec.push(0x03);
        uleb(&mut sec, 0);
        uleb(&mut sec, 65536);
    } else {
        sec.push(0x00);
        uleb(&mut sec, 0);
    }
    import_name(&mut sec, "env", "trap");
    sec.push(0x00); // func
    uleb(&mut sec, 0); // type index 0
    import_name(&mut sec, "env", "call_interp");
    sec.push(0x00); // func
    uleb(&mut sec, 1); // type index 1
    if shared_table {
        import_name(&mut sec, "env", "__indirect_function_table");
        sec.push(0x01); // table
        sec.push(0x70); // funcref elemtype
        sec.push(0x00); // limits flag 0x00 = min only
                        // PIC libraries are domain-size-independent: declare `min = 0` so any domain table fits.
        uleb(&mut sec, if pic.is_some() { 0 } else { table_size as u64 });
    }
    section(&mut out, 2, &sec);

    let mut sec = Vec::new(); // function section (3): emitted, trampolines/trap stub, split groups, SoftMMU helpers
    uleb(
        &mut sec,
        (fn_type_idx.len() + extra_type_idx.len() + group_type_idx.len() + softmmu_type_idx.len())
            as u64,
    );
    for ti in fn_type_idx
        .iter()
        .chain(&extra_type_idx)
        .chain(&group_type_idx)
        .chain(&softmmu_type_idx)
    {
        uleb(&mut sec, *ti as u64);
    }
    section(&mut out, 3, &sec);

    if needs_table && !shared_table {
        let mut sec = Vec::new(); // table section (4): one funcref table, min = table_size
        uleb(&mut sec, 1);
        sec.push(0x70); // funcref elemtype
        sec.push(0x00); // limits flag 0x00 = min only
        uleb(&mut sec, table_size as u64);
        section(&mut out, 4, &sec);
    }

    {
        // Global section (6): fuel (0), mapped/va_limit (1), win (2), pagestate/PTE base (3),
        // plus `got` (4) in Stage 4 PIC library modules.
        let mut sec = Vec::new();
        uleb(&mut sec, 4 + pic.is_some() as u64);
        // The fuel global (index 0).
        sec.push(0x7e); // i64
        sec.push(0x01); // mutable
        sec.push(OP_I64_CONST);
        sleb64(&mut sec, FUEL_DEFAULT);
        sec.push(OP_END);
        // The `mapped` global (index 1): live `va_limit`, default = `1 << size_log2`.
        sec.push(0x7e); // i64
        sec.push(0x01); // mutable
        sec.push(OP_I64_CONST);
        sleb64(&mut sec, mapped as i64);
        sec.push(OP_END);
        // The `win` global (index 2): republished on entry for ABI compatibility.
        sec.push(0x7f); // i32
        sec.push(0x01); // mutable
        sec.push(OP_I32_CONST);
        sleb32(&mut sec, 0);
        sec.push(OP_END);
        // The `pagestate` global (index 3): linear-memory base of the host-maintained `u32` PTE table.
        sec.push(0x7f); // i32
        sec.push(0x01); // mutable
        sec.push(OP_I32_CONST);
        sleb32(&mut sec, 0);
        sec.push(OP_END);
        if pic.is_some() {
            // The `got` global (index 4): linear-memory base of this library's per-domain GOT.
            sec.push(0x7f); // i32
            sec.push(0x01); // mutable
            sec.push(OP_I32_CONST);
            sleb32(&mut sec, 0);
            sec.push(OP_END);
        }
        section(&mut out, 6, &sec);
    }

    let mut sec = Vec::new(); // export section (7): "f{temen_idx}" + fuel, mapped, win, pagestate[, got]
    let n_exports = emitted.len() as u64 + 4 + pic.is_some() as u64;
    uleb(&mut sec, n_exports);
    for &fi in emitted {
        let name = format!("f{fi}");
        uleb(&mut sec, name.len() as u64);
        sec.extend_from_slice(name.as_bytes());
        sec.push(0x00);
        uleb(&mut sec, wasm_of[fi].unwrap() as u64);
    }
    for (name, idx) in [
        ("fuel", FUEL_GLOBAL_IDX),
        ("mapped", MAPPED_GLOBAL_IDX),
        ("win", WIN_GLOBAL_IDX),
        ("pagestate", PAGESTATE_GLOBAL_IDX),
    ] {
        uleb(&mut sec, name.len() as u64);
        sec.extend_from_slice(name.as_bytes());
        sec.push(0x03); // global export kind
        uleb(&mut sec, idx as u64);
    }
    if pic.is_some() {
        uleb(&mut sec, 3);
        sec.extend_from_slice(b"got");
        sec.push(0x03); // global export kind
        uleb(&mut sec, pic::GOT_GLOBAL_IDX as u64);
    }
    section(&mut out, 7, &sec);

    if needs_table && !shared_table {
        // Element section (9): one active segment filling the identity table `[0, funcs.len())`.
        // Each real slot resolves to the function's wasm index: an emitted function (`wasm_of`), a
        // cross-tier **trampoline** (`tramp_of`, an address-taken interp-leaf), or the `()->()` trap
        // stub (unreachable / non-address-taken cross-tier functions — never a legitimate indirect
        // target, so their slot fails closed at the call.dyn signature check). Padding slots
        // `[funcs.len(), table_size)` stay null (they trap like the interpreter's `TABLE_EMPTY`).
        let mut segment = Vec::new();
        for fi in 0..m.funcs.len() {
            let widx = wasm_of[fi]
                .or(tramp_of[fi])
                .or(trap_stub_widx)
                .ok_or(Error::Unsupported("indirect call target not routable"))?;
            uleb(&mut segment, widx as u64);
        }
        let mut sec = Vec::new();
        uleb(&mut sec, 1); // one segment
        sec.push(0x00); // flags 0: active, table 0, i32 offset expr, funcidx vec
        sec.push(OP_I32_CONST); // offset expr: i32.const 0; end
        sleb32(&mut sec, 0);
        sec.push(OP_END);
        uleb(&mut sec, m.funcs.len() as u64);
        sec.extend_from_slice(&segment);
        section(&mut out, 9, &sec);
    }

    // Build the custom `"name"` section payload BEFORE assembling the code section so we can
    // `reserve_exact` the combined code+name size in one allocation (avoiding a 2× `Vec` doubling
    // on `out` when appending the trailing name section after a multi-MiB code section).
    let name_payload = {
        use std::collections::HashMap;
        let dwarf: HashMap<u32, &str> = m
            .debug_info
            .as_ref()
            .map(|d| {
                d.func_names
                    .iter()
                    .map(|f| (f.func, f.name.as_str()))
                    .collect()
            })
            .unwrap_or_default();
        let export_name: HashMap<u32, &str> = m
            .exports
            .iter()
            .map(|e| (e.func, e.name.as_str()))
            .collect();
        let src_name = |fi: usize| -> String {
            let fi = fi as u32;
            dwarf
                .get(&fi)
                .or_else(|| export_name.get(&fi))
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("gf{fi}"))
        };
        let mut ents: Vec<(u32, String)> = vec![
            (0, "env.trap".to_string()),
            (1, "env.call_interp".to_string()),
        ];
        for fi in 0..m.funcs.len() {
            if let Some(w) = wasm_of[fi] {
                ents.push((w, src_name(fi)));
            }
            if let Some(w) = tramp_of[fi] {
                ents.push((w, format!("xtramp_gf{fi}")));
            }
        }
        if let Some(w) = trap_stub_widx {
            ents.push((w, "TRAP_STUB".to_string()));
        }
        ents.sort_by_key(|(w, _)| *w);
        ents.dedup_by_key(|(w, _)| *w);
        let mut names_sub = Vec::new();
        uleb(&mut names_sub, ents.len() as u64);
        for (w, nm) in &ents {
            uleb(&mut names_sub, *w as u64);
            uleb(&mut names_sub, nm.len() as u64);
            names_sub.extend_from_slice(nm.as_bytes());
        }
        let mut payload = Vec::new();
        uleb(&mut payload, 4);
        payload.extend_from_slice(b"name");
        payload.push(0x01); // subsection 1: function names
        uleb(&mut payload, names_sub.len() as u64);
        payload.extend_from_slice(&names_sub);
        payload
    };

    let name_total = 1 + uleb_len(name_payload.len() as u64) + name_payload.len();
    code_section_with_tail(&mut out, bodies, name_total);
    section(&mut out, 0, &name_payload);

    Ok(out)
}

/// The cross-tier `env.call_interp` slot ABI, **store half**: with a value already on the stack
/// (its scratch-slot address pushed beneath it), emit the widen/reinterpret + `store` that packs it
/// into its scratch slot(s). Paired with [`emit_slot_load`] — the two are the ABI's single encoding,
/// so the emitter and every host servicer agree byte-for-byte. `i32` widens to the full slot; `f32`
/// writes its low 4 bytes (the high 4 stay stale, unread); `i64`/`f64` fill the slot; `v128` fills
/// **two** consecutive slots (16 raw little-endian bytes, #749 — the slot address is only 8-aligned,
/// hence the a=8 alignment hint). Slot addresses come from [`slot_off`], never `i*8`.
fn emit_slot_store(code: &mut Vec<u8>, ty: ValType) {
    match ty {
        ValType::I32 => code.extend_from_slice(&[0xad, 0x37, 0x03, 0x00]), // i64.extend_i32_u; i64.store a=8
        ValType::I64 => code.extend_from_slice(&[0x37, 0x03, 0x00]),       // i64.store a=8
        ValType::F32 => code.extend_from_slice(&[0x38, 0x02, 0x00]),       // f32.store a=4
        ValType::F64 => code.extend_from_slice(&[0x39, 0x03, 0x00]),       // f64.store a=8
        ValType::V128 => code.extend_from_slice(&[0xfd, 0x0b, 0x03, 0x00]), // v128.store a=8
        _ => unreachable!("marshallable_sig admits only i32/i64/f32/f64/v128"),
    }
}

/// The cross-tier `env.call_interp` slot ABI, **load half**: with a scratch-slot address on the
/// stack, emit the `load` (+ narrow) that reads the slot(s) back to `ty`. The inverse of
/// [`emit_slot_store`]; see that function for the encoding.
fn emit_slot_load(code: &mut Vec<u8>, ty: ValType) {
    match ty {
        ValType::I32 => code.extend_from_slice(&[0x29, 0x03, 0x00, 0xa7]), // i64.load a=8; i32.wrap_i64
        ValType::I64 => code.extend_from_slice(&[0x29, 0x03, 0x00]),       // i64.load a=8
        ValType::F32 => code.extend_from_slice(&[0x2a, 0x02, 0x00]),       // f32.load a=4
        ValType::F64 => code.extend_from_slice(&[0x2b, 0x03, 0x00]),       // f64.load a=8
        ValType::V128 => code.extend_from_slice(&[0xfd, 0x00, 0x03, 0x00]), // v128.load a=8
        _ => unreachable!("marshallable_sig admits only i32/i64/f32/f64/v128"),
    }
}

/// Emit a **cross-tier indirect trampoline** body for Temen function `fi` (its `Func` is `f`): a wasm
/// function with the env-prepended signature `(win:i32, env:i32, ...params) -> results` that marshals
/// its params into the env scratch, calls `env.call_interp(fi, args_ptr)`, and returns the result
/// slots — the same sequence [`emit_func`] uses for a cross-tier *direct* call, packaged as a
/// standalone function so a cross-tier function whose **address is taken** can fill its funcref-table
/// slot (an indirect call to it then reaches the interpreter). No locals: params are locals
/// `2..2+nparams`; results are loaded straight onto the operand stack for the return.
fn emit_trampoline(f: &Func, fi: u32) -> Result<Vec<u8>, Error> {
    if slot_count(&f.params).max(slot_count(&f.results)) > XCALL_MAX_SLOTS as u64 {
        return Err(Error::Unsupported("indirect trampoline arity too large"));
    }
    let mut code = Vec::new();
    uleb(&mut code, 0); // no local declarations
    for (i, p) in f.params.iter().enumerate() {
        code.push(OP_LOCAL_GET);
        uleb(&mut code, 1); // env
        code.push(OP_I32_CONST);
        sleb32(&mut code, (ENV_SCRATCH_OFF + slot_off(&f.params, i)) as i32);
        code.push(0x6a); // i32.add → slot addr
        code.push(OP_LOCAL_GET);
        uleb(&mut code, (2 + i) as u64); // the i-th Temen param local
        emit_slot_store(&mut code, *p);
    }
    code.push(OP_I32_CONST);
    sleb32(&mut code, fi as i32);
    code.push(OP_LOCAL_GET);
    uleb(&mut code, 1); // env
    code.push(OP_I32_CONST);
    sleb32(&mut code, ENV_SCRATCH_OFF as i32);
    code.push(0x6a); // i32.add → args_ptr
    code.push(OP_CALL);
    uleb(&mut code, 1); // env.call_interp
    for (i, r) in f.results.iter().enumerate() {
        code.push(OP_LOCAL_GET);
        uleb(&mut code, 1); // env
        code.push(OP_I32_CONST);
        sleb32(
            &mut code,
            (ENV_SCRATCH_OFF + slot_off(&f.results, i)) as i32,
        );
        code.push(0x6a); // i32.add
        emit_slot_load(&mut code, *r);
    }
    code.push(OP_END);
    Ok(code)
}

/// A `() -> ()` **trap stub** body (`unreachable`). Fills funcref-table slots for functions that are
/// neither emitted nor a cross-tier trampoline (unreachable / non-address-taken cross-tier functions):
/// a verified guest only forms a funcref via `RefFunc` (an address-taken function), so such a slot is
/// never legitimately reached; if a forged/mistyped index hits it, `call.dyn`'s type check traps
/// (the stub's `()->()` type never matches a real `(win,env,…)` call site) — fail-closed, matching the
/// interpreter's `IndirectCallType`/`TABLE_EMPTY` trap.
fn emit_trap_stub() -> Vec<u8> {
    let mut code = Vec::new();
    uleb(&mut code, 0); // no locals
    code.push(0x00); // unreachable
    code.push(OP_END);
    code
}

/// #846 — a standalone **cross-tier trampoline module**: one exported function `"t"` with the
/// env-prepended `call.dyn` signature of `(params) -> (results)`, whose body marshals its
/// params into the env scratch, calls `env.call_interp(target, args_ptr)`, and returns the
/// reloaded result slots — the [`emit_trampoline`] body packaged as its own instantiable module,
/// so a **host-populated** shared table (§22 Model B2) can route a slot whose occupant has no
/// emitted wasm (a cross-tier program function, an interpreter-only installed unit) back to a
/// **live-state** interpreter bounce. `target` is the value handed to `env.call_interp` — the
/// dispatch-table slot, which for the natural prefix is the program function's own index. The
/// import layout matches the emitted modules' (`env.memory`, `env.trap`, `env.call_interp`), so
/// the one import object a host builds serves emitted units and trampolines alike; the host's
/// `call_interp` signals a trap by throwing (unwinding the emitted frames), exactly the
/// cross-tier convention everywhere. Rejects non-scalar and over-arity signatures — this §22
/// transport's `call_interp` lands in the run's `CoopRun::bounce`, whose `&[i64]` slot decode is
/// scalar-only (unlike the module-internal cross-tier ABI, which marshals `v128` two-slot since
/// #749) — so `v128` stays fail-closed here until that transport is widened too.
pub fn emit_slot_trampoline(
    params: &[ValType],
    results: &[ValType],
    target: u32,
    shared_memory: bool,
) -> Result<Vec<u8>, Error> {
    emit_trampoline_module(&[(target, "t", params, results)], shared_memory)
}

/// Emit a single wasm module bundling bounce trampolines for multiple dispatch-table slots
/// (`#3499`), each exported as `"t{target}"` (e.g. `"t42"`). Slots with non-scalar or over-arity
/// signatures are skipped (omitted from exports) so callers populate the whole static prefix in
/// one `WebAssembly.compile` / `WebAssembly.Instance` instead of one module per slot. Returns
/// `Ok(Vec::new())` when no slot is shimmable.
pub fn emit_slot_trampoline_bundle(
    slots: &[(u32, &[ValType], &[ValType])],
    shared_memory: bool,
) -> Result<Vec<u8>, Error> {
    let entries: Vec<(u32, u32, &[ValType], &[ValType])> = slots
        .iter()
        .map(|&(slot, params, results)| (slot, slot, params, results))
        .collect();
    emit_named_trampoline_bundle(&entries, shared_memory)
}

/// Like [`emit_slot_trampoline_bundle`], with explicit `(table_slot, bounce_target, params,
/// results)` pairs so each export `"t{table_slot}"` bounces to `env.call_interp(bounce_target,
/// args_ptr)` (used by Stage 4 PIC host-import bounce shims where `table_slot >= table_size` and
/// `bounce_target = PIC_IMPORT_BOUNCE_BASE | domain_import_slot`).
pub fn emit_named_trampoline_bundle(
    slots: &[(u32, u32, &[ValType], &[ValType])],
    shared_memory: bool,
) -> Result<Vec<u8>, Error> {
    let scalar =
        |t: &ValType| matches!(t, ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64);
    let mut names: Vec<String> = Vec::with_capacity(slots.len());
    let mut kept: Vec<(u32, usize, &[ValType], &[ValType])> = Vec::with_capacity(slots.len());
    for &(table_slot, bounce_target, params, results) in slots {
        if !params.iter().all(scalar)
            || !results.iter().all(scalar)
            || params.len() > XCALL_MAX_SLOTS
            || results.len() > XCALL_MAX_SLOTS
        {
            continue;
        }
        let idx = names.len();
        names.push(format!("t{table_slot}"));
        kept.push((bounce_target, idx, params, results));
    }
    if kept.is_empty() {
        return Ok(Vec::new());
    }
    let entries: Vec<(u32, &str, &[ValType], &[ValType])> = kept
        .into_iter()
        .map(|(target, idx, p, r)| (target, names[idx].as_str(), p, r))
        .collect();
    emit_trampoline_module(&entries, shared_memory)
}

fn emit_trampoline_module(
    entries: &[(u32, &str, &[ValType], &[ValType])],
    shared_memory: bool,
) -> Result<Vec<u8>, Error> {
    let scalar =
        |t: &ValType| matches!(t, ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64);
    let mut types: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut type_map: std::collections::HashMap<(Vec<u8>, Vec<u8>), u32> =
        std::collections::HashMap::new();
    let mut func_types: Vec<u32> = Vec::with_capacity(entries.len());
    let mut bodies: Vec<Vec<u8>> = Vec::with_capacity(entries.len());

    for &(target, _name, params, results) in entries {
        if !params.iter().all(scalar) || !results.iter().all(scalar) {
            return Err(Error::Unsupported("non-scalar trampoline signature"));
        }
        let sig = FuncType {
            params: params.to_vec(),
            results: results.to_vec(),
        };
        let f = Func::new(params.to_vec(), results.to_vec());
        let body = emit_trampoline(&f, target)?; // arity-guarded there (XCALL_MAX_SLOTS)
        let key = indirect_type_bytes(&sig)?;
        let ty_idx = if let Some(&idx) = type_map.get(&key) {
            idx
        } else {
            let idx = (2 + types.len()) as u32;
            type_map.insert(key.clone(), idx);
            types.push(key);
            idx
        };
        func_types.push(ty_idx);
        bodies.push(body);
    }

    let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]; // \0asm v1

    // Type section (1): t0 = env.trap (i32)->(), t1 = env.call_interp (i32,i32)->(), t2.. = unique
    // env-prepended trampoline signatures.
    let mut sec = Vec::new();
    uleb(&mut sec, (2 + types.len()) as u64);
    sec.extend_from_slice(&[0x60, 0x01, 0x7f, 0x00]); // (i32) -> ()
    sec.extend_from_slice(&[0x60, 0x02, 0x7f, 0x7f, 0x00]); // (i32, i32) -> ()
    for (tp, tr) in &types {
        sec.push(0x60);
        uleb(&mut sec, tp.len() as u64);
        sec.extend_from_slice(tp);
        uleb(&mut sec, tr.len() as u64);
        sec.extend_from_slice(tr);
    }
    section(&mut out, 1, &sec);

    // Import section (2): env.memory (share-matched), env.trap (func 0), env.call_interp (func 1)
    // — [`emit_trampoline`]'s body calls func index 1, so the order must match [`emit_module`]'s.
    let mut sec = Vec::new();
    uleb(&mut sec, 3);
    import_name(&mut sec, "env", "memory");
    sec.push(0x02); // memory
    if shared_memory {
        sec.push(0x03); // shared + has-max
        uleb(&mut sec, 0);
        uleb(&mut sec, 65536);
    } else {
        sec.push(0x00); // min-only
        uleb(&mut sec, 0);
    }
    import_name(&mut sec, "env", "trap");
    sec.push(0x00); // func
    uleb(&mut sec, 0);
    import_name(&mut sec, "env", "call_interp");
    sec.push(0x00); // func
    uleb(&mut sec, 1);
    section(&mut out, 2, &sec);

    // Function (3), export (7: func indices 2..), code (10).
    let mut sec = Vec::new();
    uleb(&mut sec, func_types.len() as u64);
    for ty_idx in func_types {
        uleb(&mut sec, ty_idx as u64);
    }
    section(&mut out, 3, &sec);

    let mut sec = Vec::new();
    uleb(&mut sec, entries.len() as u64);
    for (i, &(_target, name, _, _)) in entries.iter().enumerate() {
        uleb(&mut sec, name.len() as u64);
        sec.extend_from_slice(name.as_bytes());
        sec.push(0x00); // func export
        uleb(&mut sec, (2 + i) as u64); // imports 0..=1 are funcs, ours start at 2
    }
    section(&mut out, 7, &sec);

    let mut sec = Vec::new();
    uleb(&mut sec, bodies.len() as u64);
    for body in &bodies {
        uleb(&mut sec, body.len() as u64);
        sec.extend_from_slice(body);
    }
    section(&mut out, 10, &sec);

    Ok(out)
}

/// The wasm function-type of a `call.dyn` signature: the two prepended env params (`win`,
/// `env`) ahead of the Temen param/result types — identical in shape to how [`emit_module`] types the
/// emitted functions, so wasm's built-in `call.dyn` signature check **is** the §3c type-id
/// check (a mismatch traps, exactly like `dispatch_indirect`'s `IndirectCallType`).
fn indirect_type_bytes(ty: &FuncType) -> Result<(Vec<u8>, Vec<u8>), Error> {
    let mut params = vec![0x7f, 0x7f]; // win: i32, env: i32
    for p in &ty.params {
        params.push(valtype_byte(*p)?);
    }
    let mut results = Vec::with_capacity(ty.results.len());
    for r in &ty.results {
        results.push(valtype_byte(*r)?);
    }
    Ok((params, results))
}

/// The type-section index of a `call.dyn` signature (pre-added to `types` by [`emit_module`]).
fn indirect_type_index(types: &[(Vec<u8>, Vec<u8>)], ty: &FuncType) -> Result<u32, Error> {
    let key = indirect_type_bytes(ty)?;
    types
        .iter()
        .position(|t| *t == key)
        .map(|i| i as u32)
        .ok_or(Error::Unsupported("indirect call type not declared"))
}

fn section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    uleb(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

/// Encoded length of `v` as a uleb128.
fn uleb_len(mut v: u64) -> usize {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

/// The code section (10), written **straight into `out`**: `out` is reserved to the exact section
/// size up front and each body is freed as soon as it is copied, so the peak is one copy of the code
/// rather than three (`bodies` + a staged section payload + `out`). The code of a large child (a
/// nimony phase) is hundreds of MB, and the emit runs inside the browser's 1 GiB linear memory —
/// the staged copy is what tipped the real-browser nifler gate into `rust_oom`.
fn code_section(out: &mut Vec<u8>, bodies: Vec<Vec<u8>>) {
    code_section_with_tail(out, bodies, 0);
}

fn code_section_with_tail(out: &mut Vec<u8>, bodies: Vec<Vec<u8>>, tail_bytes: usize) {
    let payload_len = uleb_len(bodies.len() as u64)
        + bodies
            .iter()
            .map(|b| uleb_len(b.len() as u64) + b.len())
            .sum::<usize>();
    out.reserve_exact(1 + uleb_len(payload_len as u64) + payload_len + tail_bytes);
    out.push(10);
    uleb(out, payload_len as u64);
    uleb(out, bodies.len() as u64);
    for b in bodies {
        uleb(out, b.len() as u64);
        out.extend_from_slice(&b);
    }
}

fn import_name(out: &mut Vec<u8>, module: &str, name: &str) {
    uleb(out, module.len() as u64);
    out.extend_from_slice(module.as_bytes());
    uleb(out, name.len() as u64);
    out.extend_from_slice(name.as_bytes());
}

/// Where a function's labels sit when its blocks nest as **structured** wasm control flow (#2099)
/// rather than running under the `$next` dispatcher: what [`FnCtx::transfer`] branches to. Built by
/// [`Structure::of`].
struct Structure {
    /// `rpo[b]` — block `b`'s reverse-postorder number from the entry. An edge whose target does not
    /// come later in this order retreats, to a loop header.
    rpo: Vec<u32>,
    /// `loop_at[b]` — the level of the `loop` that a retreating edge to `b` branches to.
    loop_at: Vec<u32>,
    /// `follow_at[b]` — the level of the `block` that `b`'s code follows, which every other edge to
    /// `b` branches out of.
    follow_at: Vec<u32>,
}

/// One step of a function's layout ([`Structure::of`], [`Layout::dispatcher`]). A label's level is
/// the number of labels open once it is.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    Loop,
    Block,
    /// The dispatcher's `br_table` over `$next`: block `k` runs after the end of the `k`-th
    /// innermost label.
    Dispatch,
    /// Block `k`'s code. It never falls through: its terminator branches, returns or traps.
    Code(u32),
    End,
}

impl Layout {
    /// The `$next` dispatcher over `n` blocks: `loop { block .. block { br_table $next } code_0 ..
    /// code_{n-1} }`, every edge setting `$next` and branching back to the loop (level 1).
    fn dispatcher(n: usize) -> Vec<Layout> {
        let mut layout = vec![Layout::Loop];
        layout.extend((0..n).map(|_| Layout::Block));
        layout.push(Layout::Dispatch);
        for k in 0..n as u32 {
            layout.extend([Layout::End, Layout::Code(k)]);
        }
        layout.push(Layout::End);
        layout
    }
}

impl Structure {
    /// Nest `f`'s blocks along its dominator tree, after Ramsey's "Beyond Relooper" (ICFP 2022). A
    /// loop header opens a `loop`, which every retreating edge to it branches to. Each child of a
    /// block in the dominator tree gets a `block` around the parent's code, the child's code placed
    /// after that block's `end`: every other edge to the child branches out of the block. The
    /// children nest so that a later one's `block` encloses an earlier one's code, since forward
    /// edges go later in reverse postorder.
    ///
    /// `None` if `f` is irreducible (an edge retreats to a block that does not dominate its source),
    /// or has a block the entry cannot reach: the dispatcher runs it instead, so both lowerings emit
    /// every block (and refuse the same functions).
    fn of(f: &Func) -> Option<(Structure, Vec<Layout>)> {
        let n = f.blocks.len();
        let succ: Vec<Vec<u32>> = f
            .blocks
            .iter()
            .map(|b| {
                b.term
                    .edges(&f.vals, &f.edges)
                    .iter()
                    .map(|e| e.0)
                    .collect()
            })
            .collect();

        // Depth-first from the entry; `order` ends in reverse postorder.
        let mut order: Vec<u32> = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        seen[0] = true;
        let mut stack = vec![(0u32, 0usize)];
        while let Some(top) = stack.last_mut() {
            let (b, i) = *top;
            match succ[b as usize].get(i) {
                Some(&s) => {
                    top.1 += 1;
                    if !seen[s as usize] {
                        seen[s as usize] = true;
                        stack.push((s, 0));
                    }
                }
                None => {
                    order.push(b);
                    stack.pop();
                }
            }
        }
        if order.len() < n {
            return None;
        }
        order.reverse();
        let mut rpo = vec![0; n];
        for (i, &b) in order.iter().enumerate() {
            rpo[b as usize] = i as u32;
        }

        // From here blocks are named by their reverse-postorder numbers.
        let mut preds: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (i, &b) in order.iter().enumerate() {
            for &s in &succ[b as usize] {
                preds[rpo[s as usize] as usize].push(i as u32);
            }
        }
        // Immediate dominators (Cooper, Harvey & Kennedy, "A Simple, Fast Dominance Algorithm"). A
        // dominator comes earlier in reverse postorder, so walking the later of two fingers up the
        // tree meets their nearest common dominator.
        let mut idom = vec![u32::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for i in 1..n {
                let mut d = u32::MAX;
                for &p in &preds[i] {
                    if idom[p as usize] == u32::MAX {
                        continue;
                    }
                    if d == u32::MAX {
                        d = p;
                        continue;
                    }
                    let mut a = p;
                    while a != d {
                        while a > d {
                            a = idom[a as usize];
                        }
                        while d > a {
                            d = idom[d as usize];
                        }
                    }
                }
                if idom[i] != d {
                    idom[i] = d;
                    changed = true;
                }
            }
        }

        // Loop headers. Reducible iff every retreating edge goes to a dominator of its source.
        let mut header = vec![false; n];
        for (i, &b) in order.iter().enumerate() {
            for &s in &succ[b as usize] {
                let t = rpo[s as usize];
                if t <= i as u32 {
                    let mut d = i as u32;
                    while d > t {
                        d = idom[d as usize];
                    }
                    if d != t {
                        return None;
                    }
                    header[t as usize] = true;
                }
            }
        }
        let mut kids: Vec<Vec<u32>> = vec![Vec::new(); n];
        for i in 1..n {
            kids[idom[i] as usize].push(i as u32);
        }

        // Lay the tree out depth-first. A block's children open their `block`s latest-first around
        // its code; then each child, earliest first, closes its `block` and lays out its subtree.
        enum Walk {
            Visit(u32),
            End,
        }
        let mut layout = Vec::with_capacity(3 * n);
        let mut loop_at = vec![0; n];
        let mut follow_at = vec![0; n];
        let mut level = 0;
        let mut walk = vec![Walk::Visit(0)];
        while let Some(w) = walk.pop() {
            let Walk::Visit(x) = w else {
                level -= 1;
                layout.push(Layout::End);
                continue;
            };
            if header[x as usize] {
                level += 1;
                loop_at[order[x as usize] as usize] = level;
                layout.push(Layout::Loop);
                walk.push(Walk::End);
            }
            for &c in kids[x as usize].iter().rev() {
                level += 1;
                follow_at[order[c as usize] as usize] = level;
                layout.push(Layout::Block);
                walk.extend([Walk::Visit(c), Walk::End]);
            }
            layout.push(Layout::Code(order[x as usize]));
        }
        let structure = Structure {
            rpo,
            loop_at,
            follow_at,
        };
        Some((structure, layout))
    }
}

thread_local! {
    /// [`with_dispatcher_only`]'s switch.
    static DISPATCHER_ONLY: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// Run `f` with every function this thread emits under the `$next` dispatcher, structured or not.
/// The dispatcher is the fallback for irreducible control flow and for split functions, so the
/// differential holds it against the oracle on every kernel too (INVARIANTS.md #15).
#[doc(hidden)]
pub fn with_dispatcher_only<R>(f: impl FnOnce() -> R) -> R {
    DISPATCHER_ONLY.set(true);
    let r = f();
    DISPATCHER_ONLY.set(false);
    r
}

/// Per-function emission state: the flat value → wasm-local map plus the scratch locals.
struct FnCtx {
    /// `local_of[val]` — wasm local index of each function-flat SSA value (`#3496`).
    local_of: Vec<u32>,
    /// Starting flat `ValIdx` of each block (`len == f.blocks.len() + 1`).
    block_starts: Vec<usize>,
    next_l: u32,
    ea_l: u32,
    fuel_l: u32,
    /// i32 scratch holding a confined atomic address so a read-modify-write / compare-exchange can
    /// reuse it for both the load and the store without recomputing (and re-confining) it.
    atomic_addr_l: u32,
    /// #2117 / #3446: i64 local holding live `va_limit` (`"mapped"`) and i32 local holding the
    /// SoftMMU `u32` PTE table base (`"pagestate"`), reloaded at entry and after every call.
    mapped_l: u32,
    table_l: u32,
    /// Whether this function accesses memory, i.e. whether its checks read `mapped_l`/`table_l`
    /// ([`touches_memory`]).
    touches_mem: bool,
    /// #1627 spill mode: the `i32` local holding the spill cursor a call site pushed from, which
    /// [`emit_spill_pop`] writes back after the call. `None` outside spill mode.
    spill_l: Option<u32>,
    /// Open label count inside the body: a branch from depth `d` to the label at level `l` is
    /// `br (d - l)`.
    depth: u32,
    /// `Some` when this function's blocks nest as structured control flow; `None` runs them under
    /// the `$next` dispatcher.
    structure: Option<Structure>,
    /// Whether the module's memory is shared, so another agent can touch the bytes an atomic does
    /// ([`emit_atomic`]).
    shared: bool,
    /// What the function's captures name (#2454), and the local and type of each captured
    /// definition ([`lay_out_locals`]): a call in spill mode pushes the ones it leaves live.
    captured: Captured,
    pinned: Vec<(u32, ValType)>,
    /// #2326: per-function domain dispatch-table slots for §22 units that take `ref.func` of their
    /// own functions (empty for base modules, where function `i` lives at slot `i`).
    ref_slots: Vec<u32>,
    /// `#3446`: SoftMMU `i32` scratch locals (`ea32`, `pte`, `off`) and module-internal helpers.
    ea32_l: u32,
    pte_l: u32,
    off_l: u32,
    /// `#3547`: cold cooperative freeze capture context and linear-memory cursor scratch local.
    freeze: Option<freeze::WasmFreezeCtx>,
    freeze_cur_l: Option<u32>,
}

impl FnCtx {
    /// Branch from block `from` to block `target`, whose params the edge has set.
    fn transfer(&self, code: &mut Vec<u8>, from: usize, target: u32) {
        let t = target as usize;
        let level = match &self.structure {
            None => {
                code.push(OP_I32_CONST);
                sleb32(code, target as i32);
                code.push(OP_LOCAL_SET);
                uleb(code, self.next_l as u64);
                1 // the dispatcher loop
            }
            Some(s) if s.rpo[t] <= s.rpo[from] => s.loop_at[t],
            Some(s) => s.follow_at[t],
        };
        debug_assert!(level > 0, "block {target}'s label is not open");
        code.push(OP_BR);
        uleb(code, (self.depth - level) as u64);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_func(
    m: &Module,
    func_idx: u32,
    f: &Func,
    wasm_of: &[Option<u32>],
    interp_leaf: &[bool],
    types: &[(Vec<u8>, Vec<u8>)],
    table_size: u32,
    shared: bool,
    cross_module: &[bool],
    gc_reach: &[bool],
    ref_slots: &[u32],
    mut softmmu: Option<&mut softmmu::SoftMmuPool>,
    pic: Option<&pic::PicEmitCtx<'_>>,
    freezable: bool,
) -> Result<Vec<u8>, Error> {
    let n_params = 2 + f.params.len() as u32; // win, env, then the Temen params

    let Locals {
        types: all_types,
        block_starts,
        local_of,
        decl: mut local_types,
        captured,
        pinned,
    } = lay_out_locals(m, f, n_params, pic.is_some(), |_| true)?;
    let next_l = n_params + local_types.len() as u32;
    local_types.push(ValType::I32);
    let ea_l = n_params + local_types.len() as u32;
    local_types.push(ValType::I64);
    let fuel_l = n_params + local_types.len() as u32;
    local_types.push(ValType::I64);
    let atomic_addr_l = n_params + local_types.len() as u32;
    local_types.push(ValType::I32);
    let mapped_l = n_params + local_types.len() as u32;
    local_types.push(ValType::I64);
    let table_l = n_params + local_types.len() as u32;
    local_types.push(ValType::I32);
    let (ea32_l, pte_l, off_l) = if softmmu.is_some() {
        let a = n_params + local_types.len() as u32;
        local_types.push(ValType::I32);
        let b = n_params + local_types.len() as u32;
        local_types.push(ValType::I32);
        let c = n_params + local_types.len() as u32;
        local_types.push(ValType::I32);
        (a, b, c)
    } else {
        (0, 0, 0)
    };
    // #1627: the spill cursor saved across one call ([`emit_spill_push`]) — spill mode only.
    let spill_l = (!gc_reach.is_empty()).then(|| {
        local_types.push(ValType::I32);
        n_params + local_types.len() as u32 - 1
    });
    let freeze = if freezable {
        freeze::WasmFreezeCtx::new(m, func_idx, f, 0, all_types.clone())
    } else {
        None
    };
    let freeze_cur_l = freeze.is_some().then(|| {
        local_types.push(ValType::I32);
        n_params + local_types.len() as u32 - 1
    });

    let mut cx = FnCtx {
        local_of,
        block_starts,
        next_l,
        ea_l,
        fuel_l,
        atomic_addr_l,
        mapped_l,
        table_l,
        touches_mem: touches_memory_in(m, f, shared),
        spill_l,
        depth: 0,
        structure: None,
        shared,
        captured,
        pinned,
        ref_slots: ref_slots.to_vec(),
        ea32_l,
        pte_l,
        off_l,
        freeze,
        freeze_cur_l,
    };

    let mut code = Vec::new();
    // #1312: publish this frame's window base before anything reads or writes memory, so the global
    // every call site reloads from names *this* frame's window (see `emit_win_publish`).
    emit_win_publish(&mut code);
    emit_mem_state_load(&cx, &mut code);
    // Copy the Temen params into the entry block's param locals ($next defaults to 0 = entry).
    for (i, _) in f.params.iter().enumerate() {
        code.push(OP_LOCAL_GET);
        uleb(&mut code, 2 + i as u64);
        code.push(OP_LOCAL_SET);
        uleb(&mut code, cx.local_of[i] as u64);
    }

    emit_fuel_check(&mut cx, &mut code, Some(freeze::WasmFreezeSite::Entry));
    emit_fault_block_open(&cx, &mut code);

    // The blocks nest as structured control flow where they can; the dispatcher runs the rest.
    let n = f.blocks.len();
    let structured = if DISPATCHER_ONLY.get() {
        None
    } else {
        Structure::of(f)
    };
    let layout = match structured {
        Some((structure, layout)) => {
            cx.structure = Some(structure);
            layout
        }
        None => Layout::dispatcher(n),
    };
    for step in layout {
        match step {
            Layout::Loop | Layout::Block => {
                code.push(if step == Layout::Loop {
                    OP_LOOP
                } else {
                    OP_BLOCK
                });
                code.push(BLOCKTYPE_VOID);
                cx.depth += 1;
            }
            Layout::Dispatch => {
                code.push(OP_LOCAL_GET);
                uleb(&mut code, cx.next_l as u64);
                code.push(OP_BR_TABLE);
                uleb(&mut code, n as u64); // n labels + default
                for k in 0..n {
                    uleb(&mut code, k as u64); // depth k exits block k → lands at code_k
                }
                uleb(&mut code, (n - 1) as u64); // default: unreachable by construction
            }
            Layout::Code(k) => {
                let k = k as usize;
                let (lo, hi) = (cx.block_starts[k], cx.block_starts[k + 1]);
                emit_block_body(
                    m,
                    f,
                    &mut cx,
                    &mut code,
                    k,
                    &f.blocks[k],
                    &all_types[lo..hi],
                    wasm_of,
                    interp_leaf,
                    types,
                    table_size,
                    cross_module,
                    None, // monolithic emit: no block-group split
                    gc_reach,
                    softmmu.as_deref_mut(),
                    pic,
                )?;
            }
            Layout::End => {
                code.push(OP_END);
                cx.depth -= 1;
            }
        }
    }
    code.push(OP_UNREACHABLE); // every path returned / trapped / branched
    emit_fault_block_close(&cx, &mut code);
    code.push(OP_END); // function body end

    // Prepend the locals vector (grouped runs of one type).
    let mut body = Vec::new();
    let mut groups: Vec<(u32, u8)> = Vec::new();
    for t in &local_types {
        let byte = valtype_byte(*t)?;
        match groups.last_mut() {
            Some((count, b)) if *b == byte => *count += 1,
            _ => groups.push((1, byte)),
        }
    }
    uleb(&mut body, groups.len() as u64);
    for (count, byte) in groups {
        uleb(&mut body, count as u64);
        body.push(byte);
    }
    body.extend_from_slice(&code);
    Ok(body)
}

/// #1120 Slice 1 — emit **one block-group** of a split function as a wasm function body. Signature
/// `(win: i32, env: i32, entry: i32) -> f.results`: `entry` selects which of the group's inter-group
/// **entry** blocks to resume at; that block's params arrive in the env scratch. The body is an
/// **entry dispatch** (load the chosen entry block's params from scratch, set `$next`) followed by the
/// ordinary block-dispatch `loop` over *this group's* blocks (global block indices preserved). Same-group
/// edges branch through `$next`; inter-group edges are `return_call`s emitted by [`emit_block_body`] via
/// the `SplitCtx`. No function-entry fuel charge here — only the entry wrapper charges it once (the group
/// functions are reached by frame-reusing tail calls, which the oracle does not re-charge).
#[allow(clippy::too_many_arguments)]
fn emit_split_group(
    m: &Module,
    f: &Func,
    split: &SplitCtx,
    group_blocks: &[usize],
    entry_blocks: &[usize],
    wasm_of: &[Option<u32>],
    interp_leaf: &[bool],
    types: &[(Vec<u8>, Vec<u8>)],
    table_size: u32,
    shared: bool,
    gc_reach: &[bool],
    mut softmmu: Option<&mut softmmu::SoftMmuPool>,
) -> Result<Vec<u8>, Error> {
    let n_params = 3u32; // win, env, entry
    let nblocks = f.blocks.len();
    let group = split.block_group[group_blocks[0]];
    let Locals {
        types: all_types,
        block_starts,
        local_of,
        decl: mut local_types,
        captured,
        pinned,
    } = lay_out_locals(m, f, n_params, false, |b| split.block_group[b] == group)?;
    let next_l = n_params + local_types.len() as u32;
    local_types.push(ValType::I32);
    let ea_l = n_params + local_types.len() as u32;
    local_types.push(ValType::I64);
    let fuel_l = n_params + local_types.len() as u32;
    local_types.push(ValType::I64);
    let atomic_addr_l = n_params + local_types.len() as u32;
    local_types.push(ValType::I32);
    let mapped_l = n_params + local_types.len() as u32;
    local_types.push(ValType::I64);
    let table_l = n_params + local_types.len() as u32;
    local_types.push(ValType::I32);
    let (ea32_l, pte_l, off_l) = if softmmu.is_some() {
        let a = n_params + local_types.len() as u32;
        local_types.push(ValType::I32);
        let b = n_params + local_types.len() as u32;
        local_types.push(ValType::I32);
        let c = n_params + local_types.len() as u32;
        local_types.push(ValType::I32);
        (a, b, c)
    } else {
        (0, 0, 0)
    };
    // #1627: the spill cursor saved across one call ([`emit_spill_push`]) — spill mode only.
    let spill_l = (!gc_reach.is_empty()).then(|| {
        local_types.push(ValType::I32);
        n_params + local_types.len() as u32 - 1
    });

    let mut cx = FnCtx {
        local_of,
        block_starts,
        next_l,
        ea_l,
        fuel_l,
        atomic_addr_l,
        mapped_l,
        table_l,
        touches_mem: touches_memory_in(m, f, shared),
        spill_l,
        depth: 0,
        structure: None,
        shared,
        captured,
        pinned,
        ref_slots: Vec::new(),
        ea32_l,
        pte_l,
        off_l,
        freeze: None,
        freeze_cur_l: None,
    };

    let mut code = Vec::new();
    emit_win_publish(&mut code);
    emit_mem_state_load(&cx, &mut code);
    let e = entry_blocks.len();
    code.push(OP_BLOCK);
    code.push(BLOCKTYPE_VOID); // $sel
    for _ in 0..(e + 1) {
        code.push(OP_BLOCK);
        code.push(BLOCKTYPE_VOID); // e entry arms + 1 trap default
    }
    code.push(OP_LOCAL_GET);
    uleb(&mut code, 2); // entry ordinal
    code.push(OP_BR_TABLE);
    uleb(&mut code, e as u64);
    for j in 0..e {
        uleb(&mut code, j as u64);
    }
    uleb(&mut code, e as u64); // default → the trap arm
    let mut open = e + 2;
    for &eb in entry_blocks {
        code.push(OP_END); // close this arm's block
        open -= 1;
        let params = f.params_of(&f.blocks[eb]);
        let eb_start = cx.block_starts[eb];
        for (i, pty) in params.iter().enumerate() {
            code.push(OP_LOCAL_GET);
            uleb(&mut code, 1); // env
            code.push(OP_I32_CONST);
            sleb32(&mut code, (GROUP_SCRATCH_OFF + slot_off(params, i)) as i32);
            code.push(0x6a); // i32.add
            emit_slot_load(&mut code, *pty);
            code.push(OP_LOCAL_SET);
            uleb(&mut code, cx.local_of[eb_start + i] as u64);
        }
        code.push(OP_I32_CONST);
        sleb32(&mut code, eb as i32);
        code.push(OP_LOCAL_SET);
        uleb(&mut code, cx.next_l as u64); // $next = this entry block (global index)
        code.push(OP_BR);
        uleb(&mut code, (open - 1) as u64); // br $sel
    }
    code.push(OP_END); // close the trap default block
    code.push(OP_UNREACHABLE); // invalid entry ordinal — never reached (host/emit always pass a valid one)
    code.push(OP_END); // close $sel — control resumes here (main loop below)

    let g = group_blocks.len();
    let mut arm_of = vec![g as u64; nblocks];
    for (p, &gb) in group_blocks.iter().enumerate() {
        arm_of[gb] = p as u64;
    }
    cx.depth = 0;
    emit_fault_block_open(&cx, &mut code);
    code.push(OP_LOOP);
    code.push(BLOCKTYPE_VOID);
    cx.depth += 1;
    for _ in 0..(g + 1) {
        code.push(OP_BLOCK);
        code.push(BLOCKTYPE_VOID); // g arms + 1 trap default
        cx.depth += 1;
    }
    code.push(OP_LOCAL_GET);
    uleb(&mut code, cx.next_l as u64);
    code.push(OP_BR_TABLE);
    uleb(&mut code, nblocks as u64);
    for &a in &arm_of {
        uleb(&mut code, a);
    }
    uleb(&mut code, g as u64); // default → trap arm
    for &gb in group_blocks {
        code.push(OP_END);
        cx.depth -= 1;
        let (lo, hi) = (cx.block_starts[gb], cx.block_starts[gb + 1]);
        emit_block_body(
            m,
            f,
            &mut cx,
            &mut code,
            gb,
            &f.blocks[gb],
            &all_types[lo..hi],
            wasm_of,
            interp_leaf,
            types,
            table_size,
            &[],
            Some(split),
            gc_reach,
            softmmu.as_deref_mut(),
            None,
        )?;
    }
    code.push(OP_END); // close the trap default arm
    cx.depth -= 1;
    code.push(OP_UNREACHABLE); // $next never names a non-group block
    code.push(OP_END); // close the loop
    cx.depth -= 1;
    code.push(OP_UNREACHABLE);
    emit_fault_block_close(&cx, &mut code);
    code.push(OP_END); // function body end

    let mut body = Vec::new();
    let mut groups: Vec<(u32, u8)> = Vec::new();
    for t in &local_types {
        let byte = valtype_byte(*t)?;
        match groups.last_mut() {
            Some((count, b)) if *b == byte => *count += 1,
            _ => groups.push((1, byte)),
        }
    }
    uleb(&mut body, groups.len() as u64);
    for (count, byte) in groups {
        uleb(&mut body, count as u64);
        body.push(byte);
    }
    body.extend_from_slice(&code);
    Ok(body)
}

/// #1120 Slice 1 — the tiny **entry wrapper** for a split function: it keeps the real exported
/// signature `(win, env, ...params) -> results`, charges the one function-entry fuel unit (as the
/// monolithic emit does), marshals the function's params into the env scratch as block 0's params, then
/// frame-reuses into the first group with a `return_call`. Everything after runs on the group functions.
fn emit_split_wrapper(f: &Func, entry_ord0: u32, group0_widx: u32) -> Result<Vec<u8>, Error> {
    let n_params = 2 + f.params.len() as u32;
    let fuel_l = n_params; // one i64 fuel local
    let mut cx = FnCtx {
        local_of: Vec::new(),
        block_starts: Vec::new(),
        next_l: 0,
        ea_l: 0,
        fuel_l,
        atomic_addr_l: 0,
        mapped_l: 0,
        table_l: 0,
        touches_mem: false,
        spill_l: None,
        depth: 0,
        structure: None,
        shared: false, // the wrapper only marshals params
        captured: Captured::default(),
        pinned: Vec::new(),
        ref_slots: Vec::new(),
        ea32_l: 0,
        pte_l: 0,
        off_l: 0,
        freeze: None,
        freeze_cur_l: None,
    };
    let mut code = Vec::new();
    emit_fuel_check(&mut cx, &mut code, None); // the single function-entry safepoint
    for (i, pty) in f.params.iter().enumerate() {
        code.push(OP_LOCAL_GET);
        uleb(&mut code, 1); // env
        code.push(OP_I32_CONST);
        sleb32(
            &mut code,
            (GROUP_SCRATCH_OFF + slot_off(&f.params, i)) as i32,
        );
        code.push(0x6a); // i32.add
        code.push(OP_LOCAL_GET);
        uleb(&mut code, 2 + i as u64); // the i-th Temen param
        emit_slot_store(&mut code, *pty);
    }
    code.push(OP_LOCAL_GET);
    uleb(&mut code, 0); // win
    code.push(OP_LOCAL_GET);
    uleb(&mut code, 1); // env
    code.push(OP_I32_CONST);
    sleb32(&mut code, entry_ord0 as i32);
    code.push(OP_RETURN_CALL);
    uleb(&mut code, group0_widx as u64);
    code.push(OP_END);
    let mut body = Vec::new();
    uleb(&mut body, 1); // one local group
    uleb(&mut body, 1); // count 1
    body.push(0x7e); // i64 (fuel)
    body.extend_from_slice(&code);
    Ok(body)
}

/// The block targets of a terminator (successor block indices) — for the split's cross-group edge scan.
fn term_targets(f: &Func, t: &Terminator) -> Vec<u32> {
    match t {
        Terminator::Br { target, .. } => vec![*target],
        Terminator::BrIf {
            then_blk, else_blk, ..
        } => vec![*then_blk, *else_blk],
        Terminator::BrTable {
            targets, default, ..
        } => f
            .edges(*targets)
            .iter()
            .map(|(t, _)| *t)
            .chain(core::iter::once(default.0))
            .collect(),
        _ => Vec::new(),
    }
}

/// #1120 Slice 2b — a validated plan to split one emitted function into K block-group wasm functions
/// inside a larger module. Built by [`plan_fn_split`]; consumed by [`emit_module`], which emits the
/// function's normal slot as the wrapper and appends the K group functions after all other functions.
struct FnSplit {
    /// Which emitted function this splits.
    fi: usize,
    /// The function the wrapper and the groups emit: its [`split_form`].
    func: Func,
    /// Per-block group id.
    block_group: Vec<usize>,
    /// Group id → its blocks (global indices).
    group_blocks: Vec<Vec<usize>>,
    /// Group id → its inter-group entry blocks, in ordinal order.
    entry_blocks: Vec<Vec<usize>>,
    /// Per-block entry ordinal within its group (meaningful for entry blocks).
    entry_ordinal: Vec<u32>,
    /// Group id → its wasm function index.
    group_widx: Vec<u32>,
    /// The group functions' shared type-section index (filled in by [`emit_module`]).
    group_type: u32,
}

/// `f` as a split emits it: in block-local form (#2454, #3496). A split function's groups share no
/// locals, and an edge into another group carries only its target's params (through the env
/// scratch), so any cross-block value has to travel as a param.
fn split_form(m: &Module, f: &Func) -> Result<Func, Error> {
    let mut f = f.clone();
    let fn_results: Vec<usize> = m.funcs.iter().map(|ff| ff.results.len()).collect();
    if f.has_cross_block_uses(&fn_results, &m.imports, &m.types) {
        let tys = func_value_types(m, &f)?;
        f.localize(&tys, &fn_results, &m.imports, &m.types);
    }
    Ok(f)
}

/// Validate a per-block group assignment and derive the [`FnSplit`], or return `None` to **decline**
/// (the caller then emits the function whole — always correct, just no tier-up win for it). Declines on:
/// fewer than 2 groups, a length mismatch, an out-of-range group id, an empty group, or an inter-group
/// entry block whose params exceed the env scratch (the split ABI marshals them there). `group_base` is
/// the wasm index assigned to this function's first group function.
fn plan_fn_split(fi: usize, f: Func, block_group: &[usize], group_base: u32) -> Option<FnSplit> {
    let n = f.blocks.len();
    if block_group.len() != n {
        return None;
    }
    let k = block_group
        .iter()
        .copied()
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    if k < 2 {
        return None; // nothing to split
    }
    let mut group_blocks = vec![Vec::new(); k];
    for (i, &g) in block_group.iter().enumerate() {
        if g >= k {
            return None;
        }
        group_blocks[g].push(i);
    }
    if group_blocks.iter().any(|g| g.is_empty()) {
        return None;
    }
    let mut is_entry = vec![false; n];
    is_entry[0] = true; // the function entry
    for b in 0..n {
        for t in term_targets(&f, &f.blocks[b].term) {
            if block_group[t as usize] != block_group[b] {
                is_entry[t as usize] = true;
            }
        }
    }
    let mut entry_ordinal = vec![0u32; n];
    let mut entry_blocks = vec![Vec::new(); k];
    for (b, &entry) in is_entry.iter().enumerate() {
        if entry {
            if slot_count(f.params_of(&f.blocks[b])) > GROUP_SCRATCH_SLOTS as u64 {
                return None;
            }
            let g = block_group[b];
            entry_ordinal[b] = entry_blocks[g].len() as u32;
            entry_blocks[g].push(b);
        }
    }
    let group_widx = (0..k).map(|g| group_base + g as u32).collect();
    Some(FnSplit {
        fi,
        func: f,
        block_group: block_group.to_vec(),
        group_blocks,
        entry_blocks,
        entry_ordinal,
        group_widx,
        group_type: 0,
    })
}

/// #1120 Slice 1/2a — emit a **standalone whole-program module** in which the one function `m.funcs[fidx]`
/// is split into `group_count` block-group wasm functions (plus an entry wrapper), while **every other
/// function emits monolithically**. Cross-function `Call`s work in both directions: a call *into* the split
/// function targets its wrapper (a direct wasm call at the function's normal index), and a call *out of*
/// its group bodies is an ordinary direct wasm call — the split changes only the intra-function edges.
///
/// The correctness vehicle for the split ABI: a differential test runs it against the interpreter oracle
/// (INVARIANTS.md #9). Restricted to direct calls only — no `call_indirect`/import/cap/tail calls (those
/// need the shared table / cross-tier servicing this standalone assembler doesn't wire) and no page ops.
/// Imports `env.memory`/`env.trap`/`env.call_interp` (the last unused); exports every `f{j}` and `fuel`.
pub fn compile_split_fn(
    m: &Module,
    fidx: usize,
    group_count: usize,
    shared_memory: bool,
) -> Result<Vec<u8>, Error> {
    let f = &split_form(m, &m.funcs[fidx])?;
    let a = analyze(m);
    if !a.in_subset.iter().all(|&s| s) {
        return Err(Error::Unsupported(
            "a function is outside the integer subset",
        ));
    }
    // Restrict to direct-call compute: no indirect/import/cap/tail calls (no table / cross-tier here),
    // no page ops. Plain `Call`, memory, and all control flow are fine — in every function.
    for func in &m.funcs {
        for inst in func.iter_insts() {
            if matches!(
                inst,
                Inst::CallIndirect { .. }
                    | Inst::CallImport { .. }
                    | Inst::CapCall { .. }
                    | Inst::CallSym { .. }
                    | Inst::RefFunc { .. }
            ) {
                return Err(Error::Unsupported("split-fn: only direct calls"));
            }
        }
        for b in &func.blocks {
            if matches!(
                b.term,
                Terminator::ReturnCall { .. } | Terminator::ReturnCallIndirect { .. }
            ) {
                return Err(Error::Unsupported("split-fn: no tail calls"));
            }
        }
    }
    let n = f.blocks.len();
    let k = group_count.clamp(1, n);
    // Contiguous, count-balanced groups: block i → group `i * k / n`.
    let block_group: Vec<usize> = (0..n).map(|i| i * k / n).collect();
    let mut group_blocks: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (i, &g) in block_group.iter().enumerate() {
        group_blocks[g].push(i);
    }
    if group_blocks.iter().any(|g| g.is_empty()) {
        return Err(Error::Unsupported("split produced an empty group"));
    }
    // Entry blocks: block 0 (the function entry) plus every cross-group edge target.
    let mut is_entry = vec![false; n];
    is_entry[0] = true;
    for b in 0..n {
        for t in term_targets(f, &f.blocks[b].term) {
            if block_group[t as usize] != block_group[b] {
                is_entry[t as usize] = true;
            }
        }
    }
    let mut entry_ordinal = vec![0u32; n];
    let mut entry_blocks: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (b, &entry) in is_entry.iter().enumerate() {
        if entry {
            let g = block_group[b];
            entry_ordinal[b] = entry_blocks[g].len() as u32;
            entry_blocks[g].push(b);
            // Every entry block's params ride the group-edge scratch — decline if any exceeds its capacity.
            if slot_count(f.params_of(&f.blocks[b])) > GROUP_SCRATCH_SLOTS as u64 {
                return Err(Error::Unsupported(
                    "entry block params exceed the group-edge scratch",
                ));
            }
        }
    }
    // wasm func indices: env.trap=0, env.call_interp=1, functions f{j}=2+j, group functions=2+n_funcs..,
    // followed by optional SoftMMU helpers.
    let n_funcs = m.funcs.len();
    let wasm_of: Vec<Option<u32>> = (0..n_funcs).map(|j| Some(2 + j as u32)).collect();
    let group_base = 2 + n_funcs as u32;
    let group_widx: Vec<u32> = (0..k).map(|g| group_base + g as u32).collect();
    let split = SplitCtx {
        block_group: &block_group,
        group_widx: &group_widx,
        entry_ordinal: &entry_ordinal,
    };

    let mapped: u64 = match &m.memory {
        Some(mc) => 1u64 << mc.size_log2,
        None => 0,
    };
    let interp_leaf = vec![false; n_funcs];

    // Types: t0 trap (i32)->(), t1 call_interp (i32,i32)->(), then each function's env-prepended sig
    // (deduped), then the group sig `(win,env,entry) -> f.results`, then SoftMMU helper sigs.
    let mut types: Vec<(Vec<u8>, Vec<u8>)> = vec![(vec![0x7f], vec![]), (vec![0x7f, 0x7f], vec![])];
    let mut fn_type_idx: Vec<u32> = Vec::with_capacity(n_funcs);
    for func in &m.funcs {
        let mut params = vec![0x7f, 0x7f];
        for p in &func.params {
            params.push(valtype_byte(*p)?);
        }
        let mut res = Vec::new();
        for r in &func.results {
            res.push(valtype_byte(*r)?);
        }
        let key = (params, res);
        let idx = match types.iter().position(|t| *t == key) {
            Some(i) => i as u32,
            None => {
                types.push(key);
                (types.len() - 1) as u32
            }
        };
        fn_type_idx.push(idx);
    }
    let mut gres = Vec::new();
    for r in &f.results {
        gres.push(valtype_byte(*r)?);
    }
    let gkey = (vec![0x7f, 0x7f, 0x7f], gres);
    let group_type = match types.iter().position(|t| *t == gkey) {
        Some(i) => i as u32,
        None => {
            types.push(gkey);
            (types.len() - 1) as u32
        }
    };

    let mut softmmu_pool = m.funcs.iter().any(touches_memory).then(|| {
        let next_widx = group_base + k as u32;
        softmmu::SoftMmuPool::new(
            &mut types,
            next_widx,
            default_softmmu_page_log2(),
            false,
            false,
        )
    });

    // Bodies in wasm-index order: one per function (`fidx` is its wrapper), then the k group functions,
    // then the lazily-emitted SoftMMU helper functions.
    let mut bodies: Vec<Vec<u8>> = Vec::with_capacity(n_funcs + k + 12);
    for (j, func) in m.funcs.iter().enumerate() {
        if j == fidx {
            bodies.push(emit_split_wrapper(
                f,
                entry_ordinal[0],
                group_widx[block_group[0]],
            )?);
        } else {
            bodies.push(emit_func(
                m,
                j as u32,
                func,
                &wasm_of,
                &interp_leaf,
                &types,
                1,
                shared_memory,
                &[],
                &[],
                &[],
                softmmu_pool.as_mut(),
                None,
                false,
            )?);
        }
    }
    for g in 0..k {
        bodies.push(emit_split_group(
            m,
            f,
            &split,
            &group_blocks[g],
            &entry_blocks[g],
            &wasm_of,
            &interp_leaf,
            &types,
            1,
            shared_memory,
            &[],
            softmmu_pool.as_mut(),
        )?);
    }
    let (extra_type_idx, extra_bodies) =
        softmmu_pool.map_or_else(Default::default, |p| p.into_parts());
    bodies.extend(extra_bodies);

    // ---- assemble the module ----
    let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

    // Type section (1).
    let mut sec = Vec::new();
    uleb(&mut sec, types.len() as u64);
    for (params, res) in &types {
        sec.push(0x60);
        uleb(&mut sec, params.len() as u64);
        sec.extend_from_slice(params);
        uleb(&mut sec, res.len() as u64);
        sec.extend_from_slice(res);
    }
    section(&mut out, 1, &sec);

    // Import section (2): env.memory, env.trap (t0), env.call_interp (t1).
    let mut sec = Vec::new();
    uleb(&mut sec, 3);
    import_name(&mut sec, "env", "memory");
    sec.push(0x02); // memory
    if shared_memory {
        sec.push(0x03);
        uleb(&mut sec, 0);
        uleb(&mut sec, 65536);
    } else {
        sec.push(0x00);
        uleb(&mut sec, 0);
    }
    import_name(&mut sec, "env", "trap");
    sec.push(0x00);
    uleb(&mut sec, 0);
    import_name(&mut sec, "env", "call_interp");
    sec.push(0x00);
    uleb(&mut sec, 1);
    section(&mut out, 2, &sec);

    // Function section (3): each function's type, then the k group functions, then SoftMMU helpers.
    let mut sec = Vec::new();
    uleb(&mut sec, (n_funcs + k + extra_type_idx.len()) as u64);
    for &ti in &fn_type_idx {
        uleb(&mut sec, ti as u64);
    }
    for _ in 0..k {
        uleb(&mut sec, group_type as u64);
    }
    for &ti in &extra_type_idx {
        uleb(&mut sec, ti as u64);
    }
    section(&mut out, 3, &sec);

    // Global section (6): fuel (0), mapped (1), win (2), pagestate (3).
    let mut sec = Vec::new();
    uleb(&mut sec, 4);
    sec.push(0x7e);
    sec.push(0x01);
    sec.push(OP_I64_CONST);
    sleb64(&mut sec, FUEL_DEFAULT);
    sec.push(OP_END);
    sec.push(0x7e);
    sec.push(0x01);
    sec.push(OP_I64_CONST);
    sleb64(&mut sec, mapped as i64);
    sec.push(OP_END);
    sec.push(0x7f);
    sec.push(0x01);
    sec.push(OP_I32_CONST);
    sleb32(&mut sec, 0);
    sec.push(OP_END);
    sec.push(0x7f);
    sec.push(0x01);
    sec.push(OP_I32_CONST);
    sleb32(&mut sec, 0);
    sec.push(OP_END);
    section(&mut out, 6, &sec);

    // Export section (7): every `f{j}`, plus fuel, mapped, win, pagestate.
    let mut sec = Vec::new();
    uleb(&mut sec, (n_funcs + 4) as u64);
    for (j, w) in wasm_of.iter().enumerate() {
        let name = format!("f{j}");
        uleb(&mut sec, name.len() as u64);
        sec.extend_from_slice(name.as_bytes());
        sec.push(0x00);
        uleb(&mut sec, w.unwrap() as u64);
    }
    for (name, idx) in [
        ("fuel", FUEL_GLOBAL_IDX),
        ("mapped", MAPPED_GLOBAL_IDX),
        ("win", WIN_GLOBAL_IDX),
        ("pagestate", PAGESTATE_GLOBAL_IDX),
    ] {
        uleb(&mut sec, name.len() as u64);
        sec.extend_from_slice(name.as_bytes());
        sec.push(0x03); // global export kind
        uleb(&mut sec, idx as u64);
    }
    section(&mut out, 7, &sec);

    code_section(&mut out, bodies);

    Ok(out)
}

/// #1312 — **publish** this frame's `win` parameter to [`WIN_GLOBAL_IDX`]. Emitted once at the top of
/// every function body, before any access or call, so the global always names the window the current
/// frame runs over. Two consequences:
///
/// * a host with a **fixed** window never writes the global and still sees it correct (each entry
///   restores it), so this is behavior-neutral for every existing driver; and
/// * a callee entered with a different window (the per-event `win` of a §14 confined child) publishes
///   *its* window, and the caller restores its own on return via [`emit_after_call`].
fn emit_win_publish(code: &mut Vec<u8>) {
    code.push(OP_LOCAL_GET);
    uleb(code, 0); // win
    code.push(0x24); // global.set
    uleb(code, WIN_GLOBAL_IDX as u64);
}

/// What to re-read after a call that can run guest code. The callee (or a cross-tier bounce inside
/// it) may have `vm_map`-grown the window, and the host publishes what changed into the globals
/// before returning:
/// * `win` (local 0), from [`WIN_GLOBAL_IDX`] (#1312): a growing backing may relocate;
/// * the live window size and the page-state table's base, into the locals the access checks read
///   ([`emit_mem_state_load`], #2117).
///
/// Only after calls — the host writes the globals only while a call is out, so between calls the
/// locals and the globals agree.
fn emit_after_call(cx: &FnCtx, code: &mut Vec<u8>) {
    code.push(0x23); // global.get
    uleb(code, WIN_GLOBAL_IDX as u64);
    code.push(OP_LOCAL_SET);
    uleb(code, 0); // win
    emit_mem_state_load(cx, code);
}

/// #2117 — load the live window size ([`MAPPED_GLOBAL_IDX`]) and, under the page check, the
/// page-state table's base ([`PAGESTATE_GLOBAL_IDX`]) into the locals every access check reads
/// ([`FnCtx::mapped_l`], [`FnCtx::table_l`]). At function entry and after every call; nothing for a
/// function that never touches memory.
fn emit_mem_state_load(cx: &FnCtx, code: &mut Vec<u8>) {
    if !cx.touches_mem {
        return;
    }
    code.push(0x23); // global.get
    uleb(code, MAPPED_GLOBAL_IDX as u64);
    code.push(OP_LOCAL_SET);
    uleb(code, cx.mapped_l as u64);
    code.push(0x23); // global.get
    uleb(code, PAGESTATE_GLOBAL_IDX as u64);
    code.push(OP_LOCAL_SET);
    uleb(code, cx.table_l as u64);
}

/// Whether any instruction of `f` reads or writes the window through a confined access, i.e. whether
/// its checks read [`FnCtx::mapped_l`]/[`FnCtx::table_l`]. The access lowerings `debug_assert` it, so
/// a lowering that confines an instruction kind missing here fails in tests rather than reading an
/// unloaded local (which would trap every access: `mapped_l` reads 0).
fn touches_memory(f: &Func) -> bool {
    f.iter_insts().any(|i| {
        matches!(
            i,
            Inst::Load { .. }
                | Inst::Store { .. }
                | Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCmpxchg { .. }
                | Inst::MemCopy { .. }
                | Inst::MemFill { .. }
        )
    })
}

/// `#3482`: Recognizes the 1-instruction `MemoryWait` wrapper produced by [`outline_cap_calls`]
/// (`(addr: i64, expected: ty, timeout: i64) -> i32`) so shared-memory Worker emitters can inline
/// the uncontended `WAIT_NOT_EQUAL` / `timeout == 0` fast-path via hardware atomic loads before
/// bouncing to the host `WaitIndex`.
fn outlined_memory_wait_ty(f: &Func) -> Option<IntTy> {
    if f.results.as_slice() != [ValType::I32] || f.blocks.len() != 1 {
        return None;
    }
    let b = &f.blocks[0];
    let insts = f.insts_of(b);
    if insts.len() != 1 {
        return None;
    }
    let Inst::MemoryWait {
        ty,
        addr: 0,
        expected: 1,
        timeout: 2,
    } = insts[0]
    else {
        return None;
    };
    if f.params.as_slice() != [ValType::I64, ty.val(), ValType::I64] {
        return None;
    }
    match b.term {
        Terminator::Return(vals) if f.vals(vals) == [3] => Some(ty),
        _ => None,
    }
}

/// Like [`touches_memory`], also counting shared-memory calls to outlined `MemoryWait` wrappers
/// whose inline uncontended fast-path translates `addr` through SoftMMU (`#3482`).
fn touches_memory_in(m: &Module, f: &Func, shared: bool) -> bool {
    if touches_memory(f) {
        return true;
    }
    if !shared {
        return false;
    }
    f.iter_insts().any(|i| {
        matches!(
            i,
            Inst::Call { func, .. }
                if m.funcs
                    .get(*func as usize)
                    .is_some_and(|callee| outlined_memory_wait_ty(callee).is_some())
        )
    })
}

/// Debit one fuel unit from the fuel counter global and trap `TRAP_OUT_OF_FUEL` when it goes negative
/// (unless the host's `env.trap` refilled the counter — see the body).
/// Emitted at the IR-anchored safepoints — once at function entry and once per taken back-edge
/// (`emit_edge`), matching the tree-walk/bytecode/Cranelift oracle exactly (INVARIANTS.md #9), so a run
/// traps `OutOfFuel` at the identical safepoint for any budget.
fn emit_fuel_check(
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    freeze_site: Option<freeze::WasmFreezeSite<'_>>,
) {
    // global.get FUEL; i64.const 1; i64.sub; tee $fuel; global.set FUEL — the counter lives in a
    // mutable global no guest memory store can alias, so V8 register-allocates it.
    code.push(0x23); // global.get
    uleb(code, FUEL_GLOBAL_IDX as u64);
    code.push(OP_I64_CONST);
    sleb64(code, 1);
    code.push(0x7d); // i64.sub
    code.push(OP_LOCAL_TEE);
    uleb(code, cx.fuel_l as u64);
    code.push(0x24); // global.set
    uleb(code, FUEL_GLOBAL_IDX as u64);
    code.push(OP_LOCAL_GET);
    uleb(code, cx.fuel_l as u64);
    code.push(OP_I64_CONST);
    sleb64(code, 0);
    code.push(0x53); // i64.lt_s
    code.push(OP_IF);
    code.push(BLOCKTYPE_VOID);
    cx.depth += 1;
    // #1954: `env.trap(OUT_OF_FUEL)`, then abort only if the counter is *still* negative. A host
    // that only records the code (every host but one) traps exactly where it always did; a host
    // that suspends emitted frames (JSPI) may instead give its embedder a turn inside the call and
    // refill the `"fuel"` export before returning, and the frame runs on — the budget checkpoint
    // that lets a leaf which never parks still pause.
    code.push(OP_I32_CONST);
    sleb32(code, TRAP_OUT_OF_FUEL);
    code.push(OP_CALL);
    uleb(code, 0); // func 0 = the env.trap import

    // #3547: if the host armed cooperative freeze unwind inside `env.trap(OUT_OF_FUEL)`, serialize
    // this frame's canonical live SSA values into the freeze buffer and return dummy zeroes up the
    // stack while leaving `fuel < 0` so callers unwind too.
    if let Some(site) = freeze_site {
        if cx.freeze.is_some() {
            code.push(OP_LOCAL_GET);
            uleb(code, 1); // env
            code.push(0x28); // i32.load
            uleb(code, 2);
            uleb(code, ENV_FREEZE_STATE_OFF as u64);
            code.push(OP_I32_CONST);
            sleb32(code, freeze::FREEZE_STATE_UNWINDING);
            code.push(0x46); // i32.eq
            code.push(OP_IF);
            code.push(BLOCKTYPE_VOID);
            cx.depth += 1;
            freeze::emit_freeze_capture_and_return(cx, code, site);
            code.push(OP_END);
            cx.depth -= 1;
        }
    }

    // #2117: the host had a turn, so the access checks re-read the live size and table it may have
    // republished. Not `win`: no guest code of this process ran (a leaf has no threads), and the split
    // wrapper never published its own `win`, so the global could name another frame's window.
    emit_mem_state_load(cx, code);
    code.push(0x23); // global.get
    uleb(code, FUEL_GLOBAL_IDX as u64);
    code.push(OP_I64_CONST);
    sleb64(code, 0);
    code.push(0x53); // i64.lt_s
    code.push(OP_IF);
    code.push(BLOCKTYPE_VOID);
    code.push(OP_UNREACHABLE);
    code.push(OP_END);
    code.push(OP_END);
    cx.depth -= 1;
}

/// `call env.trap(code); unreachable` — the host records the Temen trap kind, the `unreachable`
/// aborts execution.
fn emit_trap(code: &mut Vec<u8>, trap_code: i32) {
    code.push(OP_I32_CONST);
    sleb32(code, trap_code);
    code.push(OP_CALL);
    uleb(code, 0); // func 0 = the env.trap import
    code.push(OP_UNREACHABLE);
}

/// Translate a naturally-aligned §12 atomic effective address through SoftMMU, leaving its
/// confined 32-bit physical linear-memory address on the wasm stack.
///
/// Natural alignment (`eff % width == 0`, with `width` 4 or 8) guarantees the access cannot cross
/// a page boundary.
fn emit_softmmu_atomic_addr(
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    addr_local: u32,
    offset: u64,
    width: u64,
    write: bool,
    helpers: &softmmu::SoftMmuPool,
) {
    debug_assert!(
        cx.touches_mem,
        "`touches_memory` misses a confined instruction"
    );
    softmmu::emit_softmmu_translate_prefix(
        cx, code, addr_local, offset, width, true, write, helpers,
    );
    if write {
        softmmu::emit_softmmu_mark_dirty_inline(cx, code, helpers);
    }
    softmmu::emit_softmmu_paddr(cx, code, helpers);
}

/// Consume an i32 condition and trap `MemoryFault` when it is non-zero: branch out to the function's
/// fault block ([`emit_fault_block_open`]), which encloses every label `cx.depth` counts.
fn emit_trap_if(cx: &FnCtx, code: &mut Vec<u8>) {
    debug_assert!(
        cx.touches_mem,
        "a memory check in a function with no fault block"
    );
    code.push(OP_BR_IF);
    uleb(code, cx.depth as u64);
}

/// #2134 — open the **fault block** of a function that touches memory. Every confinement check in
/// the body traps by branching out of it ([`emit_trap_if`]) to the one `env.trap(MemoryFault)` after
/// it ([`emit_fault_block_close`]), so a check is a `br_if` rather than an `if` arm around a call of
/// its own. Those calls never ran unless the guest faulted, but V8 compiled each one: dropping them
/// made nimony's `hexer d` 28% faster in Chromium. Opened where `cx.depth` is 0 and never counted in
/// it, so from depth `d` the block is label `d`.
fn emit_fault_block_open(cx: &FnCtx, code: &mut Vec<u8>) {
    debug_assert_eq!(cx.depth, 0);
    if cx.touches_mem {
        code.push(OP_BLOCK);
        code.push(BLOCKTYPE_VOID);
    }
}

/// Close [`emit_fault_block_open`]'s block and trap `MemoryFault` after it. The body inside ends
/// in `unreachable`, so only a check's branch reaches this point.
///
/// #2126 — the trap first records the faulting address in the env cell ([`ENV_FAULT_OFF`]): every
/// check leaves it in `ea_l` before it branches — an access's first byte `addr + offset` (wrapping),
/// a span's base, or `-1` for a misaligned atomic — the address the oracle records for the same
/// fault (`Mem::peek_fault_rel`). The checks themselves stay a `br_if` each.
fn emit_fault_block_close(cx: &FnCtx, code: &mut Vec<u8>) {
    debug_assert_eq!(cx.depth, 0);
    if cx.touches_mem {
        code.push(OP_END);
        code.push(OP_LOCAL_GET);
        uleb(code, 1); // env
        code.push(OP_LOCAL_GET);
        uleb(code, cx.ea_l as u64);
        code.push(0x37); // i64.store
        uleb(code, 3); // align 8
        uleb(code, ENV_FAULT_OFF as u64);
        emit_trap(code, TRAP_MEMORY_FAULT);
    }
}

/// Trap `MemoryFault` when the effective address (`ea_l`) is not a multiple of `width` (a power of
/// two) — the natural-alignment requirement §12 atomics carry (the interpreter's `check_align`).
/// The oracle records no address for it, so the arm sets `ea_l` to `-1` before it branches to the
/// fault block (#2126); only atomics carry this check.
fn emit_align_trap(cx: &mut FnCtx, code: &mut Vec<u8>, width: u64) {
    code.push(OP_LOCAL_GET);
    uleb(code, cx.ea_l as u64);
    code.push(OP_I64_CONST);
    sleb64(code, (width - 1) as i64);
    code.push(0x83); // i64.and
    code.push(OP_I64_CONST);
    sleb64(code, 0);
    code.push(0x52); // i64.ne → misaligned?
    code.push(OP_IF);
    code.push(BLOCKTYPE_VOID);
    cx.depth += 1;
    code.push(OP_I64_CONST);
    sleb64(code, -1);
    code.push(OP_LOCAL_SET);
    uleb(code, cx.ea_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, 1);
    emit_trap_if(cx, code);
    code.push(OP_END);
    cx.depth -= 1;
}

/// Push branch args onto the operand stack, then pop them into the target block's param locals in
/// reverse — stack copies make a param-permuting self-branch safe.
/// #1120 Slice 1 — the plan for emitting **one** Temen function as K wasm functions (block groups). A
/// group carries a subset of the function's blocks; every block keeps its **global** index (so `$next`,
/// `local_of`, and the oracle's back-edge fuel rule are all unchanged within a group). A control-flow
/// edge to a block in a *sibling* group can't use `$next` (different wasm function), so it is a
/// frame-reusing **`return_call`** to that group's wasm function, passing the target's block params
/// through the env scratch (the existing cross-tier marshal ABI) and its entry ordinal as the `entry`
/// arg. `Return`/`ReturnCall`/`CallIndirect` terminators are unaffected (they already leave the frame).
///
/// The split is invisible to the interpreter oracle (it runs the original one function) and to the
/// confinement lowering (each block emits the identical masked accesses), so correctness is exactly the
/// existing interpreter-vs-emitted differential (INVARIANTS.md #9), and the mask stays constant (I2).
struct SplitCtx<'a> {
    /// Temen block index → its group id.
    block_group: &'a [usize],
    /// Group id → that group's wasm function index (the `return_call` target for inter-group edges).
    group_widx: &'a [u32],
    /// Temen block index → its ordinal among its group's inter-group **entry** blocks (the `entry` arg
    /// a `return_call` passes, which the callee group's entry dispatch turns back into a `$next`).
    entry_ordinal: &'a [u32],
}

/// Emit an inter-group control-flow edge: marshal the target block's params into the env scratch, then
/// `return_call` the target's group function `(win, env, entry_ordinal)`. Mirrors [`emit_edge`]'s
/// back-edge fuel charge (same oracle rule, same global indices) so fuel parity holds across the cut.
fn emit_xgroup_edge(
    f: &Func,
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    split: &SplitCtx,
    from_block: usize,
    target: u32,
    args: &[temen_ir::ValIdx],
) {
    if (target as usize) <= from_block {
        emit_fuel_check(cx, code, None);
    }
    let tparams = f.params_of(&f.blocks[target as usize]);
    for (i, a) in args.iter().enumerate() {
        code.push(OP_LOCAL_GET);
        uleb(code, 1); // env
        code.push(OP_I32_CONST);
        sleb32(code, (GROUP_SCRATCH_OFF + slot_off(tparams, i)) as i32);
        code.push(0x6a); // i32.add → group-scratch slot addr
        code.push(OP_LOCAL_GET);
        uleb(code, cx.local_of[*a as usize] as u64);
        emit_slot_store(code, tparams[i]);
    }
    code.push(OP_LOCAL_GET);
    uleb(code, 0); // win
    code.push(OP_LOCAL_GET);
    uleb(code, 1); // env
    code.push(OP_I32_CONST);
    sleb32(code, split.entry_ordinal[target as usize] as i32);
    code.push(OP_RETURN_CALL);
    uleb(
        code,
        split.group_widx[split.block_group[target as usize]] as u64,
    );
}

/// An edge that leaves `from_block`'s group (split functions only) is an inter-group `return_call`
/// ([`emit_xgroup_edge`]); any other is an ordinary [`emit_edge`].
fn emit_edge_maybe_xgroup(
    f: &Func,
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    split: Option<&SplitCtx>,
    from_block: usize,
    target: u32,
    args: &[temen_ir::ValIdx],
) {
    match split {
        Some(sp) if sp.block_group[target as usize] != sp.block_group[from_block] => {
            emit_xgroup_edge(f, cx, code, sp, from_block, target, args)
        }
        _ => emit_edge(cx, code, from_block, target, args),
    }
}

fn emit_edge(
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    from_block: usize,
    target: u32,
    args: &[temen_ir::ValIdx],
) {
    // Fuel unification (INVARIANTS.md #9): charge one fuel per **taken back-edge** — a branch whose
    // target block index is `<= from_block`, the oracle's exact definition (temen-interp `drive`).
    // Both indices are static per edge, so the charge is unconditional here (Br) or lands inside the
    // taken arm (BrIf/BrTable's per-target `emit_edge`); forward branches are free. Stack-neutral, so
    // it precedes the arg shuffle cleanly.
    if (target as usize) <= from_block {
        emit_fuel_check(
            cx,
            code,
            Some(freeze::WasmFreezeSite::BackEdge { target, args }),
        );
    }
    // A parallel move into the target's params. An arg already in its param's slot (a value passed
    // straight through, under the pooled slots) stays put: no other param shares that slot.
    let target_start = cx.block_starts[target as usize];
    let moves: Vec<(u32, u32)> = args
        .iter()
        .zip(&cx.local_of[target_start..])
        .map(|(a, &dst)| (cx.local_of[*a as usize], dst))
        .filter(|(src, dst)| src != dst)
        .collect();
    for (src, _) in &moves {
        code.push(OP_LOCAL_GET);
        uleb(code, *src as u64);
    }
    for (_, dst) in moves.iter().rev() {
        code.push(OP_LOCAL_SET);
        uleb(code, *dst as u64);
    }
    cx.transfer(code, from_block, target);
}

/// #1627 — `last[rel]` is the index of the last instruction of `b` that reads block-local value
/// `block_start + rel` (`b.insts.len()` for the terminator; `0` if nothing does), and `anc_last`
/// holds `(captured_id, last_inst)` for dominating ancestor values read inside `b`.
fn spill_liveness(
    f: &Func,
    captured: &Captured,
    k: usize,
    b: &Block,
    block_start: usize,
    n_vals: usize,
) -> (Vec<usize>, Vec<(usize, usize)>, Vec<usize>) {
    let mut last = vec![0; n_vals];
    let mut anc_last: Vec<(usize, usize)> = Vec::new();
    let mut note = |v: u32, pos: usize| {
        let vi = v as usize;
        if vi >= block_start && vi - block_start < n_vals {
            last[vi - block_start] = pos;
        } else if let Some(d) = captured.id(v) {
            if let Some(entry) = anc_last.iter_mut().find(|(id, _)| *id == d) {
                entry.1 = pos;
            } else {
                anc_last.push((d, pos));
            }
        }
    };
    let insts = f.insts_of(b);
    for (j, inst) in insts.iter().enumerate() {
        inst.for_each_operand(&f.vals, &f.cap_calls, &mut |v| note(*v, j));
    }
    b.term
        .for_each_operand(&f.vals, &f.edges, &mut |v| note(*v, insts.len()));
    if captured.def.is_empty() {
        return (last, anc_last, Vec::new());
    }
    let mut exit: Vec<usize> = term_targets(f, &b.term)
        .into_iter()
        .flat_map(|s| captured.live_in(s as usize))
        .collect();
    exit.sort_unstable();
    exit.dedup();
    let mut defined_here = Vec::new();
    for (rel, l) in last.iter_mut().enumerate() {
        if let Some(d) = captured.id((block_start + rel) as u32) {
            if exit.binary_search(&d).is_ok() {
                *l = insts.len();
            }
            defined_here.push(d);
        }
    }
    let _ = k;
    defined_here.sort_unstable();
    exit.retain(|d| defined_here.binary_search(d).is_err());
    anc_last.retain(|(d, _)| exit.binary_search(d).is_err());
    (last, anc_last, exit)
}

/// #1627 — before the call at instruction `j` of block `k`, push every value it leaves live
/// (defined before it, read after it, by `last`/`anc_last`; and the captured definitions live
/// `through` the block, [`spill_liveness`]) to the spill stack as 8-byte words (a `v128` takes
/// two), so a `gc.roots` in a bounce beneath this frame scans them (`CoopRun::bounce`'s `spill`).
/// Returns whether it pushed: a call with nothing live across it pushes nothing and needs no
/// [`emit_spill_pop`]. Traps [`TRAP_SPILL_OVERFLOW`] rather than write past the region's end.
/// `ref`/`cap` values are table indices and handles, never window words, so they are not pushed.
///
/// The addresses come only from the host-written env cell, never from a guest value — the same
/// footing as the cross-tier scratch — so this is no confinement surface.
#[allow(clippy::too_many_arguments)]
fn emit_spill_push(
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    k: usize,
    tys: &[ValType],
    last: &[usize],
    anc_last: &[(usize, usize)],
    through: &[usize],
    j: usize,
    defined: usize,
) -> bool {
    let Some(sp) = cx.spill_l else {
        return false;
    };
    let block_start = cx.block_starts[k];
    let defined_rel = defined - block_start;
    let live: Vec<(u32, ValType)> = (0..defined_rel)
        .filter(|&rel| last[rel] > j)
        .map(|rel| (cx.local_of[block_start + rel], tys[rel]))
        .chain(
            anc_last
                .iter()
                .filter(|&&(_, l)| l > j)
                .map(|&(d, _)| cx.pinned[d]),
        )
        .chain(through.iter().map(|&d| cx.pinned[d]))
        .filter(|(_, t)| !matches!(t, ValType::Ref | ValType::Cap))
        .collect();
    if live.is_empty() {
        return false;
    }
    let bytes: u64 = live.iter().map(|&(_, t)| slots_of(t) * 8).sum();
    // sp = [env + SP]; trap unless sp + bytes <= [env + END].
    code.push(OP_LOCAL_GET);
    uleb(code, 1); // env
    code.push(0x28); // i32.load
    code.push(0x02);
    uleb(code, ENV_SPILL_SP_OFF as u64);
    code.push(OP_LOCAL_TEE);
    uleb(code, sp as u64);
    code.push(OP_I32_CONST);
    sleb32(code, bytes as i32);
    code.push(0x6a); // i32.add
    code.push(OP_LOCAL_GET);
    uleb(code, 1); // env
    code.push(0x28); // i32.load
    code.push(0x02);
    uleb(code, ENV_SPILL_END_OFF as u64);
    code.push(0x4b); // i32.gt_u
    code.push(OP_IF);
    code.push(BLOCKTYPE_VOID);
    cx.depth += 1;
    emit_trap(code, TRAP_SPILL_OVERFLOW);
    code.push(OP_END);
    cx.depth -= 1;
    let mut off = 0u64;
    for (l, t) in live {
        code.push(OP_LOCAL_GET);
        uleb(code, sp as u64);
        code.push(OP_I32_CONST);
        sleb32(code, off as i32);
        code.push(0x6a); // i32.add
        code.push(OP_LOCAL_GET);
        uleb(code, l as u64);
        if t == ValType::F32 {
            code.push(0xbc); // i32.reinterpret_f32: a whole zero-extended word, like an i32
            emit_slot_store(code, ValType::I32);
        } else {
            emit_slot_store(code, t);
        }
        off += slots_of(t) * 8;
    }
    // Publish the bumped cursor, so a nested push lands above these words.
    code.push(OP_LOCAL_GET);
    uleb(code, 1); // env
    code.push(OP_LOCAL_GET);
    uleb(code, sp as u64);
    code.push(OP_I32_CONST);
    sleb32(code, bytes as i32);
    code.push(0x6a); // i32.add
    code.push(0x36); // i32.store
    code.push(0x02);
    uleb(code, ENV_SPILL_SP_OFF as u64);
    true
}

/// #1627 — after a call [`emit_spill_push`] pushed around, restore the cursor it pushed from.
fn emit_spill_pop(cx: &FnCtx, code: &mut Vec<u8>) {
    let sp = cx.spill_l.expect("a push happened, so spill mode is on");
    code.push(OP_LOCAL_GET);
    uleb(code, 1); // env
    code.push(OP_LOCAL_GET);
    uleb(code, sp as u64);
    code.push(0x36); // i32.store
    code.push(0x02);
    uleb(code, ENV_SPILL_SP_OFF as u64);
}

/// Load a 64-bit word from the library's linear-memory GOT at `byte_off` (`global.get $got`).
#[inline]
fn emit_pic_got_i64(code: &mut Vec<u8>, byte_off: u32) {
    code.push(0x23); // global.get
    uleb(code, pic::GOT_GLOBAL_IDX as u64);
    code.push(0x29); // i64.load align=3 offset=byte_off
    code.push(0x03);
    uleb(code, byte_off as u64);
}

/// Load the low 32-bit word of a 64-bit GOT slot at `byte_off` (`global.get $got`).
#[inline]
fn emit_pic_got_i32(code: &mut Vec<u8>, byte_off: u32) {
    code.push(0x23); // global.get
    uleb(code, pic::GOT_GLOBAL_IDX as u64);
    code.push(0x28); // i32.load align=2 offset=byte_off
    code.push(0x02);
    uleb(code, byte_off as u64);
}

#[allow(clippy::too_many_arguments)]
fn emit_block_body(
    m: &Module,
    f: &Func,
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    k: usize,
    b: &Block,
    value_types: &[ValType],
    wasm_of: &[Option<u32>],
    interp_leaf: &[bool],
    types: &[(Vec<u8>, Vec<u8>)],
    table_size: u32,
    cross_module: &[bool],
    split: Option<&SplitCtx>,
    gc_reach: &[bool],
    mut softmmu: Option<&mut softmmu::SoftMmuPool>,
    pic: Option<&pic::PicEmitCtx<'_>>,
) -> Result<(), Error> {
    let is_xmod = |i: usize| cross_module.get(i).copied().unwrap_or(false);
    let block_start = cx.block_starts[k];
    let mut next_val = block_start + b.params.len(); // where the next instruction's results land

    // Track `i64.const` values (for `Shl` alignment propagation) and guaranteed trailing-zero bits
    // (`align_tz`) so provably aligned loads/stores elide the SoftMMU page-crossing split check.
    let mut consts: Vec<Option<i64>> = vec![None; next_val];
    let mut align_tz: Vec<u8> = vec![0; next_val];
    let get = |code: &mut Vec<u8>, cx: &FnCtx, v: temen_ir::ValIdx| {
        code.push(OP_LOCAL_GET);
        uleb(code, cx.local_of[v as usize] as u64);
    };
    // #1627 spill mode: where each value is last read, so a call site pushes exactly the live ones.
    let (last_use, anc_last, through) = if cx.spill_l.is_some() || cx.freeze.is_some() {
        spill_liveness(f, &cx.captured, k, b, block_start, value_types.len())
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    for (j, inst) in f.insts_of(b).iter().enumerate() {
        let val_before = next_val;
        match inst {
            Inst::ConstI32(v) => {
                code.push(OP_I32_CONST);
                sleb32(code, *v);
                set_result(cx, code, k, &mut next_val);
            }
            Inst::ConstI64(v) => {
                code.push(OP_I64_CONST);
                sleb64(code, *v);
                set_result(cx, code, k, &mut next_val);
            }
            Inst::IntBin { ty, op, a, b: rb } => {
                get(code, cx, *a);
                get(code, cx, *rb);
                code.push(intbin_opcode(*ty, *op));
                set_result(cx, code, k, &mut next_val);
            }
            Inst::IntCmp { ty, op, a, b: rb } => {
                get(code, cx, *a);
                get(code, cx, *rb);
                code.push(intcmp_opcode(*ty, *op));
                set_result(cx, code, k, &mut next_val);
            }
            // The immediate forms (#2585): the constant, then the register form's opcode.
            Inst::IntBinImm { ty, op, a, imm } => {
                get(code, cx, *a);
                imm_const(code, *ty, *imm);
                code.push(intbin_opcode(*ty, *op));
                set_result(cx, code, k, &mut next_val);
            }
            Inst::IntCmpImm { ty, op, a, imm } => {
                get(code, cx, *a);
                if *op == CmpOp::Eq && *imm == 0 {
                    code.push(match ty {
                        IntTy::I32 => 0x45,
                        IntTy::I64 => 0x50,
                    });
                } else {
                    imm_const(code, *ty, *imm);
                    code.push(intcmp_opcode(*ty, *op));
                }
                set_result(cx, code, k, &mut next_val);
            }
            Inst::IntUn { ty, op, a } => {
                get(code, cx, *a);
                if let Some(op_byte) = intun_opcode(*ty, *op) {
                    code.push(op_byte);
                }
                set_result(cx, code, k, &mut next_val);
            }
            Inst::Convert { op, a } => {
                get(code, cx, *a);
                code.push(match op {
                    ConvOp::ExtendI32S => 0xac,
                    ConvOp::ExtendI32U => 0xad,
                    ConvOp::WrapI64 => 0xa7,
                });
                set_result(cx, code, k, &mut next_val);
            }
            Inst::Select { cond, a, b: rb } => {
                get(code, cx, *a);
                get(code, cx, *rb);
                get(code, cx, *cond);
                code.push(OP_SELECT);
                set_result(cx, code, k, &mut next_val);
            }
            // Scalar 64×64→128 wide integer arithmetic (#3528): pure core-wasm 1.0 lowering
            // (no browser wide_arithmetic proposal dependency). All operand reads complete
            // before either destination local is written so operand/result slot reuse cannot alias.
            Inst::WideMul { signed, a, b: rb } => {
                let dst_lo = cx.local_of[next_val];
                let dst_hi = cx.local_of[next_val + 1];
                let ea = cx.ea_l;
                let push_i64 = |code: &mut Vec<u8>, c: i64| {
                    code.push(OP_I64_CONST);
                    sleb64(code, c);
                };
                let lo32 = |code: &mut Vec<u8>, v: u32| {
                    get(code, cx, v);
                    push_i64(code, 0xFFFF_FFFF);
                    code.push(0x83); // i64.and
                };
                let hi32 = |code: &mut Vec<u8>, v: u32| {
                    get(code, cx, v);
                    push_i64(code, 32);
                    code.push(0x88); // i64.shr_u
                };
                // 1. hh = (a >> 32) * (b >> 32)
                hi32(code, *a);
                hi32(code, *rb);
                code.push(0x7e); // i64.mul
                                 // 2. lh = (a & lo) * (b >> 32); stack: [hh + (lh >> 32)], ea = lh
                lo32(code, *a);
                hi32(code, *rb);
                code.push(0x7e); // i64.mul
                code.push(OP_LOCAL_TEE);
                uleb(code, ea as u64);
                push_i64(code, 32);
                code.push(0x88); // i64.shr_u
                code.push(0x7c); // i64.add
                                 // 3. cross = (lh & lo) + ((a & lo)*(b & lo) >> 32) + (hl & lo)
                code.push(OP_LOCAL_GET);
                uleb(code, ea as u64);
                push_i64(code, 0xFFFF_FFFF);
                code.push(0x83); // i64.and
                lo32(code, *a);
                lo32(code, *rb);
                code.push(0x7e); // i64.mul
                push_i64(code, 32);
                code.push(0x88); // i64.shr_u
                code.push(0x7c); // i64.add
                hi32(code, *a);
                lo32(code, *rb);
                code.push(0x7e); // i64.mul
                code.push(OP_LOCAL_TEE);
                uleb(code, ea as u64); // ea = hl
                push_i64(code, 0xFFFF_FFFF);
                code.push(0x83); // i64.and
                code.push(0x7c); // i64.add
                push_i64(code, 32);
                code.push(0x88); // i64.shr_u -> cross >> 32
                code.push(0x7c); // i64.add
                                 // 4. + (hl >> 32) -> umulhi(a, b)
                code.push(OP_LOCAL_GET);
                uleb(code, ea as u64);
                push_i64(code, 32);
                code.push(0x88); // i64.shr_u
                code.push(0x7c); // i64.add
                                 // 5. signed adjustment: smulhi = umulhi - ((a >>s 63) & b) - ((b >>s 63) & a)
                if *signed {
                    get(code, cx, *a);
                    push_i64(code, 63);
                    code.push(0x87); // i64.shr_s
                    get(code, cx, *rb);
                    code.push(0x83); // i64.and
                    code.push(0x7d); // i64.sub
                    get(code, cx, *rb);
                    push_i64(code, 63);
                    code.push(0x87); // i64.shr_s
                    get(code, cx, *a);
                    code.push(0x83); // i64.and
                    code.push(0x7d); // i64.sub
                }
                // 6. lo = a * b (after all operand reads), then store lo and hi.
                get(code, cx, *a);
                get(code, cx, *rb);
                code.push(0x7e); // i64.mul
                code.push(OP_LOCAL_SET);
                uleb(code, dst_lo as u64);
                code.push(OP_LOCAL_SET);
                uleb(code, dst_hi as u64);
                next_val += 2;
            }
            Inst::WideAddSub {
                sub,
                a_lo,
                a_hi,
                b_lo,
                b_hi,
            } => {
                let dst_lo = cx.local_of[next_val];
                let dst_hi = cx.local_of[next_val + 1];
                let ea = cx.ea_l;
                if !*sub {
                    // lo = a_lo + b_lo; carry = (lo <u a_lo); hi = a_hi + b_hi + carry
                    get(code, cx, *a_lo);
                    get(code, cx, *b_lo);
                    code.push(0x7c); // i64.add
                    code.push(OP_LOCAL_TEE);
                    uleb(code, ea as u64);
                    get(code, cx, *a_lo);
                    code.push(0x54); // i64.lt_u
                    code.push(0xad); // i64.extend_i32_u
                    get(code, cx, *a_hi);
                    get(code, cx, *b_hi);
                    code.push(0x7c); // i64.add
                    code.push(0x7c); // i64.add
                } else {
                    // lo = a_lo - b_lo; borrow = (a_lo <u b_lo); hi = a_hi - b_hi - borrow
                    get(code, cx, *a_lo);
                    get(code, cx, *b_lo);
                    code.push(0x7d); // i64.sub
                    code.push(OP_LOCAL_SET);
                    uleb(code, ea as u64);
                    get(code, cx, *a_hi);
                    get(code, cx, *b_hi);
                    code.push(0x7d); // i64.sub
                    get(code, cx, *a_lo);
                    get(code, cx, *b_lo);
                    code.push(0x54); // i64.lt_u
                    code.push(0xad); // i64.extend_i32_u
                    code.push(0x7d); // i64.sub
                }
                code.push(OP_LOCAL_SET);
                uleb(code, dst_hi as u64);
                code.push(OP_LOCAL_GET);
                uleb(code, ea as u64);
                code.push(OP_LOCAL_SET);
                uleb(code, dst_lo as u64);
                next_val += 2;
            }
            // Standalone fence: a pure ordering barrier with no data effect. Over a shared memory it
            // orders this agent's accesses against the others' (`atomic.fence`); over an unshared one
            // there are no others, so it is observably a no-op and emits nothing (#2608).
            Inst::AtomicFence { .. } => {
                if cx.shared {
                    code.extend_from_slice(&[0xFE, 0x03, 0x00]); // atomic.fence
                }
            }
            // #1773: per-vCPU TLS word in the env cell at `ENV_TLS_OFF` (8-aligned i64).
            Inst::VcpuTlsGet => {
                code.push(OP_LOCAL_GET);
                uleb(code, 1); // env
                code.push(0x29); // i64.load
                uleb(code, 3); // align 8
                uleb(code, ENV_TLS_OFF as u64);
                set_result(cx, code, k, &mut next_val);
            }
            Inst::VcpuTlsSet { val } => {
                code.push(OP_LOCAL_GET);
                uleb(code, 1); // env
                get(code, cx, *val);
                code.push(0x37); // i64.store
                uleb(code, 3); // align 8
                uleb(code, ENV_TLS_OFF as u64);
            }
            Inst::Load {
                op, addr, offset, ..
            } => {
                let helpers = softmmu
                    .as_deref_mut()
                    .expect("SoftMMU pool present whenever function touches memory");
                if *op == LoadOp::V128 {
                    let aligned = softmmu::is_provably_aligned(&align_tz, *addr, *offset, 16);
                    softmmu::emit_softmmu_v128_load(
                        cx,
                        code,
                        cx.local_of[*addr as usize],
                        *offset,
                        aligned,
                        helpers,
                    );
                } else {
                    let (_, width, _) = load_op(*op)?;
                    let aligned = softmmu::is_provably_aligned(&align_tz, *addr, *offset, width);
                    softmmu::emit_softmmu_load(
                        cx,
                        code,
                        *op,
                        cx.local_of[*addr as usize],
                        *offset,
                        aligned,
                        helpers,
                    )?;
                }
                set_result(cx, code, k, &mut next_val);
            }
            Inst::Store {
                op,
                addr,
                value,
                offset,
                ..
            } => {
                let helpers = softmmu
                    .as_deref_mut()
                    .expect("SoftMMU pool present whenever function touches memory");
                if *op == StoreOp::V128 {
                    let aligned = softmmu::is_provably_aligned(&align_tz, *addr, *offset, 16);
                    softmmu::emit_softmmu_v128_store(
                        cx,
                        code,
                        cx.local_of[*addr as usize],
                        cx.local_of[*value as usize],
                        *offset,
                        aligned,
                        helpers,
                    );
                } else {
                    let (_, width) = store_op(*op)?;
                    let aligned = softmmu::is_provably_aligned(&align_tz, *addr, *offset, width);
                    softmmu::emit_softmmu_store(
                        cx,
                        code,
                        *op,
                        cx.local_of[*addr as usize],
                        cx.local_of[*value as usize],
                        *offset,
                        aligned,
                        helpers,
                    )?;
                }
            }
            // ---- §12 atomics ----------------------------------------------------------------------
            // Each translates + natural-align-traps via SoftMMU, then runs the hardware atomic over
            // a shared memory and the plain memory op over an unshared one ([`emit_atomic`]).
            Inst::AtomicLoad {
                ty, addr, offset, ..
            } => {
                let (load, _store, width) = atomic_ops(*ty);
                emit_softmmu_atomic_addr(
                    cx,
                    code,
                    cx.local_of[*addr as usize],
                    *offset,
                    width,
                    false, // read
                    softmmu
                        .as_deref()
                        .expect("SoftMMU pool present whenever function touches memory"),
                );
                match cx.shared {
                    true => emit_atomic(code, 0x10, *ty), // i32.atomic.load
                    false => code.extend_from_slice(&[load, 0x00, 0x00]),
                }
                set_result(cx, code, k, &mut next_val);
            }
            Inst::AtomicStore {
                ty,
                addr,
                value,
                offset,
                ..
            } => {
                let (_load, store, width) = atomic_ops(*ty);
                emit_softmmu_atomic_addr(
                    cx,
                    code,
                    cx.local_of[*addr as usize],
                    *offset,
                    width,
                    true, // write
                    softmmu
                        .as_deref()
                        .expect("SoftMMU pool present whenever function touches memory"),
                );
                get(code, cx, *value);
                match cx.shared {
                    true => emit_atomic(code, 0x17, *ty), // i32.atomic.store
                    false => code.extend_from_slice(&[store, 0x00, 0x00]),
                }
            }
            Inst::AtomicRmw {
                ty,
                op,
                addr,
                value,
                offset,
                ..
            } => {
                let (load, store, width) = atomic_ops(*ty);
                let res = cx.local_of[next_val]; // holds the returned **old** value
                emit_softmmu_atomic_addr(
                    cx,
                    code,
                    cx.local_of[*addr as usize],
                    *offset,
                    width,
                    true, // write (RMW/cmpxchg may store)
                    softmmu
                        .as_deref()
                        .expect("SoftMMU pool present whenever function touches memory"),
                );
                if cx.shared {
                    get(code, cx, *value);
                    emit_atomic(code, atomic_rmw_opcode(*op), *ty); // → the old value
                    code.push(OP_LOCAL_SET);
                    uleb(code, res as u64); // res = old
                } else {
                    code.push(OP_LOCAL_SET);
                    uleb(code, cx.atomic_addr_l as u64); // save the confined address
                    code.push(OP_LOCAL_GET);
                    uleb(code, cx.atomic_addr_l as u64);
                    code.extend_from_slice(&[load, 0x00, 0x00]); // old = *addr
                    code.push(OP_LOCAL_SET);
                    uleb(code, res as u64); // res = old
                                            // *addr = op(old, value)  (xchg ignores old — store `value` directly)
                    code.push(OP_LOCAL_GET);
                    uleb(code, cx.atomic_addr_l as u64);
                    match op {
                        AtomicRmwOp::Xchg => get(code, cx, *value),
                        _ => {
                            code.push(OP_LOCAL_GET);
                            uleb(code, res as u64); // old
                            get(code, cx, *value);
                            code.push(intbin_opcode(*ty, rmw_binop(*op)));
                        }
                    }
                    code.extend_from_slice(&[store, 0x00, 0x00]);
                }
                next_val += 1; // res holds the old value
            }
            Inst::AtomicCmpxchg {
                ty,
                addr,
                expected,
                replacement,
                offset,
                ..
            } => {
                let (load, store, width) = atomic_ops(*ty);
                let res = cx.local_of[next_val]; // holds the returned **old** value
                emit_softmmu_atomic_addr(
                    cx,
                    code,
                    cx.local_of[*addr as usize],
                    *offset,
                    width,
                    true, // write (RMW/cmpxchg may store)
                    softmmu
                        .as_deref()
                        .expect("SoftMMU pool present whenever function touches memory"),
                );
                if cx.shared {
                    get(code, cx, *expected);
                    get(code, cx, *replacement);
                    emit_atomic(code, 0x48, *ty); // i32.atomic.rmw.cmpxchg → the old value
                    code.push(OP_LOCAL_SET);
                    uleb(code, res as u64); // res = old
                } else {
                    code.push(OP_LOCAL_SET);
                    uleb(code, cx.atomic_addr_l as u64);
                    code.push(OP_LOCAL_GET);
                    uleb(code, cx.atomic_addr_l as u64);
                    code.extend_from_slice(&[load, 0x00, 0x00]); // old = *addr
                    code.push(OP_LOCAL_SET);
                    uleb(code, res as u64); // res = old
                                            // if old == expected { *addr = replacement }  (value width == type width, no mask)
                    code.push(OP_LOCAL_GET);
                    uleb(code, res as u64);
                    get(code, cx, *expected);
                    code.push(intcmp_opcode(*ty, CmpOp::Eq));
                    code.push(OP_IF);
                    code.push(BLOCKTYPE_VOID);
                    cx.depth += 1;
                    code.push(OP_LOCAL_GET);
                    uleb(code, cx.atomic_addr_l as u64);
                    get(code, cx, *replacement);
                    code.extend_from_slice(&[store, 0x00, 0x00]);
                    code.push(OP_END);
                    cx.depth -= 1;
                }
                next_val += 1; // res holds the old value
            }
            // ---- bulk memory (D62 / #3446): page-chunked SoftMMU helpers ----
            Inst::MemFill { dst, val, len } => {
                let memfill = softmmu
                    .as_deref_mut()
                    .expect("SoftMMU pool present whenever function touches memory")
                    .memfill();
                code.push(OP_LOCAL_GET);
                uleb(code, 1); // env
                get(code, cx, *dst);
                get(code, cx, *val);
                get(code, cx, *len);
                code.push(OP_CALL);
                uleb(code, memfill as u64);
            }
            Inst::MemCopy { dst, src, len } => {
                let memcopy = softmmu
                    .as_deref_mut()
                    .expect("SoftMMU pool present whenever function touches memory")
                    .memcopy();
                code.push(OP_LOCAL_GET);
                uleb(code, 1); // env
                get(code, cx, *dst);
                get(code, cx, *src);
                get(code, cx, *len);
                code.push(OP_CALL);
                uleb(code, memcopy as u64);
            }
            // ---- scalar floats (all 1:1 with core wasm) ----
            Inst::ConstF32(bits) => {
                code.push(0x43); // f32.const
                code.extend_from_slice(&bits.to_le_bytes());
                set_result(cx, code, k, &mut next_val);
            }
            Inst::ConstF64(bits) => {
                code.push(0x44); // f64.const
                code.extend_from_slice(&bits.to_le_bytes());
                set_result(cx, code, k, &mut next_val);
            }
            Inst::FBin { ty, op, a, b: rb } => {
                get(code, cx, *a);
                get(code, cx, *rb);
                code.push(fbin_opcode(*ty, *op));
                if matches!(op, temen_ir::FBinOp::Min | temen_ir::FBinOp::Max) {
                    emit_canonical_nan(code, cx.local_of[next_val], *ty, false);
                }
                set_result(cx, code, k, &mut next_val);
            }
            Inst::FUn { ty, op, a } => {
                get(code, cx, *a);
                code.push(fun_opcode(*ty, *op));
                set_result(cx, code, k, &mut next_val);
            }
            Inst::FCmp { ty, op, a, b: rb } => {
                get(code, cx, *a);
                get(code, cx, *rb);
                code.push(fcmp_opcode(*ty, *op));
                set_result(cx, code, k, &mut next_val);
            }
            Inst::FToISat { op, a } => {
                get(code, cx, *a);
                code.push(0xfc); // saturating-truncation prefix
                code.push(ftoisat_subop(*op));
                set_result(cx, code, k, &mut next_val);
            }
            Inst::FToITrap { op, a } => {
                get(code, cx, *a);
                code.push(ftoitrap_opcode(*op));
                set_result(cx, code, k, &mut next_val);
            }
            Inst::IToFConv { op, a } => {
                get(code, cx, *a);
                code.push(itof_opcode(*op));
                set_result(cx, code, k, &mut next_val);
            }
            Inst::Cast { op, a } => {
                get(code, cx, *a);
                code.push(cast_opcode(*op));
                set_result(cx, code, k, &mut next_val);
            }
            Inst::Call { func, args } => {
                let args = f.vals(*args);
                let callee = &m.funcs[*func as usize];
                let n_results = callee.results.len();
                let spilled = gc_reach.get(*func as usize).copied().unwrap_or(false)
                    && emit_spill_push(
                        cx,
                        code,
                        k,
                        value_types,
                        &last_use,
                        &anc_last,
                        &through,
                        j,
                        next_val,
                    );
                match wasm_of[*func as usize] {
                    // Same-tier: a direct wasm call to the emitted function (win/env threaded).
                    Some(widx) => {
                        code.push(OP_LOCAL_GET);
                        uleb(code, 0); // win
                        code.push(OP_LOCAL_GET);
                        uleb(code, 1); // env
                        for a in args {
                            get(code, cx, *a);
                        }
                        code.push(OP_CALL);
                        uleb(code, widx as u64);
                        emit_after_call(cx, code); // #1312: the callee may have grown the window
                                                   // Results pushed in order; pop into destination locals in reverse.
                        for i in (0..n_results).rev() {
                            code.push(OP_LOCAL_SET);
                            uleb(code, cx.local_of[next_val + i] as u64);
                        }
                    }
                    // #1110 cross-module (emit-split): `func` is emitted by a *sibling* partition.
                    // Reach it at native speed through the shared reserved table — push win/env/args,
                    // then the callee's Temen index masked into the table, and `call_indirect` on its
                    // env-prepended signature (wasm's signature check = the §3c type-id check). The host
                    // populates slot `func` with the sibling's `f{func}` funcref at link time, so this is
                    // an ordinary indirect dispatch with a compile-time-constant index.
                    None if is_xmod(*func as usize) => {
                        let ft = FuncType {
                            params: callee.params.clone(),
                            results: callee.results.clone(),
                        };
                        code.push(OP_LOCAL_GET);
                        uleb(code, 0); // win
                        code.push(OP_LOCAL_GET);
                        uleb(code, 1); // env
                        for a in args {
                            get(code, cx, *a);
                        }
                        code.push(OP_I32_CONST);
                        sleb32(code, *func as i32);
                        code.push(OP_I32_CONST);
                        sleb32(code, (table_size - 1) as i32);
                        code.push(0x71); // i32.and → mask into the table (invariant I2 constant)
                        code.push(0x11); // call_indirect
                        uleb(code, indirect_type_index(types, &ft)? as u64);
                        uleb(code, 0); // table index 0
                        emit_after_call(cx, code); // #2118: the sibling's callee may have grown the window
                        for i in (0..n_results).rev() {
                            code.push(OP_LOCAL_SET);
                            uleb(code, cx.local_of[next_val + i] as u64);
                        }
                    }
                    // Cross-tier: `func` is an interp leaf. Marshal args into the env scratch
                    // slots, call `env.call_interp(func, args_ptr)` (the engine runs it on the
                    // bytecode interpreter and writes results back to the same slots), then reload.
                    None => {
                        if !interp_leaf[*func as usize] {
                            return Err(Error::Unsupported("call to a non-emitted, non-leaf func"));
                        }
                        if slot_count(&callee.params).max(slot_count(&callee.results))
                            > XCALL_MAX_SLOTS as u64
                        {
                            return Err(Error::Unsupported("cross-tier call arity too large"));
                        }
                        // `#3482`: On shared-memory Worker threads, fast-path outlined `MemoryWait`
                        // wrappers inline via SoftMMU + hardware `atomic.load`: return `1`
                        // (`WAIT_NOT_EQUAL`) or `2` (`WAIT_TIMED_OUT` for `timeout == 0`) with zero
                        // JS/Rust bounce, and fall through to `env.call_interp` only when genuinely
                        // parking on `WaitIndex` (preserving Invariant #6 cancellation and bytecode
                        // interoperability).
                        let wait_fast = if cx.shared && softmmu.is_some() && args.len() == 3 {
                            outlined_memory_wait_ty(callee)
                        } else {
                            None
                        };
                        if let Some(ty) = wait_fast {
                            let (_load, _store, width) = atomic_ops(ty);
                            let dst = cx.local_of[next_val];
                            emit_softmmu_atomic_addr(
                                cx,
                                code,
                                cx.local_of[args[0] as usize],
                                0,
                                width,
                                false, // read
                                softmmu.as_deref().expect(
                                    "SoftMMU pool present whenever function touches memory",
                                ),
                            );
                            emit_atomic(code, 0x10, ty); // i32/i64.atomic.load
                            get(code, cx, args[1]); // expected
                            code.push(intcmp_opcode(ty, CmpOp::Ne));
                            code.push(OP_IF);
                            code.push(BLOCKTYPE_VOID);
                            cx.depth += 1;
                            code.push(OP_I32_CONST);
                            sleb32(code, 1); // WAIT_NOT_EQUAL
                            code.push(OP_LOCAL_SET);
                            uleb(code, dst as u64);
                            code.push(OP_ELSE);
                            get(code, cx, args[2]); // timeout_ns
                            code.push(0x50); // i64.eqz
                            code.push(OP_IF);
                            code.push(BLOCKTYPE_VOID);
                            cx.depth += 1;
                            code.push(OP_I32_CONST);
                            sleb32(code, 2); // WAIT_TIMED_OUT
                            code.push(OP_LOCAL_SET);
                            uleb(code, dst as u64);
                            code.push(OP_ELSE);
                        }
                        // Store each arg to env + ENV_SCRATCH_OFF + slot_off (widen/reinterpret).
                        for (i, a) in args.iter().enumerate() {
                            code.push(OP_LOCAL_GET);
                            uleb(code, 1); // env
                            code.push(OP_I32_CONST);
                            sleb32(code, (ENV_SCRATCH_OFF + slot_off(&callee.params, i)) as i32);
                            code.push(0x6a); // i32.add → slot addr
                            get(code, cx, *a);
                            emit_slot_store(code, callee.params[i]);
                        }
                        // env.call_interp(func_slot, args_ptr = env + ENV_SCRATCH_OFF).
                        // In a Stage 4 PIC library, global dispatch slot = `got.ref_func_base + func`.
                        if pic.is_some() {
                            emit_pic_got_i32(code, pic::PIC_GOT_REF_FUNC_BASE_OFF);
                            if *func != 0 {
                                code.push(OP_I32_CONST);
                                sleb32(code, *func as i32);
                                code.push(0x6a); // i32.add
                            }
                        } else {
                            code.push(OP_I32_CONST);
                            sleb32(code, *func as i32);
                        }
                        code.push(OP_LOCAL_GET);
                        uleb(code, 1); // env
                        code.push(OP_I32_CONST);
                        sleb32(code, ENV_SCRATCH_OFF as i32);
                        code.push(0x6a); // i32.add
                        code.push(OP_CALL);
                        uleb(code, 1); // func 1 = env.call_interp
                                       // #1312: the bounce runs interpreted guest code that may `vm_map`-grow the
                                       // window, relocating its backing — reload before the results are read back.
                        emit_after_call(cx, code);
                        // Load results back from the scratch slots (narrow to i32 where needed).
                        for i in 0..n_results {
                            code.push(OP_LOCAL_GET);
                            uleb(code, 1); // env
                            code.push(OP_I32_CONST);
                            sleb32(
                                code,
                                (ENV_SCRATCH_OFF + slot_off(&callee.results, i)) as i32,
                            );
                            code.push(0x6a); // i32.add
                            emit_slot_load(code, callee.results[i]);
                            code.push(OP_LOCAL_SET);
                            uleb(code, cx.local_of[next_val + i] as u64);
                        }
                        if wait_fast.is_some() {
                            code.push(OP_END);
                            cx.depth -= 1;
                            code.push(OP_END);
                            cx.depth -= 1;
                        }
                    }
                }
                if spilled {
                    emit_spill_pop(cx, code);
                }
                freeze::emit_post_call_freeze_check(
                    cx, code, k, j, next_val, &last_use, &anc_last, &through,
                );
                next_val += n_results;
            }
            // A funcref is the function's dispatch-table slot as plain `i32` data (§3c / #2326):
            // base modules use `func` directly, §22 units map `func` through `cx.ref_slots`, and
            // Stage 4 PIC libraries compute `got.ref_func_base + func`.
            Inst::RefFunc { func } => {
                if pic.is_some() {
                    emit_pic_got_i32(code, pic::PIC_GOT_REF_FUNC_BASE_OFF);
                    if *func != 0 {
                        code.push(OP_I32_CONST);
                        sleb32(code, *func as i32);
                        code.push(0x6a); // i32.add
                    }
                } else {
                    let slot = cx.ref_slots.get(*func as usize).copied().unwrap_or(*func);
                    code.push(OP_I32_CONST);
                    sleb32(code, slot as i32);
                }
                set_result(cx, code, k, &mut next_val);
            }
            // Stage 4 PIC library instructions (`#3515` Slice 2): load relocated addresses/slots
            // from the library's host-populated linear-memory GOT (`global.get $got`).
            Inst::DataSelf { offset, tls } if pic.is_some() => {
                emit_pic_got_i64(
                    code,
                    if *tls {
                        pic::PIC_GOT_TLS_BASE_OFF
                    } else {
                        pic::PIC_GOT_DATA_BASE_OFF
                    },
                );
                if *offset != 0 {
                    code.push(OP_I64_CONST);
                    sleb64(code, *offset as i64);
                    code.push(0x7c); // i64.add
                }
                set_result(cx, code, k, &mut next_val);
            }
            Inst::DataTop if pic.is_some() => {
                emit_pic_got_i64(code, pic::PIC_GOT_DATA_TOP_OFF);
                set_result(cx, code, k, &mut next_val);
            }
            Inst::DataSym { name, addend, tls } if pic.is_some() => {
                let p = pic.expect("checked pic.is_some()");
                let off = p
                    .data_sym_off(f.sym(*name), *tls)
                    .ok_or(Error::Unsupported("missing PIC data_sym GOT entry"))?;
                emit_pic_got_i64(code, off);
                if *addend != 0 {
                    code.push(OP_I64_CONST);
                    sleb64(code, *addend);
                    code.push(0x7c); // i64.add
                }
                set_result(cx, code, k, &mut next_val);
            }
            Inst::RefSym { name } if pic.is_some() => {
                let p = pic.expect("checked pic.is_some()");
                let off = p
                    .ref_sym_off(f.sym(*name))
                    .ok_or(Error::Unsupported("missing PIC ref_sym GOT entry"))?;
                emit_pic_got_i32(code, off);
                set_result(cx, code, k, &mut next_val);
            }
            Inst::CallSym { import, args, .. } if pic.is_some() => {
                let p = pic.expect("checked pic.is_some()");
                let off = p
                    .call_sym_off(*import)
                    .ok_or(Error::Unsupported("missing PIC call_sym GOT entry"))?;
                let ft = pic::call_sym_sig(m, *import)
                    .ok_or(Error::Unsupported("non-func call.sym in PIC library"))?;
                let n_results = ft.results.len();
                code.push(OP_LOCAL_GET);
                uleb(code, 0); // win
                code.push(OP_LOCAL_GET);
                uleb(code, 1); // env
                for a in f.vals(*args) {
                    get(code, cx, *a);
                }
                // Trusted host-populated GOT slot (unmasked so bounceable host-import shims at
                // `>= table_size` remain unreachable from guest `call.dyn`, `INVARIANTS.md` #2).
                emit_pic_got_i32(code, off);
                code.push(0x11); // call_indirect
                uleb(code, indirect_type_index(types, ft)? as u64);
                uleb(code, 0); // table index 0
                emit_after_call(cx, code);
                for i in (0..n_results).rev() {
                    code.push(OP_LOCAL_SET);
                    uleb(code, cx.local_of[next_val + i] as u64);
                }
                next_val += n_results;
            }
            // Indirect call through the funcref table (§3c). Push win/env/args, then the masked table
            // index (`idx & (table_size - 1)` — or `idx & got.table_mask` in a PIC library —
            // matching `dispatch_indirect`'s `idx & (len - 1)`), and `call.dyn` the declared
            // signature: wasm's built-in signature check is the type-id check (a mismatch traps
            // `IndirectCallType`); a null padding slot traps too (an empty interpreter slot). No
            // fuel debit here — the callee debits on entry to its own loop.
            Inst::CallIndirect { ty, idx, args } => {
                let args = f.vals(*args);
                let ft = sig_of(&m.types, *ty); // #922: resolve interned call type index
                let n_results = ft.results.len();
                // #1627: any slot may hold a bounce shim into a collector (see `reaches`).
                let spilled = !gc_reach.is_empty()
                    && emit_spill_push(
                        cx,
                        code,
                        k,
                        value_types,
                        &last_use,
                        &anc_last,
                        &through,
                        j,
                        next_val,
                    );
                code.push(OP_LOCAL_GET);
                uleb(code, 0); // win
                code.push(OP_LOCAL_GET);
                uleb(code, 1); // env
                for a in args {
                    get(code, cx, *a);
                }
                get(code, cx, *idx);
                if pic.is_some() {
                    emit_pic_got_i32(code, pic::PIC_GOT_TABLE_MASK_OFF);
                } else {
                    code.push(OP_I32_CONST);
                    sleb32(code, (table_size - 1) as i32);
                }
                code.push(0x71); // i32.and → mask into the table
                code.push(0x11); // call.dyn
                uleb(code, indirect_type_index(types, ft)? as u64);
                uleb(code, 0); // table index 0
                               // #2118: a slot can hold a bounce shim, or an emitted function that bounces, either of
                               // which may have grown (and so relocated) the window.
                emit_after_call(cx, code);
                for i in (0..n_results).rev() {
                    code.push(OP_LOCAL_SET);
                    uleb(code, cx.local_of[next_val + i] as u64);
                }
                if spilled {
                    emit_spill_pop(cx, code);
                }
                freeze::emit_post_call_freeze_check(
                    cx, code, k, j, next_val, &last_use, &anc_last, &through,
                );
                next_val += n_results;
            }
            // ---- §17 SIMD (v128) — the in-subset core lane ops (opcode helpers above) ----
            Inst::ConstV128(bytes) => {
                emit_simd(code, 12); // v128.const
                code.extend_from_slice(bytes);
                set_result(cx, code, k, &mut next_val);
            }
            Inst::Splat { shape, a } => {
                get(code, cx, *a);
                emit_simd(code, vsplat_sub(*shape));
                set_result(cx, code, k, &mut next_val);
            }
            Inst::ExtractLane {
                shape,
                lane,
                signed,
                a,
            } => {
                get(code, cx, *a);
                emit_simd(code, vextract_sub(*shape, *signed));
                code.push(*lane); // lane immediate
                set_result(cx, code, k, &mut next_val);
            }
            Inst::ReplaceLane { shape, lane, a, b } => {
                get(code, cx, *a);
                get(code, cx, *b);
                emit_simd(code, vreplace_sub(*shape));
                code.push(*lane);
                set_result(cx, code, k, &mut next_val);
            }
            Inst::VShift { shape, op, a, amt } => {
                get(code, cx, *a);
                get(code, cx, *amt);
                emit_simd(
                    code,
                    vshift_sub(*shape, *op).ok_or(Error::Unsupported("v128 shift shape"))?,
                );
                set_result(cx, code, k, &mut next_val);
            }
            Inst::Shuffle { lanes, a, b } => {
                get(code, cx, *a);
                get(code, cx, *b);
                emit_simd(code, 13); // i8x16.shuffle
                code.extend_from_slice(f.shuffle(*lanes)); // 16 lane-index immediates
                set_result(cx, code, k, &mut next_val);
            }
            Inst::VUn { op, a } => {
                get(code, cx, *a);
                let sub =
                    match *op {
                        VUnOp::Int(shape, op) => {
                            vintun_sub(shape, op).ok_or(Error::Unsupported("v128 int un shape"))?
                        }
                        VUnOp::Float(shape, op) => vfloatun_sub(shape, op)
                            .ok_or(Error::Unsupported("v128 float un shape"))?,
                        VUnOp::Not => 77, // v128.not
                        VUnOp::Widen(shape, op) => {
                            vwiden_sub(shape, op).ok_or(Error::Unsupported("v128 widen shape"))?
                        }
                        VUnOp::Convert(op) => vconvert_sub(op),
                        VUnOp::Popcnt => 98, // i8x16.popcnt
                        VUnOp::ExtAddPairwise { shape, signed } => vextadd_sub(shape, signed)
                            .ok_or(Error::Unsupported("v128 extadd shape"))?,
                    };
                emit_simd(code, sub);
                set_result(cx, code, k, &mut next_val);
            }
            Inst::VBin { op, a, b } => {
                // Synthesized core-wasm SIMD lowerings (#3507) for ops without a single wasm opcode.
                const I64X2_SIGN_BIT: [u8; 16] =
                    [0, 0, 0, 0, 0, 0, 0, 0x80, 0, 0, 0, 0, 0, 0, 0, 0x80];
                let emit_i64x2_cmp_u =
                    |cx: &FnCtx, code: &mut Vec<u8>, a: u32, b: u32, signed_op: VICmpOp| {
                        get(code, cx, a);
                        emit_simd(code, 12); // v128.const
                        code.extend_from_slice(&I64X2_SIGN_BIT);
                        emit_simd(code, vbitbin_sub(temen_ir::VBitBinOp::Xor));
                        get(code, cx, b);
                        emit_simd(code, 12); // v128.const
                        code.extend_from_slice(&I64X2_SIGN_BIT);
                        emit_simd(code, vbitbin_sub(temen_ir::VBitBinOp::Xor));
                        emit_simd(
                            code,
                            vintcmp_sub(VShape::I64x2, signed_op)
                                .expect("i64x2 signed compare opcode"),
                        );
                    };
                match *op {
                    VBinOp::Int(VShape::I8x16, VIntBinOp::Mul) => {
                        // Low 8 bits of u16(a[i]) * u16(b[i]) == wrapping i8 product.
                        let low = vextmul_sub(VShape::I16x8, VWidenOp::LowU).unwrap();
                        let high = vextmul_sub(VShape::I16x8, VWidenOp::HighU).unwrap();
                        get(code, cx, *a);
                        get(code, cx, *b);
                        emit_simd(code, low);
                        get(code, cx, *a);
                        get(code, cx, *b);
                        emit_simd(code, high);
                        emit_simd(code, 13); // i8x16.shuffle (low bytes of each i16 lane)
                        code.extend_from_slice(&[
                            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
                        ]);
                        set_result(cx, code, k, &mut next_val);
                    }
                    VBinOp::Int(
                        VShape::I64x2,
                        bin_op @ (VIntBinOp::MinS
                        | VIntBinOp::MinU
                        | VIntBinOp::MaxS
                        | VIntBinOp::MaxU),
                    ) => {
                        get(code, cx, *a);
                        get(code, cx, *b);
                        match bin_op {
                            VIntBinOp::MinS => {
                                get(code, cx, *a);
                                get(code, cx, *b);
                                emit_simd(code, vintcmp_sub(VShape::I64x2, VICmpOp::LtS).unwrap());
                            }
                            VIntBinOp::MaxS => {
                                get(code, cx, *a);
                                get(code, cx, *b);
                                emit_simd(code, vintcmp_sub(VShape::I64x2, VICmpOp::GtS).unwrap());
                            }
                            VIntBinOp::MinU => emit_i64x2_cmp_u(cx, code, *a, *b, VICmpOp::LtS),
                            VIntBinOp::MaxU => emit_i64x2_cmp_u(cx, code, *a, *b, VICmpOp::GtS),
                            _ => unreachable!(),
                        }
                        emit_simd(code, 82); // v128.bitselect(a, b, mask)
                        set_result(cx, code, k, &mut next_val);
                    }
                    VBinOp::IntCmp(
                        VShape::I64x2,
                        cmp_op @ (VICmpOp::LtU | VICmpOp::GtU | VICmpOp::LeU | VICmpOp::GeU),
                    ) => {
                        let signed_op = match cmp_op {
                            VICmpOp::LtU => VICmpOp::LtS,
                            VICmpOp::GtU => VICmpOp::GtS,
                            VICmpOp::LeU => VICmpOp::LeS,
                            VICmpOp::GeU => VICmpOp::GeS,
                            _ => unreachable!(),
                        };
                        emit_i64x2_cmp_u(cx, code, *a, *b, signed_op);
                        set_result(cx, code, k, &mut next_val);
                    }
                    VBinOp::DotI8 => {
                        // Exact wrapping i16 pairwise dot of signed i8 lanes (mirrors Cranelift
                        // and OpOracle `simd_dot_i8`): extmul_{low,high}_s → even/odd shuffle → i16x8.add.
                        let low = vextmul_sub(VShape::I16x8, VWidenOp::LowS).unwrap();
                        let high = vextmul_sub(VShape::I16x8, VWidenOp::HighS).unwrap();
                        get(code, cx, *a);
                        get(code, cx, *b);
                        emit_simd(code, low);
                        get(code, cx, *a);
                        get(code, cx, *b);
                        emit_simd(code, high);
                        emit_simd(code, 13); // even i16 lanes [p0, p2, ..., p14]
                        code.extend_from_slice(&[
                            0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29,
                        ]);
                        get(code, cx, *a);
                        get(code, cx, *b);
                        emit_simd(code, low);
                        get(code, cx, *a);
                        get(code, cx, *b);
                        emit_simd(code, high);
                        emit_simd(code, 13); // odd i16 lanes [p1, p3, ..., p15]
                        code.extend_from_slice(&[
                            2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31,
                        ]);
                        emit_simd(code, vintbin_sub(VShape::I16x8, VIntBinOp::Add).unwrap());
                        set_result(cx, code, k, &mut next_val);
                    }
                    other => {
                        get(code, cx, *a);
                        get(code, cx, *b);
                        let mut nan_ty: Option<temen_ir::FloatTy> = None;
                        let sub = match other {
                            VBinOp::Int(shape, op) => vintbin_sub(shape, op)
                                .ok_or(Error::Unsupported("v128 int bin shape/op"))?,
                            VBinOp::IntCmp(shape, op) => vintcmp_sub(shape, op)
                                .ok_or(Error::Unsupported("v128 int cmp shape/op"))?,
                            VBinOp::Float(shape, op) => {
                                let s = vfloatbin_sub(shape, op)
                                    .ok_or(Error::Unsupported("v128 float bin shape"))?;
                                if matches!(op, VFloatBinOp::Min | VFloatBinOp::Max) {
                                    nan_ty = Some(match shape {
                                        VShape::F32x4 => temen_ir::FloatTy::F32,
                                        _ => temen_ir::FloatTy::F64,
                                    });
                                }
                                s
                            }
                            VBinOp::FloatCmp(shape, op) => vfloatcmp_sub(shape, op)
                                .ok_or(Error::Unsupported("v128 float cmp shape"))?,
                            VBinOp::Bit(op) => vbitbin_sub(op),
                            VBinOp::Swizzle => 14, // i8x16.swizzle
                            VBinOp::Sat(shape, op) => vsatbin_sub(shape, op)
                                .ok_or(Error::Unsupported("v128 sat shape/op"))?,
                            VBinOp::Narrow(shape, op) => vnarrow_sub(shape, op)
                                .ok_or(Error::Unsupported("v128 narrow shape"))?,
                            VBinOp::PMinMax(shape, op) => vpminmax_sub(shape, op)
                                .ok_or(Error::Unsupported("v128 pminmax shape"))?,
                            VBinOp::Avgr(shape) => {
                                vavgr_sub(shape).ok_or(Error::Unsupported("v128 avgr shape"))?
                            }
                            VBinOp::Dot => 186, // i32x4.dot_i16x8_s
                            VBinOp::DotI8 => unreachable!("handled above"),
                            VBinOp::ExtMul(shape, op) => vextmul_sub(shape, op)
                                .ok_or(Error::Unsupported("v128 extmul shape"))?,
                            VBinOp::Q15MulrSat => 130, // i16x8.q15mulr_sat_s
                        };
                        emit_simd(code, sub);
                        if let Some(ty) = nan_ty {
                            emit_canonical_nan(code, cx.local_of[next_val], ty, true);
                        }
                        set_result(cx, code, k, &mut next_val);
                    }
                }
            }
            Inst::VTernary { op, a, b, c } => match *op {
                VTernaryOp::Bitselect => {
                    get(code, cx, *a);
                    get(code, cx, *b);
                    get(code, cx, *c);
                    emit_simd(code, 82); // v128.bitselect
                    set_result(cx, code, k, &mut next_val);
                }
                VTernaryOp::Fma { .. } => {
                    return Err(Error::Unsupported("instruction outside the v1 subset"))
                }
            },
            Inst::VReduce { op, a } => {
                get(code, cx, *a);
                let sub = match *op {
                    VReduceOp::AnyTrue => 83, // v128.any_true
                    VReduceOp::AllTrue(shape) => {
                        valltrue_sub(shape).ok_or(Error::Unsupported("v128 all_true shape"))?
                    }
                    VReduceOp::Bitmask(shape) => {
                        vbitmask_sub(shape).ok_or(Error::Unsupported("v128 bitmask shape"))?
                    }
                };
                emit_simd(code, sub);
                set_result(cx, code, k, &mut next_val);
            }
            _ => return Err(Error::Unsupported("instruction outside the v1 subset")),
        }
        if next_val == val_before + 1 {
            let tz = softmmu::tz_of(inst, &align_tz, &consts);
            align_tz.push(tz);
        } else {
            align_tz.resize(next_val, 0);
        }
        consts.resize(next_val, None);
        if let Inst::ConstI64(v) = inst {
            consts[val_before] = Some(*v);
        }
    }
    debug_assert_eq!(next_val, block_start + value_types.len());
    debug_assert_eq!(
        align_tz.len(),
        block_start + value_types.len(),
        "align_tz must stay in lockstep with values"
    );

    match &b.term {
        Terminator::Br { target, args } => {
            emit_edge_maybe_xgroup(f, cx, code, split, k, *target, f.vals(*args));
        }
        Terminator::BrIf {
            cond,
            then_blk,
            then_args,
            else_blk,
            else_args,
        } => {
            get(code, cx, *cond);
            code.push(OP_IF);
            code.push(BLOCKTYPE_VOID);
            cx.depth += 1;
            // Each arm leaves: a branch, or an inter-group `return_call`.
            emit_edge_maybe_xgroup(f, cx, code, split, k, *then_blk, f.vals(*then_args));
            code.push(OP_ELSE);
            emit_edge_maybe_xgroup(f, cx, code, split, k, *else_blk, f.vals(*else_args));
            code.push(OP_END);
            cx.depth -= 1;
            code.push(OP_UNREACHABLE);
        }
        Terminator::BrTable {
            idx,
            targets,
            default,
        } => {
            // One landing block per distinct edge, which assigns its args: a switch's cases mostly
            // share a few (QuickJS's interpreter loop: 1837 cases, 300 distinct edges).
            let mut arms: Vec<(u32, &[temen_ir::ValIdx])> = Vec::new();
            let mut arm_of = std::collections::HashMap::new();
            let target_edges = f.edges(*targets);
            let labels: Vec<usize> = target_edges
                .iter()
                .chain(core::iter::once(default))
                .map(|&(target, args)| {
                    let key = (target, f.vals(args));
                    *arm_of.entry(key).or_insert_with(|| {
                        arms.push(key);
                        arms.len() - 1
                    })
                })
                .collect();
            for _ in &arms {
                code.push(OP_BLOCK);
                code.push(BLOCKTYPE_VOID);
                cx.depth += 1;
            }
            get(code, cx, *idx);
            code.push(OP_BR_TABLE);
            uleb(code, target_edges.len() as u64);
            for l in labels {
                uleb(code, l as u64); // the last is the default
            }
            for (target, args) in arms {
                code.push(OP_END);
                cx.depth -= 1;
                // The branch or `return_call` leaves this position unreachable; the next `end` follows.
                emit_edge_maybe_xgroup(f, cx, code, split, k, target, args);
            }
        }
        Terminator::Return(vals) => {
            for v in f.vals(*vals) {
                get(code, cx, *v);
            }
            code.push(OP_RETURN);
        }
        Terminator::Unreachable => {
            emit_trap(code, TRAP_UNREACHABLE);
        }
        Terminator::LongJmp { .. } => {
            return Err(Error::Unsupported("longjmp outside the v1 subset"));
        }
        // Tail calls. A tail call's callee results equal the caller's results (the verifier guarantees
        // it), so the callee's return type matches this emitted function's — the exact condition
        // `return_call`/`return_call.dyn` validate against. Same-tier (emitted callee) and indirect
        // tail calls lower to those **native tail-call opcodes**, which reuse the caller's frame (O(1)
        // stack) — matching the interpreter's frame-reusing `Op::TailCall`, so an unbounded tail loop
        // runs in constant space on both tiers instead of overflowing the wasm stack. The **cross-tier**
        // case can't: its result comes back from the host via `env.call_interp`, so it stays an ordinary
        // call + `return` (a bounded, one-deep bounce — no frame to reuse anyway).
        Terminator::ReturnCall { func, args } => {
            let args = f.vals(*args);
            let callee = &m.funcs[*func as usize];
            let n_results = callee.results.len();
            match wasm_of[*func as usize] {
                // Same-tier: a native `return_call` to the emitted function (win/env threaded).
                Some(widx) => {
                    code.push(OP_LOCAL_GET);
                    uleb(code, 0); // win
                    code.push(OP_LOCAL_GET);
                    uleb(code, 1); // env
                    for a in args {
                        get(code, cx, *a);
                    }
                    code.push(OP_RETURN_CALL);
                    uleb(code, widx as u64);
                }
                // #1110 cross-module tail call (emit-split): `func` is sibling-emitted — a native
                // `return_call_indirect` through the shared table (frame-reusing, like the direct form).
                None if is_xmod(*func as usize) => {
                    let ft = FuncType {
                        params: callee.params.clone(),
                        results: callee.results.clone(),
                    };
                    code.push(OP_LOCAL_GET);
                    uleb(code, 0); // win
                    code.push(OP_LOCAL_GET);
                    uleb(code, 1); // env
                    for a in args {
                        get(code, cx, *a);
                    }
                    code.push(OP_I32_CONST);
                    sleb32(code, *func as i32);
                    code.push(OP_I32_CONST);
                    sleb32(code, (table_size - 1) as i32);
                    code.push(0x71); // i32.and → mask into the table (invariant I2 constant)
                    code.push(OP_RETURN_CALL_INDIRECT);
                    uleb(code, indirect_type_index(types, &ft)? as u64);
                    uleb(code, 0); // table index 0
                }
                // Cross-tier: marshal args into the env scratch, `env.call_interp`, load results back
                // onto the stack, then return (the tail-call form of the mid-block cross-tier sequence).
                None => {
                    if !interp_leaf[*func as usize] {
                        return Err(Error::Unsupported(
                            "tail call to a non-emitted, non-leaf func",
                        ));
                    }
                    if slot_count(&callee.params).max(slot_count(&callee.results))
                        > XCALL_MAX_SLOTS as u64
                    {
                        return Err(Error::Unsupported("cross-tier tail-call arity too large"));
                    }
                    for (i, a) in args.iter().enumerate() {
                        code.push(OP_LOCAL_GET);
                        uleb(code, 1); // env
                        code.push(OP_I32_CONST);
                        sleb32(code, (ENV_SCRATCH_OFF + slot_off(&callee.params, i)) as i32);
                        code.push(0x6a); // i32.add → slot addr
                        get(code, cx, *a);
                        emit_slot_store(code, callee.params[i]);
                    }
                    if pic.is_some() {
                        emit_pic_got_i32(code, pic::PIC_GOT_REF_FUNC_BASE_OFF);
                        if *func != 0 {
                            code.push(OP_I32_CONST);
                            sleb32(code, *func as i32);
                            code.push(0x6a); // i32.add
                        }
                    } else {
                        code.push(OP_I32_CONST);
                        sleb32(code, *func as i32);
                    }
                    code.push(OP_LOCAL_GET);
                    uleb(code, 1); // env
                    code.push(OP_I32_CONST);
                    sleb32(code, ENV_SCRATCH_OFF as i32);
                    code.push(0x6a); // i32.add
                    code.push(OP_CALL);
                    uleb(code, 1); // func 1 = env.call_interp
                    for i in 0..n_results {
                        code.push(OP_LOCAL_GET);
                        uleb(code, 1); // env
                        code.push(OP_I32_CONST);
                        sleb32(
                            code,
                            (ENV_SCRATCH_OFF + slot_off(&callee.results, i)) as i32,
                        );
                        code.push(0x6a); // i32.add
                        emit_slot_load(code, callee.results[i]);
                    }
                    code.push(OP_RETURN);
                }
            }
        }
        // Indirect tail call: push win/env/args, mask the index into the identity table, then a native
        // `return_call.dyn` on the declared signature (wasm's signature check = the §3c type-id
        // check) — frame-reusing like the direct form. A cross-tier target resolves to its trampoline
        // slot (which itself bounces to `env.call_interp`); tail-calling the trampoline is still correct.
        Terminator::ReturnCallIndirect { ty, idx, args } => {
            code.push(OP_LOCAL_GET);
            uleb(code, 0); // win
            code.push(OP_LOCAL_GET);
            uleb(code, 1); // env
            for a in f.vals(*args) {
                get(code, cx, *a);
            }
            get(code, cx, *idx);
            if pic.is_some() {
                emit_pic_got_i32(code, pic::PIC_GOT_TABLE_MASK_OFF);
            } else {
                code.push(OP_I32_CONST);
                sleb32(code, (table_size - 1) as i32);
            }
            code.push(0x71); // i32.and → mask into the table
            code.push(OP_RETURN_CALL_INDIRECT);
            uleb(
                code,
                indirect_type_index(types, sig_of(&m.types, *ty))? as u64, // #922: interned index
            );
            uleb(code, 0); // table index 0
        }
    }
    Ok(())
}

fn set_result(cx: &FnCtx, code: &mut Vec<u8>, _k: usize, next_val: &mut usize) {
    code.push(OP_LOCAL_SET);
    uleb(code, cx.local_of[*next_val] as u64);
    *next_val += 1;
}

#[cfg(test)]
mod emit_cap_tests {
    use super::*;

    /// #1384: the host-set cap drops an over-cap function from the emit subset (it stays an
    /// interpreter leaf) and `0` restores the default, which admits it again.
    #[test]
    fn host_emit_cap_drops_oversized_functions() {
        let mut f = temen_ir::Func::new(vec![], vec![]);
        let insts: Vec<Inst> = (0..64).map(|_| Inst::ConstI64(1)).collect();
        let ret = f.ret(&[]);
        f.push_block(0, &[], &insts, ret);
        let m = temen_ir::Module {
            funcs: vec![f],
            ..Default::default()
        };
        let est = est_emitted_size(&m.funcs[0]);
        assert!(est > 0 && est < MAX_EST_EMITTED_FN_BYTES);
        let mut sub = vec![true];
        cap_oversized(&m, &mut sub);
        assert_eq!(sub, vec![true], "under the default cap: emitted");
        set_max_est_emitted_fn_bytes(est - 1);
        let mut sub = vec![true];
        cap_oversized(&m, &mut sub);
        assert_eq!(
            sub,
            vec![false],
            "over the host cap: kept on the interpreter"
        );
        set_max_est_emitted_fn_bytes(0);
        assert_eq!(max_est_emitted_fn_bytes(), MAX_EST_EMITTED_FN_BYTES);
        let mut sub = vec![true];
        cap_oversized(&m, &mut sub);
        assert_eq!(sub, vec![true], "0 restores the default");
    }
}

#[cfg(test)]
mod structure_tests {
    use super::*;

    /// The layout `Structure::of` gives the first function of `src`; `None` if it is irreducible.
    fn layout(src: &str) -> Option<Vec<Layout>> {
        let m = temen_text::parse_module(src).expect("parse");
        Structure::of(&m.funcs[0]).map(|(_, layout)| layout)
    }

    use Layout::{Block, Code, End, Loop};

    #[test]
    fn a_diamond_nests_its_arms_and_their_join_under_the_entry() {
        let src = "func (i32) -> (i32) {
            block 0 (v0: i32) { br_if v0 1(v0) 2(v0) }
            block 1 (v1: i32) { br 3(v1) }
            block 2 (v2: i32) { br 3(v2) }
            block 3 (v3: i32) { return v3 }
        }";
        // Reverse postorder is 0, 2, 1, 3: the join's `block` is outermost, the arms' inside it.
        let want = [
            Block,
            Block,
            Block,
            Code(0),
            End,
            Code(2),
            End,
            Code(1),
            End,
            Code(3),
        ];
        assert_eq!(layout(src).unwrap(), want);
    }

    #[test]
    fn a_loop_header_opens_a_loop_around_the_blocks_it_dominates() {
        let src = "func (i32) -> (i32) {
            block 0 (v0: i32) { br 1(v0) }
            block 1 (v1: i32) { br_if v1 2(v1) 3(v1) }
            block 2 (v2: i32) { br 1(v2) }
            block 3 (v3: i32) { return v3 }
        }";
        let want = [
            Block,
            Code(0),
            End,
            Loop,
            Block,
            Block,
            Code(1),
            End,
            Code(3),
            End,
            Code(2),
            End,
        ];
        assert_eq!(layout(src).unwrap(), want);
    }

    #[test]
    fn a_loop_with_two_entries_is_irreducible() {
        let src = "func (i32) -> (i32) {
            block 0 (v0: i32) { br_if v0 1(v0) 2(v0) }
            block 1 (v1: i32) { br_if v1 2(v1) 3(v1) }
            block 2 (v2: i32) { br_if v2 1(v2) 3(v2) }
            block 3 (v3: i32) { return v3 }
        }";
        assert_eq!(layout(src), None);
    }

    #[test]
    fn a_block_the_entry_cannot_reach_keeps_the_dispatcher() {
        let src = "func (i32) -> (i32) {
            block 0 (v0: i32) { br 2(v0) }
            block 1 (v1: i32) { br 2(v1) }
            block 2 (v2: i32) { return v2 }
        }";
        assert_eq!(layout(src), None);
    }

    #[test]
    fn the_dispatcher_lays_every_block_under_one_loop() {
        let want = [
            Loop,
            Block,
            Block,
            Layout::Dispatch,
            End,
            Code(0),
            End,
            Code(1),
            End,
        ];
        assert_eq!(Layout::dispatcher(2), want);
    }

    #[test]
    fn slot_trampoline_bundle_validates_dedups_types_and_skips_v128() {
        let p0 = [ValType::I64];
        let r0 = [ValType::I64];
        let p1 = [ValType::I32, ValType::F64];
        let r1 = [ValType::F32];
        let pv = [ValType::V128];
        let slots: Vec<(u32, &[ValType], &[ValType])> = vec![
            (3, &p0, &r0),
            (7, &p0, &r0), // duplicate signature: shares type index with slot 3
            (11, &p1, &r1),
            (19, &pv, &r0), // v128 skipped, not an error
        ];
        let wasm = emit_slot_trampoline_bundle(&slots, false).expect("bundle emit");
        assert!(!wasm.is_empty());
        wasmparser::Validator::new()
            .validate_all(&wasm)
            .expect("valid wasm");
        // Verify exports t3, t7, t11 present and t19 omitted.
        let mut exports = Vec::new();
        for payload in wasmparser::Parser::new(0).parse_all(&wasm) {
            if let wasmparser::Payload::ExportSection(r) = payload.expect("parse") {
                for e in r {
                    exports.push(e.expect("export").name.to_string());
                }
            }
        }
        assert_eq!(exports, vec!["t3", "t7", "t11"]);

        // Empty or all-skipped input yields empty Vec.
        let empty = emit_slot_trampoline_bundle(&[(0, &pv, &r0)], true).expect("empty bundle");
        assert!(empty.is_empty());
    }
}
