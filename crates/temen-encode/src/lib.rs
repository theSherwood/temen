//! Binary encoding for the IR (`DESIGN.md` §3a). LEB128 + block-local indices; no
//! bespoke compression. The design goal is that decode and verify *fuse* into one
//! linear pass; this crate is the decode half (verification lives in `temen-verify`).
//!
//! Two dialects share the container (v9), split by a header flags byte: the **runnable
//! module** (`encode_module`/`decode_module` — the untrusted-input TCB path, `.temen`) and
//! the **object / link unit** (`encode_unit`/`decode_unit` — the linker's pre-link form,
//! `.temeno`), which may additionally carry `data.ptr` relocations, data exports, and the
//! link-form `data.self`/`data.sym`/`data.top` instructions. `decode_module` rejects an
//! object at the header, so link scaffolding is unreachable from the runtime load path.
//!
//! Opcode map (one byte): families are laid out in contiguous ranges so the encoder
//! is `base + op.index()` and the decoder is a range match:
//!   `0x10..` constants · `0x20..` i32 arith · `0x30` i32 eqz · `0x31..` i32 cmp ·
//!   `0x40..` i64 arith · `0x50` i64 eqz · `0x51..` i64 cmp · `0x60..` convert ·
//!   `0x70` select · `0x80..` terminators.
//!
//! **Decoding is escape-TCB and untrusted-input-facing:** it must reject malformed
//! input with `Err` and **never panic, never OOM, always terminate** on arbitrary
//! bytes (fuzzed in the `temen` crate). We therefore never pre-allocate from an
//! untrusted count, and we reject counts that cannot fit in the remaining bytes.
#![forbid(unsafe_code)]
// `no_std` + `alloc` so the encoder runs **in-sandbox**: a guest specializes a module with
// `temen-peval` and serializes the residual here before submitting it to the §22 `Jit` capability
// (DESIGN.md §20c — guest-side specialization). The test harness still gets `std`; dependents
// are unaffected (they bring their own `std`). Matches `temen-ir`/`temen-verify`/`temen-peval`.
#![cfg_attr(not(test), no_std)]

extern crate alloc;

use alloc::borrow::ToOwned;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use temen_ir::{
    AtomicRmwOp, BinOp, Block, BlockIdx, CastOp, CmpOp, ConvOp, Data, DataExport, DataPtr,
    DataPtrTarget, DebugInfo, Encoding, Export, FBinOp, FCmpOp, FToI, FUnOp, Field, FloatTy, Func,
    FuncIdx, FuncName, IToF, Import, Inst, IntTy, IntUnOp, LoadOp, Loc, Memory, Module, Ordering,
    ProducerBlob, SsaLoc, StoreOp, Terminator, TypeDef, TypeEntry, VBinOp, VBitBinOp, VCvtOp,
    VFCmpOp, VFloatBinOp, VFloatUnOp, VICmpOp, VIntBinOp, VIntUnOp, VNarrowOp, VPMinMaxOp,
    VReduceOp, VSatBinOp, VShape, VShiftOp, VTernaryOp, VUnOp, VWidenOp, ValIdx, ValType, VarInfo,
    VarLoc,
};

/// Decode the atomic/fence memory-ordering byte (its [`Ordering::index`]).
fn ord_from(b: u8, op: u8) -> Result<Ordering, DecodeError> {
    Ordering::from_index(b).ok_or(DecodeError::BadOpcode(op))
}

/// Encode an [`IntTy`] as the atomic `ty` byte (`0` = i32, `1` = i64).
fn int_ty_byte(ty: IntTy) -> u8 {
    match ty {
        IntTy::I32 => 0,
        IntTy::I64 => 1,
    }
}

/// Decode the atomic `ty` byte; any other value is a malformed opcode payload.
fn int_ty_from(b: u8, op: u8) -> Result<IntTy, DecodeError> {
    match b {
        0 => Ok(IntTy::I32),
        1 => Ok(IntTy::I64),
        _ => Err(DecodeError::BadOpcode(op)),
    }
}

mod op {
    // Value types.
    pub const T_I32: u8 = 0;
    pub const T_I64: u8 = 1;
    pub const T_F32: u8 = 2;
    pub const T_F64: u8 = 3;
    pub const T_V128: u8 = 4;
    pub const T_REF: u8 = 5; // opaque 64-bit reference (GC forward-compat reservation)
    pub const T_CAP: u8 = 6; // capability-handle marker (§3.5, i32-width; Invariant #8 boundary translation)

    // Constants.
    pub const CONST_I32: u8 = 0x10;
    pub const CONST_I64: u8 = 0x11;
    pub const CONST_F32: u8 = 0x12; // + 4 raw bytes (LE bits)
    pub const CONST_F64: u8 = 0x13; // + 8 raw bytes (LE bits)

    // Unary integer ops (`base + IntUnOp index`, 0..=5).
    pub const I32_UN: u8 = 0x14;
    pub const I32_UN_END: u8 = 0x19;
    pub const I64_UN: u8 = 0x1A;
    pub const I64_UN_END: u8 = 0x1F;

    // Family bases (each op is `base + op.index()`) and their inclusive range ends.
    // v16 (#2585): an integer binary or compare family's one-byte opcodes are its immediate forms,
    // which folded images hold four to one over the register forms: `a`, then the immediate as an
    // sleb (an `i32` one must fit `i32`). The register form is the byte after the range, then the
    // `BinOp`/`CmpOp` index byte, `a` and `b`.
    pub const I32_BIN_IMM: u8 = 0x20; // + BinOp index (0..=14)
    pub const I32_BIN_IMM_END: u8 = 0x2E;
    pub const I32_BIN: u8 = 0x2F;
    // 0x30 (was I32_EQZ): retired in v21 (#3491) — subsumed by `i32.eq v 0` (`I32_CMP_IMM`).
    pub const I32_CMP_IMM: u8 = 0x31; // + CmpOp index (0..=9)
    pub const I32_CMP_IMM_END: u8 = 0x3A;
    pub const I32_CMP: u8 = 0x3B;
    pub const I64_BIN_IMM: u8 = 0x40;
    pub const I64_BIN_IMM_END: u8 = 0x4E;
    pub const I64_BIN: u8 = 0x4F;
    // 0x50 (was I64_EQZ): retired in v21 (#3491) — subsumed by `i64.eq v 0` (`I64_CMP_IMM`).
    pub const I64_CMP_IMM: u8 = 0x51;
    pub const I64_CMP_IMM_END: u8 = 0x5A;
    pub const I64_CMP: u8 = 0x5B;

    // Conversions.
    pub const EXTEND_I32_S: u8 = 0x60;
    pub const EXTEND_I32_U: u8 = 0x61;
    pub const WRAP_I64: u8 = 0x62;
    // 0x63 (was IMPORT_ATTACH): consolidated into the call/cap band at 0x7E in the wire rev
    // (#900). Left as a gap — not reused.

    pub const SELECT: u8 = 0x70;

    // Consolidated call/cap/import/reflection band (0x73..=0x7E), wire rev (#900) stage 5.
    // The scattered call/cap/import single-ops (formerly at 0x0A..=0x0E and 0x63) were pulled
    // into this one coherent family, reusing the opcode gaps the earlier cuts freed.
    pub const CALL: u8 = 0x73; // direct call: uleb funcidx, then arg idx-list
    pub const CALL_INDIRECT: u8 = 0x74; // sig type-idx (interned), idx, arg idx-list
    pub const REF_FUNC: u8 = 0x75; // uleb funcidx -> i32 funcref
    pub const CALL_IMPORT_DYN: u8 = 0x76; // v21 (#3492): iface type idx, op, handle operand, arg idx-list
    pub const EXPORT_HANDLE: u8 = 0x77; // v7 §3.5: impl-export idx -> i32 handle
    pub const CAP_SELF_TYPE_ID: u8 = 0x78; // v7 §3.5: type idx -> i32 runtime type_id
    pub const CAP_CALL: u8 = 0x79; // type_id, op, sig type-idx, handle, arg idx-list
    pub const CAP_SELF_COVERS: u8 = 0x7A; // v7 §3.5: handle operand, type idx -> i32 covers
    pub const CALL_SYM: u8 = 0x7B; // v21 (#3492): import idx, handle, arg idx-list
    pub const CALL_IMPORT: u8 = 0x7C; // v21 (#3492): import idx, op, arg idx-list
    pub const FMA: u8 = 0x7D; // scalar fused multiply-add: ty byte (0=f32,1=f64), a, b, c
    pub const IMPORT_ATTACH: u8 = 0x7E; // v4: import idx, handle operand idx -> i32 status
                                        // 0x7F (was CAP_SELF_LABEL), 0xBE (was CAP_SELF_ATTEST): retired in the wire rev
                                        // (#900) — the `self.*` reflection ops are now `call.cap CAP_SELF op N`. Left as
                                        // gaps — not renumbered, not reused.

    // v9 link-form data addresses (D-LINK), decodable **only in the object dialect** (header
    // flag bit 0): a runnable module never carries them — `link` rewrites each to `ConstI64`.
    pub const DATA_SELF: u8 = 0x07; // uleb offset -> i64 (own-data address)
    pub const DATA_SYM: u8 = 0x08; // SymId, sleb addend, tls flag -> i64 (cross-unit)
    pub const DATA_TOP: u8 = 0x09; // (no payload) -> i64 (post-link top-of-data)
                                   // The link-form function reference (#2203), object dialect only like the three above: `link`
                                   // rewrites it to `ref.func`.
    pub const REF_SYM: u8 = 0x0A; // SymId -> i32 funcref (cross-unit)

    // Memory ops. Each carries: address operand, [value operand for stores], and an
    // immediate uleb offset. (The wire-rev cut dropped the write-only alignment-hint byte;
    // no verifier or backend read it. Natural-alignment traps are width-derived.)
    pub const STORE: u8 = 0x84; // + StoreOp index (0..=8) -> 0x84..=0x8C
    pub const STORE_END: u8 = 0x8C;
    // Bulk-memory ops (D62): dst, src/val, len operand idxs (uleb). No sub-index.
    pub const MEM_COPY: u8 = 0x8D; // dst, src, len (overlap-safe in v21, #3491)
                                   // 0x8E (was MEM_MOVE): retired in v21 (#3491) — unified into overlap-safe `MEM_COPY`.
    pub const MEM_FILL: u8 = 0x8F; // dst, val, len
    pub const LOAD: u8 = 0xF0; // + LoadOp index (0..=13) -> 0xF0..=0xFD
    pub const LOAD_END: u8 = 0xFD;

    // Float families.
    pub const F32_BIN: u8 = 0x90; // + FBinOp index (0..=6)
    pub const F32_BIN_END: u8 = 0x96;
    pub const F32_UN: u8 = 0x98; // + FUnOp index (0..=6)
    pub const F32_UN_END: u8 = 0x9E;
    pub const F64_BIN: u8 = 0xA0;
    pub const F64_BIN_END: u8 = 0xA6;
    pub const F64_UN: u8 = 0xA8;
    pub const F64_UN_END: u8 = 0xAE;
    pub const F32_CMP: u8 = 0xB0; // + FCmpOp index (0..=5)
    pub const F32_CMP_END: u8 = 0xB5;
    pub const F64_CMP: u8 = 0xB8;
    pub const F64_CMP_END: u8 = 0xBD;
    pub const CAST: u8 = 0xC0; // + CastOp index (0..=5)
    pub const CAST_END: u8 = 0xC5;
    // §12 atomics. Each carries `ty` byte (0 = i32, 1 = i64), [rmw op], `order` byte (v21, #3494),
    // then operand idxs + offset.
    pub const ATOMIC_LOAD: u8 = 0xC6; // ty, order, addr, offset
    pub const ATOMIC_STORE: u8 = 0xC7; // ty, order, addr, value, offset
    pub const ATOMIC_RMW: u8 = 0xC8; // ty, AtomicRmwOp index, order, addr, value, offset
    pub const ATOMIC_CMPXCHG: u8 = 0xC9; // ty, order, addr, expected, replacement, offset

    // §12 fibers (stack switching).
    // 0xBF is a retired opcode gap: it was CONT_RESUME_BLOCK (I48 blocking variant), now folded
    // into CONT_RESUME's trailing `block` flag byte. Left unassigned, not renumbered.
    pub const CONT_NEW: u8 = 0xCA; // func (funcref idx), sp (data-stack base)
    pub const CONT_RESUME: u8 = 0xCB; // k, arg, block (1 byte: 0 = cont.resume, 1 = cont.resume.block)
    pub const SUSPEND: u8 = 0xCC; // value
    pub const THREAD_SPAWN: u8 = 0xCD; // func (funcidx), arg -> i32 handle
    pub const THREAD_JOIN: u8 = 0xCE; // handle -> i64 result
    pub const ATOMIC_WAIT: u8 = 0xCF; // ty, addr, expected, timeout -> i32 status
    pub const FTOI: u8 = 0xD0; // saturating trunc_sat: + FToI index (0..=7)
    pub const FTOI_END: u8 = 0xD7;
    pub const FTOI_TRAP: u8 = 0xD8; // trapping trunc: + FToI index (0..=7)
    pub const FTOI_TRAP_END: u8 = 0xDF;
    pub const ITOF: u8 = 0xE0; // + IToF index (0..=7)
    pub const ITOF_END: u8 = 0xE7;
    pub const ATOMIC_NOTIFY: u8 = 0xE8; // addr, count -> i32 woken
    pub const ATOMIC_FENCE: u8 = 0xE9; // order byte

    // 0xEA reserved: retired `gc.roots` (#3188); decodes as `BadOpcode`.
    pub const VCPU_TLS_GET: u8 = 0xEB; // §12 per-vCPU TLS register: () -> i64
    pub const VCPU_TLS_SET: u8 = 0xEC; // §12 per-vCPU TLS register: val -> ()
                                       // 0xED reserved: retired `durable.shadow_base` (#3319); decodes as `BadOpcode`.
    pub const SETJMP: u8 = 0xEE; // <setjmp.h>: buf -> i32 (0, or the longjmp value on re-entry)
                                 // 0xEF (was instruction LONGJMP): retired in v21 (#3494) — moved to terminator `TERM_LONGJMP` (0x87).

    // §17 SIMD (D58). One prefix byte, then a sub-opcode (à la wasm's 0xFD) — keeps the
    // crowded primary opcode space free. Each `simd::*` sub-op's payload is documented inline.
    pub const SIMD: u8 = 0xFE;
    pub mod simd {
        pub const CONST: u8 = 0x00; // + 16 raw value bytes (LE)
        pub const LOAD: u8 = 0x01; // addr, offset (uleb) — `LoadOp::V128`
        pub const STORE: u8 = 0x02; // addr, value, offset — `StoreOp::V128`
        pub const SPLAT: u8 = 0x03; // shape, a
        pub const EXTRACT_LANE: u8 = 0x04; // shape, lane (byte), signed (byte), a
        pub const REPLACE_LANE: u8 = 0x05; // shape, lane (byte), a, b
        pub const VINT_BIN: u8 = 0x06; // shape, op, a, b
        pub const VFLOAT_BIN: u8 = 0x07; // shape, op, a, b
        pub const VFLOAT_UN: u8 = 0x08; // shape, op, a
        pub const VBIT_BIN: u8 = 0x09; // op, a, b
        pub const NOT: u8 = 0x0A; // a
        pub const BITSELECT: u8 = 0x0B; // a, b, mask
        pub const SHUFFLE: u8 = 0x0C; // 16 lane bytes, a, b
        pub const SWIZZLE: u8 = 0x0D; // a, b
                                      // 0x0E (was WIDTH_BYTES): retired in the wire rev (#900). Left as a gap — not reused.
        pub const VINT_CMP: u8 = 0x0F; // shape, op, a, b
        pub const VFLOAT_CMP: u8 = 0x10; // shape, op, a, b
        pub const VSHIFT: u8 = 0x11; // shape, op, a (v128), amt (i32)
        pub const VINT_UN: u8 = 0x12; // shape, op, a
        pub const VANY_TRUE: u8 = 0x13; // a -> i32
        pub const VALL_TRUE: u8 = 0x14; // shape, a -> i32
        pub const VBITMASK: u8 = 0x15; // shape, a -> i32
        pub const VSAT_BIN: u8 = 0x16; // shape, op, a, b
        pub const VWIDEN: u8 = 0x17; // shape (result), op, a
        pub const VNARROW: u8 = 0x18; // shape (result), op, a, b
        pub const VCONVERT: u8 = 0x19; // op, a
        pub const VPMINMAX: u8 = 0x1A; // shape, op, a, b
        pub const VPOPCNT: u8 = 0x1B; // a (i8x16 implicit)
        pub const VAVGR: u8 = 0x1C; // shape, a, b
        pub const VDOT: u8 = 0x1D; // a, b (i16x8 -> i32x4 implicit)
        pub const VDOT_I8: u8 = 0x22; // a, b (i8x16 -> i16x8 implicit)
        pub const VEXTMUL: u8 = 0x1E; // shape (wide), op (VWidenOp), a, b
        pub const VEXTADD: u8 = 0x1F; // shape (wide), signed (u8), a
        pub const VQ15MULR: u8 = 0x20; // a, b (i16x8 implicit)
        pub const VFMA: u8 = 0x21; // shape, neg (u8), a, b, c
    }

    // Terminators (decoded in a separate context from instruction opcodes).
    pub const BR: u8 = 0x80;
    pub const BR_IF: u8 = 0x81;
    pub const BR_TABLE: u8 = 0x82; // v21 (#3493): idx, default, table_len, nruns, runs...
    pub const RETURN: u8 = 0x83;
    pub const RETURN_CALL: u8 = 0x85; // uleb funcidx, arg idx-list
    pub const RETURN_CALL_INDIRECT: u8 = 0x86; // sig type-idx (interned), idx, arg idx-list
    pub const TERM_LONGJMP: u8 = 0x87; // v21 (#3494): buf (i64), val (i32) -> !
    pub const UNREACHABLE: u8 = 0x8F;
}

/// The unified **TEMEN wire header** (`WIRE.md`) shared by every temen on-disk format — module,
/// object, snapshot, fs-image, … — so one sniff identifies any temen blob and dispatches on `kind`.
///
/// Layout (16 bytes, little-endian):
/// ```text
/// [0..8)   MAGIC   = b"TEMEN\0\0\0"
/// [8..10)  kind    : u16  — what the payload IS (the WIRE.md kind registry)
/// [10..12) version : u16  — the payload's format version, per kind
/// [12..16) flags   : u32  — per-kind modifiers; reserved bits fail closed
/// ```
/// The reader checks only the magic; every consumer enforces its own `kind`/`version`/`flags`
/// (fail-closed) at the header, before reading a single payload byte. Unknown kinds are never
/// dispatched — an execution path accepts exactly its expected kind.
pub mod wire {
    use alloc::vec::Vec;

    /// Container magic: `"TEMEN"` NUL-padded to 8 bytes.
    pub const MAGIC: [u8; 8] = *b"TEMEN\0\0\0";
    /// Total header length.
    pub const HEADER_LEN: usize = 16;

    // Core, stable kinds (`0x0000..=0x00FF`). The full registry + reserved ranges: WIRE.md.
    /// A runnable module (`encode_module`/`decode_module`).
    pub const KIND_MODULE: u16 = 0x0000;
    /// A link unit / object — the pre-link dialect (`encode_unit`/`decode_unit`).
    pub const KIND_OBJECT: u16 = 0x0001;
    /// A §12 durable-snapshot artifact (`temen-snapshot`).
    pub const KIND_SNAPSHOT: u16 = 0x0002;
    /// A filesystem image (`temen-fs::encode_image`).
    pub const KIND_FS_IMAGE: u16 = 0x0003;
    /// Reserved (WIRE.md): a container of self-delimited sub-blobs. Not yet implemented.
    pub const KIND_BUNDLE: u16 = 0x0004;

    /// A parsed header.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Header {
        pub kind: u16,
        pub version: u16,
        pub flags: u32,
    }

    /// Why a header failed to parse. Kind/version/flags policy is the caller's (per-format).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum HeaderError {
        /// Fewer than [`HEADER_LEN`] bytes.
        Truncated,
        /// The first 8 bytes are not [`MAGIC`].
        BadMagic,
    }

    /// Append a header for `kind`/`version`/`flags`.
    pub fn write_header(out: &mut Vec<u8>, kind: u16, version: u16, flags: u32) {
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
    }

    /// Parse the header, returning it and the payload after it. Checks only the magic.
    pub fn read_header(bytes: &[u8]) -> Result<(Header, &[u8]), HeaderError> {
        if bytes.len() < HEADER_LEN {
            return Err(HeaderError::Truncated);
        }
        if bytes[..8] != MAGIC {
            return Err(HeaderError::BadMagic);
        }
        let kind = u16::from_le_bytes([bytes[8], bytes[9]]);
        let version = u16::from_le_bytes([bytes[10], bytes[11]]);
        let flags = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        Ok((
            Header {
                kind,
                version,
                flags,
            },
            &bytes[HEADER_LEN..],
        ))
    }

    /// Cheap sniff: `Some(kind)` when the bytes carry a well-formed TEMEN header, else `None`.
    pub fn sniff_kind(bytes: &[u8]) -> Option<u16> {
        read_header(bytes).ok().map(|(h, _)| h.kind)
    }

    /// True for an encoded module **or** object blob (the two module-dialect kinds).
    pub fn is_module_blob(bytes: &[u8]) -> bool {
        matches!(sniff_kind(bytes), Some(KIND_MODULE | KIND_OBJECT))
    }
}
// v15 (#2667) gives `thread.join` two results, `(status, value)`, where it had one. Its encoding is
// unchanged, but every value after a join numbers one higher, so a v14 stream would decode into a
// different program: the bump makes the decoder refuse it. Every committed asset is re-encoded.
// v14 (#2454) lets a block use a value of a block that dominates it. Each block header gains its
// **parent** in a dominator tree the producer supplies, written as a distance back (the entry writes
// 0), and after its params a **capture list**: `(distance back to an ancestor, value index)` pairs,
// which take the block-local indices after the params. A block-local module is the case where every
// parent is the entry and no block captures. Every committed asset is re-encoded.
// v13 (#1830) adds the **data-image funcref slots** to both dialects, directly after the data
// segments: the offsets at which the image holds a function index, which `link` records as it bakes
// each `data.funcref`. A linked module otherwise keeps no record of which of its data bytes are
// function indices, and an analysis of the functions a `call.dyn` can reach (the JIT's fork
// instrumentation, link-time DCE) must know. Every committed asset is regenerated.
// The object dialect gained the `ref.sym` opcode (#2203) within v13: it changes no existing
// encoding, so every earlier v13 stream decodes as before, the runnable dialect is unchanged, and
// a decoder that predates it rejects a unit carrying one (`BadOpcode`).
// v12 (#1715) adds **thread-local templates** to the object dialect: a section of the unit's
// `_Thread_local` initial bytes (after `data.funcref`), and a `tls` flag byte on `data.ptr` entries,
// data exports, and the `data.self`/`data.sym` opcodes. The runnable dialect is unchanged byte for
// byte after the version; the bump retires v11 readers, and every committed asset is regenerated.
// v10 (CALLS.md 7.4) adds the impl-export **`threaded` policy byte** — the provider's own
// concurrency-policy declaration (`0` = single, `1` = threaded), one uleb after each offer's op
// list. Any other value is a decode error (fail-closed, like every reserved encoding). v10 briefly
// carried the format's one **compatibility window** — the decoder also accepted v9 (whose
// impl-exports, lacking the policy byte, read as `single`) to keep the committed `.temen` assets
// loading until they regenerated. The wire rev (#900) regenerated every asset onto v10, so the
// window is retired: the decoder is back to accepting the exact current `VERSION` only.
// v9 added the **flags byte** (directly after the version) and the **object dialect** (flag bit 0):
// a serialized *link unit* — the binary twin of a pre-link text unit (named consumer: the external
// toolchain blocked on format standardization, owner-approved 2026-07-30). An object file may carry
// the constructs `link` resolves away: the `data.ptr` relocation section (after data), the
// data-export section (after exports), and the three link-form data-address opcodes
// (`data.self`/`data.sym`/`data.top`). The runnable dialect (flag 0) is bit-for-bit v8 after the
// flags byte, and `decode_module` — the untrusted-input TCB path — rejects the object flag at the
// header, before any section is read: link scaffolding stays unreachable from the runtime load
// path. Objects decode via `decode_unit` (tooling; held to the same never-panic bar). Reserved
// flag bits are fail-closed.
// v3 adds the first-class **export section** (named function entry points: name + funcidx), the
// runtime-`Module` analogue of a link unit's exports — so an embedder can `call("main")` by name.
// The decoder accepts only the exact current `VERSION`, so the bump simply retires v2 readers; there
// is no in-place v2 blob to stay compatible with.
// v7 (IMPORTS.md §3.5) reshapes the import section — two-level names (`ns`, `name`) and a
// type-section **shape reference** (`func <t>` / `interface <t>`) replacing the inline signature —
// gives interface elements **required op names** (the coverage-binding contract), adds the
// `call.import` consumer-local `op` immediate, the dynamic-mode `call.import` form (type-section
// reference + runtime handle), `export.handle`, the `self.type_id`/`covers` reflection ops,
// and reserves the `cap` value type (i32-width handle marker, translation deferred).
// v6 adds the **interface section** (OQ3: module-level interface declarations — each entry an
// ordered op-signature list) and the impl-export `iface` reference (an offer declares which
// interface it implements; the verifier checks it does, exactly).
// v5 adds the **impl-export section** (provider-side interface offers, IMPORTS.md §3.2): name +
// one funcidx per op — op signatures derive from the named functions' declared types, so the wire
// carries indices only, never duplicated signatures.
// v4 adds the per-import binding **mode** byte (`required`/`rebindable`, IMPORTS.md phase 2) and the
// `import.attach` opcode — the reflect-then-attach discovery pattern over executable imports.
// v3 adds the first-class **export section** (named function entry points: name + funcidx).
// v2 adds the §7 import section (name + op signature per import) and the `call.import` opcode, so a
// separately-compiled unit can be serialized with its symbols **still unresolved** — the precondition
// for host-assisted dynamic linking (DESIGN.md §22: the loader resolves a guest-shipped blob's imports
// against a symbol table, then re-verifies). v1 was always import-free (imports resolved pre-encode).
// v16 (#2585) adds the immediate forms of the integer binary and compare ops (`IntBinImm`,
// `IntCmpImm`): an op whose right operand is a constant carries it, instead of naming a constant
// instruction. They take the families' one-byte opcodes, and the register forms move to one opcode
// per family and an op byte.
// v17 (#2596) prefixes each function body with its length in bytes, so a decoder finds every body
// without decoding the ones before it, and decodes them on threads. An emitter that writes a body
// before it knows the length may pad the length's LEB128 (a placeholder it patches).
// v20 (#3472) interns all module/unit symbol names into a contiguous module-level `SymTable`
// (`SymId(u32)` handles referenced by header sections and object-dialect `DATA_SYM`/`REF_SYM`) and
// emits verified object-only `HeaderPicFacts` before function bodies so PIC layout & dependency
// closure run in O(header) without scanning function bodies.
// v21 (#3491, #3492, #3493, #3494) retires `I32_EQZ`/`I64_EQZ`/`MEM_MOVE`/inst-`LONGJMP`, adds
// `TERM_LONGJMP` (0x87), adds an `Ordering` byte to the 4 atomic memory ops, drops the redundant
// `.sig` index from `CALL_IMPORT`/`CALL_SYM`/`CALL_IMPORT_DYN`, interns function signatures in a
// module-level pool (`func_sig_pool` + `func_sigs`) while omitting duplicate `blocks[0].params`,
// and run-length-encodes `br_table` target lists.
const VERSION: u16 = 22;

/// Anti-OOM cap on the logical entry count of a single `br_table` (`#3493`).
pub const MAX_BR_TABLE_LEN: usize = 1 << 16;

/// Maximum length of a single RLE `br_table` run (`1..=127`, 1-byte ULEB128; bounds worst-case
/// wire-to-AST amplification to <= 64 entries/byte so untrusted fuzz inputs cannot OOM).
pub const MAX_BR_TABLE_RUN: u32 = 127;

// The object dialect is its own header `kind` (`wire::KIND_OBJECT`), not a flag bit.

/// Valid bitmask for [`HeaderPicFacts::flags`] (`temen_ir::pic_flag::*` bits 0..=5).
pub const PIC_FLAGS_VALID_MASK: u8 = temen_ir::pic_flag::USES_REF_FUNC
    | temen_ir::pic_flag::USES_THREADS
    | temen_ir::pic_flag::USES_FIBERS
    | temen_ir::pic_flag::USES_SETJMP
    | temen_ir::pic_flag::USES_DATA_SELF
    | temen_ir::pic_flag::USES_TLS_SELF;

/// Index into a module/unit's interned [`SymTable`] (wire v20, `#3472`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SymId(pub u32);

/// Borrowed lightweight view over a decoded [`SymTable`] (zero heap allocations, `Copy`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SymTableRef<'a> {
    blob: &'a [u8],
    ends: &'a [u32],
}

impl<'a> SymTableRef<'a> {
    /// Empty symbol table view.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            blob: &[],
            ends: &[],
        }
    }

    /// Construct a view from a raw symbol blob slice and cumulative end offsets.
    #[inline]
    pub const fn from_parts(blob: &'a [u8], ends: &'a [u32]) -> Self {
        Self { blob, ends }
    }

    /// Number of interned symbols.
    #[inline]
    pub const fn len(&self) -> usize {
        self.ends.len()
    }

    /// True if the table holds zero symbols.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Raw bytes for symbol `id`, or `None` if out of range.
    #[inline]
    pub fn get(&self, id: SymId) -> Option<&'a [u8]> {
        let i = id.0 as usize;
        let end = *self.ends.get(i)? as usize;
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        self.blob.get(start..end)
    }

    /// UTF-8 symbol string for `id`, failing closed on out-of-range index or invalid UTF-8.
    #[inline]
    pub fn get_str(&self, id: SymId) -> Result<&'a str, DecodeError> {
        let bytes = self.get(id).ok_or(DecodeError::BadSymId(id.0))?;
        core::str::from_utf8(bytes).map_err(|_| DecodeError::BadUtf8)
    }
}

/// Zero-copy wire symbol table (wire v20, `#3472`): borrows all symbol bytes as one contiguous
/// `&'a [u8]` slice directly from the wire buffer with a single flat `ends: Vec<u32>` offset table.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SymTable<'a> {
    blob: &'a [u8],
    ends: Vec<u32>,
}

impl<'a> SymTable<'a> {
    /// Empty symbol table.
    #[inline]
    pub fn empty() -> Self {
        Self {
            blob: &[],
            ends: Vec::new(),
        }
    }

    /// Borrow a lightweight `Copy` [`SymTableRef`] view.
    #[inline]
    pub fn as_ref(&self) -> SymTableRef<'_> {
        SymTableRef {
            blob: self.blob,
            ends: &self.ends,
        }
    }

    /// Number of interned symbols.
    #[inline]
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// True if the table holds zero symbols.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Raw bytes for symbol `id`, or `None` if out of range.
    #[inline]
    pub fn get(&self, id: SymId) -> Option<&'a [u8]> {
        let i = id.0 as usize;
        let end = *self.ends.get(i)? as usize;
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        self.blob.get(start..end)
    }

    /// UTF-8 symbol string for `id`, failing closed on out-of-range index or invalid UTF-8.
    #[inline]
    pub fn get_str(&self, id: SymId) -> Result<&'a str, DecodeError> {
        let bytes = self.get(id).ok_or(DecodeError::BadSymId(id.0))?;
        core::str::from_utf8(bytes).map_err(|_| DecodeError::BadUtf8)
    }

    /// Consume the table and return its owned cumulative end-offset vector (for lazy wire decoders
    /// that keep `wire: Arc<[u8]>` + `sym_blob_span` without copying symbol bytes).
    #[inline]
    pub fn into_ends(self) -> Vec<u32> {
        self.ends
    }
}

/// Object-dialect header PIC facts (wire v20, `#3472`): deduplicated symbol references and unit
/// feature flags emitted in canonical `PicLayout::from_module` + `pic_unit_flags` order.
/// Verified fail-closed against all function bodies by `temen_verify::verify_scanned_module`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HeaderPicFacts {
    pub data_syms: Vec<(SymId, bool)>,
    pub ref_syms: Vec<SymId>,
    pub call_syms: Vec<u32>,
    pub uses_data_top: bool,
    pub flags: u8,
}

/// Why decoding rejected a byte stream.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum DecodeError {
    UnexpectedEof,
    BadMagic,
    /// The TEMEN header's `kind` is not a module dialect (neither `module` nor `object`).
    BadKind(u16),
    BadVersion(u16),
    /// The TEMEN header's `flags` had a reserved bit set (no module flags are defined yet).
    BadFlags(u32),
    /// The input is an **object** (a pre-link unit, header flag bit 0) but was handed to
    /// [`decode_module`], the runnable-module path. Link it first; objects decode only via
    /// [`decode_unit`].
    ObjectInput,
    /// The v20 interned symbol table had inconsistent lengths or overflowed its byte span.
    BadSymTable,
    /// A symbol index (`SymId`) was out of bounds of the module's symbol table.
    BadSymId(u32),
    /// Object-dialect `HeaderPicFacts::flags` had reserved bits set outside `PIC_FLAGS_VALID_MASK`.
    BadPicFlags(u8),
    /// A `data.ptr` relocation's target tag byte was neither 0 (self) nor 1 (sym).
    BadDataPtrTag(u8),
    /// An impl-export's policy byte (v10, CALLS.md 7.4) was neither 0 (single) nor 1 (threaded).
    BadOfferPolicy(u64),
    BadType(u8),
    BadOpcode(u8),
    /// A LEB128-encoded integer did not fit its target width.
    IntTooLarge,
    /// A block header's parent or capture reached back past the entry block (v14, #2454).
    BadBlockBack,
    /// A LEB128 sequence was longer than its target width allows.
    LebOverflow,
    /// A count exceeded the bytes that could possibly satisfy it (anti-OOM/DoS).
    CountTooLarge,
    /// The memory-presence flag byte was neither 0 nor 1.
    BadMemoryFlag(u8),
    /// A data segment's `readonly` flag byte was neither 0 nor 1.
    BadDataFlag(u8),
    /// An import's binding-mode byte (v4) was neither 0 (required) nor 1 (rebindable).
    BadImportMode(u8),
    /// An import's shape tag byte (v7) was neither 0 (func) nor 1 (interface).
    BadImportShape(u8),
    /// A type-section entry carried an unknown tag byte (v6: 0 = Func, 1 = Interface).
    BadTypeTag(u8),
    /// An import name's length-prefixed bytes were not valid UTF-8.
    BadUtf8,
    /// Bytes remained after a complete module, or a complete function body (v17), was decoded.
    TrailingBytes,
    /// A debug-info `TypeDef` kind byte was not one of the known variants.
    BadTypeDefKind(u8),
    /// A debug-info base-type encoding byte was out of range.
    BadEncoding(u8),
    /// A debug-info `VarLoc` discriminant byte was neither 0 (window) nor 1 (ssa).
    BadVarLoc(u8),
    /// A debug-info optional-field flag byte was neither 0 (none) nor 1 (some).
    BadOptionFlag(u8),
    /// A function's signature pool index was out of range (v21, `#3493`).
    BadFuncSig(u32),
    /// A v21 run-length-encoded `br_table` had an invalid run length, tag, or total length.
    BadBrTable,
    /// A v22 delta-encoded SSA operand reached before value 0 (`delta >= cur_val`, `#3496`).
    BadValDelta,
}

// ----------------------------------------------------------------------------
// Encoding
// ----------------------------------------------------------------------------

/// Encode a module to bytes. (Producer-side; not part of the untrusted-input TCB.)
/// A 256-bit content digest over `bytes` — a deterministic, dependency-free mix (four independent
/// 64-bit lanes absorbing 32 bytes per step, length- and cross-lane-finalized). **Not
/// cryptographic**; it identifies content (a module image or `CodeDir` file) so a mismatch is
/// caught, not to resist a forger. The single source of truth shared by the snapshot codec's
/// module-identity gate (DURABILITY.md §12.1 / R5) and the durable runtime's §14 nested-child
/// module resolution, so both compute the same digest for the same module bytes.
/// Streaming 256-bit content hasher backing [`digest256`] and [`link_unit_wire_digest`] with zero
/// intermediate buffer copies (`#3470`, `#3478`).
pub struct Digest256Hasher {
    lanes: [u64; 4],
    tail: [u8; 32],
    tail_len: usize,
    len: u64,
}

impl Digest256Hasher {
    const PRIMES: [u64; 4] = [
        0x9e37_79b1_85eb_ca87, // xxHash64 prime 1
        0xc2b2_ae3d_27d4_eb4f, // xxHash64 prime 2
        0x1656_67b1_9e37_79f9, // xxHash64 prime 3
        0x85eb_ca77_c2b2_ae63, // xxHash64 prime 4
    ];
    const MIX: u64 = 0xff51_afd7_ed55_8ccd;

    pub const fn new() -> Self {
        Self {
            lanes: [
                0xcbf2_9ce4_8422_2325,
                0x1234_5678_9abc_def0,
                0x0f1e_2d3c_4b5a_6978,
                0xa5a5_5a5a_3c3c_c3c3,
            ],
            tail: [0u8; 32],
            tail_len: 0,
            len: 0,
        }
    }

    #[inline(always)]
    fn absorb_block(lanes: &mut [u64; 4], block: &[u8; 32]) {
        let w0 = u64::from_le_bytes([
            block[0], block[1], block[2], block[3], block[4], block[5], block[6], block[7],
        ]);
        let w1 = u64::from_le_bytes([
            block[8], block[9], block[10], block[11], block[12], block[13], block[14], block[15],
        ]);
        let w2 = u64::from_le_bytes([
            block[16], block[17], block[18], block[19], block[20], block[21], block[22], block[23],
        ]);
        let w3 = u64::from_le_bytes([
            block[24], block[25], block[26], block[27], block[28], block[29], block[30], block[31],
        ]);
        lanes[0] = (lanes[0] ^ w0)
            .wrapping_mul(Self::PRIMES[0])
            .rotate_left(31);
        lanes[1] = (lanes[1] ^ w1)
            .wrapping_mul(Self::PRIMES[1])
            .rotate_left(29);
        lanes[2] = (lanes[2] ^ w2)
            .wrapping_mul(Self::PRIMES[2])
            .rotate_left(33);
        lanes[3] = (lanes[3] ^ w3)
            .wrapping_mul(Self::PRIMES[3])
            .rotate_left(27);
    }

    pub fn update(&mut self, mut bytes: &[u8]) {
        self.len = self.len.wrapping_add(bytes.len() as u64);
        if self.tail_len > 0 {
            let need = 32 - self.tail_len;
            if bytes.len() < need {
                self.tail[self.tail_len..self.tail_len + bytes.len()].copy_from_slice(bytes);
                self.tail_len += bytes.len();
                return;
            }
            self.tail[self.tail_len..32].copy_from_slice(&bytes[..need]);
            Self::absorb_block(&mut self.lanes, &self.tail);
            self.tail_len = 0;
            bytes = &bytes[need..];
        }
        let mut lanes = self.lanes;
        let (chunks, rem) = bytes.as_chunks::<32>();
        for chunk in chunks {
            Self::absorb_block(&mut lanes, chunk);
        }
        self.lanes = lanes;
        if !rem.is_empty() {
            self.tail[..rem.len()].copy_from_slice(rem);
            self.tail_len = rem.len();
        }
    }

    #[inline(always)]
    fn fmix64(mut h: u64) -> u64 {
        h ^= h >> 33;
        h = h.wrapping_mul(Self::MIX);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        h ^ (h >> 33)
    }

    pub fn finish(mut self) -> [u8; 32] {
        if self.tail_len > 0 {
            self.tail[self.tail_len..].fill(0);
            Self::absorb_block(&mut self.lanes, &self.tail);
        }
        let [mut l0, mut l1, mut l2, mut l3] = self.lanes;
        // Fold length and mix across all 4 lanes so every input byte affects all 256 output bits.
        l0 = Self::fmix64(l0 ^ self.len);
        l1 = Self::fmix64(l1 ^ self.len.rotate_left(17));
        l2 = Self::fmix64(l2 ^ self.len.rotate_left(33));
        l3 = Self::fmix64(l3 ^ self.len.rotate_left(49));
        let mix_all = l0 ^ l1.rotate_left(13) ^ l2.rotate_left(29) ^ l3.rotate_left(47);
        let final_lanes = [
            Self::fmix64(l0 ^ mix_all),
            Self::fmix64(l1 ^ mix_all.rotate_left(16)),
            Self::fmix64(l2 ^ mix_all.rotate_left(32)),
            Self::fmix64(l3 ^ mix_all.rotate_left(48)),
        ];
        let mut out = [0u8; 32];
        for (i, lane) in final_lanes.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&lane.to_le_bytes());
        }
        out
    }
}

impl Default for Digest256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

pub fn digest256(bytes: &[u8]) -> [u8; 32] {
    let mut h = Digest256Hasher::new();
    h.update(bytes);
    h.finish()
}

/// Canonical 32-byte content digest of a wire-encoded [`temen_ir::LinkUnit`] (raw unit bytes +
/// function/data export surfaces, `#3470`), matching `temen_runtime::link_unit_digest` bit-for-bit
/// with zero intermediate allocation or IR re-encoding.
pub fn link_unit_wire_digest<'a>(
    wire: &[u8],
    exports: impl ExactSizeIterator<Item = (&'a str, u32)>,
    data_exports: &[DataExport],
) -> [u8; 32] {
    let mut h = Digest256Hasher::new();
    h.update(b"temen-pic-unit-v1");
    h.update(&(wire.len() as u64).to_le_bytes());
    h.update(wire);
    h.update(&(exports.len() as u32).to_le_bytes());
    for (name, idx) in exports {
        h.update(&(name.len() as u32).to_le_bytes());
        h.update(name.as_bytes());
        h.update(&idx.to_le_bytes());
    }
    h.update(&(data_exports.len() as u32).to_le_bytes());
    for de in data_exports {
        h.update(&(de.name.len() as u32).to_le_bytes());
        h.update(de.name.as_bytes());
        h.update(&de.offset.to_le_bytes());
        h.update(&[u8::from(de.tls)]);
    }
    h.finish()
}

pub fn encode_module(m: &Module) -> Vec<u8> {
    encode_impl(m, Dialect::Module)
}

/// Encode a **link unit** (object dialect, header flag bit 0): a pre-link module that may carry
/// `data.ptr` relocations, data exports, and the link-form data-address instructions — everything
/// `link` resolves away. The binary twin of a pre-link text unit. Objects are re-read only by
/// [`decode_unit`]; the runnable path ([`decode_module`]) rejects them at the header.
pub fn encode_unit(m: &Module) -> Vec<u8> {
    encode_impl(m, Dialect::Object)
}

/// Encode the **identity** of a module: its runnable encoding ([`encode_module`]) without what does
/// not affect what it runs: its imports (already resolved), its debug info, and the link-only
/// metadata (relocations, the thread-local template, data exports). Everything else rides it: the
/// code, the memory and data image, which data bytes are function indices (#1830: an analysis of its
/// indirect calls relies on them), the exports, the interface offers and the type section. A module
/// and its debug-stripped re-grant encode the same. This is what the §4 module-identity digest hashes
/// (`temen_interp::module_digest`). It encodes from `m` in place, without a stripped copy (#1883).
pub fn encode_module_identity(m: &Module) -> Vec<u8> {
    encode_impl(m, Dialect::Identity)
}

/// Which sections an encoding writes ([`encode_impl`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dialect {
    /// A runnable module ([`encode_module`]).
    Module,
    /// A link unit ([`encode_unit`]).
    Object,
    /// A module's identity ([`encode_module_identity`]).
    Identity,
}

struct SymInterner<'a> {
    map: alloc::collections::BTreeMap<&'a [u8], SymId>,
    entries: Vec<&'a [u8]>,
    total_bytes: usize,
}

impl<'a> SymInterner<'a> {
    fn new() -> Self {
        Self {
            map: alloc::collections::BTreeMap::new(),
            entries: Vec::new(),
            total_bytes: 0,
        }
    }

    fn intern(&mut self, bytes: &'a [u8]) -> SymId {
        if let Some(&id) = self.map.get(bytes) {
            return id;
        }
        let id = SymId(
            u32::try_from(self.entries.len()).expect("symbol table exceeded u32::MAX entries"),
        );
        self.total_bytes = self
            .total_bytes
            .checked_add(bytes.len())
            .expect("symbol table byte length overflow");
        self.entries.push(bytes);
        self.map.insert(bytes, id);
        id
    }

    #[inline]
    fn get(&self, bytes: &[u8]) -> SymId {
        *self
            .map
            .get(bytes)
            .expect("symbol must have been pre-interned during encode_impl")
    }

    fn write(&self, out: &mut Vec<u8>) {
        write_uleb(out, self.entries.len() as u64);
        write_uleb(out, self.total_bytes as u64);
        for &s in &self.entries {
            write_uleb(out, s.len() as u64);
        }
        for &s in &self.entries {
            out.extend_from_slice(s);
        }
    }
}

fn encode_impl(m: &Module, dialect: Dialect) -> Vec<u8> {
    let object = dialect == Dialect::Object;
    let imports: &[Import] = match dialect {
        Dialect::Identity => &[],
        Dialect::Module | Dialect::Object => &m.imports,
    };

    // v20 (#3472): intern all module/unit symbol names into one flat contiguous `SymTable`, and
    // for object units collect canonical `HeaderPicFacts` in the same linear pass.
    let mut syms = SymInterner::new();
    if object {
        for p in &m.data_ptrs {
            if let DataPtrTarget::Sym { name, .. } = &p.target {
                syms.intern(name.as_bytes());
            }
        }
        for r in &m.data_funcrefs {
            syms.intern(r.name.as_bytes());
        }
    }
    for imp in imports {
        syms.intern(imp.name.as_bytes());
    }
    for e in &m.exports {
        syms.intern(e.name.as_bytes());
    }
    if object {
        for e in &m.data_exports {
            syms.intern(e.name.as_bytes());
        }
    }
    for t in &m.types {
        if let temen_ir::TypeEntry::Interface(elems) = t {
            for e in elems {
                syms.intern(e.name.as_bytes());
            }
        }
    }
    for e in &m.impl_exports {
        syms.intern(e.name.as_bytes());
    }
    let header_pic_facts = if object {
        let mut data_syms: Vec<(SymId, bool)> = Vec::new();
        let mut data_seen: alloc::collections::BTreeSet<(SymId, bool)> =
            alloc::collections::BTreeSet::new();
        let mut ref_syms: Vec<SymId> = Vec::new();
        let mut ref_seen: alloc::collections::BTreeSet<SymId> = alloc::collections::BTreeSet::new();
        let mut call_syms: Vec<u32> = Vec::new();
        let mut call_seen: alloc::collections::BTreeSet<u32> = alloc::collections::BTreeSet::new();
        let mut uses_data_top = false;
        let mut flags = 0u8;
        for f in &m.funcs {
            for b in &f.blocks {
                for inst in &b.insts {
                    match inst {
                        Inst::DataSym(d) => {
                            let sym = syms.intern(&d.name);
                            if data_seen.insert((sym, d.tls)) {
                                data_syms.push((sym, d.tls));
                            }
                        }
                        Inst::RefSym { name } => {
                            let sym = syms.intern(name);
                            if ref_seen.insert(sym) {
                                ref_syms.push(sym);
                            }
                        }
                        Inst::CallSym(c) => {
                            if call_seen.insert(c.import) {
                                call_syms.push(c.import);
                            }
                        }
                        Inst::DataTop => uses_data_top = true,
                        Inst::RefFunc { .. } => {
                            flags |= temen_ir::pic_flag::USES_REF_FUNC;
                        }
                        Inst::ThreadSpawn { .. } => {
                            flags |= temen_ir::pic_flag::USES_REF_FUNC
                                | temen_ir::pic_flag::USES_THREADS;
                        }
                        Inst::ContNew { .. } | Inst::ContResume { .. } | Inst::Suspend { .. } => {
                            flags |= temen_ir::pic_flag::USES_FIBERS;
                        }
                        Inst::SetJmp { .. } => {
                            flags |= temen_ir::pic_flag::USES_SETJMP;
                        }
                        Inst::DataSelf { tls: true, .. } => {
                            flags |= temen_ir::pic_flag::USES_DATA_SELF
                                | temen_ir::pic_flag::USES_TLS_SELF;
                        }
                        Inst::DataSelf { tls: false, .. } => {
                            flags |= temen_ir::pic_flag::USES_DATA_SELF;
                        }
                        _ => {}
                    }
                }
                if matches!(b.term, Terminator::LongJmp { .. }) {
                    flags |= temen_ir::pic_flag::USES_SETJMP;
                }
            }
        }
        Some(HeaderPicFacts {
            data_syms,
            ref_syms,
            call_syms,
            uses_data_top,
            flags,
        })
    } else {
        None
    };

    let est_data: usize = m.data.iter().map(|d| d.bytes.len() + 12).sum();
    let est_code: usize = m
        .funcs
        .iter()
        .map(|f| {
            f.blocks
                .iter()
                .map(|b| b.insts.len() * 6 + 12)
                .sum::<usize>()
                + 16
        })
        .sum();
    let mut out = Vec::with_capacity(64 + syms.total_bytes + est_data + est_code);
    // The unified TEMEN wire header (WIRE.md): the object dialect is its own `kind`, not a flag.
    wire::write_header(
        &mut out,
        if object {
            wire::KIND_OBJECT
        } else {
            wire::KIND_MODULE
        },
        VERSION,
        0,
    );
    // Memory descriptor: presence flag, then `size_log2`, then a reserved `0` flags byte (the
    // retired shadow-arena flags `1`/`2` now fail closed in `decode_impl` with `BadMemoryFlag`,
    // `#3319`). Keeping `memory` first after the wire header keeps `module_window_log2` O(1).
    match &m.memory {
        None => out.push(0),
        Some(mem) => {
            out.push(1);
            out.push(mem.size_log2);
            out.push(0);
        }
    }
    // v20 (#3472): interned symbol table (`nsyms`, `total_bytes`, `lens[0..nsyms]`, contiguous blob).
    syms.write(&mut out);
    // Data segments (§3a / D40): count, then each `readonly` flag, `offset`, and length-prefixed
    // bytes.
    write_uleb(&mut out, m.data.len() as u64);
    for d in &m.data {
        out.push(d.readonly as u8);
        write_uleb(&mut out, d.offset);
        write_uleb(&mut out, d.bytes.len() as u64);
        out.extend_from_slice(&d.bytes);
    }
    // Data-image funcref slots (v13, #1830), in both dialects, directly after the image they
    // describe: count, then each slot's offset. What `link` recorded of the funcrefs it baked (a
    // unit holds them too: one linked before, or a frontend's pointer to one of the unit's own
    // functions, #2194); the verifier checks them against the image.
    write_uleb(&mut out, m.data_funcref_slots.len() as u64);
    for &at in &m.data_funcref_slots {
        write_uleb(&mut out, at);
    }
    // Object-only `data.ptr` relocation section (v9, D-LINK; v20 interned SymId), directly after
    // the data image it patches: count, then each entry's `at` offset and tagged target (0 = self
    // + uleb offset, 1 = sym + SymId + sleb addend). Absent from the runnable dialect entirely —
    // `link` resolves and clears these, and a runnable survivor is a verify error.
    if object {
        write_uleb(&mut out, m.data_ptrs.len() as u64);
        for p in &m.data_ptrs {
            // v12: whether `at` is in the thread-local template rather than the data image (#1715).
            out.push(p.tls as u8);
            write_uleb(&mut out, p.at);
            match &p.target {
                DataPtrTarget::SelfOff(off) => {
                    out.push(0);
                    write_uleb(&mut out, *off);
                }
                DataPtrTarget::Sym { name, addend } => {
                    out.push(1);
                    write_uleb(&mut out, syms.get(name.as_bytes()).0 as u64);
                    write_sleb(&mut out, *addend);
                }
            }
        }
    } else if dialect == Dialect::Module {
        assert!(
            m.data_ptrs.is_empty(),
            "data.ptr relocations are object-dialect; resolve via link before encode_module"
        );
    }
    // Object-only `data.funcref` relocation section (D-LINK, data→code; v20 interned SymId), next
    // to `data.ptr`: count, then each entry's `at` offset and target func `SymId`.
    if object {
        write_uleb(&mut out, m.data_funcrefs.len() as u64);
        for r in &m.data_funcrefs {
            write_uleb(&mut out, r.at);
            write_uleb(&mut out, syms.get(r.name.as_bytes()).0 as u64);
        }
    } else if dialect == Dialect::Module {
        assert!(
            m.data_funcrefs.is_empty(),
            "data.funcref relocations are object-dialect; resolve via link before encode_module"
        );
    }
    // Object-only thread-local template section (v12, #1715), next to the data image it parallels:
    // count, then each segment's `offset` in the unit's per-thread block and length-prefixed bytes.
    // `link` places it in the window as plain data, so the runnable dialect never carries it.
    if object {
        write_uleb(&mut out, m.tls.len() as u64);
        for d in &m.tls {
            write_uleb(&mut out, d.offset);
            write_uleb(&mut out, d.bytes.len() as u64);
            out.extend_from_slice(&d.bytes);
        }
    } else if dialect == Dialect::Module {
        assert!(
            m.tls.is_empty(),
            "a thread-local template is object-dialect; place it via link before encode_module"
        );
    }
    // §7 import section (v2; v20 interned SymId): count, then each import's `SymId` and op `sig`.
    write_uleb(&mut out, imports.len() as u64);
    for imp in imports {
        write_uleb(&mut out, syms.get(imp.name.as_bytes()).0 as u64);
        match imp.shape {
            temen_ir::ImportShape::Func(t) => {
                out.push(0);
                write_uleb(&mut out, t as u64);
            }
            temen_ir::ImportShape::Interface(t) => {
                out.push(1);
                write_uleb(&mut out, t as u64);
            }
        }
        // v4: the binding mode (0 = required, 1 = rebindable — IMPORTS.md phase 2).
        out.push(match imp.mode {
            temen_ir::ImportMode::Required => 0,
            temen_ir::ImportMode::Rebindable => 1,
        });
    }
    // Export section (v3; v20 interned SymId): count, then each export's `SymId` and target funcidx.
    write_uleb(&mut out, m.exports.len() as u64);
    for e in &m.exports {
        write_uleb(&mut out, syms.get(e.name.as_bytes()).0 as u64);
        write_uleb(&mut out, e.func as u64);
    }
    // Object-only data-export section (v9; v20 interned SymId), next to the function exports.
    if object {
        write_uleb(&mut out, m.data_exports.len() as u64);
        for e in &m.data_exports {
            write_uleb(&mut out, syms.get(e.name.as_bytes()).0 as u64);
            write_uleb(&mut out, e.offset);
            out.push(e.tls as u8); // v12: a thread-local export (#1715)
        }
    }
    // Type section (v6, OQ3; v20 interned SymId for interface op names).
    write_uleb(&mut out, m.types.len() as u64);
    for t in &m.types {
        match t {
            temen_ir::TypeEntry::Func(sig) => {
                out.push(0);
                write_types(&mut out, &sig.params);
                write_types(&mut out, &sig.results);
            }
            temen_ir::TypeEntry::Interface(elems) => {
                out.push(1);
                write_uleb(&mut out, elems.len() as u64);
                for e in elems {
                    write_uleb(&mut out, syms.get(e.name.as_bytes()).0 as u64);
                    write_uleb(&mut out, e.ty as u64);
                }
            }
        }
    }
    // Impl-export section (v5; +iface in v6; v20 interned SymId).
    write_uleb(&mut out, m.impl_exports.len() as u64);
    for e in &m.impl_exports {
        write_uleb(&mut out, syms.get(e.name.as_bytes()).0 as u64);
        write_uleb(&mut out, e.interface as u64);
        write_uleb(&mut out, e.ops.len() as u64);
        for &f in &e.ops {
            write_uleb(&mut out, f as u64);
        }
        // v10 (CALLS.md 7.4): the provider's declared concurrency policy.
        write_uleb(&mut out, e.threaded as u64);
    }
    // v20 (#3472): object-only `HeaderPicFacts` section right before function bodies so PIC layout
    // and transitive library dependency closure execute in O(header) without scanning bodies.
    if let Some(ref hpf) = header_pic_facts {
        out.push(hpf.flags);
        out.push(hpf.uses_data_top as u8);
        write_uleb(&mut out, hpf.data_syms.len() as u64);
        for &(sym, tls) in &hpf.data_syms {
            write_uleb(&mut out, sym.0 as u64);
            out.push(tls as u8);
        }
        write_uleb(&mut out, hpf.ref_syms.len() as u64);
        for &sym in &hpf.ref_syms {
            write_uleb(&mut out, sym.0 as u64);
        }
        write_uleb(&mut out, hpf.call_syms.len() as u64);
        for &imp in &hpf.call_syms {
            write_uleb(&mut out, imp as u64);
        }
    }
    // v21 (#3493): module-level interned function signature pool + per-function signature index
    // table. Keeps `m.types` untouched for lossless round-trip while eliminating repeated
    // `(params, results)` headers across function bodies and making `ScannedModule` O(pool) to scan.
    let mut sig_pool: Vec<(&[ValType], &[ValType])> = Vec::new();
    let mut sig_map: alloc::collections::BTreeMap<(&[ValType], &[ValType]), u32> =
        alloc::collections::BTreeMap::new();
    let mut func_sigs: Vec<u32> = Vec::with_capacity(m.funcs.len());
    for f in &m.funcs {
        let key = (f.params.as_slice(), f.results.as_slice());
        let idx = *sig_map.entry(key).or_insert_with(|| {
            let id = u32::try_from(sig_pool.len()).expect("func sig pool exceeded u32::MAX");
            sig_pool.push(key);
            id
        });
        func_sigs.push(idx);
    }
    write_uleb(&mut out, sig_pool.len() as u64);
    for &(params, results) in &sig_pool {
        write_types(&mut out, params);
        write_types(&mut out, results);
    }
    write_uleb(&mut out, m.funcs.len() as u64);
    for &sig_idx in &func_sigs {
        write_uleb(&mut out, sig_idx as u64);
    }
    // v17 (#2596): each body after its length (v22: body starts at `nblocks`, flat SSA delta operands).
    let fn_results: Vec<usize> = m.funcs.iter().map(|f| f.results.len()).collect();
    let mut body = Vec::new();
    for f in &m.funcs {
        body.clear();
        encode_func(
            &mut body,
            f,
            &fn_results,
            &m.imports,
            &m.types,
            object,
            &syms,
        );
        write_uleb(&mut out, body.len() as u64);
        out.extend_from_slice(&body);
    }
    // Optional strippable debug section (DEBUGGING.md §6/§2a). Written only when present, so a
    // module without debug info encodes byte-identically to before (snapshot digests, round-trip
    // fixtures): the decoder treats "no bytes after the funcs" as no debug info.
    if let Some(di) = m
        .debug_info
        .as_ref()
        .filter(|_| dialect != Dialect::Identity)
    {
        encode_debug_info(&mut out, di);
    }
    out
}

/// Encode the §6 debug-info waist: the file table, source locations, the structured type table,
/// and the variable table. Mirrored by [`decode_debug_info`].
fn encode_debug_info(out: &mut Vec<u8>, di: &DebugInfo) {
    write_uleb(out, di.files.len() as u64);
    for f in &di.files {
        write_str(out, f);
    }
    write_uleb(out, di.locs.len() as u64);
    for l in &di.locs {
        for field in [l.func, l.block, l.inst, l.file, l.line, l.col] {
            write_uleb(out, field as u64);
        }
    }
    write_uleb(out, di.types.len() as u64);
    for t in &di.types {
        match t {
            TypeDef::Base {
                name,
                encoding,
                size,
            } => {
                out.push(0);
                write_str(out, name);
                out.push(match encoding {
                    Encoding::Signed => 0,
                    Encoding::Unsigned => 1,
                    Encoding::Float => 2,
                    Encoding::Bool => 3,
                });
                write_uleb(out, *size as u64);
            }
            TypeDef::Pointer {
                name,
                pointee,
                size,
            } => {
                out.push(1);
                write_str(out, name);
                write_uleb(out, *pointee as u64);
                write_uleb(out, *size as u64);
            }
            TypeDef::Array { name, elem, count } => {
                out.push(2);
                write_str(out, name);
                write_uleb(out, *elem as u64);
                write_uleb(out, *count as u64);
            }
            TypeDef::Aggregate { name, size, fields } => {
                out.push(3);
                write_str(out, name);
                write_uleb(out, *size as u64);
                write_uleb(out, fields.len() as u64);
                for f in fields {
                    write_str(out, &f.name);
                    write_uleb(out, f.offset as u64);
                    write_uleb(out, f.ty as u64);
                }
            }
            TypeDef::Opaque { name, size } => {
                out.push(4);
                write_str(out, name);
                write_uleb(out, *size as u64);
            }
        }
    }
    write_uleb(out, di.vars.len() as u64);
    for v in &di.vars {
        write_uleb(out, v.func as u64);
        write_str(out, &v.name);
        write_str(out, &v.ty);
        match &v.loc {
            VarLoc::Window { off } => {
                out.push(0);
                write_sleb(out, *off);
            }
            VarLoc::Ssa { value } => {
                out.push(1);
                write_uleb(out, *value as u64);
            }
            VarLoc::SsaList(locs) => {
                out.push(2);
                write_uleb(out, locs.len() as u64);
                for l in locs {
                    write_uleb(out, l.block as u64);
                    write_uleb(out, l.inst as u64);
                    write_uleb(out, l.value as u64);
                }
            }
            VarLoc::WindowVia { base, off } => {
                out.push(3);
                write_uleb(out, base.len() as u64);
                for l in base {
                    write_uleb(out, l.block as u64);
                    write_uleb(out, l.inst as u64);
                    write_uleb(out, l.value as u64);
                }
                write_sleb(out, *off);
            }
            VarLoc::Fixed { addr } => {
                out.push(4);
                write_uleb(out, *addr);
            }
            VarLoc::Tls { off } => {
                out.push(5); // v12 (#1715)
                write_uleb(out, *off);
            }
        }
        match v.type_id {
            None => out.push(0),
            Some(t) => {
                out.push(1);
                write_uleb(out, t as u64);
            }
        }
        // Optional lexical scope `(start_line, end_line)` (§6 shadowing resolution).
        match v.scope {
            None => out.push(0),
            Some((s, e)) => {
                out.push(1);
                write_uleb(out, s as u64);
                write_uleb(out, e as u64);
            }
        }
    }
    // Opaque per-producer rich blobs (§6): count, then each `(producer, length-prefixed bytes)`.
    write_uleb(out, di.blobs.len() as u64);
    for b in &di.blobs {
        write_str(out, &b.producer);
        write_uleb(out, b.bytes.len() as u64);
        out.extend_from_slice(&b.bytes);
    }
    // Function names (§6, last so an older decoder stops cleanly at the blobs): `(func, name)`.
    write_uleb(out, di.func_names.len() as u64);
    for fname in &di.func_names {
        write_uleb(out, fname.func as u64);
        write_str(out, &fname.name);
    }
    // v12: the root thread's thread-local block (#1715), an optional address.
    match di.tls_root {
        None => out.push(0),
        Some(root) => {
            out.push(1);
            write_uleb(out, root);
        }
    }
    // The library files (#2341): a trailing section written only when there are any, so a module with
    // none encodes exactly as before and an artifact from before it decodes as having none.
    if !di.lib_files.is_empty() {
        write_uleb(out, di.lib_files.len() as u64);
        for &f in &di.lib_files {
            write_uleb(out, f as u64);
        }
    }
}

fn encode_func(
    out: &mut Vec<u8>,
    f: &Func,
    fn_results: &[usize],
    imports: &[Import],
    types: &[TypeEntry],
    object: bool,
    syms: &SymInterner<'_>,
) {
    write_uleb(out, f.blocks.len() as u64);
    let mut cur_val: u32 = 0;
    for (bi, b) in f.blocks.iter().enumerate() {
        // v14 (#2454): block header names its parent as a distance back from the block.
        let back = |of: u32| (bi as u32).wrapping_sub(of) as u64;
        write_uleb(out, back(b.parent));
        // v21 (#3493): `blocks[0].params` always equals `f.params` so omit it on the wire.
        if bi > 0 {
            write_types(out, &b.params);
        }
        cur_val = cur_val.wrapping_add(b.params.len() as u32);
        // v22 (#3496): no per-block captures table; SSA operands are delta-encoded from `cur_val`.
        write_uleb(out, b.insts.len() as u64);
        for inst in &b.insts {
            encode_inst(out, cur_val, inst, object, syms);
            cur_val = cur_val.wrapping_add(inst.result_count(fn_results, imports, types) as u32);
        }
        encode_term(out, cur_val, &b.term);
    }
}

fn encode_inst(out: &mut Vec<u8>, cur_val: u32, inst: &Inst, object: bool, syms: &SymInterner<'_>) {
    match inst {
        Inst::CallImport(c) => {
            out.push(self::op::CALL_IMPORT);
            write_uleb(out, c.import as u64);
            write_uleb(out, c.op as u64);
            write_vals(out, cur_val, &c.args);
        }
        Inst::CallSym(c) => {
            out.push(self::op::CALL_SYM);
            write_uleb(out, c.import as u64);
            write_val(out, cur_val, c.handle);
            write_vals(out, cur_val, &c.args);
        }
        Inst::DataSelf { offset, tls } => {
            assert!(
                object,
                "data.self is link-form; resolve via link before encode_module"
            );
            out.push(self::op::DATA_SELF);
            write_uleb(out, *offset);
            out.push(*tls as u8);
        }
        Inst::DataSym(d) => {
            assert!(
                object,
                "data.sym is link-form; resolve via link before encode_module"
            );
            out.push(self::op::DATA_SYM);
            write_uleb(out, syms.get(&d.name).0 as u64);
            write_sleb(out, d.addend);
            out.push(d.tls as u8);
        }
        Inst::DataTop => {
            assert!(
                object,
                "data.top is link-form; resolve via link before encode_module"
            );
            out.push(self::op::DATA_TOP);
        }
        Inst::RefSym { name } => {
            assert!(
                object,
                "ref.sym is link-form; resolve via link before encode_module"
            );
            out.push(self::op::REF_SYM);
            write_uleb(out, syms.get(name).0 as u64);
        }
        Inst::CallImportDyn(c) => {
            out.push(self::op::CALL_IMPORT_DYN);
            write_uleb(out, c.ty as u64);
            write_uleb(out, c.op as u64);
            write_val(out, cur_val, c.handle);
            write_vals(out, cur_val, &c.args);
        }
        Inst::ExportHandle { export } => {
            out.push(op::EXPORT_HANDLE);
            write_uleb(out, *export as u64);
        }
        Inst::ImportAttach { import, handle } => {
            out.push(op::IMPORT_ATTACH);
            write_uleb(out, *import as u64);
            write_val(out, cur_val, *handle);
        }
        Inst::CapSelfTypeId { ty } => {
            out.push(op::CAP_SELF_TYPE_ID);
            write_uleb(out, *ty as u64);
        }
        Inst::CapSelfCovers { handle, ty } => {
            out.push(op::CAP_SELF_COVERS);
            write_val(out, cur_val, *handle);
            write_uleb(out, *ty as u64);
        }
        Inst::VcpuTlsGet => out.push(op::VCPU_TLS_GET),
        Inst::VcpuTlsSet { val } => {
            out.push(op::VCPU_TLS_SET);
            write_val(out, cur_val, *val);
        }
        Inst::ConstI32(c) => {
            out.push(op::CONST_I32);
            write_sleb(out, *c as i64);
        }
        Inst::ConstI64(c) => {
            out.push(op::CONST_I64);
            write_sleb(out, *c);
        }
        Inst::IntBin { ty, op: o, a, b } => {
            out.push(match ty {
                IntTy::I32 => op::I32_BIN,
                IntTy::I64 => op::I64_BIN,
            });
            out.push(o.index());
            write_val(out, cur_val, *a);
            write_val(out, cur_val, *b);
        }
        Inst::IntCmp { ty, op: o, a, b } => {
            out.push(match ty {
                IntTy::I32 => op::I32_CMP,
                IntTy::I64 => op::I64_CMP,
            });
            out.push(o.index());
            write_val(out, cur_val, *a);
            write_val(out, cur_val, *b);
        }
        Inst::IntBinImm { ty, op: o, a, imm } => {
            out.push(bin_imm_base(*ty) + o.index());
            write_val(out, cur_val, *a);
            write_sleb(out, *imm);
        }
        Inst::IntCmpImm { ty, op: o, a, imm } => {
            out.push(cmp_imm_base(*ty) + o.index());
            write_val(out, cur_val, *a);
            write_sleb(out, *imm);
        }
        Inst::IntUn { ty, op: o, a } => {
            out.push(un_base(*ty) + o.index());
            write_val(out, cur_val, *a);
        }
        Inst::Convert { op: o, a } => {
            out.push(match o {
                ConvOp::ExtendI32S => op::EXTEND_I32_S,
                ConvOp::ExtendI32U => op::EXTEND_I32_U,
                ConvOp::WrapI64 => op::WRAP_I64,
            });
            write_val(out, cur_val, *a);
        }
        Inst::Select { cond, a, b } => {
            out.push(op::SELECT);
            write_val(out, cur_val, *cond);
            write_val(out, cur_val, *a);
            write_val(out, cur_val, *b);
        }
        Inst::ConstF32(bits) => {
            out.push(op::CONST_F32);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        Inst::ConstF64(bits) => {
            out.push(op::CONST_F64);
            out.extend_from_slice(&bits.to_le_bytes());
        }
        Inst::FBin { ty, op: o, a, b } => {
            out.push(fbin_base(*ty) + o.index());
            write_val(out, cur_val, *a);
            write_val(out, cur_val, *b);
        }
        Inst::FUn { ty, op: o, a } => {
            out.push(fun_base(*ty) + o.index());
            write_val(out, cur_val, *a);
        }
        Inst::Fma { ty, a, b, c } => {
            out.push(op::FMA);
            out.push(match ty {
                FloatTy::F32 => 0,
                FloatTy::F64 => 1,
            });
            write_val(out, cur_val, *a);
            write_val(out, cur_val, *b);
            write_val(out, cur_val, *c);
        }
        Inst::FCmp { ty, op: o, a, b } => {
            out.push(fcmp_base(*ty) + o.index());
            write_val(out, cur_val, *a);
            write_val(out, cur_val, *b);
        }
        Inst::FToISat { op: o, a } => {
            out.push(op::FTOI + o.index());
            write_val(out, cur_val, *a);
        }
        Inst::IToFConv { op: o, a } => {
            out.push(op::ITOF + o.index());
            write_val(out, cur_val, *a);
        }
        Inst::Cast { op: o, a } => {
            out.push(op::CAST + o.index());
            write_val(out, cur_val, *a);
        }
        Inst::Load {
            op: LoadOp::V128,
            addr,
            offset,
        } => {
            out.push(op::SIMD);
            out.push(op::simd::LOAD);
            write_val(out, cur_val, *addr);
            write_uleb(out, *offset);
        }
        Inst::Load {
            op: o,
            addr,
            offset,
        } => {
            out.push(op::LOAD + o.index());
            write_val(out, cur_val, *addr);
            write_uleb(out, *offset);
        }
        Inst::Store {
            op: StoreOp::V128,
            addr,
            value,
            offset,
        } => {
            out.push(op::SIMD);
            out.push(op::simd::STORE);
            write_val(out, cur_val, *addr);
            write_val(out, cur_val, *value);
            write_uleb(out, *offset);
        }
        Inst::Store {
            op: o,
            addr,
            value,
            offset,
        } => {
            out.push(op::STORE + o.index());
            write_val(out, cur_val, *addr);
            write_val(out, cur_val, *value);
            write_uleb(out, *offset);
        }
        Inst::MemCopy { dst, src, len } => {
            out.push(op::MEM_COPY);
            write_val(out, cur_val, *dst);
            write_val(out, cur_val, *src);
            write_val(out, cur_val, *len);
        }
        Inst::MemFill { dst, val, len } => {
            out.push(op::MEM_FILL);
            write_val(out, cur_val, *dst);
            write_val(out, cur_val, *val);
            write_val(out, cur_val, *len);
        }
        Inst::AtomicLoad {
            ty,
            order,
            addr,
            offset,
        } => {
            out.push(op::ATOMIC_LOAD);
            out.push(int_ty_byte(*ty));
            out.push(order.index());
            write_val(out, cur_val, *addr);
            write_uleb(out, *offset);
        }
        Inst::AtomicStore {
            ty,
            order,
            addr,
            value,
            offset,
        } => {
            out.push(op::ATOMIC_STORE);
            out.push(int_ty_byte(*ty));
            out.push(order.index());
            write_val(out, cur_val, *addr);
            write_val(out, cur_val, *value);
            write_uleb(out, *offset);
        }
        Inst::AtomicRmw {
            ty,
            op: rmw,
            order,
            addr,
            value,
            offset,
        } => {
            out.push(op::ATOMIC_RMW);
            out.push(int_ty_byte(*ty));
            out.push(rmw.index());
            out.push(order.index());
            write_val(out, cur_val, *addr);
            write_val(out, cur_val, *value);
            write_uleb(out, *offset);
        }
        Inst::AtomicCmpxchg {
            ty,
            order,
            addr,
            expected,
            replacement,
            offset,
        } => {
            out.push(op::ATOMIC_CMPXCHG);
            out.push(int_ty_byte(*ty));
            out.push(order.index());
            write_val(out, cur_val, *addr);
            write_val(out, cur_val, *expected);
            write_val(out, cur_val, *replacement);
            write_uleb(out, *offset);
        }
        Inst::Call { func, args } => {
            out.push(op::CALL);
            write_uleb(out, *func as u64);
            write_vals(out, cur_val, args);
        }
        Inst::RefFunc { func } => {
            out.push(op::REF_FUNC);
            write_uleb(out, *func as u64);
        }
        Inst::FToITrap { op: o, a } => {
            out.push(op::FTOI_TRAP + o.index());
            write_val(out, cur_val, *a);
        }
        Inst::CallIndirect(c) => {
            out.push(op::CALL_INDIRECT);
            write_uleb(out, c.ty as u64);
            write_val(out, cur_val, c.idx);
            write_vals(out, cur_val, &c.args);
        }
        Inst::CapCall(c) => {
            out.push(op::CAP_CALL);
            write_uleb(out, c.type_id as u64);
            write_uleb(out, c.op as u64);
            write_uleb(out, c.sig as u64);
            write_val(out, cur_val, c.handle);
            write_vals(out, cur_val, &c.args);
        }
        Inst::ContNew { func, arg0 } => {
            out.push(op::CONT_NEW);
            write_val(out, cur_val, *func);
            write_val(out, cur_val, *arg0);
        }
        Inst::ContResume { k, arg, block } => {
            out.push(op::CONT_RESUME);
            write_val(out, cur_val, *k);
            write_val(out, cur_val, *arg);
            out.push(u8::from(*block));
        }
        Inst::Suspend { value } => {
            out.push(op::SUSPEND);
            write_val(out, cur_val, *value);
        }
        Inst::SetJmp { buf } => {
            out.push(op::SETJMP);
            write_val(out, cur_val, *buf);
        }
        Inst::ThreadSpawn { func, arg0, arg1 } => {
            out.push(op::THREAD_SPAWN);
            write_uleb(out, *func as u64);
            write_val(out, cur_val, *arg0);
            write_val(out, cur_val, *arg1);
        }
        Inst::ThreadJoin { handle } => {
            out.push(op::THREAD_JOIN);
            write_val(out, cur_val, *handle);
        }
        Inst::MemoryWait {
            ty,
            addr,
            expected,
            timeout,
        } => {
            out.push(op::ATOMIC_WAIT);
            out.push(int_ty_byte(*ty));
            write_val(out, cur_val, *addr);
            write_val(out, cur_val, *expected);
            write_val(out, cur_val, *timeout);
        }
        Inst::MemoryNotify { addr, count } => {
            out.push(op::ATOMIC_NOTIFY);
            write_val(out, cur_val, *addr);
            write_val(out, cur_val, *count);
        }
        Inst::AtomicFence { order } => {
            out.push(op::ATOMIC_FENCE);
            out.push(order.index());
        }

        // ----- §17 SIMD (D58, consolidated #3491): prefix byte + sub-opcode -----
        Inst::ConstV128(bytes) => {
            out.push(op::SIMD);
            out.push(op::simd::CONST);
            out.extend_from_slice(bytes);
        }
        Inst::Splat { shape, a } => {
            out.push(op::SIMD);
            out.push(op::simd::SPLAT);
            out.push(shape.index());
            write_val(out, cur_val, *a);
        }
        Inst::ExtractLane {
            shape,
            lane,
            signed,
            a,
        } => {
            out.push(op::SIMD);
            out.push(op::simd::EXTRACT_LANE);
            out.push(shape.index());
            out.push(*lane);
            out.push(*signed as u8);
            write_val(out, cur_val, *a);
        }
        Inst::ReplaceLane { shape, lane, a, b } => {
            out.push(op::SIMD);
            out.push(op::simd::REPLACE_LANE);
            out.push(shape.index());
            out.push(*lane);
            write_val(out, cur_val, *a);
            write_val(out, cur_val, *b);
        }
        Inst::VShift {
            shape,
            op: o,
            a,
            amt,
        } => {
            out.push(op::SIMD);
            out.push(op::simd::VSHIFT);
            out.push(shape.index());
            out.push(o.index());
            write_val(out, cur_val, *a);
            write_val(out, cur_val, *amt);
        }
        Inst::Shuffle { lanes, a, b } => {
            out.push(op::SIMD);
            out.push(op::simd::SHUFFLE);
            out.extend_from_slice(&lanes[..]);
            write_val(out, cur_val, *a);
            write_val(out, cur_val, *b);
        }
        Inst::VUn { op: u, a } => {
            out.push(op::SIMD);
            match *u {
                VUnOp::Int(shape, o) => {
                    out.push(op::simd::VINT_UN);
                    out.push(shape.index());
                    out.push(o.index());
                }
                VUnOp::Float(shape, o) => {
                    out.push(op::simd::VFLOAT_UN);
                    out.push(shape.index());
                    out.push(o.index());
                }
                VUnOp::Widen(shape, o) => {
                    out.push(op::simd::VWIDEN);
                    out.push(shape.index());
                    out.push(o.index());
                }
                VUnOp::Convert(o) => {
                    out.push(op::simd::VCONVERT);
                    out.push(o.index());
                }
                VUnOp::Popcnt => out.push(op::simd::VPOPCNT),
                VUnOp::ExtAddPairwise { shape, signed } => {
                    out.push(op::simd::VEXTADD);
                    out.push(shape.index());
                    out.push(signed as u8);
                }
                VUnOp::Not => out.push(op::simd::NOT),
            }
            write_val(out, cur_val, *a);
        }
        Inst::VBin { op: b, a, b: rhs } => {
            out.push(op::SIMD);
            match *b {
                VBinOp::Int(shape, o) => {
                    out.push(op::simd::VINT_BIN);
                    out.push(shape.index());
                    out.push(o.index());
                }
                VBinOp::IntCmp(shape, o) => {
                    out.push(op::simd::VINT_CMP);
                    out.push(shape.index());
                    out.push(o.index());
                }
                VBinOp::Float(shape, o) => {
                    out.push(op::simd::VFLOAT_BIN);
                    out.push(shape.index());
                    out.push(o.index());
                }
                VBinOp::FloatCmp(shape, o) => {
                    out.push(op::simd::VFLOAT_CMP);
                    out.push(shape.index());
                    out.push(o.index());
                }
                VBinOp::Sat(shape, o) => {
                    out.push(op::simd::VSAT_BIN);
                    out.push(shape.index());
                    out.push(o.index());
                }
                VBinOp::Narrow(shape, o) => {
                    out.push(op::simd::VNARROW);
                    out.push(shape.index());
                    out.push(o.index());
                }
                VBinOp::PMinMax(shape, o) => {
                    out.push(op::simd::VPMINMAX);
                    out.push(shape.index());
                    out.push(o.index());
                }
                VBinOp::Avgr(shape) => {
                    out.push(op::simd::VAVGR);
                    out.push(shape.index());
                }
                VBinOp::Dot => out.push(op::simd::VDOT),
                VBinOp::DotI8 => out.push(op::simd::VDOT_I8),
                VBinOp::ExtMul(shape, o) => {
                    out.push(op::simd::VEXTMUL);
                    out.push(shape.index());
                    out.push(o.index());
                }
                VBinOp::Q15MulrSat => out.push(op::simd::VQ15MULR),
                VBinOp::Bit(o) => {
                    out.push(op::simd::VBIT_BIN);
                    out.push(o.index());
                }
                VBinOp::Swizzle => out.push(op::simd::SWIZZLE),
            }
            write_val(out, cur_val, *a);
            write_val(out, cur_val, *rhs);
        }
        Inst::VTernary { op: t, a, b, c } => {
            out.push(op::SIMD);
            match *t {
                VTernaryOp::Bitselect => out.push(op::simd::BITSELECT),
                VTernaryOp::Fma { shape, neg } => {
                    out.push(op::simd::VFMA);
                    out.push(shape.index());
                    out.push(neg as u8);
                }
            }
            write_val(out, cur_val, *a);
            write_val(out, cur_val, *b);
            write_val(out, cur_val, *c);
        }
        Inst::VReduce { op: r, a } => {
            out.push(op::SIMD);
            match *r {
                VReduceOp::AnyTrue => out.push(op::simd::VANY_TRUE),
                VReduceOp::AllTrue(shape) => {
                    out.push(op::simd::VALL_TRUE);
                    out.push(shape.index());
                }
                VReduceOp::Bitmask(shape) => {
                    out.push(op::simd::VBITMASK);
                    out.push(shape.index());
                }
            }
            write_val(out, cur_val, *a);
        }
    }
}

/// Decode the 16 value/lane bytes of a `v128.const` / `i8x16.shuffle`.
fn dec_byte16(c: &mut Cursor) -> Result<[u8; 16], DecodeError> {
    let s = c.take(16)?;
    let mut a = [0u8; 16];
    a.copy_from_slice(s);
    Ok(a)
}

/// Decode a [`VShape`] index byte.
fn dec_shape(c: &mut Cursor) -> Result<VShape, DecodeError> {
    let b = c.byte()?;
    VShape::from_index(b).ok_or(DecodeError::BadOpcode(b))
}

/// Decode one SIMD sub-opcode (the byte after the [`op::SIMD`] prefix).
fn decode_simd<'a>(c: &mut Cursor<'a>) -> Result<StreamInst<'a>, DecodeError> {
    let sub = c.byte()?;
    if sub == op::simd::SHUFFLE {
        return Ok(StreamInst::Shuffle {
            lanes: dec_byte16(c)?,
            a: c.val()?,
            b: c.val()?,
        });
    }
    Ok(StreamInst::Plain(match sub {
        op::simd::CONST => Inst::ConstV128(dec_byte16(c)?),
        op::simd::LOAD => Inst::Load {
            op: LoadOp::V128,
            addr: c.val()?,
            offset: c.uleb()?,
        },
        op::simd::STORE => Inst::Store {
            op: StoreOp::V128,
            addr: c.val()?,
            value: c.val()?,
            offset: c.uleb()?,
        },
        op::simd::SPLAT => Inst::Splat {
            shape: dec_shape(c)?,
            a: c.val()?,
        },
        op::simd::EXTRACT_LANE => Inst::ExtractLane {
            shape: dec_shape(c)?,
            lane: c.byte()?,
            signed: c.byte()? != 0,
            a: c.val()?,
        },
        op::simd::REPLACE_LANE => Inst::ReplaceLane {
            shape: dec_shape(c)?,
            lane: c.byte()?,
            a: c.val()?,
            b: c.val()?,
        },
        op::simd::VSHIFT => {
            let shape = dec_shape(c)?;
            let ob = c.byte()?;
            Inst::VShift {
                shape,
                op: VShiftOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?,
                a: c.val()?,
                amt: c.val()?,
            }
        }
        op::simd::VINT_BIN => {
            let shape = dec_shape(c)?;
            let ob = c.byte()?;
            let op = VIntBinOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VBin {
                op: VBinOp::Int(shape, op),
                a: c.val()?,
                b: c.val()?,
            }
        }
        op::simd::VINT_CMP => {
            let shape = dec_shape(c)?;
            let ob = c.byte()?;
            let op = VICmpOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VBin {
                op: VBinOp::IntCmp(shape, op),
                a: c.val()?,
                b: c.val()?,
            }
        }
        op::simd::VFLOAT_CMP => {
            let shape = dec_shape(c)?;
            let ob = c.byte()?;
            let op = VFCmpOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VBin {
                op: VBinOp::FloatCmp(shape, op),
                a: c.val()?,
                b: c.val()?,
            }
        }
        op::simd::VFLOAT_BIN => {
            let shape = dec_shape(c)?;
            let ob = c.byte()?;
            let op = VFloatBinOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VBin {
                op: VBinOp::Float(shape, op),
                a: c.val()?,
                b: c.val()?,
            }
        }
        op::simd::VFLOAT_UN => {
            let shape = dec_shape(c)?;
            let ob = c.byte()?;
            let op = VFloatUnOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VUn {
                op: VUnOp::Float(shape, op),
                a: c.val()?,
            }
        }
        op::simd::VINT_UN => {
            let shape = dec_shape(c)?;
            let ob = c.byte()?;
            let op = VIntUnOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VUn {
                op: VUnOp::Int(shape, op),
                a: c.val()?,
            }
        }
        op::simd::VSAT_BIN => {
            let shape = dec_shape(c)?;
            let ob = c.byte()?;
            let op = VSatBinOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VBin {
                op: VBinOp::Sat(shape, op),
                a: c.val()?,
                b: c.val()?,
            }
        }
        op::simd::VWIDEN => {
            let shape = dec_shape(c)?;
            let ob = c.byte()?;
            let op = VWidenOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VUn {
                op: VUnOp::Widen(shape, op),
                a: c.val()?,
            }
        }
        op::simd::VNARROW => {
            let shape = dec_shape(c)?;
            let ob = c.byte()?;
            let op = VNarrowOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VBin {
                op: VBinOp::Narrow(shape, op),
                a: c.val()?,
                b: c.val()?,
            }
        }
        op::simd::VCONVERT => {
            let ob = c.byte()?;
            let op = VCvtOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VUn {
                op: VUnOp::Convert(op),
                a: c.val()?,
            }
        }
        op::simd::VPMINMAX => {
            let shape = dec_shape(c)?;
            let ob = c.byte()?;
            let op = VPMinMaxOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VBin {
                op: VBinOp::PMinMax(shape, op),
                a: c.val()?,
                b: c.val()?,
            }
        }
        op::simd::VPOPCNT => Inst::VUn {
            op: VUnOp::Popcnt,
            a: c.val()?,
        },
        op::simd::VAVGR => Inst::VBin {
            op: VBinOp::Avgr(dec_shape(c)?),
            a: c.val()?,
            b: c.val()?,
        },
        op::simd::VDOT => Inst::VBin {
            op: VBinOp::Dot,
            a: c.val()?,
            b: c.val()?,
        },
        op::simd::VDOT_I8 => Inst::VBin {
            op: VBinOp::DotI8,
            a: c.val()?,
            b: c.val()?,
        },
        op::simd::VEXTMUL => {
            let shape = dec_shape(c)?;
            let ob = c.byte()?;
            let op = VWidenOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VBin {
                op: VBinOp::ExtMul(shape, op),
                a: c.val()?,
                b: c.val()?,
            }
        }
        op::simd::VEXTADD => {
            let shape = dec_shape(c)?;
            let signed = c.byte()? != 0;
            Inst::VUn {
                op: VUnOp::ExtAddPairwise { shape, signed },
                a: c.val()?,
            }
        }
        op::simd::VQ15MULR => Inst::VBin {
            op: VBinOp::Q15MulrSat,
            a: c.val()?,
            b: c.val()?,
        },
        op::simd::VFMA => {
            let shape = dec_shape(c)?;
            let neg = c.byte()? != 0;
            Inst::VTernary {
                op: VTernaryOp::Fma { shape, neg },
                a: c.val()?,
                b: c.val()?,
                c: c.val()?,
            }
        }
        op::simd::VANY_TRUE => Inst::VReduce {
            op: VReduceOp::AnyTrue,
            a: c.val()?,
        },
        op::simd::VALL_TRUE => Inst::VReduce {
            op: VReduceOp::AllTrue(dec_shape(c)?),
            a: c.val()?,
        },
        op::simd::VBITMASK => Inst::VReduce {
            op: VReduceOp::Bitmask(dec_shape(c)?),
            a: c.val()?,
        },
        op::simd::VBIT_BIN => {
            let ob = c.byte()?;
            let op = VBitBinOp::from_index(ob).ok_or(DecodeError::BadOpcode(ob))?;
            Inst::VBin {
                op: VBinOp::Bit(op),
                a: c.val()?,
                b: c.val()?,
            }
        }
        op::simd::NOT => Inst::VUn {
            op: VUnOp::Not,
            a: c.val()?,
        },
        op::simd::BITSELECT => Inst::VTernary {
            op: VTernaryOp::Bitselect,
            a: c.val()?,
            b: c.val()?,
            c: c.val()?,
        },
        op::simd::SWIZZLE => Inst::VBin {
            op: VBinOp::Swizzle,
            a: c.val()?,
            b: c.val()?,
        },
        other => return Err(DecodeError::BadOpcode(other)),
    }))
}

fn fbin_base(ty: FloatTy) -> u8 {
    match ty {
        FloatTy::F32 => op::F32_BIN,
        FloatTy::F64 => op::F64_BIN,
    }
}
fn fun_base(ty: FloatTy) -> u8 {
    match ty {
        FloatTy::F32 => op::F32_UN,
        FloatTy::F64 => op::F64_UN,
    }
}
fn fcmp_base(ty: FloatTy) -> u8 {
    match ty {
        FloatTy::F32 => op::F32_CMP,
        FloatTy::F64 => op::F64_CMP,
    }
}

fn encode_term(out: &mut Vec<u8>, cur_val: u32, t: &Terminator) {
    match t {
        Terminator::Br { target, args } => {
            out.push(op::BR);
            write_edge(out, cur_val, *target, args);
        }
        Terminator::BrIf {
            cond,
            then_blk,
            then_args,
            else_blk,
            else_args,
        } => {
            out.push(op::BR_IF);
            write_val(out, cur_val, *cond);
            write_edge(out, cur_val, *then_blk, then_args);
            write_edge(out, cur_val, *else_blk, else_args);
        }
        Terminator::BrTable {
            idx,
            targets,
            default,
        } => {
            out.push(op::BR_TABLE);
            write_val(out, cur_val, *idx);
            write_edge(out, cur_val, default.0, &default.1);
            write_uleb(out, targets.len() as u64);
            let mut runs: Vec<(u64, Option<&temen_ir::Edge>)> = Vec::new();
            let mut i = 0;
            while i < targets.len() {
                let start = i;
                let cur = &targets[start];
                i += 1;
                while i < targets.len()
                    && (i - start) < MAX_BR_TABLE_RUN as usize
                    && &targets[i] == cur
                {
                    i += 1;
                }
                let run_len = (i - start) as u64;
                if cur == default {
                    runs.push((run_len, None));
                } else {
                    runs.push((run_len, Some(cur)));
                }
            }
            write_uleb(out, runs.len() as u64);
            for (run_len, edge) in runs {
                write_uleb(out, run_len);
                match edge {
                    Some((target, args)) => {
                        out.push(0);
                        write_edge(out, cur_val, *target, args);
                    }
                    None => out.push(1),
                }
            }
        }
        Terminator::Return(vals) => {
            out.push(op::RETURN);
            write_vals(out, cur_val, vals);
        }
        Terminator::ReturnCall { func, args } => {
            out.push(op::RETURN_CALL);
            write_uleb(out, *func as u64);
            write_vals(out, cur_val, args);
        }
        Terminator::ReturnCallIndirect { ty, idx, args } => {
            out.push(op::RETURN_CALL_INDIRECT);
            write_uleb(out, *ty as u64);
            write_val(out, cur_val, *idx);
            write_vals(out, cur_val, args);
        }
        Terminator::LongJmp { buf, val } => {
            out.push(op::TERM_LONGJMP);
            write_val(out, cur_val, *buf);
            write_val(out, cur_val, *val);
        }
        Terminator::Unreachable => out.push(op::UNREACHABLE),
    }
}

fn bin_imm_base(ty: IntTy) -> u8 {
    match ty {
        IntTy::I32 => op::I32_BIN_IMM,
        IntTy::I64 => op::I64_BIN_IMM,
    }
}
fn cmp_imm_base(ty: IntTy) -> u8 {
    match ty {
        IntTy::I32 => op::I32_CMP_IMM,
        IntTy::I64 => op::I64_CMP_IMM,
    }
}
fn un_base(ty: IntTy) -> u8 {
    match ty {
        IntTy::I32 => op::I32_UN,
        IntTy::I64 => op::I64_UN,
    }
}

/// Write a v22 delta-encoded SSA operand (`cur_val - 1 - v`, `#3496`).
#[inline]
fn write_val(out: &mut Vec<u8>, cur_val: u32, v: ValIdx) {
    write_uleb(out, cur_val.wrapping_sub(1).wrapping_sub(v) as u64);
}

fn write_edge(out: &mut Vec<u8>, cur_val: u32, target: u32, args: &[ValIdx]) {
    write_uleb(out, target as u64);
    write_vals(out, cur_val, args);
}

fn write_types(out: &mut Vec<u8>, ts: &[ValType]) {
    write_uleb(out, ts.len() as u64);
    for t in ts {
        out.push(type_tag(*t));
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    write_uleb(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

fn write_vals(out: &mut Vec<u8>, cur_val: u32, vals: &[ValIdx]) {
    write_uleb(out, vals.len() as u64);
    for &v in vals {
        write_val(out, cur_val, v);
    }
}

fn type_tag(t: ValType) -> u8 {
    match t {
        ValType::I32 => op::T_I32,
        ValType::I64 => op::T_I64,
        ValType::F32 => op::T_F32,
        ValType::F64 => op::T_F64,
        ValType::V128 => op::T_V128,
        ValType::Ref => op::T_REF,
        ValType::Cap => op::T_CAP,
    }
}

pub fn write_uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            out.push(byte | 0x80);
        } else {
            out.push(byte);
            break;
        }
    }
}

pub fn write_sleb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7; // arithmetic shift (sign-extending)
        let sign_bit = byte & 0x40 != 0;
        if (v == 0 && !sign_bit) || (v == -1 && sign_bit) {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

// ----------------------------------------------------------------------------
// A guest loader's wire forms (DESIGN.md §22): the symbol table it hands `compile_linked`, and
// the `unit_info` reply it places a link unit's data by
// ----------------------------------------------------------------------------

/// Encode a guest loader's **symbol table** for `compile_linked` — what a loader (`<vm_dl.h>`) or a
/// test builds. LEB128 throughout: a row `count`, then per row a `name` (uleb length + UTF-8 bytes),
/// a `kind` byte and its payload: `0` a `call.dyn` table slot, `1` a host capability
/// `(type_id, op)`, `2` a data symbol's window address, `3` the unit's own data placement (unnamed,
/// at most one). [`temen_ir::Resolved::Func`], the static-link case, is not deliverable.
pub fn encode_symbol_table(table: &temen_ir::SymbolTable) -> Vec<u8> {
    let mut out = Vec::new();
    let rows = table.funcs.len() + table.data.len() + usize::from(table.place.is_some());
    write_uleb(&mut out, rows as u64);
    let row = |out: &mut Vec<u8>, name: &str, kind: u8| {
        write_uleb(out, name.len() as u64);
        out.extend_from_slice(name.as_bytes());
        out.push(kind);
    };
    for (name, r) in &table.funcs {
        match r {
            temen_ir::Resolved::Slot(slot) => {
                row(&mut out, name, 0);
                write_uleb(&mut out, *slot as u64);
            }
            temen_ir::Resolved::Cap(cap) => {
                row(&mut out, name, 1);
                write_uleb(&mut out, cap.type_id as u64);
                write_uleb(&mut out, cap.op as u64);
            }
            temen_ir::Resolved::Func(_) => {
                panic!("a Func binding is not deliverable through a guest symbol table")
            }
        }
    }
    for (name, addr) in &table.data {
        row(&mut out, name, 2);
        write_uleb(&mut out, *addr);
    }
    if let Some(base) = table.place {
        row(&mut out, "", 3);
        write_uleb(&mut out, base);
    }
    out
}

/// Decode an [`encode_symbol_table`] buffer. Untrusted input: `None` on any malformation (an unknown
/// kind, a named or second placement, trailing bytes), before any IR is touched. Empty bytes are the
/// empty table — what the closed `compile` op passes, so a unit with imports fails closed. A name
/// given twice keeps its last row.
pub fn decode_symbol_table(bytes: &[u8]) -> Option<temen_ir::SymbolTable> {
    let mut table = temen_ir::SymbolTable::default();
    if bytes.is_empty() {
        return Some(table);
    }
    let mut c = Cursor::new(bytes);
    let u32_of = |v: u64| u32::try_from(v).ok();
    for _ in 0..c.count().ok()? {
        let len = c.count().ok()?;
        let name = core::str::from_utf8(c.take(len).ok()?).ok()?.to_owned();
        match c.byte().ok()? {
            0 => {
                let slot = u32_of(c.uleb().ok()?)?;
                table.funcs.insert(name, temen_ir::Resolved::Slot(slot));
            }
            1 => {
                let type_id = u32_of(c.uleb().ok()?)?;
                let op = u32_of(c.uleb().ok()?)?;
                let cap = temen_ir::ResolvedCap { type_id, op };
                table.funcs.insert(name, temen_ir::Resolved::Cap(cap));
            }
            2 => {
                table.data.insert(name, c.uleb().ok()?);
            }
            3 if name.is_empty() && table.place.is_none() => {
                table.place = Some(c.uleb().ok()?);
            }
            _ => return None,
        }
    }
    c.at_end().then_some(table)
}

/// The `Jit` op `unit_info` reply for an encoded unit (DESIGN.md §22): what a guest loader needs to
/// place its data. LEB128: the room the data needs ([`temen_ir::unit_data_span`]), then its data
/// exports, a `count` and per export a `name` (uleb length + UTF-8 bytes) and its `offset` in that
/// room. A runnable module has no placeable data, so its reply is empty room and no exports. Fails
/// as [`decode_unit`] does on a malformed blob.
pub fn unit_info(bytes: &[u8]) -> Result<Vec<u8>, DecodeError> {
    let object = wire::sniff_kind(bytes) == Some(wire::KIND_OBJECT);
    let m = decode_unit(bytes)?;
    let mut out = Vec::new();
    if !object {
        write_uleb(&mut out, 0);
        write_uleb(&mut out, 0);
        return Ok(out);
    }
    write_uleb(&mut out, temen_ir::unit_data_span(&m));
    let exports: Vec<&DataExport> = m.data_exports.iter().filter(|e| !e.tls).collect();
    write_uleb(&mut out, exports.len() as u64);
    for e in exports {
        write_uleb(&mut out, e.name.len() as u64);
        out.extend_from_slice(e.name.as_bytes());
        write_uleb(&mut out, e.offset);
    }
    Ok(out)
}

// ----------------------------------------------------------------------------
// Decoding (untrusted-input-facing)
// ----------------------------------------------------------------------------

/// Contiguous `(start, len)` span into a [`FuncStream`]'s reusable `vals` buffer (`#3473`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ValSpan {
    pub start: u32,
    pub len: u32,
}

impl ValSpan {
    #[inline]
    pub fn slice(self, buf: &[ValIdx]) -> &[ValIdx] {
        let lo = self.start as usize;
        &buf[lo..lo + self.len as usize]
    }
}

/// One branch edge in a [`StreamTerm`]: target block plus argument span into [`FuncStream::vals`].
pub type StreamEdge = (BlockIdx, ValSpan);

/// One run in a run-length-encoded `br_table` (`#3493`): repeats `edge` (`None` = the `default`
/// edge) `run_len` consecutive times (`run_len >= 1`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StreamBrTableRun {
    pub run_len: u32,
    pub edge: Option<StreamEdge>,
}

/// Zero-allocation streamed IR instruction (`#3473`).
///
/// Fixed-size non-allocating opcodes travel inline as [`StreamInst::Plain`] (identical to
/// [`Inst`], zero heap allocations), while the 9 variable-length / boxed opcodes reference their
/// arguments via [`ValSpan`] into [`FuncStream`]'s reusable scratch buffer and borrow symbol byte
/// slices directly from the wire input `&'a [u8]`.
pub enum StreamInst<'a> {
    Plain(Inst),
    Call {
        func: FuncIdx,
        args: ValSpan,
    },
    RefSym {
        sym: SymId,
        name: &'a [u8],
    },
    CallIndirect {
        ty: u32,
        idx: ValIdx,
        args: ValSpan,
    },
    CapCall {
        type_id: u32,
        op: u32,
        sig: u32,
        handle: ValIdx,
        args: ValSpan,
    },
    CallImport {
        import: u32,
        op: u32,
        args: ValSpan,
    },
    CallSym {
        import: u32,
        handle: ValIdx,
        args: ValSpan,
    },
    DataSym {
        sym: SymId,
        name: &'a [u8],
        addend: i64,
        tls: bool,
    },
    CallImportDyn {
        ty: u32,
        op: u32,
        handle: ValIdx,
        args: ValSpan,
    },
    Shuffle {
        lanes: [u8; 16],
        a: ValIdx,
        b: ValIdx,
    },
}

impl StreamInst<'_> {
    /// Materialize an owned [`Inst`] from this streamed instruction and its `vals` scratch slice.
    fn into_inst(self, vals: &[ValIdx]) -> Inst {
        match self {
            StreamInst::Plain(inst) => inst,
            StreamInst::Call { func, args } => Inst::Call {
                func,
                args: args.slice(vals).into(),
            },
            StreamInst::RefSym { name, .. } => Inst::RefSym { name: name.into() },
            StreamInst::CallIndirect { ty, idx, args } => {
                Inst::CallIndirect(Box::new(temen_ir::CallIndirect {
                    ty,
                    idx,
                    args: args.slice(vals).into(),
                }))
            }
            StreamInst::CapCall {
                type_id,
                op,
                sig,
                handle,
                args,
            } => Inst::CapCall(Box::new(temen_ir::CapCall {
                type_id,
                op,
                sig,
                handle,
                args: args.slice(vals).into(),
            })),
            StreamInst::CallImport { import, op, args } => {
                Inst::CallImport(Box::new(temen_ir::CallImport {
                    import,
                    op,
                    args: args.slice(vals).into(),
                }))
            }
            StreamInst::CallSym {
                import,
                handle,
                args,
            } => Inst::CallSym(Box::new(temen_ir::CallSym {
                import,
                handle,
                args: args.slice(vals).into(),
            })),
            StreamInst::DataSym {
                name, addend, tls, ..
            } => Inst::DataSym(Box::new(temen_ir::DataSym {
                name: name.into(),
                addend,
                tls,
            })),
            StreamInst::CallImportDyn {
                ty,
                op,
                handle,
                args,
            } => Inst::CallImportDyn(Box::new(temen_ir::CallImportDyn {
                ty,
                op,
                handle,
                args: args.slice(vals).into(),
            })),
            StreamInst::Shuffle { lanes, a, b } => Inst::Shuffle {
                lanes: Box::new(lanes),
                a,
                b,
            },
        }
    }

    /// Number of SSA results this instruction appends to `cur_val` (v22 `#3496`).
    #[inline]
    pub fn result_count(
        &self,
        fn_results: impl Fn(u32) -> Option<usize>,
        imports: &[Import],
        types: &[TypeEntry],
    ) -> usize {
        match self {
            StreamInst::Plain(inst) => inst.result_count(&[], imports, types),
            StreamInst::DataSym { .. } | StreamInst::RefSym { .. } | StreamInst::Shuffle { .. } => {
                1
            }
            StreamInst::Call { func, .. } => fn_results(*func).unwrap_or(0),
            StreamInst::CallIndirect { ty, .. } | StreamInst::CapCall { sig: ty, .. } => {
                match types.get(*ty as usize) {
                    Some(TypeEntry::Func(ft)) => ft.results.len(),
                    _ => 0,
                }
            }
            StreamInst::CallImport { import, op, .. } => {
                temen_ir::import_op_sig_idx(imports, types, *import, *op)
                    .map_or(0, |(_, ft)| ft.results.len())
            }
            StreamInst::CallSym { import, .. } => {
                temen_ir::import_op_sig_idx(imports, types, *import, 0)
                    .map_or(0, |(_, ft)| ft.results.len())
            }
            StreamInst::CallImportDyn { ty, op, .. } => {
                temen_ir::iface_op_sig_idx(types, *ty, *op).map_or(0, |(_, ft)| ft.results.len())
            }
        }
    }
}

/// Zero-allocation streamed block terminator (`#3473`). Argument lists live in [`FuncStream::vals`]
/// and `BrTable` runs live in [`FuncStream::br_table_runs`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StreamTerm {
    Br {
        target: BlockIdx,
        args: ValSpan,
    },
    BrIf {
        cond: ValIdx,
        then_blk: BlockIdx,
        then_args: ValSpan,
        else_blk: BlockIdx,
        else_args: ValSpan,
    },
    BrTable {
        idx: ValIdx,
        table_len: u32,
        runs_len: u32,
        default: StreamEdge,
    },
    Return(ValSpan),
    ReturnCall {
        func: FuncIdx,
        args: ValSpan,
    },
    ReturnCallIndirect {
        ty: u32,
        idx: ValIdx,
        args: ValSpan,
    },
    LongJmp {
        buf: ValIdx,
        val: ValIdx,
    },
    Unreachable,
}

impl StreamTerm {
    /// Materialize an owned [`Terminator`] from this streamed terminator and its scratch buffers.
    fn into_terminator(self, vals: &[ValIdx], runs: &[StreamBrTableRun]) -> Terminator {
        match self {
            StreamTerm::Br { target, args } => Terminator::Br {
                target,
                args: args.slice(vals).to_vec(),
            },
            StreamTerm::BrIf {
                cond,
                then_blk,
                then_args,
                else_blk,
                else_args,
            } => Terminator::BrIf {
                cond,
                then_blk,
                then_args: then_args.slice(vals).to_vec(),
                else_blk,
                else_args: else_args.slice(vals).to_vec(),
            },
            StreamTerm::BrTable {
                idx,
                table_len,
                runs_len,
                default,
            } => {
                let default_edge = (default.0, default.1.slice(vals).to_vec());
                let mut targets = Vec::with_capacity(table_len as usize);
                for run in &runs[..runs_len as usize] {
                    match run.edge {
                        Some((t, a)) => {
                            let edge = (t, a.slice(vals).to_vec());
                            for _ in 0..run.run_len {
                                targets.push(edge.clone());
                            }
                        }
                        None => {
                            for _ in 0..run.run_len {
                                targets.push(default_edge.clone());
                            }
                        }
                    }
                }
                Terminator::BrTable {
                    idx,
                    targets,
                    default: default_edge,
                }
            }
            StreamTerm::Return(args) => Terminator::Return(args.slice(vals).to_vec()),
            StreamTerm::ReturnCall { func, args } => Terminator::ReturnCall {
                func,
                args: args.slice(vals).to_vec(),
            },
            StreamTerm::ReturnCallIndirect { ty, idx, args } => Terminator::ReturnCallIndirect {
                ty,
                idx,
                args: args.slice(vals).to_vec(),
            },
            StreamTerm::LongJmp { buf, val } => Terminator::LongJmp { buf, val },
            StreamTerm::Unreachable => Terminator::Unreachable,
        }
    }
}

/// Zero-AST scanned view of a wire-encoded module (`#3416`, flat interned signature pool `#3493`):
/// all module-level sections are decoded, the optional trailing debug section is syntax-validated,
/// and each v21 function body is kept as its raw `&'a [u8]` slice (starting directly at `nblocks`)
/// together with its interned `(params, results)` signature in one contiguous flat `sig_types`
/// pool — avoiding upfront `Vec<Func>` / `Vec<Block>` / `Vec<Inst>` and per-function signature
/// heap allocations.
pub struct ScannedModule<'a> {
    pub object: bool,
    pub memory: Option<Memory>,
    /// v20 (#3472): zero-copy interned symbol table borrowing directly from the wire buffer.
    pub syms: SymTable<'a>,
    /// Byte span `(lo, hi)` of `syms.blob` within the original wire slice passed to `scan_*`, so
    /// lazy wire decoders can reconstruct `SymTableRef` without copying symbol bytes.
    pub sym_blob_span: (usize, usize),
    pub data: Vec<Data>,
    pub data_funcref_slots: Vec<u64>,
    pub data_ptrs: Vec<DataPtr>,
    pub data_funcrefs: Vec<temen_ir::DataFuncref>,
    pub tls: Vec<Data>,
    pub imports: Vec<Import>,
    pub exports: Vec<Export>,
    pub data_exports: Vec<DataExport>,
    pub impl_exports: Vec<temen_ir::ImplExport>,
    pub types: Vec<temen_ir::TypeEntry>,
    /// v20 (#3472): object-dialect header PIC facts (present iff `object == true`), verified
    /// fail-closed against all function bodies by `temen_verify::verify_scanned_module`.
    pub header_pic_facts: Option<HeaderPicFacts>,
    /// Flat contiguous pool of deduplicated function `(params, results)` types (`#3493`).
    sig_types: Vec<ValType>,
    /// Per unique signature `(params_start, params_end, results_end)` offsets into `sig_types`.
    sig_spans: Vec<(u32, u32, u32)>,
    /// Per function (`0..func_count()`) index into `sig_spans` (validated `< sig_spans.len()`).
    func_sigs: Vec<u32>,
    /// Raw v21 byte slice for each function body (`0..func_count()`), starting directly at
    /// `nblocks`.
    pub bodies: Vec<&'a [u8]>,
    pub debug_info: Option<DebugInfo>,
}

impl<'a> ScannedModule<'a> {
    /// Number of functions declared in this module/unit.
    #[inline]
    pub fn func_count(&self) -> usize {
        self.func_sigs.len()
    }

    /// Parameter and result type slices for function `idx`.
    #[inline]
    pub fn func_sig(&self, idx: usize) -> Option<(&[ValType], &[ValType])> {
        let &si = self.func_sigs.get(idx)?;
        let &(p_lo, p_hi, r_hi) = self.sig_spans.get(si as usize)?;
        Some((
            &self.sig_types[p_lo as usize..p_hi as usize],
            &self.sig_types[p_hi as usize..r_hi as usize],
        ))
    }

    /// Parameter type slice for function `idx`.
    #[inline]
    pub fn func_params(&self, idx: usize) -> &[ValType] {
        let (p_lo, p_hi, _) = self.sig_spans[self.func_sigs[idx] as usize];
        &self.sig_types[p_lo as usize..p_hi as usize]
    }

    /// Result type slice for function `idx`.
    #[inline]
    pub fn func_results(&self, idx: usize) -> &[ValType] {
        let (_, p_hi, r_hi) = self.sig_spans[self.func_sigs[idx] as usize];
        &self.sig_types[p_hi as usize..r_hi as usize]
    }

    /// Materialize empty-body signature-only [`Func`] stubs (for lazy wire-backed modules).
    pub fn stub_funcs(&self) -> Vec<Func> {
        self.func_sigs
            .iter()
            .map(|&si| {
                let (p_lo, p_hi, r_hi) = self.sig_spans[si as usize];
                Func {
                    params: self.sig_types[p_lo as usize..p_hi as usize].to_vec(),
                    results: self.sig_types[p_hi as usize..r_hi as usize].to_vec(),
                    blocks: Vec::new(),
                }
            })
            .collect()
    }

    /// Total encoded byte length across all function bodies.
    pub fn body_bytes(&self) -> usize {
        self.bodies.iter().map(|b| b.len()).sum()
    }

    /// Decode a single function body `idx` into an owned [`Func`] AST (for on-demand / lazy
    /// compilation, `#3411` / `#3416`).
    pub fn decode_func(&self, idx: usize) -> Result<Func, DecodeError> {
        let body = *self.bodies.get(idx).ok_or(DecodeError::UnexpectedEof)?;
        let (params, results) = self.func_sig(idx).ok_or(DecodeError::UnexpectedEof)?;
        decode_func_body(
            body,
            params,
            results,
            |fi| self.func_sig(fi as usize).map(|(_, r)| r.len()),
            &self.imports,
            &self.types,
            self.object,
            self.syms.as_ref(),
        )
    }

    /// Return the canonical [`temen_ir::PicLayout`] and [`temen_ir::pic_unit_flags`] bitmask
    /// matching `PicLayout::from_module` + `pic_unit_flags`.
    ///
    /// For v20+ object units (`header_pic_facts.is_some()`), this runs in **O(header)** with zero
    /// function-body scanning (`#3472`). For runnable modules scanned via `scan_unit`, falls back
    /// to streaming function bodies once via [`FuncStream`].
    pub fn scan_pic_facts(&self) -> Result<(temen_ir::PicLayout, u8), DecodeError> {
        if let Some(ref hpf) = self.header_pic_facts {
            let mut data_syms = Vec::with_capacity(hpf.data_syms.len());
            let mut data_seen = alloc::collections::BTreeSet::new();
            for &(sym, tls) in &hpf.data_syms {
                let bytes = self.syms.get(sym).ok_or(DecodeError::BadSymId(sym.0))?;
                let s = core::str::from_utf8(bytes).unwrap_or_default();
                if data_seen.insert((s, tls)) {
                    data_syms.push((String::from(s), tls));
                }
            }
            let mut ref_syms = Vec::with_capacity(hpf.ref_syms.len());
            let mut ref_seen = alloc::collections::BTreeSet::new();
            for &sym in &hpf.ref_syms {
                let bytes = self.syms.get(sym).ok_or(DecodeError::BadSymId(sym.0))?;
                let s = core::str::from_utf8(bytes).unwrap_or_default();
                if ref_seen.insert(s) {
                    ref_syms.push(String::from(s));
                }
            }
            return Ok((
                temen_ir::PicLayout {
                    data_syms,
                    ref_syms,
                    call_syms: hpf.call_syms.clone(),
                    num_imports: self.imports.len() as u32,
                    uses_data_top: hpf.uses_data_top,
                },
                hpf.flags,
            ));
        }

        let mut data_syms: Vec<(String, bool)> = Vec::new();
        let mut data_seen: alloc::collections::BTreeSet<(&[u8], bool)> =
            alloc::collections::BTreeSet::new();
        let mut ref_syms: Vec<String> = Vec::new();
        let mut ref_seen: alloc::collections::BTreeSet<&[u8]> = alloc::collections::BTreeSet::new();
        let mut call_syms: Vec<u32> = Vec::new();
        let mut call_seen: alloc::collections::BTreeSet<u32> = alloc::collections::BTreeSet::new();
        let mut uses_data_top = false;
        let mut flags = 0u8;

        let mut stream = FuncStream::new();
        let mut params = Vec::new();
        let syms = self.syms.as_ref();
        for (fi, &body) in self.bodies.iter().enumerate() {
            stream.open(body, self.func_params(fi), self.object, syms)?;
            while let Some((_bi, _parent, ninsts)) = stream.next_block(&mut params)? {
                for _ in 0..ninsts {
                    let inst = stream.next_inst()?;
                    match &inst {
                        StreamInst::DataSym { name, tls, .. } => {
                            if data_seen.insert((*name, *tls)) {
                                data_syms.push((
                                    String::from(core::str::from_utf8(name).unwrap_or_default()),
                                    *tls,
                                ));
                            }
                        }
                        StreamInst::RefSym { name, .. } => {
                            if ref_seen.insert(*name) {
                                ref_syms.push(String::from(
                                    core::str::from_utf8(name).unwrap_or_default(),
                                ));
                            }
                        }
                        StreamInst::CallSym { import, .. } => {
                            if call_seen.insert(*import) {
                                call_syms.push(*import);
                            }
                        }
                        StreamInst::Plain(Inst::DataTop) => uses_data_top = true,
                        StreamInst::Plain(Inst::RefFunc { .. }) => {
                            flags |= temen_ir::pic_flag::USES_REF_FUNC;
                        }
                        StreamInst::Plain(Inst::ThreadSpawn { .. }) => {
                            flags |= temen_ir::pic_flag::USES_REF_FUNC
                                | temen_ir::pic_flag::USES_THREADS;
                        }
                        StreamInst::Plain(
                            Inst::ContNew { .. } | Inst::ContResume { .. } | Inst::Suspend { .. },
                        ) => {
                            flags |= temen_ir::pic_flag::USES_FIBERS;
                        }
                        StreamInst::Plain(Inst::SetJmp { .. }) => {
                            flags |= temen_ir::pic_flag::USES_SETJMP;
                        }
                        StreamInst::Plain(Inst::DataSelf { tls: true, .. }) => {
                            flags |= temen_ir::pic_flag::USES_DATA_SELF
                                | temen_ir::pic_flag::USES_TLS_SELF;
                        }
                        StreamInst::Plain(Inst::DataSelf { tls: false, .. }) => {
                            flags |= temen_ir::pic_flag::USES_DATA_SELF;
                        }
                        _ => {}
                    }
                    let nres = inst.result_count(
                        |f| self.func_sig(f as usize).map(|(_, r)| r.len()),
                        &self.imports,
                        &self.types,
                    );
                    stream.advance_vals(nres)?;
                }
                if matches!(stream.read_term()?, StreamTerm::LongJmp { .. }) {
                    flags |= temen_ir::pic_flag::USES_SETJMP;
                }
            }
            stream.finish()?;
        }
        Ok((
            temen_ir::PicLayout {
                data_syms,
                ref_syms,
                call_syms,
                num_imports: self.imports.len() as u32,
                uses_data_top,
            },
            flags,
        ))
    }

    /// O(header) deduplicated `(exported_symbols, needed_symbols)` summary for a v20+ object unit
    /// (`#3472`), matching `CompiledLibrary::symbol_summary()` without compiling or scanning any
    /// function bodies. Returns `None` for non-object modules.
    pub fn unit_symbol_summary(
        &self,
    ) -> Option<(
        alloc::collections::BTreeSet<String>,
        alloc::collections::BTreeSet<String>,
    )> {
        let hpf = self.header_pic_facts.as_ref()?;
        let mut exports = alloc::collections::BTreeSet::new();
        let mut needed = alloc::collections::BTreeSet::new();
        for e in &self.exports {
            exports.insert(e.name.clone());
        }
        for de in &self.data_exports {
            exports.insert(de.name.clone());
        }
        for imp in &self.imports {
            if matches!(imp.shape, temen_ir::ImportShape::Func(_)) {
                needed.insert(imp.name.clone());
            }
        }
        for r in &self.data_funcrefs {
            needed.insert(r.name.clone());
        }
        for p in &self.data_ptrs {
            if let DataPtrTarget::Sym { name, .. } = &p.target {
                needed.insert(name.clone());
            }
        }
        for &(sym, _) in &hpf.data_syms {
            if let Some(bytes) = self.syms.get(sym) {
                needed.insert(String::from(
                    core::str::from_utf8(bytes).unwrap_or_default(),
                ));
            }
        }
        for &sym in &hpf.ref_syms {
            if let Some(bytes) = self.syms.get(sym) {
                needed.insert(String::from(
                    core::str::from_utf8(bytes).unwrap_or_default(),
                ));
            }
        }
        Some((exports, needed))
    }

    /// Materialize the full [`Module`] AST by decoding all function bodies in parallel.
    pub fn decode_all(self) -> Result<Module, DecodeError> {
        let bytes = self.body_bytes();
        let funcs = decode_funcs(
            &self.bodies,
            &self.sig_types,
            &self.sig_spans,
            &self.func_sigs,
            &self.imports,
            &self.types,
            self.object,
            self.syms.as_ref(),
            temen_ir::par::threads(bytes >= 1 << 16),
        )?;
        Ok(Module {
            data_ptrs: self.data_ptrs,
            data_funcrefs: self.data_funcrefs,
            data_funcref_slots: self.data_funcref_slots,
            tls: self.tls,
            funcs,
            memory: self.memory,
            data: self.data,
            imports: self.imports,
            exports: self.exports,
            data_exports: self.data_exports,
            impl_exports: self.impl_exports,
            types: self.types,
            debug_info: self.debug_info,
        })
    }
}

/// Scan a runnable module from bytes without materializing `Func` / `Block` / `Inst` ASTs
/// (`#3416`). Rejects malformed envelopes, headers, or debug sections; never panics/OOMs.
pub fn scan_module(bytes: &[u8]) -> Result<ScannedModule<'_>, DecodeError> {
    scan_impl(bytes, false)
}

/// Scan a link unit (object dialect) or runnable module without materializing function ASTs.
pub fn scan_unit(bytes: &[u8]) -> Result<ScannedModule<'_>, DecodeError> {
    scan_impl(bytes, true)
}

/// Decode one standalone v22 function body slice (starting at `nblocks`) into an owned [`Func`],
/// given its signature `(params, results)` and module signature tables (`#3496`).
#[allow(clippy::too_many_arguments)]
pub fn decode_func_body(
    body: &[u8],
    params: &[ValType],
    results: &[ValType],
    fn_results: impl Fn(u32) -> Option<usize>,
    imports: &[Import],
    types: &[TypeEntry],
    object: bool,
    syms: SymTableRef<'_>,
) -> Result<Func, DecodeError> {
    let mut c = Cursor::new(body);
    let f = decode_func(
        &mut c,
        params,
        results,
        &fn_results,
        imports,
        types,
        object,
        syms,
    )?;
    if c.at_end() {
        Ok(f)
    } else {
        Err(DecodeError::TrailingBytes)
    }
}

/// Reusable zero-allocation streaming per-function wire decoder (`#3416`, `#3473`, `#3472`, `#3493`, `#3496`):
/// walks a function body block by block and instruction by instruction using reusable scratch
/// buffers with zero per-block, per-instruction, or per-terminator heap allocations.
pub struct FuncStream<'a> {
    c: Cursor<'a>,
    func_params: &'a [ValType],
    object: bool,
    syms: SymTableRef<'a>,
    nblocks: usize,
    next_bi: u32,
    vals: Vec<ValIdx>,
    br_runs: Vec<StreamBrTableRun>,
}

impl Default for FuncStream<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> FuncStream<'a> {
    /// Allocate an empty reusable stream (one per worker thread).
    pub fn new() -> Self {
        Self {
            c: Cursor::new(&[]),
            func_params: &[],
            object: false,
            syms: SymTableRef::empty(),
            nblocks: 0,
            next_bi: 0,
            vals: Vec::new(),
            br_runs: Vec::new(),
        }
    }

    /// Position this stream at the start of v22 `body` (`nblocks`) with its module-level
    /// `func_params`, and return `nblocks`.
    pub fn open(
        &mut self,
        body: &'a [u8],
        func_params: &'a [ValType],
        object: bool,
        syms: SymTableRef<'a>,
    ) -> Result<usize, DecodeError> {
        self.c.bytes = body;
        self.c.pos = 0;
        self.c.cur_val = 0;
        self.func_params = func_params;
        self.object = object;
        self.syms = syms;
        self.next_bi = 0;
        self.nblocks = self.c.count()?;
        Ok(self.nblocks)
    }

    /// Read the next block header (`parent`, `params`, `ninsts`) into caller-owned reusable buffer
    /// and advance `cur_val` by `params.len()`. Returns `Ok(None)` after all `nblocks`.
    pub fn next_block(
        &mut self,
        params_out: &mut Vec<ValType>,
    ) -> Result<Option<(u32, u32, usize)>, DecodeError> {
        if self.next_bi as usize >= self.nblocks {
            return Ok(None);
        }
        let bi = self.next_bi;
        self.next_bi += 1;
        let parent = self.c.block_back(bi)?;
        params_out.clear();
        if bi == 0 {
            params_out.extend_from_slice(self.func_params);
        } else {
            let nparams = self.c.count()?;
            for _ in 0..nparams {
                params_out.push(decode_type(&mut self.c)?);
            }
        }
        self.c.advance_vals(params_out.len())?;
        let ninsts = self.c.count()?;
        Ok(Some((bi, parent, ninsts)))
    }

    /// Decode the next instruction in the current block into [`StreamInst`] using the single
    /// canonical wire decoder (zero per-instruction heap allocation, `#3473`).
    #[inline]
    pub fn next_inst(&mut self) -> Result<StreamInst<'a>, DecodeError> {
        self.vals.clear();
        decode_inst_stream(&mut self.c, self.object, self.syms, &mut self.vals)
    }

    /// Advance the v22 delta-decoding `cur_val` counter by `n` results produced by the previous
    /// instruction (`#3496`).
    #[inline]
    pub fn advance_vals(&mut self, n: usize) -> Result<(), DecodeError> {
        self.c.advance_vals(n)
    }

    /// Directly set the v22 delta-decoding `cur_val` counter (`#3496`).
    #[inline]
    pub fn set_cur_val(&mut self, cur_val: u32) {
        self.c.cur_val = cur_val;
    }

    /// Decode the current block's terminator into [`StreamTerm`] using the single canonical wire
    /// decoder (zero per-terminator heap allocation, `#3473`).
    #[inline]
    pub fn read_term(&mut self) -> Result<StreamTerm, DecodeError> {
        self.vals.clear();
        self.br_runs.clear();
        decode_term_stream(&mut self.c, &mut self.vals, &mut self.br_runs)
    }

    /// Resolve a [`ValSpan`] returned by the most recent [`Self::next_inst`] or
    /// [`Self::read_term`] call.
    #[inline]
    pub fn vals(&self, span: ValSpan) -> &[ValIdx] {
        span.slice(&self.vals)
    }

    /// `BrTable` run-length-encoded runs decoded by the most recent [`Self::read_term`] call
    /// (`#3493`).
    #[inline]
    pub fn br_table_runs(&self) -> &[StreamBrTableRun] {
        &self.br_runs
    }

    /// Verify that the function body slice has zero trailing bytes.
    pub fn finish(&self) -> Result<(), DecodeError> {
        if self.c.at_end() {
            Ok(())
        } else {
            Err(DecodeError::TrailingBytes)
        }
    }
}

/// Decode a module from bytes. Rejects malformed input; never panics/OOMs.
pub fn decode_module(bytes: &[u8]) -> Result<Module, DecodeError> {
    decode_impl(bytes, false)
}

/// The declared window (`size_log2`) of an encoded **runnable module**, read from its header without
/// decoding the rest — what a loader needs before it commits to a decode: an `execve`'s window fit
/// and heap placement (#763). The memory descriptor is the first thing after the wire header, so
/// this reads two bytes past it. `None` for anything that is not a current-version runnable
/// module's encoding, or declares no memory. It checks nothing else: [`decode_module`] (and the
/// verifier after it) still decide whether the bytes are a module at all.
pub fn module_window_log2(bytes: &[u8]) -> Option<u8> {
    let (hdr, payload) = wire::read_header(bytes).ok()?;
    if hdr.kind != wire::KIND_MODULE || hdr.version != VERSION {
        return None;
    }
    match payload {
        [1, size_log2, ..] => Some(*size_log2),
        _ => None,
    }
}

/// True if `bytes` begins with a current-version TEMEN object-dialect (`KIND_OBJECT`) wire header
/// (`.temeno` or dynamically-linked Stage 4 PIC `.temen` unit, `#3470`), checked in O(1) without
/// scanning or decoding the payload.
pub fn is_object_wire(bytes: &[u8]) -> bool {
    matches!(
        wire::read_header(bytes),
        Ok((hdr, _)) if hdr.kind == wire::KIND_OBJECT && hdr.version == VERSION && hdr.flags == 0
    )
}

/// Decode a **link unit** (object dialect) — or a runnable module; the header flag picks the
/// dialect. Tooling-facing (the linker's input path), but held to the same fail-closed
/// never-panic/never-OOM bar as [`decode_module`]: it shares this decoder and fuzzers reach it.
pub fn decode_unit(bytes: &[u8]) -> Result<Module, DecodeError> {
    decode_impl(bytes, true)
}

fn decode_impl(bytes: &[u8], allow_object: bool) -> Result<Module, DecodeError> {
    scan_impl(bytes, allow_object)?.decode_all()
}

fn scan_impl(bytes: &[u8], allow_object: bool) -> Result<ScannedModule<'_>, DecodeError> {
    // The unified TEMEN wire header (WIRE.md). The shared reader checks only the magic; this path
    // enforces its own kind/version/flags — every mismatch fails closed *here, at the header*, before
    // a single section is read, so link scaffolding (the object dialect) and every foreign kind stay
    // unreachable from the runtime load path.
    let (hdr, payload) = wire::read_header(bytes).map_err(|e| match e {
        wire::HeaderError::Truncated => DecodeError::UnexpectedEof,
        wire::HeaderError::BadMagic => DecodeError::BadMagic,
    })?;
    let object = match hdr.kind {
        wire::KIND_MODULE => false,
        wire::KIND_OBJECT => true,
        other => return Err(DecodeError::BadKind(other)),
    };
    // Exact-version only: the decoder accepts the current `VERSION` and nothing else (the v9
    // compatibility window was retired by the #900 wire rev; every other version fails closed).
    if hdr.version != VERSION {
        return Err(DecodeError::BadVersion(hdr.version));
    }
    // Reserved flag bits fail closed.
    if hdr.flags != 0 {
        return Err(DecodeError::BadFlags(hdr.flags));
    }
    if object && !allow_object {
        return Err(DecodeError::ObjectInput);
    }
    let mut c = Cursor::new(payload);
    let memory = match c.byte()? {
        0 => None,
        1 => {
            let size_log2 = c.byte()?;
            match c.byte()? {
                0 => {}
                other => return Err(DecodeError::BadMemoryFlag(other)),
            }
            Some(Memory { size_log2 })
        }
        other => return Err(DecodeError::BadMemoryFlag(other)),
    };
    // v20 (#3472): interned symbol table. Grows incrementally (attacker-influenced counts) and
    // borrows `blob` zero-copy directly from `bytes[sym_blob_lo..sym_blob_hi]`.
    let nsyms = c.count()?;
    let total_bytes = c.count()?;
    let mut sym_ends = Vec::new();
    let mut acc: usize = 0;
    for _ in 0..nsyms {
        let len = c.count()?;
        acc = acc.checked_add(len).ok_or(DecodeError::BadSymTable)?;
        if acc > total_bytes {
            return Err(DecodeError::BadSymTable);
        }
        sym_ends.push(u32::try_from(acc).map_err(|_| DecodeError::CountTooLarge)?);
    }
    if acc != total_bytes {
        return Err(DecodeError::BadSymTable);
    }
    let sym_blob_lo = wire::HEADER_LEN + c.pos;
    let sym_blob = c.take(total_bytes)?;
    let sym_blob_hi = wire::HEADER_LEN + c.pos;
    let syms = SymTable {
        blob: sym_blob,
        ends: sym_ends,
    };
    let read_sym_str = |c: &mut Cursor<'_>| -> Result<String, DecodeError> {
        let id = SymId(c.idx()?);
        Ok(syms.get_str(id)?.to_owned())
    };
    // Data segments (§3a / D40), mirroring the encoder. Grow incrementally rather than
    // `with_capacity(ndata)` — `ndata` is attacker-influenced, and pre-reserving ~40 B/elem is a
    // ~40x allocation amplification (audit #7); every other decoder collection grows on demand.
    let ndata = c.count()?;
    let mut data = Vec::new();
    for _ in 0..ndata {
        let readonly = c.flag()?;
        let offset = c.uleb()?;
        let len = c.count()?;
        let bytes = c.take(len)?.to_vec();
        data.push(Data {
            offset,
            readonly,
            bytes,
        });
    }
    // Data-image funcref slots (v13, #1830), mirroring the encoder. Byte shape only — the verifier
    // checks each against the image. Grows on demand (the count is attacker-influenced).
    let nslots = c.count()?;
    let mut data_funcref_slots = Vec::new();
    for _ in 0..nslots {
        data_funcref_slots.push(c.uleb()?);
    }
    // Object-only `data.ptr` relocation section (v9; v20 interned SymId), mirroring the encoder.
    let mut data_ptrs = Vec::new();
    if object {
        let nptrs = c.count()?;
        for _ in 0..nptrs {
            let tls = c.flag()?;
            let at = c.uleb()?;
            let target = match c.byte()? {
                0 => DataPtrTarget::SelfOff(c.uleb()?),
                1 => DataPtrTarget::Sym {
                    name: read_sym_str(&mut c)?,
                    addend: c.sleb()?,
                },
                b => return Err(DecodeError::BadDataPtrTag(b)),
            };
            data_ptrs.push(DataPtr { at, target, tls });
        }
    }
    // Object-only `data.funcref` relocation section (v20 interned SymId), mirroring the encoder.
    let mut data_funcrefs = Vec::new();
    if object {
        let nrefs = c.count()?;
        for _ in 0..nrefs {
            let at = c.uleb()?;
            let name = read_sym_str(&mut c)?;
            data_funcrefs.push(temen_ir::DataFuncref { at, name });
        }
    }
    // Object-only thread-local template section (v12, #1715), mirroring the encoder. Grows on demand.
    let mut tls = Vec::new();
    if object {
        let nseg = c.count()?;
        for _ in 0..nseg {
            let offset = c.uleb()?;
            let len = c.count()?;
            let bytes = c.take(len)?.to_vec();
            tls.push(Data {
                offset,
                readonly: false,
                bytes,
            });
        }
    }
    // §7 import section (v2; v20 interned SymId): mirrors the encoder.
    let nimports = c.count()?;
    let mut imports = Vec::new();
    for _ in 0..nimports {
        let name = read_sym_str(&mut c)?;
        let shape = match c.byte()? {
            0 => temen_ir::ImportShape::Func(c.uleb()? as u32),
            1 => temen_ir::ImportShape::Interface(c.uleb()? as u32),
            b => return Err(DecodeError::BadImportShape(b)),
        };
        // v4: the binding mode byte (0 = required, 1 = rebindable); anything else fails closed.
        let mode = match c.byte()? {
            0 => temen_ir::ImportMode::Required,
            1 => temen_ir::ImportMode::Rebindable,
            b => return Err(DecodeError::BadImportMode(b)),
        };
        imports.push(Import { name, shape, mode });
    }
    // Export section (v3; v20 interned SymId): mirrors the encoder.
    let nexports = c.count()?;
    let mut exports = Vec::new();
    for _ in 0..nexports {
        let name = read_sym_str(&mut c)?;
        let func = c.uleb()? as FuncIdx;
        exports.push(Export { name, func });
    }
    // Object-only data-export section (v9; v20 interned SymId), mirroring the encoder.
    let mut data_exports = Vec::new();
    if object {
        let ndexports = c.count()?;
        for _ in 0..ndexports {
            let name = read_sym_str(&mut c)?;
            let offset = c.uleb()?;
            let tls = c.flag()?;
            data_exports.push(DataExport { name, offset, tls });
        }
    }
    // Type section (v6; v20 interned SymId for interface op names): mirrors the encoder.
    let ntypes = c.count()?;
    let mut types = Vec::new();
    for _ in 0..ntypes {
        types.push(match c.byte()? {
            0 => temen_ir::TypeEntry::Func(temen_ir::FuncType {
                params: decode_types(&mut c)?,
                results: decode_types(&mut c)?,
            }),
            1 => {
                let nelems = c.count()?;
                let mut elems = Vec::new();
                for _ in 0..nelems {
                    let name = read_sym_str(&mut c)?;
                    let ty = c.uleb()? as u32;
                    elems.push(temen_ir::IfaceOp { name, ty });
                }
                temen_ir::TypeEntry::Interface(elems)
            }
            b => return Err(DecodeError::BadTypeTag(b)),
        });
    }
    // Impl-export section (v5; +iface in v6; v20 interned SymId): mirrors the encoder.
    let nimpl = c.count()?;
    let mut impl_exports = Vec::new();
    for _ in 0..nimpl {
        let name = read_sym_str(&mut c)?;
        let interface = c.uleb()? as u32;
        let nops = c.count()?;
        let mut ops = Vec::new();
        for _ in 0..nops {
            ops.push(c.uleb()? as FuncIdx);
        }
        let threaded = match c.uleb()? {
            0 => false,
            1 => true,
            p => return Err(DecodeError::BadOfferPolicy(p)),
        };
        impl_exports.push(temen_ir::ImplExport {
            name,
            interface,
            ops,
            threaded,
        });
    }
    // v20 (#3472): object-only `HeaderPicFacts` section right before function bodies.
    let header_pic_facts = if object {
        let flags = c.byte()?;
        if flags & !PIC_FLAGS_VALID_MASK != 0 {
            return Err(DecodeError::BadPicFlags(flags));
        }
        let uses_data_top = c.flag()?;
        let ndata_syms = c.count()?;
        let mut data_syms = Vec::new();
        for _ in 0..ndata_syms {
            let sym = SymId(c.idx()?);
            if syms.get(sym).is_none() {
                return Err(DecodeError::BadSymId(sym.0));
            }
            let tls = c.flag()?;
            data_syms.push((sym, tls));
        }
        let nref_syms = c.count()?;
        let mut ref_syms = Vec::new();
        for _ in 0..nref_syms {
            let sym = SymId(c.idx()?);
            if syms.get(sym).is_none() {
                return Err(DecodeError::BadSymId(sym.0));
            }
            ref_syms.push(sym);
        }
        let ncall_syms = c.count()?;
        let mut call_syms = Vec::new();
        for _ in 0..ncall_syms {
            call_syms.push(c.idx()?);
        }
        Some(HeaderPicFacts {
            data_syms,
            ref_syms,
            call_syms,
            uses_data_top,
            flags,
        })
    } else {
        None
    };
    // v21 (#3493): module-level interned function signature pool + per-function signature index
    // table, followed by length-prefixed function bodies (starting directly at `nblocks`).
    let nsigs = c.count()?;
    let mut sig_types = Vec::new();
    let mut sig_spans = Vec::with_capacity(nsigs);
    for _ in 0..nsigs {
        let p_lo = sig_types.len();
        let nparams = c.count()?;
        for _ in 0..nparams {
            sig_types.push(decode_type(&mut c)?);
        }
        let p_hi = sig_types.len();
        let nresults = c.count()?;
        for _ in 0..nresults {
            sig_types.push(decode_type(&mut c)?);
        }
        let r_hi = sig_types.len();
        sig_spans.push((
            u32::try_from(p_lo).map_err(|_| DecodeError::CountTooLarge)?,
            u32::try_from(p_hi).map_err(|_| DecodeError::CountTooLarge)?,
            u32::try_from(r_hi).map_err(|_| DecodeError::CountTooLarge)?,
        ));
    }
    let nfuncs = c.count()?;
    let mut func_sigs: Vec<u32> = Vec::with_capacity(nfuncs);
    for _ in 0..nfuncs {
        let si = c.idx()?;
        if (si as usize) >= sig_spans.len() {
            return Err(DecodeError::BadFuncSig(si));
        }
        func_sigs.push(si);
    }
    // v17 (#2596): each body after its length. The lengths come first, so every body is found
    // without decoding the ones before it; in v21 bodies start directly at `nblocks`.
    let mut bodies: Vec<&[u8]> = Vec::with_capacity(nfuncs);
    for _ in 0..nfuncs {
        let n = c.count()?;
        bodies.push(c.take(n)?);
    }
    // Optional strippable debug section (mirrors the encoder): present iff bytes remain after the
    // funcs. Strippable and untrusted-for-escape (§2a) — the verifier ignores it.
    let debug_info = if c.at_end() {
        None
    } else {
        let di = decode_debug_info(&mut c)?;
        // Canonicalize a vacuous debug section to `None`: it carries no information, and keeping it
        // distinct from `None` breaks text round-trip — the printer emits nothing for it, so
        // `parse ∘ print` yields `None` while `decode ∘ encode` preserves `Some` (fuzz `roundtrip`
        // crashes 2026-07-26, and 2026-09-25 for a section holding only `tls_root`).
        (!di.is_vacuous()).then_some(di)
    };
    if !c.at_end() {
        return Err(DecodeError::TrailingBytes);
    }
    Ok(ScannedModule {
        object,
        memory,
        syms,
        sym_blob_span: (sym_blob_lo, sym_blob_hi),
        data,
        data_funcref_slots,
        data_ptrs,
        data_funcrefs,
        tls,
        imports,
        exports,
        data_exports,
        impl_exports,
        types,
        header_pic_facts,
        sig_types,
        sig_spans,
        func_sigs,
        bodies,
        debug_info,
    })
}

/// Decode the §6 debug-info waist (untrusted input: counts are bounded, strings UTF-8-checked,
/// discriminants validated). Mirrors [`encode_debug_info`].
fn decode_debug_info(c: &mut Cursor) -> Result<DebugInfo, DecodeError> {
    let nfiles = c.count()?;
    let mut files = Vec::new();
    for _ in 0..nfiles {
        files.push(c.str()?);
    }
    let nlocs = c.count()?;
    let mut locs = Vec::new();
    for _ in 0..nlocs {
        locs.push(Loc {
            func: c.idx()?,
            block: c.idx()?,
            inst: c.idx()?,
            file: c.idx()?,
            line: c.idx()?,
            col: c.idx()?,
        });
    }
    let ntypes = c.count()?;
    let mut types = Vec::new();
    for _ in 0..ntypes {
        let t = match c.byte()? {
            0 => {
                let name = c.str()?;
                let encoding = match c.byte()? {
                    0 => Encoding::Signed,
                    1 => Encoding::Unsigned,
                    2 => Encoding::Float,
                    3 => Encoding::Bool,
                    b => return Err(DecodeError::BadEncoding(b)),
                };
                TypeDef::Base {
                    name,
                    encoding,
                    size: c.idx()?,
                }
            }
            1 => TypeDef::Pointer {
                name: c.str()?,
                pointee: c.idx()?,
                size: c.idx()?,
            },
            2 => TypeDef::Array {
                name: c.str()?,
                elem: c.idx()?,
                count: c.idx()?,
            },
            3 => {
                let name = c.str()?;
                let size = c.idx()?;
                let nfields = c.count()?;
                let mut fields = Vec::new();
                for _ in 0..nfields {
                    fields.push(Field {
                        name: c.str()?,
                        offset: c.idx()?,
                        ty: c.idx()?,
                    });
                }
                TypeDef::Aggregate { name, size, fields }
            }
            4 => TypeDef::Opaque {
                name: c.str()?,
                size: c.idx()?,
            },
            b => return Err(DecodeError::BadTypeDefKind(b)),
        };
        types.push(t);
    }
    let nvars = c.count()?;
    let mut vars = Vec::new();
    for _ in 0..nvars {
        let func = c.idx()?;
        let name = c.str()?;
        let ty = c.str()?;
        let loc = match c.byte()? {
            0 => VarLoc::Window { off: c.sleb()? },
            1 => VarLoc::Ssa { value: c.idx()? },
            2 => {
                let n = c.count()?;
                let mut locs = Vec::new();
                for _ in 0..n {
                    locs.push(SsaLoc {
                        block: c.idx()?,
                        inst: c.idx()?,
                        value: c.idx()?,
                    });
                }
                VarLoc::SsaList(locs)
            }
            3 => {
                let n = c.count()?;
                let mut base = Vec::new();
                for _ in 0..n {
                    base.push(SsaLoc {
                        block: c.idx()?,
                        inst: c.idx()?,
                        value: c.idx()?,
                    });
                }
                VarLoc::WindowVia {
                    base,
                    off: c.sleb()?,
                }
            }
            4 => VarLoc::Fixed { addr: c.uleb()? },
            5 => VarLoc::Tls { off: c.uleb()? },
            b => return Err(DecodeError::BadVarLoc(b)),
        };
        let type_id = match c.byte()? {
            0 => None,
            1 => Some(c.idx()?),
            b => return Err(DecodeError::BadOptionFlag(b)),
        };
        let scope = match c.byte()? {
            0 => None,
            1 => Some((c.idx()?, c.idx()?)),
            b => return Err(DecodeError::BadOptionFlag(b)),
        };
        vars.push(VarInfo {
            func,
            name,
            ty,
            loc,
            type_id,
            scope,
        });
    }
    // Opaque per-producer rich blobs (§6): bounded count, then producer + length-prefixed bytes.
    let nblobs = c.count()?;
    let mut blobs = Vec::new();
    for _ in 0..nblobs {
        let producer = c.str()?;
        let len = c.count()?;
        let bytes = c.take(len)?.to_vec();
        blobs.push(ProducerBlob { producer, bytes });
    }
    // Function names (§6) — a trailing section: an artifact from before they existed ends right after
    // the blobs, so `at_end` ⇒ none (the field was appended last, after `blobs`, for this compat).
    let mut func_names = Vec::new();
    let mut tls_root = None;
    if !c.at_end() {
        let n = c.count()?;
        for _ in 0..n {
            func_names.push(FuncName {
                func: c.idx()?,
                name: c.str()?,
            });
        }
        tls_root = match c.byte()? {
            0 => None,
            1 => Some(c.uleb()?),
            b => return Err(DecodeError::BadOptionFlag(b)),
        };
    }
    // The library files (#2341), present only when there are any (see `encode_debug_info`).
    let mut lib_files = Vec::new();
    if !c.at_end() {
        let n = c.count()?;
        for _ in 0..n {
            lib_files.push(c.idx()?);
        }
    }
    Ok(DebugInfo {
        files,
        locs,
        types,
        vars,
        blobs,
        func_names,
        tls_root,
        lib_files,
    })
}

/// A module's function bodies, each decoded from its own bytes ([`decode_func`]), which it must use
/// up, shared among up to `threads` threads (#2596). A module gets the host's threads for 64 KiB of
/// bodies or more, about half a millisecond of decoding. The error is the lowest-numbered failing
/// body's, the one an in-order decode meets first ([`temen_ir::par::try_each`]).
#[allow(clippy::too_many_arguments)]
fn decode_funcs<'a>(
    bodies: &[&'a [u8]],
    sig_types: &[ValType],
    sig_spans: &[(u32, u32, u32)],
    func_sigs: &[u32],
    imports: &[Import],
    types: &[TypeEntry],
    object: bool,
    syms: SymTableRef<'a>,
    threads: usize,
) -> Result<Vec<Func>, DecodeError> {
    let fn_results = |fi: u32| -> Option<usize> {
        let &si = func_sigs.get(fi as usize)?;
        let &(_, p_hi, r_hi) = sig_spans.get(si as usize)?;
        Some((r_hi - p_hi) as usize)
    };
    let each = |c: &mut Cursor<'a>, i: usize| {
        (c.bytes, c.pos, c.cur_val) = (bodies[i], 0, 0);
        let (p_lo, p_hi, r_hi) = sig_spans[func_sigs[i] as usize];
        let params = &sig_types[p_lo as usize..p_hi as usize];
        let results = &sig_types[p_hi as usize..r_hi as usize];
        let f = decode_func(
            c,
            params,
            results,
            &fn_results,
            imports,
            types,
            object,
            syms,
        )?;
        match c.at_end() {
            true => Ok(f),
            false => Err(DecodeError::TrailingBytes),
        }
    };
    temen_ir::par::try_each(bodies.len(), threads, || Cursor::new(&[]), each)
}

#[allow(clippy::too_many_arguments)]
fn decode_func<'a>(
    c: &mut Cursor<'a>,
    params: &[ValType],
    results: &[ValType],
    fn_results: &dyn Fn(u32) -> Option<usize>,
    imports: &[Import],
    types: &[TypeEntry],
    object: bool,
    syms: SymTableRef<'a>,
) -> Result<Func, DecodeError> {
    c.cur_val = 0;
    let nblocks = c.count()?;
    let mut bi = 0;
    let blocks = c.list(
        nblocks,
        |s| &mut s.blocks,
        |c| {
            bi += 1;
            decode_block(c, bi - 1, params, fn_results, imports, types, object, syms)
        },
    )?;
    Ok(Func {
        params: params.to_vec(),
        results: results.to_vec(),
        blocks,
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_block<'a>(
    c: &mut Cursor<'a>,
    bi: u32,
    func_params: &[ValType],
    fn_results: &dyn Fn(u32) -> Option<usize>,
    imports: &[Import],
    types: &[TypeEntry],
    object: bool,
    syms: SymTableRef<'a>,
) -> Result<Block, DecodeError> {
    let parent = c.block_back(bi)?;
    let params = if bi == 0 {
        func_params.to_vec()
    } else {
        decode_types(c)?
    };
    c.advance_vals(params.len())?;
    let ninsts = c.count()?;
    let insts = c.list(
        ninsts,
        |s| &mut s.insts,
        |c| decode_inst(c, fn_results, imports, types, object, syms),
    )?;
    let term = decode_term(c)?;
    Ok(Block {
        parent,
        params,
        insts,
        term,
    })
}

fn decode_inst<'a>(
    c: &mut Cursor<'a>,
    fn_results: &dyn Fn(u32) -> Option<usize>,
    imports: &[Import],
    types: &[TypeEntry],
    object: bool,
    syms: SymTableRef<'a>,
) -> Result<Inst, DecodeError> {
    let mut vals = core::mem::take(&mut c.spare.idxs);
    vals.clear();
    let si = decode_inst_stream(c, object, syms, &mut vals);
    let res = match si {
        Ok(si) => {
            let nres = si.result_count(fn_results, imports, types);
            let inst = si.into_inst(&vals);
            c.advance_vals(nres)?;
            Ok(inst)
        }
        Err(e) => Err(e),
    };
    c.spare.idxs = vals;
    res
}

fn decode_inst_stream<'a>(
    c: &mut Cursor<'a>,
    object: bool,
    syms: SymTableRef<'a>,
    vals: &mut Vec<ValIdx>,
) -> Result<StreamInst<'a>, DecodeError> {
    let b = c.byte()?;
    if b == op::SIMD {
        return decode_simd(c);
    }
    match b {
        op::CALL => {
            return Ok(StreamInst::Call {
                func: c.idx()?,
                args: decode_vals_into(c, vals)?,
            });
        }
        op::CALL_INDIRECT => {
            return Ok(StreamInst::CallIndirect {
                ty: c.idx()?,
                idx: c.val()?,
                args: decode_vals_into(c, vals)?,
            });
        }
        op::CAP_CALL => {
            return Ok(StreamInst::CapCall {
                type_id: c.idx()?,
                op: c.idx()?,
                sig: c.idx()?,
                handle: c.val()?,
                args: decode_vals_into(c, vals)?,
            });
        }
        op::CALL_IMPORT => {
            return Ok(StreamInst::CallImport {
                import: c.idx()?,
                op: c.idx()?,
                args: decode_vals_into(c, vals)?,
            });
        }
        op::CALL_SYM => {
            return Ok(StreamInst::CallSym {
                import: c.idx()?,
                handle: c.val()?,
                args: decode_vals_into(c, vals)?,
            });
        }
        op::DATA_SYM if object => {
            let sym = SymId(c.idx()?);
            let name = syms.get(sym).ok_or(DecodeError::BadSymId(sym.0))?;
            let addend = c.sleb()?;
            return Ok(StreamInst::DataSym {
                sym,
                name,
                addend,
                tls: c.flag()?,
            });
        }
        op::REF_SYM if object => {
            let sym = SymId(c.idx()?);
            let name = syms.get(sym).ok_or(DecodeError::BadSymId(sym.0))?;
            return Ok(StreamInst::RefSym { sym, name });
        }
        op::CALL_IMPORT_DYN => {
            return Ok(StreamInst::CallImportDyn {
                ty: c.idx()?,
                op: c.idx()?,
                handle: c.val()?,
                args: decode_vals_into(c, vals)?,
            });
        }
        _ => {}
    }
    Ok(StreamInst::Plain(match b {
        op::CONST_I32 => Inst::ConstI32(c.sleb_i32()?),
        op::CONST_I64 => Inst::ConstI64(c.sleb()?),

        op::I32_UN..=op::I32_UN_END => int_un(IntTy::I32, b - op::I32_UN, c)?,
        op::I64_UN..=op::I64_UN_END => int_un(IntTy::I64, b - op::I64_UN, c)?,

        op::I32_BIN_IMM..=op::I32_BIN_IMM_END => int_bin_imm(IntTy::I32, b - op::I32_BIN_IMM, c)?,
        op::I64_BIN_IMM..=op::I64_BIN_IMM_END => int_bin_imm(IntTy::I64, b - op::I64_BIN_IMM, c)?,
        op::I32_BIN => int_bin(IntTy::I32, c)?,
        op::I64_BIN => int_bin(IntTy::I64, c)?,

        op::I32_CMP_IMM..=op::I32_CMP_IMM_END => int_cmp_imm(IntTy::I32, b - op::I32_CMP_IMM, c)?,
        op::I64_CMP_IMM..=op::I64_CMP_IMM_END => int_cmp_imm(IntTy::I64, b - op::I64_CMP_IMM, c)?,
        op::I32_CMP => int_cmp(IntTy::I32, c)?,
        op::I64_CMP => int_cmp(IntTy::I64, c)?,

        op::EXTEND_I32_S => Inst::Convert {
            op: ConvOp::ExtendI32S,
            a: c.val()?,
        },
        op::EXTEND_I32_U => Inst::Convert {
            op: ConvOp::ExtendI32U,
            a: c.val()?,
        },
        op::WRAP_I64 => Inst::Convert {
            op: ConvOp::WrapI64,
            a: c.val()?,
        },

        op::SELECT => Inst::Select {
            cond: c.val()?,
            a: c.val()?,
            b: c.val()?,
        },
        op::REF_FUNC => Inst::RefFunc { func: c.idx()? },
        op::FMA => {
            let ty = match c.byte()? {
                0 => FloatTy::F32,
                1 => FloatTy::F64,
                other => return Err(DecodeError::BadOpcode(other)),
            };
            Inst::Fma {
                ty,
                a: c.val()?,
                b: c.val()?,
                c: c.val()?,
            }
        }
        op::FTOI_TRAP..=op::FTOI_TRAP_END => Inst::FToITrap {
            op: FToI::from_index(b - op::FTOI_TRAP).ok_or(DecodeError::BadOpcode(b))?,
            a: c.val()?,
        },
        op::DATA_SELF if object => Inst::DataSelf {
            offset: c.uleb()?,
            tls: c.flag()?,
        },
        op::DATA_TOP if object => Inst::DataTop,
        op::EXPORT_HANDLE => Inst::ExportHandle { export: c.idx()? },
        op::CAP_SELF_TYPE_ID => Inst::CapSelfTypeId { ty: c.idx()? },
        op::CAP_SELF_COVERS => Inst::CapSelfCovers {
            handle: c.val()?,
            ty: c.idx()?,
        },
        op::IMPORT_ATTACH => Inst::ImportAttach {
            import: c.idx()?,
            handle: c.val()?,
        },
        op::VCPU_TLS_GET => Inst::VcpuTlsGet,
        op::VCPU_TLS_SET => Inst::VcpuTlsSet { val: c.val()? },

        op::CONST_F32 => Inst::ConstF32(c.u32_le()?),
        op::CONST_F64 => Inst::ConstF64(c.u64_le()?),

        op::F32_BIN..=op::F32_BIN_END => fbin(FloatTy::F32, b - op::F32_BIN, c)?,
        op::F64_BIN..=op::F64_BIN_END => fbin(FloatTy::F64, b - op::F64_BIN, c)?,
        op::F32_UN..=op::F32_UN_END => fun(FloatTy::F32, b - op::F32_UN, c)?,
        op::F64_UN..=op::F64_UN_END => fun(FloatTy::F64, b - op::F64_UN, c)?,
        op::F32_CMP..=op::F32_CMP_END => fcmp(FloatTy::F32, b - op::F32_CMP, c)?,
        op::F64_CMP..=op::F64_CMP_END => fcmp(FloatTy::F64, b - op::F64_CMP, c)?,

        op::CAST..=op::CAST_END => Inst::Cast {
            op: CastOp::from_index(b - op::CAST).ok_or(DecodeError::BadOpcode(b))?,
            a: c.val()?,
        },
        op::FTOI..=op::FTOI_END => Inst::FToISat {
            op: FToI::from_index(b - op::FTOI).ok_or(DecodeError::BadOpcode(b))?,
            a: c.val()?,
        },
        op::ITOF..=op::ITOF_END => Inst::IToFConv {
            op: IToF::from_index(b - op::ITOF).ok_or(DecodeError::BadOpcode(b))?,
            a: c.val()?,
        },

        op::LOAD..=op::LOAD_END => Inst::Load {
            op: LoadOp::from_index(b - op::LOAD).ok_or(DecodeError::BadOpcode(b))?,
            addr: c.val()?,
            offset: c.uleb()?,
        },
        op::STORE..=op::STORE_END => Inst::Store {
            op: StoreOp::from_index(b - op::STORE).ok_or(DecodeError::BadOpcode(b))?,
            addr: c.val()?,
            value: c.val()?,
            offset: c.uleb()?,
        },
        op::MEM_COPY => Inst::MemCopy {
            dst: c.val()?,
            src: c.val()?,
            len: c.val()?,
        },
        op::MEM_FILL => Inst::MemFill {
            dst: c.val()?,
            val: c.val()?,
            len: c.val()?,
        },

        op::ATOMIC_LOAD => Inst::AtomicLoad {
            ty: int_ty_from(c.byte()?, b)?,
            order: ord_from(c.byte()?, b)?,
            addr: c.val()?,
            offset: c.uleb()?,
        },
        op::ATOMIC_STORE => Inst::AtomicStore {
            ty: int_ty_from(c.byte()?, b)?,
            order: ord_from(c.byte()?, b)?,
            addr: c.val()?,
            value: c.val()?,
            offset: c.uleb()?,
        },
        op::ATOMIC_RMW => Inst::AtomicRmw {
            ty: int_ty_from(c.byte()?, b)?,
            op: AtomicRmwOp::from_index(c.byte()?).ok_or(DecodeError::BadOpcode(b))?,
            order: ord_from(c.byte()?, b)?,
            addr: c.val()?,
            value: c.val()?,
            offset: c.uleb()?,
        },
        op::ATOMIC_CMPXCHG => Inst::AtomicCmpxchg {
            ty: int_ty_from(c.byte()?, b)?,
            order: ord_from(c.byte()?, b)?,
            addr: c.val()?,
            expected: c.val()?,
            replacement: c.val()?,
            offset: c.uleb()?,
        },

        op::CONT_NEW => Inst::ContNew {
            func: c.val()?,
            arg0: c.val()?,
        },
        op::CONT_RESUME => Inst::ContResume {
            k: c.val()?,
            arg: c.val()?,
            block: c.byte()? != 0,
        },
        op::SUSPEND => Inst::Suspend { value: c.val()? },
        op::SETJMP => Inst::SetJmp { buf: c.val()? },
        op::THREAD_SPAWN => Inst::ThreadSpawn {
            func: c.idx()?,
            arg0: c.val()?,
            arg1: c.val()?,
        },
        op::THREAD_JOIN => Inst::ThreadJoin { handle: c.val()? },
        op::ATOMIC_WAIT => Inst::MemoryWait {
            ty: int_ty_from(c.byte()?, b)?,
            addr: c.val()?,
            expected: c.val()?,
            timeout: c.val()?,
        },
        op::ATOMIC_NOTIFY => Inst::MemoryNotify {
            addr: c.val()?,
            count: c.val()?,
        },
        op::ATOMIC_FENCE => Inst::AtomicFence {
            order: ord_from(c.byte()?, b)?,
        },

        other => return Err(DecodeError::BadOpcode(other)),
    }))
}

fn fbin(ty: FloatTy, index: u8, c: &mut Cursor) -> Result<Inst, DecodeError> {
    let op = FBinOp::from_index(index).ok_or(DecodeError::BadOpcode(index))?;
    Ok(Inst::FBin {
        ty,
        op,
        a: c.val()?,
        b: c.val()?,
    })
}

fn fun(ty: FloatTy, index: u8, c: &mut Cursor) -> Result<Inst, DecodeError> {
    let op = FUnOp::from_index(index).ok_or(DecodeError::BadOpcode(index))?;
    Ok(Inst::FUn {
        ty,
        op,
        a: c.val()?,
    })
}

fn fcmp(ty: FloatTy, index: u8, c: &mut Cursor) -> Result<Inst, DecodeError> {
    let op = FCmpOp::from_index(index).ok_or(DecodeError::BadOpcode(index))?;
    Ok(Inst::FCmp {
        ty,
        op,
        a: c.val()?,
        b: c.val()?,
    })
}

fn int_bin(ty: IntTy, c: &mut Cursor) -> Result<Inst, DecodeError> {
    let index = c.byte()?;
    let op = BinOp::from_index(index).ok_or(DecodeError::BadOpcode(index))?;
    Ok(Inst::IntBin {
        ty,
        op,
        a: c.val()?,
        b: c.val()?,
    })
}

fn int_cmp(ty: IntTy, c: &mut Cursor) -> Result<Inst, DecodeError> {
    let index = c.byte()?;
    let op = CmpOp::from_index(index).ok_or(DecodeError::BadOpcode(index))?;
    Ok(Inst::IntCmp {
        ty,
        op,
        a: c.val()?,
        b: c.val()?,
    })
}

/// An immediate operand of type `ty`: an `i32` one must fit `i32`, and is held sign-extended.
fn imm(ty: IntTy, c: &mut Cursor) -> Result<i64, DecodeError> {
    match ty {
        IntTy::I32 => Ok(c.sleb_i32()? as i64),
        IntTy::I64 => c.sleb(),
    }
}

fn int_bin_imm(ty: IntTy, index: u8, c: &mut Cursor) -> Result<Inst, DecodeError> {
    let op = BinOp::from_index(index).ok_or(DecodeError::BadOpcode(index))?;
    let a = c.val()?;
    Ok(Inst::IntBinImm {
        ty,
        op,
        a,
        imm: imm(ty, c)?,
    })
}

fn int_cmp_imm(ty: IntTy, index: u8, c: &mut Cursor) -> Result<Inst, DecodeError> {
    let op = CmpOp::from_index(index).ok_or(DecodeError::BadOpcode(index))?;
    let a = c.val()?;
    Ok(Inst::IntCmpImm {
        ty,
        op,
        a,
        imm: imm(ty, c)?,
    })
}

fn int_un(ty: IntTy, index: u8, c: &mut Cursor) -> Result<Inst, DecodeError> {
    let op = IntUnOp::from_index(index).ok_or(DecodeError::BadOpcode(index))?;
    Ok(Inst::IntUn {
        ty,
        op,
        a: c.val()?,
    })
}

fn decode_term(c: &mut Cursor) -> Result<Terminator, DecodeError> {
    let mut vals = core::mem::take(&mut c.spare.idxs);
    let mut runs = core::mem::take(&mut c.spare.stream_br_runs);
    vals.clear();
    runs.clear();
    let res =
        decode_term_stream(c, &mut vals, &mut runs).map(|st| st.into_terminator(&vals, &runs));
    c.spare.idxs = vals;
    c.spare.stream_br_runs = runs;
    res
}

fn decode_term_stream(
    c: &mut Cursor,
    vals: &mut Vec<ValIdx>,
    runs: &mut Vec<StreamBrTableRun>,
) -> Result<StreamTerm, DecodeError> {
    let b = c.byte()?;
    Ok(match b {
        op::BR => {
            let (target, args) = decode_edge_into(c, vals)?;
            StreamTerm::Br { target, args }
        }
        op::BR_IF => {
            let cond = c.val()?;
            let (then_blk, then_args) = decode_edge_into(c, vals)?;
            let (else_blk, else_args) = decode_edge_into(c, vals)?;
            StreamTerm::BrIf {
                cond,
                then_blk,
                then_args,
                else_blk,
                else_args,
            }
        }
        op::BR_TABLE => {
            let idx = c.val()?;
            let default = decode_edge_into(c, vals)?;
            let table_len_u64 = c.uleb()?;
            if table_len_u64 > MAX_BR_TABLE_LEN as u64 {
                return Err(DecodeError::CountTooLarge);
            }
            let table_len = table_len_u64 as u32;
            let nruns = c.count()?;
            let mut total: u64 = 0;
            for _ in 0..nruns {
                let run_len = c.idx()?;
                if run_len == 0 || run_len > MAX_BR_TABLE_RUN {
                    return Err(DecodeError::BadBrTable);
                }
                let edge = match c.byte()? {
                    0 => Some(decode_edge_into(c, vals)?),
                    1 => None,
                    _ => return Err(DecodeError::BadBrTable),
                };
                total = total
                    .checked_add(run_len as u64)
                    .ok_or(DecodeError::BadBrTable)?;
                if total > table_len_u64 {
                    return Err(DecodeError::BadBrTable);
                }
                runs.push(StreamBrTableRun { run_len, edge });
            }
            if total != table_len_u64 {
                return Err(DecodeError::BadBrTable);
            }
            let runs_len = u32::try_from(runs.len()).map_err(|_| DecodeError::CountTooLarge)?;
            StreamTerm::BrTable {
                idx,
                table_len,
                runs_len,
                default,
            }
        }
        op::RETURN => StreamTerm::Return(decode_vals_into(c, vals)?),
        op::RETURN_CALL => StreamTerm::ReturnCall {
            func: c.idx()?,
            args: decode_vals_into(c, vals)?,
        },
        op::RETURN_CALL_INDIRECT => StreamTerm::ReturnCallIndirect {
            ty: c.idx()?,
            idx: c.val()?,
            args: decode_vals_into(c, vals)?,
        },
        op::TERM_LONGJMP => StreamTerm::LongJmp {
            buf: c.val()?,
            val: c.val()?,
        },
        op::UNREACHABLE => StreamTerm::Unreachable,
        other => return Err(DecodeError::BadOpcode(other)),
    })
}

fn decode_edge_into(c: &mut Cursor, vals: &mut Vec<ValIdx>) -> Result<StreamEdge, DecodeError> {
    let target = c.idx()?;
    let args = decode_vals_into(c, vals)?;
    Ok((target, args))
}

fn decode_vals_into(c: &mut Cursor, out: &mut Vec<ValIdx>) -> Result<ValSpan, DecodeError> {
    let n = c.count()?;
    let start = out.len();
    for _ in 0..n {
        out.push(c.val()?);
    }
    Ok(ValSpan {
        start: u32::try_from(start).map_err(|_| DecodeError::CountTooLarge)?,
        len: u32::try_from(out.len() - start).map_err(|_| DecodeError::CountTooLarge)?,
    })
}

fn decode_types(c: &mut Cursor) -> Result<Vec<ValType>, DecodeError> {
    let n = c.count()?;
    c.list(n, |s| &mut s.types, decode_type)
}

fn decode_type(c: &mut Cursor) -> Result<ValType, DecodeError> {
    Ok(match c.byte()? {
        op::T_I32 => ValType::I32,
        op::T_I64 => ValType::I64,
        op::T_F32 => ValType::F32,
        op::T_F64 => ValType::F64,
        op::T_V128 => ValType::V128,
        op::T_REF => ValType::Ref,
        op::T_CAP => ValType::Cap,
        other => return Err(DecodeError::BadType(other)),
    })
}

/// A bounds-checked forward cursor. All reads return `Err` past the end.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    /// Running flat SSA value count in the current function body (v22 `#3496`).
    cur_val: u32,
    /// The buffers [`Cursor::list`] decodes into, kept from one list to the next.
    spare: Spare,
}

/// One buffer for each kind of list the decoder builds per function, block, edge or call.
#[derive(Default)]
struct Spare {
    blocks: Vec<Block>,
    insts: Vec<Inst>,
    stream_br_runs: Vec<StreamBrTableRun>,
    types: Vec<ValType>,
    idxs: Vec<ValIdx>,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Cursor {
            bytes,
            pos: 0,
            cur_val: 0,
            spare: Spare::default(),
        }
    }

    /// Decode a list of `n` elements with `each`, into the buffer `spare` picks, then move them
    /// out into a `Vec` of exactly their number: one allocation per list. The decoder never sizes
    /// a list by the count the input claims, which is attacker-influenced (audit #7): a buffer
    /// holds only elements that decoded, and grows to the longest list once.
    fn list<T>(
        &mut self,
        n: usize,
        spare: fn(&mut Spare) -> &mut Vec<T>,
        mut each: impl FnMut(&mut Self) -> Result<T, DecodeError>,
    ) -> Result<Vec<T>, DecodeError> {
        let mut buf = core::mem::take(spare(&mut self.spare));
        for _ in 0..n {
            buf.push(each(self)?);
        }
        let mut list = Vec::with_capacity(buf.len());
        list.append(&mut buf);
        *spare(&mut self.spare) = buf;
        Ok(list)
    }

    fn at_end(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    /// A 0/1 flag byte (a data segment's `readonly`, a link form's `tls`); anything else fails closed.
    fn flag(&mut self) -> Result<bool, DecodeError> {
        match self.byte()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(DecodeError::BadDataFlag(other)),
        }
    }

    fn byte(&mut self) -> Result<u8, DecodeError> {
        let b = *self.bytes.get(self.pos).ok_or(DecodeError::UnexpectedEof)?;
        self.pos += 1;
        Ok(b)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], DecodeError> {
        let end = self.pos.checked_add(n).ok_or(DecodeError::UnexpectedEof)?;
        let s = self
            .bytes
            .get(self.pos..end)
            .ok_or(DecodeError::UnexpectedEof)?;
        self.pos = end;
        Ok(s)
    }

    /// Read an unsigned LEB128 as `u64` (max 10 bytes; rejects overflow).
    fn uleb(&mut self) -> Result<u64, DecodeError> {
        let mut result: u64 = 0;
        let mut shift = 0u32;
        loop {
            let byte = self.byte()?;
            if shift >= 64 {
                return Err(DecodeError::LebOverflow);
            }
            let low = (byte & 0x7f) as u64;
            // Reject bits that would not fit in u64.
            if shift == 63 && low > 1 {
                return Err(DecodeError::LebOverflow);
            }
            result |= low << shift;
            if byte & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
        }
    }

    /// Read a signed LEB128 as `i64` (sign-extended; rejects overflow).
    fn sleb(&mut self) -> Result<i64, DecodeError> {
        let mut result: i64 = 0;
        let mut shift = 0u32;
        loop {
            let byte = self.byte()?;
            if shift >= 64 {
                return Err(DecodeError::LebOverflow);
            }
            // At shift 63 only the sign bit (bit 63) still fits, so the final group's value bits must
            // be a pure sign extension: `0x00` (non-negative) or `0x7f` (negative). Any other value
            // has bits that do not fit `i64` — reject it as overflow (mirrors `uleb`'s `low > 1` check),
            // rather than silently dropping the over-wide bits.
            if shift == 63 && byte & 0x7f != 0x00 && byte & 0x7f != 0x7f {
                return Err(DecodeError::LebOverflow);
            }
            result |= ((byte & 0x7f) as i64) << shift;
            shift += 7;
            if byte & 0x80 == 0 {
                // Sign-extend if the sign bit of the last group is set.
                if shift < 64 && (byte & 0x40) != 0 {
                    result |= -1i64 << shift;
                }
                return Ok(result);
            }
        }
    }

    fn sleb_i32(&mut self) -> Result<i32, DecodeError> {
        let v = self.sleb()?;
        i32::try_from(v).map_err(|_| DecodeError::IntTooLarge)
    }

    /// Read 4 raw little-endian bytes as `u32` (float-constant bits).
    fn u32_le(&mut self) -> Result<u32, DecodeError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Read 8 raw little-endian bytes as `u64` (float-constant bits).
    fn u64_le(&mut self) -> Result<u64, DecodeError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// Read a non-SSA index (`u32`).
    fn idx(&mut self) -> Result<u32, DecodeError> {
        let v = self.uleb()?;
        u32::try_from(v).map_err(|_| DecodeError::IntTooLarge)
    }

    /// Read a v22 delta-encoded SSA operand (`cur_val - 1 - delta`, `#3496`).
    #[inline]
    fn val(&mut self) -> Result<ValIdx, DecodeError> {
        let delta = self.idx()?;
        self.cur_val
            .checked_sub(1)
            .and_then(|top| top.checked_sub(delta))
            .ok_or(DecodeError::BadValDelta)
    }

    /// Advance `cur_val` by `n` newly defined SSA values (block params or instruction results).
    #[inline]
    fn advance_vals(&mut self, n: usize) -> Result<(), DecodeError> {
        let n = u32::try_from(n).map_err(|_| DecodeError::CountTooLarge)?;
        self.cur_val = self
            .cur_val
            .checked_add(n)
            .ok_or(DecodeError::IntTooLarge)?;
        Ok(())
    }

    /// Read a block reference written as a distance back from block `bi` (a parent or a capture's
    /// block).
    fn block_back(&mut self, bi: u32) -> Result<u32, DecodeError> {
        bi.checked_sub(self.idx()?).ok_or(DecodeError::BadBlockBack)
    }

    /// Read a collection count, rejecting counts that cannot fit in the remaining
    /// bytes (each item needs >= 1 byte). Prevents OOM/DoS from a forged length.
    fn count(&mut self) -> Result<usize, DecodeError> {
        let v = self.uleb()?;
        let n = usize::try_from(v).map_err(|_| DecodeError::CountTooLarge)?;
        if n > self.remaining() {
            return Err(DecodeError::CountTooLarge);
        }
        Ok(n)
    }

    /// Read a length-prefixed UTF-8 string (an import name). The length is `count`-bounded
    /// (cannot exceed the remaining bytes), then the bytes must be valid UTF-8.
    fn str(&mut self) -> Result<String, DecodeError> {
        let n = self.count()?;
        let bytes = self.take(n)?;
        core::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| DecodeError::BadUtf8)
    }
}

#[cfg(test)]
mod window_peek_tests {
    use super::*;

    fn with_window(memory: Option<Memory>) -> Module {
        Module {
            memory,
            ..Module::default()
        }
    }

    #[test]
    fn the_peek_reads_the_window_the_encoder_wrote() {
        for size_log2 in [0, 16, 25, 40] {
            let m = with_window(Some(Memory { size_log2 }));
            assert_eq!(module_window_log2(&encode_module(&m)), Some(size_log2));
        }
    }

    #[test]
    fn the_peek_answers_only_for_a_runnable_module_with_a_window() {
        let windowed = with_window(Some(Memory { size_log2: 20 }));
        assert_eq!(module_window_log2(&encode_module(&with_window(None))), None);
        assert_eq!(
            module_window_log2(&encode_unit(&windowed)),
            None,
            "an object"
        );
        let mut stale = encode_module(&windowed);
        stale[10] ^= 1; // the version
        assert_eq!(module_window_log2(&stale), None);
        assert_eq!(module_window_log2(b"#!/bin/sh\necho\n"), None);
        assert_eq!(module_window_log2(&encode_module(&windowed)[..17]), None);
    }
}

#[cfg(test)]
mod object_tests {
    use super::*;

    /// A representative link unit: data with placeholder pointer bytes, both `data.ptr` target
    /// kinds, a data export, and a function body carrying every link-form instruction.
    fn unit() -> Module {
        Module {
            memory: Some(Memory { size_log2: 16 }),
            data: vec![Data {
                offset: 0,
                readonly: false,
                bytes: vec![0u8; 24],
            }],
            data_ptrs: vec![
                DataPtr {
                    at: 0,
                    target: DataPtrTarget::SelfOff(16),
                    tls: false,
                },
                DataPtr {
                    at: 8,
                    target: DataPtrTarget::Sym {
                        name: "g_table".into(),
                        addend: -4,
                    },
                    tls: false,
                },
                // #1715: a pointer in a thread-local's initializer patches the template.
                DataPtr {
                    at: 8,
                    target: DataPtrTarget::SelfOff(0),
                    tls: true,
                },
            ],
            data_funcrefs: Vec::new(),
            data_funcref_slots: Vec::new(),
            tls: vec![Data {
                offset: 0,
                readonly: false,
                bytes: vec![7u8; 16],
            }],
            data_exports: vec![
                DataExport {
                    name: "g_mine".into(),
                    offset: 16,
                    tls: false,
                },
                DataExport {
                    name: "t_mine".into(),
                    offset: 4,
                    tls: true,
                },
            ],
            funcs: vec![Func {
                params: vec![],
                results: vec![ValType::I64],
                blocks: vec![Block {
                    parent: 0,
                    params: vec![],
                    insts: vec![
                        Inst::DataSelf {
                            offset: 8,
                            tls: false,
                        },
                        Inst::DataSym(Box::new(temen_ir::DataSym {
                            name: b"g_table".to_vec().into(),
                            addend: 12,
                            tls: false,
                        })),
                        Inst::DataTop,
                        Inst::DataSelf {
                            offset: 4,
                            tls: true,
                        },
                        Inst::DataSym(Box::new(temen_ir::DataSym {
                            name: b"t_other".to_vec().into(),
                            addend: 0,
                            tls: true,
                        })),
                        Inst::RefSym {
                            name: b"f_other".to_vec().into(),
                        },
                    ],
                    term: Terminator::Return(vec![2]),
                }],
            }],
            imports: vec![],
            exports: vec![Export {
                name: "f".into(),
                func: 0,
            }],
            impl_exports: vec![],
            types: vec![],
            debug_info: None,
        }
    }

    #[test]
    fn object_unit_roundtrips() {
        let m = unit();
        let bytes = encode_unit(&m);
        assert_eq!(decode_unit(&bytes).expect("decode_unit"), m);
    }

    /// #3319: retired shadow-arena memory flags (`1` and `2`) fail closed with `BadMemoryFlag`.
    #[test]
    fn retired_shadow_memory_flags_fail_closed() {
        let m = Module {
            memory: Some(Memory { size_log2: 20 }),
            ..Module::default()
        };
        let plain = encode_module(&m);
        for flag in [1u8, 2u8] {
            let mut forged = plain.clone();
            forged[18] = flag;
            assert_eq!(
                decode_module(&forged),
                Err(DecodeError::BadMemoryFlag(flag))
            );
        }
    }

    #[test]
    fn runnable_path_rejects_object_at_header() {
        let bytes = encode_unit(&unit());
        assert_eq!(decode_module(&bytes), Err(DecodeError::ObjectInput));
    }

    #[test]
    fn decode_unit_accepts_runnable_dialect() {
        // A resolved module (flag 0) decodes identically on both entry points.
        let m = Module {
            data_ptrs: Vec::new(),
            data_funcrefs: Vec::new(),
            data_funcref_slots: Vec::new(),
            tls: Vec::new(),
            types: vec![],
            funcs: vec![],
            memory: None,
            data: vec![],
            imports: vec![],
            exports: vec![],
            data_exports: vec![],
            impl_exports: vec![],
            debug_info: None,
        };
        let bytes = encode_module(&m);
        assert_eq!(decode_unit(&bytes).expect("decode_unit"), m);
        assert_eq!(decode_module(&bytes).expect("decode_module"), m);
    }

    #[test]
    fn reserved_flag_bits_fail_closed() {
        // Set a reserved bit in an otherwise-valid header: both entry points reject.
        let mut bytes = encode_module(&Module::default());
        assert_eq!(&bytes[12..16], &[0, 0, 0, 0], "flags word position");
        bytes[12] |= 0x02;
        assert_eq!(decode_module(&bytes), Err(DecodeError::BadFlags(0x02)));
        assert_eq!(decode_unit(&bytes), Err(DecodeError::BadFlags(0x02)));
    }

    #[test]
    fn link_opcodes_rejected_outside_object_dialect() {
        // Craft a flag-0 stream whose single instruction byte is a link-form opcode: the guard
        // must fall through to BadOpcode, exactly as under v8.
        let mut m = unit();
        m.data_ptrs.clear();
        m.data_exports.clear();
        let mut bytes = encode_unit(&m);
        // Flip the dialect to runnable, leaving the body bytes: the stream now desyncs at the
        // object-only sections/opcodes, so any Err is correct — but it must not decode.
        bytes[8..10].copy_from_slice(&wire::KIND_MODULE.to_le_bytes());
        assert!(
            decode_module(&bytes).is_err(),
            "link-form opcodes decoded outside the object dialect"
        );
    }

    #[test]
    #[should_panic(expected = "link-form")]
    fn encode_module_panics_on_link_forms() {
        let mut m = unit();
        m.data_ptrs.clear(); // reach the instruction assert, not the section asserts
        m.tls.clear();
        m.data_exports.clear();
        let _ = encode_module(&m);
    }
}

#[cfg(test)]
mod debug_tests {
    use super::*;

    fn sample_debug() -> DebugInfo {
        DebugInfo {
            files: vec!["a.c".into(), "b.c".into()],
            locs: vec![
                Loc {
                    func: 0,
                    block: 1,
                    inst: 2,
                    file: 0,
                    line: 7,
                    col: 3,
                },
                Loc {
                    func: 0,
                    block: 1,
                    inst: 5,
                    file: 1,
                    line: 9,
                    col: 0,
                },
            ],
            // Every TypeDef variant + encoding.
            types: vec![
                TypeDef::Base {
                    name: "int".into(),
                    encoding: Encoding::Signed,
                    size: 4,
                },
                TypeDef::Base {
                    name: "double".into(),
                    encoding: Encoding::Float,
                    size: 8,
                },
                TypeDef::Pointer {
                    name: "int *".into(),
                    pointee: 0,
                    size: 8,
                },
                TypeDef::Array {
                    name: "int[4]".into(),
                    elem: 0,
                    count: 4,
                },
                TypeDef::Aggregate {
                    name: "struct Point".into(),
                    size: 8,
                    fields: vec![
                        Field {
                            name: "x".into(),
                            offset: 0,
                            ty: 0,
                        },
                        Field {
                            name: "y".into(),
                            offset: 4,
                            ty: 0,
                        },
                    ],
                },
                TypeDef::Opaque {
                    name: "void".into(),
                    size: 0,
                },
            ],
            // Window (incl. a negative offset → sleb) / Ssa locations, Some/None type ids.
            vars: vec![
                VarInfo {
                    func: 0,
                    name: "p".into(),
                    ty: "struct Point".into(),
                    loc: VarLoc::Window { off: 24 },
                    type_id: Some(4),
                    scope: Some((4, 9)),
                },
                VarInfo {
                    func: 0,
                    name: "i".into(),
                    ty: "int".into(),
                    loc: VarLoc::Ssa { value: 3 },
                    type_id: None,
                    scope: None,
                },
                VarInfo {
                    func: 0,
                    name: "neg".into(),
                    ty: "int".into(),
                    loc: VarLoc::Window { off: -8 },
                    type_id: Some(0),
                    scope: None,
                },
                // A location list (S2): the holding SSA value varies by pc.
                VarInfo {
                    func: 0,
                    name: "k".into(),
                    ty: "int".into(),
                    loc: VarLoc::SsaList(vec![
                        SsaLoc {
                            block: 0,
                            inst: 0,
                            value: 1,
                        },
                        SsaLoc {
                            block: 1,
                            inst: 2,
                            value: 4,
                        },
                    ]),
                    type_id: Some(0),
                    scope: None,
                },
                // A runtime-base window var (wasm/DWARF fbreg case): base loclist + a negative off.
                VarInfo {
                    func: 0,
                    name: "w".into(),
                    ty: "int".into(),
                    loc: VarLoc::WindowVia {
                        base: vec![
                            SsaLoc {
                                block: 0,
                                inst: 0,
                                value: 4,
                            },
                            SsaLoc {
                                block: 2,
                                inst: 1,
                                value: 4,
                            },
                        ],
                        off: -8,
                    },
                    type_id: Some(0),
                    scope: None,
                },
                // A module-scoped global at a fixed absolute window address (the GLOBAL_SCOPE
                // sentinel func + Fixed loc).
                VarInfo {
                    func: temen_ir::GLOBAL_SCOPE,
                    name: "counter".into(),
                    ty: "int".into(),
                    loc: VarLoc::Fixed { addr: 64 },
                    type_id: Some(0),
                    scope: None,
                },
                // A thread-local (#1715): an offset in the per-thread block.
                VarInfo {
                    func: temen_ir::GLOBAL_SCOPE,
                    name: "my_val".into(),
                    ty: "int".into(),
                    loc: VarLoc::Tls { off: 8 },
                    type_id: Some(0),
                    scope: None,
                },
            ],
            // An opaque per-producer rich blob (incl. non-UTF-8 / NUL bytes — verbatim DWARF).
            blobs: vec![ProducerBlob {
                producer: ".debug_info".into(),
                bytes: vec![0x00, 0x01, 0xff, 0x7f, 0x80, b'd', b'w'],
            }],
            func_names: vec![
                FuncName {
                    func: 0,
                    name: "compute".into(),
                },
                FuncName {
                    func: 2,
                    name: "main".into(),
                },
            ],
            tls_root: Some(0x2_0000),
            lib_files: vec![1],
        }
    }

    fn module(debug_info: Option<DebugInfo>) -> Module {
        Module {
            data_ptrs: Vec::new(),
            data_funcrefs: Vec::new(),
            data_funcref_slots: Vec::new(),
            tls: Vec::new(),
            types: vec![],
            funcs: vec![],
            memory: None,
            data: vec![],
            imports: vec![],
            exports: vec![],
            data_exports: vec![],
            impl_exports: vec![],
            debug_info,
        }
    }

    #[test]
    fn debug_info_round_trips_through_binary() {
        let m = module(Some(sample_debug()));
        let back = decode_module(&encode_module(&m)).expect("decode");
        assert_eq!(
            back, m,
            "every files/locs/types/vars detail survives binary round-trip"
        );
    }

    #[test]
    fn no_debug_info_is_back_compatible_and_append_only() {
        // A module without debug info decodes to `None`, and its encoding is a strict prefix of the
        // same module *with* debug info — i.e. the section is appended after byte-identical output,
        // so existing import/debug-free blobs (and snapshot digests) are unchanged.
        let m_none = module(None);
        let bytes_none = encode_module(&m_none);
        assert_eq!(decode_module(&bytes_none).expect("decode"), m_none);

        let bytes_dbg = encode_module(&module(Some(sample_debug())));
        assert!(
            bytes_dbg.starts_with(&bytes_none),
            "debug section is appended after a byte-identical prefix"
        );
    }

    /// #2341 — the library files are a trailing section, present only when there are any: a module
    /// without them encodes byte for byte as before (so no artifact or digest moves), and that
    /// encoding — an artifact from before the section — decodes as having none.
    #[test]
    fn library_files_are_an_optional_trailing_section() {
        let without = DebugInfo {
            lib_files: Vec::new(),
            ..sample_debug()
        };
        let bytes_without = encode_module(&module(Some(without.clone())));
        let bytes_with = encode_module(&module(Some(sample_debug())));
        assert!(
            bytes_with.len() > bytes_without.len() && bytes_with.starts_with(&bytes_without),
            "the section follows a byte-identical prefix"
        );
        let back = decode_module(&bytes_without).expect("decode");
        assert_eq!(
            back.debug_info,
            Some(without),
            "no section ⇒ no library files"
        );
    }

    /// #1883 — the identity encoding is the runnable encoding of the module with its imports, debug
    /// info and link-only metadata stripped: byte for byte what the module-identity digest hashed
    /// when it encoded a stripped copy. Snapshot artifacts carry that digest, so it must not move.
    #[test]
    fn identity_is_the_stripped_module_encoding() {
        let mut m = module(Some(sample_debug()));
        m.memory = Some(Memory { size_log2: 16 });
        m.data = vec![Data {
            offset: 8,
            readonly: true,
            bytes: vec![1, 2, 3, 4],
        }];
        m.data_funcref_slots = vec![8];
        m.types = vec![temen_ir::TypeEntry::Func(temen_ir::FuncType {
            params: vec![],
            results: vec![],
        })];
        m.imports = vec![Import {
            name: "stderr".into(),
            shape: temen_ir::ImportShape::Func(0),
            mode: temen_ir::ImportMode::Required,
        }];
        m.funcs.push(Func {
            params: vec![],
            results: vec![],
            blocks: vec![Block {
                parent: 0,
                params: vec![],
                insts: vec![],
                term: Terminator::Return(vec![]),
            }],
        });
        m.exports = vec![Export {
            name: "_start".into(),
            func: 0,
        }];
        // What only a link unit carries: an identity ignores it, as the stripped copy dropped it.
        m.data_exports = vec![DataExport {
            name: "g".into(),
            offset: 8,
            tls: false,
        }];
        m.tls = vec![Data {
            offset: 0,
            readonly: false,
            bytes: vec![7; 4],
        }];
        m.data_ptrs = vec![DataPtr {
            at: 8,
            target: DataPtrTarget::SelfOff(0),
            tls: false,
        }];
        let stripped = Module {
            data_ptrs: Vec::new(),
            data_funcrefs: Vec::new(),
            tls: Vec::new(),
            imports: Vec::new(),
            data_exports: Vec::new(),
            debug_info: None,
            ..m.clone()
        };
        assert_eq!(encode_module_identity(&m), encode_module(&stripped));
    }

    #[test]
    fn exports_round_trip_through_binary() {
        let mut m = module(None);
        m.funcs.push(Func {
            params: vec![],
            results: vec![],
            blocks: vec![Block {
                parent: 0,
                params: vec![],
                insts: vec![],
                term: Terminator::Return(vec![]),
            }],
        });
        m.exports = vec![
            Export {
                name: "main".to_string(),
                func: 0,
            },
            Export {
                name: "aux".to_string(),
                func: 0,
            },
        ];
        let decoded = decode_module(&encode_module(&m)).expect("decode");
        assert_eq!(decoded.exports, m.exports, "export section round-trips");
        assert_eq!(decoded, m);
    }

    #[test]
    fn impl_exports_round_trip_through_binary() {
        // Interface offers (IMPORTS.md §3.2, v5): name + per-op funcidx list — the op signatures
        // are the named functions' declared types, so only indices ride the wire.
        let mut m = module(None);
        for _ in 0..3 {
            m.funcs.push(Func {
                params: vec![],
                results: vec![],
                blocks: vec![Block {
                    parent: 0,
                    params: vec![],
                    insts: vec![],
                    term: Terminator::Return(vec![]),
                }],
            });
        }
        let iop = |n: &str| temen_ir::IfaceOp {
            name: n.to_string(),
            ty: 0,
        };
        m.types = vec![
            temen_ir::TypeEntry::Func(temen_ir::FuncType {
                params: vec![],
                results: vec![],
            }),
            temen_ir::TypeEntry::Interface(vec![iop("put"), iop("flush")]),
            temen_ir::TypeEntry::Interface(vec![iop("drop")]),
        ];
        m.impl_exports = vec![
            temen_ir::ImplExport {
                name: "logger".to_string(),
                interface: 1,
                ops: vec![1, 2],
                threaded: true, // v10: the declared policy round-trips
            },
            temen_ir::ImplExport {
                name: "sink".to_string(),
                interface: 2,
                ops: vec![0],
                threaded: false,
            },
        ];
        let decoded = decode_module(&encode_module(&m)).expect("decode");
        assert_eq!(
            decoded.impl_exports, m.impl_exports,
            "impl-export section round-trips"
        );
        assert_eq!(decoded, m);
    }

    /// CALLS.md 7.4 — the v9 compatibility window is **retired**: now that every committed `.temen`
    /// asset has regenerated onto v10 (wire rev #900), a v9 blob (no impl-export policy byte) must
    /// fail closed like any other non-current version. The v9 bytes are derived from the v10
    /// encoder itself (encode `threaded: false`/`true` twins; the single differing byte IS the
    /// policy byte; strip it and stamp v9), so the pin tracks the real layout, not a hand copy.
    #[test]
    fn a_v9_blob_is_rejected_now_that_the_window_is_retired() {
        let mut m = module(None);
        m.funcs.push(Func {
            params: vec![],
            results: vec![],
            blocks: vec![Block {
                parent: 0,
                params: vec![],
                insts: vec![],
                term: Terminator::Return(vec![]),
            }],
        });
        m.types = vec![
            temen_ir::TypeEntry::Func(temen_ir::FuncType {
                params: vec![],
                results: vec![],
            }),
            temen_ir::TypeEntry::Interface(vec![temen_ir::IfaceOp {
                name: "f".to_string(),
                ty: 0,
            }]),
        ];
        m.impl_exports = vec![temen_ir::ImplExport {
            name: "off".to_string(),
            interface: 1,
            ops: vec![1],
            threaded: false,
        }];
        let b_single = encode_module(&m);
        m.impl_exports[0].threaded = true;
        let b_threaded = encode_module(&m);
        assert_eq!(b_single.len(), b_threaded.len());
        let diffs: Vec<usize> = (0..b_single.len())
            .filter(|&i| b_single[i] != b_threaded[i])
            .collect();
        assert_eq!(diffs.len(), 1, "the policy byte is the only difference");
        let mut v9 = b_single.clone();
        v9.remove(diffs[0]);
        v9[10..12].copy_from_slice(&9u16.to_le_bytes());
        // The window is closed: v9 now fails closed, exactly like every other non-current version.
        assert!(matches!(
            decode_module(&v9),
            Err(DecodeError::BadVersion(9))
        ));
        // …and the same bytes stamped v8 were already rejected — nothing below VERSION decodes.
        let mut v8 = v9.clone();
        v8[10..12].copy_from_slice(&8u16.to_le_bytes());
        assert!(matches!(
            decode_module(&v8),
            Err(DecodeError::BadVersion(8))
        ));
    }

    #[test]
    fn rejects_a_truncated_debug_section() {
        // A truncated section must fail to decode, never panic (untrusted-input discipline): a
        // declared count/length runs past the bytes (a blob's length, a var/type count, …). Cut
        // without the optional library-files section: cutting exactly that section off leaves the
        // older, valid form (`library_files_are_an_optional_trailing_section`).
        let without = DebugInfo {
            lib_files: Vec::new(),
            ..sample_debug()
        };
        let bytes = encode_module(&module(Some(without)));
        for cut in 1..=8 {
            let truncated = &bytes[..bytes.len() - cut];
            assert!(
                decode_module(truncated).is_err(),
                "truncating {cut} byte(s) must error, not panic"
            );
        }
        // A cut inside the library-files section: its count runs past the bytes.
        let bytes = encode_module(&module(Some(sample_debug())));
        assert!(
            decode_module(&bytes[..bytes.len() - 1]).is_err(),
            "a truncated library-files section must error"
        );
    }
}

#[cfg(test)]
#[cfg(test)]
mod leb_tests {
    use super::*;

    /// `sleb` must round-trip every boundary value the encoder emits, including the 10-byte extremes.
    #[test]
    fn sleb_roundtrips_boundaries() {
        for v in [
            0i64,
            1,
            -1,
            63,
            -64,
            i32::MIN as i64,
            i32::MAX as i64,
            i64::MIN,
            i64::MAX,
        ] {
            let mut out = Vec::new();
            write_sleb(&mut out, v);
            let mut c = Cursor::new(&out);
            assert_eq!(c.sleb().unwrap(), v, "sleb round-trip for {v}");
        }
    }

    /// An over-wide final group (value bits beyond bit 63 that are not a pure sign extension) must be
    /// rejected as `LebOverflow`, not silently truncated — the L3 fidelity fix mirroring `uleb`.
    #[test]
    fn sleb_rejects_overwide_final_group() {
        // Nine 0x80 continuation bytes carry shift to 63; the 10th byte is the final group.
        let nine = [0x80u8; 9];
        // 0x00 / 0x7f are the only valid final groups (sign extension) — accepted.
        for last in [0x00u8, 0x7f] {
            let mut bytes = nine.to_vec();
            bytes.push(last);
            assert!(
                Cursor::new(&bytes).sleb().is_ok(),
                "valid final group {last:#x}"
            );
        }
        // Anything else has bits that don't fit i64 — rejected.
        for last in [0x01u8, 0x40, 0x3f, 0x7e] {
            let mut bytes = nine.to_vec();
            bytes.push(last);
            assert_eq!(
                Cursor::new(&bytes).sleb(),
                Err(DecodeError::LebOverflow),
                "over-wide final group {last:#x} must be rejected"
            );
        }
        // A continuation bit past the 10th byte is still overflow.
        let mut bytes = [0x80u8; 10].to_vec();
        bytes.push(0x00);
        assert_eq!(Cursor::new(&bytes).sleb(), Err(DecodeError::LebOverflow));
    }
}

#[cfg(test)]
mod symbol_table_tests {
    //! The `compile_linked` symbol table is an untrusted-input surface (guest-controlled bytes the
    //! host decodes). Like the IR decoder it must be fail-closed: never panic, over-read or hang on
    //! arbitrary bytes — only `Some(table)` or `None`. These pin the round-trip with the encoder and
    //! sweep adversarial bytes through the decoder.
    use super::*;
    use temen_ir::{Resolved, ResolvedCap, SymbolTable};

    #[test]
    fn encode_decode_round_trips() {
        let mut table = SymbolTable::default();
        table.funcs.insert("sq".into(), Resolved::Slot(0));
        table
            .funcs
            .insert("a_longer_name".into(), Resolved::Slot(1234));
        let io = ResolvedCap { type_id: 3, op: 7 };
        table.funcs.insert("io".into(), Resolved::Cap(io));
        table.funcs.insert("".into(), Resolved::Slot(u32::MAX)); // empty name + boundary slot
        table.data.insert("counter".into(), 0x1_0000);
        table.data.insert("far".into(), u64::MAX);
        table.place = Some(0x2_0000);
        let bytes = encode_symbol_table(&table);
        assert_eq!(decode_symbol_table(&bytes), Some(table));
    }

    #[test]
    fn empty_buffer_and_explicit_zero_count_are_both_the_empty_table() {
        // `&[]` (the closed `compile` op) and `[0]` (encode of no rows) both mean "no symbols".
        let empty = Some(SymbolTable::default());
        assert_eq!(decode_symbol_table(&[]), empty);
        assert_eq!(decode_symbol_table(&[0]), empty);
        let encoded = encode_symbol_table(&SymbolTable::default());
        assert_eq!(decode_symbol_table(&encoded), empty);
    }

    #[test]
    fn a_name_given_twice_keeps_its_last_row() {
        let table = decode_symbol_table(&[2, 1, b'F', 0, 1, 1, b'F', 0, 2]).expect("decodes");
        assert_eq!(table.funcs.get("F"), Some(&Resolved::Slot(2)));
    }

    #[test]
    fn malformations_fail_closed_without_panicking() {
        // Each of these is structurally broken in a different way; all must be `None`, never a panic.
        let cases: &[&[u8]] = &[
            &[1],                                           // count 1, but no row bytes
            &[1, 1],                                        // count 1, namelen 1, but no name byte
            &[1, 1, b'F'],                                  // name present, but no kind byte
            &[1, 1, b'F', 9],                               // unknown kind 9
            &[1, 1, b'F', 0],                               // Slot kind, but no slot value
            &[1, 1, b'D', 2],                               // Data kind, but no address
            &[1, 1, 0xff, 0, 0],                            // a non-UTF-8 name byte
            &[1, 0x80],                                     // a truncated LEB128 namelen
            &[0xff, 0xff, 0xff, 0xff], // a huge count (must fail fast as bytes exhaust, not hang)
            &[0, 0],                   // count 0 but a trailing byte (length mismatch)
            &[1, 1, b'F', 0, 0, 0],    // a valid row plus trailing bytes
            &[1, 1, b'F', 0, 0x80, 0x80, 0x80, 0x80, 0x10], // a slot past u32
            &[1, 1, b'P', 3, 0],       // a named placement
            &[2, 0, 3, 0, 0, 3, 0],    // a second placement
        ];
        for &c in cases {
            assert_eq!(
                decode_symbol_table(c),
                None,
                "malformed {c:?} must fail closed"
            );
        }
    }

    #[test]
    fn never_panics_on_arbitrary_bytes() {
        // A deterministic adversarial sweep: every byte string up to length 3, plus a pseudo-random
        // tail of longer inputs. The decoder must always *return* (Some or None), never panic/hang.
        for len in 0..=3usize {
            let mut buf = vec![0u8; len];
            loop {
                let _ = decode_symbol_table(&buf);
                // Odometer over [0,256)^len; stop after the most-significant digit wraps.
                let mut i = 0;
                while i < len {
                    if buf[i] == 255 {
                        buf[i] = 0;
                        i += 1;
                    } else {
                        buf[i] += 1;
                        break;
                    }
                }
                if i == len {
                    break; // wrapped around (or len == 0): done.
                }
            }
        }
        // Longer pseudo-random inputs (xorshift) for breadth past the exhaustive region.
        let mut state = 0x9e3779b97f4a7c15u64;
        for _ in 0..100_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let n = (state % 96) as usize;
            let mut buf = Vec::with_capacity(n);
            let mut s = state;
            for _ in 0..n {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                buf.push((s >> 33) as u8);
            }
            let _ = decode_symbol_table(&buf);
        }
    }
}

#[cfg(test)]
mod unit_info_tests {
    use super::*;

    /// Read a [`unit_info`] reply back: the room, then each data export's name and offset.
    fn read(reply: &[u8]) -> (u64, Vec<(String, u64)>) {
        let mut c = Cursor::new(reply);
        let span = c.uleb().unwrap();
        let exports = (0..c.count().unwrap())
            .map(|_| {
                let len = c.count().unwrap();
                let name = String::from_utf8(c.take(len).unwrap().to_vec()).unwrap();
                (name, c.uleb().unwrap())
            })
            .collect();
        assert!(c.at_end(), "no trailing bytes");
        (span, exports)
    }

    fn data(offset: u64, bytes: Vec<u8>) -> Data {
        Data {
            offset,
            readonly: false,
            bytes,
        }
    }

    fn export(name: &str, offset: u64, tls: bool) -> DataExport {
        DataExport {
            name: name.into(),
            offset,
            tls,
        }
    }

    #[test]
    fn a_link_unit_reports_its_room_and_its_plain_data_exports() {
        // An initialized word at 0 and a zero-initialized 8 bytes ending the data at 24; the
        // thread-local export has no place in the window, so it is not reported.
        let m = Module {
            data: vec![data(0, vec![1, 2, 3, 4]), data(16, vec![0; 8])],
            data_exports: vec![
                export("x", 0, false),
                export("buf", 16, false),
                export("t", 0, true),
            ],
            ..Module::default()
        };
        let want = (24, vec![("x".to_owned(), 0), ("buf".to_owned(), 16)]);
        assert_eq!(read(&unit_info(&encode_unit(&m)).unwrap()), want);
    }

    #[test]
    fn a_runnable_module_has_no_room_to_place() {
        let m = Module {
            data: vec![data(64, vec![9; 4])],
            ..Module::default()
        };
        assert_eq!(read(&unit_info(&encode_module(&m)).unwrap()), (0, vec![]));
        assert!(unit_info(b"not a unit").is_err());
    }
}

#[cfg(test)]
mod list_tests {
    use super::*;

    fn exact<T>(v: &Vec<T>) -> bool {
        v.capacity() == v.len()
    }

    /// A function whose lists differ in length from one block to the next, so each reused buffer
    /// ([`Cursor::list`]) holds a longer list before a shorter one, and an empty one after both.
    fn func() -> Func {
        Func {
            params: vec![ValType::I64, ValType::I32],
            results: vec![ValType::I64],
            blocks: vec![
                Block {
                    parent: 0,
                    params: vec![ValType::I64, ValType::I32],
                    insts: vec![
                        Inst::ConstI64(7), // v2
                        Inst::ConstI64(9), // v3
                        Inst::Call {
                            func: 1,
                            args: vec![0, 2, 3].into(),
                        }, // v4
                    ],
                    term: Terminator::BrIf {
                        cond: 1,
                        then_blk: 1,
                        then_args: vec![2],
                        else_blk: 2,
                        else_args: vec![],
                    },
                },
                Block {
                    parent: 0,
                    params: vec![ValType::I64],     // v5
                    insts: vec![Inst::ConstI64(1)], // v6
                    term: Terminator::BrTable {
                        idx: 1,
                        targets: vec![(2, vec![]), (2, vec![])],
                        default: (2, vec![]),
                    },
                },
                Block {
                    parent: 0,
                    params: vec![],
                    insts: vec![],
                    term: Terminator::Return(vec![4]),
                },
            ],
        }
    }

    #[test]
    fn every_decoded_list_is_exactly_its_length() {
        let m = Module {
            memory: None,
            data: vec![],
            data_ptrs: vec![],
            data_funcrefs: vec![],
            data_funcref_slots: vec![],
            tls: vec![],
            data_exports: vec![],
            funcs: vec![func(), func()],
            imports: vec![],
            exports: vec![],
            impl_exports: vec![],
            types: vec![],
            debug_info: None,
        };
        let back = decode_module(&encode_module(&m)).expect("decode");
        assert_eq!(back, m);
        assert!(exact(&back.funcs));
        for f in &back.funcs {
            assert!(exact(&f.params));
            assert!(exact(&f.results));
            assert!(exact(&f.blocks));
            for b in &f.blocks {
                assert!(exact(&b.params));
                // A call's args are a boxed slice (#2713), exact by construction.
                assert!(exact(&b.insts));
                let mut edges: Vec<&Vec<ValIdx>> = Vec::new();
                match &b.term {
                    Terminator::BrIf {
                        then_args,
                        else_args,
                        ..
                    } => edges.extend([then_args, else_args]),
                    Terminator::BrTable {
                        targets, default, ..
                    } => {
                        assert!(exact(targets));
                        edges.extend(targets.iter().map(|(_, a)| a));
                        edges.push(&default.1);
                    }
                    Terminator::Return(v) => edges.push(v),
                    _ => {}
                }
                for a in edges {
                    assert!(exact(a));
                }
            }
        }
    }
}

/// v17 (#2596): each function body is prefixed by its length and decoded from its own bytes.
#[cfg(test)]
mod body_length_tests {
    use super::*;
    use temen_ir::{Block, Terminator};

    /// `n` constants, then a return: a body that grows with `n`.
    fn consts(n: usize) -> Func {
        Func {
            params: vec![],
            results: vec![],
            blocks: vec![Block {
                parent: 0,
                params: vec![],
                insts: (0..n).map(|i| Inst::ConstI32(i as i32)).collect(),
                term: Terminator::Return(vec![]),
            }],
        }
    }

    fn body(f: &Func) -> Vec<u8> {
        let mut out = Vec::new();
        let syms = SymInterner::new();
        encode_func(&mut out, f, &[], &[], &[], false, &syms);
        out
    }

    fn module(funcs: Vec<Func>) -> Module {
        Module {
            funcs,
            ..Module::default()
        }
    }

    #[test]
    fn a_body_must_be_exactly_its_length() {
        let good = body(&consts(3));
        let mut long = good.clone();
        long.push(0);
        let short = &good[..good.len() - 1];
        let empty_spans = [(0u32, 0u32, 0u32)];
        let sig0 = [0u32];
        for threads in [1, 4] {
            let funcs = decode_funcs(
                &[&good],
                &[],
                &empty_spans,
                &sig0,
                &[],
                &[],
                false,
                SymTableRef::empty(),
                threads,
            )
            .expect("decodes");
            assert_eq!(funcs, vec![consts(3)]);
            assert_eq!(
                decode_funcs(
                    &[&long],
                    &[],
                    &empty_spans,
                    &sig0,
                    &[],
                    &[],
                    false,
                    SymTableRef::empty(),
                    threads,
                ),
                Err(DecodeError::TrailingBytes)
            );
            assert_eq!(
                decode_funcs(
                    &[short],
                    &[],
                    &empty_spans,
                    &sig0,
                    &[],
                    &[],
                    false,
                    SymTableRef::empty(),
                    threads,
                ),
                Err(DecodeError::UnexpectedEof)
            );
        }
    }

    /// Bodies 1 and 3 of 5 fail differently; every thread count reports body 1's error, as an
    /// in-order decode does.
    #[test]
    fn the_lowest_failing_body_is_the_error() {
        let good = body(&consts(2));
        let mut long = good.clone();
        long.push(0);
        let short = &good[..good.len() - 1];
        let bodies: [&[u8]; 5] = [&good, &long, &good, short, &good];
        let empty_spans = [(0u32, 0u32, 0u32)];
        let sigs = [0u32; 5];
        for threads in [1, 2, 3, 4, 8] {
            assert_eq!(
                decode_funcs(
                    &bodies,
                    &[],
                    &empty_spans,
                    &sigs,
                    &[],
                    &[],
                    false,
                    SymTableRef::empty(),
                    threads,
                ),
                Err(DecodeError::TrailingBytes),
                "{threads} threads"
            );
        }
    }

    /// An emitter that writes a body before it knows its length pads the length's LEB128 to four
    /// bytes and patches it; the decoder takes the padded length as it takes any other.
    #[test]
    fn a_padded_body_length_decodes() {
        let m = module(vec![consts(1), consts(200), consts(0)]);
        let mut bytes = encode_module(&module(vec![]));
        assert_eq!(bytes.pop(), Some(0)); // nfuncs = 0
        assert_eq!(bytes.pop(), Some(0)); // nsigs = 0
        write_uleb(&mut bytes, 1);
        write_uleb(&mut bytes, 0);
        write_uleb(&mut bytes, 0);
        write_uleb(&mut bytes, m.funcs.len() as u64);
        for _ in &m.funcs {
            write_uleb(&mut bytes, 0);
        }
        for f in &m.funcs {
            let b = body(f);
            let n = b.len();
            bytes.extend([
                0x80 | (n & 0x7f) as u8,
                0x80 | ((n >> 7) & 0x7f) as u8,
                0x80 | ((n >> 14) & 0x7f) as u8,
                ((n >> 21) & 0x7f) as u8,
            ]);
            bytes.extend(b);
        }
        assert_eq!(decode_module(&bytes), Ok(m));
    }

    /// A module with enough bodies for the host's threads decodes to what it encoded.
    #[test]
    fn a_large_module_round_trips() {
        let m = module((0..600).map(|i| consts(i % 197)).collect());
        assert!(
            encode_module(&m).len() >= 1 << 16,
            "large enough for threads"
        );
        assert_eq!(decode_module(&encode_module(&m)), Ok(m));
    }

    /// #3188 / #3491: retired opcodes (`0xEA` gc.roots, `0x30` i32.eqz, `0x50` i64.eqz, `0x8E`
    /// mem.move, `0xEF` inst longjmp) are reserved wire gaps and fail closed as `BadOpcode`.
    #[test]
    fn retired_opcodes_are_bad_opcode() {
        let empty_spans = [(0u32, 0u32, 0u32)];
        let sig0 = [0u32];
        for retired in [0xEAu8, 0x30, 0x50, 0x8E, 0xEF] {
            // v22 function body: 1 block (parent 0, 1 inst, opcode).
            let b = [1u8, 0, 1, retired];
            assert_eq!(
                decode_funcs(
                    &[&b[..]],
                    &[],
                    &empty_spans,
                    &sig0,
                    &[],
                    &[],
                    false,
                    SymTableRef::empty(),
                    1,
                ),
                Err(DecodeError::BadOpcode(retired)),
                "retired opcode 0x{retired:02X}"
            );
        }
    }

    /// #3496: Wire v22 delta-encodes SSA operands (`cur_val - 1 - v`) and rejects any delta
    /// reaching before value 0 (`delta >= cur_val`) fail-closed with `BadValDelta`.
    #[test]
    fn wire_v22_delta_operands_and_bad_val_delta() {
        let empty_spans = [(0u32, 0u32, 0u32)];
        let sig0 = [0u32];
        // 1 block, parent=0, 1 inst: i32.add with delta=0 when cur_val==0 -> BadValDelta.
        let bad = [1u8, 0, 1, op::I32_BIN, 0, 0, 0, op::UNREACHABLE];
        assert_eq!(
            decode_funcs(
                &[&bad[..]],
                &[],
                &empty_spans,
                &sig0,
                &[],
                &[],
                false,
                SymTableRef::empty(),
                1,
            ),
            Err(DecodeError::BadValDelta)
        );
        // 1 block, parent=0, 2 insts: const.i32 5 (v0), i32.add delta=1 delta=0 (delta=1 >= cur_val=1).
        let bad2 = [
            1u8,
            0,
            2,
            op::CONST_I32,
            5,
            op::I32_BIN,
            0,
            1,
            0,
            op::UNREACHABLE,
        ];
        assert_eq!(
            decode_funcs(
                &[&bad2[..]],
                &[],
                &empty_spans,
                &sig0,
                &[],
                &[],
                false,
                SymTableRef::empty(),
                1,
            ),
            Err(DecodeError::BadValDelta)
        );
    }

    /// #3493 / #3491 / #3494: Wire v21/v22 deduplicates function signatures into `func_sig_pool`,
    /// omits `blocks[0].params`, run-length-encodes `br_table`, and round-trips
    /// `Terminator::LongJmp`, atomic orderings, and consolidated SIMD ops.
    #[test]
    fn wire_v21_sig_pool_rle_br_table_and_longjmp() {
        let mut targets = vec![(0u32, vec![]); 300];
        targets[250] = (1, vec![0]);
        let f_switch = Func {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
            blocks: vec![
                Block {
                    parent: 0,
                    params: vec![ValType::I32],
                    insts: vec![
                        Inst::AtomicLoad {
                            ty: IntTy::I32,
                            order: temen_ir::Ordering::Acquire,
                            addr: 0,
                            offset: 4,
                        },
                        Inst::VBin {
                            op: VBinOp::Int(temen_ir::VShape::I32x4, temen_ir::VIntBinOp::Add),
                            a: 0,
                            b: 0,
                        },
                    ],
                    term: Terminator::BrTable {
                        idx: 0,
                        targets,
                        default: (0, vec![]),
                    },
                },
                Block {
                    parent: 0,
                    params: vec![ValType::I32], // v3
                    insts: vec![],
                    term: Terminator::LongJmp { buf: 3, val: 0 },
                },
            ],
        };
        let m = module(vec![f_switch.clone(); 50]);
        let wire = encode_module(&m);
        let scanned = scan_module(&wire).expect("scan_module");
        assert_eq!(
            scanned.sig_spans.len(),
            1,
            "50 identical sigs interned to 1"
        );
        assert_eq!(scanned.func_count(), 50);
        assert!(
            scanned.bodies[0].len() < 48,
            "expected compact RLE br_table body, got {} bytes",
            scanned.bodies[0].len()
        );
        assert_eq!(decode_module(&wire), Ok(m));
    }

    /// #3470: `ScannedModule::scan_pic_facts` matches `PicLayout::from_module` + `pic_unit_flags`
    /// identically without building an IR AST, and `link_unit_wire_digest` / `is_object_wire`
    /// agree with the canonical encoding.
    #[test]
    fn scan_pic_facts_matches_ast_and_streaming_digest_matches() {
        let mut m = module(vec![Func {
            params: vec![],
            results: vec![ValType::I64],
            blocks: vec![Block {
                parent: 0,
                params: vec![],
                insts: vec![
                    Inst::DataSelf {
                        offset: 16,
                        tls: false,
                    },
                    Inst::DataSelf {
                        offset: 8,
                        tls: true,
                    },
                    Inst::DataSym(Box::new(temen_ir::DataSym {
                        name: b"g_sym".to_vec().into_boxed_slice(),
                        addend: 0,
                        tls: false,
                    })),
                    Inst::DataSym(Box::new(temen_ir::DataSym {
                        name: b"t_sym".to_vec().into_boxed_slice(),
                        addend: 0,
                        tls: true,
                    })),
                    Inst::RefSym {
                        name: b"fn_sym".to_vec().into_boxed_slice(),
                    },
                    Inst::DataTop,
                    Inst::RefFunc { func: 0 },
                    Inst::CallSym(Box::new(temen_ir::CallSym {
                        import: 0,
                        handle: 0,
                        args: Vec::new().into_boxed_slice(),
                    })),
                ],
                term: Terminator::Return(vec![0]),
            }],
        }]);
        m.types.push(temen_ir::TypeEntry::Func(temen_ir::FuncType {
            params: vec![],
            results: vec![],
        }));
        m.imports.push(Import {
            name: String::from("ext_fn"),
            shape: temen_ir::ImportShape::Func(0),
            mode: temen_ir::ImportMode::Required,
        });
        m.exports.push(Export {
            name: String::from("entry"),
            func: 0,
        });
        m.data_exports.push(DataExport {
            name: String::from("d0"),
            offset: 16,
            tls: false,
        });

        let wire = encode_unit(&m);
        assert!(is_object_wire(&wire));
        assert!(!is_object_wire(&encode_module(&module(vec![consts(1)]))));

        let scanned = scan_unit(&wire).expect("scan_unit");
        let (layout, flags) = scanned.scan_pic_facts().expect("scan_pic_facts");
        assert_eq!(layout, temen_ir::PicLayout::from_module(&m));
        assert_eq!(flags, temen_ir::pic_unit_flags(&m));

        let mut raw = Vec::new();
        raw.extend_from_slice(b"temen-pic-unit-v1");
        raw.extend_from_slice(&(wire.len() as u64).to_le_bytes());
        raw.extend_from_slice(&wire);
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&5u32.to_le_bytes());
        raw.extend_from_slice(b"entry");
        raw.extend_from_slice(&0u32.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&2u32.to_le_bytes());
        raw.extend_from_slice(b"d0");
        raw.extend_from_slice(&16u64.to_le_bytes());
        raw.push(0u8);
        assert_eq!(
            link_unit_wire_digest(
                &wire,
                scanned.exports.iter().map(|e| (e.name.as_str(), e.func)),
                &scanned.data_exports,
            ),
            digest256(&raw)
        );
    }

    /// #3473: `FuncStream` (`StreamInst` + `StreamTerm`) decodes every variable-length/boxed
    /// opcode and every terminator variant identically to `decode_unit`, and `ScannedModule`'s
    /// flat `sig_types`/`sig_spans` pool matches every function's signature.
    #[test]
    fn func_stream_round_trips_all_streaming_insts_and_terms_3473() {
        let mut m = module(vec![
            Func {
                params: vec![ValType::I32, ValType::V128],
                results: vec![ValType::I64],
                blocks: vec![
                    Block {
                        parent: 0,
                        params: vec![ValType::I32, ValType::V128], // v0, v1
                        insts: vec![
                            Inst::Call {
                                func: 1,
                                args: vec![0].into_boxed_slice(),
                            }, // v2
                            Inst::CallIndirect(Box::new(temen_ir::CallIndirect {
                                ty: 0,
                                idx: 0,
                                args: vec![0, 2].into_boxed_slice(),
                            })), // v3
                            Inst::CapCall(Box::new(temen_ir::CapCall {
                                type_id: 1,
                                op: 2,
                                sig: 0,
                                handle: 0,
                                args: vec![0].into_boxed_slice(),
                            })), // v4
                            Inst::CallImport(Box::new(temen_ir::CallImport {
                                import: 0,
                                op: 0,
                                args: vec![0].into_boxed_slice(),
                            })), // v5
                            Inst::CallSym(Box::new(temen_ir::CallSym {
                                import: 0,
                                handle: 0,
                                args: vec![0].into_boxed_slice(),
                            })), // v6
                            Inst::DataSym(Box::new(temen_ir::DataSym {
                                name: b"sym_data".to_vec().into_boxed_slice(),
                                addend: -16,
                                tls: true,
                            })), // v7
                            Inst::RefSym {
                                name: b"sym_fn".to_vec().into_boxed_slice(),
                            }, // v8
                            Inst::CallImportDyn(Box::new(temen_ir::CallImportDyn {
                                ty: 1,
                                op: 0,
                                handle: 0,
                                args: vec![0].into_boxed_slice(),
                            })), // v9
                            Inst::Shuffle {
                                lanes: Box::new([
                                    0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23,
                                ]),
                                a: 1,
                                b: 1,
                            }, // v10
                        ],
                        term: Terminator::BrTable {
                            idx: 0,
                            targets: vec![(1, vec![0]), (2, vec![0])],
                            default: (3, vec![]),
                        },
                    },
                    Block {
                        parent: 0,
                        params: vec![ValType::I32], // v11
                        insts: vec![],
                        term: Terminator::BrIf {
                            cond: 11,
                            then_blk: 2,
                            then_args: vec![0],
                            else_blk: 3,
                            else_args: vec![],
                        },
                    },
                    Block {
                        parent: 0,
                        params: vec![ValType::I32], // v12
                        insts: vec![],
                        term: Terminator::ReturnCall {
                            func: 1,
                            args: vec![12],
                        },
                    },
                    Block {
                        parent: 0,
                        params: vec![],
                        insts: vec![],
                        term: Terminator::ReturnCallIndirect {
                            ty: 0,
                            idx: 0,
                            args: vec![0],
                        },
                    },
                ],
            },
            Func {
                params: vec![ValType::I32],
                results: vec![ValType::I64],
                blocks: vec![Block {
                    parent: 0,
                    params: vec![ValType::I32],
                    insts: vec![Inst::ConstI64(42)],
                    term: Terminator::Return(vec![1]),
                }],
            },
        ]);
        m.types.push(temen_ir::TypeEntry::Func(temen_ir::FuncType {
            params: vec![ValType::I32],
            results: vec![ValType::I64],
        }));
        m.types
            .push(temen_ir::TypeEntry::Interface(vec![temen_ir::IfaceOp {
                name: String::from("op0"),
                ty: 0,
            }]));
        m.imports.push(Import {
            name: String::from("imp0"),
            shape: temen_ir::ImportShape::Func(0),
            mode: temen_ir::ImportMode::Required,
        });

        let wire = encode_unit(&m);
        let scanned = scan_unit(&wire).expect("scan_unit");
        assert_eq!(scanned.func_count(), m.funcs.len());
        for (fi, f) in m.funcs.iter().enumerate() {
            assert_eq!(scanned.func_params(fi), f.params.as_slice());
            assert_eq!(scanned.func_results(fi), f.results.as_slice());
            assert_eq!(
                scanned.func_sig(fi),
                Some((f.params.as_slice(), f.results.as_slice()))
            );
        }
        assert_eq!(scanned.stub_funcs().len(), m.funcs.len());

        let mut stream = FuncStream::new();
        let mut params = Vec::new();
        for (fi, f) in m.funcs.iter().enumerate() {
            let nblocks = stream
                .open(
                    scanned.bodies[fi],
                    scanned.func_params(fi),
                    true,
                    scanned.syms.as_ref(),
                )
                .expect("open");
            assert_eq!(nblocks, f.blocks.len());
            let mut bi_seen = 0;
            while let Some((bi, parent, ninsts)) = stream.next_block(&mut params).expect("block") {
                assert_eq!(bi as usize, bi_seen);
                let blk = &f.blocks[bi_seen];
                assert_eq!(parent, blk.parent);
                assert_eq!(params, blk.params);
                assert_eq!(ninsts, blk.insts.len());
                for want in &blk.insts {
                    let si = stream.next_inst().expect("inst");
                    let nres = si.result_count(
                        |f| scanned.func_sig(f as usize).map(|(_, r)| r.len()),
                        &scanned.imports,
                        &scanned.types,
                    );
                    assert_eq!(&si.into_inst(&stream.vals), want);
                    stream.advance_vals(nres).expect("advance");
                }
                let st = stream.read_term().expect("term");
                assert_eq!(
                    st.into_terminator(&stream.vals, stream.br_table_runs()),
                    blk.term
                );
                bi_seen += 1;
            }
            stream.finish().expect("finish");
        }
    }

    #[test]
    fn digest256_streaming_matches_contiguous_all_splits_3478() {
        let data: Vec<u8> = (0..260u32)
            .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0xff) as u8)
            .collect();
        let expected = digest256(&data);

        for chunk_len in 1..=65 {
            let mut h = Digest256Hasher::new();
            for chunk in data.chunks(chunk_len) {
                h.update(chunk);
            }
            assert_eq!(h.finish(), expected, "chunk_len={chunk_len}");
        }

        let mut h = Digest256Hasher::new();
        h.update(&[]);
        h.update(&data[..3]);
        h.update(&data[3..35]);
        h.update(&data[35..100]);
        h.update(&data[100..101]);
        h.update(&data[101..]);
        assert_eq!(h.finish(), expected);

        let mut prev = digest256(&[]);
        for len in 1..=96 {
            let cur = digest256(&data[..len]);
            assert_ne!(cur, prev, "length {len} collided with {}", len - 1);
            prev = cur;
        }
        for pos in [0usize, 1, 15, 31, 32, 63, 64, 259] {
            let mut mutated = data.clone();
            mutated[pos] ^= 0x01;
            assert_ne!(digest256(&mutated), expected, "bit flip at byte {pos}");
        }
    }

    /// #3472: Wire v20+ interns repeated symbol names into a single contiguous `SymTable`, emits
    /// O(header) `HeaderPicFacts` + `unit_symbol_summary`, and rejects malformed symbol tables,
    /// out-of-range `SymId`s, and reserved `HeaderPicFacts::flags` bits fail-closed.
    #[test]
    fn wire_v20_symtable_interning_and_header_pic_facts_3472() {
        let long_sym = "nim_stdlib_very_long_mangled_symbol_name_for_interning_check_1234567890";
        let mut insts = Vec::new();
        for _ in 0..32 {
            insts.push(Inst::DataSym(Box::new(temen_ir::DataSym {
                name: long_sym.as_bytes().to_vec().into_boxed_slice(),
                addend: 8,
                tls: false,
            })));
            insts.push(Inst::RefSym {
                name: long_sym.as_bytes().to_vec().into_boxed_slice(),
            });
        }
        let mut m = module(vec![Func {
            params: vec![],
            results: vec![ValType::I64],
            blocks: vec![Block {
                parent: 0,
                params: vec![],
                insts,
                term: Terminator::Return(vec![0]),
            }],
        }]);
        m.exports.push(Export {
            name: String::from("main_entry"),
            func: 0,
        });
        m.data_exports.push(DataExport {
            name: String::from("shared_data"),
            offset: 0,
            tls: false,
        });

        let wire = encode_unit(&m);
        assert!(
            wire.len() < 600,
            "expected interned wire < 600 bytes, got {}",
            wire.len()
        );
        let scanned = scan_unit(&wire).expect("scan_unit");
        assert_eq!(scanned.syms.len(), 3, "only 3 unique symbols interned");
        let (blob_lo, blob_hi) = scanned.sym_blob_span;
        assert_eq!(
            &wire[blob_lo..blob_hi],
            scanned.syms.as_ref().blob,
            "sym_blob_span must point exactly to zero-copy wire slice"
        );
        let (layout, flags) = scanned.scan_pic_facts().expect("scan_pic_facts");
        assert_eq!(layout, temen_ir::PicLayout::from_module(&m));
        assert_eq!(flags, temen_ir::pic_unit_flags(&m));

        let (exports, needed) = scanned
            .unit_symbol_summary()
            .expect("object unit_symbol_summary");
        assert!(exports.contains("main_entry"));
        assert!(exports.contains("shared_data"));
        assert!(needed.contains(long_sym));

        assert_eq!(decode_unit(&wire).expect("decode_unit"), m);

        let mut bad_flags = wire.clone();
        let pat = [0u8, 0u8, 1u8, 2u8, 0u8, 1u8, 2u8, 0u8];
        let pos = bad_flags
            .windows(pat.len())
            .position(|w| w == pat)
            .expect("locate HeaderPicFacts in wire");
        bad_flags[pos] = 0x80;
        assert_eq!(
            scan_unit(&bad_flags).err(),
            Some(DecodeError::BadPicFlags(0x80))
        );

        let mut bad_sym = wire.clone();
        bad_sym[pos + 3] = 99;
        assert_eq!(scan_unit(&bad_sym).err(), Some(DecodeError::BadSymId(99)));

        let mut bad_tbl = wire.clone();
        bad_tbl[18] = bad_tbl[18].wrapping_add(1);
        assert_eq!(scan_unit(&bad_tbl).err(), Some(DecodeError::BadSymTable));
    }
}
