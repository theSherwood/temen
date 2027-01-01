//! #2642 — Fail-closed AArch64 machine-code validator behind the shared validator core
//! (`validate::common`, `INVARIANTS.md` #15).
//!
//! Decodes fixed-width 4-byte A64 instructions with a hand-rolled default-deny allowlist,
//! recovers the machine CFG (including `JTSequence` jump tables and `LoadExtNameFar` literal
//! pools), checks every relocation, and splits Layer 3 into untrusted forward dataflow
//! (`propose`) + a trusted single-pass linear checker (`verify`) enforcing I1, I2, and I5.

use super::common::{
    cell_fields, keeps, max_value, reentry_facts, resolve_type_id, vmctx_field, Cell, Fact,
    Finding, FrameWrite, RpoOrder, RpoWorklist, Slot, RED_ZONE,
};
use super::{Abi, ArgTag, CallAbi, Contract, Entry, Frame, Guest, Reloc, Ret, AARCH64_CLOBBERS};

#[cfg(all(any(test, feature = "validator-mutants"), not(loom)))]
pub(crate) mod mutants;

/// AArch64 GP register indices (`0..=30` = `x0..=x30`, `31` = `sp` in SP-context or `xzr` in
/// zero-register context).
mod reg {
    pub const X0: u8 = 0; // primary return / AAPCS64 arg 0
    pub const X2: u8 = 2; // KernelVmCtx Tail-CC arg 0 (`vmctx`)
    pub const X3: u8 = 3; // KernelVmCtx Tail-CC arg 1 (`sret` when present)
    pub const FP: u8 = 29; // frame pointer (`x29`)
    pub const LR: u8 = 30; // link register (`x30`, holds `RetAddr` at entry/exit)
    pub const SP: u8 = 31; // stack pointer (`sp`, tracked in `State::regs[31]`)
    /// Callee-saved GP registers: `x19..=x28` plus `x29` (`fp`). Must hold `Fact::Saved(r)` at
    /// every function exit.
    pub const CALLEE_SAVED: [u8; 11] = [19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29];
}

/// Bitmask bit for GP register `r` (`0..=31`).
#[inline]
const fn bit(r: u8) -> u32 {
    1u32 << (r & 31)
}

/// Largest A64 single-instruction memory access width (128-bit `q`-register / `ldp q, q` pair = 32
/// bytes).
const MAX_ACCESS_WIDTH: u64 = 32;

/// A64 condition codes (4-bit encoding in `b.cond`, `csel`, `ccmp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Cond {
    Eq = 0b0000,
    Ne = 0b0001,
    Hs = 0b0010, // CS / unsigned >=
    Lo = 0b0011, // CC / unsigned <
    Mi = 0b0100,
    Pl = 0b0101,
    Vs = 0b0110,
    Vc = 0b0111,
    Hi = 0b1000, // unsigned >
    Ls = 0b1001, // unsigned <=
    Ge = 0b1010,
    Lt = 0b1011,
    Gt = 0b1100,
    Le = 0b1101,
    Al = 0b1110,
    Nv = 0b1111,
}

impl Cond {
    const fn from_u8(v: u8) -> Self {
        match v & 0xf {
            0b0000 => Cond::Eq,
            0b0001 => Cond::Ne,
            0b0010 => Cond::Hs,
            0b0011 => Cond::Lo,
            0b0100 => Cond::Mi,
            0b0101 => Cond::Pl,
            0b0110 => Cond::Vs,
            0b0111 => Cond::Vc,
            0b1000 => Cond::Hi,
            0b1001 => Cond::Ls,
            0b1010 => Cond::Ge,
            0b1011 => Cond::Lt,
            0b1100 => Cond::Gt,
            0b1101 => Cond::Le,
            0b1110 => Cond::Al,
            _ => Cond::Nv,
        }
    }

    const fn invert(self) -> Self {
        Self::from_u8((self as u8) ^ 1)
    }
}

/// Register-offset extension mode in A64 load/store and extended-register ALU instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Extend {
    Uxtb,
    Uxth,
    Uxtw,
    Uxtx, // also LSL on 64-bit reg
    Sxtb,
    Sxth,
    Sxtw,
    Sxtx,
}

impl Extend {
    const fn from_option(opt: u8) -> Self {
        match opt & 7 {
            0b000 => Extend::Uxtb,
            0b001 => Extend::Uxth,
            0b010 => Extend::Uxtw,
            0b011 => Extend::Uxtx,
            0b100 => Extend::Sxtb,
            0b101 => Extend::Sxth,
            0b110 => Extend::Sxtw,
            _ => Extend::Sxtx,
        }
    }
}

/// Shift kind in A64 shifted-register ALU instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shift {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

/// Addressing mode of a decoded A64 memory instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemAddr {
    /// `[base + disp]` (base may be `SP` = 31). Optional writeback (`pre` = address uses
    /// `base + disp` and writes `base := base + disp`; `post` = address uses `base` and writes
    /// `base := base + disp`).
    BaseDisp {
        base: u8,
        disp: i64,
        writeback: Writeback,
    },
    /// `[base + extend(index) << shift]` (`base` may be `SP` = 31; `index == 31` is `XZR` = 0).
    RegIndex {
        base: u8,
        index: u8,
        extend: Extend,
        shift: u8,
    },
    /// PC-relative literal load `[pc + disp]` (read-only inside function bytes).
    Literal { target: i64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Writeback {
    None,
    Pre,
    Post,
}

/// Memory access descriptor on a decoded instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MemOp {
    addr: MemAddr,
    /// Total accessed bytes (`1, 2, 4, 8, 16`, or `32` for `ldp/stp q, q`).
    width: u8,
    writes: bool,
    /// True for `ldp`/`stp` of two 64-bit GP registers (tracks both 8-byte spill slots).
    pair64: bool,
}

/// Control-transfer classification of an A64 instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Fall,
    DirectJmp { target: i64 },
    CondBr { target: i64, cond: BranchCond },
    DirectCall { target: i64 },
    IndirectCall { rn: u8 },
    IndirectJmp { rn: u8 },
    Ret,
    Trap,
}

/// Condition of a conditional branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BranchCond {
    Flags(Cond),
    Cbz { rt: u8, is64: bool, non_zero: bool },
    Tbz { rt: u8, bit: u8, non_zero: bool },
}

/// Abstract GP / flag / memory effect of a decoded A64 instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Eff {
    /// No GP register written (e.g. pure FP/SIMD reg-reg, `nop`, `csdb`, `dmb`, `b`, `ret`, stores).
    NoGp,
    /// Write `dst` (`0..=30`, or `31` = `SP` when `dst_sp`) with `Unknown` (or `Bounded(1<<32)` if `!is64`).
    Write { dst: u8, is64: bool, dst_sp: bool },
    /// Write two GP registers (`rt`, `rt2`) with `Unknown` (or `Bounded(1<<32)` if `!is64`).
    WritePair { rt: u8, rt2: u8, is64: bool },
    /// `movz` / `movn` constant load.
    MovConst { dst: u8, val: i64 },
    /// `movk` 16-bit lane insertion into `dst`.
    MovK {
        dst: u8,
        imm16: u64,
        shift: u8,
        is64: bool,
    },
    /// `adr rd, target` -> `Fact::RipRel(target)`.
    Adr { dst: u8, target: i64 },
    /// `mov rd, rm` (`orr rd, xzr, rm` or `add rd, rn, #0`).
    MovReg {
        dst: u8,
        src: u8,
        is64: bool,
        dst_sp: bool,
        src_sp: bool,
    },
    /// `add` / `sub` immediate (`rd = rn ± imm`, optionally setting flags when `sets_flags`).
    AddSubImm {
        dst: u8,
        rn: u8,
        imm: u64,
        is_sub: bool,
        is64: bool,
        sets_flags: bool,
    },
    /// `add` / `sub` shifted register.
    AddSubReg {
        dst: u8,
        rn: u8,
        rm: u8,
        shift: Shift,
        amount: u8,
        is_sub: bool,
        is64: bool,
        sets_flags: bool,
    },
    /// `add` / `sub` extended register (`rn` and `dst` may be `SP` when `!sets_flags`).
    AddSubExt {
        dst: u8,
        rn: u8,
        rm: u8,
        extend: Extend,
        shift: u8,
        is_sub: bool,
        is64: bool,
        sets_flags: bool,
    },
    /// `and` / `orr` / `eor` / `ands` immediate.
    LogicImm {
        dst: u8,
        rn: u8,
        imm: u64,
        op: LogicOp,
        is64: bool,
        sets_flags: bool,
    },
    /// `and` / `bic` / `orr` / `orn` / `eor` / `eon` / `ands` / `bics` shifted register.
    LogicReg {
        dst: u8,
        rn: u8,
        rm: u8,
        shift: Shift,
        amount: u8,
        op: LogicOp,
        invert_m: bool,
        is64: bool,
        sets_flags: bool,
    },
    /// `ubfm` (covers `lsl`, `lsr`, `uxtb`, `uxth`, `ubfx`).
    Ubfm {
        dst: u8,
        rn: u8,
        immr: u8,
        imms: u8,
        is64: bool,
    },
    /// `csel rd, rn, rm, cond`.
    Csel {
        dst: u8,
        rn: u8,
        rm: u8,
        cond: Cond,
        is64: bool,
    },
    /// `csinc rd, xzr, xzr, inv(cond)` (`cset rd, cond`) -> `Bounded(2)` (1 iff `cond` holds).
    Cset { dst: u8, cond: Cond },
    /// Load GP register (`ldr`/`ldrb`/`ldrh`/`ldrw`/`ldrsw`/`ldur`/`ldar`/`ldaxr`).
    LoadGp {
        dst: u8,
        width: u8,
        signed: bool,
        is64: bool,
    },
    /// Load two 64-bit GP registers (`ldp rt, rt2, ...`).
    LoadPair64 { rt: u8, rt2: u8 },
    /// Store 64-bit GP register (`str xt, ...` / `stur` / `stlr`).
    StoreGp64 { src: u8 },
    /// Store two 64-bit GP registers (`stp rt, rt2, ...`).
    StorePair64 { rt: u8, rt2: u8 },
    /// `stlxr ws, xt, [xn]` (writes status `ws` = `Bounded(2)` and stores to `[xn]`).
    StoreExcl { status: u8 },
    /// `umov` from vector lane of `bytes` (`1, 2, 4, 8`) into GP `dst`.
    Umov { dst: u8, bytes: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LogicOp {
    And,
    Orr,
    Eor,
}

/// Decoded A64 instruction.
#[derive(Clone, Copy, Debug)]
struct Decoded {
    allowed: bool,
    kind: Kind,
    eff: Eff,
    mem: Option<MemOp>,
    /// True when the instruction modifies NZCV condition flags.
    writes_flags: bool,
    /// Optional reason string when `!allowed`.
    why: &'static str,
}

impl Decoded {
    const fn forbidden(why: &'static str) -> Self {
        Self {
            allowed: false,
            kind: Kind::Fall,
            eff: Eff::NoGp,
            mem: None,
            writes_flags: false,
            why,
        }
    }

    const fn ok(kind: Kind, eff: Eff, mem: Option<MemOp>, writes_flags: bool) -> Self {
        Self {
            allowed: true,
            kind,
            eff,
            mem,
            writes_flags,
            why: "",
        }
    }
}

/// Sign-extend `val` from `bits` wide to `i64`.
#[inline]
const fn sext(val: u32, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((val as i64) << shift) >> shift
}

/// Decode an ARMv8-A logical bitmask immediate (`DecodeBitMasks(N, imms, immr, true)`).
/// Returns `None` for reserved encodings (`len < 1` or all-ones pattern).
fn decode_bitmask_imm(is64: bool, n: u32, immr: u32, imms: u32) -> Option<u64> {
    if !is64 && n != 0 {
        return None;
    }
    let combined = (n << 6) | (!imms & 0x3f);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 {
        return None;
    }
    let esize = 1u32 << len;
    let levels = esize - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None; // reserved all-ones
    }
    let welem: u64 = (1u64 << (s + 1)) - 1;
    // Rotate `welem` right by `r` within `esize` bits.
    let esize_mask = if esize == 64 {
        u64::MAX
    } else {
        (1u64 << esize) - 1
    };
    let elem = if r == 0 {
        welem
    } else {
        ((welem >> r) | (welem << (esize - r))) & esize_mask
    };
    // Replicate `elem` across 64 (or 32) bits.
    let total = if is64 { 64 } else { 32 };
    let mut out = 0u64;
    let mut bit_pos = 0u32;
    while bit_pos < total {
        out |= elem << bit_pos;
        bit_pos += esize;
    }
    Some(out)
}

/// Default-deny decoder for one 32-bit AArch64 instruction at byte offset `pos`.
fn decode(word: u32, pos: usize) -> Decoded {
    // `udf #imm16` (includes Cranelift's `Inst::TRAP_OPCODE = 0x0000_0000`) — unconditional trap.
    if (word >> 16) == 0 {
        return Decoded::ok(Kind::Trap, Eff::NoGp, None, false);
    }

    let op0 = (word >> 25) & 0xf;
    match op0 {
        // Data Processing — Immediate (`100x`)
        0b1000 | 0b1001 => decode_dp_imm(word, pos),
        // Branches, Exception Generating, and System (`101x`)
        0b1010 | 0b1011 => decode_branch_sys(word, pos),
        // Loads and Stores (`x1x0`)
        0b0100 | 0b0110 | 0b1100 | 0b1110 => decode_ldst(word, pos),
        // Data Processing — Register (`x101`)
        0b0101 | 0b1101 => decode_dp_reg(word),
        // Data Processing — Scalar Floating-Point and Advanced SIMD (`x111`)
        0b0111 | 0b1111 => decode_fp_simd(word),
        _ => Decoded::forbidden("unrecognized A64 instruction class"),
    }
}

/// Decode Data Processing — Immediate (`bits[28:26] == 0b100`).
fn decode_dp_imm(word: u32, pos: usize) -> Decoded {
    let op_group = (word >> 23) & 0x7;
    let sf = (word >> 31) != 0;
    let rd = (word & 31) as u8;
    let rn = ((word >> 5) & 31) as u8;

    match op_group {
        // PC-relative addressing: ADR (`op=0`) / ADRP (`op=1`)
        0b000 | 0b001 => {
            let immlo = (word >> 29) & 3;
            let immhi = (word >> 5) & 0x7ffff;
            let imm21 = sext((immhi << 2) | immlo, 21);
            if sf {
                // ADRP: PC page + (imm21 << 12). Target unknown without page alignment, treated as
                // GP write (relocation check handles Aarch64AdrPrelPgHi21/GotPage21).
                if rd == 31 {
                    Decoded::ok(Kind::Fall, Eff::NoGp, None, false)
                } else {
                    Decoded::ok(
                        Kind::Fall,
                        Eff::Write {
                            dst: rd,
                            is64: true,
                            dst_sp: false,
                        },
                        None,
                        false,
                    )
                }
            } else {
                // ADR: pc + imm21
                if rd == 31 {
                    Decoded::ok(Kind::Fall, Eff::NoGp, None, false)
                } else {
                    let target = (pos as i64).wrapping_add(imm21);
                    Decoded::ok(Kind::Fall, Eff::Adr { dst: rd, target }, None, false)
                }
            }
        }
        // Add/subtract (immediate): ADD, ADDS, SUB, SUBS
        0b010 | 0b011 => {
            let is_sub = ((word >> 30) & 1) != 0;
            let sets_flags = ((word >> 29) & 1) != 0;
            let sh = (word >> 22) & 3;
            if sh > 1 {
                return Decoded::forbidden("reserved shift in ADD/SUB immediate");
            }
            let imm12 = u64::from((word >> 10) & 0xfff);
            let imm = if sh == 1 { imm12 << 12 } else { imm12 };
            if !is_sub && !sets_flags && imm == 0 {
                // `mov rd, rn` (canonical SP copy: `add x29, sp, #0` or `add sp, x29, #0`)
                return Decoded::ok(
                    Kind::Fall,
                    Eff::MovReg {
                        dst: rd,
                        src: rn,
                        is64: sf,
                        dst_sp: true,
                        src_sp: true,
                    },
                    None,
                    false,
                );
            }
            Decoded::ok(
                Kind::Fall,
                Eff::AddSubImm {
                    dst: rd,
                    rn,
                    imm,
                    is_sub,
                    is64: sf,
                    sets_flags,
                },
                None,
                sets_flags,
            )
        }
        // Logical (immediate): AND, ORR, EOR, ANDS
        0b100 => {
            let opc = (word >> 29) & 3;
            let n = (word >> 22) & 1;
            let immr = (word >> 16) & 0x3f;
            let imms = (word >> 10) & 0x3f;
            let Some(imm) = decode_bitmask_imm(sf, n, immr, imms) else {
                return Decoded::forbidden("reserved bitmask immediate");
            };
            let (op, sets_flags) = match opc {
                0b00 => (LogicOp::And, false),
                0b01 => (LogicOp::Orr, false),
                0b10 => (LogicOp::Eor, false),
                _ => (LogicOp::And, true),
            };
            Decoded::ok(
                Kind::Fall,
                Eff::LogicImm {
                    dst: rd,
                    rn,
                    imm,
                    op,
                    is64: sf,
                    sets_flags,
                },
                None,
                sets_flags,
            )
        }
        // Move wide (immediate): MOVN (`00`), MOVZ (`10`), MOVK (`11`)
        0b101 => {
            let opc = (word >> 29) & 3;
            let hw = ((word >> 21) & 3) as u8;
            if !sf && hw >= 2 {
                return Decoded::forbidden("reserved 32-bit move-wide shift");
            }
            let imm16 = u64::from((word >> 5) & 0xffff);
            let shift = hw * 16;
            if rd == 31 {
                return Decoded::ok(Kind::Fall, Eff::NoGp, None, false);
            }
            match opc {
                0b00 => {
                    // MOVN
                    let raw = !(imm16 << shift);
                    let val = if sf { raw } else { raw & 0xffff_ffff } as i64;
                    Decoded::ok(Kind::Fall, Eff::MovConst { dst: rd, val }, None, false)
                }
                0b10 => {
                    // MOVZ
                    let val = (imm16 << shift) as i64;
                    Decoded::ok(Kind::Fall, Eff::MovConst { dst: rd, val }, None, false)
                }
                0b11 => {
                    // MOVK
                    Decoded::ok(
                        Kind::Fall,
                        Eff::MovK {
                            dst: rd,
                            imm16,
                            shift,
                            is64: sf,
                        },
                        None,
                        false,
                    )
                }
                _ => Decoded::forbidden("unallocated move-wide opcode"),
            }
        }
        // Bitfield: SBFM (`00`), BFM (`01`), UBFM (`10`)
        0b110 => {
            let opc = (word >> 29) & 3;
            let n = (word >> 22) & 1;
            if (n != 0) != sf || opc == 0b11 {
                return Decoded::forbidden("unallocated bitfield encoding");
            }
            let immr = ((word >> 16) & 0x3f) as u8;
            let imms = ((word >> 10) & 0x3f) as u8;
            if rd == 31 {
                return Decoded::ok(Kind::Fall, Eff::NoGp, None, false);
            }
            if opc == 0b10 {
                Decoded::ok(
                    Kind::Fall,
                    Eff::Ubfm {
                        dst: rd,
                        rn,
                        immr,
                        imms,
                        is64: sf,
                    },
                    None,
                    false,
                )
            } else {
                Decoded::ok(
                    Kind::Fall,
                    Eff::Write {
                        dst: rd,
                        is64: sf,
                        dst_sp: false,
                    },
                    None,
                    false,
                )
            }
        }
        // Extract: EXTR (`ROR` alias)
        0b111 => {
            let op21 = (word >> 29) & 3;
            let n = (word >> 22) & 1;
            let o0 = (word >> 21) & 1;
            if op21 != 0 || o0 != 0 || (n != 0) != sf {
                return Decoded::forbidden("unallocated EXTR encoding");
            }
            if rd == 31 {
                Decoded::ok(Kind::Fall, Eff::NoGp, None, false)
            } else {
                Decoded::ok(
                    Kind::Fall,
                    Eff::Write {
                        dst: rd,
                        is64: sf,
                        dst_sp: false,
                    },
                    None,
                    false,
                )
            }
        }
        _ => Decoded::forbidden("unallocated data-processing immediate"),
    }
}

/// Decode Branches, Exception Generating, and System (`bits[28:26] == 0b101`).
fn decode_branch_sys(word: u32, pos: usize) -> Decoded {
    let op0 = (word >> 29) & 7;
    let op1 = (word >> 12) & 0x3fff;

    // Unconditional branch (immediate): B (`000`) / BL (`100`)
    if (word >> 26) & 0x1f == 0b00101 {
        let is_call = (word >> 31) != 0;
        let off = sext(word & 0x03ff_ffff, 26) * 4;
        let target = (pos as i64).wrapping_add(off);
        return if is_call {
            Decoded::ok(Kind::DirectCall { target }, Eff::NoGp, None, true)
        } else {
            Decoded::ok(Kind::DirectJmp { target }, Eff::NoGp, None, false)
        };
    }

    // Compare and branch (immediate): CBZ / CBNZ
    if (word >> 25) & 0x3f == 0b011010 {
        let is64 = (word >> 31) != 0;
        let non_zero = ((word >> 24) & 1) != 0;
        let off = sext((word >> 5) & 0x7ffff, 19) * 4;
        let target = (pos as i64).wrapping_add(off);
        let rt = (word & 31) as u8;
        return Decoded::ok(
            Kind::CondBr {
                target,
                cond: BranchCond::Cbz { rt, is64, non_zero },
            },
            Eff::NoGp,
            None,
            false,
        );
    }

    // Test and branch (immediate): TBZ / TBNZ
    if (word >> 25) & 0x3f == 0b011011 {
        let b5 = ((word >> 31) & 1) as u8;
        let non_zero = ((word >> 24) & 1) != 0;
        let b40 = ((word >> 19) & 31) as u8;
        let bit_idx = (b5 << 5) | b40;
        let off = sext((word >> 5) & 0x3fff, 14) * 4;
        let target = (pos as i64).wrapping_add(off);
        let rt = (word & 31) as u8;
        return Decoded::ok(
            Kind::CondBr {
                target,
                cond: BranchCond::Tbz {
                    rt,
                    bit: bit_idx,
                    non_zero,
                },
            },
            Eff::NoGp,
            None,
            false,
        );
    }

    // Conditional branch (immediate): B.cond (`01010100 ... 0 cond`)
    if (word >> 24) == 0b01010100 && ((word >> 4) & 1) == 0 {
        let off = sext((word >> 5) & 0x7ffff, 19) * 4;
        let target = (pos as i64).wrapping_add(off);
        let cond = Cond::from_u8((word & 0xf) as u8);
        return Decoded::ok(
            Kind::CondBr {
                target,
                cond: BranchCond::Flags(cond),
            },
            Eff::NoGp,
            None,
            false,
        );
    }

    // Exception generation (`11010100`): ONLY `BRK #imm16` (`opc = 001, op2 = 000, ll = 00`) is
    // allowed (as a trapping terminator). `SVC`, `HVC`, `SMC`, `HLT`, `DCPS*` are ALL rejected.
    if (word >> 24) == 0b11010100 {
        if (word & 0xFFE0_001F) == 0xD420_0000 {
            return Decoded::ok(Kind::Trap, Eff::NoGp, None, false);
        }
        return Decoded::forbidden("forbidden exception-generating instruction (svc/hvc/smc/hlt)");
    }

    // Unconditional branch (register): `BR`, `BLR`, `RET`, `RETAA`, `RETAB`
    if op0 == 0b110 && (op1 & 0x2000) != 0 {
        // BR Xn: `11010110_00011111_000000_Rn_00000`
        if (word & 0xFFFF_FC1F) == 0xD61F_0000 {
            let rn = ((word >> 5) & 31) as u8;
            if rn == 31 {
                return Decoded::forbidden("BR through XZR");
            }
            return Decoded::ok(Kind::IndirectJmp { rn }, Eff::NoGp, None, false);
        }
        // BLR Xn: `11010110_00111111_000000_Rn_00000`
        if (word & 0xFFFF_FC1F) == 0xD63F_0000 {
            let rn = ((word >> 5) & 31) as u8;
            if rn == 31 {
                return Decoded::forbidden("BLR through XZR");
            }
            return Decoded::ok(Kind::IndirectCall { rn }, Eff::NoGp, None, true);
        }
        // RET (only default `x30`/`lr` allowed — `0xD65F_03C0`), plus PAC `RETAA`/`RETAB`.
        if word == 0xD65F_03C0 || word == 0xD65F_0BFF || word == 0xD65F_0FFF {
            return Decoded::ok(Kind::Ret, Eff::NoGp, None, false);
        }
        return Decoded::forbidden("forbidden branch-register instruction (eret/non-lr ret/pac)");
    }

    // System instructions (`11010101_00 ...`): strict allowlist ONLY!
    if (word >> 22) == 0b11_0101_0100 {
        // Safe hints: NOP, CSDB, BTI (none/c/j/jc), PACI{A,B}{Z,SP}, AUTI{A,B}{Z,SP}, XPACLRI
        if matches!(
            word,
            0xD503_201F // nop
            | 0xD503_229F // csdb
            | 0xD503_241F // bti
            | 0xD503_245F // bti c
            | 0xD503_249F // bti j
            | 0xD503_24DF // bti jc
            | 0xD503_231F // paciaz
            | 0xD503_233F // paciasp
            | 0xD503_235F // pacibz
            | 0xD503_237F // pacibsp
            | 0xD503_239F // autiaz
            | 0xD503_23BF // autiasp
            | 0xD503_23DF // autibz
            | 0xD503_23FF // autibsp
            | 0xD503_20FF // xpaclri
        ) {
            return Decoded::ok(Kind::Fall, Eff::NoGp, None, false);
        }
        // Memory barriers: DMB / DSB / ISB (`0xD503_309F` / `0xD503_30BF` / `0xD503_30DF` with CRm)
        if (word & 0xFFFF_F09F) == 0xD503_309F {
            let op2 = (word >> 5) & 7;
            if matches!(op2, 0b100..=0b110) {
                return Decoded::ok(Kind::Fall, Eff::NoGp, None, false);
            }
        }
        // `mrs xt, nzcv` (`0xD53B_4200 | rt`)
        if (word & 0xFFFF_FFE0) == 0xD53B_4200 {
            let rt = (word & 31) as u8;
            return if rt == 31 {
                Decoded::ok(Kind::Fall, Eff::NoGp, None, false)
            } else {
                Decoded::ok(
                    Kind::Fall,
                    Eff::Write {
                        dst: rt,
                        is64: true,
                        dst_sp: false,
                    },
                    None,
                    false,
                )
            };
        }
        // `msr nzcv, xt` (`0xD51B_4200 | rt`)
        if (word & 0xFFFF_FFE0) == 0xD51B_4200 {
            return Decoded::ok(Kind::Fall, Eff::NoGp, None, true);
        }
        return Decoded::forbidden("forbidden system instruction (mrs/msr/sys/dc/ic)");
    }

    Decoded::forbidden("unrecognized branch/system instruction")
}

/// Decode Loads and Stores (`bits[27] == 1 && bits[25] == 0`).
fn decode_ldst(word: u32, pos: usize) -> Decoded {
    let op0 = (word >> 28) & 0xf;
    let op1 = (word >> 26) & 1;
    let op2 = (word >> 23) & 3;
    let op3 = (word >> 16) & 0x3f;
    let op4 = (word >> 10) & 3;
    let rn = ((word >> 5) & 31) as u8;
    let rt = (word & 31) as u8;

    // 1. Load/Store Exclusive & Ordered + CAS (`op0 & 0b0011 == 0b0000`, `op1 == 0`)
    if (op0 & 0b0011) == 0 && op1 == 0 {
        let size = ((word >> 30) & 3) as u8;
        let width = 1u8 << size;
        let o2 = (word >> 23) & 1;
        let l = (word >> 22) & 1;
        let o1 = (word >> 21) & 1;
        let o0 = (word >> 15) & 1;
        let rs = ((word >> 16) & 31) as u8;
        let rt2 = ((word >> 10) & 31) as u8;
        let addr = MemAddr::BaseDisp {
            base: rn,
            disp: 0,
            writeback: Writeback::None,
        };
        // LDAR / LDARB / LDARH (`o2=1, l=1, o1=0, rs=31, o0=1, rt2=31`)
        // LDAXR / LDAXRB / LDAXRH (`o2=0, l=1, o1=0, rs=31, o0=1, rt2=31`)
        // LDXR / LDXRB / LDXRH (`o2=0, l=1, o1=0, rs=31, o0=0, rt2=31`)
        if l == 1 && o1 == 0 && rs == 31 && rt2 == 31 {
            let mem = MemOp {
                addr,
                width,
                writes: false,
                pair64: false,
            };
            let eff = if rt == 31 {
                Eff::NoGp
            } else {
                Eff::LoadGp {
                    dst: rt,
                    width,
                    signed: false,
                    is64: width == 8,
                }
            };
            return Decoded::ok(Kind::Fall, eff, Some(mem), false);
        }
        // STLR / STLRB / STLRH (`o2=1, l=0, o1=0, rs=31, o0=1, rt2=31`)
        if o2 == 1 && l == 0 && o1 == 0 && rs == 31 && o0 == 1 && rt2 == 31 {
            let mem = MemOp {
                addr,
                width,
                writes: true,
                pair64: false,
            };
            let eff = if width == 8 {
                Eff::StoreGp64 { src: rt }
            } else {
                Eff::NoGp
            };
            return Decoded::ok(Kind::Fall, eff, Some(mem), false);
        }
        // STLXR / STXR (`o2=0, l=0, o1=0, rt2=31`)
        if o2 == 0 && l == 0 && o1 == 0 && rt2 == 31 {
            let mem = MemOp {
                addr,
                width,
                writes: true,
                pair64: false,
            };
            return Decoded::ok(Kind::Fall, Eff::StoreExcl { status: rs }, Some(mem), false);
        }
        // CAS / CASA / CASL / CASAL (`o2=1, o1=1, rt2=31`, `l` = acquire, `o0` = release)
        if o2 == 1 && o1 == 1 && rt2 == 31 {
            let mem = MemOp {
                addr,
                width,
                writes: true,
                pair64: false,
            };
            let eff = if rs == 31 {
                Eff::NoGp
            } else {
                Eff::Write {
                    dst: rs,
                    is64: width == 8,
                    dst_sp: false,
                }
            };
            return Decoded::ok(Kind::Fall, eff, Some(mem), false);
        }
        return Decoded::forbidden("unallowed load/store exclusive or ordered form");
    }

    // 2. Advanced SIMD load/store single structure (`LD1R` — Cranelift `VecLoadReplicate`)
    // `0 Q 001101 0 1 0 00000 110 S size Rn Rt`
    if (word & 0xBFFF_E000) == 0x0D40_C000 {
        let size = (word >> 10) & 3;
        let width = 1u8 << size; // 1, 2, 4, or 8 bytes read
        let mem = MemOp {
            addr: MemAddr::BaseDisp {
                base: rn,
                disp: 0,
                writeback: Writeback::None,
            },
            width,
            writes: false,
            pair64: false,
        };
        return Decoded::ok(Kind::Fall, Eff::NoGp, Some(mem), false);
    }

    // 3. Load Register (literal, PC-relative): `opc 011 V 00 imm19 Rt`
    if (op0 & 0b0011) == 0b0001 && op2 == 0 {
        let opc = (word >> 30) & 3;
        let v = op1 != 0;
        let off = sext((word >> 5) & 0x7ffff, 19) * 4;
        let target = (pos as i64).wrapping_add(off);
        let addr = MemAddr::Literal { target };
        if v {
            let width = match opc {
                0b00 => 4,
                0b01 => 8,
                0b10 => 16,
                _ => return Decoded::forbidden("unallocated FP literal load"),
            };
            let mem = MemOp {
                addr,
                width,
                writes: false,
                pair64: false,
            };
            return Decoded::ok(Kind::Fall, Eff::NoGp, Some(mem), false);
        } else {
            let (width, signed, is64) = match opc {
                0b00 => (4, false, false), // LDR Wt
                0b01 => (8, false, true),  // LDR Xt
                0b10 => (4, true, true),   // LDRSW Xt
                _ => return Decoded::forbidden("PRFM literal not allowed"),
            };
            let mem = MemOp {
                addr,
                width,
                writes: false,
                pair64: false,
            };
            let eff = if rt == 31 {
                Eff::NoGp
            } else {
                Eff::LoadGp {
                    dst: rt,
                    width,
                    signed,
                    is64,
                }
            };
            return Decoded::ok(Kind::Fall, eff, Some(mem), false);
        }
    }

    // 4. Load/Store Register Pair (`LDP` / `STP` / `LDPSW`): `opc 101 V mode L imm7 Rt2 Rn Rt`
    if (op0 & 0b0011) == 0b0010 {
        let opc = (word >> 30) & 3;
        let v = op1 != 0;
        let is_load = ((word >> 22) & 1) != 0;
        let writeback = match op2 {
            0b01 => Writeback::Post,
            0b10 => Writeback::None,
            0b11 => Writeback::Pre,
            _ => return Decoded::forbidden("non-temporal LDNP/STNP not allowed"),
        };
        let rt2 = ((word >> 10) & 31) as u8;
        let simm7 = sext((word >> 15) & 0x7f, 7);
        if v {
            let elem = match opc {
                0b00 => 4,
                0b01 => 8,
                0b10 => 16,
                _ => return Decoded::forbidden("unallocated FP pair load/store"),
            };
            let disp = simm7 * i64::from(elem);
            let mem = MemOp {
                addr: MemAddr::BaseDisp {
                    base: rn,
                    disp,
                    writeback,
                },
                width: elem * 2,
                writes: !is_load,
                pair64: false,
            };
            return Decoded::ok(Kind::Fall, Eff::NoGp, Some(mem), false);
        } else {
            let (elem, is64) = match (opc, is_load) {
                (0b00, _) => (4, false),
                (0b01, true) => (4, true), // LDPSW
                (0b10, _) => (8, true),
                _ => return Decoded::forbidden("unallocated GP pair load/store"),
            };
            let disp = simm7 * i64::from(elem);
            let mem = MemOp {
                addr: MemAddr::BaseDisp {
                    base: rn,
                    disp,
                    writeback,
                },
                width: elem * 2,
                writes: !is_load,
                pair64: elem == 8,
            };
            let eff = match (is_load, elem == 8) {
                (true, true) => Eff::LoadPair64 { rt, rt2 },
                (true, false) => Eff::WritePair { rt, rt2, is64 },
                (false, true) => Eff::StorePair64 { rt, rt2 },
                (false, false) => Eff::NoGp,
            };
            return Decoded::ok(Kind::Fall, eff, Some(mem), false);
        }
    }

    // 5. Load/Store Register (unscaled, pre/post-index, unsigned offset, register offset, LSE atomics)
    if (op0 & 0b0011) == 0b0011 {
        let size = ((word >> 30) & 3) as u8;
        let v = op1 != 0;
        let opc = (word >> 22) & 3;

        // LSE Atomic memory operations (`bits[29:24] = 111000`, `V=0`, `bit[24]=0`, `bit[21]=1`,
        // `bits[11:10]=00`): LDADD/LDCLR/LDEOR/LDSET/LDSMAX/LDSMIN/LDUMAX/LDUMIN/SWP.
        if !v && (op2 & 2) == 0 && (op3 & 0x20) != 0 && op4 == 0b00 {
            let o3 = (word >> 15) & 1;
            let opc_atom = (word >> 12) & 7;
            // Allowed: LDADD/LDCLR/LDEOR/LDSET/LDSMAX/LDSMIN/LDUMAX/LDUMIN (`o3=0, opc=0..=7`)
            // and SWP (`o3=1, opc=0`).
            if o3 == 0 || opc_atom == 0 {
                let width = 1u8 << size;
                let mem = MemOp {
                    addr: MemAddr::BaseDisp {
                        base: rn,
                        disp: 0,
                        writeback: Writeback::None,
                    },
                    width,
                    writes: true,
                    pair64: false,
                };
                let eff = if rt == 31 {
                    Eff::NoGp
                } else {
                    Eff::Write {
                        dst: rt,
                        is64: width == 8,
                        dst_sp: false,
                    }
                };
                return Decoded::ok(Kind::Fall, eff, Some(mem), false);
            }
            return Decoded::forbidden("unallowed atomic memory op");
        }

        // Regular single-register Load/Store: compute `(width, is_load, signed, is64_dst)`.
        let (width, is_load, signed, is64_dst): (u8, bool, bool, bool) = if v {
            match (size, opc) {
                (0b00, 0b00) => (1, false, false, false),  // STR Bt
                (0b00, 0b01) => (1, true, false, false),   // LDR Bt
                (0b00, 0b10) => (16, false, false, false), // STR Qt
                (0b00, 0b11) => (16, true, false, false),  // LDR Qt
                (0b01, 0b00) => (2, false, false, false),  // STR Ht
                (0b01, 0b01) => (2, true, false, false),   // LDR Ht
                (0b10, 0b00) => (4, false, false, false),  // STR St
                (0b10, 0b01) => (4, true, false, false),   // LDR St
                (0b11, 0b00) => (8, false, false, false),  // STR Dt
                (0b11, 0b01) => (8, true, false, false),   // LDR Dt
                _ => return Decoded::forbidden("unallocated FP load/store size/opc"),
            }
        } else {
            match (size, opc) {
                (0b00, 0b00) => (1, false, false, false), // STRB
                (0b00, 0b01) => (1, true, false, false),  // LDRB
                (0b00, 0b10) => (1, true, true, true),    // LDRSB X
                (0b00, 0b11) => (1, true, true, false),   // LDRSB W
                (0b01, 0b00) => (2, false, false, false), // STRH
                (0b01, 0b01) => (2, true, false, false),  // LDRH
                (0b01, 0b10) => (2, true, true, true),    // LDRSH X
                (0b01, 0b11) => (2, true, true, false),   // LDRSH W
                (0b10, 0b00) => (4, false, false, false), // STR W
                (0b10, 0b01) => (4, true, false, false),  // LDR W
                (0b10, 0b10) => (4, true, true, true),    // LDRSW X
                (0b11, 0b00) => (8, false, false, false), // STR X
                (0b11, 0b01) => (8, true, false, true),   // LDR X
                _ => return Decoded::forbidden("unallocated GP load/store or PRFM"),
            }
        };

        // Addressing mode from `bits[24:23]` (`op2`):
        let addr = if op2 == 0b10 || op2 == 0b11 {
            // Unsigned scaled immediate (`bits[24] == 1`): `[rn, #uimm12 * width]`
            let uimm12 = u64::from((word >> 10) & 0xfff);
            let disp = (uimm12 * u64::from(width)) as i64;
            MemAddr::BaseDisp {
                base: rn,
                disp,
                writeback: Writeback::None,
            }
        } else if op2 == 0b00 || op2 == 0b01 {
            // Bit 24 == 0: unscaled/pre/post imm9 (`bit21 == 0`) OR register offset (`bit21 == 1, op4 == 10`)
            if (word >> 21) & 1 == 0 {
                let simm9 = sext((word >> 12) & 0x1ff, 9);
                let writeback = match op4 {
                    0b00 => Writeback::None, // LDUR/STUR
                    0b01 => Writeback::Post, // [rn], #simm9
                    0b11 => Writeback::Pre,  // [rn, #simm9]!
                    _ => return Decoded::forbidden("unprivileged LDTR/STTR not allowed"),
                };
                MemAddr::BaseDisp {
                    base: rn,
                    disp: simm9,
                    writeback,
                }
            } else if op4 == 0b10 {
                let rm = ((word >> 16) & 31) as u8;
                let opt = ((word >> 13) & 7) as u8;
                let extend = match opt {
                    0b010 => Extend::Uxtw,
                    0b011 => Extend::Uxtx, // LSL
                    0b110 => Extend::Sxtw,
                    0b111 => Extend::Sxtx,
                    _ => return Decoded::forbidden("reserved register-offset extend mode"),
                };
                let s = ((word >> 12) & 1) != 0;
                let shift = if s { width.trailing_zeros() as u8 } else { 0 };
                MemAddr::RegIndex {
                    base: rn,
                    index: rm,
                    extend,
                    shift,
                }
            } else {
                return Decoded::forbidden("unallocated load/store sub-encoding");
            }
        } else {
            return Decoded::forbidden("unallocated load/store mode");
        };

        let mem = MemOp {
            addr,
            width,
            writes: !is_load,
            pair64: false,
        };
        let eff = if v {
            Eff::NoGp
        } else if is_load {
            if rt == 31 {
                Eff::NoGp
            } else {
                Eff::LoadGp {
                    dst: rt,
                    width,
                    signed,
                    is64: is64_dst,
                }
            }
        } else if width == 8 {
            Eff::StoreGp64 { src: rt }
        } else {
            Eff::NoGp
        };
        return Decoded::ok(Kind::Fall, eff, Some(mem), false);
    }

    Decoded::forbidden("unrecognized load/store encoding")
}

/// Decode Data Processing — Register (`bits[27:25] == 0b101`).
fn decode_dp_reg(word: u32) -> Decoded {
    let sf = (word >> 31) != 0;
    let op0 = (word >> 30) & 1;
    let op1 = (word >> 28) & 1;
    let op2 = (word >> 21) & 0xf;
    let rd = (word & 31) as u8;
    let rn = ((word >> 5) & 31) as u8;
    let rm = ((word >> 16) & 31) as u8;

    // 1. Logical (shifted register): `op1 == 0, op2 < 8`
    if op1 == 0 && (op2 & 0b1000) == 0 {
        let opc = (word >> 29) & 3;
        let shift = match (word >> 22) & 3 {
            0b00 => Shift::Lsl,
            0b01 => Shift::Lsr,
            0b10 => Shift::Asr,
            _ => Shift::Ror,
        };
        let invert_m = ((word >> 21) & 1) != 0;
        let amount = ((word >> 10) & 0x3f) as u8;
        if !sf && amount >= 32 {
            return Decoded::forbidden("reserved 32-bit logical shift >= 32");
        }
        let (op, sets_flags) = match opc {
            0b00 => (LogicOp::And, false),
            0b01 => (LogicOp::Orr, false),
            0b10 => (LogicOp::Eor, false),
            _ => (LogicOp::And, true),
        };
        // Recognize canonical register move `orr rd, xzr, rm` (`shift=0, amount=0, !invert_m`)
        if op == LogicOp::Orr && !sets_flags && !invert_m && rn == 31 && amount == 0 {
            return if rd == 31 {
                Decoded::ok(Kind::Fall, Eff::NoGp, None, false)
            } else {
                Decoded::ok(
                    Kind::Fall,
                    Eff::MovReg {
                        dst: rd,
                        src: rm,
                        is64: sf,
                        dst_sp: false,
                        src_sp: false,
                    },
                    None,
                    false,
                )
            };
        }
        return Decoded::ok(
            Kind::Fall,
            Eff::LogicReg {
                dst: rd,
                rn,
                rm,
                shift,
                amount,
                op,
                invert_m,
                is64: sf,
                sets_flags,
            },
            None,
            sets_flags,
        );
    }

    // 2. Add/subtract (shifted register): `op1 == 0, op2 & 0b1001 == 0b1000`
    if op1 == 0 && (op2 & 0b1001) == 0b1000 {
        let is_sub = ((word >> 30) & 1) != 0;
        let sets_flags = ((word >> 29) & 1) != 0;
        let shift = match (word >> 22) & 3 {
            0b00 => Shift::Lsl,
            0b01 => Shift::Lsr,
            0b10 => Shift::Asr,
            _ => return Decoded::forbidden("reserved shift=11 in ADD/SUB shifted register"),
        };
        let amount = ((word >> 10) & 0x3f) as u8;
        if !sf && amount >= 32 {
            return Decoded::forbidden("reserved 32-bit ADD/SUB shift >= 32");
        }
        return Decoded::ok(
            Kind::Fall,
            Eff::AddSubReg {
                dst: rd,
                rn,
                rm,
                shift,
                amount,
                is_sub,
                is64: sf,
                sets_flags,
            },
            None,
            sets_flags,
        );
    }

    // 3. Add/subtract (extended register): `op1 == 0, op2 == 0b1001`
    if op1 == 0 && op2 == 0b1001 {
        let is_sub = ((word >> 30) & 1) != 0;
        let sets_flags = ((word >> 29) & 1) != 0;
        let extend = Extend::from_option(((word >> 13) & 7) as u8);
        let shift = ((word >> 10) & 7) as u8;
        if shift > 4 {
            return Decoded::forbidden("reserved shift > 4 in ADD/SUB extended register");
        }
        return Decoded::ok(
            Kind::Fall,
            Eff::AddSubExt {
                dst: rd,
                rn,
                rm,
                extend,
                shift,
                is_sub,
                is64: sf,
                sets_flags,
            },
            None,
            sets_flags,
        );
    }

    // 4. Add/subtract (with carry): ADC/ADCS/SBC/SBCS (`op1 == 1, op2 == 0b0000`, `bits[15:10] == 0`)
    if op1 == 1 && op2 == 0b0000 && ((word >> 10) & 0x3f) == 0 {
        let sets_flags = ((word >> 29) & 1) != 0;
        let eff = if rd == 31 {
            Eff::NoGp
        } else {
            Eff::Write {
                dst: rd,
                is64: sf,
                dst_sp: false,
            }
        };
        return Decoded::ok(Kind::Fall, eff, None, sets_flags);
    }

    // 5. Conditional compare (register/immediate): CCMN/CCMP (`op1 == 1, op2 == 0b0010`)
    if op1 == 1 && op2 == 0b0010 && ((word >> 29) & 1) == 1 && ((word >> 10) & 1) == 0 {
        return Decoded::ok(Kind::Fall, Eff::NoGp, None, true);
    }

    // 6. Conditional select: CSEL / CSINC / CSINV / CSNEG (`op1 == 1, op2 == 0b0100`, `S == 0`)
    if op1 == 1 && op2 == 0b0100 && ((word >> 29) & 1) == 0 {
        let cond = Cond::from_u8(((word >> 12) & 0xf) as u8);
        let op2_csel = (word >> 10) & 3;
        if rd == 31 {
            return Decoded::ok(Kind::Fall, Eff::NoGp, None, false);
        }
        if op0 == 0 && op2_csel == 0b00 {
            return Decoded::ok(
                Kind::Fall,
                Eff::Csel {
                    dst: rd,
                    rn,
                    rm,
                    cond,
                    is64: sf,
                },
                None,
                false,
            );
        }
        if op0 == 0 && op2_csel == 0b01 && rn == 31 && rm == 31 {
            // `cset rd, cond` (`csinc rd, xzr, xzr, inv(cond)`) -> 1 iff `inv(raw_cond)` holds
            return Decoded::ok(
                Kind::Fall,
                Eff::Cset {
                    dst: rd,
                    cond: cond.invert(),
                },
                None,
                false,
            );
        }
        if op2_csel == 0b00 || op2_csel == 0b01 {
            return Decoded::ok(
                Kind::Fall,
                Eff::Write {
                    dst: rd,
                    is64: sf,
                    dst_sp: false,
                },
                None,
                false,
            );
        }
        return Decoded::forbidden("unallocated conditional select");
    }

    // 7. Data-processing (2 source): UDIV/SDIV/LSLV/LSRV/ASRV/RORV (`op1 == 1, op0 == 0, op2 == 0b0110`)
    if op1 == 1 && op0 == 0 && op2 == 0b0110 && ((word >> 29) & 1) == 0 {
        let opcode = (word >> 10) & 0x3f;
        if matches!(opcode, 0b000010 | 0b000011 | 0b001000..=0b001011) {
            let eff = if rd == 31 {
                Eff::NoGp
            } else {
                Eff::Write {
                    dst: rd,
                    is64: sf,
                    dst_sp: false,
                }
            };
            return Decoded::ok(Kind::Fall, eff, None, false);
        }
        return Decoded::forbidden("unallowed data-processing 2-source op");
    }

    // 8. Data-processing (1 source): RBIT/REV16/REV32/REV/CLZ/CLS/CTZ (`op1 == 1, op0 == 1, op2 == 0b0110`)
    if op1 == 1 && op0 == 1 && op2 == 0b0110 && ((word >> 29) & 1) == 0 {
        let opcode2 = (word >> 16) & 0x1f;
        let opcode = (word >> 10) & 0x3f;
        if opcode2 == 0 && matches!(opcode, 0b000000..=0b000111) {
            let eff = if rd == 31 {
                Eff::NoGp
            } else {
                Eff::Write {
                    dst: rd,
                    is64: sf,
                    dst_sp: false,
                }
            };
            return Decoded::ok(Kind::Fall, eff, None, false);
        }
        return Decoded::forbidden("unallowed data-processing 1-source op");
    }

    // 9. Data-processing (3 source): MADD/MSUB/SMADDL/SMSUBL/SMULH/UMADDL/UMSUBL/UMULH (`op1 == 1, op2 >= 8`)
    if op1 == 1 && (op2 & 0b1000) != 0 && ((word >> 29) & 3) == 0 {
        let eff = if rd == 31 {
            Eff::NoGp
        } else {
            Eff::Write {
                dst: rd,
                is64: sf,
                dst_sp: false,
            }
        };
        return Decoded::ok(Kind::Fall, eff, None, false);
    }

    Decoded::forbidden("unrecognized data-processing register instruction")
}

/// Decode Scalar Floating-Point and Advanced SIMD (`bits[27:25] == 0b111`).
/// None of these touch memory. The ONLY ones that touch GP registers or NZCV flags are:
/// - `UMOV` / `SMOV` (SIMD element -> GP)
/// - `FMOV` (FP -> GP) and `FCVT*` (FP -> GP int)
/// - `FCMP` / `FCMPE` / `FCCMP` / `FCCMPE` (sets NZCV flags)
fn decode_fp_simd(word: u32) -> Decoded {
    let rd = (word & 31) as u8;

    // 1. Advanced SIMD copy: `UMOV` (`0 Q 001110000 imm5 0 0111 1 Rn Rd`) and
    //    `SMOV` (`0 Q 001110000 imm5 0 0101 1 Rn Rd`).
    //    Bits [15:10]: `0_0111_1` (`0x3C00`) for UMOV, `0_0101_1` (`0x2C00`) for SMOV.
    if (word & 0xBFE0_EC00) == 0x0E00_2C00 {
        let op = (word >> 11) & 0xf;
        let q = ((word >> 30) & 1) != 0;
        let imm5 = (word >> 16) & 0x1f;
        if op == 0b0111 {
            // UMOV: lane width from lowest set bit of imm5
            let bytes = match imm5.trailing_zeros() {
                0 => 1,
                1 => 2,
                2 => 4,
                3 => 8,
                _ => return Decoded::forbidden("reserved UMOV imm5"),
            };
            let eff = if rd == 31 {
                Eff::NoGp
            } else {
                Eff::Umov { dst: rd, bytes }
            };
            return Decoded::ok(Kind::Fall, eff, None, false);
        }
        if op == 0b0101 {
            // SMOV: sign-extended element into Wd (q=0) or Xd (q=1)
            let eff = if rd == 31 {
                Eff::NoGp
            } else {
                Eff::Write {
                    dst: rd,
                    is64: q,
                    dst_sp: false,
                }
            };
            return Decoded::ok(Kind::Fall, eff, None, false);
        }
    }

    // 2a. Conversion between FP and fixed-point (`sf 0 0 11110 ftype 0 rmode opcode scale Rn Rd`).
    if (word & 0x7F20_0000) == 0x1E00_0000 {
        let sf = (word >> 31) != 0;
        let opcode = (word >> 16) & 7;
        return match opcode {
            0b000 | 0b001 => {
                // FCVTZS / FCVTZU (fixed-point, FP -> GP)
                let eff = if rd == 31 {
                    Eff::NoGp
                } else {
                    Eff::Write {
                        dst: rd,
                        is64: sf,
                        dst_sp: false,
                    }
                };
                Decoded::ok(Kind::Fall, eff, None, false)
            }
            0b010 | 0b011 => {
                // SCVTF / UCVTF (fixed-point, GP -> FP)
                Decoded::ok(Kind::Fall, Eff::NoGp, None, false)
            }
            _ => Decoded::forbidden("unrecognized FP fixed-point conversion"),
        };
    }

    // 2b. Conversion between FP and integer (`sf 0 S 11110 ftype 1 rmode opcode 000000 Rn Rd`, `S=0`)
    if (word & 0x7F20_FC00) == 0x1E20_0000 {
        let sf = (word >> 31) != 0;
        let rmode = (word >> 19) & 3;
        let opcode = (word >> 16) & 7;
        // FP -> GP:
        //   - opcode `000`/`001` (FCVTNS/U, FCVTPS/U, FCVTMS/U, FCVTZS/U)
        //   - opcode `100`/`101` (FCVTAS/U, rmode=00)
        //   - opcode `110` (FMOV GP <- FP: rmode=00/01; FJCVTZS: rmode=11, also writes NZCV)
        let writes_gp = matches!(opcode, 0b000 | 0b001 | 0b100 | 0b101 | 0b110);
        if writes_gp {
            let writes_flags = opcode == 0b110 && rmode == 0b11;
            let eff = if rd == 31 {
                Eff::NoGp
            } else {
                Eff::Write {
                    dst: rd,
                    is64: sf,
                    dst_sp: false,
                }
            };
            return Decoded::ok(Kind::Fall, eff, None, writes_flags);
        }
        // Int -> FP (`SCVTF`/`UCVTF` opcode `010`/`011`, `FMOV FP <- GP` opcode `111`): no GP write.
        return Decoded::ok(Kind::Fall, Eff::NoGp, None, false);
    }

    // 3. Floating-point compare: `FCMP`/`FCMPE` (`000 11110 ftype 1 Rm 00 1000 Rn op2`)
    //    and `FCCMP`/`FCCMPE` (`000 11110 ftype 1 Rm cond 01 Rn op nzcv`).
    if (word & 0xFF20_FC00) == 0x1E20_2000 || (word & 0xFF20_0C00) == 0x1E20_0400 {
        return Decoded::ok(Kind::Fall, Eff::NoGp, None, true);
    }

    // 4. All other Scalar FP (`0x1E20_...` / `0x1F00_...`) and Advanced SIMD (`0x0E..` / `0x2E..` /
    //    `0x4E..` / `0x6E..` / `0x0F..` / `0x2F..` / `0x4F..` / `0x6F..` / `0x5E..` / `0x7E..` /
    //    `0x5F..` / `0x7F..`) pure register-to-register ops: no memory, no GP writes, no flags.
    let top8 = word >> 24;
    let is_simd_or_fp = matches!(
        top8,
        0x0E | 0x0F
            | 0x1E
            | 0x1F
            | 0x2E
            | 0x2F
            | 0x4E
            | 0x4F
            | 0x5E
            | 0x5F
            | 0x6E
            | 0x6F
            | 0x7E
            | 0x7F
    );
    if is_simd_or_fp {
        return Decoded::ok(Kind::Fall, Eff::NoGp, None, false);
    }

    Decoded::forbidden("unrecognized FP/SIMD instruction")
}

// ---------------------------------------------------------------------------
// Abstract state, CFG, propose/verify, and confinement policy
// ---------------------------------------------------------------------------

/// Cross-block affine identity carried in `State::copies` (`reg[r] == reg[base] + disp` or
/// `reg[r] == slot[off] + disp`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum CopyOf {
    Reg(u8, i32),
    Slot(i16, i32),
}

/// Intersect sorted deduplicated `dst` with sorted `other` in place; returns `true` iff `dst`
/// shrunk.
#[inline]
fn intersect_sorted<T: Ord + Copy>(dst: &mut Vec<T>, other: &[T]) -> bool {
    if dst.is_empty() {
        return false;
    }
    if other.is_empty() {
        dst.clear();
        return true;
    }
    let (mut i, mut j, mut w) = (0usize, 0usize, 0usize);
    let dlen = dst.len();
    let olen = other.len();
    while i < dlen && j < olen {
        match dst[i].cmp(&other[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                dst[w] = dst[i];
                w += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let shrunk = w != dlen;
    dst.truncate(w);
    shrunk
}

/// True iff every element of sorted `sub` appears in sorted `sup`.
#[inline]
fn is_superset_sorted<T: Ord>(sup: &[T], sub: &[T]) -> bool {
    if sub.is_empty() {
        return true;
    }
    if sup.len() < sub.len() {
        return false;
    }
    let (mut i, mut j) = (0usize, 0usize);
    while i < sup.len() && j < sub.len() {
        match sup[i].cmp(&sub[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Greater => return false,
        }
    }
    j == sub.len()
}

/// Borrowed view of an outgoing edge's abstract state, allowing `CondBr` (which only refines
/// `regs`/`checked`) and `IndirectJmp` jump tables (which share one state across all `n` targets)
/// to emit edges with zero `Vec` copies or heap allocations (#3460).
#[derive(Clone, Copy)]
struct StateView<'a> {
    regs: &'a [Fact; 32],
    slots: &'a [Slot],
    checked: bool,
    copy_regs: u32,
    copies: &'a [(u8, CopyOf)],
    slot_copies: &'a [(i16, i16, i32)],
}

impl StateView<'_> {
    fn to_state(self) -> State {
        State {
            regs: *self.regs,
            slots: self.slots.to_vec(),
            checked: self.checked,
            copy_regs: self.copy_regs,
            copies: self.copies.to_vec(),
            slot_copies: self.slot_copies.to_vec(),
        }
    }

    /// True iff every fact promised by `target` is implied by `self`.
    fn implies(self, target: &State) -> bool {
        if target.checked && !self.checked {
            return false;
        }
        if (target.copy_regs & !self.copy_regs) != 0 {
            return false;
        }
        for r in 0..32 {
            if self.regs[r].meet(target.regs[r]) != target.regs[r] {
                return false;
            }
        }
        // Both `self.slots` and `target.slots` are strictly sorted by `off`: O(N + M) merge scan.
        let mut i = 0usize;
        for ts in &target.slots {
            while i < self.slots.len() && self.slots[i].off < ts.off {
                i += 1;
            }
            let sf = if i < self.slots.len() && self.slots[i].off == ts.off {
                i += 1;
                self.slots[i - 1].fact
            } else {
                Fact::Unknown
            };
            if sf.meet(ts.fact) != ts.fact {
                return false;
            }
        }
        if !is_superset_sorted(self.copies, &target.copies) {
            return false;
        }
        if !is_superset_sorted(self.slot_copies, &target.slot_copies) {
            return false;
        }
        true
    }
}

/// Abstract state at a program point: 32 registers (`0..=30` = `x0..=x30`, `31` = `sp`), sorted
/// tracked 8-byte spill slots, I5 stack-check dominance flag, and sorted cross-block affine copies.
#[derive(Clone, PartialEq, Eq)]
struct State {
    regs: [Fact; 32],
    slots: Vec<Slot>,
    checked: bool,
    /// Exact bitmask of GP registers `r < 32` referenced by any entry in `copies` (as `dst` or
    /// `CopyOf::Reg(base, _)`), letting `set_reg` skip scanning `copies` in O(1) when clear.
    copy_regs: u32,
    /// Sorted, deduplicated cross-block affine register ties `(dst, CopyOf)`.
    copies: Vec<(u8, CopyOf)>,
    /// Sorted, deduplicated cross-block affine slot-to-slot ties `(dst, src, disp)` (`src < dst`),
    /// meaning `slot[dst] == slot[src] + disp`, mirroring `validate::x86::State::slot_copies`
    /// (#2788, #3400) so rematerialized `slot[src] + disp` matches a spilled reload of `slot[dst]`
    /// across block boundaries.
    slot_copies: Vec<(i16, i16, i32)>,
}

impl State {
    fn top() -> Self {
        Self {
            regs: [Fact::Unknown; 32],
            slots: Vec::new(),
            checked: false,
            copy_regs: 0,
            copies: Vec::new(),
            slot_copies: Vec::new(),
        }
    }

    #[inline]
    fn as_view(&self) -> StateView<'_> {
        StateView {
            regs: &self.regs,
            slots: &self.slots,
            checked: self.checked,
            copy_regs: self.copy_regs,
            copies: &self.copies,
            slot_copies: &self.slot_copies,
        }
    }

    /// Overwrite `self` with `other`, reusing existing `Vec` heap capacities across blocks.
    #[inline]
    fn copy_from(&mut self, other: &State) {
        self.regs = other.regs;
        self.checked = other.checked;
        self.copy_regs = other.copy_regs;
        self.slots.clear();
        self.slots.extend_from_slice(&other.slots);
        self.copies.clear();
        self.copies.extend_from_slice(&other.copies);
        self.slot_copies.clear();
        self.slot_copies.extend_from_slice(&other.slot_copies);
    }

    /// Entry state of an AArch64 guest function (`CallConv::Tail`, `Abi::Kernel`).
    fn entry(guest: &Guest, frame: Frame) -> Self {
        let mut s = Self::top();
        s.regs[reg::SP as usize] = Fact::Stack(Some(0));
        s.regs[reg::LR as usize] = Fact::RetAddr;
        for r in reg::CALLEE_SAVED {
            s.regs[r as usize] = Fact::Saved(r);
        }
        match guest.abi {
            Abi::Kernel { .. } => {
                // Cranelift aarch64 `CallConv::Tail` allocates params starting at `x2`.
                s.regs[reg::X2 as usize] = Fact::Vmctx;
                if let Some(n) = frame.sret_results {
                    s.regs[reg::X3 as usize] = Fact::ReturnArea(n);
                }
            }
            #[cfg(all(test, target_arch = "x86_64"))]
            Abi::Legacy => {
                s.regs[reg::X2 as usize] = Fact::Vmctx;
            }
        }
        s
    }

    #[inline]
    fn recompute_copy_regs(&mut self) {
        let mut mask = 0u32;
        for &(dr, c) in &self.copies {
            mask |= bit(dr);
            if let CopyOf::Reg(b, _) = c {
                mask |= bit(b);
            }
        }
        self.copy_regs = mask;
    }

    #[cfg(test)]
    #[inline]
    fn insert_copy(&mut self, entry: (u8, CopyOf)) {
        if let Err(pos) = self.copies.binary_search(&entry) {
            self.copies.insert(pos, entry);
            self.copy_regs |= bit(entry.0);
            if let CopyOf::Reg(b, _) = entry.1 {
                self.copy_regs |= bit(b);
            }
        }
    }

    #[cfg(test)]
    #[inline]
    fn insert_slot_copy(&mut self, entry: (i16, i16, i32)) {
        if let Err(pos) = self.slot_copies.binary_search(&entry) {
            self.slot_copies.insert(pos, entry);
        }
    }

    #[cfg(test)]
    #[inline]
    fn drop_reg_copies(&mut self, r: u8) {
        if (self.copy_regs & bit(r)) == 0 {
            return;
        }
        self.copies
            .retain(|&(dr, c)| dr != r && !matches!(c, CopyOf::Reg(b, _) if b == r));
        self.recompute_copy_regs();
    }

    #[inline]
    fn slot_get(&self, off: i64) -> Fact {
        match self.slots.binary_search_by_key(&off, |s| s.off) {
            Ok(i) => self.slots[i].fact,
            Err(_) => Fact::Unknown,
        }
    }

    #[inline]
    fn clobber_copies(&mut self, lo: i64, hi: i64) {
        if !self.copies.is_empty() {
            let before = self.copies.len();
            self.copies.retain(|&(_, c)| match c {
                CopyOf::Slot(o, _) => i64::from(o).saturating_add(8) <= lo || i64::from(o) >= hi,
                CopyOf::Reg(_, _) => true,
            });
            if self.copies.len() != before {
                self.recompute_copy_regs();
            }
        }
        if !self.slot_copies.is_empty() {
            self.slot_copies.retain(|&(d, s, _)| {
                (i64::from(d).saturating_add(8) <= lo || i64::from(d) >= hi)
                    && (i64::from(s).saturating_add(8) <= lo || i64::from(s) >= hi)
            });
        }
    }

    fn slot_write_8(&mut self, off: i64, fact: Fact) {
        let hi = off.saturating_add(8);
        self.clobber_copies(off, hi);
        // Fast path: aligned 8-byte overwrite of an existing non-overlapping slot updates in place.
        if let Ok(i) = self.slots.binary_search_by_key(&off, |s| s.off) {
            let left_clear = i == 0 || self.slots[i - 1].off.saturating_add(8) <= off;
            let right_clear = i + 1 == self.slots.len() || self.slots[i + 1].off >= hi;
            if left_clear && right_clear {
                if fact != Fact::Unknown {
                    self.slots[i].fact = fact;
                } else {
                    self.slots.remove(i);
                }
                return;
            }
        }
        self.clobber_slots(off, hi);
        if fact != Fact::Unknown {
            let pos = self.slots.partition_point(|s| s.off < off);
            self.slots.insert(pos, Slot { off, fact });
        }
    }

    #[inline]
    fn clobber_slots(&mut self, lo: i64, hi: i64) {
        if self.slots.is_empty() {
            return;
        }
        let start = self
            .slots
            .partition_point(|s| s.off.saturating_add(8) <= lo);
        let end = self.slots.partition_point(|s| s.off < hi);
        if start < end {
            self.slots.drain(start..end);
        }
    }

    fn clobber(&mut self, lo: i64, hi: i64) {
        self.clobber_slots(lo, hi);
        self.clobber_copies(lo, hi);
    }

    fn clear_slots(&mut self) {
        self.slots.clear();
        if !self.copies.is_empty() {
            let before = self.copies.len();
            self.copies.retain(|&(_, c)| matches!(c, CopyOf::Reg(_, _)));
            if self.copies.len() != before {
                self.recompute_copy_regs();
            }
        }
        self.slot_copies.clear();
    }

    fn clear_data_slots(&mut self) {
        self.slots
            .retain(|s| matches!(s.fact, Fact::Saved(_) | Fact::RetAddr));
        if !self.copies.is_empty() {
            let before = self.copies.len();
            self.copies.retain(|&(_, c)| matches!(c, CopyOf::Reg(_, _)));
            if self.copies.len() != before {
                self.recompute_copy_regs();
            }
        }
        self.slot_copies.clear();
    }

    /// In-place monotonic meet with `other` (with widening at loop headers). Zero heap
    /// allocations; returns `true` iff `self` strictly changed.
    fn meet_from(&mut self, other: StateView<'_>, widen_header: bool) -> bool {
        let mut changed = false;
        if self.checked && !other.checked {
            self.checked = false;
            changed = true;
        }
        let widen = |prev: Fact, next: Fact| -> Fact {
            if widen_header
                && next != prev
                && matches!(
                    next,
                    Fact::Bounded(_)
                        | Fact::Low32(_)
                        | Fact::Const(_)
                        | Fact::WinPtr(_)
                        | Fact::PagePtr(_)
                        | Fact::Confined { .. }
                        | Fact::DynLimit(_)
                        | Fact::DynConfined { .. }
                        | Fact::DynWinPtr(_)
                )
            {
                Fact::Unknown
            } else {
                next
            }
        };
        for r in 0..32 {
            let prev = self.regs[r];
            let f = widen(prev, prev.meet(other.regs[r]));
            if f != prev {
                self.regs[r] = f;
                changed = true;
            }
        }
        // Intersect sorted slots in place (zero allocations).
        let (mut i, mut j, mut w) = (0usize, 0usize, 0usize);
        let slen = self.slots.len();
        let olen = other.slots.len();
        while i < slen && j < olen {
            match self.slots[i].off.cmp(&other.slots[j].off) {
                std::cmp::Ordering::Less => {
                    changed = true;
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    let prev = self.slots[i].fact;
                    let f = widen(prev, prev.meet(other.slots[j].fact));
                    if f != prev {
                        changed = true;
                    }
                    if f != Fact::Unknown {
                        self.slots[w] = Slot {
                            off: self.slots[i].off,
                            fact: f,
                        };
                        w += 1;
                    } else {
                        changed = true;
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        if i < slen {
            changed = true;
        }
        self.slots.truncate(w);
        // Intersect sorted copies and slot-to-slot ties in place.
        if intersect_sorted(&mut self.copies, other.copies) {
            self.recompute_copy_regs();
            changed = true;
        }
        if intersect_sorted(&mut self.slot_copies, other.slot_copies) {
            changed = true;
        }
        changed
    }

    /// True iff every fact promised by `target` is implied by `self`.
    fn implies(&self, target: &State) -> bool {
        self.as_view().implies(target)
    }
}

/// Sparse bitmask-guarded `cset` predicate table stored inside [`TransferScratch`], replacing
/// a 5 KiB `[Option<(Cmp, Cond)>; 31]` stack array that was zero-initialized on every block (#3460).
#[derive(Default)]
struct CsetPreds {
    mask: u32,
    entries: Vec<(u8, Cmp, Cond)>,
}

impl CsetPreds {
    #[inline]
    fn clear(&mut self) {
        if self.mask != 0 {
            self.mask = 0;
            self.entries.clear();
        }
    }

    #[inline]
    fn get(&self, r: u8) -> Option<(Cmp, Cond)> {
        if r >= 31 || (self.mask & bit(r)) == 0 {
            return None;
        }
        self.entries
            .iter()
            .find(|&&(cr, _, _)| cr == r)
            .map(|&(_, cmp, cond)| (cmp, cond))
    }

    #[inline]
    fn drop_reg(&mut self, r: u8) {
        if r >= 31 || (self.mask & bit(r)) == 0 {
            return;
        }
        self.mask &= !bit(r);
        self.entries.retain(|&(cr, _, _)| cr != r);
    }

    #[inline]
    fn set(&mut self, r: u8, pred: Option<(Cmp, Cond)>) {
        if r >= 31 {
            return;
        }
        match pred {
            None => self.drop_reg(r),
            Some((cmp, cond)) => {
                if (self.mask & bit(r)) != 0 {
                    if let Some(slot) = self.entries.iter_mut().find(|(cr, _, _)| *cr == r) {
                        slot.1 = cmp;
                        slot.2 = cond;
                        return;
                    }
                }
                self.mask |= bit(r);
                self.entries.push((r, cmp, cond));
            }
        }
    }
}

/// Reusable scratch buffers carried across all basic blocks during `propose`, `propose_reentry`,
/// and `verify_cfg` (#3460).
struct TransferScratch {
    slot_vals: Vec<(i64, Sym)>,
    slot_id_buf: Vec<(u32, i16, i64)>,
    targets: Vec<usize>,
    cset_pred: CsetPreds,
    taken_regs: [Fact; 32],
    taken_checked: bool,
}

impl Default for TransferScratch {
    fn default() -> Self {
        Self {
            slot_vals: Vec::new(),
            slot_id_buf: Vec::new(),
            targets: Vec::new(),
            cset_pred: CsetPreds::default(),
            taken_regs: [Fact::Unknown; 32],
            taken_checked: false,
        }
    }
}

/// Compact (16-byte) zero-clone representation of a block's outgoing CFG edges. All edges borrow
/// `slots`/`copies`/`slot_copies` from the caller's `work_state`; `Cond` borrows refined taken
/// registers from `TransferScratch::taken_regs`, while unrefined branches use `TwoSame` with zero
/// register copying (#3460).
#[derive(Clone, Copy)]
enum OutKind {
    None,
    Single(u32),
    TwoSame(Option<u32>, Option<u32>),
    Cond {
        taken: Option<u32>,
        fall: Option<u32>,
    },
    /// Jump-table targets stored in `TransferScratch::targets`, all sharing `work_state`.
    Table,
}

/// Block-local symbolic value (`id + off`) for tying `cmp` operands to `csel` / branch refinements.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Sym {
    id: u32,
    off: i64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct CmpOpnd {
    fact: Fact,
    sym: Option<Sym>,
    konst: Option<u64>,
}

/// Last NZCV-setting comparison (`subs` / `cmp`).
#[derive(Clone, Copy, Debug)]
struct Cmp {
    lhs: CmpOpnd,
    rhs: CmpOpnd,
    is64: bool,
    /// When `subs rd, rn, rm` produced a result register `rd`, record `(rd, is_sub)` for `usub_sat`.
    result_reg: Option<u8>,
}

/// Function-wide context passed through CFG recovery, `propose`, and `verify`.
#[derive(Clone, Copy)]
struct Ctx<'a> {
    bytes: &'a [u8],
    relocs: &'a [Reloc],
    relocs_sorted: bool,
    guest: Guest<'a>,
    frame: Frame,
    reentry: Option<&'a [Slot]>,
}

impl<'a> Ctx<'a> {
    fn new(
        bytes: &'a [u8],
        relocs: &'a [Reloc],
        guest: Guest<'a>,
        frame: Frame,
        reentry: Option<&'a [Slot]>,
    ) -> Self {
        let relocs_sorted = relocs.windows(2).all(|w| w[0].at <= w[1].at);
        Self {
            bytes,
            relocs,
            relocs_sorted,
            guest,
            frame,
            reentry,
        }
    }

    fn call_reloc(&self, pos: usize) -> Option<&'a Reloc> {
        use cranelift_codegen::binemit::Reloc as R;
        if self.relocs_sorted {
            let start = self.relocs.partition_point(|r| (r.at as usize) < pos);
            for r in &self.relocs[start..] {
                if r.at as usize != pos {
                    break;
                }
                if r.kind == R::Arm64Call && r.addend == 0 {
                    return Some(r);
                }
            }
            None
        } else {
            self.relocs
                .iter()
                .find(|r| r.at as usize == pos && r.kind == R::Arm64Call && r.addend == 0)
        }
    }

    fn literal_callee(&self, target: usize) -> Option<Contract> {
        use cranelift_codegen::binemit::Reloc as R;
        if self.relocs_sorted {
            let start = self.relocs.partition_point(|r| (r.at as usize) < target);
            for r in &self.relocs[start..] {
                if r.at as usize != target {
                    break;
                }
                if r.kind == R::Abs8 && r.addend == 0 {
                    return r.callee;
                }
            }
            None
        } else {
            self.relocs
                .iter()
                .find(|r| r.at as usize == target && r.kind == R::Abs8 && r.addend == 0)
                .and_then(|r| r.callee)
        }
    }

    fn patched(&self, lo: usize, len: usize) -> bool {
        let hi = lo.saturating_add(len);
        if self.relocs_sorted {
            // Every relocation has length at most 8 bytes, so any overlapping relocation starts at
            // `r.at > lo - 8` and `r.at < hi`.
            let start = self
                .relocs
                .partition_point(|r| (r.at as usize) < lo.saturating_sub(8));
            for r in &self.relocs[start..] {
                let rlo = r.at as usize;
                if rlo >= hi {
                    break;
                }
                if rlo.saturating_add(r.len()) > lo {
                    return true;
                }
            }
            false
        } else {
            self.relocs.iter().any(|r| {
                let rlo = r.at as usize;
                let rhi = rlo.saturating_add(r.len());
                rlo < hi && lo < rhi
            })
        }
    }

    fn read_word(&self, pos: usize) -> Option<u32> {
        let b = self.bytes.get(pos..pos + 4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&self, pos: usize) -> Option<i32> {
        let b = self.bytes.get(pos..pos + 4)?;
        Some(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&self, pos: usize) -> Option<u64> {
        let b = self.bytes.get(pos..pos + 8)?;
        Some(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

/// Flat CSR recovered machine CFG: sorted block leader offsets, contiguous decoded instructions
/// indexed by `blk_offs`, and contiguous successor block indices indexed by `succ_offs` (#3460).
struct Cfg {
    leaders: Vec<usize>,
    insns: Vec<(usize, Decoded)>,
    blk_offs: Vec<u32>,
    succ_buf: Vec<usize>,
    succ_offs: Vec<u32>,
}

impl Cfg {
    #[inline]
    fn index_of(&self, off: usize) -> Option<usize> {
        self.leaders.binary_search(&off).ok()
    }

    #[inline]
    fn block(&self, bi: usize) -> &[(usize, Decoded)] {
        &self.insns[self.blk_offs[bi] as usize..self.blk_offs[bi + 1] as usize]
    }

    #[inline]
    fn succs(&self, bi: usize) -> &[usize] {
        &self.succ_buf[self.succ_offs[bi] as usize..self.succ_offs[bi + 1] as usize]
    }
}

#[inline]
fn bit_get(bits: &[u64], idx: usize) -> bool {
    (bits[idx / 64] & (1u64 << (idx % 64))) != 0
}

#[inline]
fn bit_set(bits: &mut [u64], idx: usize) {
    bits[idx / 64] |= 1u64 << (idx % 64);
}

/// Recover the machine CFG from entry `0` using fixed-width 4-byte decoding, following direct
/// branches and jump-table targets (`JTSequence`).
fn build_cfg(ctx: Ctx, findings: &mut Vec<Finding>) -> Cfg {
    let len = ctx.bytes.len();
    if len == 0 || !len.is_multiple_of(4) {
        findings.push(Finding {
            at: 0,
            why: format!("aarch64 code length {len} is empty or not 4-byte aligned"),
        });
        return Cfg {
            leaders: Vec::new(),
            insns: Vec::new(),
            blk_offs: vec![0],
            succ_buf: Vec::new(),
            succ_offs: vec![0],
        };
    }

    let nwords = len / 4;
    let bit_words = nwords.div_ceil(64);
    let mut leaders: Vec<usize> = vec![0];
    let mut jt_targets: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut visited_leaders = vec![0u64; bit_words];
    let mut visited_insns = vec![0u64; bit_words];
    let mut work = vec![0usize];
    bit_set(&mut visited_leaders, 0);

    let add_leader =
        |off: usize, leaders: &mut Vec<usize>, visited: &mut [u64], work: &mut Vec<usize>| {
            if off < len && off.is_multiple_of(4) && !bit_get(visited, off / 4) {
                bit_set(visited, off / 4);
                leaders.push(off);
                work.push(off);
            }
        };

    // Walk reachable straight-line runs to discover all direct branch and jump-table leaders.
    // Hoist the 2.5 KiB JTSequence scratch arrays outside the loop and clear only dirty slots.
    let mut reg_const: [Option<u64>; 32] = [None; 32];
    let mut reg_rip: [Option<usize>; 32] = [None; 32];
    let mut reg_tbl_entry: [Option<(usize, u32)>; 32] = [None; 32];
    let mut reg_tbl_target: [Option<(usize, u32)>; 32] = [None; 32];
    let mut jt_dirty: u32 = 0;

    while let Some(start) = work.pop() {
        let mut pos = start;
        // Track lightweight block-local state strictly for recognizing Cranelift's `JTSequence`:
        //   cmp w_idx, #n (or reg)
        //   b.hs default
        //   csel rtmp2, xzr, ridx, hs
        //   [csdb]
        //   adr rtmp1, #jt_off
        //   ldrsw rtmp2, [rtmp1, wtmp2, uxtw #2]
        //   add rtmp1, rtmp1, rtmp2
        //   br rtmp1
        let mut jt_bound: Option<u32> = None;
        let mut last_cmp_n: Option<u32> = None;
        while jt_dirty != 0 {
            let r = jt_dirty.trailing_zeros() as usize;
            jt_dirty &= jt_dirty - 1;
            reg_const[r] = None;
            reg_rip[r] = None;
            reg_tbl_entry[r] = None;
            reg_tbl_target[r] = None;
        }

        loop {
            if pos >= len {
                break;
            }
            let wi = pos / 4;
            if pos != start && bit_get(&visited_insns, wi) && jt_bound.is_none() {
                break;
            }
            bit_set(&mut visited_insns, wi);
            let Some(word) = ctx.read_word(pos) else {
                break;
            };
            let d = decode(word, pos);

            // Track JTSequence constants/ADR/LDRSW/ADD before moving on.
            match d.eff {
                Eff::MovConst { dst, val } => {
                    let c = u64::try_from(val).ok();
                    if c.is_some() || (jt_dirty & bit(dst)) != 0 {
                        reg_const[dst as usize] = c;
                        reg_rip[dst as usize] = None;
                        reg_tbl_entry[dst as usize] = None;
                        reg_tbl_target[dst as usize] = None;
                        if c.is_some() {
                            jt_dirty |= bit(dst);
                        } else {
                            jt_dirty &= !bit(dst);
                        }
                    }
                }
                Eff::MovK {
                    dst,
                    imm16,
                    shift,
                    is64,
                } => {
                    if let Some(old) = reg_const[dst as usize] {
                        let mask = !(0xffffu64 << shift);
                        let mut v = (old & mask) | (imm16 << shift);
                        if !is64 {
                            v &= 0xffff_ffff;
                        }
                        reg_const[dst as usize] = Some(v);
                    }
                }
                Eff::Adr { dst, target } => {
                    let r = usize::try_from(target).ok();
                    if r.is_some() || (jt_dirty & bit(dst)) != 0 {
                        reg_const[dst as usize] = None;
                        reg_rip[dst as usize] = r;
                        reg_tbl_entry[dst as usize] = None;
                        reg_tbl_target[dst as usize] = None;
                        if r.is_some() {
                            jt_dirty |= bit(dst);
                        } else {
                            jt_dirty &= !bit(dst);
                        }
                    }
                }
                Eff::AddSubImm {
                    dst,
                    imm,
                    is_sub: true,
                    sets_flags: true,
                    ..
                } => {
                    if dst == 31 {
                        last_cmp_n = u32::try_from(imm).ok();
                    }
                }
                Eff::AddSubReg {
                    dst,
                    rn,
                    rm,
                    is_sub: true,
                    sets_flags: true,
                    amount: 0,
                    ..
                } => {
                    if dst == 31 {
                        last_cmp_n = reg_const[rm as usize]
                            .or(reg_const[rn as usize])
                            .and_then(|v| u32::try_from(v).ok());
                    }
                }
                Eff::AddSubExt {
                    dst,
                    rn,
                    rm,
                    is_sub: true,
                    sets_flags: true,
                    shift: 0,
                    ..
                } => {
                    if dst == 31 {
                        last_cmp_n = reg_const[rm as usize]
                            .or(reg_const[rn as usize])
                            .and_then(|v| u32::try_from(v).ok());
                    }
                }
                Eff::LoadGp {
                    dst,
                    width: 4,
                    signed: true,
                    is64: true,
                } => {
                    let mut entry = None;
                    if let Some(MemOp {
                        addr:
                            MemAddr::RegIndex {
                                base,
                                extend: Extend::Uxtw,
                                shift: 2,
                                ..
                            },
                        ..
                    }) = d.mem
                    {
                        if let (Some(at), Some(n)) = (reg_rip[base as usize], jt_bound) {
                            entry = Some((at, n));
                        }
                    }
                    if entry.is_some() || (jt_dirty & bit(dst)) != 0 {
                        reg_const[dst as usize] = None;
                        reg_rip[dst as usize] = None;
                        reg_tbl_entry[dst as usize] = entry;
                        reg_tbl_target[dst as usize] = None;
                        if entry.is_some() {
                            jt_dirty |= bit(dst);
                        } else {
                            jt_dirty &= !bit(dst);
                        }
                    }
                }
                Eff::AddSubReg {
                    dst,
                    rn,
                    rm,
                    is_sub: false,
                    amount: 0,
                    ..
                } => {
                    let tbl = match (reg_rip[rn as usize], reg_tbl_entry[rm as usize]) {
                        (Some(a), Some((b, n))) if a == b => Some((a, n)),
                        _ => match (reg_rip[rm as usize], reg_tbl_entry[rn as usize]) {
                            (Some(a), Some((b, n))) if a == b => Some((a, n)),
                            _ => None,
                        },
                    };
                    if dst < 31 && (tbl.is_some() || (jt_dirty & bit(dst)) != 0) {
                        reg_const[dst as usize] = None;
                        reg_rip[dst as usize] = None;
                        reg_tbl_entry[dst as usize] = None;
                        reg_tbl_target[dst as usize] = tbl;
                        if tbl.is_some() {
                            jt_dirty |= bit(dst);
                        } else {
                            jt_dirty &= !bit(dst);
                        }
                    }
                }
                Eff::Csel { dst, cond, .. } => {
                    if cond == Cond::Hs && jt_bound.is_none() {
                        jt_bound = last_cmp_n;
                    }
                    if dst < 31 && (jt_dirty & bit(dst)) != 0 {
                        reg_const[dst as usize] = None;
                        reg_rip[dst as usize] = None;
                        reg_tbl_entry[dst as usize] = None;
                        reg_tbl_target[dst as usize] = None;
                        jt_dirty &= !bit(dst);
                    }
                }
                _ => {
                    if let Some(dst) = primary_written_gp(d.eff) {
                        if dst < 31 && (jt_dirty & bit(dst)) != 0 {
                            reg_const[dst as usize] = None;
                            reg_rip[dst as usize] = None;
                            reg_tbl_entry[dst as usize] = None;
                            reg_tbl_target[dst as usize] = None;
                            jt_dirty &= !bit(dst);
                        }
                    }
                }
            }

            match d.kind {
                Kind::Fall | Kind::DirectCall { .. } | Kind::IndirectCall { .. } => {
                    pos += 4;
                }
                Kind::DirectJmp { target } => {
                    // Patched `b` with `Arm64Call` is a tail call, not an intra-function branch.
                    if ctx.call_reloc(pos).is_none() {
                        if let Ok(t) = usize::try_from(target) {
                            add_leader(t, &mut leaders, &mut visited_leaders, &mut work);
                        }
                    }
                    break;
                }
                Kind::CondBr { target, cond } => {
                    if let Ok(t) = usize::try_from(target) {
                        add_leader(t, &mut leaders, &mut visited_leaders, &mut work);
                    }
                    let fall = pos + 4;
                    add_leader(fall, &mut leaders, &mut visited_leaders, &mut work);
                    // Preserve `jt_bound` across `b.hs default` into the fall-through block when
                    // `b.hs` is immediately followed by `csel` + `adr` + `ldrsw` + `add` + `br`!
                    if matches!(cond, BranchCond::Flags(Cond::Hs)) && last_cmp_n.is_some() {
                        jt_bound = last_cmp_n;
                        pos = fall;
                        continue;
                    }
                    break;
                }
                Kind::IndirectJmp { rn } => {
                    if let Some((at, n)) = reg_tbl_target[rn as usize] {
                        let mut targets = Vec::with_capacity(n as usize);
                        let table_bytes = (n as usize).saturating_mul(4);
                        if at.checked_add(table_bytes).is_none_or(|e| e > len)
                            || ctx.patched(at, table_bytes)
                        {
                            findings.push(Finding {
                                at: pos,
                                why: "jump table extends past code or overlaps a relocation".into(),
                            });
                        } else {
                            for i in 0..n as usize {
                                let valid = ctx
                                    .read_i32(at + i * 4)
                                    .and_then(|rel| {
                                        usize::try_from((at as i64).checked_add(i64::from(rel))?)
                                            .ok()
                                    })
                                    .filter(|&t| t < len && t.is_multiple_of(4));
                                if let Some(t) = valid {
                                    targets.push(t);
                                    add_leader(t, &mut leaders, &mut visited_leaders, &mut work);
                                } else {
                                    findings.push(Finding {
                                        at: pos,
                                        why: format!(
                                            "jump-table entry {i} target is out of bounds or unaligned"
                                        ),
                                    });
                                }
                            }
                        }
                        targets.sort_unstable();
                        targets.dedup();
                        if !jt_targets.iter().any(|(p, _)| *p == pos) {
                            jt_targets.push((pos, targets));
                        }
                    }
                    break;
                }
                Kind::Ret | Kind::Trap => break,
            }
        }
    }

    leaders.sort_unstable();
    leaders.dedup();

    // Decode each basic block into flat CSR arrays and validate Layers 1–2 (allowlist,
    // branch targets, relocations, no falling off the end).
    let nb = leaders.len();
    let mut insns = Vec::with_capacity(nwords);
    let mut blk_offs = Vec::with_capacity(nb + 1);
    let mut succ_buf = Vec::with_capacity(nb.saturating_mul(2));
    let mut succ_offs = Vec::with_capacity(nb + 1);
    let mut reachable_insns = vec![0u64; bit_words];

    for bi in 0..nb {
        let start = leaders[bi];
        let limit = leaders.get(bi + 1).copied().unwrap_or(len);
        let blk_start = insns.len();
        let succ_start = succ_buf.len();
        blk_offs.push(blk_start as u32);
        succ_offs.push(succ_start as u32);
        let mut pos = start;

        loop {
            if pos >= len {
                findings.push(Finding {
                    at: pos,
                    why: "control falls off the end of the function".into(),
                });
                break;
            }
            if pos >= limit && insns.len() > blk_start {
                if let Ok(ti) = leaders.binary_search(&pos) {
                    succ_buf.push(ti);
                }
                break;
            }
            let Some(word) = ctx.read_word(pos) else {
                findings.push(Finding {
                    at: pos,
                    why: "truncated instruction".into(),
                });
                break;
            };
            bit_set(&mut reachable_insns, pos / 4);
            let d = decode(word, pos);
            if !d.allowed {
                findings.push(Finding {
                    at: pos,
                    why: format!("forbidden A64 instruction 0x{word:08x}: {}", d.why),
                });
            }
            insns.push((pos, d));

            match d.kind {
                Kind::Fall => {
                    pos += 4;
                }
                Kind::DirectCall { .. } => {
                    match ctx.call_reloc(pos) {
                        None => findings.push(Finding {
                            at: pos,
                            why: "direct bl call without an Arm64Call relocation".into(),
                        }),
                        Some(r) if r.callee.is_none() => findings.push(Finding {
                            at: pos,
                            why: "direct bl call to a disallowed relocation target".into(),
                        }),
                        Some(_) => {}
                    }
                    pos += 4;
                }
                Kind::IndirectCall { .. } => {
                    pos += 4;
                }
                Kind::DirectJmp { target } => {
                    if let Some(r) = ctx.call_reloc(pos) {
                        if r.callee.is_none() {
                            findings.push(Finding {
                                at: pos,
                                why: "tail b call to a disallowed relocation target".into(),
                            });
                        }
                    } else {
                        match usize::try_from(target)
                            .ok()
                            .and_then(|t| leaders.binary_search(&t).ok())
                        {
                            Some(ti) => succ_buf.push(ti),
                            None => findings.push(Finding {
                                at: pos,
                                why: format!("direct branch out of function to {target:#x}"),
                            }),
                        }
                    }
                    break;
                }
                Kind::CondBr { target, .. } => {
                    match usize::try_from(target)
                        .ok()
                        .and_then(|t| leaders.binary_search(&t).ok())
                    {
                        Some(ti) => succ_buf.push(ti),
                        None => findings.push(Finding {
                            at: pos,
                            why: format!("conditional branch out of function to {target:#x}"),
                        }),
                    }
                    let fall = pos + 4;
                    match leaders.binary_search(&fall).ok() {
                        Some(ti) => {
                            if !succ_buf[succ_start..].contains(&ti) {
                                succ_buf.push(ti);
                            }
                        }
                        None => findings.push(Finding {
                            at: pos,
                            why: "conditional branch falls off end of function".into(),
                        }),
                    }
                    break;
                }
                Kind::IndirectJmp { .. } => {
                    if let Some((_, ts)) = jt_targets.iter().find(|(p, _)| *p == pos) {
                        for &t in ts {
                            if let Ok(ti) = leaders.binary_search(&t) {
                                if !succ_buf[succ_start..].contains(&ti) {
                                    succ_buf.push(ti);
                                }
                            }
                        }
                    }
                    break;
                }
                Kind::Ret | Kind::Trap => break,
            }
        }
    }
    blk_offs.push(insns.len() as u32);
    succ_offs.push(succ_buf.len() as u32);

    // Layer 2 relocation check: every relocation must sit on a recognized instruction (`Arm64Call`
    // on reachable `bl`/`b`) or an inline 8-byte literal pool (`Abs8` outside reachable
    // instructions), and name an allowed callee.
    use cranelift_codegen::binemit::Reloc as R;
    for r in ctx.relocs {
        let at = r.at as usize;
        let rlen = r.len();
        if at.checked_add(rlen).is_none_or(|e| e > len) {
            findings.push(Finding {
                at,
                why: "relocation extends past end of function".into(),
            });
            continue;
        }
        if r.callee.is_none() {
            findings.push(Finding {
                at,
                why: format!("relocation {:?} names a disallowed symbol", r.kind),
            });
            continue;
        }
        match r.kind {
            R::Arm64Call
                if r.addend == 0 && at.is_multiple_of(4) && bit_get(&reachable_insns, at / 4) =>
            {
                let Some(word) = ctx.read_word(at) else {
                    continue;
                };
                let d = decode(word, at);
                if !matches!(d.kind, Kind::DirectCall { .. } | Kind::DirectJmp { .. }) {
                    findings.push(Finding {
                        at,
                        why: "Arm64Call relocation is not on a bl or b instruction".into(),
                    });
                }
            }
            R::Abs8 if r.addend == 0 => {
                // Must sit in a non-executable literal pool (never overlapping reachable code).
                let overlaps_code = (at / 4..((at + 8).div_ceil(4)))
                    .any(|w| w < nwords && bit_get(&reachable_insns, w));
                if overlaps_code {
                    findings.push(Finding {
                        at,
                        why: "Abs8 relocation overlaps reachable instructions".into(),
                    });
                }
            }
            _ => {
                findings.push(Finding {
                    at,
                    why: format!(
                        "unsupported or misplaced A64 relocation {:?} (addend {})",
                        r.kind, r.addend
                    ),
                });
            }
        }
    }

    Cfg {
        leaders,
        insns,
        blk_offs,
        succ_buf,
        succ_offs,
    }
}

/// Primary GP register written by `eff` (for lightweight `JTSequence` pre-scan).
fn primary_written_gp(eff: Eff) -> Option<u8> {
    match eff {
        Eff::Write { dst, .. }
        | Eff::MovConst { dst, .. }
        | Eff::MovK { dst, .. }
        | Eff::Adr { dst, .. }
        | Eff::MovReg { dst, .. }
        | Eff::AddSubImm { dst, .. }
        | Eff::AddSubReg { dst, .. }
        | Eff::AddSubExt { dst, .. }
        | Eff::LogicImm { dst, .. }
        | Eff::LogicReg { dst, .. }
        | Eff::Ubfm { dst, .. }
        | Eff::Csel { dst, .. }
        | Eff::Cset { dst, .. }
        | Eff::LoadGp { dst, .. }
        | Eff::Umov { dst, .. } => Some(dst),
        Eff::StoreExcl { status } => Some(status),
        _ => None,
    }
}

/// Check whether `bytes` are valid AArch64 machine code under `entry` and `frame`.
pub(crate) fn check(bytes: &[u8], relocs: &[Reloc], entry: Entry, frame: Frame) -> Vec<Finding> {
    let mut findings = Vec::new();
    let guest = match entry {
        Entry::Guest(g) => *g,
        Entry::Host => Guest {
            abi: Abi::Kernel {
                dynamic_window: false,
            },
            window: None,
            table: 0,
            types: &[],
            own: &[],
            type_hashes: &[],
            got: None,
        },
    };
    let ctx = Ctx::new(bytes, relocs, guest, frame, None);
    let cfg = build_cfg(ctx, &mut findings);
    if !findings.is_empty() || cfg.leaders.is_empty() {
        return findings;
    }
    if let Entry::Host = entry {
        return findings;
    }

    // Layer 3: untrusted `propose` + trusted linear `verify`.
    let mut scratch = TransferScratch::default();
    let (states, reentry) = propose_reentry(&cfg, ctx, &mut scratch);
    let vctx = Ctx {
        reentry: (!reentry.is_empty()).then_some(&reentry[..]),
        ..ctx
    };
    verify_cfg(&cfg, &states, vctx, &mut scratch, &mut findings);
    findings
}

fn calls_setjmp(ctx: Ctx) -> bool {
    ctx.relocs
        .iter()
        .any(|r| r.callee.is_some_and(|c| c.ret == Ret::Twice))
}

fn propose_reentry(
    cfg: &Cfg,
    ctx: Ctx,
    scratch: &mut TransferScratch,
) -> (Vec<Option<State>>, Vec<Slot>) {
    let mut work_state = State::top();
    let mut states = propose(cfg, ctx, &mut work_state, scratch);
    let mut reentry = Vec::new();
    if !calls_setjmp(ctx) {
        return (states, reentry);
    }
    let mut writes = Vec::new();
    for round in 0..8 {
        let at = Ctx {
            reentry: (round > 0).then_some(&reentry[..]),
            ..ctx
        };
        if round > 0 {
            states = propose(cfg, at, &mut work_state, scratch);
        }
        writes.clear();
        for (bi, st) in states.iter().enumerate() {
            if let Some(s) = st {
                work_state.copy_from(s);
                let _ = transfer_block_into(
                    cfg,
                    bi,
                    &mut work_state,
                    scratch,
                    None,
                    at,
                    Some(&mut writes),
                );
            }
        }
        let next = reentry_facts(&writes.iter().map(|&(_, w)| w).collect::<Vec<_>>());
        if round > 0 && next == reentry {
            break;
        }
        reentry = next;
    }
    (states, reentry)
}

/// Apply `visit(target_blk, edge_view)` for every outgoing edge represented by `out`,
/// `work_state`, and `scratch`.
#[inline]
fn for_each_out_edge(
    out: OutKind,
    work_state: &State,
    scratch: &TransferScratch,
    mut visit: impl FnMut(usize, StateView<'_>),
) {
    let base = work_state.as_view();
    match out {
        OutKind::None => {}
        OutKind::Single(ti) => visit(ti as usize, base),
        OutKind::TwoSame(taken, fall) => {
            if let Some(ti) = taken {
                visit(ti as usize, base);
            }
            if let Some(fi) = fall {
                visit(fi as usize, base);
            }
        }
        OutKind::Cond { taken, fall } => {
            if let Some(ti) = taken {
                visit(
                    ti as usize,
                    StateView {
                        regs: &scratch.taken_regs,
                        checked: scratch.taken_checked,
                        ..base
                    },
                );
            }
            if let Some(fi) = fall {
                visit(fi as usize, base);
            }
        }
        OutKind::Table => {
            for &ti in &scratch.targets {
                visit(ti, base);
            }
        }
    }
}

/// Forward dataflow over `cfg` proposing an abstract in-state per reachable block, driven by the
/// shared two-pass RPO bitset worklist (`validate::common::RpoOrder` / `RpoWorklist`, #3460).
fn propose(
    cfg: &Cfg,
    ctx: Ctx,
    work_state: &mut State,
    scratch: &mut TransferScratch,
) -> Vec<Option<State>> {
    let nb = cfg.leaders.len();
    let mut order = RpoOrder::default();
    order.compute_into(nb, |u| cfg.succs(u));

    let mut states: Vec<Option<State>> = vec![None; nb];
    if nb == 0 {
        return states;
    }
    states[0] = Some(State::entry(&ctx.guest, ctx.frame));

    let mut wl = RpoWorklist::new(order.rpo_to_blk.len());
    let mut budget = nb.saturating_mul(64).saturating_add(64);
    'passes: loop {
        for w in 0..wl.words() {
            while let Some(r) = wl.pop_word(w) {
                let bi = order.rpo_to_blk[r];
                let Some(in_st) = &states[bi] else {
                    continue;
                };
                work_state.copy_from(in_st);
                let out = transfer_block_into(cfg, bi, work_state, scratch, None, ctx, None);
                for_each_out_edge(
                    out,
                    work_state,
                    scratch,
                    |ti, edge_view| match &mut states[ti] {
                        None => {
                            states[ti] = Some(edge_view.to_state());
                            wl.push(r, order.rpo[ti]);
                        }
                        Some(cur) => {
                            if cur.meet_from(edge_view, order.is_header[ti]) {
                                wl.push(r, order.rpo[ti]);
                            }
                        }
                    },
                );
                if budget == 0 {
                    break 'passes;
                }
                budget -= 1;
            }
        }
        if !wl.advance_pass() {
            break;
        }
    }
    states
}

/// Trusted linear pass: independently verifies the proposed fixpoint `states` and checks every
/// memory access, call contract, stack bound (I5), and function exit.
fn verify_cfg(
    cfg: &Cfg,
    states: &[Option<State>],
    ctx: Ctx,
    scratch: &mut TransferScratch,
    findings: &mut Vec<Finding>,
) {
    let entry = State::entry(&ctx.guest, ctx.frame);
    match &states[0] {
        Some(s0) if entry.implies(s0) => {}
        _ => {
            findings.push(Finding {
                at: 0,
                why: "proposed entry state does not match guest entry contract".into(),
            });
            return;
        }
    }
    let mut work_state = State::top();
    let mut writes = ctx.reentry.map(|_| Vec::new());
    for (bi, in_opt) in states.iter().enumerate() {
        let Some(in_st) = in_opt else {
            continue;
        };
        work_state.copy_from(in_st);
        let out = transfer_block_into(
            cfg,
            bi,
            &mut work_state,
            scratch,
            Some(findings),
            ctx,
            writes.as_mut(),
        );
        let term_pos = cfg.block(bi).last().map_or(cfg.leaders[bi], |&(p, _)| p);
        for_each_out_edge(out, &work_state, scratch, |ti, edge_view| {
            match &states[ti] {
                Some(target) if edge_view.implies(target) => {}
                _ => findings.push(Finding {
                    at: term_pos,
                    why: format!(
                        "proposed state for block +0x{:x} is not inductive along edge from +0x{:x}",
                        cfg.leaders[ti], cfg.leaders[bi]
                    ),
                }),
            }
        });
    }
    if let (Some(reentry), Some(writes)) = (ctx.reentry, writes) {
        for (at, w) in writes {
            if !keeps(reentry, w) {
                findings.push(Finding {
                    at,
                    why: "frame write violates setjmp reentry slot invariant".into(),
                });
            }
        }
    }
}

/// Read register `r` (`0..=30`, or `31` = `SP` if `allow_sp`, else `XZR` = `Const(0)`).
#[inline]
fn reg_fact(state: &State, r: u8, allow_sp: bool) -> Fact {
    if r == 31 && !allow_sp {
        Fact::Const(0)
    } else {
        state.regs[r as usize & 31]
    }
}

/// Symbolic value of register `r` (`0..=30`, or `31` = `SP` if `allow_sp`, else `None` for `XZR`).
#[inline]
fn reg_sym(sym: &[Sym; 32], r: u8, allow_sp: bool) -> Option<Sym> {
    if r == 31 && !allow_sp {
        None
    } else {
        Some(sym[r as usize & 31])
    }
}

/// Bitmask of GP registers (`0..=30`, plus bit `31` for `SP`) written by `d`, including
/// pre/post-indexed base writeback and `LR` on calls. Used by the completeness oracle and
/// accept-direction mutation harness (#3459).
#[cfg(any(test, feature = "validator-mutants"))]
fn gp_writes(d: &Decoded) -> u32 {
    let mut mask = 0u32;
    let mut mark = |r: u8, allow_sp: bool| {
        if r < 31 || (r == 31 && allow_sp) {
            mask |= bit(r);
        }
    };
    match d.eff {
        Eff::NoGp | Eff::StoreGp64 { .. } | Eff::StorePair64 { .. } => {}
        Eff::Write { dst, dst_sp, .. } => mark(dst, dst_sp),
        Eff::WritePair { rt, rt2, .. } | Eff::LoadPair64 { rt, rt2 } => {
            mark(rt, false);
            mark(rt2, false);
        }
        Eff::MovConst { dst, .. }
        | Eff::MovK { dst, .. }
        | Eff::Adr { dst, .. }
        | Eff::Ubfm { dst, .. }
        | Eff::Csel { dst, .. }
        | Eff::Cset { dst, .. }
        | Eff::LoadGp { dst, .. }
        | Eff::Umov { dst, .. } => mark(dst, false),
        Eff::MovReg { dst, dst_sp, .. } => mark(dst, dst_sp),
        Eff::AddSubImm {
            dst, sets_flags, ..
        }
        | Eff::AddSubExt {
            dst, sets_flags, ..
        } => mark(dst, !sets_flags),
        Eff::AddSubReg { dst, .. } => mark(dst, false),
        Eff::LogicImm {
            dst, sets_flags, ..
        } => mark(dst, !sets_flags),
        Eff::LogicReg { dst, .. } => mark(dst, false),
        Eff::StoreExcl { status } => mark(status, false),
    }
    if let Some(mem) = d.mem {
        if let MemAddr::BaseDisp {
            base,
            writeback: Writeback::Pre | Writeback::Post,
            ..
        } = mem.addr
        {
            mark(base, true);
        }
    }
    if matches!(d.kind, Kind::DirectCall { .. } | Kind::IndirectCall { .. }) {
        mask |= bit(reg::LR);
    }
    mask
}

/// Transfer one basic block in place on `state` using `scratch`, returning a compact [`OutKind`].
/// When `findings` is `Some`, checks every memory access, call, I5 frame bound, and exit.
#[inline]
#[allow(clippy::too_many_arguments)]
fn transfer_block_into(
    cfg: &Cfg,
    bi: usize,
    state: &mut State,
    scratch: &mut TransferScratch,
    findings: Option<&mut Vec<Finding>>,
    ctx: Ctx,
    writes: Option<&mut Vec<(usize, FrameWrite)>>,
) -> OutKind {
    transfer_slice_into(
        cfg,
        bi,
        cfg.block(bi),
        state,
        scratch,
        findings,
        ctx,
        writes,
        true,
    )
    .0
}

/// Prefix-slice transfer helper for the accept-direction mutation harness (`mutants`).
#[cfg(all(any(test, feature = "validator-mutants"), not(loom)))]
fn transfer_slice_prefix(
    cfg: &Cfg,
    bi: usize,
    insns: &[(usize, Decoded)],
    mut state: State,
    ctx: Ctx,
) -> Option<State> {
    let mut scratch = TransferScratch::default();
    let (_, fell_through) = transfer_slice_into(
        cfg,
        bi,
        insns,
        &mut state,
        &mut scratch,
        None,
        ctx,
        None,
        false,
    );
    fell_through.then_some(state)
}

/// Transfer a slice of decoded instructions within block `bi` in place on `state` using reusable
/// `scratch` buffers. Returns `(out_kind, fell_through_without_terminator)`.
#[allow(clippy::too_many_arguments)]
fn transfer_slice_into(
    cfg: &Cfg,
    bi: usize,
    insns: &[(usize, Decoded)],
    state: &mut State,
    scratch: &mut TransferScratch,
    mut findings: Option<&mut Vec<Finding>>,
    ctx: Ctx,
    mut writes: Option<&mut Vec<(usize, FrameWrite)>>,
    emit_fallthrough: bool,
) -> (OutKind, bool) {
    let slot_vals = &mut scratch.slot_vals;
    slot_vals.clear();
    let slot_id_buf = &mut scratch.slot_id_buf;
    let targets = &mut scratch.targets;
    let cset_pred = &mut scratch.cset_pred;
    cset_pred.clear();

    let mut sym = [Sym { id: 0, off: 0 }; 32];
    for (r, s) in sym.iter_mut().enumerate() {
        *s = Sym {
            id: r as u32,
            off: 0,
        };
    }
    let mut next_id = 32u32;
    let mut last_cmp: Option<Cmp> = None;
    let mut record_type: Option<(Sym, u8)> = None; // (sym of loaded type word, reg holding Record)

    // Seed block-local `sym` / `slot_vals` from incoming `state.copies` / `state.slot_copies`
    // via equivalence-class unification, then clear `state.copies`/`slot_copies` so the
    // instruction loop touches zero copy vectors and exports canonical ties once at block exit.
    if !state.copies.is_empty() || !state.slot_copies.is_empty() {
        let unify = |syms: &mut [Sym; 32], slots: &mut [(i64, Sym)], a: Sym, b: Sym, disp: i64| {
            if a.id == b.id {
                return;
            }
            let Some(delta) = b.off.checked_add(disp).and_then(|v| v.checked_sub(a.off)) else {
                return;
            };
            for s in syms.iter_mut() {
                if s.id == a.id {
                    s.id = b.id;
                    s.off = s.off.saturating_add(delta);
                }
            }
            for (_, s) in slots.iter_mut() {
                if s.id == a.id {
                    s.id = b.id;
                    s.off = s.off.saturating_add(delta);
                }
            }
        };
        for &(r, c) in &state.copies {
            if (r as usize) >= 32 {
                continue;
            }
            match c {
                CopyOf::Slot(off, disp) => {
                    let off64 = i64::from(off);
                    let sv = if let Some(&(_, s)) = slot_vals.iter().find(|&&(o, _)| o == off64) {
                        s
                    } else {
                        let s = Sym {
                            id: next_id,
                            off: 0,
                        };
                        next_id += 1;
                        slot_vals.push((off64, s));
                        s
                    };
                    let sa = sym[r as usize];
                    unify(&mut sym, slot_vals, sa, sv, i64::from(disp));
                }
                CopyOf::Reg(base, disp) if (base as usize) < 32 => {
                    let sa = sym[r as usize];
                    let sb = sym[base as usize];
                    unify(&mut sym, slot_vals, sa, sb, i64::from(disp));
                }
                _ => {}
            }
        }
        for &(dst_off, src_off, disp) in &state.slot_copies {
            let dst64 = i64::from(dst_off);
            let src64 = i64::from(src_off);
            let sv_dst = if let Some(&(_, s)) = slot_vals.iter().find(|&&(o, _)| o == dst64) {
                s
            } else {
                let s = Sym {
                    id: next_id,
                    off: 0,
                };
                next_id += 1;
                slot_vals.push((dst64, s));
                s
            };
            let sv_src = if let Some(&(_, s)) = slot_vals.iter().find(|&&(o, _)| o == src64) {
                s
            } else {
                let s = Sym {
                    id: next_id,
                    off: 0,
                };
                next_id += 1;
                slot_vals.push((src64, s));
                s
            };
            unify(&mut sym, slot_vals, sv_dst, sv_src, i64::from(disp));
        }
        state.copies.clear();
        state.slot_copies.clear();
        state.copy_regs = 0;
    }

    #[inline]
    fn set_reg(
        st: &mut State,
        syms: &mut [Sym; 32],
        next_id: &mut u32,
        cset_pred: &mut CsetPreds,
        r: u8,
        f: Fact,
        keep_sym: Option<Sym>,
    ) {
        if r >= 32 {
            return;
        }
        st.regs[r as usize] = f;
        if r < 31 {
            cset_pred.drop_reg(r);
        } else {
            // `sp` moved: invalidate any pending stack-check predicate captured before the move.
            cset_pred.clear();
        }
        if let Some(s) = keep_sym {
            syms[r as usize] = s;
        } else {
            syms[r as usize] = Sym {
                id: *next_id,
                off: 0,
            };
            *next_id += 1;
        }
    }

    /// Export cross-block affine ties from `(syms[0..31], slot_vals)` into `st.copies` /
    /// `st.slot_copies` once at block exit in O(31 + S log S) (#3460). Emits pairwise ties per
    /// equivalence class (mirroring incremental `record_sym_copies`) so diamond joins where one
    /// predecessor clobbered a slot retain all surviving ties.
    fn export_cross_block_copies(
        st: &mut State,
        syms: &[Sym; 32],
        slot_vals: &[(i64, Sym)],
        slot_id_buf: &mut Vec<(u32, i16, i64)>,
    ) {
        st.copies.clear();
        st.slot_copies.clear();
        let mut copy_regs = 0u32;
        let mut reg_bloom = 0u64;
        for r in 0..31usize {
            let rs = syms[r];
            let b = 1u64 << (rs.id & 63);
            if (reg_bloom & b) != 0 {
                for (lo, ls) in syms.iter().enumerate().take(r) {
                    if ls.id == rs.id {
                        if let Some(d32) = rs
                            .off
                            .checked_sub(ls.off)
                            .and_then(|d| i32::try_from(d).ok())
                        {
                            st.copies.push((r as u8, CopyOf::Reg(lo as u8, d32)));
                            copy_regs |= bit(r as u8) | bit(lo as u8);
                        }
                    }
                }
            }
            reg_bloom |= b;
        }
        if !slot_vals.is_empty() {
            slot_id_buf.clear();
            for &(off, sv) in slot_vals {
                if let Ok(off16) = i16::try_from(off) {
                    slot_id_buf.push((sv.id, off16, sv.off));
                }
            }
            if slot_id_buf.len() > 1 {
                slot_id_buf.sort_unstable_by_key(|&(id, off16, _)| (id, off16));
            }
            let mut i = 0usize;
            while i < slot_id_buf.len() {
                let id = slot_id_buf[i].0;
                let mut j = i + 1;
                while j < slot_id_buf.len() && slot_id_buf[j].0 == id {
                    j += 1;
                }
                let run = &slot_id_buf[i..j];
                // Emit slot-to-slot ties: all pairs for small classes (<= 8), or anchored to
                // the lowest slot for large classes so pathological zero-init frames stay O(S).
                if run.len() > 1 {
                    if run.len() <= 8 {
                        for a in 0..run.len() {
                            let (_, src_off, src_sym_off) = run[a];
                            for &(_, dst_off, dst_sym_off) in &run[a + 1..] {
                                if dst_off > src_off {
                                    if let Some(d32) = dst_sym_off
                                        .checked_sub(src_sym_off)
                                        .and_then(|d| i32::try_from(d).ok())
                                    {
                                        st.slot_copies.push((dst_off, src_off, d32));
                                    }
                                }
                            }
                        }
                    } else {
                        let (_, canon_off, canon_sym_off) = run[0];
                        for &(_, dst_off, dst_sym_off) in &run[1..] {
                            if dst_off > canon_off {
                                if let Some(d32) = dst_sym_off
                                    .checked_sub(canon_sym_off)
                                    .and_then(|d| i32::try_from(d).ok())
                                {
                                    st.slot_copies.push((dst_off, canon_off, d32));
                                }
                            }
                        }
                    }
                }
                if (reg_bloom & (1u64 << (id & 63))) != 0 {
                    for &(_, slot_off, slot_sym_off) in run {
                        for (r, rs) in syms.iter().enumerate().take(31) {
                            if rs.id == id {
                                if let Some(d32) = rs
                                    .off
                                    .checked_sub(slot_sym_off)
                                    .and_then(|d| i32::try_from(d).ok())
                                {
                                    st.copies.push((r as u8, CopyOf::Slot(slot_off, d32)));
                                    copy_regs |= bit(r as u8);
                                }
                            }
                        }
                    }
                }
                i = j;
            }
        }
        if st.copies.len() > 1 {
            st.copies.sort_unstable();
            st.copies.dedup();
        }
        if st.slot_copies.len() > 1 {
            st.slot_copies.sort_unstable();
            st.slot_copies.dedup();
        }
        st.copy_regs = copy_regs;
    }

    let mut out_kind = OutKind::None;
    let mut terminated = false;

    for &(pos, d) in insns {
        let mut frame_write = |w: FrameWrite| {
            if let Some(wl) = writes.as_deref_mut() {
                wl.push((pos, w));
            }
        };

        // 1. Check I5 frame-depth invariant on `sp` before every instruction.
        if let Some(f) = findings.as_deref_mut() {
            if let Fact::Stack(Some(off)) = state.regs[reg::SP as usize] {
                if -off > RED_ZONE {
                    f.push(Finding {
                        at: pos,
                        why: format!(
                            "the frame descends 0x{:x} below entry, past the red zone (0x{RED_ZONE:x})",
                            -off
                        ),
                    });
                }
            }
        }

        // 2. Handle memory access check + pre-index writeback + spill slot tracking.
        let mut loaded_fact: Option<(Fact, Option<Sym>)> = None;
        let mut loaded_pair: Option<(Fact, Fact, Option<Sym>, Option<Sym>)> = None;

        if let Some(mem) = d.mem {
            // Apply pre-index writeback BEFORE computing the access address.
            if let MemAddr::BaseDisp {
                base,
                disp,
                writeback: Writeback::Pre,
            } = mem.addr
            {
                let updated = apply_add_const(reg_fact(state, base, true), disp);
                let kept = Some(Sym {
                    id: sym[base as usize].id,
                    off: sym[base as usize].off.saturating_add(disp),
                });
                set_reg(
                    state,
                    &mut sym,
                    &mut next_id,
                    cset_pred,
                    base,
                    updated,
                    kept,
                );
            }

            // Effective address for check (Pre already added `disp`; Post uses current base before
            // adding `disp`).
            let eff_addr = match mem.addr {
                MemAddr::BaseDisp {
                    base,
                    writeback: Writeback::Pre | Writeback::Post,
                    ..
                } => MemAddr::BaseDisp {
                    base,
                    disp: 0,
                    writeback: Writeback::None,
                },
                other => other,
            };

            // Policy check on the memory access!
            if let Some(f) = findings.as_deref_mut() {
                check_mem_access(state, eff_addr, mem.width, mem.writes, pos, ctx, d.eff, f);
            }

            // Compute loaded fact (for loads) or apply frame slot write (for stores).
            if !mem.writes {
                match d.eff {
                    Eff::LoadGp {
                        width,
                        signed,
                        is64,
                        ..
                    } => {
                        let (lf, mut lsym, rec_reg) =
                            eval_load(state, eff_addr, width, signed, is64, ctx, slot_vals);
                        if width == 8 && !signed {
                            if let Some(Some(off)) = frame_addr(state, eff_addr) {
                                if lsym.is_none() {
                                    let fresh = Sym {
                                        id: next_id,
                                        off: 0,
                                    };
                                    next_id += 1;
                                    slot_vals.push((off, fresh));
                                    lsym = Some(fresh);
                                }
                            }
                        }
                        loaded_fact = Some((lf, lsym));
                        if let (Some(rr), Some(ls)) = (rec_reg, lsym) {
                            record_type = Some((ls, rr));
                        } else if rec_reg.is_some() {
                            let fresh = Sym {
                                id: next_id,
                                off: 0,
                            };
                            next_id += 1;
                            loaded_fact = Some((lf, Some(fresh)));
                            record_type = rec_reg.map(|rr| (fresh, rr));
                        }
                    }
                    Eff::LoadPair64 { .. } => {
                        let (f1, mut s1, _) =
                            eval_load(state, eff_addr, 8, false, true, ctx, slot_vals);
                        let eff2 = match eff_addr {
                            MemAddr::BaseDisp { base, disp, .. } => MemAddr::BaseDisp {
                                base,
                                disp: disp.saturating_add(8),
                                writeback: Writeback::None,
                            },
                            other => other,
                        };
                        let (f2, mut s2, _) =
                            eval_load(state, eff2, 8, false, true, ctx, slot_vals);
                        if let Some(Some(off)) = frame_addr(state, eff_addr) {
                            if s1.is_none() {
                                let fresh = Sym {
                                    id: next_id,
                                    off: 0,
                                };
                                next_id += 1;
                                slot_vals.push((off, fresh));
                                s1 = Some(fresh);
                            }
                            if s2.is_none() {
                                let fresh = Sym {
                                    id: next_id,
                                    off: 0,
                                };
                                next_id += 1;
                                slot_vals.push((off.saturating_add(8), fresh));
                                s2 = Some(fresh);
                            }
                        }
                        loaded_pair = Some((f1, f2, s1, s2));
                    }
                    _ => {}
                }
            } else {
                // Store effect on tracked frame slots.
                match frame_addr(state, eff_addr) {
                    Some(Some(off)) => match d.eff {
                        Eff::StoreGp64 { src } => {
                            let val_fact = reg_fact(state, src, false);
                            state.slot_write_8(off, val_fact);
                            slot_vals.retain(|&(o, _)| o + 8 <= off || o >= off + 8);
                            if let Some(sv) = reg_sym(&sym, src, false) {
                                slot_vals.push((off, sv));
                            }
                            frame_write(FrameWrite::At {
                                lo: off,
                                hi: off.saturating_add(8),
                                fact: val_fact,
                            });
                        }
                        Eff::StorePair64 { rt, rt2 } => {
                            let f1 = reg_fact(state, rt, false);
                            let f2 = reg_fact(state, rt2, false);
                            state.slot_write_8(off, f1);
                            state.slot_write_8(off.saturating_add(8), f2);
                            let hi = off.saturating_add(16);
                            slot_vals.retain(|&(o, _)| o + 8 <= off || o >= hi);
                            for (slot_off, reg_idx) in [(off, rt), (off.saturating_add(8), rt2)] {
                                if let Some(sv) = reg_sym(&sym, reg_idx, false) {
                                    slot_vals.push((slot_off, sv));
                                }
                            }
                            frame_write(FrameWrite::At {
                                lo: off,
                                hi: off.saturating_add(8),
                                fact: f1,
                            });
                            frame_write(FrameWrite::At {
                                lo: off.saturating_add(8),
                                hi,
                                fact: f2,
                            });
                        }
                        _ => {
                            let hi = off.saturating_add(i64::from(mem.width));
                            state.clobber(off, hi);
                            slot_vals.retain(|&(o, _)| o + 8 <= off || o >= hi);
                            frame_write(FrameWrite::At {
                                lo: off,
                                hi,
                                fact: Fact::Unknown,
                            });
                        }
                    },
                    Some(None) => {
                        state.clear_slots();
                        slot_vals.clear();
                        frame_write(FrameWrite::Anywhere);
                    }
                    None => {
                        // Non-stack proven region leaves stack slots intact; unverified base clears
                        // conservatively.
                        if !is_disjoint_from_stack(state, eff_addr) {
                            state.clear_slots();
                            slot_vals.clear();
                            frame_write(FrameWrite::Anywhere);
                        }
                    }
                }
            }

            // Apply post-index writeback AFTER the access.
            if let MemAddr::BaseDisp {
                base,
                disp,
                writeback: Writeback::Post,
            } = mem.addr
            {
                let updated = apply_add_const(reg_fact(state, base, true), disp);
                let kept = Some(Sym {
                    id: sym[base as usize].id,
                    off: sym[base as usize].off.saturating_add(disp),
                });
                set_reg(
                    state,
                    &mut sym,
                    &mut next_id,
                    cset_pred,
                    base,
                    updated,
                    kept,
                );
            }
        }

        // 3. Apply register / flag effects.
        let mut next_cmp = if d.writes_flags { None } else { last_cmp };

        match d.eff {
            Eff::NoGp => {}
            Eff::Write { dst, is64, dst_sp } => {
                if dst < 31 || dst_sp {
                    let f = if !is64 && dst < 31 {
                        Fact::Bounded(1u64 << 32)
                    } else {
                        Fact::Unknown
                    };
                    set_reg(state, &mut sym, &mut next_id, cset_pred, dst, f, None);
                }
            }
            Eff::WritePair { rt, rt2, is64 } => {
                let f = if !is64 {
                    Fact::Bounded(1u64 << 32)
                } else {
                    Fact::Unknown
                };
                if rt < 31 {
                    set_reg(state, &mut sym, &mut next_id, cset_pred, rt, f, None);
                }
                if rt2 < 31 {
                    set_reg(state, &mut sym, &mut next_id, cset_pred, rt2, f, None);
                }
            }
            Eff::MovConst { dst, val } => {
                set_reg(
                    state,
                    &mut sym,
                    &mut next_id,
                    cset_pred,
                    dst,
                    Fact::Const(val),
                    None,
                );
            }
            Eff::MovK {
                dst,
                imm16,
                shift,
                is64,
            } => {
                let f = match state.regs[dst as usize] {
                    Fact::Const(old) => {
                        let mask = !(0xffffu64 << shift);
                        let mut v = ((old as u64) & mask) | (imm16 << shift);
                        if !is64 {
                            v &= 0xffff_ffff;
                        }
                        Fact::Const(v as i64)
                    }
                    _ if !is64 => Fact::Bounded(1u64 << 32),
                    _ => Fact::Unknown,
                };
                set_reg(state, &mut sym, &mut next_id, cset_pred, dst, f, None);
            }
            Eff::Adr { dst, target } => {
                set_reg(
                    state,
                    &mut sym,
                    &mut next_id,
                    cset_pred,
                    dst,
                    Fact::RipRel(target),
                    None,
                );
            }
            Eff::MovReg {
                dst,
                src,
                is64,
                dst_sp,
                src_sp,
            } => {
                if dst < 31 || dst_sp {
                    let pred = cset_pred.get(src);
                    let sf = reg_fact(state, src, src_sp);
                    let (f, kept) = if is64 {
                        (sf, reg_sym(&sym, src, src_sp))
                    } else {
                        (narrow32_fact(sf), None)
                    };
                    set_reg(state, &mut sym, &mut next_id, cset_pred, dst, f, kept);
                    if dst < 31 {
                        cset_pred.set(dst, pred);
                    }
                }
            }
            Eff::AddSubImm {
                dst,
                rn,
                imm,
                is_sub,
                is64,
                sets_flags,
            } => {
                let lhs_f = reg_fact(state, rn, true);
                let lhs_sym = reg_sym(&sym, rn, true);
                if sets_flags && is_sub {
                    next_cmp = Some(Cmp {
                        lhs: CmpOpnd {
                            fact: lhs_f,
                            sym: lhs_sym,
                            konst: match lhs_f {
                                Fact::Const(c) => Some(c as u64),
                                _ => None,
                            },
                        },
                        rhs: CmpOpnd {
                            fact: Fact::Const(imm as i64),
                            sym: None,
                            konst: Some(imm),
                        },
                        is64,
                        result_reg: (dst < 31).then_some(dst),
                    });
                }
                let dst_sp = !sets_flags;
                if dst < 31 || dst_sp {
                    let signed_delta = if is_sub {
                        (imm as i64).checked_neg()
                    } else {
                        Some(imm as i64)
                    };
                    let (f, kept) = if is64 {
                        let res = signed_delta.map_or(Fact::Unknown, |d| apply_add_const(lhs_f, d));
                        let ks = signed_delta.and_then(|d| {
                            lhs_sym
                                .and_then(|s| s.off.checked_add(d).map(|off| Sym { id: s.id, off }))
                        });
                        (res, ks)
                    } else {
                        let res = match lhs_f {
                            Fact::Const(c) => {
                                let v = if is_sub {
                                    (c as u32).wrapping_sub(imm as u32)
                                } else {
                                    (c as u32).wrapping_add(imm as u32)
                                };
                                Fact::Const(i64::from(v))
                            }
                            _ => Fact::Bounded(1u64 << 32),
                        };
                        (res, None)
                    };
                    set_reg(state, &mut sym, &mut next_id, cset_pred, dst, f, kept);
                }
            }
            Eff::AddSubReg {
                dst,
                rn,
                rm,
                shift,
                amount,
                is_sub,
                is64,
                sets_flags,
            } => {
                let lhs_f = reg_fact(state, rn, false);
                let rhs_f = reg_fact(state, rm, false);
                let lhs_sym = reg_sym(&sym, rn, false);
                let rhs_sym = reg_sym(&sym, rm, false);
                if sets_flags && is_sub && shift == Shift::Lsl && amount == 0 {
                    next_cmp = Some(Cmp {
                        lhs: CmpOpnd {
                            fact: lhs_f,
                            sym: lhs_sym,
                            konst: match lhs_f {
                                Fact::Const(c) => Some(c as u64),
                                _ => None,
                            },
                        },
                        rhs: CmpOpnd {
                            fact: rhs_f,
                            sym: rhs_sym,
                            konst: match rhs_f {
                                Fact::Const(c) => Some(c as u64),
                                _ => None,
                            },
                        },
                        is64,
                        result_reg: (dst < 31).then_some(dst),
                    });
                }
                if dst < 31 {
                    let page = crate::mem::page_size() as u64;
                    let reserved_is_guard = ctx.guest.window.is_some_and(|w| {
                        w.min_reserved >= page && w.min_reserved.is_multiple_of(page)
                    });
                    let (f, kept) = eval_add_sub_reg(
                        lhs_f,
                        rhs_f,
                        lhs_sym,
                        rhs_sym,
                        shift,
                        amount,
                        is_sub,
                        is64,
                        reserved_is_guard,
                    );
                    set_reg(state, &mut sym, &mut next_id, cset_pred, dst, f, kept);
                }
            }
            Eff::AddSubExt {
                dst,
                rn,
                rm,
                extend,
                shift,
                is_sub,
                is64,
                sets_flags,
            } => {
                let lhs_f = reg_fact(state, rn, true);
                let rhs_f = apply_extend(reg_fact(state, rm, false), extend, shift);
                let lhs_sym = reg_sym(&sym, rn, true);
                let rhs_sym = if matches!(extend, Extend::Uxtx | Extend::Sxtx) && shift == 0 {
                    reg_sym(&sym, rm, false)
                } else {
                    None
                };
                if sets_flags && is_sub {
                    next_cmp = Some(Cmp {
                        lhs: CmpOpnd {
                            fact: lhs_f,
                            sym: lhs_sym,
                            konst: match lhs_f {
                                Fact::Const(c) => Some(c as u64),
                                _ => None,
                            },
                        },
                        rhs: CmpOpnd {
                            fact: rhs_f,
                            sym: rhs_sym,
                            konst: match rhs_f {
                                Fact::Const(c) => Some(c as u64),
                                _ => None,
                            },
                        },
                        is64,
                        result_reg: (dst < 31).then_some(dst),
                    });
                }
                let dst_sp = !sets_flags;
                if dst < 31 || dst_sp {
                    let page = crate::mem::page_size() as u64;
                    let reserved_is_guard = ctx.guest.window.is_some_and(|w| {
                        w.min_reserved >= page && w.min_reserved.is_multiple_of(page)
                    });
                    let (f, kept) = eval_add_sub_reg(
                        lhs_f,
                        rhs_f,
                        lhs_sym,
                        rhs_sym,
                        Shift::Lsl,
                        0,
                        is_sub,
                        is64,
                        reserved_is_guard,
                    );
                    set_reg(state, &mut sym, &mut next_id, cset_pred, dst, f, kept);
                }
            }
            Eff::LogicImm {
                dst,
                rn,
                imm,
                op,
                is64,
                sets_flags,
            } => {
                let src_f = reg_fact(state, rn, false);
                let dst_sp = !sets_flags;
                if dst < 31 || dst_sp {
                    let pred = cset_pred.get(rn).and_then(|(cmp, c)| match op {
                        LogicOp::And if (imm & 1) == 1 => Some((cmp, c)),
                        LogicOp::Eor if imm == 1 => Some((cmp, c.invert())),
                        _ => None,
                    });
                    let f = match op {
                        LogicOp::Orr if rn == 31 => Fact::Const(imm as i64),
                        LogicOp::And => match src_f {
                            Fact::FnTableMask => Fact::FnTableIdx,
                            Fact::Const(c) => {
                                let v = (c as u64) & imm;
                                Fact::Const((if is64 { v } else { v & 0xffff_ffff }) as i64)
                            }
                            _ => {
                                let eff_mask = if is64 { imm } else { imm & 0xffff_ffff };
                                let src_max =
                                    max_value(src_f)
                                        .map(|m| if is64 { m } else { m.min(0xffff_ffff) });
                                let hi = src_max.map_or(eff_mask, |m| m.min(eff_mask));
                                hi.checked_add(1).map_or(Fact::Unknown, Fact::Bounded)
                            }
                        },
                        LogicOp::Orr => match src_f {
                            Fact::Const(c) => {
                                let v = (c as u64) | imm;
                                Fact::Const((if is64 { v } else { v & 0xffff_ffff }) as i64)
                            }
                            _ if !is64 => Fact::Bounded(1u64 << 32),
                            _ => Fact::Unknown,
                        },
                        LogicOp::Eor => match src_f {
                            Fact::Const(c) => {
                                let v = (c as u64) ^ imm;
                                Fact::Const((if is64 { v } else { v & 0xffff_ffff }) as i64)
                            }
                            _ if !is64 => Fact::Bounded(1u64 << 32),
                            _ => Fact::Unknown,
                        },
                    };
                    set_reg(state, &mut sym, &mut next_id, cset_pred, dst, f, None);
                    if dst < 31 {
                        cset_pred.set(dst, pred);
                    }
                }
            }
            Eff::LogicReg {
                dst,
                rn,
                rm,
                shift,
                amount,
                op,
                invert_m,
                is64,
                ..
            } => {
                if dst < 31 {
                    let lf = reg_fact(state, rn, false);
                    let rf = reg_fact(state, rm, false);
                    let ub = |f: Fact| -> Option<u64> {
                        match f {
                            Fact::Const(c) => {
                                let v = c as u64;
                                Some(if is64 { v } else { v & 0xffff_ffff })
                            }
                            other => match max_value(other) {
                                Some(m) => Some(if is64 { m } else { m.min(0xffff_ffff) }),
                                None if !is64 => Some(0xffff_ffff),
                                None => None,
                            },
                        }
                    };
                    let f = if op == LogicOp::And && !invert_m && lf == Fact::FnTableMask {
                        Fact::FnTableIdx
                    } else if op == LogicOp::And && !invert_m && shift == Shift::Lsl && amount == 0
                    {
                        match (lf, rf) {
                            (Fact::FnTableMask, _) | (_, Fact::FnTableMask) => Fact::FnTableIdx,
                            (Fact::Const(a), Fact::Const(b)) => {
                                let v = (a as u64) & (b as u64);
                                Fact::Const((if is64 { v } else { v & 0xffff_ffff }) as i64)
                            }
                            (a, b) => match (ub(a), ub(b)) {
                                (Some(ma), Some(mb)) => ma
                                    .min(mb)
                                    .checked_add(1)
                                    .map_or(Fact::Unknown, Fact::Bounded),
                                (Some(m), None) | (None, Some(m)) => {
                                    m.checked_add(1).map_or(Fact::Unknown, Fact::Bounded)
                                }
                                (None, None) => Fact::Unknown,
                            },
                        }
                    } else if op == LogicOp::And && invert_m {
                        // `bic rd, rn, rm` clears bits of `rn`: result <= rn.
                        ub(lf)
                            .and_then(|m| m.checked_add(1))
                            .map_or(Fact::Unknown, Fact::Bounded)
                    } else if !is64 {
                        Fact::Bounded(1u64 << 32)
                    } else {
                        Fact::Unknown
                    };
                    set_reg(state, &mut sym, &mut next_id, cset_pred, dst, f, None);
                }
            }
            Eff::Ubfm {
                dst,
                rn,
                immr,
                imms,
                is64,
            } => {
                let sf = reg_fact(state, rn, false);
                let width: u8 = if is64 { 64 } else { 32 };
                let f = if imms == width - 1 {
                    // `lsr rd, rn, #immr`
                    let sh = u32::from(immr);
                    match sf {
                        Fact::FnTableMask if sh == 0 => Fact::FnTableIdx,
                        Fact::Const(c) => {
                            let v = if is64 {
                                (c as u64) >> sh
                            } else {
                                ((c as u32) >> sh) as u64
                            };
                            Fact::Const(v as i64)
                        }
                        _ => {
                            let nat = if sh == 0 {
                                if is64 {
                                    None
                                } else {
                                    Some(1u64 << 32)
                                }
                            } else {
                                Some(1u64 << (u32::from(width) - sh))
                            };
                            let shifted = max_value(sf).and_then(|m| (m >> sh).checked_add(1));
                            match (nat, shifted) {
                                (Some(a), Some(b)) => Fact::Bounded(a.min(b)),
                                (Some(a), None) | (None, Some(a)) => Fact::Bounded(a),
                                (None, None) => Fact::Unknown,
                            }
                        }
                    }
                } else if imms.wrapping_add(1) == immr {
                    // `lsl rd, rn, #(width - immr)`
                    let sh = u32::from(width - immr);
                    match sf {
                        Fact::FnTableIdx if is64 && sh == 3 => Fact::FnTableOff,
                        Fact::Const(c) => {
                            let v = if is64 {
                                (c as u64).wrapping_shl(sh)
                            } else {
                                ((c as u32).wrapping_shl(sh)) as u64
                            };
                            Fact::Const(v as i64)
                        }
                        _ => {
                            let max_sh = max_value(sf)
                                .and_then(|m| m.checked_shl(sh))
                                .filter(|&v| is64 || v < (1u64 << 32))
                                .and_then(|m| m.checked_add(1));
                            match max_sh {
                                Some(ub) => Fact::Bounded(ub),
                                None if !is64 => Fact::Bounded(1u64 << 32),
                                None => Fact::Unknown,
                            }
                        }
                    }
                } else if imms >= immr {
                    // `ubfx rd, rn, #immr, #(imms - immr + 1)` (includes `uxtb`, `uxth`)
                    if immr == 0 && sf == Fact::FnTableMask {
                        Fact::FnTableIdx
                    } else {
                        let bits = u32::from(imms - immr) + 1;
                        let nat = if bits < 64 { Some(1u64 << bits) } else { None };
                        let narrow = if immr == 0 {
                            max_value(sf).and_then(|m| m.checked_add(1))
                        } else {
                            None
                        };
                        match (nat, narrow) {
                            (Some(a), Some(b)) => Fact::Bounded(a.min(b)),
                            (Some(a), None) | (None, Some(a)) => Fact::Bounded(a),
                            (None, None) => Fact::Unknown,
                        }
                    }
                } else if is64
                    && immr == 61
                    && imms < 61
                    && matches!(sf, Fact::FnTableMask | Fact::FnTableIdx)
                {
                    // Fused `ubfiz xd, fn_table_mask, #3, #(imms + 1)` == `(fn_table_mask & mask) << 3`.
                    Fact::FnTableOff
                } else if !is64 {
                    Fact::Bounded(1u64 << 32)
                } else {
                    Fact::Unknown
                };
                let pred = if immr == 0 && imms >= immr {
                    cset_pred.get(rn)
                } else {
                    None
                };
                set_reg(state, &mut sym, &mut next_id, cset_pred, dst, f, None);
                if dst < 31 {
                    cset_pred.set(dst, pred);
                }
            }
            Eff::Csel {
                dst,
                rn,
                rm,
                cond,
                is64,
            } => {
                let f = eval_csel(state, &sym, rn, rm, cond, is64, last_cmp, ctx.guest.window);
                set_reg(state, &mut sym, &mut next_id, cset_pred, dst, f, None);
            }
            Eff::Cset { dst, cond } => {
                set_reg(
                    state,
                    &mut sym,
                    &mut next_id,
                    cset_pred,
                    dst,
                    Fact::Bounded(2),
                    None,
                );
                if dst < 31 && !matches!(cond, Cond::Al | Cond::Nv) {
                    if let Some(cmp) = last_cmp {
                        cset_pred.set(dst, Some((cmp, cond)));
                    }
                }
            }
            Eff::LoadGp { dst, .. } => {
                let (f, ls) = loaded_fact.unwrap_or((Fact::Unknown, None));
                set_reg(state, &mut sym, &mut next_id, cset_pred, dst, f, ls);
            }
            Eff::LoadPair64 { rt, rt2 } => {
                let (f1, f2, s1, s2) =
                    loaded_pair.unwrap_or((Fact::Unknown, Fact::Unknown, None, None));
                if rt < 31 {
                    set_reg(state, &mut sym, &mut next_id, cset_pred, rt, f1, s1);
                }
                if rt2 < 31 {
                    set_reg(state, &mut sym, &mut next_id, cset_pred, rt2, f2, s2);
                }
            }
            Eff::StoreGp64 { .. } | Eff::StorePair64 { .. } => {}
            Eff::StoreExcl { status } => {
                if status < 31 {
                    set_reg(
                        state,
                        &mut sym,
                        &mut next_id,
                        cset_pred,
                        status,
                        Fact::Bounded(2),
                        None,
                    );
                }
            }
            Eff::Umov { dst, bytes } => {
                let f = match bytes {
                    1 => Fact::Bounded(256),
                    2 => Fact::Bounded(65536),
                    4 => Fact::Bounded(1u64 << 32),
                    _ => Fact::Unknown,
                };
                set_reg(state, &mut sym, &mut next_id, cset_pred, dst, f, None);
            }
        }

        // 4. Handle calls (`bl` / `blr`).
        if matches!(d.kind, Kind::DirectCall { .. } | Kind::IndirectCall { .. }) {
            let callee = match d.kind {
                Kind::DirectCall { .. } => ctx.call_reloc(pos).and_then(|r| r.callee),
                Kind::IndirectCall { rn } => indirect_callee(state, rn, ctx),
                _ => None,
            };
            if let Some(f) = findings.as_deref_mut() {
                if callee.is_none() && matches!(d.kind, Kind::IndirectCall { .. }) {
                    f.push(Finding {
                        at: pos,
                        why: "indirect blr call to an unidentified callee".into(),
                    });
                }
                if !state.checked && !callee.is_some_and(|c| c.safepoint) {
                    f.push(Finding {
                        at: pos,
                        why: "call not dominated by the stack-overflow check".into(),
                    });
                }
            }
            let c = callee.unwrap_or(Contract {
                clobbers: AARCH64_CLOBBERS,
                pops: None,
                abi: CallAbi::Aapcs64,
                args: &[],
                safepoint: false,
                ret: Ret::Unknown,
            });
            if let Some(f) = findings.as_deref_mut() {
                check_args(&c, state, pos, f);
            }
            // Drop write-buffer stack slots; preserve context spills.
            let conservative = callee.is_none();
            let mut unexpected = false;
            let mut buffers = [(0i64, 0i64); 8];
            let mut nbuf = 0usize;
            let arg_regs = c.arg_regs();
            let nargs = arg_regs.len().max(c.args.len());
            for i in 0..nargs {
                let af = arg_regs
                    .get(i)
                    .map_or(Fact::Unknown, |&r| state.regs[r as usize]);
                match c.args.get(i) {
                    Some(ArgTag::StackSlot { len, write: true }) => match af {
                        Fact::Stack(Some(off)) if nbuf < buffers.len() => {
                            buffers[nbuf] = (off, off.saturating_add(i64::from(*len)));
                            nbuf += 1;
                        }
                        _ => unexpected = true,
                    },
                    Some(ArgTag::StackSlot { write: false, .. } | ArgTag::FramePointer) => {}
                    Some(_) => unexpected |= matches!(af, Fact::Stack(_)),
                    None => unexpected |= conservative && matches!(af, Fact::Stack(_)),
                }
            }
            if unexpected {
                state.clear_data_slots();
                slot_vals.clear();
                frame_write(FrameWrite::DataAnywhere);
            } else {
                for &(lo, hi) in &buffers[..nbuf] {
                    state.clobber(lo, hi);
                    slot_vals.retain(|&(o, _)| o >= hi || o + 8 <= lo);
                    frame_write(FrameWrite::At {
                        lo,
                        hi,
                        fact: Fact::Unknown,
                    });
                }
            }
            if c.ret == Ret::Twice {
                if let Some(reentry) = ctx.reentry {
                    state.slots = state
                        .slots
                        .iter()
                        .filter_map(|s| {
                            let k = reentry.iter().find(|r| r.off == s.off)?;
                            let fact = s.fact.meet(k.fact);
                            (fact != Fact::Unknown).then_some(Slot { off: s.off, fact })
                        })
                        .collect();
                }
                slot_vals.clear();
                if !state.copies.is_empty() {
                    let before = state.copies.len();
                    state
                        .copies
                        .retain(|&(_, c)| matches!(c, CopyOf::Reg(_, _)));
                    if state.copies.len() != before {
                        state.recompute_copy_regs();
                    }
                }
                state.slot_copies.clear();
            }
            // Update `sp` by `c.pops` (Tail-CC callees pop their stack args).
            let new_sp = match (state.regs[reg::SP as usize], c.pops) {
                (Fact::Stack(Some(h)), Some(p)) => Fact::Stack(h.checked_add(i64::from(p))),
                (Fact::Stack(_), _) => Fact::Stack(None),
                _ => Fact::Unknown,
            };
            set_reg(
                state,
                &mut sym,
                &mut next_id,
                cset_pred,
                reg::SP,
                new_sp,
                None,
            );
            // Clobber caller-saved GP regs + `lr` (`x30`).
            let mut clob = c.clobbers | bit(reg::LR);
            while clob != 0 {
                let r = clob.trailing_zeros() as u8;
                clob &= clob - 1;
                if r < 31 {
                    set_reg(
                        state,
                        &mut sym,
                        &mut next_id,
                        cset_pred,
                        r,
                        Fact::Unknown,
                        None,
                    );
                }
            }
            if c.ret == Ret::JmpBuf {
                set_reg(
                    state,
                    &mut sym,
                    &mut next_id,
                    cset_pred,
                    reg::X0,
                    Fact::JmpBuf,
                    None,
                );
            }
            next_cmp = None;
        }

        last_cmp = next_cmp;

        // 5. Terminators & outgoing edges.
        match d.kind {
            Kind::Fall | Kind::DirectCall { .. } | Kind::IndirectCall { .. } => {}
            Kind::Trap => {
                terminated = true;
                break;
            }
            Kind::Ret => {
                if let Some(f) = findings.as_deref_mut() {
                    check_exit(state, pos, 0, ctx.frame, f);
                }
                terminated = true;
                break;
            }
            Kind::DirectJmp { target } => {
                if let Some(r) = ctx.call_reloc(pos) {
                    // Direct tail call!
                    if let Some(f) = findings.as_deref_mut() {
                        if let Some(c) = r.callee {
                            if !state.checked && !c.safepoint {
                                f.push(Finding {
                                    at: pos,
                                    why: "tail call not dominated by the stack-overflow check"
                                        .into(),
                                });
                            }
                            check_args(&c, state, pos, f);
                            if let Some(ep) = c.pops {
                                check_exit(state, pos, ep, ctx.frame, f);
                            } else {
                                f.push(Finding {
                                    at: pos,
                                    why: "tail call to callee with unknown stack-arg pops".into(),
                                });
                            }
                        }
                    }
                    terminated = true;
                    break;
                }
                if let Some(ti) = usize::try_from(target).ok().and_then(|t| cfg.index_of(t)) {
                    out_kind = OutKind::Single(ti as u32);
                }
                terminated = true;
                break;
            }
            Kind::IndirectJmp { rn } => {
                if let Fact::TableTarget { at, n } = state.regs[rn as usize] {
                    let at = at as usize;
                    let n = n as usize;
                    let tbl_ok = n.checked_mul(4).is_some_and(|bytes| {
                        at.checked_add(bytes)
                            .is_some_and(|end| end <= ctx.bytes.len())
                            && !ctx.patched(at, bytes)
                    });
                    targets.clear();
                    if tbl_ok {
                        let mut bad = false;
                        for i in 0..n {
                            let tgt = ctx
                                .read_i32(at + i * 4)
                                .and_then(|rel| {
                                    usize::try_from((at as i64).checked_add(i64::from(rel))?).ok()
                                })
                                .filter(|&t| t < ctx.bytes.len() && t.is_multiple_of(4))
                                .and_then(|t| cfg.index_of(t));
                            if let Some(ti) = tgt {
                                targets.push(ti);
                            } else {
                                bad = true;
                            }
                        }
                        if targets.len() > 1 {
                            targets.sort_unstable();
                            targets.dedup();
                        }
                        if bad {
                            if let Some(f) = findings.as_deref_mut() {
                                f.push(Finding {
                                    at: pos,
                                    why: "jump-table entry targets outside valid CFG leaders"
                                        .into(),
                                });
                            }
                        }
                        out_kind = OutKind::Table;
                    } else if let Some(f) = findings.as_deref_mut() {
                        f.push(Finding {
                            at: pos,
                            why: "jump-table br has invalid or patched table range".into(),
                        });
                    }
                    terminated = true;
                    break;
                }
                // Otherwise must be an identified indirect tail call (`FnAddr` / `FnPtr`)!
                if let Some(f) = findings.as_deref_mut() {
                    match indirect_callee(state, rn, ctx) {
                        Some(c) => {
                            if !state.checked && !c.safepoint {
                                f.push(Finding {
                                    at: pos,
                                    why: "indirect tail call not dominated by the stack-overflow check"
                                        .into(),
                                });
                            }
                            check_args(&c, state, pos, f);
                            if let Some(ep) = c.pops {
                                check_exit(state, pos, ep, ctx.frame, f);
                            } else {
                                f.push(Finding {
                                    at: pos,
                                    why: "indirect tail call with unknown stack-arg pops".into(),
                                });
                            }
                        }
                        None => f.push(Finding {
                            at: pos,
                            why: format!(
                                "indirect br through x{rn} of unrecognized target ({:?})",
                                state.regs[rn as usize]
                            ),
                        }),
                    }
                }
                terminated = true;
                break;
            }
            Kind::CondBr { target, cond } => {
                let taken = usize::try_from(target)
                    .ok()
                    .and_then(|t| cfg.index_of(t))
                    .map(|i| i as u32);
                let fall = cfg.index_of(pos + 4).map(|i| i as u32);
                if let Some((cmp, c)) = resolve_branch_cond(cond, last_cmp, cset_pred) {
                    scratch.taken_regs = state.regs;
                    scratch.taken_checked = state.checked;
                    refine_branch_resolved(
                        &mut scratch.taken_regs,
                        &mut scratch.taken_checked,
                        &mut state.regs,
                        &mut state.checked,
                        cmp,
                        c,
                        &sym,
                        record_type,
                        &ctx.guest,
                    );
                    out_kind = OutKind::Cond { taken, fall };
                } else {
                    out_kind = OutKind::TwoSame(taken, fall);
                }
                terminated = true;
                break;
            }
        }
    }

    if !terminated && emit_fallthrough {
        // Fall-through to next block leader.
        if let Some(&ti) = cfg.succs(bi).first() {
            out_kind = OutKind::Single(ti as u32);
        }
    }
    if !matches!(out_kind, OutKind::None) || !emit_fallthrough {
        export_cross_block_copies(state, &sym, slot_vals, slot_id_buf);
    }
    (out_kind, !terminated)
}

/// Apply `x + disp` to a `Fact`.
fn apply_add_const(f: Fact, disp: i64) -> Fact {
    if disp == 0 {
        return f;
    }
    match f {
        Fact::Stack(Some(o)) => Fact::Stack(o.checked_add(disp)),
        Fact::Stack(None) => Fact::Stack(None),
        Fact::Const(c) => Fact::Const(c.wrapping_add(disp)),
        Fact::MemBase => u64::try_from(disp).map_or(Fact::Unknown, Fact::WinPtr),
        Fact::WinPtr(max_off) if disp >= 0 => max_off
            .checked_add(disp as u64)
            .map_or(Fact::Unknown, Fact::WinPtr),
        Fact::DynWinPtr(margin) if disp >= 0 => {
            let d = disp as u64;
            if margin > d {
                Fact::DynWinPtr(margin - d)
            } else {
                Fact::Unknown
            }
        }
        Fact::Bounded(ub) if disp >= 0 => ub
            .checked_add(disp as u64)
            .map_or(Fact::Unknown, Fact::Bounded),
        Fact::MemGuard if disp >= 0 => {
            let tg = crate::mem::trailing_guard() as u64;
            let d = disp as u64;
            if tg > d {
                Fact::DynConfined {
                    margin: tg - d,
                    bound: None,
                }
            } else {
                Fact::Unknown
            }
        }
        Fact::DynConfined { margin, bound } if disp >= 0 => {
            let d = disp as u64;
            if margin > d {
                Fact::DynConfined {
                    margin: margin - d,
                    bound: bound.and_then(|ub| ub.checked_add(d)),
                }
            } else {
                bound
                    .and_then(|ub| ub.checked_add(d))
                    .map_or(Fact::Unknown, Fact::Bounded)
            }
        }
        Fact::Confined { bound, guard } if disp >= 0 => {
            let d = disp as u64;
            match (bound.checked_add(d), guard.checked_add(d)) {
                (Some(b), Some(g)) => Fact::Confined { bound: b, guard: g },
                _ => Fact::Unknown,
            }
        }
        Fact::PageTable if disp >= 0 => Fact::PagePtr(disp as u64),
        Fact::PagePtr(max_off) if disp >= 0 => max_off
            .checked_add(disp as u64)
            .map_or(Fact::Unknown, Fact::PagePtr),
        Fact::RipRel(off) => Fact::RipRel(off.wrapping_add(disp)),
        _ => Fact::Unknown,
    }
}

/// Narrow a 64-bit fact through a 32-bit move (`mov wd, wm` zero-extends to `< 2^32`).
fn narrow32_fact(f: Fact) -> Fact {
    match f {
        Fact::FnTableMask => Fact::FnTableIdx,
        Fact::Const(c) => Fact::Const(i64::from(c as u32)),
        Fact::Bounded(ub) => Fact::Bounded(ub.min(1u64 << 32)),
        Fact::Low32(ub) => Fact::Bounded(u64::from(ub)),
        Fact::Confined { bound, guard } if bound <= (1u64 << 32) && guard < (1u64 << 32) => {
            Fact::Confined { bound, guard }
        }
        _ => Fact::Bounded(1u64 << 32),
    }
}

/// Apply an A64 extend + left-shift (`0..=4`) to a source register's `Fact`.
fn apply_extend(f: Fact, extend: Extend, shift: u8) -> Fact {
    let base = match extend {
        Extend::Uxtb => match f {
            Fact::Const(c) => Fact::Const(i64::from(c as u8)),
            _ => Fact::Bounded(max_value(f).map_or(256, |m| m.saturating_add(1).min(256))),
        },
        Extend::Uxth => match f {
            Fact::Const(c) => Fact::Const(i64::from(c as u16)),
            _ => Fact::Bounded(max_value(f).map_or(65536, |m| m.saturating_add(1).min(65536))),
        },
        Extend::Uxtw => narrow32_fact(f),
        Extend::Uxtx => f,
        // Signed extends NEVER produce an unsigned upper bound unless the value is a known
        // non-negative constant (CVE-2021-32629!).
        Extend::Sxtb => match f {
            Fact::Const(c) => Fact::Const(i64::from(c as i8)),
            _ => Fact::Unknown,
        },
        Extend::Sxth => match f {
            Fact::Const(c) => Fact::Const(i64::from(c as i16)),
            _ => Fact::Unknown,
        },
        Extend::Sxtw => match f {
            Fact::Const(c) => Fact::Const(i64::from(c as i32)),
            _ => Fact::Unknown,
        },
        Extend::Sxtx => f,
    };
    if shift == 0 {
        return base;
    }
    let sh = u32::from(shift);
    match base {
        Fact::FnTableIdx if sh == 3 => Fact::FnTableOff,
        Fact::Const(c) => Fact::Const(((c as u64).wrapping_shl(sh)) as i64),
        _ => max_value(base)
            .and_then(|m| m.checked_shl(sh))
            .and_then(|m| m.checked_add(1))
            .map_or(Fact::Unknown, Fact::Bounded),
    }
}

/// Evaluate `add`/`sub` of two register operands (with optional shift on `rhs`).
#[allow(clippy::too_many_arguments)]
fn eval_add_sub_reg(
    lhs_f: Fact,
    rhs_f: Fact,
    lhs_sym: Option<Sym>,
    rhs_sym: Option<Sym>,
    shift: Shift,
    amount: u8,
    is_sub: bool,
    is64: bool,
    reserved_is_guard: bool,
) -> (Fact, Option<Sym>) {
    if !is64 {
        return (Fact::Bounded(1u64 << 32), None);
    }
    let shifted_rhs = if amount == 0 {
        rhs_f
    } else if shift == Shift::Lsl {
        apply_extend(rhs_f, Extend::Uxtx, amount)
    } else {
        Fact::Unknown
    };
    if is_sub {
        let kept = match shifted_rhs {
            Fact::Const(c) => {
                lhs_sym.and_then(|s| s.off.checked_sub(c).map(|off| Sym { id: s.id, off }))
            }
            _ => None,
        };
        return match (lhs_f, shifted_rhs) {
            (Fact::Stack(Some(o)), Fact::Const(c)) => (Fact::Stack(o.checked_sub(c)), kept),
            (Fact::Const(a), Fact::Const(b)) => (Fact::Const(a.wrapping_sub(b)), None),
            _ => (Fact::Unknown, kept),
        };
    }

    // Addition (commutative when `amount == 0`).
    match (lhs_f, shifted_rhs) {
        (Fact::Const(a), Fact::Const(b)) => (Fact::Const(a.wrapping_add(b)), None),
        (Fact::Stack(Some(o)), Fact::Const(c)) | (Fact::Const(c), Fact::Stack(Some(o))) => (
            Fact::Stack(o.checked_add(c)),
            if matches!(lhs_f, Fact::Stack(_)) {
                lhs_sym.and_then(|s| s.off.checked_add(c).map(|off| Sym { id: s.id, off }))
            } else {
                rhs_sym.and_then(|s| s.off.checked_add(c).map(|off| Sym { id: s.id, off }))
            },
        ),
        (Fact::MemBase, idx) | (idx, Fact::MemBase) => match idx {
            Fact::DynConfined { margin, .. } => (Fact::DynWinPtr(margin), None),
            Fact::MemGuard => (Fact::DynWinPtr(crate::mem::trailing_guard() as u64), None),
            Fact::MemReserved if reserved_is_guard => {
                (Fact::DynWinPtr(crate::mem::trailing_guard() as u64), None)
            }
            _ => (max_value(idx).map_or(Fact::Unknown, Fact::WinPtr), None),
        },
        (Fact::WinPtr(m), idx) | (idx, Fact::WinPtr(m)) => match idx {
            Fact::DynConfined { margin, .. } if margin > m => (Fact::DynWinPtr(margin - m), None),
            Fact::MemGuard if (crate::mem::trailing_guard() as u64) > m => (
                Fact::DynWinPtr((crate::mem::trailing_guard() as u64) - m),
                None,
            ),
            Fact::MemReserved if reserved_is_guard && (crate::mem::trailing_guard() as u64) > m => {
                (
                    Fact::DynWinPtr((crate::mem::trailing_guard() as u64) - m),
                    None,
                )
            }
            _ => (
                max_value(idx)
                    .and_then(|k| m.checked_add(k))
                    .map_or(Fact::Unknown, Fact::WinPtr),
                None,
            ),
        },
        (Fact::DynWinPtr(margin), Fact::Const(c)) | (Fact::Const(c), Fact::DynWinPtr(margin))
            if c >= 0 =>
        {
            let d = c as u64;
            (
                if margin > d {
                    Fact::DynWinPtr(margin - d)
                } else {
                    Fact::Unknown
                },
                None,
            )
        }
        (Fact::FnTableBase, Fact::FnTableOff) | (Fact::FnTableOff, Fact::FnTableBase) => {
            (Fact::FnTableSlot, None)
        }
        (Fact::PageTable, idx) | (idx, Fact::PageTable) => {
            (max_value(idx).map_or(Fact::Unknown, Fact::PagePtr), None)
        }
        (Fact::PagePtr(m), idx) | (idx, Fact::PagePtr(m)) => (
            max_value(idx)
                .and_then(|k| m.checked_add(k))
                .map_or(Fact::Unknown, Fact::PagePtr),
            None,
        ),
        (Fact::RipRel(a), Fact::TableEntry { at, n })
        | (Fact::TableEntry { at, n }, Fact::RipRel(a))
            if a == i64::from(at) =>
        {
            (Fact::TableTarget { at, n }, None)
        }
        (a, b) => {
            let bound = match (max_value(a), max_value(b)) {
                (Some(ma), Some(mb)) => ma
                    .checked_add(mb)
                    .and_then(|s| s.checked_add(1))
                    .map(Fact::Bounded),
                _ => None,
            };
            let kept = match (lhs_f, shifted_rhs) {
                (_, Fact::Const(c)) => {
                    lhs_sym.and_then(|s| s.off.checked_add(c).map(|off| Sym { id: s.id, off }))
                }
                (Fact::Const(c), _) => {
                    rhs_sym.and_then(|s| s.off.checked_add(c).map(|off| Sym { id: s.id, off }))
                }
                _ => None,
            };
            (bound.unwrap_or(Fact::Unknown), kept)
        }
    }
}

/// Evaluate `csel rd, rn, rm, cond` for D63 confinement (`Confined` / `DynConfined`),
/// `DynamicVmCtx` `umax(MemReserved, page_size) -> MemGuard` and `usub_sat -> DynLimit`,
/// `br_table` clamp `csel rd, xzr, idx, hs -> Bounded(n)`, and general `rn.meet(rm)`.
#[allow(clippy::too_many_arguments)]
fn eval_csel(
    state: &State,
    sym: &[Sym; 32],
    rn: u8,
    rm: u8,
    cond: Cond,
    is64: bool,
    last_cmp: Option<Cmp>,
    window: Option<crate::validate::WindowLayout>,
) -> Fact {
    let fn_ = reg_fact(state, rn, false);
    let fm_ = reg_fact(state, rm, false);
    let sn = reg_sym(sym, rn, false);
    let sm = reg_sym(sym, rm, false);
    let page = crate::mem::page_size() as u64;

    if let Some(cmp) = last_cmp {
        // Normalize so `(true_val, false_val)` = value chosen when `cond` holds vs when `!cond`
        // holds. In A64 `csel rd, rn, rm, cond`: if `cond` -> `rn`, else -> `rm`.
        // Check `DynamicVmCtx` `umax(MemReserved, page_size)` -> `Fact::MemGuard`:
        //   cmp mem_reserved, #page_size; csel dst, mem_reserved, #page_size, hi/hs (or swapped)
        let is_umax_guard = |a: &CmpOpnd, b: &CmpOpnd, hi_side: Fact, lo_side: Fact| -> bool {
            (a.fact == Fact::MemReserved
                && b.konst == Some(page)
                && hi_side == Fact::MemReserved
                && lo_side == Fact::Const(page as i64))
                || (b.fact == Fact::MemReserved
                    && a.konst == Some(page)
                    && lo_side == Fact::MemReserved
                    && hi_side == Fact::Const(page as i64))
        };
        if is64 && cmp.is64 {
            match cond {
                Cond::Hi | Cond::Hs if is_umax_guard(&cmp.lhs, &cmp.rhs, fn_, fm_) => {
                    return Fact::MemGuard;
                }
                Cond::Lo | Cond::Ls if is_umax_guard(&cmp.lhs, &cmp.rhs, fm_, fn_) => {
                    return Fact::MemGuard;
                }
                _ => {}
            }
        }

        // Check `DynamicVmCtx` saturating subtraction `mem_reserved.saturating_sub(sub)`:
        //   (a) fused:    `subs tmp, mem_reserved, #k; csel dst, tmp, xzr, hs` (or `lo` swapped)
        //   (b) separate: `sub tmp, mem_reserved, #sub; cmp mem_reserved, #k; csel dst, tmp, xzr, hs/hi`
        //       (Cranelift's e-graph canonicalizes `x >= 7` to `x > 6` -> `subs xzr, x, #6; csel ..., hi`,
        //        so `threshold` is `k` for `>=` and `k + 1` for `>`, and any `sub <= threshold` cannot underflow!)
        //   (c) flipped:  `sub tmp, mem_reserved, #sub; cmp #k, mem_reserved; csel dst, tmp, xzr, ls/lo`
        //   (d) `sub == 1`: `cmp mem_reserved, #0; csel dst, (mem_reserved - 1), xzr, ne` (or `eq` swapped)
        if is64 && cmp.is64 {
            let diff_sub =
                |r: u8, s: Option<Sym>, mr_sym: Option<Sym>, threshold: u64| -> Option<u64> {
                    if cmp.result_reg == Some(r) && cmp.rhs.konst == Some(threshold) {
                        return Some(threshold);
                    }
                    if let (Some(ds), Some(ms)) = (s, mr_sym) {
                        if ds.id == ms.id {
                            let sub = ms.off.checked_sub(ds.off)?;
                            if sub > 0 && (sub as u64) <= threshold {
                                return Some(sub as u64);
                            }
                        }
                    }
                    None
                };
            if let (Fact::MemReserved, Some(k)) = (cmp.lhs.fact, cmp.rhs.konst) {
                if fm_ == Fact::Const(0) {
                    let threshold = match cond {
                        Cond::Hs => Some(k),
                        Cond::Hi => k.checked_add(1),
                        Cond::Ne if k == 0 => Some(1),
                        _ => None,
                    };
                    if let Some(sub) = threshold.and_then(|t| diff_sub(rn, sn, cmp.lhs.sym, t)) {
                        return Fact::DynLimit(sub);
                    }
                }
                if fn_ == Fact::Const(0) {
                    let threshold = match cond {
                        Cond::Lo => Some(k),
                        Cond::Ls => k.checked_add(1),
                        Cond::Eq if k == 0 => Some(1),
                        _ => None,
                    };
                    if let Some(sub) = threshold.and_then(|t| diff_sub(rm, sm, cmp.lhs.sym, t)) {
                        return Fact::DynLimit(sub);
                    }
                }
            }
            if let (Some(k), Fact::MemReserved) = (cmp.lhs.konst, cmp.rhs.fact) {
                if fm_ == Fact::Const(0) {
                    let threshold = match cond {
                        Cond::Ls => Some(k),
                        Cond::Lo => k.checked_add(1),
                        Cond::Ne if k == 0 => Some(1),
                        _ => None,
                    };
                    if let Some(sub) = threshold.and_then(|t| diff_sub(rn, sn, cmp.rhs.sym, t)) {
                        return Fact::DynLimit(sub);
                    }
                }
                if fn_ == Fact::Const(0) {
                    let threshold = match cond {
                        Cond::Hi => Some(k),
                        Cond::Hs => k.checked_add(1),
                        Cond::Eq if k == 0 => Some(1),
                        _ => None,
                    };
                    if let Some(sub) = threshold.and_then(|t| diff_sub(rm, sm, cmp.rhs.sym, t)) {
                        return Fact::DynLimit(sub);
                    }
                }
            }
        }

        // D63 & `br_table` confinement:
        // Given `cmp x, lim`, if `x < excl_bound` selects `x + disp` (same `Sym.id` as `x`), and
        // otherwise selects `guard` (`Const(g)` or `MemGuard`):
        let check_d63 = |x_op: CmpOpnd,
                         lim_op: CmpOpnd,
                         strict_lt: bool,
                         in_bounds_sym: Option<Sym>,
                         in_bounds_fact: Fact,
                         oob_fact: Fact|
         -> Option<Fact> {
            let delta = (|| {
                let (xs, is) = (x_op.sym?, in_bounds_sym?);
                if xs.id == is.id {
                    is.off
                        .checked_sub(xs.off)
                        .and_then(|v| u64::try_from(v).ok())
                } else {
                    None
                }
            })()
            .or_else(|| {
                let k = x_op.konst?;
                let Fact::Const(v) = in_bounds_fact else {
                    return None;
                };
                (v as u64).checked_sub(k)
            })?;
            // Static constant limit (`BakedImmediate` or `br_table`). Skip when `x_op` is
            // `MemReserved`/`DynLimit`: `min(K, MemReserved)` is DynamicVmCtx D63 confinement
            // of constant address `K` (handled on the swapped pair below), not a static clamp.
            if !matches!(x_op.fact, Fact::MemReserved | Fact::DynLimit(_)) {
                if let Some(lim) = lim_op.konst {
                    let excl = if strict_lt { lim } else { lim.checked_add(1)? };
                    let bound = excl.checked_add(delta)?;
                    if let Fact::Const(g) = oob_fact {
                        if g >= 0 {
                            let gu = g as u64;
                            return Some(if gu < bound {
                                Fact::Bounded(bound)
                            } else {
                                Fact::Confined { bound, guard: gu }
                            });
                        }
                    }
                }
            }
            // Dynamic limit (`BoundMode::DynamicVmCtx`): `x < MemReserved` or `x < DynLimit(sub)`
            // with `oob_fact == Fact::MemGuard` (or `Fact::MemReserved` when `min_reserved`
            // guarantees a page-aligned reservation `>= page_size`).
            let reserved_is_guard = window
                .is_some_and(|w| w.min_reserved >= page && w.min_reserved.is_multiple_of(page));
            let oob_is_guard =
                oob_fact == Fact::MemGuard || (reserved_is_guard && oob_fact == Fact::MemReserved);
            if is64 && cmp.is64 && oob_is_guard {
                let sub = match lim_op.fact {
                    Fact::MemReserved => Some(0u64),
                    Fact::DynLimit(s) => Some(s),
                    _ => None,
                }?;
                // When runtime `mem_reserved` is guaranteed a page-aligned multiple `>= page_size`,
                // `mem_guard == mem_reserved` is immediately followed by `trailing_guard` bytes of
                // `PROT_NONE`, so `x < mem_reserved ? x : mem_guard` has full `trailing_guard`
                // reach (enabling D74 `CheckedBases` sharing under `DynamicVmCtx`, #3285).
                let guard_at_reserved = lim_op.fact == Fact::MemReserved && reserved_is_guard;
                let margin = if guard_at_reserved && delta == 0 && strict_lt {
                    crate::mem::trailing_guard() as u64
                } else if strict_lt {
                    sub.checked_sub(delta)?.checked_add(1)?
                } else {
                    let m = sub.checked_sub(delta)?;
                    if m >= 1 {
                        m
                    } else {
                        return None;
                    }
                };
                return Some(Fact::DynConfined {
                    margin,
                    bound: None,
                });
            }
            None
        };

        // Try all 4 unsigned comparison orientations for `cmp lhs, rhs; csel dst, rn, rm, cond`
        // AND the commuted `cmp rhs, lhs` orientations (`cond` true -> `rn`, `cond` false -> `rm`):
        let confined = match cond {
            // `hs` (`lhs >= rhs`): `lhs` OOB (`rn`), `lhs < rhs` in-bounds (`rm`)
            //  OR commuted (`rhs <= lhs`): `rhs` in-bounds (`rn`), `rhs > lhs` OOB (`rm`)
            Cond::Hs => check_d63(cmp.lhs, cmp.rhs, true, sm, fm_, fn_)
                .or_else(|| check_d63(cmp.rhs, cmp.lhs, false, sn, fn_, fm_)),
            // `lo` (`lhs < rhs`): `lhs` in-bounds (`rn`), OOB (`rm`)
            //  OR commuted (`rhs > lhs`): `rhs` OOB (`rn`), `rhs <= lhs` in-bounds (`rm`)
            Cond::Lo => check_d63(cmp.lhs, cmp.rhs, true, sn, fn_, fm_)
                .or_else(|| check_d63(cmp.rhs, cmp.lhs, false, sm, fm_, fn_)),
            // `hi` (`lhs > rhs`): `lhs` OOB (`rn`), `lhs <= rhs` in-bounds (`rm`)
            //  OR commuted (`rhs < lhs`): `rhs` in-bounds (`rn`), `rhs >= lhs` OOB (`rm`)
            Cond::Hi => check_d63(cmp.lhs, cmp.rhs, false, sm, fm_, fn_)
                .or_else(|| check_d63(cmp.rhs, cmp.lhs, true, sn, fn_, fm_)),
            // `ls` (`lhs <= rhs`): `lhs` in-bounds (`rn`), OOB (`rm`)
            //  OR commuted (`rhs >= lhs`): `rhs` OOB (`rn`), `rhs < lhs` in-bounds (`rm`)
            Cond::Ls => check_d63(cmp.lhs, cmp.rhs, false, sn, fn_, fm_)
                .or_else(|| check_d63(cmp.rhs, cmp.lhs, true, sm, fm_, fn_)),
            // `eq` / `ne` against `Const(0)`: unsigned `0 >= lim` folds to `lim == 0` (`eq` ->
            // OOB `rn`, `ne` -> `0 < lim` in-bounds `rm`, and vice versa for `ne`).
            Cond::Eq => (cmp.lhs.konst == Some(0))
                .then(|| check_d63(cmp.lhs, cmp.rhs, true, sm, fm_, fn_))
                .flatten()
                .or_else(|| {
                    (cmp.rhs.konst == Some(0))
                        .then(|| check_d63(cmp.rhs, cmp.lhs, true, sm, fm_, fn_))
                        .flatten()
                }),
            Cond::Ne => (cmp.lhs.konst == Some(0))
                .then(|| check_d63(cmp.lhs, cmp.rhs, true, sn, fn_, fm_))
                .flatten()
                .or_else(|| {
                    (cmp.rhs.konst == Some(0))
                        .then(|| check_d63(cmp.rhs, cmp.lhs, true, sn, fn_, fm_))
                        .flatten()
                }),
            _ => None,
        };
        if let Some(f) = confined {
            return f;
        }
    }

    let m = match fn_.meet(fm_) {
        Fact::Unknown => match (max_value(fn_), max_value(fm_)) {
            (Some(a), Some(b)) => a.max(b).checked_add(1).map_or(Fact::Unknown, Fact::Bounded),
            _ => Fact::Unknown,
        },
        other => other,
    };
    if !is64 {
        narrow32_fact(m)
    } else {
        m
    }
}

/// Refine outgoing states along taken and fall-through edges of a conditional branch:
/// 1. I5 stack-overflow check (`cmp sp, stack_limit; b.lo trap` -> `fall_st.checked = true`, or
///    `b.hs ok` -> `taken_st.checked = true`).
/// 2. Unsigned bounds refinement (`cmp idx, #k; b.hs/hi/lo/ls` -> `Bounded(k)` or `DynConfined`).
/// 3. `fn_table` record type-hash equality (`cmp loaded_hash, #hash; b.eq/b.ne` -> `Record(Some(ty))`).
#[inline]
fn resolve_branch_cond(
    cond: BranchCond,
    last_cmp: Option<Cmp>,
    cset_pred: &CsetPreds,
) -> Option<(Cmp, Cond)> {
    match cond {
        BranchCond::Flags(c) => last_cmp.map(|cmp| (cmp, c)),
        BranchCond::Cbz {
            rt, non_zero: true, ..
        }
        | BranchCond::Tbz {
            rt,
            bit: 0,
            non_zero: true,
        } => cset_pred.get(rt),
        BranchCond::Cbz {
            rt,
            non_zero: false,
            ..
        }
        | BranchCond::Tbz {
            rt,
            bit: 0,
            non_zero: false,
        } => cset_pred.get(rt).map(|(cmp, c)| (cmp, c.invert())),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn refine_branch_resolved(
    taken_regs: &mut [Fact; 32],
    taken_checked: &mut bool,
    fall_regs: &mut [Fact; 32],
    fall_checked: &mut bool,
    cmp: Cmp,
    c: Cond,
    sym: &[Sym; 32],
    record_type: Option<(Sym, u8)>,
    guest: &Guest,
) {
    // Helper: refine `(regs, checked)` assuming `cmp` satisfies condition `cc`.
    let apply = |regs: &mut [Fact; 32], checked: &mut bool, cc: Cond| {
        // 1. I5 stack-overflow check: `sp >= stack_limit` (or `sp - RED_ZONE >= stack_limit`).
        //    In `kernel_engine.rs`, `stack_limit` already includes `RED_ZONE`, so `cmp sp, limit`
        //    with `sp >= limit` (`hs` or `hi`) sets `checked = true`.
        let is_stack_sp =
            |op: &CmpOpnd| matches!(op.fact, Fact::Stack(Some(off)) if -off <= RED_ZONE);
        if cmp.is64 {
            if is_stack_sp(&cmp.lhs)
                && cmp.rhs.fact == Fact::StackLimit
                && matches!(cc, Cond::Hs | Cond::Hi)
            {
                *checked = true;
            }
            if cmp.lhs.fact == Fact::StackLimit
                && is_stack_sp(&cmp.rhs)
                && matches!(cc, Cond::Ls | Cond::Lo)
            {
                *checked = true;
            }
        }

        // 2. Unsigned bound refinement: `lhs < k` (`Lo`) or `lhs <= k` (`Ls`), or flipped
        //    `k > rhs` (`Hi`) / `k >= rhs` (`Hs`). Propagate to every register whose current
        //    `sym[r]` matches the compared operand's `sym` (so `mov x2, x28; cmp w2, #8;
        //    mov x5, x28; b.hs default; csel x2, xzr, x5, hs` preserves the bound on `x5`, while
        //    register reuse between `cmp` and `cbz`/`cbnz` never mis-refines). For 32-bit
        //    compares (`!cmp.is64`), only promote to full 64-bit `Fact::Bounded` when the upper
        //    32 bits are already proven zero; otherwise record `Fact::Low32` so 64-bit `uxtx`
        //    accesses stay rejected while 32-bit `uxtw` recovers `Bounded`.
        let refine_reg_ub = |regs: &mut [Fact; 32], op: &CmpOpnd, ub: u64| {
            let Some(op_sym) = op.sym else {
                return;
            };
            if !cmp.is64 && ub > (1u64 << 32) {
                return;
            }
            for (r, &rs) in sym.iter().enumerate().take(31) {
                if rs != op_sym {
                    continue;
                }
                let upper_zero = cmp.is64 || max_value(regs[r]).is_some_and(|m| m < (1u64 << 32));
                if upper_zero {
                    regs[r] = match regs[r] {
                        Fact::DynConfined { margin, bound } => Fact::DynConfined {
                            margin,
                            bound: Some(bound.map_or(ub, |b| b.min(ub))),
                        },
                        Fact::Bounded(old) => Fact::Bounded(old.min(ub)),
                        _ => Fact::Bounded(ub),
                    };
                } else if let Ok(ub32) = u32::try_from(ub) {
                    regs[r] = match regs[r] {
                        Fact::Low32(old) => Fact::Low32(old.min(ub32)),
                        _ => Fact::Low32(ub32),
                    };
                }
            }
        };
        if let Some(k) = cmp.rhs.konst {
            let ub = match cc {
                Cond::Lo => Some(k),
                Cond::Ls => k.checked_add(1),
                _ => None,
            };
            if let Some(ub) = ub {
                refine_reg_ub(regs, &cmp.lhs, ub);
            }
        }
        if let Some(k) = cmp.lhs.konst {
            let ub = match cc {
                Cond::Hi => Some(k),
                Cond::Hs => k.checked_add(1),
                _ => None,
            };
            if let Some(ub) = ub {
                refine_reg_ub(regs, &cmp.rhs, ub);
            }
        }

        // 3. `fn_table` record type-hash equality: `cmp loaded_type, expected_hash; b.eq/ne`.
        if cc == Cond::Eq {
            if let Some((loaded_sym, rec_reg)) = record_type {
                let k = if cmp.lhs.sym == Some(loaded_sym) {
                    cmp.rhs.konst
                } else if cmp.rhs.sym == Some(loaded_sym) {
                    cmp.lhs.konst
                } else {
                    None
                };
                if let Some(k) = k {
                    if let Some(ty) = resolve_type_id(k, guest) {
                        if matches!(regs[rec_reg as usize], Fact::Record(_)) {
                            regs[rec_reg as usize] = Fact::Record(Some(ty));
                        }
                    }
                }
            }
        }
    };

    apply(taken_regs, taken_checked, c);
    apply(fall_regs, fall_checked, c.invert());
}

/// Entry-relative stack offset of `addr` if it addresses the stack frame:
/// `Some(Some(off))` for `[sp_ptr + disp]`, `Some(None)` for unknown stack offset, `None` for
/// non-stack address.
fn frame_addr(state: &State, addr: MemAddr) -> Option<Option<i64>> {
    match addr {
        MemAddr::BaseDisp { base, disp, .. } => match reg_fact(state, base, true) {
            Fact::Stack(Some(o)) => Some(o.checked_add(disp)),
            Fact::Stack(None) => Some(None),
            _ => None,
        },
        MemAddr::RegIndex { base, index, .. } => {
            if matches!(reg_fact(state, base, true), Fact::Stack(_))
                || matches!(reg_fact(state, index, false), Fact::Stack(_))
            {
                Some(None)
            } else {
                None
            }
        }
        MemAddr::Literal { .. } => None,
    }
}

/// Whether `addr` is proven disjoint from the stack frame (cannot alias spill slots).
fn is_disjoint_from_stack(state: &State, addr: MemAddr) -> bool {
    let is_non_stack = |f: Fact| {
        matches!(
            f,
            Fact::MemBase
                | Fact::WinPtr(_)
                | Fact::DynWinPtr(_)
                | Fact::Vmctx
                | Fact::Cell(_)
                | Fact::ReturnArea(_)
                | Fact::FnTableBase
                | Fact::FnTableSlot
                | Fact::Record(_)
                | Fact::PageTable
                | Fact::RipRel(_)
                | Fact::Got
        )
    };
    match addr {
        MemAddr::Literal { .. } => true,
        MemAddr::BaseDisp { base, .. } => is_non_stack(reg_fact(state, base, true)),
        MemAddr::RegIndex { base, index, .. } => {
            is_non_stack(reg_fact(state, base, true)) || is_non_stack(reg_fact(state, index, false))
        }
    }
}

/// Evaluate a GP load from `addr`, returning `(fact, optional_sym, optional_record_reg_if_type_load)`.
fn eval_load(
    state: &State,
    addr: MemAddr,
    width: u8,
    signed: bool,
    is64: bool,
    ctx: Ctx,
    slot_vals: &[(i64, Sym)],
) -> (Fact, Option<Sym>, Option<u8>) {
    // 1. PC-relative literal load (`LoadExtNameFar` / constant pool).
    if let MemAddr::Literal { target } = addr {
        if let Ok(t) = usize::try_from(target) {
            if width == 8 && !signed {
                if let Some(c) = ctx.literal_callee(t) {
                    return (Fact::FnAddr(c), None, None);
                }
                if !ctx.patched(t, 8) {
                    if let Some(v) = ctx.read_u64(t) {
                        return (Fact::Const(v as i64), None, None);
                    }
                }
            } else if width == 4 && !ctx.patched(t, 4) {
                if let Some(v) = ctx.read_i32(t) {
                    let c = if signed {
                        i64::from(v)
                    } else {
                        i64::from(v as u32)
                    };
                    return (Fact::Const(c), None, None);
                }
            }
        }
        return (Fact::Unknown, None, None);
    }

    // 2. Stack spill reload (exact 8-byte load).
    if width == 8 && !signed {
        if let Some(Some(off)) = frame_addr(state, addr) {
            let f = state.slot_get(off);
            let sv = slot_vals.iter().find(|&&(o, _)| o == off).map(|&(_, s)| s);
            return (f, sv, None);
        }
    }

    // 3. Jump table entry load: `ldrsw rd, [riprel(at), widx, uxtw #2]`
    if width == 4 && signed && is64 {
        if let MemAddr::RegIndex {
            base,
            index,
            extend: Extend::Uxtw,
            shift: 2,
        } = addr
        {
            if let (Fact::RipRel(at), Some(max_i)) = (
                reg_fact(state, base, true),
                max_value(narrow32_fact(reg_fact(state, index, false))),
            ) {
                if let (Ok(at32), Ok(n)) = (u32::try_from(at), u32::try_from(max_i + 1)) {
                    return (Fact::TableEntry { at: at32, n }, None, None);
                }
            }
        }
    }

    // 4. 8-byte loads from `vmctx`, `fn_table`, `Record`, or `Got`.
    if width == 8 && !signed {
        match addr {
            MemAddr::BaseDisp { base, disp, .. } => match reg_fact(state, base, true) {
                Fact::Vmctx => {
                    return (
                        vmctx_field(disp, &ctx.guest).map_or(Fact::Unknown, |(_, f)| f),
                        None,
                        None,
                    );
                }
                Fact::FnTableSlot if disp == 0 => return (Fact::Record(None), None, None),
                Fact::FnTableBase if disp >= 0 && disp % 8 == 0 => {
                    let own = ctx.guest.own.get((disp / 8) as usize).copied();
                    return (Fact::Record(own), None, None);
                }
                Fact::Record(ty) => match disp {
                    0 => return (Fact::Unknown, None, Some(base)),
                    8 => return (ty.map_or(Fact::Unknown, Fact::FnPtr), None, None),
                    16 if matches!(ctx.guest.abi, Abi::Kernel { .. }) => {
                        return (Fact::Got, None, None);
                    }
                    _ => return (Fact::Unknown, None, None),
                },
                Fact::Got if disp >= 0 && disp % 8 == 0 => {
                    if let Some(got) = ctx.guest.got {
                        let off = disp as u64;
                        if off.saturating_add(8) <= got.total_bytes && off >= got.call_start {
                            let rel = off - got.call_start;
                            let idx = (rel / 16) as usize;
                            if let Some(&ty) = got.call_sigs.get(idx) {
                                return (
                                    if rel.is_multiple_of(16) {
                                        Fact::FnPtr(ty)
                                    } else {
                                        Fact::Got
                                    },
                                    None,
                                    None,
                                );
                            }
                        }
                    }
                    return (Fact::Unknown, None, None);
                }
                _ => {}
            },
            MemAddr::RegIndex {
                base,
                index,
                extend,
                shift,
            } => {
                if reg_fact(state, base, true) == Fact::FnTableBase {
                    let idx_f = reg_fact(state, index, false);
                    let valid_dyn = (idx_f == Fact::FnTableIdx
                        && shift == 3
                        && matches!(extend, Extend::Uxtx | Extend::Uxtw))
                        || (idx_f == Fact::FnTableOff
                            && shift == 0
                            && matches!(extend, Extend::Uxtx));
                    if valid_dyn {
                        return (Fact::Record(None), None, None);
                    }
                    let ext = apply_extend(idx_f, extend, shift);
                    if max_value(ext).is_some() {
                        return (Fact::Record(None), None, None);
                    }
                }
            }
            MemAddr::Literal { .. } => {}
        }
    }

    // 5. Default narrow zero-extending load bounds.
    let f = if !signed {
        match width {
            1 => Fact::Bounded(256),
            2 => Fact::Bounded(65536),
            4 => Fact::Bounded(1u64 << 32),
            _ => Fact::Unknown,
        }
    } else if !is64 {
        Fact::Bounded(1u64 << 32)
    } else {
        Fact::Unknown
    };
    (f, None, None)
}

/// Core Layer-3 memory confinement policy check on AArch64: every memory access MUST land inside a
/// proven region within its extent and respect read-only vs writable rules.
#[allow(clippy::too_many_arguments)]
fn check_mem_access(
    state: &State,
    addr: MemAddr,
    width: u8,
    writes: bool,
    at: usize,
    ctx: Ctx,
    eff: Eff,
    findings: &mut Vec<Finding>,
) {
    let w = u64::from(width);
    debug_assert!(w > 0 && w <= MAX_ACCESS_WIDTH);

    // 1. PC-relative literal load: read-only inside `[0, bytes.len())`.
    if let MemAddr::Literal { target } = addr {
        if writes {
            findings.push(Finding {
                at,
                why: "store to PC-relative literal".into(),
            });
            return;
        }
        let ok = usize::try_from(target)
            .ok()
            .and_then(|t| t.checked_add(width as usize))
            .is_some_and(|end| end <= ctx.bytes.len());
        if !ok {
            findings.push(Finding {
                at,
                why: format!("PC-relative literal load out of function bounds ({target:#x})"),
            });
        }
        return;
    }

    // 2. Stack frame access (`[sp_ptr + disp]`): `[cur_sp, self_pops)` belongs entirely to this
    //    `CallConv::Tail` callee (on AArch64 the return address lives in `lr`, not at `[0, 8)`),
    //    so both incoming stack-arg reads and outgoing `return_call` stack-arg writes may touch
    //    `[0, self_pops)`.
    if let Some(off_opt) = frame_addr(state, addr) {
        match (off_opt, state.regs[reg::SP as usize]) {
            (Some(off), Fact::Stack(Some(cur))) => {
                let top = off.saturating_add(i64::from(width));
                let limit = i64::from(ctx.frame.stack_args.unwrap_or(0));
                if off < cur || top > limit {
                    findings.push(Finding {
                        at,
                        why: format!(
                            "stack {} of [{off}, {top}) outside allowed [{cur}, {limit})",
                            if writes { "write" } else { "read" }
                        ),
                    });
                }
            }
            _ => findings.push(Finding {
                at,
                why: "stack access at unknown offset or unknown sp".into(),
            }),
        }
        return;
    }

    // 3. Base + Disp accesses (`Vmctx`, `Cell`, `ReturnArea`, `FnTableBase`/`FnTableSlot`,
    //    `Record`, `Got`, `PageTable`, `WinPtr`, `DynWinPtr`, `MemBase`, `RipRel`).
    match addr {
        MemAddr::BaseDisp { base, disp, .. } => {
            let bf = reg_fact(state, base, true);
            match bf {
                Fact::MemBase => {
                    if disp < 0 {
                        findings.push(Finding {
                            at,
                            why: format!("negative displacement {disp} on mem_base"),
                        });
                        return;
                    }
                    check_window_offset(disp as u64, w, at, &ctx.guest, findings);
                }
                Fact::WinPtr(max_off) => {
                    if disp < 0 {
                        findings.push(Finding {
                            at,
                            why: format!("negative displacement {disp} on WinPtr"),
                        });
                        return;
                    }
                    match max_off.checked_add(disp as u64) {
                        Some(off) => check_window_offset(off, w, at, &ctx.guest, findings),
                        None => findings.push(Finding {
                            at,
                            why: "WinPtr offset overflow".into(),
                        }),
                    }
                }
                Fact::DynWinPtr(margin) => {
                    check_dyn_window_access(margin, disp, w, at, &ctx.guest, findings);
                }
                Fact::Vmctx => match vmctx_field(disp, &ctx.guest) {
                    Some((writable, field_fact)) => {
                        if width != 8 {
                            findings.push(Finding {
                                at,
                                why: format!("non-8-byte ({width}) access to vmctx+{disp}"),
                            });
                        } else if writes && !writable {
                            findings.push(Finding {
                                at,
                                why: format!("write to read-only vmctx field +{disp}"),
                            });
                        } else if writes && field_fact == Fact::Got {
                            // `KernelVmCtx.got` may only be written with a proven `Fact::Got`.
                            let ok = matches!(
                                eff,
                                Eff::StoreGp64 { src } if reg_fact(state, src, false) == Fact::Got
                            );
                            if !ok {
                                findings.push(Finding {
                                    at,
                                    why: "write to KernelVmCtx.got without Fact::Got provenance"
                                        .into(),
                                });
                            }
                        }
                    }
                    None => findings.push(Finding {
                        at,
                        why: format!("access to disallowed vmctx offset {disp}"),
                    }),
                },
                Fact::Cell(c) => {
                    let ok = cell_fields(c).iter().any(|&(off, cw, writable)| {
                        off == disp && cw == width && (!writes || writable)
                    });
                    if !ok {
                        findings.push(Finding {
                            at,
                            why: format!(
                                "disallowed {} of {width} bytes at {c:?}+{disp}",
                                if writes { "write" } else { "read" }
                            ),
                        });
                    }
                }
                Fact::ReturnArea(n) => {
                    let ok = disp >= 0
                        && (disp as u64)
                            .checked_add(w)
                            .is_some_and(|end| end <= u64::from(n) * 8);
                    if !ok {
                        findings.push(Finding {
                            at,
                            why: format!(
                                "sret ReturnArea access [{disp}, +{w}) out of [0, {})",
                                u64::from(n) * 8
                            ),
                        });
                    }
                }
                Fact::FnTableSlot => {
                    if writes || disp != 0 || width != 8 {
                        findings.push(Finding {
                            at,
                            why: "invalid fn_table slot access (must be 8-byte read at +0)".into(),
                        });
                    }
                }
                Fact::FnTableBase => {
                    let ok = !writes
                        && width == 8
                        && disp >= 0
                        && disp % 8 == 0
                        && ((disp as u64) / 8) < ctx.guest.table;
                    if !ok {
                        findings.push(Finding {
                            at,
                            why: format!(
                                "invalid static fn_table access at +{disp} (width {width})"
                            ),
                        });
                    }
                }
                Fact::Record(_) => {
                    let max_off = if matches!(ctx.guest.abi, Abi::Kernel { .. }) {
                        16
                    } else {
                        8
                    };
                    let ok = !writes && width == 8 && (disp == 0 || disp == 8 || disp == max_off);
                    if !ok {
                        findings.push(Finding {
                            at,
                            why: format!("invalid fn_table Record access at +{disp}"),
                        });
                    }
                }
                Fact::Got => {
                    let ok = !writes
                        && width == 8
                        && disp >= 0
                        && disp % 8 == 0
                        && ctx
                            .guest
                            .got
                            .is_some_and(|g| (disp as u64).saturating_add(8) <= g.total_bytes);
                    if !ok {
                        findings.push(Finding {
                            at,
                            why: format!("invalid PIC GOT access at +{disp}"),
                        });
                    }
                }
                Fact::PageTable => {
                    let pages = ctx.guest.window.map_or(0, |win| win.pages);
                    let ok =
                        !writes && width == 1 && pages > 0 && disp >= 0 && (disp as u64) <= pages;
                    if !ok {
                        findings.push(Finding {
                            at,
                            why: format!("invalid demand-paged table access at +{disp}"),
                        });
                    }
                }
                Fact::PagePtr(max_off) => {
                    let pages = ctx.guest.window.map_or(0, |win| win.pages);
                    let ok = !writes
                        && width == 1
                        && pages > 0
                        && disp >= 0
                        && max_off
                            .checked_add(disp as u64)
                            .is_some_and(|off| off <= pages);
                    if !ok {
                        findings.push(Finding {
                            at,
                            why: format!(
                                "invalid demand-paged table pointer access (max_off={max_off}, disp={disp}, pages={pages})"
                            ),
                        });
                    }
                }
                Fact::RipRel(off) => {
                    let ok = !writes
                        && off.checked_add(disp).is_some_and(|t| {
                            usize::try_from(t)
                                .ok()
                                .and_then(|u| u.checked_add(width as usize))
                                .is_some_and(|end| end <= ctx.bytes.len())
                        });
                    if !ok {
                        findings.push(Finding {
                            at,
                            why: format!("invalid rodata access at rip+{off}+{disp}"),
                        });
                    }
                }
                _ => findings.push(Finding {
                    at,
                    why: format!(
                        "memory access through x{base} of unrecognized provenance ({bf:?})"
                    ),
                }),
            }
        }
        MemAddr::RegIndex {
            base,
            index,
            extend,
            shift,
        } => {
            let bf = reg_fact(state, base, true);
            let idx_raw = reg_fact(state, index, false);
            let idx_eff = apply_extend(idx_raw, extend, shift);
            let page = crate::mem::page_size() as u64;
            let reserved_is_guard = ctx
                .guest
                .window
                .is_some_and(|w| w.min_reserved >= page && w.min_reserved.is_multiple_of(page));
            let is_guard =
                |f: Fact| f == Fact::MemGuard || (reserved_is_guard && f == Fact::MemReserved);
            match bf {
                Fact::MemBase => {
                    // Dynamic window access `[mem_base, idx]` (unshifted 64-bit `DynConfined` or
                    // `MemGuard`)!
                    if shift == 0 && matches!(extend, Extend::Uxtx) {
                        if let Fact::DynConfined { margin, .. } = idx_raw {
                            check_dyn_window_access(margin, 0, w, at, &ctx.guest, findings);
                            return;
                        }
                        if is_guard(idx_raw) {
                            check_dyn_window_access(
                                crate::mem::trailing_guard() as u64,
                                0,
                                w,
                                at,
                                &ctx.guest,
                                findings,
                            );
                            return;
                        }
                    }
                    match max_value(idx_eff) {
                        Some(max_off) => check_window_offset(max_off, w, at, &ctx.guest, findings),
                        None => findings.push(Finding {
                            at,
                            why: format!(
                                "unconfined indexed window access (idx={idx_raw:?}, extend={extend:?}, shift={shift})"
                            ),
                        }),
                    }
                }
                Fact::WinPtr(base_off) => {
                    if shift == 0 && matches!(extend, Extend::Uxtx) {
                        if let Ok(disp) = i64::try_from(base_off) {
                            match idx_raw {
                                Fact::DynConfined { margin, .. } => {
                                    check_dyn_window_access(
                                        margin, disp, w, at, &ctx.guest, findings,
                                    );
                                    return;
                                }
                                f if is_guard(f) => {
                                    check_dyn_window_access(
                                        crate::mem::trailing_guard() as u64,
                                        disp,
                                        w,
                                        at,
                                        &ctx.guest,
                                        findings,
                                    );
                                    return;
                                }
                                _ => {}
                            }
                        }
                    }
                    match max_value(idx_eff).and_then(|m| base_off.checked_add(m)) {
                        Some(max_off) => check_window_offset(max_off, w, at, &ctx.guest, findings),
                        None => findings.push(Finding {
                            at,
                            why: format!(
                                "unconfined indexed WinPtr({base_off}) window access (idx={idx_raw:?}, extend={extend:?}, shift={shift})"
                            ),
                        }),
                    }
                }
                Fact::DynWinPtr(margin) => match max_value(idx_eff).and_then(|m| i64::try_from(m).ok()) {
                    Some(disp) => check_dyn_window_access(margin, disp, w, at, &ctx.guest, findings),
                    None => findings.push(Finding {
                        at,
                        why: format!(
                            "unconfined indexed DynWinPtr({margin}) access (idx={idx_raw:?}, extend={extend:?}, shift={shift})"
                        ),
                    }),
                },
                Fact::FnTableBase => {
                    let valid_dyn = !writes
                        && width == 8
                        && ((idx_raw == Fact::FnTableIdx
                            && shift == 3
                            && matches!(extend, Extend::Uxtx | Extend::Uxtw))
                            || (idx_raw == Fact::FnTableOff
                                && shift == 0
                                && matches!(extend, Extend::Uxtx)));
                    let valid_static = !writes
                        && width == 8
                        && shift == 3
                        && max_value(apply_extend(idx_raw, extend, 0))
                            .is_some_and(|m| m < ctx.guest.table);
                    if !valid_dyn && !valid_static {
                        findings.push(Finding {
                            at,
                            why: format!(
                                "invalid indexed fn_table access (idx={idx_raw:?}, extend={extend:?}, shift={shift})"
                            ),
                        });
                    }
                }
                Fact::PageTable => {
                    let pages = ctx.guest.window.map_or(0, |win| win.pages);
                    let ok = !writes
                        && width == 1
                        && pages > 0
                        && max_value(idx_eff).is_some_and(|m| m <= pages);
                    if !ok {
                        findings.push(Finding {
                            at,
                            why: format!("invalid indexed demand-paged table access ({idx_eff:?})"),
                        });
                    }
                }
                Fact::RipRel(off) => {
                    // Jump-table entry load `[table, widx, uxtw #2]` or constant-pool indexed read.
                    let ok = !writes
                        && usize::try_from(off).is_ok_and(|base_u| {
                            max_value(idx_eff)
                                .and_then(|m| usize::try_from(m).ok())
                                .and_then(|m| base_u.checked_add(m))
                                .and_then(|hi| hi.checked_add(width as usize))
                                .is_some_and(|end| end <= ctx.bytes.len())
                        });
                    if !ok {
                        findings.push(Finding {
                            at,
                            why: format!(
                                "indexed rodata access past function bounds (off={off}, idx={idx_eff:?})"
                            ),
                        });
                    }
                }
                _ if shift == 0 && matches!(extend, Extend::Uxtx) && idx_raw == Fact::MemBase => {
                    // Commuted `[confined_off, mem_base]`.
                    if let Fact::DynConfined { margin, .. } = bf {
                        check_dyn_window_access(margin, 0, w, at, &ctx.guest, findings);
                        return;
                    }
                    if is_guard(bf) {
                        check_dyn_window_access(
                            crate::mem::trailing_guard() as u64,
                            0,
                            w,
                            at,
                            &ctx.guest,
                            findings,
                        );
                        return;
                    }
                    match max_value(bf) {
                        Some(max_off) => check_window_offset(max_off, w, at, &ctx.guest, findings),
                        None => findings.push(Finding {
                            at,
                            why: format!("unconfined commuted indexed window access (base={bf:?})"),
                        }),
                    }
                }
                _ if shift == 0 && matches!(extend, Extend::Uxtx) && idx_raw == Fact::PageTable => {
                    let pages = ctx.guest.window.map_or(0, |win| win.pages);
                    let ok = !writes
                        && width == 1
                        && pages > 0
                        && max_value(bf).is_some_and(|m| m <= pages);
                    if !ok {
                        findings.push(Finding {
                            at,
                            why: format!("invalid commuted demand-paged table access ({bf:?})"),
                        });
                    }
                }
                _ => findings.push(Finding {
                    at,
                    why: format!(
                        "indexed memory access through x{base} of unrecognized provenance ({bf:?})"
                    ),
                }),
            }
        }
        MemAddr::Literal { .. } => unreachable!(),
    }
}

/// Check that a static/bounded window offset `max_off` + access `width` stays within the window
/// reservation (`[0, guard_offset + trailing_guard)` for `BakedImmediate`, or `[0, min_reserved)`
/// for `DynamicVmCtx`).
fn check_window_offset(
    max_off: u64,
    width: u64,
    at: usize,
    guest: &Guest,
    findings: &mut Vec<Finding>,
) {
    let Some(win) = guest.window else {
        findings.push(Finding {
            at,
            why: "window access in a memoryless module".into(),
        });
        return;
    };
    let guard_slack = crate::mem::trailing_guard() as u64;
    let limit = match guest.abi {
        Abi::Kernel {
            dynamic_window: true,
        } => win.min_reserved,
        _ => win.guard_offset.saturating_add(guard_slack),
    };
    if max_off.checked_add(width).is_none_or(|end| end > limit) {
        findings.push(Finding {
            at,
            why: format!(
                "window access [max_off={max_off:#x}, width={width}] reaches past the reservation ({limit:#x})"
            ),
        });
    }
}

/// Check a `BoundMode::DynamicVmCtx` window access through `DynWinPtr(margin)` / `DynConfined`.
fn check_dyn_window_access(
    margin: u64,
    disp: i64,
    width: u64,
    at: usize,
    guest: &Guest,
    findings: &mut Vec<Finding>,
) {
    if guest.window.is_none() {
        findings.push(Finding {
            at,
            why: "dynamic window access in a memoryless module".into(),
        });
        return;
    }
    let guard_slack = crate::mem::trailing_guard() as u64;
    let ok = disp >= 0
        && (disp as u64)
            .checked_add(width)
            .is_some_and(|need| need <= margin && need <= guard_slack);
    if !ok {
        findings.push(Finding {
            at,
            why: format!(
                "dynamic window access (disp={disp}, width={width}) exceeds DynConfined margin ({margin}) or guard slack ({guard_slack})"
            ),
        });
    }
}

/// Resolve an indirect call/tail-call target register `rn` (`Fact::FnAddr` or `Fact::FnPtr`).
fn indirect_callee(state: &State, rn: u8, ctx: Ctx) -> Option<Contract> {
    const AARCH64_FN_TABLE_DISPATCH: Contract = Contract {
        clobbers: AARCH64_CLOBBERS,
        pops: Some(0),
        abi: CallAbi::Aarch64Tail,
        args: &[],
        safepoint: false,
        ret: Ret::Unknown,
    };
    match state.regs[rn as usize & 31] {
        Fact::FnAddr(c) => Some(c),
        Fact::FnPtr(ty) => match ctx.guest.types.get(ty as usize) {
            Some(c) => *c,
            None => Some(AARCH64_FN_TABLE_DISPATCH),
        },
        _ => None,
    }
}

/// Check a call's tagged arguments against `c.arg_regs()` on AArch64.
fn check_args(c: &Contract, state: &State, at: usize, findings: &mut Vec<Finding>) {
    let arg_regs = c.arg_regs();
    for (i, &tag) in c.args.iter().enumerate() {
        let fact = arg_regs
            .get(i)
            .map_or(Fact::Unknown, |&r| state.regs[r as usize]);
        let ok = match tag {
            ArgTag::Any => true,
            ArgTag::Vmctx => fact == Fact::Vmctx,
            ArgTag::StackSlot { len, .. } => match (fact, state.regs[reg::SP as usize]) {
                (Fact::Stack(Some(off)), Fact::Stack(Some(cur))) => {
                    off >= cur && off.checked_add(i64::from(len)).is_some_and(|top| top <= 0)
                }
                _ => false,
            },
            ArgTag::JmpBuf => fact == Fact::JmpBuf,
            ArgTag::FuelCell => fact == Fact::Cell(Cell::Fuel),
            // On aarch64, `get_frame_pointer` reads `x29` (`fp`), which points to the saved
            // `(fp, lr)` frame record (`[off] = Saved(29)`, `[off + 8] = RetAddr`) in this frame.
            ArgTag::FramePointer => match fact {
                Fact::Stack(Some(off)) if off <= -16 => {
                    state.slot_get(off) == Fact::Saved(reg::FP)
                        && state.slot_get(off + 8) == Fact::RetAddr
                }
                _ => false,
            },
        };
        if !ok {
            findings.push(Finding {
                at,
                why: format!("call argument {i} is {fact:?}, not {tag:?}"),
            });
        }
    }
}

/// Check function exit invariants: `sp == Stack(Some(self_pops - exit_pops))`, `lr == RetAddr`,
/// and every callee-saved register `x19..=x29 == Saved(r)`.
fn check_exit(state: &State, at: usize, exit_pops: u32, frame: Frame, findings: &mut Vec<Finding>) {
    let want_sp = i64::from(frame.stack_args.unwrap_or(0)) - i64::from(exit_pops);
    if state.regs[reg::SP as usize] != Fact::Stack(Some(want_sp)) {
        findings.push(Finding {
            at,
            why: format!(
                "exit with sp not restored ({:?}, expected Stack(Some({want_sp})))",
                state.regs[reg::SP as usize]
            ),
        });
    }
    if state.regs[reg::LR as usize] != Fact::RetAddr {
        findings.push(Finding {
            at,
            why: format!(
                "exit without intact return address in x30/lr ({:?})",
                state.regs[reg::LR as usize]
            ),
        });
    }
    for r in reg::CALLEE_SAVED {
        if state.regs[r as usize] != Fact::Saved(r) {
            findings.push(Finding {
                at,
                why: format!(
                    "exit without restoring callee-saved x{r} ({:?})",
                    state.regs[r as usize]
                ),
            });
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use crate::validate::{contract_for, Arch, WindowLayout};
    use cranelift_codegen::binemit::Reloc as R;
    use cranelift_codegen::ir::{
        condcodes::IntCC, types, AbiParam, ExtFuncData, ExternalName, InstBuilder, JumpTableData,
        MemFlags, Signature, StackSlotData, StackSlotKind, TrapCode, UserExternalName,
    };
    use cranelift_codegen::isa::{CallConv, OwnedTargetIsa};
    use cranelift_codegen::settings::{self, Configurable};
    use cranelift_codegen::Context;
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

    fn aarch64_isa(triple: &str) -> OwnedTargetIsa {
        let mut fb = settings::builder();
        fb.set("opt_level", "speed").unwrap();
        fb.set("enable_probestack", "false").unwrap();
        let mut isa_b = cranelift_codegen::isa::lookup_by_name(triple)
            .expect("aarch64 ISA enabled via cranelift-codegen/arm64 dev-dep");
        if triple.contains("apple") {
            // Match `cranelift-native` on real Apple Silicon hardware (macos-latest).
            for feat in [
                "has_lse",
                "has_pauth",
                "has_fp16",
                "sign_return_address",
                "sign_return_address_with_bkey",
            ] {
                isa_b.enable(feat).unwrap();
            }
        }
        isa_b
            .finish(settings::Flags::new(fb))
            .expect("finish aarch64 isa")
    }

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn has(f: &[Finding], needle: &str) -> bool {
        f.iter().any(|x| x.why.contains(needle))
    }

    #[test]
    fn aarch64_decoder_rejects_privileged_and_system_instructions() {
        for (name, word) in [
            ("svc #0", 0xD400_0001u32),
            ("hvc #0", 0xD400_0002),
            ("smc #0", 0xD400_0003),
            ("hlt #0", 0xD440_0000),
            ("eret", 0xD69F_03E0),
            ("ret x1 (non-lr)", 0xD65F_0020),
            ("mrs x0, tpidr_el0", 0xD53B_D040),
            ("msr tpidr_el0, x0", 0xD51B_D040),
            ("dc zva, x0", 0xD50B_7420),
            ("unallocated 0x1000_0000? no 0x0200_0000", 0x0200_0000),
        ] {
            let d = decode(word, 0);
            assert!(
                !d.allowed,
                "default-deny A64 decoder accepted forbidden {name} (0x{word:08x}): {d:?}"
            );
        }
        // Safe hints/barriers/traps MUST be allowed:
        for (name, word) in [
            ("nop", 0xD503_201Fu32),
            ("csdb", 0xD503_229F),
            ("dmb ish", 0xD503_3BBF),
            ("bti c", 0xD503_245F),
            ("paciasp", 0xD503_233F),
            ("udf #0", 0x0000_0000),
            ("brk #0xf000", 0xD43E_0000),
            ("ret", 0xD65F_03C0),
        ] {
            let d = decode(word, 0);
            assert!(d.allowed, "A64 decoder rejected safe {name}: {d:?}");
        }
    }

    #[test]
    fn aarch64_contracts_cover_tail_sysv_apple_and_preserve_all() {
        let sig = |cc, params: &[types::Type], rets: &[types::Type]| {
            let mut s = Signature::new(cc);
            s.params = params.iter().map(|&t| AbiParam::new(t)).collect();
            s.returns = rets.iter().map(|&t| AbiParam::new(t)).collect();
            s
        };
        let tail = contract_for(Arch::Aarch64, &sig(CallConv::Tail, &[types::I64; 8], &[]))
            .expect("tail contract");
        assert_eq!(tail.abi, CallAbi::Aarch64Tail);
        assert_eq!(tail.arg_regs(), &[2, 3, 4, 5, 6, 7]);
        assert_eq!(tail.pops, Some(16));
        assert_eq!(tail.clobbers, AARCH64_CLOBBERS);

        for cc in [CallConv::SystemV, CallConv::AppleAarch64] {
            let c = contract_for(Arch::Aarch64, &sig(cc, &[types::I64; 6], &[types::I64]))
                .expect("aapcs64 contract");
            assert_eq!(c.abi, CallAbi::Aapcs64);
            assert_eq!(c.arg_regs(), &[0, 1, 2, 3, 4, 5, 6, 7]);
            assert_eq!(c.pops, Some(0));
            assert_eq!(c.clobbers, AARCH64_CLOBBERS);
        }

        let pa_void = contract_for(
            Arch::Aarch64,
            &sig(CallConv::PreserveAll, &[types::I64], &[]),
        )
        .expect("preserve_all void");
        assert_eq!(pa_void.clobbers, crate::validate::AARCH64_LR_BIT);
    }

    #[test]
    fn aarch64_security_pins_reject_escapes() {
        let win = Some(WindowLayout {
            mask: (1u64 << 16) - 1,
            guard_offset: 1u64 << 16,
            min_reserved: 1u64 << 16,
            pages: 16,
        });
        let guest = Guest {
            abi: Abi::Kernel {
                dynamic_window: false,
            },
            window: win,
            table: 4,
            types: &[],
            own: &[],
            type_hashes: &[],
            got: None,
        };
        let frame0 = Frame {
            stack_args: Some(0),
            sret_results: None,
        };

        // 1. Forged return address (`mov x30, x4; ret`).
        let forged_lr = words_to_bytes(&[
            0xAA04_03FE, // mov x30, x4
            0xD65F_03C0, // ret
        ]);
        let f = check(&forged_lr, &[], Entry::Guest(&guest), frame0);
        assert!(has(&f, "intact return address"), "{f:?}");

        // 2. Clobbered callee-saved `x19` (`movz x19, #1; ret`).
        let clob_x19 = words_to_bytes(&[
            0xD280_0033, // movz x19, #1
            0xD65F_03C0, // ret
        ]);
        let f = check(&clob_x19, &[], Entry::Guest(&guest), frame0);
        assert!(has(&f, "restoring callee-saved x19"), "{f:?}");

        // 3. Unrestored `sp` at exit (`sub sp, sp, #16; ret`).
        let bad_sp = words_to_bytes(&[
            0xD100_43FF, // sub sp, sp, #16
            0xD65F_03C0, // ret
        ]);
        let f = check(&bad_sp, &[], Entry::Guest(&guest), frame0);
        assert!(has(&f, "sp not restored"), "{f:?}");

        // 4. Frame descending past RED_ZONE (`sub sp, sp, #0x4000; sub sp, sp, #16; add sp, ...; ret`).
        let past_rz = words_to_bytes(&[
            0xD140_13FF, // sub sp, sp, #(4 << 12) = 0x4000
            0xD100_43FF, // sub sp, sp, #16 (now -0x4010!)
            0x9100_43FF, // add sp, sp, #16
            0x9140_13FF, // add sp, sp, #0x4000
            0xD65F_03C0, // ret
        ]);
        let f = check(&past_rz, &[], Entry::Guest(&guest), frame0);
        assert!(has(&f, "past the red zone"), "{f:?}");

        // 5. Unconfined window access using `sxtw` sign-extended index (CVE-2021-32629 shape):
        //    ldr x8, [x2, #24]  (OFF_MEM_BASE = 24)
        //    ldr x0, [x8, w4, sxtw]
        //    ret
        let sxtw_escape = words_to_bytes(&[
            0xF940_0C48, // ldr x8, [x2, #24]
            0xF864_C900, // ldr x0, [x8, w4, sxtw] (opt=110, S=0)
            0xD65F_03C0, // ret
        ]);
        let f = check(&sxtw_escape, &[], Entry::Guest(&guest), frame0);
        assert!(has(&f, "unconfined indexed window access"), "{f:?}");

        // 6. Write to read-only `vmctx` field (`OFF_MEM_BASE = 24`).
        let ro_vmctx = words_to_bytes(&[
            0xF900_0C44, // str x4, [x2, #24]
            0xD65F_03C0, // ret
        ]);
        let f = check(&ro_vmctx, &[], Entry::Guest(&guest), frame0);
        assert!(has(&f, "write to read-only vmctx field"), "{f:?}");

        // 7. Call not dominated by I5 stack check (`stp x29,x30,[sp,#-16]!; bl sym; ldp ...; ret`).
        let unguarded_call = words_to_bytes(&[
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0x9400_0000, // bl 0 (relocated)
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            0xD65F_03C0, // ret
        ]);
        let reloc = Reloc {
            at: 4,
            kind: R::Arm64Call,
            addend: 0,
            callee: Some(Contract {
                clobbers: AARCH64_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::Aapcs64,
                args: &[],
                safepoint: false,
                ret: Ret::Unknown,
            }),
        };
        let f = check(&unguarded_call, &[reloc], Entry::Guest(&guest), frame0);
        assert!(
            has(&f, "not dominated by the stack-overflow check"),
            "{f:?}"
        );

        // 8. Forged `vmctx` passed to AAPCS64 host call (`x0` is unknown, not `Vmctx`).
        let forged_vmctx = words_to_bytes(&[
            0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
            0x9400_0000, // bl sym (safepoint=true to isolate arg check)
            0xA8C1_7BFD, // ldp x29, x30, [sp], #16
            0xD65F_03C0, // ret
        ]);
        let reloc_vmctx = Reloc {
            at: 4,
            kind: R::Arm64Call,
            addend: 0,
            callee: Some(Contract {
                clobbers: AARCH64_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::Aapcs64,
                args: &[ArgTag::Vmctx],
                safepoint: true,
                ret: Ret::Unknown,
            }),
        };
        let f = check(&forged_vmctx, &[reloc_vmctx], Entry::Guest(&guest), frame0);
        assert!(has(&f, "call argument 0 is Unknown, not Vmctx"), "{f:?}");

        // 9. Unclamped `sub x9, mem_reserved, #7` without saturating clamp must NOT produce
        //    `Fact::DynLimit` (if `mem_reserved == 0`, wrapping subtraction would admit all addrs!).
        let dyn_guest = Guest {
            abi: Abi::Kernel {
                dynamic_window: true,
            },
            window: Some(WindowLayout {
                mask: 0,
                guard_offset: 0,
                min_reserved: 0,
                pages: 0,
            }),
            table: 0,
            types: &[],
            own: &[],
            type_hashes: &[],
            got: None,
        };
        let unclamped_dyn = words_to_bytes(&[
            0xF940_0C48, // ldr x8, [x2, #24]    (MemBase)
            0xF940_1049, // ldr x9, [x2, #32]    (MemReserved)
            0xD282_000A, // movz x10, #4096      (page)
            0xEB0A_013F, // cmp x9, x10
            0x9A8A_812A, // csel x10, x9, x10, hi (MemGuard)
            0xD100_1D29, // sub x9, x9, #7       (UNCLAMPED! wraps if mem_reserved < 7!)
            0xEB09_009F, // cmp x4, x9
            0x9A84_2149, // csel x9, x10, x4, hs
            0xF869_6900, // ldr x0, [x8, x9]
            0xD65F_03C0, // ret
        ]);
        let f = check(&unclamped_dyn, &[], Entry::Guest(&dyn_guest), frame0);
        assert!(has(&f, "unconfined indexed window access"), "{f:?}");

        // 10. 32-bit `cmp w4, #8; b.hs trap` only bounds the low 32 bits (`Fact::Low32(8)`):
        //     a 64-bit `uxtx` access `[x8, x4]` must be REJECTED (upper 32 bits of `x4` could be
        //     non-zero!), whereas a 32-bit zero-extended `[x8, w4, uxtw]` access is ACCEPTED.
        let low32_escape = words_to_bytes(&[
            0xF940_0C48, // ldr x8, [x2, #24]    (MemBase)
            0x7100_209F, // cmp w4, #8           (32-bit compare!)
            0x5400_0062, // b.hs +12 -> brk
            0xF864_6900, // ldr x0, [x8, x4]     (64-bit uxtx -> ESCAPE if x4 >= 2^32!)
            0xD65F_03C0, // ret
            0xD420_0000, // brk #0
        ]);
        let f = check(&low32_escape, &[], Entry::Guest(&guest), frame0);
        assert!(has(&f, "unconfined indexed window access"), "{f:?}");

        let low32_uxtw_ok = words_to_bytes(&[
            0xF940_0C48, // ldr x8, [x2, #24]    (MemBase)
            0x7100_209F, // cmp w4, #8
            0x5400_0062, // b.hs +12 -> brk
            0xF864_4900, // ldr x0, [x8, w4, uxtw] (zero-extends low 32 bits -> Bounded(8))
            0xD65F_03C0, // ret
            0xD420_0000, // brk #0
        ]);
        let f = check(&low32_uxtw_ok, &[], Entry::Guest(&guest), frame0);
        assert!(f.is_empty(), "uxtw after 32-bit cmp should validate: {f:?}");

        // 11. FP/SIMD-to-GP writes (`umov`, `smov`, fixed-point `fcvtzs`, `fjcvtzs`) MUST clear
        //     provenance in `Rd` (never decode as `Eff::NoGp`).
        for (name, insn) in [
            ("umov w2, v0.s[0]", 0x0E04_3C02u32),
            ("umov x2, v0.d[0]", 0x4E08_3C02u32),
            ("smov x2, v0.s[0]", 0x4E04_2C02u32),
            ("fcvtzs x2, d0, #1", 0x9E58_FC02u32),
            ("fjcvtzs w2, d0", 0x1E7E_0002u32),
        ] {
            let clobber_vmctx = words_to_bytes(&[
                insn,        // overwrites x2 (Vmctx) from SIMD/FP register!
                0xF940_0C48, // ldr x8, [x2, #24] (MUST reject: x2 is no longer Vmctx!)
                0xD65F_03C0, // ret
            ]);
            let f = check(&clobber_vmctx, &[], Entry::Guest(&guest), frame0);
            assert!(
                has(&f, "unrecognized provenance"),
                "{name} failed to clobber Vmctx in x2: {f:?}"
            );
        }

        // 12. 64-bit rotated bitmask immediates (`esize == 64, r != 0`) MUST decode accurately
        //     (never collapse to 0 via `1u64.wrapping_shl(64) - 1`). In particular,
        //     `and x4, x4, #0xffff_ffff_0000_0000` (`N=1, immr=32, imms=31`) must NOT claim
        //     `Bounded(1)` and admit `[mem_base, x4]`!
        assert_eq!(
            decode_bitmask_imm(true, 1, 32, 31),
            Some(0xffff_ffff_0000_0000)
        );
        assert_eq!(decode_bitmask_imm(true, 1, 51, 3), Some(122_880));
        let rotated_and_escape = words_to_bytes(&[
            0xF940_0C48, // ldr x8, [x2, #24]                    (MemBase)
            0x9260_7C84, // and x4, x4, #0xffff_ffff_0000_0000   (N=1, immr=32, imms=31)
            0xF864_6900, // ldr x0, [x8, x4]                     (MUST reject!)
            0xD65F_03C0, // ret
        ]);
        let f = check(&rotated_and_escape, &[], Entry::Guest(&guest), frame0);
        assert!(
            has(&f, "reaches past the reservation"),
            "64-bit rotated AND mask bypassed window check: {f:?}"
        );

        // 13. I2 jump-table entry integrity (`#3459`): every entry in an in-code `JTSequence`
        //     must resolve to an aligned, in-bounds block leader inside the function.
        let valid_jt = words_to_bytes(&[
            0x7100_089F, // +0x00: cmp w4, #2
            0x5400_00E2, // +0x04: b.hs +0x20 (ret)
            0x1000_0089, // +0x08: adr x9, #16 (+0x18)
            0xB8A4_592A, // +0x0c: ldrsw x10, [x9, w4, uxtw #2]
            0x8B0A_0129, // +0x10: add x9, x9, x10
            0xD61F_0120, // +0x14: br x9
            0x0000_0008, // +0x18: entry[0] = +8 -> +0x20 (ret)
            0x0000_0008, // +0x1c: entry[1] = +8 -> +0x20 (ret)
            0xD65F_03C0, // +0x20: ret
        ]);
        let f = check(&valid_jt, &[], Entry::Guest(&guest), frame0);
        assert!(f.is_empty(), "valid JTSequence should pass: {f:?}");

        let oob_jt = words_to_bytes(&[
            0x7100_089F, // +0x00: cmp w4, #2
            0x5400_00E2, // +0x04: b.hs +0x20 (ret)
            0x1000_0089, // +0x08: adr x9, #16 (+0x18)
            0xB8A4_592A, // +0x0c: ldrsw x10, [x9, w4, uxtw #2]
            0x8B0A_0129, // +0x10: add x9, x9, x10
            0xD61F_0120, // +0x14: br x9
            0x0000_0008, // +0x18: entry[0] = +8 -> +0x20 (ret)
            0x0000_0400, // +0x1c: entry[1] = +0x400 -> OOB!
            0xD65F_03C0, // +0x20: ret
        ]);
        let f = check(&oob_jt, &[], Entry::Guest(&guest), frame0);
        assert!(
            has(&f, "jump-table entry"),
            "OOB JTSequence entry was accepted: {f:?}"
        );

        // 14. 64-bit alignment mask (`and x1, x1, #-4`) on a 32-bit zero-extended guest index
        //     preserves the `< 2^32` upper bound under `#3412` DynamicVmCtx elision.
        let dyn_guest = Guest {
            abi: Abi::Kernel {
                dynamic_window: true,
            },
            window: Some(WindowLayout {
                mask: 0xffff,
                guard_offset: 0x10000,
                min_reserved: 1u64 << 33,
                pages: 0,
            }),
            table: 0,
            types: &[],
            own: &[],
            type_hashes: &[],
            got: None,
        };
        let aligned_u32_atomic = words_to_bytes(&[
            0xF940_0C48, // ldr x8, [x2, #24]       (MemBase)
            0x2A04_03E1, // mov w1, w4              (Bounded(1 << 32))
            0x927E_F421, // and x1, x1, #-4         (still Bounded(1 << 32))
            0x9100_D021, // add x1, x1, #52         (Bounded((1 << 32) + 52))
            0x8B01_0101, // add x1, x8, x1          (WinPtr(0xffff_ffff + 52))
            0x889F_FC24, // stlr w4, [x1]           (<= min_reserved = 8 GiB)
            0xD65F_03C0, // ret
        ]);
        let f = check(&aligned_u32_atomic, &[], Entry::Guest(&dyn_guest), frame0);
        assert!(
            f.is_empty(),
            "64-bit alignment mask on u32 index under DynamicVmCtx rejected: {f:?}"
        );

        // 15. Cross-block affine `slot_copies` (`#3400`): `slot[16] = slot[8] + 40` in block 0
        //     allows block 1 to compare reloaded `slot[16]` against `mem_reserved` and select
        //     rematerialized `slot[8] + 40` in `csel` — AND clobbering `slot[8]` before block 1
        //     MUST break the tie and reject the access.
        let page_movz = 0xD280_000Au32 | (((crate::mem::page_size() as u32) & 0xffff) << 5);
        let slot_copy_ok = words_to_bytes(&[
            0xD100_83FF, // sub sp, sp, #32
            0xF940_0C48, // ldr x8, [x2, #24]       (MemBase)
            0xF940_1049, // ldr x9, [x2, #32]       (MemReserved)
            page_movz,   // movz x10, #page_size
            0xEB0A_013F, // cmp x9, x10
            0x9A8A_812A, // csel x10, x9, x10, hi   (MemGuard)
            0xF900_07E4, // str x4, [sp, #8]        (slot[8] = x4)
            0x9100_A085, // add x5, x4, #40
            0xF900_0BE5, // str x5, [sp, #16]       (slot[16] = slot[8] + 40)
            0x1400_0001, // b +4 (force block split)
            0xF940_07EB, // ldr x11, [sp, #8]
            0x9100_A16B, // add x11, x11, #40       (x11 = slot[8] + 40)
            0xF940_0BEC, // ldr x12, [sp, #16]      (x12 = slot[16] == x11)
            0xEB09_019F, // cmp x12, x9
            0x9A8B_214D, // csel x13, x10, x11, hs  (selects x11 using x12's comparison)
            0xF86D_6900, // ldr x0, [x8, x13]
            0x9100_83FF, // add sp, sp, #32
            0xD65F_03C0, // ret
        ]);
        let f = check(&slot_copy_ok, &[], Entry::Guest(&dyn_guest), frame0);
        assert!(
            f.is_empty(),
            "valid cross-block slot_copies rematerialization rejected: {f:?}"
        );

        let slot_copy_clobbered = words_to_bytes(&[
            0xD100_83FF, // sub sp, sp, #32
            0xF940_0C48, // ldr x8, [x2, #24]
            0xF940_1049, // ldr x9, [x2, #32]
            page_movz,   // movz x10, #page_size
            0xEB0A_013F, // cmp x9, x10
            0x9A8A_812A, // csel x10, x9, x10, hi
            0xF900_07E4, // str x4, [sp, #8]
            0x9100_A085, // add x5, x4, #40
            0xF900_0BE5, // str x5, [sp, #16]
            0xF900_07E6, // str x6, [sp, #8]        (CLOBBER slot[8] — breaks tie!)
            0x1400_0001, // b +4
            0xF940_07EB, // ldr x11, [sp, #8]       (now x6, NOT x4!)
            0x9100_A16B, // add x11, x11, #40       (x6 + 40, UNCHECKED!)
            0xF940_0BEC, // ldr x12, [sp, #16]
            0xEB09_019F, // cmp x12, x9
            0x9A8B_214D, // csel x13, x10, x11, hs
            0xF86D_6900, // ldr x0, [x8, x13]       (MUST REJECT!)
            0x9100_83FF, // add sp, sp, #32
            0xD65F_03C0, // ret
        ]);
        let f = check(&slot_copy_clobbered, &[], Entry::Guest(&dyn_guest), frame0);
        assert!(
            has(&f, "unconfined indexed window access"),
            "clobbered slot_copies tie escaped rejection: {f:?}"
        );

        // 16. Direct `MemReserved` OOB guard without `umax` when `min_reserved` is a page-aligned
        //     multiple `>= page_size` (#3578): accepted for `dyn_guest`, rejected when
        //     `min_reserved == 0` (PIC / guest-JIT units).
        let direct_guard = words_to_bytes(&[
            0xF940_0C48, // ldr x8, [x2, #24]       (MemBase)
            0xF940_1049, // ldr x9, [x2, #32]       (MemReserved)
            0xEB09_009F, // cmp x4, x9
            0x9A84_212A, // csel x10, x9, x4, hs    (OOB -> MemReserved directly)
            0xF86A_6900, // ldr x0, [x8, x10]
            0xD65F_03C0, // ret
        ]);
        let f_ok = check(&direct_guard, &[], Entry::Guest(&dyn_guest), frame0);
        assert!(
            f_ok.is_empty(),
            "aarch64 direct MemReserved guard with page-aligned min_reserved rejected: {f_ok:?}"
        );
        let dyn_zero = Guest {
            window: Some(WindowLayout {
                mask: 0xffff,
                guard_offset: 0x10000,
                min_reserved: 0,
                pages: 0,
            }),
            ..dyn_guest
        };
        let f_zero = check(&direct_guard, &[], Entry::Guest(&dyn_zero), frame0);
        assert!(
            has(&f_zero, "unconfined indexed window access"),
            "aarch64 direct MemReserved guard with min_reserved == 0 escaped rejection: {f_zero:?}"
        );
    }

    #[test]
    fn aarch64_pic_got_layout_enforced() {
        let callee_contract = Contract {
            clobbers: AARCH64_CLOBBERS,
            pops: Some(0),
            abi: CallAbi::Aarch64Tail,
            args: &[ArgTag::Vmctx],
            safepoint: true,
            ret: Ret::Unknown,
        };
        let types = [Some(callee_contract)];
        let call_sigs = [0u32];
        let guest = Guest {
            abi: Abi::Kernel {
                dynamic_window: true,
            },
            window: None,
            table: 0,
            types: &types,
            own: &[],
            type_hashes: &[],
            got: Some(crate::validate::GotLayout {
                total_bytes: 16,
                call_start: 0,
                call_sigs: &call_sigs,
            }),
        };
        let frame0 = Frame {
            stack_args: Some(0),
            sret_results: None,
        };

        // Valid Stage-4 PIC call: load own GOT, save own GOT + vmctx, load (code_ptr, callee_got)
        // from GOT[0..16], switch vmctx.got to callee_got, blr code_ptr, restore own GOT.
        let valid_pic = words_to_bytes(&[
            0xA9BE_7BFD, // stp x29, x30, [sp, #-32]!
            0xF940_2449, // ldr x9, [x2, #72]   (OFF_GOT -> Fact::Got)
            0xF900_0BE9, // str x9, [sp, #16]   (save own Got)
            0xF900_0FE2, // str x2, [sp, #24]   (save vmctx)
            0xF940_012A, // ldr x10, [x9, #0]   (code_ptr -> Fact::FnPtr(0))
            0xF940_052B, // ldr x11, [x9, #8]   (callee_got -> Fact::Got)
            0xF900_244B, // str x11, [x2, #72]  (vmctx.got = callee_got)
            0xD63F_0140, // blr x10             (x2 is Vmctx)
            0xF940_0FE2, // ldr x2, [sp, #24]   (reload vmctx)
            0xF940_0BE9, // ldr x9, [sp, #16]   (reload own Got)
            0xF900_2449, // str x9, [x2, #72]   (restore vmctx.got)
            0xA8C2_7BFD, // ldp x29, x30, [sp], #32
            0xD65F_03C0, // ret
        ]);
        let f = check(&valid_pic, &[], Entry::Guest(&guest), frame0);
        assert!(f.is_empty(), "valid Stage-4 PIC call rejected: {f:?}");

        // Forged non-Got value written to [vmctx + OFF_GOT] must be rejected.
        let forged_got = words_to_bytes(&[
            0xF900_2444, // str x4, [x2, #72]   (x4 is Unknown, not Got!)
            0xD65F_03C0, // ret
        ]);
        let f = check(&forged_got, &[], Entry::Guest(&guest), frame0);
        assert!(
            f.iter()
                .any(|x| x.why.contains("without Fact::Got provenance")),
            "expected non-GOT write rejection, got {f:?}"
        );

        // Out-of-bounds GOT read past `total_bytes = 16` must be rejected.
        let oob_got = words_to_bytes(&[
            0xF940_2449, // ldr x9, [x2, #72]
            0xF940_092A, // ldr x10, [x9, #16]  (past total_bytes = 16!)
            0xD65F_03C0, // ret
        ]);
        let f = check(&oob_got, &[], Entry::Guest(&guest), frame0);
        assert!(
            f.iter().any(|x| x.why.contains("GOT")),
            "expected OOB GOT read rejection, got {f:?}"
        );
    }

    /// Cross-compile real Cranelift CLIF targeting BOTH `aarch64-unknown-linux-gnu` and
    /// `aarch64-apple-darwin`, exercising D63 `BakedImmediate` + `DynamicVmCtx` confinement,
    /// `br_table` (`JTSequence`), 5-argument host calls with `ArgTag::StackSlot` (`LoadExtNameFar`
    /// `Abs8` literal pools), `Entry::Host` trampolines, `PreserveAll` trampolines, SIMD `v128`,
    /// and atomics — verifying every compiled function validates with zero findings!
    #[test]
    fn cranelift_aarch64_cross_compiled_guest_and_trampolines_validate_clean() {
        for triple in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
            let isa = aarch64_isa(triple);
            let c_cc = isa.default_call_conv();
            let mut ctrl = cranelift_codegen::control::ControlPlane::default();
            let mut fb_ctx = FunctionBuilderContext::new();

            // Host thunk: krt_fiber_resume(vmctx, handle, val, has_val, status_out) -> i32
            let mut resume_sig = Signature::new(c_cc);
            for ty in [types::I64, types::I64, types::I64, types::I32, types::I64] {
                resume_sig.params.push(AbiParam::new(ty));
            }
            resume_sig.returns.push(AbiParam::new(types::I32));
            let mut resume_contract =
                contract_for(Arch::Aarch64, &resume_sig).expect("aapcs64 contract");
            resume_contract.args = &[
                ArgTag::Vmctx,
                ArgTag::Any,
                ArgTag::Any,
                ArgTag::Any,
                ArgTag::StackSlot {
                    len: 8,
                    write: true,
                },
            ];

            // (a) Tail-CC guest function with:
            //   - I5 stack check (`sp < [vmctx + OFF_STACK_LIMIT]`)
            //   - D63 `BakedImmediate` select_spectre_guard load + store
            //   - `br_table` (`JTSequence`)
            //   - 5-arg host call (`LoadExtNameFar` Abs8 + `blr`) with `ArgTag::Vmctx` + `StackSlot`
            //   - v128 SIMD add + lane extract
            let mut ctx = Context::new();
            ctx.func.signature = Signature::new(CallConv::Tail);
            for ty in [types::I64, types::I64, types::I64, types::I32] {
                ctx.func.signature.params.push(AbiParam::new(ty)); // vmctx, fuel, addr, sw
            }
            ctx.func.signature.returns.push(AbiParam::new(types::I64));
            {
                let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
                let entry_blk = fb.create_block();
                let ok_blk = fb.create_block();
                let ovf_blk = fb.create_block();
                let case0 = fb.create_block();
                let case1 = fb.create_block();
                let join = fb.create_block();
                fb.append_block_params_for_function_params(entry_blk);
                fb.append_block_param(join, types::I64);
                fb.switch_to_block(entry_blk);
                let vmctx = fb.block_params(entry_blk)[0];
                let addr = fb.block_params(entry_blk)[2];
                let sw = fb.block_params(entry_blk)[3];

                // I5 stack check
                let limit = fb.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    vmctx,
                    crate::kernel_engine::OFF_STACK_LIMIT,
                );
                let sp = fb.ins().get_stack_pointer(types::I64);
                let ov = fb.ins().icmp(IntCC::UnsignedLessThan, sp, limit);
                fb.ins().brif(ov, ovf_blk, &[], ok_blk, &[]);

                fb.switch_to_block(ovf_blk);
                fb.ins().trap(TrapCode::STACK_OVERFLOW);

                fb.switch_to_block(ok_blk);
                // D63 BakedImmediate confined load & store on 64 KiB window
                let mem_base = fb.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    vmctx,
                    crate::kernel_engine::OFF_MEM_BASE,
                );
                let lim = fb.ins().iconst(types::I64, (65536 - 8) as i64);
                let guard = fb.ins().iconst(types::I64, 65536);
                let oob = fb.ins().icmp(IntCC::UnsignedGreaterThan, addr, lim);
                let confined = fb.ins().select_spectre_guard(oob, guard, addr);
                let phys = fb.ins().iadd(mem_base, confined);
                let loaded = fb.ins().load(types::I64, MemFlags::new(), phys, 0);
                let plus1 = fb.ins().iadd_imm(loaded, 1);
                fb.ins().store(MemFlags::new(), plus1, phys, 0);

                // SIMD v128 op
                let v = fb.ins().splat(types::I64X2, plus1);
                let v2 = fb.ins().iadd(v, v);
                let lane = fb.ins().extractlane(v2, 0);

                // br_table (`JTSequence`)
                let jt_def = fb.func.dfg.block_call(join, &[lane.into()]);
                let jt_entries = [
                    fb.func.dfg.block_call(case0, &[]),
                    fb.func.dfg.block_call(case1, &[]),
                    fb.func.dfg.block_call(case0, &[]),
                    fb.func.dfg.block_call(case1, &[]),
                ];
                let jt = fb.create_jump_table(JumpTableData::new(jt_def, &jt_entries));
                fb.ins().br_table(sw, jt);

                fb.switch_to_block(case0);
                let slot = fb.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    8,
                    3,
                ));
                let status_ptr = fb.ins().stack_addr(types::I64, slot, 0);
                let sig_ref = fb.import_signature(resume_sig.clone());
                let name = fb.func.declare_imported_user_function(UserExternalName {
                    namespace: 0,
                    index: 1,
                });
                let callee = fb.import_function(ExtFuncData {
                    name: ExternalName::user(name),
                    signature: sig_ref,
                    colocated: false,
                    patchable: false,
                });
                let z64 = fb.ins().iconst(types::I64, 0);
                let z32 = fb.ins().iconst(types::I32, 0);
                let call = fb.ins().call(callee, &[vmctx, lane, z64, z32, status_ptr]);
                let rc = fb.inst_results(call)[0];
                let rc64 = fb.ins().sextend(types::I64, rc);
                let st = fb.ins().stack_load(types::I64, slot, 0);
                let r0 = fb.ins().iadd(rc64, st);
                fb.ins().jump(join, &[r0.into()]);

                fb.switch_to_block(case1);
                let tc = fb.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    vmctx,
                    crate::kernel_engine::OFF_TRAP_CODE,
                );
                fb.ins().jump(join, &[tc.into()]);

                fb.switch_to_block(join);
                let out = fb.block_params(join)[0];
                fb.ins().return_(&[out]);
                fb.seal_all_blocks();
                fb.finalize();
            }

            ctx.set_disasm(true);
            ctx.compile(&*isa, &mut ctrl)
                .unwrap_or_else(|e| panic!("{triple}: compile guest failed: {e:?}"));
            let code = ctx.take_compiled_code().expect("compiled code");
            let relocs: Vec<Reloc> = code
                .buffer
                .relocs()
                .iter()
                .map(|r| Reloc {
                    at: r.offset,
                    kind: r.kind,
                    addend: r.addend,
                    callee: Some(resume_contract),
                })
                .collect();
            let guest = Guest {
                abi: Abi::Kernel {
                    dynamic_window: false,
                },
                window: Some(WindowLayout {
                    mask: 65535,
                    guard_offset: 65536,
                    min_reserved: 65536,
                    pages: 0,
                }),
                table: 0,
                types: &[],
                own: &[],
                type_hashes: &[],
                got: None,
            };
            let findings = check(
                code.code_buffer(),
                &relocs,
                Entry::Guest(&guest),
                Frame {
                    stack_args: Some(0),
                    sret_results: None,
                },
            );
            assert!(
                findings.is_empty(),
                "{triple}: real Cranelift aarch64 guest function rejected: {findings:?}\n{}",
                code.vcode.as_deref().unwrap_or("")
            );

            // (b) DynamicVmCtx guest function (MemReserved -> MemGuard + DynLimit + DynConfined + atomic RMW).
            let mut dctx = Context::new();
            dctx.func.signature = Signature::new(CallConv::Tail);
            for ty in [types::I64, types::I64, types::I64] {
                dctx.func.signature.params.push(AbiParam::new(ty));
            }
            dctx.func.signature.returns.push(AbiParam::new(types::I64));
            {
                let mut fb = FunctionBuilder::new(&mut dctx.func, &mut fb_ctx);
                let blk = fb.create_block();
                fb.append_block_params_for_function_params(blk);
                fb.switch_to_block(blk);
                let vmctx = fb.block_params(blk)[0];
                let addr = fb.block_params(blk)[2];
                let mem_base = fb.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    vmctx,
                    crate::kernel_engine::OFF_MEM_BASE,
                );
                let mem_reserved = fb.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    vmctx,
                    crate::kernel_engine::OFF_MEM_RESERVED,
                );
                let page = fb.ins().iconst(types::I64, crate::mem::page_size() as i64);
                let mem_guard = fb.ins().umax(mem_reserved, page);
                let k7 = fb.ins().iconst(types::I64, 7);
                let zero = fb.ins().iconst(types::I64, 0);
                let ok_lim = fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, mem_reserved, k7);
                let diff = fb.ins().isub(mem_reserved, k7);
                let excl_lim = fb.ins().select(ok_lim, diff, zero);
                let oob = fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, addr, excl_lim);
                let confined = fb.ins().select_spectre_guard(oob, mem_guard, addr);
                let phys = fb.ins().iadd(mem_base, confined);
                let k1 = fb.ins().iconst(types::I64, 1);
                let old = fb.ins().atomic_rmw(
                    types::I64,
                    MemFlags::new(),
                    cranelift_codegen::ir::AtomicRmwOp::Add,
                    phys,
                    k1,
                );
                fb.ins().return_(&[old]);
                fb.seal_all_blocks();
                fb.finalize();
            }
            dctx.set_disasm(true);
            dctx.compile(&*isa, &mut ctrl)
                .unwrap_or_else(|e| panic!("{triple}: compile dynamic guest failed: {e:?}"));
            let dcode = dctx.take_compiled_code().expect("dynamic code");
            let dguest = Guest {
                abi: Abi::Kernel {
                    dynamic_window: true,
                },
                window: Some(WindowLayout {
                    mask: 0,
                    guard_offset: 0,
                    min_reserved: 0,
                    pages: 0,
                }),
                table: 0,
                types: &[],
                own: &[],
                type_hashes: &[],
                got: None,
            };
            let dfindings = check(
                dcode.code_buffer(),
                &[],
                Entry::Guest(&dguest),
                Frame {
                    stack_args: Some(0),
                    sret_results: None,
                },
            );
            assert!(
                dfindings.is_empty(),
                "{triple}: real Cranelift DynamicVmCtx aarch64 guest rejected: {dfindings:?}\n{}",
                dcode.vcode.as_deref().unwrap_or("")
            );

            // (c) Entry::Host C-ABI trampoline calling Tail-CC guest + PreserveAll trampoline.
            let mut tctx = Context::new();
            tctx.func.signature = Signature::new(c_cc);
            tctx.func.signature.params.push(AbiParam::new(types::I64));
            tctx.func.signature.returns.push(AbiParam::new(types::I64));
            {
                let mut fb = FunctionBuilder::new(&mut tctx.func, &mut fb_ctx);
                let blk = fb.create_block();
                fb.append_block_params_for_function_params(blk);
                fb.switch_to_block(blk);
                let p0 = fb.block_params(blk)[0];
                let mut gsig = Signature::new(CallConv::Tail);
                gsig.params.push(AbiParam::new(types::I64));
                gsig.returns.push(AbiParam::new(types::I64));
                let sig_ref = fb.import_signature(gsig);
                let name = fb.func.declare_imported_user_function(UserExternalName {
                    namespace: 0,
                    index: 2,
                });
                let callee = fb.import_function(ExtFuncData {
                    name: ExternalName::user(name),
                    signature: sig_ref,
                    colocated: false,
                    patchable: false,
                });
                let call = fb.ins().call(callee, &[p0]);
                let r = fb.inst_results(call)[0];
                fb.ins().return_(&[r]);
                fb.seal_all_blocks();
                fb.finalize();
            }
            tctx.compile(&*isa, &mut ctrl)
                .unwrap_or_else(|e| panic!("{triple}: compile host trampoline failed: {e:?}"));
            let tcode = tctx.take_compiled_code().expect("trampoline code");
            let tail0 = contract_for(Arch::Aarch64, &Signature::new(CallConv::Tail)).unwrap();
            let trelocs: Vec<Reloc> = tcode
                .buffer
                .relocs()
                .iter()
                .map(|r| Reloc {
                    at: r.offset,
                    kind: r.kind,
                    addend: r.addend,
                    callee: Some(tail0),
                })
                .collect();
            let tfindings = check(tcode.code_buffer(), &trelocs, Entry::Host, Frame::UNKNOWN);
            assert!(
                tfindings.is_empty(),
                "{triple}: real Cranelift aarch64 Entry::Host trampoline rejected: {tfindings:?}"
            );
        }
    }

    #[test]
    fn compact_out_sorted_state_and_multi_case_loop_3460() {
        // `OutKind` stays compact (<= 32 bytes; no embedded `[Fact; 32]`).
        assert!(
            std::mem::size_of::<OutKind>() <= 32,
            "OutKind grew to {} bytes",
            std::mem::size_of::<OutKind>()
        );

        // `State::slots`, `copies`, `slot_copies`, and `copy_regs` stay sorted and consistent
        // across writes, overwrites, overlaps, `clobber`, `meet_from`, `implies`, and `copy_from`.
        let mut a = State::top();
        a.slot_write_8(-32, Fact::MemBase);
        a.slot_write_8(-8, Fact::Vmctx);
        a.slot_write_8(-16, Fact::StackLimit);
        assert!(a.slots.windows(2).all(|w| w[0].off < w[1].off));
        assert_eq!(a.slot_get(-32), Fact::MemBase);
        assert_eq!(a.slot_get(-16), Fact::StackLimit);
        assert_eq!(a.slot_get(-8), Fact::Vmctx);

        // In-place aligned overwrite updates fact without duplicating or disturbing sort order.
        a.slot_write_8(-16, Fact::Const(42));
        assert_eq!(a.slots.len(), 3);
        assert_eq!(a.slot_get(-16), Fact::Const(42));
        assert!(a.slots.windows(2).all(|w| w[0].off < w[1].off));

        // Overlapping unaligned write removes both covered 8-byte slots and inserts cleanly.
        a.slot_write_8(-12, Fact::Got);
        assert_eq!(a.slot_get(-16), Fact::Unknown);
        assert_eq!(a.slot_get(-8), Fact::Unknown);
        assert_eq!(a.slot_get(-12), Fact::Got);
        assert_eq!(a.slot_get(-32), Fact::MemBase);

        // Sorted copies + exact `copy_regs` bitmask.
        a.insert_copy((5, CopyOf::Reg(2, 8)));
        a.insert_copy((3, CopyOf::Slot(-32, 0)));
        a.insert_copy((5, CopyOf::Reg(2, 8))); // duplicate ignored
        assert_eq!(a.copies.len(), 2);
        assert!(a.copies.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(a.copy_regs, bit(5) | bit(2) | bit(3));

        a.insert_slot_copy((-8, -32, 16));
        a.insert_slot_copy((-16, -32, 8));
        assert!(a.slot_copies.windows(2).all(|w| w[0] < w[1]));

        let mut b = State::top();
        b.copy_from(&a);
        assert!(b == a);
        assert!(a.implies(&b));
        // Meeting with itself reports unchanged.
        assert!(!b.meet_from(a.as_view(), false));

        // Meeting with a weaker state drops non-matching slots/copies and updates `copy_regs`.
        let mut c = State::top();
        c.slot_write_8(-32, Fact::MemBase);
        c.insert_copy((5, CopyOf::Reg(2, 8)));
        assert!(b.meet_from(c.as_view(), false));
        assert_eq!(b.slots.len(), 1);
        assert_eq!(b.copies, vec![(5, CopyOf::Reg(2, 8))]);
        assert_eq!(b.copy_regs, bit(5) | bit(2));
        assert!(b.slot_copies.is_empty());
        assert!(a.implies(&b));
        assert!(!b.implies(&a));

        // Dropping a register in `copy_regs` clears its entries and updates the bitmask.
        b.drop_reg_copies(2);
        assert!(b.copies.is_empty());
        assert_eq!(b.copy_regs, 0);

        // Two-pass RPO bitset worklist converges cleanly on a large multi-case loop updating
        // `K = 64` distinct spill slots without O(K^2) cascades.
        const K: usize = 64;
        let frame_bytes = ((K + 4) * 8) as u32;
        let frame_aligned = (frame_bytes + 15) & !15;
        let mut words: Vec<u32> = Vec::new();
        // sub sp, sp, #frame_aligned
        words.push(0xD100_03FF | (frame_aligned << 10));
        // Header: `ldr x0, [x2, #0]` (not needed — just branch through K cases).
        // Each case `i` checks `cmp x1, #i; b.ne next_case; movz x4, #i; str x4, [sp, #(i*8)]; b header`.
        let header_idx = words.len();
        let mut branch_patches: Vec<(usize, usize)> = Vec::new();
        for i in 0..K {
            // cmp x1, #i (`subs xzr, x1, #i`)
            words.push(0xF100_003F | ((i as u32) << 10));
            let bne_idx = words.len();
            words.push(0); // patched to `b.ne next_case`
                           // movz x4, #i
            words.push(0xD280_0004 | ((i as u32) << 5));
            // str x4, [sp, #(i*8)] (`0xF900_03E4 | (i << 10)`)
            words.push(0xF900_03E4 | ((i as u32) << 10));
            // b header
            let back_off = (header_idx as i32) - (words.len() as i32);
            words.push(0x1400_0000 | ((back_off as u32) & 0x03FF_FFFF));
            let next_idx = words.len();
            branch_patches.push((bne_idx, next_idx));
        }
        // Exit: `add sp, sp, #frame_aligned; ret`
        words.push(0x9100_03FF | (frame_aligned << 10));
        words.push(0xD65F_03C0);
        for (at, target) in branch_patches {
            let rel = (target as i32) - (at as i32);
            // b.ne = cond 1
            words[at] = 0x5400_0001 | (((rel as u32) & 0x7_FFFF) << 5);
        }
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let guest = Guest {
            abi: Abi::Kernel {
                dynamic_window: false,
            },
            window: None,
            table: 0,
            types: &[],
            own: &[],
            type_hashes: &[],
            got: None,
        };
        let f = check(
            &code,
            &[],
            Entry::Guest(&guest),
            Frame {
                stack_args: Some(0),
                sret_results: None,
            },
        );
        assert!(
            f.is_empty(),
            "multi-case AArch64 loop updating {K} distinct spill slots failed to validate: {f:?}"
        );
    }

    mod oracle;
}
