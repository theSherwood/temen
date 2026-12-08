//! Pure scalar and §17 SIMD lane evaluators for the stateless [`crate`] reference oracle.
//!
//! Extracted verbatim from the differential-verified tree-walker so every rounding mode, NaN rule,
//! overflow trap, and SIMD lane operation remains bit-for-bit identical across engines.

use temen_ir::{
    AtomicRmwOp, BinOp, CastOp, CmpOp, FBinOp, FCmpOp, FToI, FUnOp, FloatTy, IToF, IntTy, IntUnOp,
    VBitBinOp, VCvtOp, VFCmpOp, VFloatBinOp, VFloatUnOp, VICmpOp, VIntBinOp, VIntUnOp, VNarrowOp,
    VPMinMaxOp, VSatBinOp, VShape, VShiftOp, VWidenOp, ValType, Value,
};

use crate::{Reg, Trap};

// ----- §17 SIMD lane semantics (reference oracle, D58) -----
// Lanes are little-endian within the 16 bytes. Float lanes reuse the scalar `fbin*`/`fun*`
// helpers so a vector lane and its scalar op are bit-identical (NaN bits included).

/// Read lane `lane` (of `bytes` width) as a zero-extended `u64`.
pub(crate) fn lane_read(v: &[u8; 16], lane: usize, bytes: usize) -> u64 {
    let mut x = 0u64;
    for k in 0..bytes {
        x |= (v[lane * bytes + k] as u64) << (8 * k);
    }
    x
}

/// Write the low `bytes` of `x` into lane `lane`.
pub(crate) fn lane_write(v: &mut [u8; 16], lane: usize, bytes: usize, x: u64) {
    for k in 0..bytes {
        v[lane * bytes + k] = (x >> (8 * k)) as u8;
    }
}

/// `<shape>.splat`: broadcast the low `lane_bytes` of `bits` into every lane.
pub(crate) fn simd_splat(shape: VShape, bits: u64) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        lane_write(&mut o, i, bytes, bits);
    }
    o
}

/// `<shape>.extract_lane`: read lane `lane` as the shape's scalar [`Value`]. Narrow integer
/// lanes sign- or zero-extend into the `i32` result per `signed`.
pub(crate) fn simd_extract(shape: VShape, lane: u8, signed: bool, v: [u8; 16]) -> Reg {
    let bytes = shape.lane_bytes() as usize;
    // Lane index is verifier-bounded; clamp defensively so this stays total on raw input.
    let lane = (lane as usize).min(shape.lanes() as usize - 1);
    let raw = lane_read(&v, lane, bytes);
    match shape {
        VShape::I8x16 | VShape::I16x8 => {
            let bits = (bytes * 8) as u32;
            let ext = if signed {
                let shift = 32 - bits;
                (((raw as u32) << shift) as i32) >> shift
            } else {
                raw as i32
            };
            Reg::from_i32(ext)
        }
        VShape::I32x4 => Reg::from_i32(raw as i32),
        VShape::I64x2 => Reg::from_i64(raw as i64),
        VShape::F32x4 => Reg::from_f32(f32::from_bits(raw as u32)),
        VShape::F64x2 => Reg::from_f64(f64::from_bits(raw)),
    }
}

/// `<shape>.replace_lane`: `v` with lane `lane` set to the low `lane_bytes` of `bits`.
pub(crate) fn simd_replace(shape: VShape, lane: u8, mut v: [u8; 16], bits: u64) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let lane = (lane as usize).min(shape.lanes() as usize - 1);
    lane_write(&mut v, lane, bytes, bits);
    v
}

/// Lane-wise integer add/sub/mul (wrapping at the lane width — only the low `lane_bytes`
/// are kept, which is exactly modular arithmetic).
pub(crate) fn simd_vint_bin(shape: VShape, op: VIntBinOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        let x = lane_read(&a, i, bytes);
        let y = lane_read(&b, i, bytes);
        let r = match op {
            VIntBinOp::Add => x.wrapping_add(y),
            VIntBinOp::Sub => x.wrapping_sub(y),
            VIntBinOp::Mul => x.wrapping_mul(y),
            // Unsigned compares use the zero-extended lane values directly; signed sign-extend first.
            VIntBinOp::MinU => x.min(y),
            VIntBinOp::MaxU => x.max(y),
            VIntBinOp::MinS => lane_sext(x, bytes).min(lane_sext(y, bytes)) as u64,
            VIntBinOp::MaxS => lane_sext(x, bytes).max(lane_sext(y, bytes)) as u64,
        };
        lane_write(&mut o, i, bytes, r);
    }
    o
}

/// Sign-extend the low `bytes` of a zero-extended lane value to a full `i64`.
pub(crate) fn lane_sext(x: u64, bytes: usize) -> i64 {
    let bits = bytes * 8;
    if bits >= 64 {
        x as i64
    } else {
        let shift = 64 - bits;
        ((x << shift) as i64) >> shift
    }
}

/// `<shape>.<cmp>`: per-lane integer comparison → an all-ones (true) / all-zeros (false) mask of the
/// lane width. `lane_read` zero-extends, so unsigned compares are direct; signed compares
/// sign-extend each lane first.
pub(crate) fn simd_vint_cmp(shape: VShape, op: VICmpOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        let xu = lane_read(&a, i, bytes);
        let yu = lane_read(&b, i, bytes);
        let (xs, ys) = (lane_sext(xu, bytes), lane_sext(yu, bytes));
        let t = match op {
            VICmpOp::Eq => xu == yu,
            VICmpOp::Ne => xu != yu,
            VICmpOp::LtS => xs < ys,
            VICmpOp::LtU => xu < yu,
            VICmpOp::GtS => xs > ys,
            VICmpOp::GtU => xu > yu,
            VICmpOp::LeS => xs <= ys,
            VICmpOp::LeU => xu <= yu,
            VICmpOp::GeS => xs >= ys,
            VICmpOp::GeU => xu >= yu,
        };
        lane_write(&mut o, i, bytes, if t { u64::MAX } else { 0 });
    }
    o
}

/// Map a vector float op onto the scalar [`FBinOp`]/[`FUnOp`] so lanes match scalars exactly.
pub(crate) fn vf_bin(op: VFloatBinOp) -> FBinOp {
    match op {
        VFloatBinOp::Add => FBinOp::Add,
        VFloatBinOp::Sub => FBinOp::Sub,
        VFloatBinOp::Mul => FBinOp::Mul,
        VFloatBinOp::Div => FBinOp::Div,
        VFloatBinOp::Min => FBinOp::Min,
        VFloatBinOp::Max => FBinOp::Max,
    }
}
pub(crate) fn vf_un(op: VFloatUnOp) -> FUnOp {
    match op {
        VFloatUnOp::Abs => FUnOp::Abs,
        VFloatUnOp::Neg => FUnOp::Neg,
        VFloatUnOp::Sqrt => FUnOp::Sqrt,
        VFloatUnOp::Ceil => FUnOp::Ceil,
        VFloatUnOp::Floor => FUnOp::Floor,
        VFloatUnOp::Trunc => FUnOp::Trunc,
        VFloatUnOp::Nearest => FUnOp::Nearest,
    }
}

/// `<f-shape>.<cmp>`: per-lane float comparison → an all-ones (true) / all-zeros (false) mask of the
/// lane width. Rust's `==`/`!=`/`<`/… already match wasm's ordered (`ne` unordered) NaN behaviour.
pub(crate) fn simd_vfloat_cmp(shape: VShape, op: VFCmpOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    match shape {
        VShape::F32x4 => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                let y = f32::from_bits(lane_read(&b, i, 4) as u32);
                let t = match op {
                    VFCmpOp::Eq => x == y,
                    VFCmpOp::Ne => x != y,
                    VFCmpOp::Lt => x < y,
                    VFCmpOp::Gt => x > y,
                    VFCmpOp::Le => x <= y,
                    VFCmpOp::Ge => x >= y,
                };
                lane_write(&mut o, i, 4, if t { u64::MAX } else { 0 });
            }
        }
        VShape::F64x2 => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                let y = f64::from_bits(lane_read(&b, i, 8));
                let t = match op {
                    VFCmpOp::Eq => x == y,
                    VFCmpOp::Ne => x != y,
                    VFCmpOp::Lt => x < y,
                    VFCmpOp::Gt => x > y,
                    VFCmpOp::Le => x <= y,
                    VFCmpOp::Ge => x >= y,
                };
                lane_write(&mut o, i, 8, if t { u64::MAX } else { 0 });
            }
        }
        // Verifier rejects an integer shape here; total fall-through returns zero.
        _ => {}
    }
    o
}

/// `<i-shape>.{shl,shr_s,shr_u}`: shift every lane by the same scalar amount, taken modulo the lane
/// bit-width (the wasm rule). `shl`/`shr_u` are logical on the zero-extended lane; `shr_s` is
/// arithmetic on the sign-extended lane.
pub(crate) fn simd_vshift(shape: VShape, op: VShiftOp, a: [u8; 16], amt: u32) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let sh = amt & (bytes as u32 * 8 - 1);
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        let x = lane_read(&a, i, bytes);
        let r = match op {
            VShiftOp::Shl => x << sh,
            VShiftOp::ShrU => x >> sh,
            VShiftOp::ShrS => (lane_sext(x, bytes) >> sh) as u64,
        };
        lane_write(&mut o, i, bytes, r);
    }
    o
}

/// Lane int↔float / float↔float conversions. Rust's `as` casts already match wasm: int→float is
/// round-to-nearest, float→int is `trunc_sat` (NaN→0, clamp to the int range), and `f64 as f32` is
/// the IEEE round demote. `demote`/`promote_low` touch the low 2 lanes; demote zeroes lanes 2/3.
pub(crate) fn simd_convert(op: VCvtOp, a: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    match op {
        VCvtOp::F32x4ConvertI32x4S => {
            for i in 0..4 {
                let x = lane_read(&a, i, 4) as u32 as i32;
                lane_write(&mut o, i, 4, (x as f32).to_bits() as u64);
            }
        }
        VCvtOp::F32x4ConvertI32x4U => {
            for i in 0..4 {
                let x = lane_read(&a, i, 4) as u32;
                lane_write(&mut o, i, 4, (x as f32).to_bits() as u64);
            }
        }
        VCvtOp::I32x4TruncSatF32x4S => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                lane_write(&mut o, i, 4, (x as i32) as u32 as u64);
            }
        }
        VCvtOp::I32x4TruncSatF32x4U => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                lane_write(&mut o, i, 4, (x as u32) as u64);
            }
        }
        VCvtOp::F32x4DemoteF64x2Zero => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                lane_write(&mut o, i, 4, (x as f32).to_bits() as u64);
            }
            // lanes 2/3 stay zero.
        }
        VCvtOp::F64x2PromoteLowF32x4 => {
            for i in 0..2 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                lane_write(&mut o, i, 8, (x as f64).to_bits());
            }
        }
        VCvtOp::F64x2ConvertLowI32x4S => {
            for i in 0..2 {
                let x = lane_read(&a, i, 4) as u32 as i32;
                lane_write(&mut o, i, 8, (x as f64).to_bits());
            }
        }
        VCvtOp::F64x2ConvertLowI32x4U => {
            for i in 0..2 {
                let x = lane_read(&a, i, 4) as u32;
                lane_write(&mut o, i, 8, (x as f64).to_bits());
            }
        }
        VCvtOp::I32x4TruncSatF64x2SZero => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                lane_write(&mut o, i, 4, (x as i32) as u32 as u64);
            }
            // lanes 2/3 stay zero.
        }
        VCvtOp::I32x4TruncSatF64x2UZero => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                lane_write(&mut o, i, 4, (x as u32) as u64);
            }
            // lanes 2/3 stay zero.
        }
    }
    o
}

/// `<narrow>.narrow_{s,u}`: saturate every lane of two wide sources to the narrow width and
/// concatenate (`a` then `b`). The source is read as **signed**; `S`/`U` pick the saturation range.
pub(crate) fn simd_narrow(out: VShape, op: VNarrowOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let out_bytes = out.lane_bytes() as usize;
    let src = out.wider().expect("verifier ensures a wider source");
    let src_bytes = src.lane_bytes() as usize;
    let src_lanes = src.lanes() as usize; // = out.lanes() / 2
    let bits = out_bytes as u32 * 8;
    let (min, max) = match op {
        VNarrowOp::S => (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1),
        VNarrowOp::U => (0i128, (1i128 << bits) - 1),
    };
    let mut o = [0u8; 16];
    for i in 0..src_lanes {
        let s = lane_sext(lane_read(&a, i, src_bytes), src_bytes) as i128;
        lane_write(&mut o, i, out_bytes, s.clamp(min, max) as u64);
    }
    for i in 0..src_lanes {
        let s = lane_sext(lane_read(&b, i, src_bytes), src_bytes) as i128;
        lane_write(&mut o, src_lanes + i, out_bytes, s.clamp(min, max) as u64);
    }
    o
}

/// `<wide>.extend_{low,high}_{s,u}`: take the low or high half of the (half-width) source lanes and
/// sign/zero-extend each to the wide lane width.
pub(crate) fn simd_widen(out: VShape, op: VWidenOp, a: [u8; 16]) -> [u8; 16] {
    let (low, signed) = op.parts();
    let out_bytes = out.lane_bytes() as usize;
    let src_bytes = out_bytes / 2;
    let n = out.lanes() as usize; // result lanes = source lanes we consume
    let base = if low { 0 } else { n }; // the low or high half of the source lanes
    let mut o = [0u8; 16];
    for i in 0..n {
        let s = lane_read(&a, base + i, src_bytes);
        let v = if signed {
            lane_sext(s, src_bytes) as u64
        } else {
            s
        };
        lane_write(&mut o, i, out_bytes, v);
    }
    o
}

/// `<wide>.extmul_{low,high}_<src>_{s,u}`: widen the low/high half of both operands (sign/zero per
/// the op) and multiply lane-wise into the wide result. Products are computed in `i128` so they
/// can't overflow before the wrapping write at the wide lane width.
pub(crate) fn simd_extmul(out: VShape, op: VWidenOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let (low, signed) = op.parts();
    let out_bytes = out.lane_bytes() as usize;
    let src_bytes = out_bytes / 2;
    let n = out.lanes() as usize;
    let base = if low { 0 } else { n };
    let widen = |raw: u64| -> i128 {
        if signed {
            lane_sext(raw, src_bytes) as i128
        } else {
            raw as i128
        }
    };
    let mut o = [0u8; 16];
    for i in 0..n {
        let x = widen(lane_read(&a, base + i, src_bytes));
        let y = widen(lane_read(&b, base + i, src_bytes));
        lane_write(&mut o, i, out_bytes, (x * y) as u64);
    }
    o
}

/// `<wide>.extadd_pairwise_<src>_{s,u}`: widen every source lane (sign/zero) and sum adjacent pairs
/// into the wide result — `out[i] = w(a[2i]) + w(a[2i+1])`.
pub(crate) fn simd_extadd_pairwise(out: VShape, signed: bool, a: [u8; 16]) -> [u8; 16] {
    let out_bytes = out.lane_bytes() as usize;
    let src_bytes = out_bytes / 2;
    let n = out.lanes() as usize;
    let widen = |raw: u64| -> i128 {
        if signed {
            lane_sext(raw, src_bytes) as i128
        } else {
            raw as i128
        }
    };
    let mut o = [0u8; 16];
    for i in 0..n {
        let lo = widen(lane_read(&a, 2 * i, src_bytes));
        let hi = widen(lane_read(&a, 2 * i + 1, src_bytes));
        lane_write(&mut o, i, out_bytes, (lo + hi) as u64);
    }
    o
}

/// `i16x8.q15mulr_sat_s`: signed Q15 fixed-point multiply with rounding and saturation —
/// `out[i] = sat_i16((a[i]·b[i] + 0x4000) >> 15)`.
pub(crate) fn simd_q15mulr(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..8 {
        let x = lane_sext(lane_read(&a, i, 2), 2);
        let y = lane_sext(lane_read(&b, i, 2), 2);
        let r = (x * y + 0x4000) >> 15;
        let sat = r.clamp(i16::MIN as i64, i16::MAX as i64);
        lane_write(&mut o, i, 2, sat as u16 as u64);
    }
    o
}

/// `<i-shape>.{add,sub}_sat_{s,u}`: per-lane add/sub that **clamps** to the lane's signed/unsigned
/// range instead of wrapping. Computed in `i128` so the intermediate can't overflow. `i8x16`/`i16x8`.
pub(crate) fn simd_vsat_bin(shape: VShape, op: VSatBinOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let bits = bytes as u32 * 8;
    let max_u = (1i128 << bits) - 1;
    let max_s = (1i128 << (bits - 1)) - 1;
    let min_s = -(1i128 << (bits - 1));
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        let (xu, yu) = (
            lane_read(&a, i, bytes) as i128,
            lane_read(&b, i, bytes) as i128,
        );
        let (xs, ys) = (
            lane_sext(lane_read(&a, i, bytes), bytes) as i128,
            lane_sext(lane_read(&b, i, bytes), bytes) as i128,
        );
        let r = match op {
            VSatBinOp::AddU => (xu + yu).min(max_u),
            VSatBinOp::SubU => (xu - yu).max(0),
            VSatBinOp::AddS => (xs + ys).clamp(min_s, max_s),
            VSatBinOp::SubS => (xs - ys).clamp(min_s, max_s),
        };
        lane_write(&mut o, i, bytes, r as u64);
    }
    o
}

/// `<i-shape>.avgr_u`: per-lane unsigned rounding average `(a + b + 1) >> 1`, computed wide so the
/// `+1` can't overflow. `i8x16`/`i16x8`.
pub(crate) fn simd_avgr(shape: VShape, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        let x = lane_read(&a, i, bytes);
        let y = lane_read(&b, i, bytes);
        lane_write(&mut o, i, bytes, (x + y + 1) >> 1);
    }
    o
}

/// `i32x4.dot_i16x8_s`: signed dot product of adjacent `i16` pairs into `i32` lanes —
/// `out[i] = a[2i]·b[2i] + a[2i+1]·b[2i+1]`. Products are computed in `i32`; the pair sum can
/// overflow `i32` only for the `(-32768)·(-32768)` corner doubled, which wraps (matches wasm).
pub(crate) fn simd_dot(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..4 {
        let a0 = lane_sext(lane_read(&a, 2 * i, 2), 2) as i32;
        let a1 = lane_sext(lane_read(&a, 2 * i + 1, 2), 2) as i32;
        let b0 = lane_sext(lane_read(&b, 2 * i, 2), 2) as i32;
        let b1 = lane_sext(lane_read(&b, 2 * i + 1, 2), 2) as i32;
        let r = a0.wrapping_mul(b0).wrapping_add(a1.wrapping_mul(b1));
        lane_write(&mut o, i, 4, r as u32 as u64);
    }
    o
}

/// `i16x8.dot_i8x16_s`: signed `i8` dot of adjacent pairs into `i16` lanes (wrapping) — the
/// deterministic `relaxed_dot_i8x16_i7x16_s`. Products of `i8`s fit in `i16`; the pair sum wraps.
pub(crate) fn simd_dot_i8(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for j in 0..8 {
        let a0 = lane_sext(lane_read(&a, 2 * j, 1), 1) as i32;
        let a1 = lane_sext(lane_read(&a, 2 * j + 1, 1), 1) as i32;
        let b0 = lane_sext(lane_read(&b, 2 * j, 1), 1) as i32;
        let b1 = lane_sext(lane_read(&b, 2 * j + 1, 1), 1) as i32;
        let r = a0 * b0 + a1 * b1; // exact in i32; wraps when written at i16 width
        lane_write(&mut o, j, 2, r as u16 as u64);
    }
    o
}

/// `<shape>.all_true`: `1` iff every lane is non-zero.
pub(crate) fn simd_all_true(shape: VShape, a: [u8; 16]) -> i32 {
    let bytes = shape.lane_bytes() as usize;
    (0..shape.lanes() as usize).all(|i| lane_read(&a, i, bytes) != 0) as i32
}

/// `<shape>.bitmask`: lane `i`'s high (sign) bit → bit `i` of the result.
pub(crate) fn simd_bitmask(shape: VShape, a: [u8; 16]) -> i32 {
    let bytes = shape.lane_bytes() as usize;
    let top = bytes as u32 * 8 - 1;
    let mut m = 0i32;
    for i in 0..shape.lanes() as usize {
        m |= (((lane_read(&a, i, bytes) >> top) & 1) as i32) << i;
    }
    m
}

/// `<i-shape>.{abs,neg}`: per-lane two's-complement `|x|` / `0 - x` (both wrapping at the lane
/// width — `abs(INT_MIN) == INT_MIN`, matching wasm/hardware).
pub(crate) fn simd_vint_un(shape: VShape, op: VIntUnOp, a: [u8; 16]) -> [u8; 16] {
    let bytes = shape.lane_bytes() as usize;
    let mut o = [0u8; 16];
    for i in 0..shape.lanes() as usize {
        let x = lane_sext(lane_read(&a, i, bytes), bytes);
        let r = match op {
            VIntUnOp::Abs => x.wrapping_abs(),
            VIntUnOp::Neg => x.wrapping_neg(),
        };
        lane_write(&mut o, i, bytes, r as u64);
    }
    o
}

pub(crate) fn simd_vfloat_bin(
    shape: VShape,
    op: VFloatBinOp,
    a: [u8; 16],
    b: [u8; 16],
) -> [u8; 16] {
    let mut o = [0u8; 16];
    match shape {
        VShape::F32x4 => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                let y = f32::from_bits(lane_read(&b, i, 4) as u32);
                lane_write(&mut o, i, 4, fbin32(vf_bin(op), x, y).to_bits() as u64);
            }
        }
        VShape::F64x2 => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                let y = f64::from_bits(lane_read(&b, i, 8));
                lane_write(&mut o, i, 8, fbin64(vf_bin(op), x, y).to_bits());
            }
        }
        // Verifier rejects an integer shape here; total fall-through returns zero.
        _ => {}
    }
    o
}

/// Lane-wise fused multiply-add (`relaxed_madd`/`nmadd`): `±a·b + c` with a single rounding, by the
/// scalar `Fma`'s `libm` function (#2519), so the interp↔JIT differential holds as it does there.
/// `neg` negates the product (the `nmadd` form, `−a·b + c`).
pub(crate) fn simd_fma(
    shape: VShape,
    neg: bool,
    a: [u8; 16],
    b: [u8; 16],
    c: [u8; 16],
) -> [u8; 16] {
    let mut o = [0u8; 16];
    match shape {
        VShape::F32x4 => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                let y = f32::from_bits(lane_read(&b, i, 4) as u32);
                let z = f32::from_bits(lane_read(&c, i, 4) as u32);
                let x = if neg { -x } else { x };
                lane_write(&mut o, i, 4, libm::fmaf(x, y, z).to_bits() as u64);
            }
        }
        VShape::F64x2 => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                let y = f64::from_bits(lane_read(&b, i, 8));
                let z = f64::from_bits(lane_read(&c, i, 8));
                let x = if neg { -x } else { x };
                lane_write(&mut o, i, 8, libm::fma(x, y, z).to_bits());
            }
        }
        _ => {}
    }
    o
}

pub(crate) fn simd_pminmax(shape: VShape, op: VPMinMaxOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    // wasm pmin/pmax: pseudo-min/max defined as a one-sided compare-and-select.
    //   pmin(a, b) = b < a ? b : a
    //   pmax(a, b) = a < b ? b : a
    // This propagates NaN from the second operand and returns -0/+0 per the
    // chosen operand (no IEEE min/max canonicalization).
    let mut o = [0u8; 16];
    match shape {
        VShape::F32x4 => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                let y = f32::from_bits(lane_read(&b, i, 4) as u32);
                let r = match op {
                    VPMinMaxOp::Pmin => {
                        if y < x {
                            y
                        } else {
                            x
                        }
                    }
                    VPMinMaxOp::Pmax => {
                        if x < y {
                            y
                        } else {
                            x
                        }
                    }
                };
                lane_write(&mut o, i, 4, r.to_bits() as u64);
            }
        }
        VShape::F64x2 => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                let y = f64::from_bits(lane_read(&b, i, 8));
                let r = match op {
                    VPMinMaxOp::Pmin => {
                        if y < x {
                            y
                        } else {
                            x
                        }
                    }
                    VPMinMaxOp::Pmax => {
                        if x < y {
                            y
                        } else {
                            x
                        }
                    }
                };
                lane_write(&mut o, i, 8, r.to_bits());
            }
        }
        // Verifier rejects an integer shape here; total fall-through returns zero.
        _ => {}
    }
    o
}

pub(crate) fn simd_vfloat_un(shape: VShape, op: VFloatUnOp, a: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    match shape {
        VShape::F32x4 => {
            for i in 0..4 {
                let x = f32::from_bits(lane_read(&a, i, 4) as u32);
                lane_write(&mut o, i, 4, fun32(vf_un(op), x).to_bits() as u64);
            }
        }
        VShape::F64x2 => {
            for i in 0..2 {
                let x = f64::from_bits(lane_read(&a, i, 8));
                lane_write(&mut o, i, 8, fun64(vf_un(op), x).to_bits());
            }
        }
        _ => {}
    }
    o
}

pub(crate) fn simd_vbit_bin(op: VBitBinOp, a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..16 {
        o[i] = match op {
            VBitBinOp::And => a[i] & b[i],
            VBitBinOp::Or => a[i] | b[i],
            VBitBinOp::Xor => a[i] ^ b[i],
            VBitBinOp::AndNot => a[i] & !b[i],
        };
    }
    o
}

/// `v128.bitselect`: per-bit `(a & mask) | (b & !mask)`.
pub(crate) fn simd_bitselect(a: [u8; 16], b: [u8; 16], mask: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..16 {
        o[i] = (a[i] & mask[i]) | (b[i] & !mask[i]);
    }
    o
}

/// `i8x16.shuffle`: result byte `i` is byte `lanes[i]` of the concatenation `a ++ b`.
pub(crate) fn simd_shuffle(lanes: &[u8; 16], a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..16 {
        let sel = lanes[i] as usize;
        o[i] = if sel < 16 {
            a[sel]
        } else if sel < 32 {
            b[sel - 16]
        } else {
            0 // verifier rejects ≥32; total fall-through
        };
    }
    o
}

/// `i8x16.swizzle`: result byte `i` is `a[b[i]]` when `b[i] < 16`, else `0`.
pub(crate) fn simd_swizzle(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut o = [0u8; 16];
    for i in 0..16 {
        let sel = b[i] as usize;
        o[i] = if sel < 16 { a[sel] } else { 0 };
    }
    o
}

pub(crate) fn fbin32(op: FBinOp, a: f32, b: f32) -> f32 {
    match op {
        FBinOp::Add => a + b,
        FBinOp::Sub => a - b,
        FBinOp::Mul => a * b,
        FBinOp::Div => a / b,
        FBinOp::Min => fmin32(a, b),
        FBinOp::Max => fmax32(a, b),
        FBinOp::Copysign => a.copysign(b),
    }
}

pub(crate) fn fbin64(op: FBinOp, a: f64, b: f64) -> f64 {
    match op {
        FBinOp::Add => a + b,
        FBinOp::Sub => a - b,
        FBinOp::Mul => a * b,
        FBinOp::Div => a / b,
        FBinOp::Min => fmin64(a, b),
        FBinOp::Max => fmax64(a, b),
        FBinOp::Copysign => a.copysign(b),
    }
}

pub(crate) fn fun32(op: FUnOp, a: f32) -> f32 {
    match op {
        FUnOp::Abs => a.abs(),
        FUnOp::Neg => -a,
        FUnOp::Sqrt => a.sqrt(),
        FUnOp::Ceil => a.ceil(),
        FUnOp::Floor => a.floor(),
        FUnOp::Trunc => a.trunc(),
        FUnOp::Nearest => a.round_ties_even(),
    }
}

pub(crate) fn fun64(op: FUnOp, a: f64) -> f64 {
    match op {
        FUnOp::Abs => a.abs(),
        FUnOp::Neg => -a,
        FUnOp::Sqrt => a.sqrt(),
        FUnOp::Ceil => a.ceil(),
        FUnOp::Floor => a.floor(),
        FUnOp::Trunc => a.trunc(),
        FUnOp::Nearest => a.round_ties_even(),
    }
}

pub(crate) fn fcmp32(op: FCmpOp, a: f32, b: f32) -> bool {
    match op {
        FCmpOp::Eq => a == b,
        FCmpOp::Ne => a != b,
        FCmpOp::Lt => a < b,
        FCmpOp::Le => a <= b,
        FCmpOp::Gt => a > b,
        FCmpOp::Ge => a >= b,
    }
}

pub(crate) fn fcmp64(op: FCmpOp, a: f64, b: f64) -> bool {
    match op {
        FCmpOp::Eq => a == b,
        FCmpOp::Ne => a != b,
        FCmpOp::Lt => a < b,
        FCmpOp::Le => a <= b,
        FCmpOp::Gt => a > b,
        FCmpOp::Ge => a >= b,
    }
}

// wasm min/max: NaN propagates; for ±0, min prefers -0 and max prefers +0.
pub(crate) fn fmin32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == b {
        if a.is_sign_negative() {
            a
        } else {
            b
        }
    } else if a < b {
        a
    } else {
        b
    }
}
pub(crate) fn fmax32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == b {
        if a.is_sign_negative() {
            b
        } else {
            a
        }
    } else if a > b {
        a
    } else {
        b
    }
}
pub(crate) fn fmin64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == b {
        if a.is_sign_negative() {
            a
        } else {
            b
        }
    } else if a < b {
        a
    } else {
        b
    }
}
pub(crate) fn fmax64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == b {
        if a.is_sign_negative() {
            b
        } else {
            a
        }
    } else if a > b {
        a
    } else {
        b
    }
}

// Float→int casts are saturating with NaN→0 (Rust `as` matches wasm `trunc_sat`).
pub(crate) fn fto_i(op: FToI, a: Reg) -> Reg {
    match op {
        FToI::F32I32S => Reg::from_i32(a.f32() as i32),
        FToI::F32I32U => Reg::from_i32(a.f32() as u32 as i32),
        FToI::F32I64S => Reg::from_i64(a.f32() as i64),
        FToI::F32I64U => Reg::from_i64(a.f32() as u64 as i64),
        FToI::F64I32S => Reg::from_i32(a.f64() as i32),
        FToI::F64I32U => Reg::from_i32(a.f64() as u32 as i32),
        FToI::F64I64S => Reg::from_i64(a.f64() as i64),
        FToI::F64I64U => Reg::from_i64(a.f64() as u64 as i64),
    }
}

/// Trapping float→int conversion (`trunc`, vs the saturating `trunc_sat`): NaN and
/// out-of-range inputs trap. Work in `f64` (promoting `f32` is exact), and trap
/// unless the truncation toward zero fits the target — `f > MIN-1 && f < MAX+1`
/// (using the exact float boundary constants; the `i64` signed lower bound is
/// closed because `-2^63 - 1` is not representable and rounds to `-2^63`).
pub(crate) fn trunc_trap(op: FToI, a: Reg) -> Result<Reg, Trap> {
    let (from, to, signed) = op.parts();
    let f: f64 = match from {
        FloatTy::F32 => a.f32() as f64,
        FloatTy::F64 => a.f64(),
    };
    if f.is_nan() {
        return Err(Trap::BadConversion);
    }
    // Bounds are written as explicit comparisons so the open-vs-closed distinction is
    // visible: the i64-signed *lower* bound is closed (`>=`) because `-2^63 - 1` is
    // not representable and rounds to `-2^63`; the rest are open.
    #[allow(clippy::manual_range_contains)]
    let in_range = match (to, signed) {
        (IntTy::I32, true) => f > -2_147_483_649.0 && f < 2_147_483_648.0,
        (IntTy::I32, false) => f > -1.0 && f < 4_294_967_296.0,
        (IntTy::I64, true) => f >= -9_223_372_036_854_775_808.0 && f < 9_223_372_036_854_775_808.0,
        (IntTy::I64, false) => f > -1.0 && f < 18_446_744_073_709_551_616.0,
    };
    if !in_range {
        return Err(Trap::BadConversion);
    }
    // In range, so the cast is exact (truncating toward zero, no saturation).
    Ok(match (to, signed) {
        (IntTy::I32, true) => Reg::from_i32(f as i32),
        (IntTy::I32, false) => Reg::from_i32(f as u32 as i32),
        (IntTy::I64, true) => Reg::from_i64(f as i64),
        (IntTy::I64, false) => Reg::from_i64(f as u64 as i64),
    })
}

pub(crate) fn i_to_f(op: IToF, a: Reg) -> Reg {
    match op {
        IToF::I32F32S => Reg::from_f32(a.i32() as f32),
        IToF::I32F32U => Reg::from_f32(a.i32() as u32 as f32),
        IToF::I64F32S => Reg::from_f32(a.i64() as f32),
        IToF::I64F32U => Reg::from_f32(a.i64() as u64 as f32),
        IToF::I32F64S => Reg::from_f64(a.i32() as f64),
        IToF::I32F64U => Reg::from_f64(a.i32() as u32 as f64),
        IToF::I64F64S => Reg::from_f64(a.i64() as f64),
        IToF::I64F64U => Reg::from_f64(a.i64() as u64 as f64),
    }
}

pub(crate) fn cast(op: CastOp, a: Reg) -> Reg {
    match op {
        CastOp::Demote => Reg::from_f32(a.f64() as f32),
        CastOp::Promote => Reg::from_f64(a.f32() as f64),
        CastOp::ReinterpI32F32 => Reg::from_f32(f32::from_bits(a.i32() as u32)),
        CastOp::ReinterpF32I32 => Reg::from_i32(a.f32().to_bits() as i32),
        CastOp::ReinterpI64F64 => Reg::from_f64(f64::from_bits(a.i64() as u64)),
        CastOp::ReinterpF64I64 => Reg::from_i64(a.f64().to_bits() as i64),
    }
}

/// Turn `width` raw little-endian bytes into the loaded value, sign- or zero-
/// extending narrow integer loads into the i32/i64 result type.
pub(crate) fn decode_loaded(rty: ValType, width: u32, signed: bool, raw: u64) -> Value {
    match rty {
        ValType::F32 => Value::F32(f32::from_bits(raw as u32)),
        ValType::F64 => Value::F64(f64::from_bits(raw)),
        // `v128` never reaches here — its loads go through the dedicated 16-byte path, not
        // a `LoadOp` (whose widths are ≤8). Total arm for exhaustiveness only.
        ValType::V128 => Value::V128([0; 16]),
        ValType::I32 | ValType::I64 | ValType::Ref | ValType::Cap => {
            let bits = width * 8;
            let ext = if signed && bits < 64 {
                let shift = 64 - bits;
                (((raw << shift) as i64) >> shift) as u64 // arithmetic sign-extend
            } else {
                raw
            };
            match rty {
                ValType::I32 | ValType::Cap => Value::I32(ext as i32),
                ValType::Ref => Value::Ref(ext), // opaque, stored/loaded as an i64-width word
                _ => Value::I64(ext as i64),
            }
        }
    }
}

/// The low 64 bits of a value, for storing (the store width selects how many bytes).
pub(crate) fn store_bits(v: Value) -> u64 {
    match v {
        Value::I32(x) => x as u32 as u64,
        Value::I64(x) => x as u64,
        Value::F32(x) => x.to_bits() as u64,
        Value::F64(x) => x.to_bits(),
        // `v128` stores go through the dedicated 16-byte path; a scalar store never sees one.
        // Total arm: low 8 bytes (little-endian).
        Value::V128(b) => u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        Value::Ref(x) => x, // opaque reference: its raw 64-bit word
    }
}

/// Access width in bytes of an atomic `ty` (§12) — also its natural-alignment requirement.
pub(crate) fn atomic_width(ty: IntTy) -> u32 {
    match ty {
        IntTy::I32 => 4,
        IntTy::I64 => 8,
    }
}

/// Low-`width`-bytes mask (`width` ∈ {4, 8}).
pub(crate) fn width_mask(width: u32) -> u64 {
    if width >= 8 {
        u64::MAX
    } else {
        (1u64 << (width * 8)) - 1
    }
}

/// Decode the low `ty`-width bytes (zero-extended, as from [`Mem::read_le`]) into a [`Value`].
pub(crate) fn atomic_decode(ty: IntTy, raw: u64) -> Value {
    match ty {
        IntTy::I32 => Value::I32(raw as i32),
        IntTy::I64 => Value::I64(raw as i64),
    }
}

/// Apply an atomic RMW: `old`/`arg` are the low `ty`-width bytes; returns the new low-`width` value.
pub(crate) fn atomic_rmw_apply(ty: IntTy, op: AtomicRmwOp, old: u64, arg: u64) -> u64 {
    match ty {
        IntTy::I32 => {
            let (o, a) = (old as u32, arg as u32);
            let r = match op {
                AtomicRmwOp::Add => o.wrapping_add(a),
                AtomicRmwOp::Sub => o.wrapping_sub(a),
                AtomicRmwOp::And => o & a,
                AtomicRmwOp::Or => o | a,
                AtomicRmwOp::Xor => o ^ a,
                AtomicRmwOp::Xchg => a,
            };
            r as u64
        }
        IntTy::I64 => match op {
            AtomicRmwOp::Add => old.wrapping_add(arg),
            AtomicRmwOp::Sub => old.wrapping_sub(arg),
            AtomicRmwOp::And => old & arg,
            AtomicRmwOp::Or => old | arg,
            AtomicRmwOp::Xor => old ^ arg,
            AtomicRmwOp::Xchg => arg,
        },
    }
}

pub(crate) fn bin32(op: BinOp, a: i32, b: i32) -> Result<i32, Trap> {
    Ok(match op {
        BinOp::Add => a.wrapping_add(b),
        BinOp::Sub => a.wrapping_sub(b),
        BinOp::Mul => a.wrapping_mul(b),
        BinOp::DivS => {
            check_div(b == 0, a == i32::MIN && b == -1)?;
            a.wrapping_div(b)
        }
        BinOp::DivU => {
            check_div(b == 0, false)?;
            ((a as u32) / (b as u32)) as i32
        }
        BinOp::RemS => {
            // `rem_s` traps only on a zero divisor. `INT_MIN % -1 == 0` — a perfectly
            // representable result, so it does *not* trap: traps are for results with no
            // representable value (§3b), and only the *quotient* overflows here, not the
            // remainder. (`wrapping_rem` yields 0.) See `div_s`, which does trap.
            check_div(b == 0, false)?;
            a.wrapping_rem(b)
        }
        BinOp::RemU => {
            check_div(b == 0, false)?;
            ((a as u32) % (b as u32)) as i32
        }
        BinOp::And => a & b,
        BinOp::Or => a | b,
        BinOp::Xor => a ^ b,
        // Shift amount is taken mod bitwidth (`wrapping_sh*` masks rhs to 0..31).
        BinOp::Shl => a.wrapping_shl(b as u32),
        BinOp::ShrS => a.wrapping_shr(b as u32),
        BinOp::ShrU => ((a as u32).wrapping_shr(b as u32)) as i32,
        // Rotation amount is also mod bitwidth (`rotate_*` reduces it internally).
        BinOp::Rotl => a.rotate_left(b as u32),
        BinOp::Rotr => a.rotate_right(b as u32),
    })
}

pub(crate) fn intun32(op: IntUnOp, a: i32) -> i32 {
    match op {
        IntUnOp::Clz => (a as u32).leading_zeros() as i32,
        IntUnOp::Ctz => (a as u32).trailing_zeros() as i32,
        IntUnOp::Popcnt => (a as u32).count_ones() as i32,
        IntUnOp::Extend8S => (a as i8) as i32,
        IntUnOp::Extend16S => (a as i16) as i32,
        IntUnOp::Extend32S => a, // identity for i32
    }
}

pub(crate) fn intun64(op: IntUnOp, a: i64) -> i64 {
    match op {
        IntUnOp::Clz => (a as u64).leading_zeros() as i64,
        IntUnOp::Ctz => (a as u64).trailing_zeros() as i64,
        IntUnOp::Popcnt => (a as u64).count_ones() as i64,
        IntUnOp::Extend8S => (a as i8) as i64,
        IntUnOp::Extend16S => (a as i16) as i64,
        IntUnOp::Extend32S => (a as i32) as i64,
    }
}

pub(crate) fn bin64(op: BinOp, a: i64, b: i64) -> Result<i64, Trap> {
    Ok(match op {
        BinOp::Add => a.wrapping_add(b),
        BinOp::Sub => a.wrapping_sub(b),
        BinOp::Mul => a.wrapping_mul(b),
        BinOp::DivS => {
            check_div(b == 0, a == i64::MIN && b == -1)?;
            a.wrapping_div(b)
        }
        BinOp::DivU => {
            check_div(b == 0, false)?;
            ((a as u64) / (b as u64)) as i64
        }
        BinOp::RemS => {
            // Only a zero divisor traps; `INT_MIN % -1 == 0` is representable (only the
            // quotient overflows, not the remainder), so it returns 0 — see `bin32`.
            check_div(b == 0, false)?;
            a.wrapping_rem(b)
        }
        BinOp::RemU => {
            check_div(b == 0, false)?;
            ((a as u64) % (b as u64)) as i64
        }
        BinOp::And => a & b,
        BinOp::Or => a | b,
        BinOp::Xor => a ^ b,
        BinOp::Shl => a.wrapping_shl(b as u32),
        BinOp::ShrS => a.wrapping_shr(b as u32),
        BinOp::ShrU => ((a as u64).wrapping_shr(b as u32)) as i64,
        BinOp::Rotl => a.rotate_left(b as u32),
        BinOp::Rotr => a.rotate_right(b as u32),
    })
}

#[inline]
pub(crate) fn check_div(by_zero: bool, overflow: bool) -> Result<(), Trap> {
    if by_zero {
        Err(Trap::DivByZero)
    } else if overflow {
        Err(Trap::IntOverflow)
    } else {
        Ok(())
    }
}

pub(crate) fn cmp32(op: CmpOp, a: i32, b: i32) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::LtS => a < b,
        CmpOp::LtU => (a as u32) < (b as u32),
        CmpOp::LeS => a <= b,
        CmpOp::LeU => (a as u32) <= (b as u32),
        CmpOp::GtS => a > b,
        CmpOp::GtU => (a as u32) > (b as u32),
        CmpOp::GeS => a >= b,
        CmpOp::GeU => (a as u32) >= (b as u32),
    }
}

pub(crate) fn cmp64(op: CmpOp, a: i64, b: i64) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::LtS => a < b,
        CmpOp::LtU => (a as u64) < (b as u64),
        CmpOp::LeS => a <= b,
        CmpOp::LeU => (a as u64) <= (b as u64),
        CmpOp::GtS => a > b,
        CmpOp::GtU => (a as u64) > (b as u64),
        CmpOp::GeS => a >= b,
        CmpOp::GeU => (a as u64) >= (b as u64),
    }
}
