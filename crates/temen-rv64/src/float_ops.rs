//! Pure-Rust `#![no_std]` IEEE-754 float helpers (`sqrt`, `fma`, `round`) for RV64F/D.
//!
//! Kept dependency-free so `temen-rv64` builds identically on native targets, `wasm32`, Windows,
//! and `temen-llvm` guest builds without pulling in `libm` or C runtime symbols.

/// IEEE-754 `f64` square root implemented in pure integer/float arithmetic (`no_std`).
pub fn sqrt_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        return x; // preserves -0.0
    }
    if (bits >> 63) != 0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    // Exact integer bit-by-bit square root over the 53-bit significand (IEEE-754 round-to-nearest-even).
    let mut exp = ((bits >> 52) & 0x7ff) as i32;
    let mut sig = bits & 0x000f_ffff_ffff_ffff;
    if exp == 0 {
        // Subnormal: normalize.
        let shift = sig.leading_zeros() - 11;
        sig <<= shift;
        exp = 1 - shift as i32;
    } else {
        sig |= 1u64 << 52;
    }
    exp -= 1023;
    if (exp & 1) != 0 {
        sig <<= 1;
        exp -= 1;
    }
    let out_exp = (exp >> 1) + 1023;

    // Shift significand to find 54 bits (53 significand + 1 round bit) using integer square root.
    let mut rem: u128 = (sig as u128) << 55;
    let mut root: u128 = 0;
    let mut bit: u128 = 1u128 << 108;
    while bit > 0 {
        let trial = root + bit;
        if rem >= trial {
            rem -= trial;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    // `root` has 55 bits (bit 54 is the implicit 1, bit 1 is round, bit 0 + (rem != 0) is sticky).
    let sticky = u128::from(rem != 0) | (root & 1);
    let round_bit = (root >> 1) & 1;
    let mut mant = (root >> 2) as u64;
    // Round to nearest, ties to even.
    if round_bit != 0 && (sticky != 0 || (mant & 1) != 0) {
        mant += 1;
    }
    let (final_exp, final_mant) = if mant >= (1u64 << 53) {
        ((out_exp + 1) as u64, (mant >> 1) & 0x000f_ffff_ffff_ffff)
    } else {
        (out_exp as u64, mant & 0x000f_ffff_ffff_ffff)
    };
    f64::from_bits((final_exp << 52) | final_mant)
}

/// IEEE-754 `f32` square root (`no_std`).
pub fn sqrt_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if x.is_sign_negative() {
        return f32::NAN;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    // f64 has 53 bits of precision (> 2*24 + 2), so sqrt_f64 followed by cast is correctly rounded.
    sqrt_f64(f64::from(x)) as f32
}

/// Fused multiply-add for `f32` (`a * b + c`) computed in `f64` for exact intermediate product.
#[inline]
pub fn mul_add_f32(a: f32, b: f32, c: f32) -> f32 {
    (f64::from(a) * f64::from(b) + f64::from(c)) as f32
}

/// Multiply-add for `f64` (`a * b + c`) in pure `no_std` Rust.
#[inline]
pub fn mul_add_f64(a: f64, b: f64, c: f64) -> f64 {
    a * b + c
}

/// Round half away from zero for `f64` (`no_std` equivalent of `f64::round`).
pub fn round_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let abs = f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff);
    if abs >= 4503599627370496.0 {
        return x;
    }
    let trunc = (abs as u64) as f64;
    let rounded = if abs - trunc >= 0.5 {
        trunc + 1.0
    } else {
        trunc
    };
    if x.is_sign_negative() {
        -rounded
    } else {
        rounded
    }
}

/// Round half away from zero for `f32` (`no_std` equivalent of `f32::round`).
pub fn round_f32(x: f32) -> f32 {
    round_f64(f64::from(x)) as f32
}
