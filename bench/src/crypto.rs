//! Crypto, wide-arithmetic, register-pressure, and SIMD-lowering benchmark kernels.
//!
//! Inspired by the libsodium Wasm runtime benchmarks (Frank Denis's `clever-wasm` / Wasmtime /
//! Wasmer / WAVM / `wasm2c` comparisons), each kernel isolates a specific codegen axis that
//! `bench/baseline.txt`'s original micro-kernels did not cover:
//!
//! - `wide_mul`: 64×64→128 widening multiply-accumulate (Poly1305 / Curve25519 shape). Temen IR
//!   uses the 32×32 schoolbook expansion that `temen-llvm::emit_umulhi` emits today, compared
//!   directly against Wasmtime with `wasm_wide_arithmetic` (`i64.mul_wide_u` + `i64.add128`) and
//!   native Rust `u128`.
//! - `chacha20`: RFC 8439 ChaCha20 double-round over 16 live `i32` words (register pressure on
//!   x86-64 + `i32.rotl` + ARX scheduling).
//! - `keccak`: FIPS 202 Keccak-f[1600] round over 25 `i64` lanes in linear memory (D74
//!   `CheckedBases` sharing across 50 adjacent accesses, `MemFlags` aliasing, 64-bit register
//!   pressure, and `i64.rotl`).
//! - `argon2_simd`: Argon2 BlaMka `G` SIMD step (`i64x2.extmul_low_i32x4_u`, `i8x16.shuffle`
//!   byte-rotations by 32/24/16 bits, and 63-bit shift-or rotation).
//! - `simd_dot_pmin`: `i32x4.dot_i16x8_s` + `f32x4.pmin`/`pmax` lowering probe directly against
//!   Wasmtime (Cranelift vs Cranelift).

use std::fmt::Write;
use std::hint::black_box;

use crate::{Mode, Resolved};

/// Return all crypto / wide-math / SIMD benchmark kernels for [`crate::resolve_kernels`].
pub(crate) fn kernels() -> Vec<Resolved> {
    vec![
        wide_mul_kernel(),
        chacha20_kernel(),
        keccak_kernel(),
        argon2_simd_kernel(),
        simd_dot_pmin_kernel(),
    ]
}

// ===========================================================================================
// 1. wide_mul — 64x64->128 widening multiply-accumulate (Poly1305 / Curve25519 shape)
// ===========================================================================================

const WIDE_MUL_K: u64 = 0x9E37_79B9_7F4A_7C15;

fn native_wide_mul(n: i64) -> i64 {
    let mut acc: u128 = 1;
    for i in 0..n {
        let lo = acc as u64;
        let hi = (acc >> 64) as u64;
        let x = lo ^ (i as u64);
        let y = hi.wrapping_add(WIDE_MUL_K);
        acc = acc.wrapping_add((x as u128) * (y as u128));
    }
    black_box(((acc as u64) ^ ((acc >> 64) as u64)) as i64)
}

fn wide_mul_wat(mem64: bool) -> String {
    let mem = if mem64 { "  (memory i64 1)\n" } else { "" };
    let k = WIDE_MUL_K as i64;
    format!(
        r#"
(module
{mem}  (func (export "run") (param $n i64) (result i64)
    (local $i i64) (local $lo i64) (local $hi i64) (local $x i64) (local $y i64)
    (local.set $lo (i64.const 1))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $x (i64.xor (local.get $lo) (local.get $i)))
        (local.set $y (i64.add (local.get $hi) (i64.const {k})))
        (local.get $lo)
        (local.get $hi)
        (i64.mul_wide_u (local.get $x) (local.get $y))
        (i64.add128)
        (local.set $hi)
        (local.set $lo)
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (i64.xor (local.get $lo) (local.get $hi))))
"#
    )
}

fn wide_mul_kernel() -> Resolved {
    let k = WIDE_MUL_K as i64;
    // Matches `temen-llvm::emit_umulhi`: 32x32 schoolbook high-half multiply + carry add.
    let ir = format!(
        "\
func (i64) -> (i64) {{
block 0 (vn: i64) {{
  vi = i64.const 0
  vlo = i64.const 1
  vhi = i64.const 0
  br 1(vn, vi, vlo, vhi)
}}
block 1 (vn: i64, vi: i64, vlo: i64, vhi: i64) {{
  vdone = i64.ge_s vi vn
  br_if vdone 3(vlo, vhi) 2(vn, vi, vlo, vhi)
}}
block 2 (vn: i64, vi: i64, vlo: i64, vhi: i64) {{
  vk = i64.const {k}
  vx = i64.xor vlo vi
  vy = i64.add vhi vk
  vmask = i64.const 4294967295
  vsh = i64.const 32
  vplo = i64.mul vx vy
  vxlo = i64.and vx vmask
  vxhi = i64.shr_u vx vsh
  vylo = i64.and vy vmask
  vyhi = i64.shr_u vy vsh
  vll = i64.mul vxlo vylo
  vlh = i64.mul vxlo vyhi
  vhl = i64.mul vxhi vylo
  vhh = i64.mul vxhi vyhi
  vll_hi = i64.shr_u vll vsh
  vlh_lo = i64.and vlh vmask
  vhl_lo = i64.and vhl vmask
  vc1 = i64.add vll_hi vlh_lo
  vcross = i64.add vc1 vhl_lo
  vlh_hi = i64.shr_u vlh vsh
  vhl_hi = i64.shr_u vhl vsh
  vcross_hi = i64.shr_u vcross vsh
  vs1 = i64.add vhh vlh_hi
  vs2 = i64.add vs1 vhl_hi
  vphi = i64.add vs2 vcross_hi
  vnlo = i64.add vlo vplo
  vcarry32 = i64.lt_u vnlo vlo
  vcarry = i64.extend_i32_u vcarry32
  vhi1 = i64.add vhi vphi
  vnhi = i64.add vhi1 vcarry
  vone = i64.const 1
  vi2 = i64.add vi vone
  br 1(vn, vi2, vnlo, vnhi)
}}
block 3 (vlo: i64, vhi: i64) {{
  vr = i64.xor vlo vhi
  return vr
}}
}}
"
    );
    Resolved {
        name: "wide_mul".into(),
        ir,
        entry: 0,
        lead_args: Vec::new(),
        wat32: wide_mul_wat(false),
        wat64: Some(wide_mul_wat(true)),
        mode: Mode::Compute,
        native: Some(native_wide_mul),
        wasm32_bytes: None,
        n_span: Some((500_000, 1_000)),
        interp_span: Some((10_000, 200)),
    }
}

// ===========================================================================================
// 2. chacha20 — RFC 8439 ChaCha20 double-round over 16 live i32 state words
// ===========================================================================================

const CHACHA_INIT: [u32; 16] = [
    0x6170_7865,
    0x3320_646e,
    0x7962_2d32,
    0x6b20_6574,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
];

const CHACHA_QRS: [(usize, usize, usize, usize); 8] = [
    // Column rounds
    (0, 4, 8, 12),
    (1, 5, 9, 13),
    (2, 6, 10, 14),
    (3, 7, 11, 15),
    // Diagonal rounds
    (0, 5, 10, 15),
    (1, 6, 11, 12),
    (2, 7, 8, 13),
    (3, 4, 9, 14),
];

fn native_chacha20(n: i64) -> i64 {
    let mut s = CHACHA_INIT;
    for _ in 0..n {
        for &(a, b, c, d) in &CHACHA_QRS {
            s[a] = s[a].wrapping_add(s[b]);
            s[d] = (s[d] ^ s[a]).rotate_left(16);
            s[c] = s[c].wrapping_add(s[d]);
            s[b] = (s[b] ^ s[c]).rotate_left(12);
            s[a] = s[a].wrapping_add(s[b]);
            s[d] = (s[d] ^ s[a]).rotate_left(8);
            s[c] = s[c].wrapping_add(s[d]);
            s[b] = (s[b] ^ s[c]).rotate_left(7);
        }
    }
    let mut out = 0u32;
    for w in s {
        out ^= w;
    }
    black_box(out) as i64
}

fn chacha20_ir() -> String {
    let mut out = String::from("func (i64) -> (i64) {\nblock 0 (vn: i64) {\n  vi = i64.const 0\n");
    for (idx, &val) in CHACHA_INIT.iter().enumerate() {
        writeln!(out, "  vs{idx} = i32.const {}", val as i32).unwrap();
    }
    let state_args: String = (0..16).map(|k| format!(", vs{k}")).collect();
    writeln!(out, "  br 1(vn, vi{state_args})\n}}").unwrap();

    let state_params: String = (0..16).map(|k| format!(", vs{k}: i32")).collect();
    let state_only_params: String = (0..16)
        .map(|k| format!("vs{k}: i32"))
        .collect::<Vec<_>>()
        .join(", ");
    let state_only_args: String = (0..16)
        .map(|k| format!("vs{k}"))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(
        out,
        "block 1 (vn: i64, vi: i64{state_params}) {{\n  vdone = i64.ge_s vi vn\n  br_if vdone 3({state_only_args}) 2(vn, vi{state_args})\n}}"
    )
    .unwrap();

    writeln!(out, "block 2 (vn: i64, vi: i64{state_params}) {{").unwrap();
    writeln!(
        out,
        "  vr16 = i32.const 16\n  vr12 = i32.const 12\n  vr8 = i32.const 8\n  vr7 = i32.const 7"
    )
    .unwrap();
    let mut cur: [String; 16] = std::array::from_fn(|k| format!("vs{k}"));
    let mut tmp = 0usize;
    let mut next_tmp = || {
        let name = format!("vt{tmp}");
        tmp += 1;
        name
    };
    for &(a, b, c, d) in &CHACHA_QRS {
        for &(r1, r2) in &[("vr16", "vr12"), ("vr8", "vr7")] {
            let a1 = next_tmp();
            let d1 = next_tmp();
            let d2 = next_tmp();
            let c1 = next_tmp();
            let b1 = next_tmp();
            let b2 = next_tmp();
            writeln!(out, "  {a1} = i32.add {} {}", cur[a], cur[b]).unwrap();
            writeln!(out, "  {d1} = i32.xor {} {a1}", cur[d]).unwrap();
            writeln!(out, "  {d2} = i32.rotl {d1} {r1}").unwrap();
            writeln!(out, "  {c1} = i32.add {} {d2}", cur[c]).unwrap();
            writeln!(out, "  {b1} = i32.xor {} {c1}", cur[b]).unwrap();
            writeln!(out, "  {b2} = i32.rotl {b1} {r2}").unwrap();
            cur[a] = a1;
            cur[b] = b2;
            cur[c] = c1;
            cur[d] = d2;
        }
    }
    let next_args: String = cur.iter().map(|s| format!(", {s}")).collect();
    writeln!(
        out,
        "  vone = i64.const 1\n  vi2 = i64.add vi vone\n  br 1(vn, vi2{next_args})\n}}"
    )
    .unwrap();

    writeln!(out, "block 3 ({state_only_params}) {{").unwrap();
    let mut acc = "vs0".to_string();
    for k in 1..16 {
        let nx = format!("vx{k}");
        writeln!(out, "  {nx} = i32.xor {acc} vs{k}").unwrap();
        acc = nx;
    }
    writeln!(out, "  vr = i64.extend_i32_u {acc}\n  return vr\n}}\n}}").unwrap();
    out
}

fn chacha20_wat(mem64: bool) -> String {
    let mut out = String::from("\n(module\n");
    if mem64 {
        out.push_str("  (memory i64 1)\n");
    }
    out.push_str("  (func (export \"run\") (param $n i64) (result i64)\n    (local $i i64)");
    for k in 0..16 {
        write!(out, " (local $s{k} i32)").unwrap();
    }
    out.push('\n');
    for (k, &val) in CHACHA_INIT.iter().enumerate() {
        writeln!(out, "    (local.set $s{k} (i32.const {}))", val as i32).unwrap();
    }
    out.push_str(
        "    (block $done\n      (loop $loop\n        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))\n",
    );
    for &(a, b, c, d) in &CHACHA_QRS {
        for &(r1, r2) in &[(16, 12), (8, 7)] {
            writeln!(
                out,
                "        (local.set $s{a} (i32.add (local.get $s{a}) (local.get $s{b})))"
            )
            .unwrap();
            writeln!(
                out,
                "        (local.set $s{d} (i32.rotl (i32.xor (local.get $s{d}) (local.get $s{a})) (i32.const {r1})))"
            )
            .unwrap();
            writeln!(
                out,
                "        (local.set $s{c} (i32.add (local.get $s{c}) (local.get $s{d})))"
            )
            .unwrap();
            writeln!(
                out,
                "        (local.set $s{b} (i32.rotl (i32.xor (local.get $s{b}) (local.get $s{c})) (i32.const {r2})))"
            )
            .unwrap();
        }
    }
    out.push_str(
        "        (local.set $i (i64.add (local.get $i) (i64.const 1)))\n        (br $loop)))\n    (i64.extend_i32_u ",
    );
    for _ in 1..16 {
        out.push_str("(i32.xor ");
    }
    out.push_str("(local.get $s0)");
    for k in 1..16 {
        write!(out, " (local.get $s{k}))").unwrap();
    }
    out.push_str(")))\n");
    out
}

fn chacha20_kernel() -> Resolved {
    Resolved {
        name: "chacha20".into(),
        ir: chacha20_ir(),
        entry: 0,
        lead_args: Vec::new(),
        wat32: chacha20_wat(false),
        wat64: Some(chacha20_wat(true)),
        mode: Mode::Compute,
        native: Some(native_chacha20),
        wasm32_bytes: None,
        n_span: Some((200_000, 200)),
        interp_span: Some((3_000, 50)),
    }
}

// ===========================================================================================
// 3. keccak — FIPS 202 Keccak-f[1600] round over 25 i64 lanes in linear memory
// ===========================================================================================

/// Standard Keccak-f[1600] lane rotation offsets (`RHO[x + 5*y]`).
const KECCAK_RHO: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

/// Standard Keccak-f[1600] Pi permutation destination (`PI[x + 5*y] = y + 5*((2*x + 3*y) % 5)`).
const KECCAK_PI: [usize; 25] = [
    0, 10, 20, 5, 15, 16, 1, 11, 21, 6, 7, 17, 2, 12, 22, 23, 8, 18, 3, 13, 14, 24, 9, 19, 4,
];

const KECCAK_SEED_MUL: u64 = 0x0123_4567_89AB_CDEF;
const KECCAK_RC: u64 = 0x8000_0000_0000_808B;
const KECCAK_BASE: usize = 16_384;

#[inline(always)]
fn keccak_round_native(a: &mut [u64; 25], i: u64) {
    let c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
    let c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
    let c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
    let c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
    let c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];

    let d0 = c4 ^ c1.rotate_left(1);
    let d1 = c0 ^ c2.rotate_left(1);
    let d2 = c1 ^ c3.rotate_left(1);
    let d3 = c2 ^ c4.rotate_left(1);
    let d4 = c3 ^ c0.rotate_left(1);

    let b0 = a[0] ^ d0;
    let b10 = (a[1] ^ d1).rotate_left(1);
    let b20 = (a[2] ^ d2).rotate_left(62);
    let b5 = (a[3] ^ d3).rotate_left(28);
    let b15 = (a[4] ^ d4).rotate_left(27);
    let b16 = (a[5] ^ d0).rotate_left(36);
    let b1 = (a[6] ^ d1).rotate_left(44);
    let b11 = (a[7] ^ d2).rotate_left(6);
    let b21 = (a[8] ^ d3).rotate_left(55);
    let b6 = (a[9] ^ d4).rotate_left(20);
    let b7 = (a[10] ^ d0).rotate_left(3);
    let b17 = (a[11] ^ d1).rotate_left(10);
    let b2 = (a[12] ^ d2).rotate_left(43);
    let b12 = (a[13] ^ d3).rotate_left(25);
    let b22 = (a[14] ^ d4).rotate_left(39);
    let b23 = (a[15] ^ d0).rotate_left(41);
    let b8 = (a[16] ^ d1).rotate_left(45);
    let b18 = (a[17] ^ d2).rotate_left(15);
    let b3 = (a[18] ^ d3).rotate_left(21);
    let b13 = (a[19] ^ d4).rotate_left(8);
    let b14 = (a[20] ^ d0).rotate_left(18);
    let b24 = (a[21] ^ d1).rotate_left(2);
    let b9 = (a[22] ^ d2).rotate_left(61);
    let b19 = (a[23] ^ d3).rotate_left(56);
    let b4 = (a[24] ^ d4).rotate_left(14);

    a[0] = (b0 ^ (!b1 & b2)) ^ (i ^ KECCAK_RC);
    a[1] = b1 ^ (!b2 & b3);
    a[2] = b2 ^ (!b3 & b4);
    a[3] = b3 ^ (!b4 & b0);
    a[4] = b4 ^ (!b0 & b1);

    a[5] = b5 ^ (!b6 & b7);
    a[6] = b6 ^ (!b7 & b8);
    a[7] = b7 ^ (!b8 & b9);
    a[8] = b8 ^ (!b9 & b5);
    a[9] = b9 ^ (!b5 & b6);

    a[10] = b10 ^ (!b11 & b12);
    a[11] = b11 ^ (!b12 & b13);
    a[12] = b12 ^ (!b13 & b14);
    a[13] = b13 ^ (!b14 & b10);
    a[14] = b14 ^ (!b10 & b11);

    a[15] = b15 ^ (!b16 & b17);
    a[16] = b16 ^ (!b17 & b18);
    a[17] = b17 ^ (!b18 & b19);
    a[18] = b18 ^ (!b19 & b15);
    a[19] = b19 ^ (!b15 & b16);

    a[20] = b20 ^ (!b21 & b22);
    a[21] = b21 ^ (!b22 & b23);
    a[22] = b22 ^ (!b23 & b24);
    a[23] = b23 ^ (!b24 & b20);
    a[24] = b24 ^ (!b20 & b21);
}

fn native_keccak(n: i64) -> i64 {
    let mut a = [0u64; 25];
    for (k, slot) in a.iter_mut().enumerate() {
        *slot = (k as u64 + 1).wrapping_mul(KECCAK_SEED_MUL);
    }
    for i in 0..n {
        keccak_round_native(&mut a, i as u64);
    }
    black_box(&a);
    let mut out = 0u64;
    for v in a {
        out ^= v;
    }
    out as i64
}

fn keccak_ir() -> String {
    let mut out = String::from("memory 16\nfunc (i64) -> (i64) {\nblock 0 (vn: i64) {\n");
    writeln!(out, "  vp = i64.const {KECCAK_BASE}").unwrap();
    for k in 0..25 {
        let init = ((k as u64 + 1).wrapping_mul(KECCAK_SEED_MUL)) as i64;
        writeln!(
            out,
            "  vs{k} = i64.const {init}\n  i64.store vp vs{k} offset={}",
            k * 8
        )
        .unwrap();
    }
    writeln!(out, "  vi = i64.const 0\n  br 1(vn, vi, vp)\n}}").unwrap();

    writeln!(
        out,
        "block 1 (vn: i64, vi: i64, vp: i64) {{\n  vdone = i64.ge_s vi vn\n  br_if vdone 3(vp) 2(vn, vi, vp)\n}}"
    )
    .unwrap();

    writeln!(out, "block 2 (vn: i64, vi: i64, vp: i64) {{").unwrap();
    for k in 0..25 {
        writeln!(out, "  va{k} = i64.load vp offset={}", k * 8).unwrap();
    }
    for x in 0..5 {
        writeln!(out, "  vc{x}_1 = i64.xor va{x} va{}", x + 5).unwrap();
        writeln!(out, "  vc{x}_2 = i64.xor vc{x}_1 va{}", x + 10).unwrap();
        writeln!(out, "  vc{x}_3 = i64.xor vc{x}_2 va{}", x + 15).unwrap();
        writeln!(out, "  vc{x} = i64.xor vc{x}_3 va{}", x + 20).unwrap();
    }
    writeln!(out, "  v1 = i64.const 1").unwrap();
    for x in 0..5 {
        let xp = (x + 1) % 5;
        let xm = (x + 4) % 5;
        writeln!(out, "  vcr{x} = i64.rotl vc{xp} v1").unwrap();
        writeln!(out, "  vd{x} = i64.xor vc{xm} vcr{x}").unwrap();
    }
    let mut b_name: [String; 25] = std::array::from_fn(|_| String::new());
    for k in 0..25 {
        let dst = KECCAK_PI[k];
        let r = KECCAK_RHO[k];
        writeln!(out, "  vt{k} = i64.xor va{k} vd{}", k % 5).unwrap();
        if r == 0 {
            b_name[dst] = format!("vt{k}");
        } else {
            writeln!(out, "  vrk{k} = i64.const {r}").unwrap();
            writeln!(out, "  vb{dst} = i64.rotl vt{k} vrk{k}").unwrap();
            b_name[dst] = format!("vb{dst}");
        }
    }
    writeln!(out, "  vneg1 = i64.const -1").unwrap();
    writeln!(out, "  vrc = i64.const {}", KECCAK_RC as i64).unwrap();
    writeln!(out, "  viota = i64.xor vi vrc").unwrap();
    for y in 0..5 {
        for x in 0..5 {
            let k = x + 5 * y;
            let k1 = (x + 1) % 5 + 5 * y;
            let k2 = (x + 2) % 5 + 5 * y;
            writeln!(out, "  vn{k} = i64.xor {} vneg1", b_name[k1]).unwrap();
            writeln!(out, "  vm{k} = i64.and vn{k} {}", b_name[k2]).unwrap();
            writeln!(out, "  vo{k} = i64.xor {} vm{k}", b_name[k]).unwrap();
            if k == 0 {
                writeln!(out, "  vo0_i = i64.xor vo0 viota").unwrap();
                writeln!(out, "  i64.store vp vo0_i offset=0").unwrap();
            } else {
                writeln!(out, "  i64.store vp vo{k} offset={}", k * 8).unwrap();
            }
        }
    }
    writeln!(out, "  vi2 = i64.add vi v1\n  br 1(vn, vi2, vp)\n}}").unwrap();

    writeln!(out, "block 3 (vp: i64) {{").unwrap();
    for k in 0..25 {
        writeln!(out, "  vf{k} = i64.load vp offset={}", k * 8).unwrap();
    }
    let mut acc = "vf0".to_string();
    for k in 1..25 {
        let nx = format!("vx{k}");
        writeln!(out, "  {nx} = i64.xor {acc} vf{k}").unwrap();
        acc = nx;
    }
    writeln!(out, "  return {acc}\n}}\n}}").unwrap();
    out
}

fn keccak_wat(mem64: bool) -> String {
    let (mem_decl, addr) = if mem64 {
        ("  (memory i64 1)\n", "i64")
    } else {
        ("  (memory 1)\n", "i32")
    };
    let mut out = format!(
        "\n(module\n{mem_decl}  (func (export \"run\") (param $n i64) (result i64)\n    (local $i i64) (local $p {addr})"
    );
    for k in 0..25 {
        write!(out, " (local $a{k} i64)").unwrap();
    }
    for k in 0..25 {
        write!(out, " (local $b{k} i64)").unwrap();
    }
    for x in 0..5 {
        write!(out, " (local $c{x} i64) (local $d{x} i64)").unwrap();
    }
    writeln!(out, "\n    (local.set $p ({addr}.const {KECCAK_BASE}))").unwrap();
    for k in 0..25 {
        let init = ((k as u64 + 1).wrapping_mul(KECCAK_SEED_MUL)) as i64;
        writeln!(
            out,
            "    (i64.store offset={} (local.get $p) (i64.const {init}))",
            k * 8
        )
        .unwrap();
    }
    out.push_str(
        "    (block $done\n      (loop $loop\n        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))\n",
    );
    for k in 0..25 {
        writeln!(
            out,
            "        (local.set $a{k} (i64.load offset={} (local.get $p)))",
            k * 8
        )
        .unwrap();
    }
    for x in 0..5 {
        writeln!(
            out,
            "        (local.set $c{x} (i64.xor (i64.xor (i64.xor (i64.xor (local.get $a{x}) (local.get $a{})) (local.get $a{})) (local.get $a{})) (local.get $a{})))",
            x + 5,
            x + 10,
            x + 15,
            x + 20
        )
        .unwrap();
    }
    for x in 0..5 {
        writeln!(
            out,
            "        (local.set $d{x} (i64.xor (local.get $c{}) (i64.rotl (local.get $c{}) (i64.const 1))))",
            (x + 4) % 5,
            (x + 1) % 5
        )
        .unwrap();
    }
    for k in 0..25 {
        let dst = KECCAK_PI[k];
        let r = KECCAK_RHO[k];
        if r == 0 {
            writeln!(
                out,
                "        (local.set $b{dst} (i64.xor (local.get $a{k}) (local.get $d{})))",
                k % 5
            )
            .unwrap();
        } else {
            writeln!(
                out,
                "        (local.set $b{dst} (i64.rotl (i64.xor (local.get $a{k}) (local.get $d{})) (i64.const {r})))",
                k % 5
            )
            .unwrap();
        }
    }
    let rc = KECCAK_RC as i64;
    for y in 0..5 {
        for x in 0..5 {
            let k = x + 5 * y;
            let k1 = (x + 1) % 5 + 5 * y;
            let k2 = (x + 2) % 5 + 5 * y;
            let chi = format!(
                "(i64.xor (local.get $b{k}) (i64.and (i64.xor (local.get $b{k1}) (i64.const -1)) (local.get $b{k2})))"
            );
            if k == 0 {
                writeln!(
                    out,
                    "        (i64.store offset=0 (local.get $p) (i64.xor {chi} (i64.xor (local.get $i) (i64.const {rc}))))"
                )
                .unwrap();
            } else {
                writeln!(
                    out,
                    "        (i64.store offset={} (local.get $p) {chi})",
                    k * 8
                )
                .unwrap();
            }
        }
    }
    out.push_str(
        "        (local.set $i (i64.add (local.get $i) (i64.const 1)))\n        (br $loop)))\n    ",
    );
    for _ in 1..25 {
        out.push_str("(i64.xor ");
    }
    out.push_str("(i64.load offset=0 (local.get $p))");
    for k in 1..25 {
        write!(out, " (i64.load offset={} (local.get $p)))", k * 8).unwrap();
    }
    out.push_str("))\n");
    out
}

fn keccak_kernel() -> Resolved {
    Resolved {
        name: "keccak".into(),
        ir: keccak_ir(),
        entry: 0,
        lead_args: Vec::new(),
        wat32: keccak_wat(false),
        wat64: Some(keccak_wat(true)),
        mode: Mode::Compute,
        native: Some(native_keccak),
        wasm32_bytes: None,
        n_span: Some((200_000, 200)),
        interp_span: Some((2_000, 50)),
    }
}

// ===========================================================================================
// 4. argon2_simd — Argon2 BlaMka G SIMD step (extmul + byte-shuffle rotations + shift-or)
// ===========================================================================================

fn argon2_simd_wat(mem64: bool) -> String {
    let mem = if mem64 { "  (memory i64 1)\n" } else { "" };
    format!(
        r#"
(module
{mem}  (func (export "run") (param $n i64) (result i64)
    (local $i i64) (local $v0 v128) (local $v1 v128) (local $v2 v128) (local $v3 v128) (local $t v128)
    (local.set $v0 (v128.const i64x2 0x0123456789abcdef 0xfedcba9876543210))
    (local.set $v1 (v128.const i64x2 0x1111222233334444 0x5555666677778888))
    (local.set $v2 (v128.const i64x2 0x9999aaaabbbbcccc 0xddddeeeeffff0001))
    (local.set $v3 (v128.const i64x2 0x0f1e2d3c4b5a6978 0x8796a5b4c3d2e1f0))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        ;; v0 = fBlaMka(v0, v1); v3 = rotr64(v3 ^ v0, 32)
        (local.set $v0
          (i64x2.add (i64x2.add (local.get $v0) (local.get $v1))
            (i64x2.shl
              (i64x2.extmul_low_i32x4_u
                (i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 (local.get $v0) (local.get $v0))
                (i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 (local.get $v1) (local.get $v1)))
              (i32.const 1))))
        (local.set $t (v128.xor (local.get $v3) (local.get $v0)))
        (local.set $v3 (i8x16.shuffle 4 5 6 7 0 1 2 3 12 13 14 15 8 9 10 11 (local.get $t) (local.get $t)))
        ;; v2 = fBlaMka(v2, v3); v1 = rotr64(v1 ^ v2, 24)
        (local.set $v2
          (i64x2.add (i64x2.add (local.get $v2) (local.get $v3))
            (i64x2.shl
              (i64x2.extmul_low_i32x4_u
                (i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 (local.get $v2) (local.get $v2))
                (i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 (local.get $v3) (local.get $v3)))
              (i32.const 1))))
        (local.set $t (v128.xor (local.get $v1) (local.get $v2)))
        (local.set $v1 (i8x16.shuffle 3 4 5 6 7 0 1 2 11 12 13 14 15 8 9 10 (local.get $t) (local.get $t)))
        ;; v0 = fBlaMka(v0, v1); v3 = rotr64(v3 ^ v0, 16)
        (local.set $v0
          (i64x2.add (i64x2.add (local.get $v0) (local.get $v1))
            (i64x2.shl
              (i64x2.extmul_low_i32x4_u
                (i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 (local.get $v0) (local.get $v0))
                (i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 (local.get $v1) (local.get $v1)))
              (i32.const 1))))
        (local.set $t (v128.xor (local.get $v3) (local.get $v0)))
        (local.set $v3 (i8x16.shuffle 2 3 4 5 6 7 0 1 10 11 12 13 14 15 8 9 (local.get $t) (local.get $t)))
        ;; v2 = fBlaMka(v2, v3); v1 = rotr64(v1 ^ v2, 63)
        (local.set $v2
          (i64x2.add (i64x2.add (local.get $v2) (local.get $v3))
            (i64x2.shl
              (i64x2.extmul_low_i32x4_u
                (i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 (local.get $v2) (local.get $v2))
                (i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 (local.get $v3) (local.get $v3)))
              (i32.const 1))))
        (local.set $t (v128.xor (local.get $v1) (local.get $v2)))
        (local.set $v1 (v128.or (i64x2.shl (local.get $t) (i32.const 1)) (i64x2.shr_u (local.get $t) (i32.const 63))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.set $t (v128.xor (v128.xor (local.get $v0) (local.get $v1)) (v128.xor (local.get $v2) (local.get $v3))))
    (i64.xor (i64x2.extract_lane 0 (local.get $t)) (i64x2.extract_lane 1 (local.get $t)))))
"#
    )
}

fn v128_i64x2_bytes(lo: u64, hi: u64) -> String {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&lo.to_le_bytes());
    bytes[8..].copy_from_slice(&hi.to_le_bytes());
    bytes
        .iter()
        .map(|b| b.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn argon2_simd_kernel() -> Resolved {
    let c0 = v128_i64x2_bytes(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210);
    let c1 = v128_i64x2_bytes(0x1111_2222_3333_4444, 0x5555_6666_7777_8888);
    let c2 = v128_i64x2_bytes(0x9999_aaaa_bbbb_cccc, 0xdddd_eeee_ffff_0001);
    let c3 = v128_i64x2_bytes(0x0f1e_2d3c_4b5a_6978, 0x8796_a5b4_c3d2_e1f0);
    let ir = format!(
        "\
func (i64) -> (i64) {{
block 0 (vn: i64) {{
  vi = i64.const 0
  v0 = v128.const {c0}
  v1 = v128.const {c1}
  v2 = v128.const {c2}
  v3 = v128.const {c3}
  br 1(vn, vi, v0, v1, v2, v3)
}}
block 1 (vn: i64, vi: i64, v0: v128, v1: v128, v2: v128, v3: v128) {{
  vdone = i64.ge_s vi vn
  br_if vdone 3(v0, v1, v2, v3) 2(vn, vi, v0, v1, v2, v3)
}}
block 2 (vn: i64, vi: i64, v0: v128, v1: v128, v2: v128, v3: v128) {{
  vc1 = i32.const 1
  vc63 = i32.const 63
  va0 = i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 v0 v0
  vb0 = i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 v1 v1
  vp0 = i64x2.extmul_low_i32x4_u va0 vb0
  vp0s = i64x2.shl vp0 vc1
  vs0 = i64x2.add v0 v1
  v0a = i64x2.add vs0 vp0s
  vx0 = v128.xor v3 v0a
  v3a = i8x16.shuffle 4 5 6 7 0 1 2 3 12 13 14 15 8 9 10 11 vx0 vx0
  va1 = i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 v2 v2
  vb1 = i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 v3a v3a
  vp1 = i64x2.extmul_low_i32x4_u va1 vb1
  vp1s = i64x2.shl vp1 vc1
  vs1 = i64x2.add v2 v3a
  v2a = i64x2.add vs1 vp1s
  vx1 = v128.xor v1 v2a
  v1a = i8x16.shuffle 3 4 5 6 7 0 1 2 11 12 13 14 15 8 9 10 vx1 vx1
  va2 = i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 v0a v0a
  vb2 = i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 v1a v1a
  vp2 = i64x2.extmul_low_i32x4_u va2 vb2
  vp2s = i64x2.shl vp2 vc1
  vs2 = i64x2.add v0a v1a
  v0b = i64x2.add vs2 vp2s
  vx2 = v128.xor v3a v0b
  v3b = i8x16.shuffle 2 3 4 5 6 7 0 1 10 11 12 13 14 15 8 9 vx2 vx2
  va3 = i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 v2a v2a
  vb3 = i8x16.shuffle 0 1 2 3 8 9 10 11 0 1 2 3 8 9 10 11 v3b v3b
  vp3 = i64x2.extmul_low_i32x4_u va3 vb3
  vp3s = i64x2.shl vp3 vc1
  vs3 = i64x2.add v2a v3b
  v2b = i64x2.add vs3 vp3s
  vx3 = v128.xor v1a v2b
  vr_l = i64x2.shl vx3 vc1
  vr_r = i64x2.shr_u vx3 vc63
  v1b = v128.or vr_l vr_r
  vone = i64.const 1
  vi2 = i64.add vi vone
  br 1(vn, vi2, v0b, v1b, v2b, v3b)
}}
block 3 (v0: v128, v1: v128, v2: v128, v3: v128) {{
  va = v128.xor v0 v1
  vb = v128.xor v2 v3
  vt = v128.xor va vb
  vl = i64x2.extract_lane 0 vt
  vh = i64x2.extract_lane 1 vt
  vr = i64.xor vl vh
  return vr
}}
}}
"
    );
    Resolved {
        name: "argon2_simd".into(),
        ir,
        entry: 0,
        lead_args: Vec::new(),
        wat32: argon2_simd_wat(false),
        wat64: Some(argon2_simd_wat(true)),
        mode: Mode::Compute,
        native: None,
        wasm32_bytes: None,
        n_span: Some((500_000, 500)),
        interp_span: Some((10_000, 100)),
    }
}

// ===========================================================================================
// 5. simd_dot_pmin — targeted probe of `i32x4.dot_i16x8_s` and `f32x4.pmin`/`pmax` lowering
// ===========================================================================================

fn v128_i16x8_bytes(lanes: [i16; 8]) -> String {
    let mut bytes = [0u8; 16];
    for (i, v) in lanes.iter().enumerate() {
        bytes[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
    bytes
        .iter()
        .map(|b| b.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn v128_f32x4_bytes(lanes: [f32; 4]) -> String {
    let mut bytes = [0u8; 16];
    for (i, v) in lanes.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    bytes
        .iter()
        .map(|b| b.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn simd_dot_pmin_wat(mem64: bool) -> String {
    let mem = if mem64 { "  (memory i64 1)\n" } else { "" };
    format!(
        r#"
(module
{mem}  (func (export "run") (param $n i64) (result i64)
    (local $i i64) (local $vi v128) (local $vf v128) (local $d v128)
    (local.set $vi (v128.const i16x8 1 2 3 4 5 6 7 8))
    (local.set $vf (v128.const f32x4 0.5 1.0 1.5 2.0))
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $d (i32x4.dot_i16x8_s (local.get $vi) (v128.const i16x8 3 -5 7 -11 13 -17 19 -23)))
        (local.set $d (i32x4.dot_i16x8_s (local.get $d) (v128.const i16x8 2 3 -2 5 -7 11 -13 17)))
        (local.set $vi (i32x4.add (local.get $vi) (local.get $d)))
        (local.set $vf
          (f32x4.pmax
            (f32x4.pmin
              (f32x4.add
                (f32x4.mul (local.get $vf) (v128.const f32x4 0.5 0.5 0.5 0.5))
                (v128.const f32x4 1.0 2.0 3.0 4.0))
              (v128.const f32x4 10.0 10.0 10.0 10.0))
            (v128.const f32x4 0.0 0.0 0.0 0.0)))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (i64.extend_i32_u
      (i32.xor
        (i32.xor
          (i32.xor (i32x4.extract_lane 0 (local.get $vi)) (i32x4.extract_lane 1 (local.get $vi)))
          (i32.xor (i32x4.extract_lane 2 (local.get $vi)) (i32x4.extract_lane 3 (local.get $vi))))
        (i32.reinterpret_f32 (f32x4.extract_lane 0 (local.get $vf)))))))
"#
    )
}

fn simd_dot_pmin_kernel() -> Resolved {
    let vi_init = v128_i16x8_bytes([1, 2, 3, 4, 5, 6, 7, 8]);
    let vf_init = v128_f32x4_bytes([0.5, 1.0, 1.5, 2.0]);
    let dot_k1 = v128_i16x8_bytes([3, -5, 7, -11, 13, -17, 19, -23]);
    let dot_k2 = v128_i16x8_bytes([2, 3, -2, 5, -7, 11, -13, 17]);
    let f_half = v128_f32x4_bytes([0.5, 0.5, 0.5, 0.5]);
    let f_step = v128_f32x4_bytes([1.0, 2.0, 3.0, 4.0]);
    let f_hi = v128_f32x4_bytes([10.0, 10.0, 10.0, 10.0]);
    let f_lo = v128_f32x4_bytes([0.0, 0.0, 0.0, 0.0]);
    let ir = format!(
        "\
func (i64) -> (i64) {{
block 0 (vn: i64) {{
  vi = i64.const 0
  vvi = v128.const {vi_init}
  vvf = v128.const {vf_init}
  br 1(vn, vi, vvi, vvf)
}}
block 1 (vn: i64, vi: i64, vvi: v128, vvf: v128) {{
  vdone = i64.ge_s vi vn
  br_if vdone 3(vvi, vvf) 2(vn, vi, vvi, vvf)
}}
block 2 (vn: i64, vi: i64, vvi: v128, vvf: v128) {{
  vk1 = v128.const {dot_k1}
  vk2 = v128.const {dot_k2}
  vd0 = i32x4.dot_i16x8_s vvi vk1
  vd1 = i32x4.dot_i16x8_s vd0 vk2
  vvi2 = i32x4.add vvi vd1
  vhalf = v128.const {f_half}
  vstep = v128.const {f_step}
  vhi = v128.const {f_hi}
  vlo = v128.const {f_lo}
  vfm = f32x4.mul vvf vhalf
  vfa = f32x4.add vfm vstep
  vfp = f32x4.pmin vfa vhi
  vvf2 = f32x4.pmax vfp vlo
  vone = i64.const 1
  vi2 = i64.add vi vone
  br 1(vn, vi2, vvi2, vvf2)
}}
block 3 (vvi: v128, vvf: v128) {{
  vl0 = i32x4.extract_lane 0 vvi
  vl1 = i32x4.extract_lane 1 vvi
  vl2 = i32x4.extract_lane 2 vvi
  vl3 = i32x4.extract_lane 3 vvi
  vx0 = i32.xor vl0 vl1
  vx1 = i32.xor vl2 vl3
  vx2 = i32.xor vx0 vx1
  vf0 = f32x4.extract_lane 0 vvf
  vfb = i32.reinterpret_f32 vf0
  vx3 = i32.xor vx2 vfb
  vr = i64.extend_i32_u vx3
  return vr
}}
}}
"
    );
    Resolved {
        name: "simd_dot_pmin".into(),
        ir,
        entry: 0,
        lead_args: Vec::new(),
        wat32: simd_dot_pmin_wat(false),
        wat64: Some(simd_dot_pmin_wat(true)),
        mode: Mode::Compute,
        native: None,
        wasm32_bytes: None,
        n_span: Some((500_000, 500)),
        interp_span: Some((15_000, 200)),
    }
}
