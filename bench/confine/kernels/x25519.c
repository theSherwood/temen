// Real RFC 7748 X25519 Curve25519 scalar multiplication kernel (libsodium
// `crypto_scalarmult_curve25519` sandy2x/donna64 5x51-bit limb arithmetic over GF(2^255 - 19)) —
// freestanding C for `clang -O2` (native, `temen-llvm` LP64, `wasm32`, `wasm64`).
//
// Each iteration executes a full 255-step constant-time Montgomery ladder + Fermat inversion
// (`z^(2^255 - 21)`) using `unsigned __int128` 64x64->128 multiply-accumulate, chaining the
// resulting 32-byte shared secret into the next scalar.

typedef __UINT8_TYPE__ u8;
typedef __UINT32_TYPE__ u32;
typedef __UINT64_TYPE__ u64;
typedef unsigned __int128 u128;

static inline u128 mul64x64(u64 a, u64 b) {
#if defined(__wasm__) && !defined(__wasm_wide_arithmetic__)
    u64 a0 = (u32)a, a1 = a >> 32;
    u64 b0 = (u32)b, b1 = b >> 32;
    u64 p00 = a0 * b0;
    u64 p01 = a0 * b1;
    u64 p10 = a1 * b0;
    u64 p11 = a1 * b1;
    u64 mid = (p00 >> 32) + (u32)p01 + (u32)p10;
    u64 lo = (p00 & 0xffffffffULL) | (mid << 32);
    u64 hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return (u128)lo | ((u128)hi << 64);
#else
    return (u128)a * (u128)b;
#endif
}

typedef u64 fe51[5];

static const u64 MASK51 = (1ULL << 51) - 1;

static inline u64 load64_le(const u8 *p) {
    return ((u64)p[0]) | ((u64)p[1] << 8) | ((u64)p[2] << 16) | ((u64)p[3] << 24) |
           ((u64)p[4] << 32) | ((u64)p[5] << 40) | ((u64)p[6] << 48) | ((u64)p[7] << 56);
}

static inline void store64_le(u8 *p, u64 v) {
    p[0] = (u8)v;
    p[1] = (u8)(v >> 8);
    p[2] = (u8)(v >> 16);
    p[3] = (u8)(v >> 24);
    p[4] = (u8)(v >> 32);
    p[5] = (u8)(v >> 40);
    p[6] = (u8)(v >> 48);
    p[7] = (u8)(v >> 56);
}

static void fe_frombytes(fe51 h, const u8 s[32]) {
    u64 l0 = load64_le(s + 0);
    u64 l1 = load64_le(s + 8);
    u64 l2 = load64_le(s + 16);
    u64 l3 = load64_le(s + 24);
    h[0] = l0 & MASK51;
    h[1] = ((l0 >> 51) | (l1 << 13)) & MASK51;
    h[2] = ((l1 >> 38) | (l2 << 26)) & MASK51;
    h[3] = ((l2 >> 25) | (l3 << 39)) & MASK51;
    h[4] = (l3 >> 12) & MASK51;
}

static void fe_tobytes(u8 s[32], const fe51 h) {
    u64 t0 = h[0], t1 = h[1], t2 = h[2], t3 = h[3], t4 = h[4];
    u64 c;
    for (int i = 0; i < 2; i++) {
        c = t0 >> 51; t0 &= MASK51; t1 += c;
        c = t1 >> 51; t1 &= MASK51; t2 += c;
        c = t2 >> 51; t2 &= MASK51; t3 += c;
        c = t3 >> 51; t3 &= MASK51; t4 += c;
        c = t4 >> 51; t4 &= MASK51; t0 += c * 19;
    }
    // Canonical reduction mod 2^255 - 19: compute q = (t + 19) >> 255.
    u64 q = (t0 + 19) >> 51;
    q = (t1 + q) >> 51;
    q = (t2 + q) >> 51;
    q = (t3 + q) >> 51;
    q = (t4 + q) >> 51;

    t0 += 19 * q;
    c = t0 >> 51; t0 &= MASK51;
    t1 += c; c = t1 >> 51; t1 &= MASK51;
    t2 += c; c = t2 >> 51; t2 &= MASK51;
    t3 += c; c = t3 >> 51; t3 &= MASK51;
    t4 += c; t4 &= MASK51;

    store64_le(s + 0, t0 | (t1 << 51));
    store64_le(s + 8, (t1 >> 13) | (t2 << 38));
    store64_le(s + 16, (t2 >> 26) | (t3 << 25));
    store64_le(s + 24, (t3 >> 39) | (t4 << 12));
}

static inline void fe_add(fe51 h, const fe51 f, const fe51 g) {
    h[0] = f[0] + g[0];
    h[1] = f[1] + g[1];
    h[2] = f[2] + g[2];
    h[3] = f[3] + g[3];
    h[4] = f[4] + g[4];
}

// `f - g + 2*p` keeps every limb positive before multiply.
static inline void fe_sub(fe51 h, const fe51 f, const fe51 g) {
    h[0] = (f[0] + 0xfffffffffffdaULL) - g[0];
    h[1] = (f[1] + 0xffffffffffffeULL) - g[1];
    h[2] = (f[2] + 0xffffffffffffeULL) - g[2];
    h[3] = (f[3] + 0xffffffffffffeULL) - g[3];
    h[4] = (f[4] + 0xffffffffffffeULL) - g[4];
}

static void fe_mul(fe51 h, const fe51 f, const fe51 g) {
    u64 f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3], f4 = f[4];
    u64 g0 = g[0], g1 = g[1], g2 = g[2], g3 = g[3], g4 = g[4];
    u64 g1_19 = g1 * 19, g2_19 = g2 * 19, g3_19 = g3 * 19, g4_19 = g4 * 19;

    u128 t0 = mul64x64(f0, g0) + mul64x64(f1, g4_19) + mul64x64(f2, g3_19) +
              mul64x64(f3, g2_19) + mul64x64(f4, g1_19);
    u128 t1 = mul64x64(f0, g1) + mul64x64(f1, g0) + mul64x64(f2, g4_19) +
              mul64x64(f3, g3_19) + mul64x64(f4, g2_19);
    u128 t2 = mul64x64(f0, g2) + mul64x64(f1, g1) + mul64x64(f2, g0) +
              mul64x64(f3, g4_19) + mul64x64(f4, g3_19);
    u128 t3 = mul64x64(f0, g3) + mul64x64(f1, g2) + mul64x64(f2, g1) +
              mul64x64(f3, g0) + mul64x64(f4, g4_19);
    u128 t4 = mul64x64(f0, g4) + mul64x64(f1, g3) + mul64x64(f2, g2) +
              mul64x64(f3, g1) + mul64x64(f4, g0);

    u64 r0 = (u64)t0 & MASK51;
    t1 += t0 >> 51;
    u64 r1 = (u64)t1 & MASK51;
    t2 += t1 >> 51;
    u64 r2 = (u64)t2 & MASK51;
    t3 += t2 >> 51;
    u64 r3 = (u64)t3 & MASK51;
    t4 += t3 >> 51;
    u64 r4 = (u64)t4 & MASK51;
    u64 c = (u64)(t4 >> 51);
    r0 += c * 19;
    c = r0 >> 51;
    r0 &= MASK51;
    r1 += c;

    h[0] = r0;
    h[1] = r1;
    h[2] = r2;
    h[3] = r3;
    h[4] = r4;
}

static void fe_sq(fe51 h, const fe51 f) {
    u64 f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3], f4 = f[4];
    u64 f0_2 = f0 * 2, f1_2 = f1 * 2;
    u64 f1_38 = f1 * 38, f2_38 = f2 * 38, f3_19 = f3 * 19, f3_38 = f3 * 38, f4_19 = f4 * 19;

    u128 t0 = mul64x64(f0, f0) + mul64x64(f1_38, f4) + mul64x64(f2_38, f3);
    u128 t1 = mul64x64(f0_2, f1) + mul64x64(f2_38, f4) + mul64x64(f3, f3_19);
    u128 t2 = mul64x64(f0_2, f2) + mul64x64(f1, f1) + mul64x64(f3_38, f4);
    u128 t3 = mul64x64(f0_2, f3) + mul64x64(f1_2, f2) + mul64x64(f4, f4_19);
    u128 t4 = mul64x64(f0_2, f4) + mul64x64(f1_2, f3) + mul64x64(f2, f2);

    u64 r0 = (u64)t0 & MASK51;
    t1 += t0 >> 51;
    u64 r1 = (u64)t1 & MASK51;
    t2 += t1 >> 51;
    u64 r2 = (u64)t2 & MASK51;
    t3 += t2 >> 51;
    u64 r3 = (u64)t3 & MASK51;
    t4 += t3 >> 51;
    u64 r4 = (u64)t4 & MASK51;
    u64 c = (u64)(t4 >> 51);
    r0 += c * 19;
    c = r0 >> 51;
    r0 &= MASK51;
    r1 += c;

    h[0] = r0;
    h[1] = r1;
    h[2] = r2;
    h[3] = r3;
    h[4] = r4;
}

static void fe_mul121666(fe51 h, const fe51 f) {
    u128 t0 = mul64x64(f[0], 121666);
    u128 t1 = mul64x64(f[1], 121666);
    u128 t2 = mul64x64(f[2], 121666);
    u128 t3 = mul64x64(f[3], 121666);
    u128 t4 = mul64x64(f[4], 121666);

    u64 r0 = (u64)t0 & MASK51;
    t1 += t0 >> 51;
    u64 r1 = (u64)t1 & MASK51;
    t2 += t1 >> 51;
    u64 r2 = (u64)t2 & MASK51;
    t3 += t2 >> 51;
    u64 r3 = (u64)t3 & MASK51;
    t4 += t3 >> 51;
    u64 r4 = (u64)t4 & MASK51;
    u64 c = (u64)(t4 >> 51);
    r0 += c * 19;
    c = r0 >> 51;
    r0 &= MASK51;
    r1 += c;

    h[0] = r0;
    h[1] = r1;
    h[2] = r2;
    h[3] = r3;
    h[4] = r4;
}

static inline void fe_cswap(fe51 f, fe51 g, u64 b) {
    u64 mask = 0ULL - b;
    for (int i = 0; i < 5; i++) {
        u64 x = (f[i] ^ g[i]) & mask;
        f[i] ^= x;
        g[i] ^= x;
    }
}

static void fe_invert(fe51 out, const fe51 z) {
    fe51 t0, t1, t2, t3;
    int i;
    fe_sq(t0, z);
    fe_sq(t1, t0);
    fe_sq(t1, t1);
    fe_mul(t1, z, t1);
    fe_mul(t0, t0, t1);
    fe_sq(t2, t0);
    fe_mul(t1, t1, t2);
    fe_sq(t2, t1);
    for (i = 1; i < 5; i++) fe_sq(t2, t2);
    fe_mul(t1, t2, t1);
    fe_sq(t2, t1);
    for (i = 1; i < 10; i++) fe_sq(t2, t2);
    fe_mul(t2, t2, t1);
    fe_sq(t3, t2);
    for (i = 1; i < 20; i++) fe_sq(t3, t3);
    fe_mul(t2, t3, t2);
    fe_sq(t2, t2);
    for (i = 1; i < 10; i++) fe_sq(t2, t2);
    fe_mul(t1, t2, t1);
    fe_sq(t2, t1);
    for (i = 1; i < 50; i++) fe_sq(t2, t2);
    fe_mul(t2, t2, t1);
    fe_sq(t3, t2);
    for (i = 1; i < 100; i++) fe_sq(t3, t3);
    fe_mul(t2, t3, t2);
    fe_sq(t2, t2);
    for (i = 1; i < 50; i++) fe_sq(t2, t2);
    fe_mul(t1, t2, t1);
    fe_sq(t1, t1);
    for (i = 1; i < 5; i++) fe_sq(t1, t1);
    fe_mul(out, t1, t0);
}

static void x25519(u8 out[32], const u8 scalar[32], const u8 point[32]) {
    u8 e[32];
    for (int i = 0; i < 32; i++) e[i] = scalar[i];
    e[0] &= 248;
    e[31] &= 127;
    e[31] |= 64;

    fe51 x1, x2 = {1, 0, 0, 0, 0}, z2 = {0, 0, 0, 0, 0}, x3, z3 = {1, 0, 0, 0, 0};
    fe_frombytes(x1, point);
    for (int i = 0; i < 5; i++) x3[i] = x1[i];

    fe51 tmp0, tmp1;
    u64 swap = 0;
    for (int pos = 254; pos >= 0; pos--) {
        u64 b = (u64)((e[pos >> 3] >> (pos & 7)) & 1);
        swap ^= b;
        fe_cswap(x2, x3, swap);
        fe_cswap(z2, z3, swap);
        swap = b;

        fe_sub(tmp0, x3, z3);
        fe_sub(tmp1, x2, z2);
        fe_add(x2, x2, z2);
        fe_add(z2, x3, z3);
        fe_mul(z3, tmp0, x2);
        fe_mul(z2, z2, tmp1);
        fe_sq(tmp0, tmp1);
        fe_sq(tmp1, x2);
        fe_add(x3, z3, z2);
        fe_sub(z2, z3, z2);
        fe_mul(x2, tmp1, tmp0);
        fe_sub(tmp1, tmp1, tmp0);
        fe_sq(z2, z2);
        fe_mul121666(z3, tmp1);
        fe_sq(x3, x3);
        fe_add(tmp0, tmp0, z3);
        fe_mul(z3, x1, z2);
        fe_mul(z2, tmp1, tmp0);
    }
    fe_cswap(x2, x3, swap);
    fe_cswap(z2, z3, swap);

    fe_invert(z2, z2);
    fe_mul(x2, x2, z2);
    fe_tobytes(out, x2);
}

long run(long n) {
    // RFC 7748 §5.2 test vector basepoint (u = 9) and initial scalar.
    u8 k[32] = {9, 0};
    u8 u[32] = {9, 0};
    u8 out[32] = {0};
    for (long i = 0; i < n; i++) {
        x25519(out, k, u);
        for (int j = 0; j < 32; j++) {
            u[j] = k[j];
            k[j] = out[j];
        }
    }
    u64 acc = load64_le(k) ^ load64_le(k + 8) ^ load64_le(k + 16) ^ load64_le(k + 24);
    return (long)acc;
}
