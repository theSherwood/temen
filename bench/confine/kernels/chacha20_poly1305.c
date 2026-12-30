// Real RFC 8439 ChaCha20-Poly1305 AEAD kernel (libsodium `crypto_aead_chacha20poly1305_ietf`
// algorithm) — freestanding C for `clang -O2` (native, `temen-llvm` LP64, `wasm32`, `wasm64`).
//
// Each iteration encrypts a 1024-byte message with ChaCha20 (20 rounds, counter=1..) and
// authenticates it with Poly1305 (2x64-bit / `unsigned __int128` radix-2^64 multiply-accumulate
// mod 2^130 - 5), folding the 16-byte tag back into the nonce for the next iteration.

typedef __UINT8_TYPE__ u8;
typedef __UINT32_TYPE__ u32;
typedef __UINT64_TYPE__ u64;
typedef unsigned __int128 u128;

static inline u32 load32_le(const u8 *p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

static inline void store32_le(u8 *p, u32 v) {
    p[0] = (u8)v;
    p[1] = (u8)(v >> 8);
    p[2] = (u8)(v >> 16);
    p[3] = (u8)(v >> 24);
}

static inline u64 load64_le(const u8 *p) {
    return (u64)load32_le(p) | ((u64)load32_le(p + 4) << 32);
}

static inline void store64_le(u8 *p, u64 v) {
    store32_le(p, (u32)v);
    store32_le(p + 4, (u32)(v >> 32));
}

static inline u32 rotl32(u32 x, int k) { return (x << k) | (x >> (32 - k)); }

#define QR(a, b, c, d)                                                                             \
    do {                                                                                           \
        a += b;                                                                                    \
        d = rotl32(d ^ a, 16);                                                                     \
        c += d;                                                                                    \
        b = rotl32(b ^ c, 12);                                                                     \
        a += b;                                                                                    \
        d = rotl32(d ^ a, 8);                                                                      \
        c += d;                                                                                    \
        b = rotl32(b ^ c, 7);                                                                      \
    } while (0)

static void chacha20_block(u8 out[64], const u32 key[8], u32 counter, const u32 nonce[3]) {
    u32 x0 = 0x61707865u, x1 = 0x3320646eu, x2 = 0x79622d32u, x3 = 0x6b206574u;
    u32 x4 = key[0], x5 = key[1], x6 = key[2], x7 = key[3];
    u32 x8 = key[4], x9 = key[5], x10 = key[6], x11 = key[7];
    u32 x12 = counter, x13 = nonce[0], x14 = nonce[1], x15 = nonce[2];

    u32 j0 = x0, j1 = x1, j2 = x2, j3 = x3;
    u32 j4 = x4, j5 = x5, j6 = x6, j7 = x7;
    u32 j8 = x8, j9 = x9, j10 = x10, j11 = x11;
    u32 j12 = x12, j13 = x13, j14 = x14, j15 = x15;

    for (int i = 0; i < 10; i++) {
        QR(x0, x4, x8, x12);
        QR(x1, x5, x9, x13);
        QR(x2, x6, x10, x14);
        QR(x3, x7, x11, x15);
        QR(x0, x5, x10, x15);
        QR(x1, x6, x11, x12);
        QR(x2, x7, x8, x13);
        QR(x3, x4, x9, x14);
    }

    store32_le(out + 0, x0 + j0);
    store32_le(out + 4, x1 + j1);
    store32_le(out + 8, x2 + j2);
    store32_le(out + 12, x3 + j3);
    store32_le(out + 16, x4 + j4);
    store32_le(out + 20, x5 + j5);
    store32_le(out + 24, x6 + j6);
    store32_le(out + 28, x7 + j7);
    store32_le(out + 32, x8 + j8);
    store32_le(out + 36, x9 + j9);
    store32_le(out + 40, x10 + j10);
    store32_le(out + 44, x11 + j11);
    store32_le(out + 48, x12 + j12);
    store32_le(out + 52, x13 + j13);
    store32_le(out + 56, x14 + j14);
    store32_le(out + 60, x15 + j15);
}

static void chacha20_xor(u8 *out, const u8 *in, unsigned len, const u32 key[8], u32 counter,
                         const u32 nonce[3]) {
    u8 block[64];
    unsigned off = 0;
    while (off < len) {
        chacha20_block(block, key, counter++, nonce);
        unsigned take = len - off;
        if (take > 64) take = 64;
        for (unsigned i = 0; i < take; i++) {
            out[off + i] = in[off + i] ^ block[i];
        }
        off += take;
    }
}

// Exact 64x64->128 widening multiply: native `(u128)a * b` on LP64 / wide-arithmetic wasm;
// inline 32x32->64 schoolbook on freestanding wasm without compiler-rt `__multi3`.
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

// Poly1305 (Donna 64-bit / `u128` radix-2^44 limbs, identical to libsodium's poly1305_donna64).
static void poly1305_mac(u8 tag[16], const u8 *msg, unsigned len, const u8 otk[32]) {
    u64 t0 = load64_le(otk + 0);
    u64 t1 = load64_le(otk + 8);
    u64 r0 = t0 & 0xffc0fffffffULL;
    u64 r1 = ((t0 >> 44) | (t1 << 20)) & 0xfffffc0ffffULL;
    u64 r2 = (t1 >> 24) & 0x00ffffffc0fULL;
    u64 s1 = r1 * 20;
    u64 s2 = r2 * 20;

    u64 h0 = 0, h1 = 0, h2 = 0;
    const u64 hibit = (u64)1 << 40;

    unsigned off = 0;
    while (off + 16 <= len) {
        u64 m0 = load64_le(msg + off);
        u64 m1 = load64_le(msg + off + 8);
        h0 += m0 & 0xfffffffffffULL;
        h1 += ((m0 >> 44) | (m1 << 20)) & 0xfffffffffffULL;
        h2 += (m1 >> 24) | hibit;

        u128 d0 = mul64x64(h0, r0) + mul64x64(h1, s2) + mul64x64(h2, s1);
        u128 d1 = mul64x64(h0, r1) + mul64x64(h1, r0) + mul64x64(h2, s2);
        u128 d2 = mul64x64(h0, r2) + mul64x64(h1, r1) + mul64x64(h2, r0);

        u64 c = (u64)(d0 >> 44);
        h0 = (u64)d0 & 0xfffffffffffULL;
        d1 += c;
        c = (u64)(d1 >> 44);
        h1 = (u64)d1 & 0xfffffffffffULL;
        d2 += c;
        c = (u64)(d2 >> 42);
        h2 = (u64)d2 & 0x3ffffffffffULL;
        h0 += c * 5;
        c = h0 >> 44;
        h0 &= 0xfffffffffffULL;
        h1 += c;
        off += 16;
    }

    // Final length block: (aad_len=0, ct_len=len) as two little-endian u64s.
    {
        u64 m0 = 0;
        u64 m1 = (u64)len;
        h0 += m0 & 0xfffffffffffULL;
        h1 += ((m0 >> 44) | (m1 << 20)) & 0xfffffffffffULL;
        h2 += (m1 >> 24) | hibit;

        u128 d0 = mul64x64(h0, r0) + mul64x64(h1, s2) + mul64x64(h2, s1);
        u128 d1 = mul64x64(h0, r1) + mul64x64(h1, r0) + mul64x64(h2, s2);
        u128 d2 = mul64x64(h0, r2) + mul64x64(h1, r1) + mul64x64(h2, r0);

        u64 c = (u64)(d0 >> 44);
        h0 = (u64)d0 & 0xfffffffffffULL;
        d1 += c;
        c = (u64)(d1 >> 44);
        h1 = (u64)d1 & 0xfffffffffffULL;
        d2 += c;
        c = (u64)(d2 >> 42);
        h2 = (u64)d2 & 0x3ffffffffffULL;
        h0 += c * 5;
        c = h0 >> 44;
        h0 &= 0xfffffffffffULL;
        h1 += c;
    }

    // Full carry + conditional subtract p = 2^130 - 5.
    u64 c = h1 >> 44;
    h1 &= 0xfffffffffffULL;
    h2 += c;
    c = h2 >> 42;
    h2 &= 0x3ffffffffffULL;
    h0 += c * 5;
    c = h0 >> 44;
    h0 &= 0xfffffffffffULL;
    h1 += c;
    c = h1 >> 44;
    h1 &= 0xfffffffffffULL;
    h2 += c;
    c = h2 >> 42;
    h2 &= 0x3ffffffffffULL;
    h0 += c * 5;
    c = h0 >> 44;
    h0 &= 0xfffffffffffULL;
    h1 += c;

    u64 g0 = h0 + 5;
    c = g0 >> 44;
    g0 &= 0xfffffffffffULL;
    u64 g1 = h1 + c;
    c = g1 >> 44;
    g1 &= 0xfffffffffffULL;
    u64 g2 = h2 + c - ((u64)1 << 42);

    u64 mask = (g2 >> 63) - 1;
    g0 &= mask;
    g1 &= mask;
    g2 &= mask;
    mask = ~mask;
    h0 = (h0 & mask) | g0;
    h1 = (h1 & mask) | g1;
    h2 = (h2 & mask) | g2;

    u64 f0 = h0 | (h1 << 44);
    u64 f1 = (h1 >> 20) | (h2 << 24);
    u128 sum = ((u128)f0 | ((u128)f1 << 64)) +
               ((u128)load64_le(otk + 16) | ((u128)load64_le(otk + 24) << 64));
    store64_le(tag + 0, (u64)sum);
    store64_le(tag + 8, (u64)(sum >> 64));
}

#define MSG_LEN 1024
static u8 pt[MSG_LEN];
static u8 ct[MSG_LEN];

long run(long n) {
    u32 key[8] = {0x03020100u, 0x07060504u, 0x0b0a0908u, 0x0f0e0d0cu,
                  0x13121110u, 0x17161514u, 0x1b1a1918u, 0x1f1e1d1cu};
    u32 nonce[3] = {0x09000000u, 0x4a000000u, 0x00000000u};
    for (unsigned i = 0; i < MSG_LEN; i++) pt[i] = (u8)(i * 13 + 7);

    u8 poly_block[64];
    u8 tag[16] = {0};
    u64 acc = 0;

    for (long iter = 0; iter < n; iter++) {
        chacha20_block(poly_block, key, 0, nonce);
        chacha20_xor(ct, pt, MSG_LEN, key, 1, nonce);
        poly1305_mac(tag, ct, MSG_LEN, poly_block);
        u64 t0 = load64_le(tag);
        u64 t1 = load64_le(tag + 8);
        acc ^= t0 ^ t1;
        nonce[0] ^= (u32)t0;
        nonce[1] ^= (u32)(t0 >> 32);
        nonce[2] ^= (u32)t1;
    }
    return (long)acc;
}
