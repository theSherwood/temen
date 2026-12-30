// Real RFC 7693 BLAKE2b-512 compression & hashing kernel (libsodium `crypto_generichash_blake2b`
// algorithm) — freestanding C for `clang -O2` (native, `temen-llvm` LP64, `wasm32`, `wasm64`).
//
// Each iteration hashes a 1024-byte message (8 compression blocks × 12 rounds of 8 64-bit ARX `G`
// steps) and XORs the 64-byte digest back into the message prefix.

typedef __UINT8_TYPE__ u8;
typedef __UINT64_TYPE__ u64;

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

static inline u64 rotr64(u64 x, int k) { return (x >> k) | (x << (64 - k)); }

static const u64 IV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};

static const u8 SIGMA[12][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
    {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
    {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
    {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
};

#define G(a, b, c, d, x, y)                                                                        \
    do {                                                                                           \
        a = a + b + x;                                                                             \
        d = rotr64(d ^ a, 32);                                                                     \
        c = c + d;                                                                                 \
        b = rotr64(b ^ c, 24);                                                                     \
        a = a + b + y;                                                                             \
        d = rotr64(d ^ a, 16);                                                                     \
        c = c + d;                                                                                 \
        b = rotr64(b ^ c, 63);                                                                     \
    } while (0)

static void blake2b_compress(u64 h[8], const u8 block[128], u64 t, int last) {
    u64 m[16];
    for (int i = 0; i < 16; i++) m[i] = load64_le(block + i * 8);

    u64 v[16];
    for (int i = 0; i < 8; i++) v[i] = h[i];
    for (int i = 0; i < 8; i++) v[i + 8] = IV[i];
    v[12] ^= t;
    if (last) v[14] = ~v[14];

    for (int r = 0; r < 12; r++) {
        const u8 *s = SIGMA[r];
        G(v[0], v[4], v[8], v[12], m[s[0]], m[s[1]]);
        G(v[1], v[5], v[9], v[13], m[s[2]], m[s[3]]);
        G(v[2], v[6], v[10], v[14], m[s[4]], m[s[5]]);
        G(v[3], v[7], v[11], v[15], m[s[6]], m[s[7]]);
        G(v[0], v[5], v[10], v[15], m[s[8]], m[s[9]]);
        G(v[1], v[6], v[11], v[12], m[s[10]], m[s[11]]);
        G(v[2], v[7], v[8], v[13], m[s[12]], m[s[13]]);
        G(v[3], v[4], v[9], v[14], m[s[14]], m[s[15]]);
    }

    for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
}

static void blake2b_512(u8 out[64], const u8 *msg, unsigned len) {
    u64 h[8];
    for (int i = 0; i < 8; i++) h[i] = IV[i];
    h[0] ^= 0x01010040ULL; // fanout=1, depth=1, digest_len=64

    unsigned off = 0;
    while (off + 128 < len) {
        blake2b_compress(h, msg + off, (u64)(off + 128), 0);
        off += 128;
    }
    u8 tail[128] = {0};
    unsigned rem = len - off;
    for (unsigned i = 0; i < rem; i++) tail[i] = msg[off + i];
    blake2b_compress(h, tail, (u64)len, 1);

    for (int i = 0; i < 8; i++) store64_le(out + i * 8, h[i]);
}

#define MSG_LEN 1024
static u8 buf[MSG_LEN];

long run(long n) {
    for (unsigned i = 0; i < MSG_LEN; i++) buf[i] = (u8)(i * 29 + 11);
    u8 digest[64] = {0};
    u64 acc = 0;
    for (long iter = 0; iter < n; iter++) {
        blake2b_512(digest, buf, MSG_LEN);
        for (int i = 0; i < 64; i++) buf[i] ^= digest[i];
        acc ^= load64_le(digest) ^ load64_le(digest + 56);
    }
    return (long)acc;
}
