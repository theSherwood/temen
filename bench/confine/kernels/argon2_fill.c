// Real RFC 9106 Argon2 `fill_block` compression kernel (libsodium `crypto_pwhash_argon2id`
// `fill_block` with BlaMka `G` + 8-way row/column Blake2b permutation over 1024-byte blocks) —
// freestanding C for `clang -O2` (native, `temen-llvm` LP64, `wasm32`, `wasm64`).
//
// Each iteration executes one full Argon2 `fill_block` (XOR of two 1024-byte blocks, 8 row rounds
// + 8 column rounds of 16-lane `BLAKE2_ROUND_NOMSG`, XOR back into destination block) across a
// small ring of 16 blocks.

typedef __UINT32_TYPE__ u32;
typedef __UINT64_TYPE__ u64;

static inline u64 rotr64(u64 x, int k) { return (x >> k) | (x << (64 - k)); }

static inline u64 fblamka(u64 x, u64 y) {
    u64 xy = (u64)(u32)x * (u64)(u32)y;
    return x + y + 2ULL * xy;
}

#define G(a, b, c, d)                                                                              \
    do {                                                                                           \
        a = fblamka(a, b);                                                                         \
        d = rotr64(d ^ a, 32);                                                                     \
        c = fblamka(c, d);                                                                         \
        b = rotr64(b ^ c, 24);                                                                     \
        a = fblamka(a, b);                                                                         \
        d = rotr64(d ^ a, 16);                                                                     \
        c = fblamka(c, d);                                                                         \
        b = rotr64(b ^ c, 63);                                                                     \
    } while (0)

#define BLAKE2_ROUND(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)         \
    do {                                                                                           \
        G(v0, v4, v8, v12);                                                                        \
        G(v1, v5, v9, v13);                                                                        \
        G(v2, v6, v10, v14);                                                                       \
        G(v3, v7, v11, v15);                                                                       \
        G(v0, v5, v10, v15);                                                                       \
        G(v1, v6, v11, v12);                                                                       \
        G(v2, v7, v8, v13);                                                                        \
        G(v3, v4, v9, v14);                                                                        \
    } while (0)

static void fill_block(u64 next[128], const u64 prev[128], const u64 ref[128]) {
    u64 block_r[128];
    u64 block_tmp[128];
    for (int i = 0; i < 128; i++) {
        u64 x = prev[i] ^ ref[i];
        block_r[i] = x;
        block_tmp[i] = x;
    }

    // Row-wise permutation (8 groups of 16 u64s).
    for (int i = 0; i < 8; i++) {
        u64 *v = block_r + 16 * i;
        BLAKE2_ROUND(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11],
                     v[12], v[13], v[14], v[15]);
    }

    // Column-wise permutation (8 groups of 2x8 u64s).
    for (int i = 0; i < 8; i++) {
        int c = 2 * i;
        BLAKE2_ROUND(block_r[c], block_r[c + 1], block_r[c + 16], block_r[c + 17], block_r[c + 32],
                     block_r[c + 33], block_r[c + 48], block_r[c + 49], block_r[c + 64],
                     block_r[c + 65], block_r[c + 80], block_r[c + 81], block_r[c + 96],
                     block_r[c + 97], block_r[c + 112], block_r[c + 113]);
    }

    for (int i = 0; i < 128; i++) {
        next[i] = block_tmp[i] ^ block_r[i];
    }
}

#define NBLOCKS 16
static u64 ring[NBLOCKS][128];

long run(long n) {
    for (int b = 0; b < NBLOCKS; b++) {
        for (int i = 0; i < 128; i++) {
            ring[b][i] = ((u64)(b * 128 + i + 1)) * 0x9e3779b97f4a7c15ULL;
        }
    }
    for (long iter = 0; iter < n; iter++) {
        unsigned dst = (unsigned)iter & (NBLOCKS - 1);
        unsigned prev = (dst + NBLOCKS - 1) & (NBLOCKS - 1);
        unsigned ref = (unsigned)(ring[prev][0]) & (NBLOCKS - 1);
        fill_block(ring[dst], ring[prev], ring[ref]);
    }
    u64 acc = 0;
    for (int i = 0; i < 128; i++) acc ^= ring[(unsigned)(n > 0 ? n - 1 : 0) & (NBLOCKS - 1)][i];
    return (long)acc;
}
