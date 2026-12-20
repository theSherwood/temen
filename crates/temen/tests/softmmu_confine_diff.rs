//! Seeded SoftMMU confinement fuzz smoke test (`#3446`, `INVARIANTS.md` #2).
//!
//! Exercises the same [`crate::softmmu_confine::fuzz_one_softmmu_confine`] kernel as
//! `fuzz/fuzz_targets/softmmu_confine.rs` over deterministic pseudo-random seeds covering every
//! memory op (scalar 1/2/4/8, v128, bulk fill/copy/move, atomic 32/64), every page size
//! (4/16/64 KiB), and scrambled/aliased/RO/`PROT_NONE` PTE layouts with canary guard frames.

#[test]
fn softmmu_confine_seeded_fuzz_smoke() {
    let mut state = 0x50f7_3301_cafe_babe_u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut buf = [0u8; 64];
    for _ in 0..250 {
        for chunk in buf.chunks_exact_mut(8) {
            chunk.copy_from_slice(&next_u64().to_le_bytes());
        }
        crate::softmmu_confine::fuzz_one_softmmu_confine(&buf);
    }
}

#[test]
fn softmmu_confine_pagestate_aliased_memmove_regression() {
    // Reproducer from temen#3480 (pagestate crash-b5a75671abd72bf7a6ecf1eb71cb0a1aad05e7a1):
    // distinct VPNs aliasing the same physical frame during MemMove.
    let rest: &[u8] = &[
        0x00, 0x48, 0x75, 0x62, 0x27, 0x0d, 0x62, 0x27, 0x76, 0x02, 0x00, 0x3e, 0x35, 0x0d, 0x00,
        0x69, 0x00, 0x84, 0xdb, 0x84, 0x36, 0x0d, 0xc4, 0x34,
    ];
    crate::softmmu_confine::fuzz_one_softmmu_confine(rest);
}
