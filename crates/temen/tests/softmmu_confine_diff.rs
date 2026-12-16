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
