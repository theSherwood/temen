//! libFuzzer target for SoftMMU confinement (`#3446`, `INVARIANTS.md` #2 — fuzzed confinement hinge).
//!
//! Drives [`softmmu_confine::fuzz_one_softmmu_confine`] over arbitrary scrambled / aliased / RO /
//! `PROT_NONE` 1-level `u32` PTE tables across 4 KiB, 16 KiB, and 64 KiB page sizes with canary
//! sentinel frames flanking every physical frame and the PTE table itself.
//!
//! Run: `cargo +nightly fuzz run softmmu_confine`
#![no_main]

use libfuzzer_sys::fuzz_target;

#[path = "../../crates/temen/tests/support/softmmu_confine.rs"]
mod softmmu_confine;

fuzz_target!(|data: &[u8]| {
    softmmu_confine::fuzz_one_softmmu_confine(data);
});
