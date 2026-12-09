//! libFuzzer target: untrusted `FORMAT_VERSION = 56` thaw trust boundary (`#3034` Slice 3).
//!
//! Exercises raw arbitrary bytes (fail-closed decode + canonical re-encode identity) as well as
//! coverage-guided mutations of real frozen artifacts carrying fibers, pipes, regions, budgets,
//! parked `ServeHandler`s, and §22 guest-JIT tables across `Engine::Bytecode` and
//! `Engine::Cranelift`.
//!
//! Run: `cargo +nightly fuzz run thaw_artifact`
#![no_main]

use libfuzzer_sys::fuzz_target;

#[path = "../../crates/temen-runtime/tests/support/thaw_fuzz.rs"]
mod thaw_fuzz;

fuzz_target!(|data: &[u8]| {
    thaw_fuzz::fuzz_thaw_one(
        data,
        Some(|m| temen_runtime::compile_cranelift(m).expect("compile clif seed")),
    );
});
