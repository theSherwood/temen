//! Consolidated integration test binary for `temen-runtime` (#2595, #3378).
//!
//! Compiling integration tests into one binary avoids linking the crate graph
//! dozens of times per test/clippy run while keeping every `tests/<name>.rs` file
//! in place as its own submodule.

#[path = "support/rec.rs"]
pub mod rec;
#[allow(dead_code)]
#[path = "support/thaw_fuzz.rs"]
pub mod thaw_fuzz;

mod attestation;
mod cap_dispatch_perf;
mod debug_dap_parity;
mod delta_checkpoints;
mod direct_handoff;
mod durable_offers;
mod instantiator_freeze_thaw;
mod libtemen_alloc;
mod libtemen_gc;
mod pic_libraries;
mod runtime_caps;
mod runtime_debug;
mod runtime_diff;
mod runtime_durable;
mod runtime_embedder;
mod runtime_jit;
mod runtime_tierup;
mod thaw_trust_boundary;
mod time_travel_phase2;
mod time_travel_phase3;
