//! Consolidated integration test binary for `temen-wasm-jit` (#2595, #3378).
//!
//! Compiling integration tests into one binary avoids linking the crate graph
//! dozens of times per test/clippy run while keeping every `tests/<name>.rs` file
//! in place as its own submodule.

mod support;

mod analysis;
mod b2_install;
mod compile_jit;
mod cross_tier;
mod differential;
mod emit_budget;
mod entry_data;
mod freeze_and_dirty;
mod live_mapped;
mod mixed;
mod name_section;
mod nested_grant_jit;
mod null_guard;
mod outline_callimport;
mod outline_capcalls;
mod outline_capself;
mod oversized_exclusion;
mod page_check;
mod page_ops;
mod simd;
mod size_valve;
mod softmmu;
mod split;
mod split_b2;
mod split_fn;
mod subset_emit;
mod tierup;
mod tierup_grow_window;
mod tierup_live_window;
mod vcpu_tls;
mod win_relocation;
