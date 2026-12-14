//! Consolidated integration test binary for `temen-run` (#2595, #3378).
//!
//! Compiling integration tests into one binary avoids linking the crate graph
//! dozens of times per test/clippy run while keeping every `tests/<name>.rs` file
//! in place as its own submodule.

#[path = "support/detached.rs"]
pub mod detached;
pub use detached::rec;

mod address_space;
mod budget_close;
mod caller_request_parity;
mod cap_park;
mod child_entry_fs;
mod child_entry_multicap_jit;
mod child_exec_jit;
mod child_fiber_stacks;
mod compile_once_fuel;
mod compiled_cache;
mod coop_session;
mod default_reservation;
mod descriptor_pool;
mod detached_child_jit;
mod detached_self_spawn;
mod doom_diff;
mod exec_cap;
mod forth;
mod forth_cli;
mod forth_durable;
mod forth_sandbox;
mod forth_session;
mod forth_tierup_spike;
mod futex_deadlock_jit;
mod futex_notify_count_jit;
mod grant_running_child;
mod held_domain_pool;
mod host_buffers;
mod imports_impl;
mod imports_phase1;
mod imports_phase2;
mod jit_child_code;
mod jit_child_fibers;
mod jit_child_threads;
mod jit_fork;
mod jit_pool_idle;
mod jit_shared_code;
mod jit_shared_locked_code;
mod jit_vcpu_idle;
mod leng_selfhost_asset;
mod link_cli;
mod maps_pool_runs;
mod module_from_bytes;
mod multibinary;
mod powerbox_program;
mod region_close;
mod region_post;
mod reserved_pool_runs;
mod run;
mod runtime_cutover;
mod shared_region_atomic;
mod specialize_cli;
mod svc_parity;
mod temen_strip;
mod vcpu_lanes_jit;
