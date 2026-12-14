//! Consolidated integration test binary for `temen-dap` (#2595, #3378).
//!
//! Compiling integration tests into one binary avoids linking the crate graph
//! dozens of times per test/clippy run while keeping every `tests/<name>.rs` file
//! in place as its own submodule.

#[allow(dead_code)]
#[path = "../../temen/tests/support/chibicc.rs"]
pub mod chibicc_mod;
pub mod support;

mod binary_disasm_and_attach;
mod dap;
mod dap_bytecode;
mod dap_cap_park;
mod dap_checkpoints;
mod dap_undo_step_back;
mod exit_code;
mod file_io;
mod globals;
mod just_my_code;
mod live_attach_workflow;
mod locals_order;
mod mem_model;
mod memory_map;
mod null_guard_attach;
mod provide_cap;
mod read_seek;
mod sched_policy;
mod sched_trace;
mod simd_lanes;
mod state_writes;
mod threaded_powerbox;
mod trap_report;
mod type_info;
