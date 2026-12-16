#![allow(clippy::duplicate_mod)]
//! Consolidated integration test binary for `temen` (#2595, #3378).
//!
//! Compiling integration tests into one binary avoids linking the crate graph
//! dozens of times per test/clippy run while keeping every `tests/<name>.rs` file
//! in place as its own submodule.

#[allow(dead_code)]
pub mod support {
    #[path = "kernel_unit.rs"]
    pub mod kernel_unit;
}

#[path = "support/cap_abi.rs"]
pub mod cap_abi;
#[allow(dead_code)]
#[path = "support/chibicc.rs"]
pub mod chibicc_mod;
#[path = "support/detached_probe.rs"]
pub mod detached_probe;
#[path = "support/durgen.rs"]
pub mod durgen;
#[path = "support/durjit.rs"]
pub mod durjit;
#[path = "support/fork_fuzz.rs"]
pub mod fork_fuzz;
#[path = "support/irgen.rs"]
pub mod irgen;
#[path = "support/kernel_lane.rs"]
pub mod kernel_lane;
#[path = "support/live_mapped.rs"]
pub mod live_mapped;
#[allow(dead_code)]
#[path = "support/opcode_pin.rs"]
pub mod opcode_pin;
#[path = "support/paged.rs"]
pub mod paged;
#[path = "support/pipeline.rs"]
pub mod pipeline;
#[path = "../../temen-runtime/tests/support/rec.rs"]
pub mod rec;
#[allow(dead_code)]
#[path = "support/repo_root.rs"]
pub mod repo_root_mod;
#[path = "support/softmmu_confine.rs"]
pub mod softmmu_confine;
#[path = "support/specfuzz.rs"]
pub mod specfuzz;
#[path = "support/wasmdiff.rs"]
pub mod wasmdiff;

mod address_space;
mod attest;
mod budget;
mod bulk_mem;
mod c_fork;
mod c_posix;
mod c_shell_exec;
#[path = "cap_abi.rs"]
mod cap_abi_test;
mod cap_self;
mod carve_spawn_refused;
mod child_image;
mod child_jit_grant;
mod child_start_synth;
mod concurrent_escape;
mod concurrent_escape_fuzz;
mod concurrent_fuzz;
mod coroutine_offer_bench;
mod data_funcref_slots;
mod detached_futex_isolation;
mod detached_readonly;
mod domain_end_running_vcpus;
mod domain_teardown;
mod dominance_form;
mod durable_closed_handle;
mod durable_fuzz;
mod durable_grown_snapshot_resume;
mod durable_jit;
mod durable_pipes;
mod durable_posix;
mod durable_small_window;
mod dynlink;
mod dynlink_cap;
mod dynlink_repl;
mod dynlink_resolve;
mod dynlink_runtime;
mod escape_oracle;
mod fiber_blocking_resume;
mod fiber_budget;
mod fiber_fuzz;
mod fiber_host_parks;
mod fiber_join_child;
mod fiber_overlap_bench;
mod fiber_timed_wait;
mod fiber_wait_leaves;
mod fiber_wait_order;
#[path = "fork_fuzz.rs"]
mod fork_fuzz_test;
mod fork_import;
mod fork_jit;
mod fork_manager;
mod fuel_remaining;
mod futex_cross_domain;
mod futex_deadlock_all_backends;
mod futex_region_canonical;
mod fuzz_smoke;
mod gc_quiesce;
mod gc_unreachable;
mod grant_records;
mod guard_base_data;
mod host_window_faults;
mod imports_gate;
mod instantiate_granted;
mod instantiate_record;
mod instantiator_authority;
mod jit_child_offer;
mod jit_code_memory;
mod jit_compaction;
mod jit_concurrent_stages;
mod jit_diff;
mod jit_fibers;
mod jit_futex_region_canonical;
mod jit_fuzz;
mod jit_grow_window;
mod jit_host_parks;
mod jit_incremental;
mod jit_instantiator;
mod jit_killpath;
mod jit_killpath_threads;
mod jit_multi_return;
mod jit_per_fiber_trap;
mod jit_reentry;
mod jit_separate_module;
mod jit_srcloc;
mod jit_threads;
mod jit_trap_backtrace;
mod jit_wasm_codegen;
mod lifecycle;
mod link_debug_info;
mod link_manifest;
mod link_tls;
mod live_import;
mod live_mapped_diff;
mod live_offer_reply;
mod mem_hooks_diff;
mod multivcpu_trap_origin;
mod nested_spawn_authority;
mod null_guard_native;
mod paged_walk;
mod pagestate_diff;
mod paging_bench;
mod parity_corpus;
mod pipe;
mod pipe_cross_domain;
#[path = "pipeline.rs"]
mod pipeline_test;
mod playground_atomics;
mod powerbox_imports;
mod powerbox_instantiate;
mod powerbox_reactor;
mod powerbox_run;
mod prune_block_params;
mod prune_imports;
mod ref_type;
mod root_grant;
mod self_parallelism;
mod self_spawn_refused;
mod serving_bench;
mod setjmp_repro;
mod shared_region;
mod simd;
mod simd_intrinsics;
mod softmmu_confine_diff;
mod spawn_refusals;
mod spec_encode;
mod spec_fuzz_smoke;
mod spec_mem;
mod spec_simd;
mod spec_structural;
mod spec_vectors;
mod spec_verify;
mod spent_handles;
mod stage1_applet_dispatch;
mod stage1_argv_main;
mod stage1_posix_spawn;
mod unit_instantiator;
mod unit_own_funcrefs;
mod validator_mutants;
mod vcpu_tls;
mod vcpu_tls_domains;
mod virtual_clock;
mod wasi_named_imports;
mod wasm_diff;
