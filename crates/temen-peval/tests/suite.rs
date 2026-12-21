//! Consolidated integration test binary for `temen-peval` (#2595, #3378).
//!
//! Compiling integration tests into one binary avoids linking the crate graph
//! dozens of times per test/clippy run while keeping every `tests/<name>.rs` file
//! in place as its own submodule.

mod aot;
mod bench;
mod cut_calls;
mod cut_read_state;
mod cut_state;
mod dynamic_cells;
mod indirect_bench;
mod lower_indirect;
mod lua_dispatch_roi;
mod mem_copy;
mod opt_bench;
mod raised_input;
mod rename_dyn_float;
mod rename_seed;
mod savedpc_resume;
mod specialize;

/// Shift a hand-built test module whose blocks use 0-based local value indices into canonical
/// function-flat SSA (`#3496`).
pub(crate) fn flat(mut m: temen_ir::Module) -> temen_ir::Module {
    m.shift_blocks_to_flat();
    m
}
