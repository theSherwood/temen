//! Consolidated integration test binary for `temen-opt` (#2595, #3378).
//!
//! Compiling integration tests into one binary avoids linking the crate graph
//! dozens of times per test/clippy run while keeping every `tests/<name>.rs` file
//! in place as its own submodule.

mod cfg;
mod cse;
mod gvn;
mod interproc;
mod jump_thread;
mod licm;
mod linked;
mod load_elim;
mod memopt;
mod optimize;
mod peephole;
mod sccp;
mod simplify;
mod ssa;

/// Shift a hand-built test module whose blocks use 0-based local value indices into canonical
/// function-flat SSA (`#3496`).
pub(crate) fn flat(mut m: temen_ir::Module) -> temen_ir::Module {
    m.shift_blocks_to_flat();
    m
}
