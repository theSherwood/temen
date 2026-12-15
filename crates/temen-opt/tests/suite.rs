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
