//! Consolidated integration test binary for `temen-wasm` (#2595, #3378).
//!
//! Compiling integration tests into one binary avoids linking the crate graph
//! dozens of times per test/clippy run while keeping every `tests/<name>.rs` file
//! in place as its own submodule.

mod atomics;
mod bulk;
mod debug_line;
mod imports;
mod reftypes;
mod simd;
mod spec;
mod start;
mod tailcall;
mod threads;
mod transpile;
