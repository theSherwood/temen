//! Consolidated integration test binary for `temen-leng` (#2595, #3378).
//!
//! Compiling integration tests into one binary avoids linking the crate graph
//! dozens of times per test/clippy run while keeping every `tests/<name>.rs` file
//! in place as its own submodule.

mod aggregate_values;
mod aggregates;
mod build_mode;
mod c_library;
mod case;
mod control_flow;
mod emit_stmt;
mod enums;
mod exceptions;
mod floats;
mod frame;
mod goto;
mod imports;
mod indirect;
mod inheritance;
mod integer;
mod libc_cap_edge;
mod link;
mod null_guard;
mod object;
mod pic_link_unit;
mod pointers;
mod real_leng;
mod seq;
mod shortcircuit;
mod sret;
mod strings;
mod subword;
mod system;
mod thread_var;
mod whole;
mod whole_module;
mod whole_real_module;
