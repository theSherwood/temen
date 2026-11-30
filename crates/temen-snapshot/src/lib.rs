//! `temen-snapshot` — the durable-domain **snapshot artifact codec** (DURABILITY.md §12).
//!
//! A **tooling-tier, +0-TCB, `#![forbid(unsafe_code)]`** crate that (de)serializes a quiesced
//! durable domain into the canonical `KIND_SNAPSHOT` TLV container (`FORMAT_VERSION = 56`).
//!
//! - [`runtime`]: engine-neutral codec used by `temen-runtime` (zero `temen-interp` dependency,
//!   wasm32-clean, covers sparse `PageMap` `#2628`, uniform `ServeHandler` durable slots `#2804`,
//!   multi-context threads/fibers/§14 detached children/twins/pipes/regions/3-dim `BudgetTree`
//!   `#2533`).
//! - Legacy `temen-interp` codec (re-exported under default feature `interp`, retired in Stage 3
//!   `#3191`).

#![forbid(unsafe_code)]

/// Canonical snapshot container format version (`WIRE.md` `KIND_SNAPSHOT`).
///
/// v56 (`#3203`): Stage 2d uniform `temen-runtime` snapshot codec supporting sparse `PageMap`
/// (`#2628`), uniform `ServeHandler` durable shadow slots (`#2804`), and 3-dim `BudgetTree` +
/// threads/fibers/detached children/twins/pipes/regions (`#2533`).
pub const FORMAT_VERSION: u16 = 56;

/// Canonical snapshot page granularity (4 KiB).
pub const PAGE: usize = 4096;

pub mod runtime;

#[cfg(feature = "interp")]
mod interp_codec;
#[cfg(feature = "interp")]
pub use interp_codec::*;
