//! #2517 — the embedder chooses the reservation its process's windows take when what builds them
//! names none (`temen_ir::set_default_reserved_log2`), and every engine builds the detached windows
//! it chose: a child's starter `AddressSpace` maps up to that reservation, raised to the child's own
//! size, and refuses a map past it, on the JIT and on bytecode (cooperative and parallel) alike.
//! Under the default 128 GiB, both maps past it would fit. Its own binary: the choice is the
//! process's, and its first read fixes it.

#[path = "support/detached.rs"]
mod detached;

use detached::{grant, module, returned_i64, run_on_reserved, BackendKind};
use temen_ir::{handles, SpawnRec, DEFAULT_RESERVED_LOG2};
use temen_kernel::Limits;
use temen_runtime::{GrantKind, RunMode};

/// The reservation chosen: 1 MiB.
const CHOSEN: u8 = 20;

/// The bytes each map commits.
const LEN: u64 = 1 << 14;

/// A root with a window of `2^size_log2` bytes that spawns its func 1's child image, whose window is
/// the same size, joins it and returns what it returned: 1 if a map of [`LEN`] bytes ending at
/// `2^limit` fits, plus 2 if one starting there is refused.
fn src(size_log2: u8, limit: u8) -> String {
    let end = 1u64 << limit;
    format!(
        "memory {size_log2}
func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vbud: i32, vmod: i32) {{
  rm = i64.const 17416
  i32.store rm vmod
  rb = i64.const 17420
  i32.store rb vbud
  rp = i64.const 17408
  vch = call.cap 6 17 (i64) -> (i32) vinst (rp)
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  return vr
  }}
}}
func (i64, i64) -> (i64) {{
block 0 (vinst: i64, vas64: i64) {{
  vas = i32.wrap_i64 vas64
  under = i64.const {under}
  past = i64.const {end}
  n = i64.const {LEN}
  rw = i64.const 3
  z = i64.const 0
  r1 = call.cap 5 0 (i64, i64, i64) -> (i64) vas (under, n, rw)
  r2 = call.cap 5 0 (i64, i64, i64) -> (i64) vas (past, n, rw)
  b1 = i64.eq r1 z
  b2 = i64.lt_s r2 z
  w1 = i64.extend_i32_u b1
  w2 = i64.extend_i32_u b2
  two = i64.const 2
  x2 = i64.mul w2 two
  s = i64.add w1 x2
  return s
  }}
}}
{rec}",
        under = end - LEN,
        rec = detached::rec::segment(17408, &SpawnRec::default()),
    )
}

#[test]
fn every_engine_reserves_what_the_embedder_chose() {
    assert!(
        !temen_ir::set_default_reserved_log2(DEFAULT_RESERVED_LOG2 + 1),
        "the choice only lowers the default"
    );
    assert!(
        temen_ir::set_default_reserved_log2(CHOSEN),
        "chosen before any window"
    );
    assert!(
        !temen_ir::set_default_reserved_log2(CHOSEN - 1),
        "and only once"
    );
    assert_eq!(temen_ir::default_reserved_log2(), CHOSEN);

    // A window smaller than the choice reserves the choice; a larger one reserves itself.
    for (size_log2, limit) in [(16, CHOSEN), (22, 22)] {
        let m = module(&src(size_log2, limit));
        let child = temen_ir::child_image_at(&m, 1).expect("child image");
        let what = format!("a 2^{size_log2} child");
        for (label, backend, mode) in [
            ("bytecode-coop", BackendKind::Bytecode, RunMode::Cooperative),
            ("bytecode-par", BackendKind::Bytecode, RunMode::Parallel),
            ("cranelift", BackendKind::Cranelift, RunMode::Parallel),
        ] {
            let grants = vec![
                grant("instantiator", GrantKind::Instantiator),
                grant("budget", GrantKind::BudgetLimits(Limits::default())),
                grant("child", GrantKind::Module(backend.compile(&child))),
            ];
            let args = [
                handles::pack(0, 1) as i32 as i64,
                handles::pack(1, 1) as i32 as i64,
                handles::pack(2, 1) as i32 as i64,
            ];
            let out = run_on_reserved(
                backend,
                &m,
                grants,
                &args,
                Some(temen_ir::default_reserved_log2()),
                |cfg| cfg.mode = mode,
            );
            assert_eq!(returned_i64(&out), 3, "{what} on {label}");
        }
    }
}
