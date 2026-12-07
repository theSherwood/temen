//! PROCESS.md §6 — `self.attest`: the non-interposable **trust anchor**. A domain reads its own
//! platform-vouched provenance (isolation tier + whether an ancestor can read/snapshot it) as a packed
//! `i32` — `tier | (window_exposed << 8) | (freeze_exposed << 9)`. Being a D46 `cap.self` intrinsic
//! (runtime-resolved, never a handle), no nested host can interpose and forge it.

use temen_kernel::ContextExit;
use temen_runtime::{compile_bytecode, compile_cranelift, run, Attestation, RunConfig, RunMode};
use temen_text::parse_module;
use temen_verify::verify_module;

/// func 0 `(i32) -> (i64)` (arg ignored): return `self.attest` zero-extended to `i64`.
const ATTEST_SELF: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (v0: i32) {\n\
  va = self.attest\n\
  vr = i64.extend_i32_u va\n\
  return vr\n\
  }\n\
}\n";

fn run_on(src: &str, att: Attestation, cranelift: bool) -> ContextExit {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    let engine = if cranelift {
        compile_cranelift(&m).expect("compile cranelift")
    } else {
        compile_bytecode(&m).expect("compile bytecode")
    };
    let cfg = RunConfig {
        mode: if cranelift {
            RunMode::Parallel
        } else {
            RunMode::Cooperative
        },
        attestation: Some(att),
        ..RunConfig::default()
    };
    run(engine, 0, &[0i64], cfg).exit
}

fn expect_both(att: Attestation, packed: i64) {
    let bc = run_on(ATTEST_SELF, att, false);
    let jit = run_on(ATTEST_SELF, att, true);
    assert_eq!(
        bc,
        ContextExit::Returned(vec![packed]),
        "bytecode: attest packing"
    );
    assert_eq!(
        jit,
        ContextExit::Returned(vec![packed]),
        "jit: attest must match bytecode ({packed}), got {jit:?}"
    );
}

#[test]
fn root_attest_default_is_tier1_unexposed() {
    // A fresh domain is a root domain: tier 1, no ancestor read, not ancestor-freezable → packed 1.
    expect_both(Attestation::default(), 1);
}

#[test]
fn root_attest_packs_tier_and_exposure_bits() {
    // tier 3 (separate-process): packed 3.
    expect_both(
        Attestation {
            tier: 3,
            window_exposed: false,
            freeze_exposed: false,
        },
        3,
    );
    // window-exposed sets bit 8; freeze-exposed sets bit 9. tier 1 + both → 1 | 256 | 512 = 769.
    expect_both(
        Attestation {
            tier: 1,
            window_exposed: true,
            freeze_exposed: true,
        },
        769,
    );
}
