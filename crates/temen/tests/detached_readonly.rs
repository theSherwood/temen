//! #1730 — a detached child's `readonly` data segments are read-only in its own window on
//! Bytecode and Cranelift, just like in a root on either engine. A detached child is root-shaped,
//! so a write to its const data is a `MemoryFault`, not a successful store.
#![cfg(any(
    all(unix, target_arch = "x86_64"),
    all(unix, target_arch = "aarch64"),
    all(windows, target_arch = "x86_64")
))]

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, Module, SpawnRec};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

/// The parent (256 KiB, args `(instantiator, child module, budget)`): spawn the child detached through
/// the spawn record at 17408 ([`parent`] lays it: a 64 KiB window), join it, and return
/// `status * 1000 + value`: what the child returns, or its trap's wire code times 1000 (#2066).
const PARENT: &str = "memory 18
func (i32, i32, i32) -> (i64) {
block 0 (vinst: i32, vmod: i32, vbud: i32) {
  rm = i64.const 17416
  i32.store rm vmod
  rb = i64.const 17420
  i32.store rb vbud
  rp = i64.const 17408
  ch = call.cap 6 17 (i64) -> (i32) vinst (rp)
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (ch)
  vk = i64.const 1000
  vs = i64.mul vr_st vk
  vt = i64.add vs vr
  return vt
  }
}
";

/// The child (64 KiB): a readonly segment at 16384 and a writable one at 32768; `body` runs, then
/// the child returns the i32 at `ret`. RO protection is host-page granular, so the two segments sit
/// in different 16 KiB pages (macOS arm64's page) — at 20480 the writable one shared the RO page.
fn child(body: &str, ret: u64) -> String {
    format!(
        "memory 16
data ro 16384 \"abcd\"
data 32768 \"wxyz\"
func (i64) -> (i64) {{
block 0 (v0: i64) {{
{body}  vra = i64.const {ret}
  vv = i32.load vra
  vr = i64.extend_i32_u vv
  return vr
  }}
}}
"
    )
}

fn parse(src: &str) -> Module {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    m
}

/// [`PARENT`] with its spawn record at 17408: the child's 64 KiB window.
fn parent() -> Module {
    let spawn = SpawnRec {
        size_log2: 16,
        ..SpawnRec::default()
    };
    parse(&format!("{PARENT}{}", rec::segment(17408, &spawn)))
}

fn run_on(child_mod: &Module, cranelift: bool, mode: RunMode) -> ContextExit {
    let parent_mod = parent();
    let (p_eng, c_eng) = if cranelift {
        (
            compile_cranelift(&parent_mod).expect("compile parent cranelift"),
            compile_cranelift(child_mod).expect("compile child cranelift"),
        )
    } else {
        (
            compile_bytecode(&parent_mod).expect("compile parent bytecode"),
            compile_bytecode(child_mod).expect("compile child bytecode"),
        )
    };
    let inst = handles::pack(0, 1) as i32 as i64;
    let modh = handles::pack(1, 1) as i32 as i64;
    let bud = handles::pack(2, 1) as i32 as i64;
    let cfg = RunConfig {
        mode,
        initial_grants: vec![
            InitialGrant {
                name: "inst".into(),
                kind: GrantKind::Instantiator,
            },
            InitialGrant {
                name: "child".into(),
                kind: GrantKind::Module(c_eng),
            },
            InitialGrant {
                name: "budget".into(),
                kind: GrantKind::BudgetLimits(Limits {
                    mem: 1 << 20,
                    ..Limits::default()
                }),
            },
        ],
        ..RunConfig::default()
    };
    run(p_eng, 0, &[inst, modh, bud], cfg).exit
}

/// `"abcd"` and `"wxyz"` as the little-endian i32 a load reads.
const ABCD: i64 = 0x6463_6261;
const WXYZ: i64 = 0x7a79_7877;

/// Control: both segments are seeded and readable.
#[test]
fn a_detached_child_reads_its_data_segments() {
    for (at, want) in [(16384, ABCD), (32768, WXYZ)] {
        let c = parse(&child("", at));
        let expected = ContextExit::Returned(vec![want]);
        assert_eq!(
            run_on(&c, false, RunMode::Cooperative),
            expected,
            "bytecode reads {at}"
        );
        if temen_jit::fiber_supported() {
            assert_eq!(
                run_on(&c, true, RunMode::Parallel),
                expected,
                "Cranelift reads {at}"
            );
        }
    }
}

/// Control: a store to the writable segment lands.
#[test]
fn a_detached_child_writes_its_writable_segment() {
    let c = parse(&child(
        "  va = i64.const 32768\n  vz = i32.const 7\n  i32.store va vz\n",
        32768,
    ));
    let expected = ContextExit::Returned(vec![7]);
    assert_eq!(run_on(&c, false, RunMode::Cooperative), expected);
    if temen_jit::fiber_supported() {
        assert_eq!(run_on(&c, true, RunMode::Parallel), expected);
    }
}

/// A store to the readonly segment faults on both engines, which the parent's join answers.
#[test]
fn a_detached_childs_store_to_its_readonly_segment_faults() {
    let c = parse(&child(
        "  va = i64.const 16384\n  vz = i32.const 7\n  i32.store va vz\n",
        16384,
    ));
    let faulted = temen_ir::trap_code::MEMORY_FAULT * 1000;
    let expected = ContextExit::Returned(vec![faulted]);
    assert_eq!(
        run_on(&c, false, RunMode::Cooperative),
        expected,
        "bytecode"
    );
    if temen_jit::fiber_supported() {
        assert_eq!(run_on(&c, true, RunMode::Parallel), expected, "Cranelift");
    }
}
