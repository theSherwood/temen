//! **#964/#1094 on Bytecode and Cranelift JIT**. Every module's window `mprotect`s
//! `[0, POWERBOX_NULL_GUARD)` inaccessible (the guard is **unconditional** now — #1094, the one
//! canonical layout; no `__null_guard` marker), so a NULL dereference faults and reports
//! `MemoryFault` identically on both engines. The reserved region is likewise **refused** to the
//! AddressSpace cap's page ops (`mmap_min_addr` analogue).
//!
//! Hardware enforcement is host-page-granular: on a host whose page doesn't divide the guard
//! (e.g. 64 KiB aarch64) both engines skip the guard identically, and so does this test.

use temen_ir::handles;
use temen_kernel::{ContextExit, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, host_page_size, run, GrantKind, InitialGrant, RunConfig,
    RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

const GUARD: i64 = temen_ir::POWERBOX_NULL_GUARD as i64;

/// The guard engages only when host-page-exact (both backends skip identically otherwise).
fn guard_active() -> bool {
    temen_ir::POWERBOX_NULL_GUARD.is_multiple_of(host_page_size())
}

/// f0: probe load at arg. f1: probe store at arg. f2 `(as, off, len)`: `unmap` via the
/// AddressSpace cap, returning its errno. `memory 17` = 128 KiB, fully mapped.
const BODY: &str = r#"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vl = i64.load v0
  return vl
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  i64.store v0 v0
  return v0
  }
}
func (i32, i64, i64) -> (i64) {
block 0 (vas: i32, voff: i64, vlen: i64) {
  vr = call.cap 5 1 (i64, i64) -> (i64) vas (voff, vlen)
  return vr
  }
}
"#;

fn module() -> temen_ir::Module {
    let src = format!("memory 17\nexport 0 func \"_start\" 0\n{BODY}");
    let m = parse_module(&src).expect("parse");
    verify_module(&m).expect("verify");
    m
}

/// Run `func(args)` on both Bytecode and Cranelift over a zero-seeded 128 KiB window with an
/// `AddressSpace` grant covering the whole window.
fn both(m: &temen_ir::Module, func: u32, args: &[i64]) -> (ContextExit, ContextExit) {
    let h = handles::pack(0, 1) as i32 as i64;
    let call_args: Vec<i64> = args
        .iter()
        .enumerate()
        .map(|(i, &a)| if func == 2 && i == 0 { h } else { a })
        .collect();
    let make_cfg = |mode: RunMode| RunConfig {
        mode,
        initial_grants: vec![InitialGrant {
            name: "as".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: 1 << 17,
            },
        }],
        ..RunConfig::default()
    };
    let bc = run(
        compile_bytecode(m).expect("compile bytecode"),
        func,
        &call_args,
        make_cfg(RunMode::Cooperative),
    )
    .exit;
    let jit = run(
        compile_cranelift(m).expect("compile cranelift"),
        func,
        &call_args,
        make_cfg(RunMode::Parallel),
    )
    .exit;
    (bc, jit)
}

/// NULL loads and stores trap `MemoryFault` on both Bytecode and Cranelift for every module
/// (#1094: the guard is unconditional); the guard boundary and the window top admit on both.
#[test]
fn null_access_traps_on_native_jit() {
    if !guard_active() {
        return;
    }
    let m = module();
    for (func, what) in [(0u32, "load"), (1u32, "store")] {
        for probe in [0i64, 8, GUARD - 8, GUARD - 1] {
            let (bc, jo) = both(&m, func, &[probe]);
            assert_eq!(
                bc,
                ContextExit::Trapped(Trap::MemoryFault),
                "bytecode {what}({probe}) must trap under the guard"
            );
            assert_eq!(
                jo,
                ContextExit::Trapped(Trap::MemoryFault),
                "jit {what}({probe}) must trap under the guard, got {jo:?}"
            );
        }
        // At and above the guard: legal on both backends.
        for probe in [GUARD, (1 << 17) - 8] {
            let (bc, jo) = both(&m, func, &[probe]);
            assert!(
                matches!(bc, ContextExit::Returned(_)),
                "bytecode {what}({probe}) admits, got {bc:?}"
            );
            assert!(
                matches!(jo, ContextExit::Returned(_)),
                "jit {what}({probe}) admits, got {jo:?}"
            );
        }
    }
}

/// The reserved region is refused to the AddressSpace cap's page ops on both Bytecode and
/// Cranelift: `unmap` below the guard returns a negative errno, and stays legal at/above it.
#[test]
fn page_ops_below_guard_refused_on_native_jit() {
    if !guard_active() {
        return;
    }
    let page = host_page_size() as i64;
    let unmap = |m: &temen_ir::Module, off: i64, len: i64| -> (i64, i64) {
        let (bc, jo) = both(m, 2, &[/* handle patched in `both` */ 0, off, len]);
        let bv = match bc {
            ContextExit::Returned(v) => v[0],
            other => panic!("bytecode unmap probe did not return: {other:?}"),
        };
        let jv = match jo {
            ContextExit::Returned(v) => v[0],
            other => panic!("jit unmap probe did not return: {other:?}"),
        };
        (bv, jv)
    };

    let m = module();
    for (off, len, below) in [
        (0, GUARD, true),
        (GUARD - page, page, true),
        (GUARD, page, false),
    ] {
        let (bv, jv) = unmap(&m, off, len);
        assert_eq!(bv, jv, "backends agree on unmap({off}, {len})");
        assert_eq!(jv < 0, below, "unmap({off}, {len}) refusal: got {jv}");
    }
}
