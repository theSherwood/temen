//! **Dead block-parameter pruning** (`temen_ir::prune_block_params`, #1831).
//!
//! Values are block-local, so a value is threaded through every block between its definition and a
//! use. The "locals as block parameters" frontends (temen-leng, chibicc's `codegen_ir`) thread every
//! local through every block regardless, and most of those parameters are dead where they sit. The
//! pass drops every parameter no path carries to a use — a backward fixpoint through the edges, since
//! a pass-through keeps itself referenced — and must change nothing a program or a debugger can see.

use temen_ir::{DebugInfo, Module, SsaLoc, VarInfo, VarLoc};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{compile_bytecode, compile_cranelift, run as run_runtime, RunConfig, RunMode};

fn run(m: &Module, n: i64) -> ContextExit {
    let bc = run_runtime(
        compile_bytecode(m).expect("compile bytecode"),
        0,
        &[n],
        RunConfig {
            limits: Limits {
                fuel: 1_000_000,
                ..Limits::default()
            },
            ..RunConfig::default()
        },
    )
    .exit;
    let jit = run_runtime(
        compile_cranelift(m).expect("compile cranelift"),
        0,
        &[n],
        RunConfig {
            mode: RunMode::Parallel,
            limits: Limits {
                fuel: 1_000_000,
                ..Limits::default()
            },
            ..RunConfig::default()
        },
    )
    .exit;
    assert_eq!(bc, jit, "bytecode and cranelift must agree for n={n}");
    bc
}

fn params(m: &Module) -> Vec<usize> {
    m.funcs[0].blocks.iter().map(|b| b.params.len()).collect()
}

// `sum(n)` = n + (n-1) + … + 1, in the φ model: every block carries every slot `(n, acc, junk)`,
// and `junk` — threaded header → body → header, and out to the exit — is never read.
const SUM: &str = "
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 777
  br 1(v0, v1, v2)
  }
block 1 (v0: i64, v1: i64, v2: i64) {
  v3 = i64.const 0
  v4 = i64.eq v0 v3
  br_if v4 3(v0, v1, v2) 2(v0, v1, v2)
  }
block 2 (v0: i64, v1: i64, v2: i64) {
  v3 = i64.add v1 v0
  v4 = i64.const -1
  v5 = i64.add v0 v4
  br 1(v5, v3, v2)
  }
block 3 (v0: i64, v1: i64, v2: i64) {
  return v1
  }
}
";

#[test]
fn a_value_threaded_around_a_loop_and_never_read_is_pruned() {
    let m = temen_text::parse_module(SUM).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    let mut pruned = m.clone();
    temen_ir::prune_block_params(&mut pruned);
    temen_verify::verify_module(&pruned).expect("the pruned module verifies");
    // `junk` is gone everywhere; `n` is dead at the exit, where only `acc` is returned.
    assert_eq!(params(&pruned), vec![1, 2, 2, 1]);
    for n in [0, 1, 5, 30] {
        assert_eq!(run(&pruned, n), run(&m, n), "sum({n})");
    }
    assert_eq!(run(&pruned, 5), ContextExit::Returned(vec![15]));
    // Pruning is idempotent.
    let mut again = pruned.clone();
    temen_ir::prune_block_params(&mut again);
    assert_eq!(again, pruned);
}

/// A debugger reads the same variable after pruning as before. Under function-flat SSA (#3496),
/// `VarLoc::Ssa` names a single flat value, and a location list (`VarLoc::SsaList`) tracks each
/// per-block holding value by its flat index; after pruning dead block params, kept entries shift
/// down with their compacted flat indices and dropped params are removed from the list.
#[test]
fn value_keyed_debug_locations_follow_their_values() {
    let mut m = temen_text::parse_module(SUM).expect("parse");
    let at = |block, value| SsaLoc {
        block,
        inst: 0,
        value,
    };
    let var = |name: &str, loc| VarInfo {
        func: 0,
        name: name.to_string(),
        ty: "long".to_string(),
        loc,
        type_id: None,
        scope: None,
    };
    // Flat indices before pruning:
    //   block 0: 0=n, 1=0, 2=777
    //   block 1: 3=n, 4=acc, 5=junk, 6=0, 7=eq
    //   block 2: 8=n, 9=acc, 10=junk, 11=acc+n, 12=-1, 13=n-1
    //   block 3: 14=n, 15=acc, 16=junk
    m.debug_info = Some(DebugInfo {
        vars: vec![
            var("n0", VarLoc::Ssa { value: 0 }),
            var(
                "acc",
                VarLoc::SsaList(vec![at(0, 1), at(1, 4), at(2, 9), at(3, 15)]),
            ),
            var(
                "junk",
                VarLoc::SsaList(vec![at(0, 2), at(1, 5), at(2, 10), at(3, 16)]),
            ),
            var(
                "next",
                VarLoc::SsaList(vec![SsaLoc {
                    block: 2,
                    inst: 1,
                    value: 11,
                }]),
            ),
        ],
        ..Default::default()
    });
    temen_ir::prune_block_params(&mut m);
    let locs: Vec<VarLoc> = m
        .debug_info
        .unwrap()
        .vars
        .into_iter()
        .map(|v| v.loc)
        .collect();
    // Flat indices after pruning (junk dropped in blocks 1..3; n dropped in block 3):
    //   block 0: 0=n, 1=0, 2=777
    //   block 1: 3=n, 4=acc, 5=0, 6=eq
    //   block 2: 7=n, 8=acc, 9=acc+n, 10=-1, 11=n-1
    //   block 3: 12=acc
    assert_eq!(
        locs,
        vec![
            VarLoc::Ssa { value: 0 },
            // `acc` follows its compacted flat indices across every block.
            VarLoc::SsaList(vec![at(0, 1), at(1, 4), at(2, 8), at(3, 12)]),
            // `junk` survives only where it is the entry's constant; dead params are dropped.
            VarLoc::SsaList(vec![at(0, 2)]),
            // `acc + n` in block 2 shifts from 11 down to 9 past the two dropped `junk` params.
            VarLoc::SsaList(vec![SsaLoc {
                block: 2,
                inst: 1,
                value: 9,
            }]),
        ]
    );
}
