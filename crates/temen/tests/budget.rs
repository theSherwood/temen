//! PROCESS.md §5 / §15, #1944 — `Budget` (iface 14): a node of the run's budget tree, with a
//! **ceiling** per dimension that caps its whole subtree. A domain can `split` a child node (its
//! ceilings clamped to this node's, nothing deducted), `read` the room left along the chain (the
//! least any level has left), and `transfer` to raise a child node's ceiling (clamped to this node's).
//!
//! `Budget` is an ordinary capability (it dispatches through the generic `call.cap` path, not the
//! eval-loop-serviced `Instantiator`), so the interpreter and the JIT service it through the **same**
//! `Host::cap_dispatch_slots` — these tests run each program on both backends and assert identical
//! results (parity for free, like `Stream`/`Clock`). What a charge does to the chain is pinned in
//! `temen-interp`'s `budget_tree_tests`.

use temen_ir::handles;
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};
use temen_text::parse_module;
use temen_verify::verify_module;

fn limit_u64(v: i64) -> u64 {
    if v < 0 {
        u64::MAX
    } else {
        v as u64
    }
}

/// Run `src`'s func 0 with a granted `Budget` handle across Cooperative Bytecode, Parallel Bytecode,
/// and Cranelift, asserting all engines return identical results.
fn run_all(src: &str, budget: (i64, i64, i64)) -> Vec<i64> {
    let m = parse_module(src).expect("parse");
    verify_module(&m).expect("verify");
    let grant_limits = Limits {
        fuel: limit_u64(budget.0),
        mem: limit_u64(budget.1),
        tasks: limit_u64(budget.2),
        lanes: 64,
    };
    let make_cfg = |mode: RunMode| RunConfig {
        mode,
        limits: Limits {
            mem: u64::MAX,
            fuel: u64::MAX,
            tasks: u64::MAX,
            lanes: 64,
        },
        initial_grants: vec![InitialGrant {
            name: "budget".into(),
            kind: GrantKind::BudgetLimits(grant_limits),
        }],
        ..RunConfig::default()
    };
    let bh = i64::from(handles::pack(0, 1));
    let bc = compile_bytecode(&m).expect("compile bytecode");
    let coop = match run(bc.clone(), 0, &[bh], make_cfg(RunMode::Cooperative)).exit {
        ContextExit::Returned(v) => v,
        other => panic!("coop bytecode: unexpected exit {other:?}"),
    };
    let par = match run(bc, 0, &[bh], make_cfg(RunMode::Parallel)).exit {
        ContextExit::Returned(v) => v,
        other => panic!("parallel bytecode: unexpected exit {other:?}"),
    };
    assert_eq!(coop, par, "coop vs parallel bytecode disagree");
    if temen_jit::fiber_supported() {
        let jit = compile_cranelift(&m).expect("compile cranelift");
        let jit_res = match run(jit, 0, &[bh], make_cfg(RunMode::Parallel)).exit {
            ContextExit::Returned(v) => v,
            other => panic!("cranelift: unexpected exit {other:?}"),
        };
        assert_eq!(coop, jit_res, "bytecode vs cranelift disagree");
    }
    coop
}

/// `split(300, 200, 3)` out of a `(1000, 500, 10)` budget, then read the parent's fuel room and the
/// child's whole vector. The split deducts nothing, so the parent keeps its 1000. Encode all four as
/// `((parent_fuel*1000 + child_fuel)*1000 + child_mem)*1000 + child_spawn` =
/// `((1000*1000 + 300)*1000 + 200)*1000 + 3` = `1000300200003`.
const SPLIT_AND_READ: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vb: i32) {\n\
  f300 = i64.const 300\n\
  m200 = i64.const 200\n\
  s3 = i64.const 3\n\
  vsub = call.cap 14 0 (i64, i64, i64) -> (i32) vb (f300, m200, s3)\n\
  fld0 = i64.const 0\n\
  fld1 = i64.const 1\n\
  fld2 = i64.const 2\n\
  vpf = call.cap 14 1 (i64) -> (i64) vb (fld0)\n\
  vcf = call.cap 14 1 (i64) -> (i64) vsub (fld0)\n\
  vcm = call.cap 14 1 (i64) -> (i64) vsub (fld1)\n\
  vcs = call.cap 14 1 (i64) -> (i64) vsub (fld2)\n\
  k1000 = i64.const 1000\n\
  t0 = i64.mul vpf k1000\n\
  t1 = i64.add t0 vcf\n\
  t2 = i64.mul t1 k1000\n\
  t3 = i64.add t2 vcm\n\
  t4 = i64.mul t3 k1000\n\
  t5 = i64.add t4 vcs\n\
  return t5\n\
  }\n\
}\n";

/// `split(2000, 0, 0)` out of a `(1000, …)` budget asks for more fuel than the parent's ceiling: the
/// child's ceiling is clamped to the parent's 1000. Returns the child's fuel room (`1000`).
const OVER_SPLIT: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vb: i32) {\n\
  big = i64.const 2000\n\
  z = i64.const 0\n\
  vsub = call.cap 14 0 (i64, i64, i64) -> (i32) vb (big, z, z)\n\
  vcf = call.cap 14 1 (i64) -> (i64) vsub (z)\n\
  return vcf\n\
  }\n\
}\n";

/// `split(-1, -1, -1)` leaves the child unbounded on its own, so only its parent caps it: it reads the
/// parent's room, and the parent keeps all of it. Encode `((child_fuel*1000 + parent_fuel)*1000 +
/// parent_spawn)` = `((1000*1000 + 1000)*1000 + 10)` = `1001000010`.
const SPLIT_ALL: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vb: i32) {\n\
  all = i64.const -1\n\
  vsub = call.cap 14 0 (i64, i64, i64) -> (i32) vb (all, all, all)\n\
  fld0 = i64.const 0\n\
  fld2 = i64.const 2\n\
  vcf = call.cap 14 1 (i64) -> (i64) vsub (fld0)\n\
  vpf = call.cap 14 1 (i64) -> (i64) vb (fld0)\n\
  vps = call.cap 14 1 (i64) -> (i64) vb (fld2)\n\
  k1000 = i64.const 1000\n\
  t0 = i64.mul vcf k1000\n\
  t1 = i64.add t0 vpf\n\
  t2 = i64.mul t1 k1000\n\
  t3 = i64.add t2 vps\n\
  return t3\n\
  }\n\
}\n";

#[test]
fn split_and_read_matches_across_backends() {
    assert_eq!(
        run_all(SPLIT_AND_READ, (1000, 500, 10)),
        vec![1_000_300_200_003],
        "the parent keeps its 1000 fuel; the child holds (300, 200, 3)"
    );
}

#[test]
fn an_over_asking_split_is_clamped_on_both() {
    assert_eq!(
        run_all(OVER_SPLIT, (1000, 500, 10)),
        vec![1000],
        "the child's fuel ceiling is clamped to the parent's"
    );
}

#[test]
fn split_all_shares_the_parent_ceiling_on_both() {
    assert_eq!(
        run_all(SPLIT_ALL, (1000, 500, 10)),
        vec![1_001_000_010],
        "the child reads the parent's 1000; the parent keeps 1000 fuel and 10 spawn"
    );
}

/// #1289 R2, #1944 — `transfer` (op 2), the top-up. From `(1000, 500, 10)`, `split` a child `(0, 200,
/// 0)`, then `transfer(child, 0, 100, 0)` raises the child's mem ceiling 200→300; the parent keeps its
/// 500 (a ceiling is a cap, not a reservation). Encode `parent_mem*1000 + child_mem` =
/// `500*1000 + 300` = `500300`.
const TRANSFER_AND_READ: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vb: i32) {\n\
  z = i64.const 0\n\
  m200 = i64.const 200\n\
  vsub = call.cap 14 0 (i64, i64, i64) -> (i32) vb (z, m200, z)\n\
  m100 = i64.const 100\n\
  vt = call.cap 14 2 (i32, i64, i64, i64) -> (i32) vb (vsub, z, m100, z)\n\
  fld1 = i64.const 1\n\
  vpm = call.cap 14 1 (i64) -> (i64) vb (fld1)\n\
  vcm = call.cap 14 1 (i64) -> (i64) vsub (fld1)\n\
  k1000 = i64.const 1000\n\
  t0 = i64.mul vpm k1000\n\
  t1 = i64.add t0 vcm\n\
  return t1\n\
  }\n\
}\n";

/// `transfer` asks to raise the child's mem by 1000, past the holder's 500 ceiling: the child's
/// ceiling is clamped to 500. Returns the child's mem room (`500`).
const OVER_TRANSFER: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vb: i32) {\n\
  z = i64.const 0\n\
  m200 = i64.const 200\n\
  vsub = call.cap 14 0 (i64, i64, i64) -> (i32) vb (z, m200, z)\n\
  m1000 = i64.const 1000\n\
  vt = call.cap 14 2 (i32, i64, i64, i64) -> (i32) vb (vsub, z, m1000, z)\n\
  fld1 = i64.const 1\n\
  vcm = call.cap 14 1 (i64) -> (i64) vsub (fld1)\n\
  return vcm\n\
  }\n\
}\n";

/// An **unbounded** holder (`-1` mem) tops up a child by 100 and **stays unbounded**: the child's mem
/// rises 0→100 while the holder is undrained. Returns the child's mem (`100`).
const TRANSFER_FROM_UNBOUNDED: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vb: i32) {\n\
  z = i64.const 0\n\
  vsub = call.cap 14 0 (i64, i64, i64) -> (i32) vb (z, z, z)\n\
  m100 = i64.const 100\n\
  vt = call.cap 14 2 (i32, i64, i64, i64) -> (i32) vb (vsub, z, m100, z)\n\
  fld1 = i64.const 1\n\
  vcm = call.cap 14 1 (i64) -> (i64) vsub (fld1)\n\
  return vcm\n\
  }\n\
}\n";

#[test]
fn transfer_raises_a_childs_ceiling_on_both() {
    assert_eq!(
        run_all(TRANSFER_AND_READ, (1000, 500, 10)),
        vec![500_300],
        "the child's mem ceiling raised to 300; the parent keeps 500"
    );
}

#[test]
fn an_over_asking_transfer_is_clamped_to_the_holders_ceiling_on_both() {
    assert_eq!(
        run_all(OVER_TRANSFER, (1000, 500, 10)),
        vec![500],
        "the child's mem ceiling clamped to the holder's 500"
    );
}

#[test]
fn transfer_from_an_unbounded_holder_on_both() {
    assert_eq!(
        run_all(TRANSFER_FROM_UNBOUNDED, (-1, -1, -1)),
        vec![100],
        "unbounded holder topped the child up by 100"
    );
}

// ---- #3187 Decision 7: retired dims 3 (`channel`) and 5 (`maps`) return `-EINVAL` (`-22`) ------

const SPLIT_CHANNEL: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vb: i32) {\n\
  f300 = i64.const 300\n\
  m200 = i64.const 200\n\
  s3 = i64.const 3\n\
  c500 = i64.const 500\n\
  vsub = call.cap 14 0 (i64, i64, i64, i64) -> (i32) vb (f300, m200, s3, c500)\n\
  fld3 = i64.const 3\n\
  vcc = call.cap 14 1 (i64) -> (i64) vsub (fld3)\n\
  vpc = call.cap 14 1 (i64) -> (i64) vb (fld3)\n\
  k1000 = i64.const 1000\n\
  t0 = i64.mul vcc k1000\n\
  t1 = i64.add t0 vpc\n\
  return t1\n\
  }\n\
}\n";

const SPLIT_CHANNEL_LEGACY_3ARG: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vb: i32) {\n\
  f300 = i64.const 300\n\
  m200 = i64.const 200\n\
  s3 = i64.const 3\n\
  vsub = call.cap 14 0 (i64, i64, i64) -> (i32) vb (f300, m200, s3)\n\
  fld3 = i64.const 3\n\
  vcc = call.cap 14 1 (i64) -> (i64) vsub (fld3)\n\
  vpc = call.cap 14 1 (i64) -> (i64) vb (fld3)\n\
  k1000 = i64.const 1000\n\
  t0 = i64.mul vcc k1000\n\
  t1 = i64.add t0 vpc\n\
  return t1\n\
  }\n\
}\n";

#[test]
fn channel_split_and_read_matches_across_backends() {
    // #3187 Decision 7: `temen-runtime` retired guest-visible dim 3 (`channel` folds into `mem`);
    // `read(3)` returns `-EINVAL` (`-22`) cleanly without trapping (`-22 * 1000 + -22 = -22022`).
    assert_eq!(run_all(SPLIT_CHANNEL, (1000, 500, 10)), vec![-22_022]);
}

#[test]
fn channel_omitted_arg_inherits_the_parent_ceiling() {
    assert_eq!(
        run_all(SPLIT_CHANNEL_LEGACY_3ARG, (1000, 500, 10)),
        vec![-22_022]
    );
}

const SPLIT_MAPS: &str = "memory 17\n\
func (i32) -> (i64, i64, i64) {\n\
block 0 (vb: i32) {\n\
  all = i64.const -1\n\
  m50 = i64.const 50\n\
  m80 = i64.const 80\n\
  vsub = call.cap 14 0 (i64, i64, i64, i64, i64, i64) -> (i32) vb (all, all, all, all, all, m50)\n\
  vsub2 = call.cap 14 0 (i64, i64, i64, i64, i64, i64) -> (i32) vsub (all, all, all, all, all, m80)\n\
  fld5 = i64.const 5\n\
  vc = call.cap 14 1 (i64) -> (i64) vsub (fld5)\n\
  vg = call.cap 14 1 (i64) -> (i64) vsub2 (fld5)\n\
  vp = call.cap 14 1 (i64) -> (i64) vb (fld5)\n\
  return vc vg vp\n\
  }\n\
}\n";

#[test]
fn maps_split_and_read_matches_across_backends() {
    // #3187 Decision 7: `temen-runtime` retired guest-visible dim 5 (`maps` is an internal
    // process cap in `HostMemCaps`); `read(5)` returns `-EINVAL` (`-22`) cleanly.
    assert_eq!(run_all(SPLIT_MAPS, (-1, -1, -1)), vec![-22, -22, -22]);
}
