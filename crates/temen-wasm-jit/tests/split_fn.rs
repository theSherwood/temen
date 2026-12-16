//! **#1120 Slice 1 — intra-function split, correctness differential.** A single Temen function emitted
//! as K block-group wasm functions (via [`temen_wasm_jit::compile_split_fn`]) must return exactly what
//! the tree-walk interpreter (the oracle, INVARIANTS.md #9) returns, for every K. The split's new
//! machinery is the inter-group control-flow edge: a branch to a block in a sibling group becomes a
//! frame-reusing `return_call` that marshals the target block's params through the env scratch. So the
//! guests here have rich intra-function control flow — loops (back-edges), `br_if`, `br_table`, and
//! memory accesses — cut at every K so those edges actually cross group boundaries.
//!
//! K=1 is the degenerate single-group case (proves the wrapper + entry-dispatch + group-dispatch scaffold
//! reproduces the monolithic result); K up to the block count forces many cross-group edges.

use crate::support;
use temen_interp::{run, Value};
use temen_wasm_jit::{compile_module_with, compile_split_fn};
use wasmi::{Engine, Linker, Memory, MemoryType, Module as WModule, Store, Val};

const WIN_BASE: i32 = 0x1_0000;
const ENV_PTR: i32 = 1024; // env cell (fuel scratch) — outside the window

fn parse(src: &str) -> temen_ir::Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// `src` raised into dominance form (#2454).
fn raised(src: &str) -> temen_ir::Module {
    let mut m = parse(src);
    for f in &mut m.funcs {
        f.raise();
    }
    temen_verify::verify_module(&m).expect("verify raised");
    m
}

/// Interpreter oracle: run func 0 with the given i64 args.
fn oracle(m: &temen_ir::Module, args: &[i64]) -> i64 {
    let vals: Vec<Value> = args.iter().map(|&a| Value::I64(a)).collect();
    let mut fuel = u64::MAX;
    match run(m, 0, &vals, &mut fuel) {
        Ok(v) => match v.first() {
            Some(Value::I64(x)) => *x,
            other => panic!("oracle result: {other:?}"),
        },
        other => panic!("oracle: {other:?}"),
    }
}

/// Emit `m` with function `fidx` split into `k` groups (every other function monolithic), instantiate
/// over a private memory, and call the entry `f0` (the interpreter's entry — func 0).
fn run_split_fn(m: &temen_ir::Module, fidx: usize, k: usize, args: &[i64]) -> i64 {
    let wasm = compile_split_fn(m, fidx, k, false).expect("split emits");
    let engine = Engine::default();
    let mut store: Store<i32> = Store::new(&engine, 0);
    let memory = Memory::new(&mut store, MemoryType::new(4, None)).unwrap();
    // Seed the env cell's fuel slot high (the emitted fuel global self-inits, but keep parity with the
    // other harnesses); harmless — the group fuel checks read the global, not this cell.
    memory
        .write(&mut store, ENV_PTR as usize, &i64::MAX.to_le_bytes())
        .unwrap();

    let mut linker: Linker<i32> = Linker::new(&engine);
    linker.define("env", "memory", memory).unwrap();
    linker
        .func_wrap("env", "trap", |mut c: wasmi::Caller<'_, i32>, code: i32| {
            *c.data_mut() = code;
        })
        .unwrap();
    linker
        .func_wrap::<_, ()>(
            "env",
            "call_interp",
            |_: wasmi::Caller<'_, i32>, _f: i32, _a: i32| {
                unreachable!("split-fn guest has no leaves")
            },
        )
        .unwrap();

    let module = WModule::new(&engine, &wasm).unwrap_or_else(|e| panic!("split wasm (k={k}): {e}"));
    let inst = linker
        .instantiate(&mut store, &module)
        .unwrap()
        .start(&mut store)
        .unwrap();
    let mapped = m.memory.map_or(0, |mc| mc.size());
    support::seed_identity_pte(&mut store, &memory, &inst, WIN_BASE as u32, mapped);
    let f0 = inst.get_func(&store, "f0").expect("f0 export");

    let mut params = vec![Val::I32(WIN_BASE), Val::I32(ENV_PTR)];
    params.extend(args.iter().map(|&a| Val::I64(a)));
    let mut results = [Val::I64(0)];
    f0.call(&mut store, &params, &mut results)
        .unwrap_or_else(|e| panic!("f0 call (k={k}): {e}"));
    results[0].i64().expect("i64 result")
}

/// Split `m`'s function `fidx` at every K from 1..=its block count and assert parity with the oracle
/// (entry = func 0) over `inputs` — as written, and raised into dominance form (#2454), whose
/// captures a split carries across groups as params.
fn assert_split_parity_fn(src: &str, fidx: usize, inputs: &[&[i64]]) {
    for m in [parse(src), raised(src)] {
        let nblocks = m.funcs[fidx].blocks.len();
        for args in inputs {
            let want = oracle(&m, args);
            for k in 1..=nblocks {
                let got = run_split_fn(&m, fidx, k, args);
                assert_eq!(
                    got, want,
                    "split fidx={fidx} k={k} args={args:?}: got {got} != oracle {want}"
                );
            }
        }
    }
}

/// Split func 0 (the interpreter entry) — the common case.
fn assert_split_parity(src: &str, inputs: &[&[i64]]) {
    assert_split_parity_fn(src, 0, inputs);
}

/// A self-contained countdown-sum loop: `f0(n) = n + (n-1) + ... + 1`. Four blocks, a `br_if`, and a
/// back-edge — every K≥2 cuts the loop across groups.
const LOOP_SUM: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (vn: i64) {
  vacc = i64.const 0
  br 1(vn, vacc)
}
block 1 (vi: i64, vacc: i64) {
  vz = i64.const 0
  vcmp = i64.eq vi vz
  br_if vcmp 2(vacc) 3(vi, vacc)
}
block 2 (vr: i64) {
  return vr
}
block 3 (vi3: i64, vacc3: i64) {
  vacc4 = i64.add vacc3 vi3
  vone = i64.const 1
  vim1 = i64.sub vi3 vone
  br 1(vim1, vacc4)
}
}
"#;

/// A `br_table` dispatch: `f0(sel, x)` routes on `sel` to one of three arms, each returning a different
/// function of `x`. Exercises multi-target cross-group edges.
const BR_TABLE: &str = r#"memory 16
func (i64, i64) -> (i64) {
block 0 (vsel: i64, vx: i64) {
  vs32 = i32.wrap_i64 vsel
  br_table vs32 [1(vx), 2(vx), 3(vx)] 4(vx)
}
block 1 (va: i64) {
  vc = i64.const 10
  vr = i64.add va vc
  return vr
}
block 2 (vb: i64) {
  vc = i64.const 2
  vr = i64.mul vb vc
  return vr
}
block 3 (vd: i64) {
  vr = i64.sub vd vd
  return vr
}
block 4 (ve: i64) {
  return ve
}
}
"#;

/// A memory round-trip inside the loop: store the accumulator each iteration, load it back — exercises
/// `emit_confine` across group boundaries (the mask/bounds lowering must be identical per block).
const MEM_LOOP: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (vn: i64) {
  vacc = i64.const 0
  br 1(vn, vacc)
}
block 1 (vi: i64, vacc: i64) {
  vz = i64.const 0
  vcmp = i64.eq vi vz
  br_if vcmp 2(vacc) 3(vi, vacc)
}
block 2 (vr: i64) {
  return vr
}
block 3 (vi3: i64, vacc3: i64) {
  vaddr = i64.const 16448
  vsum = i64.add vacc3 vi3
  i64.store vaddr vsum
  vld = i64.load vaddr
  vone = i64.const 1
  vim1 = i64.sub vi3 vone
  br 1(vim1, vld)
}
}
"#;

/// Instantiate `wasm` (exporting `f0` + the `fuel` global), seed `fuel = budget`, call `f0(args)`, and
/// return `Some(value)` or `None` on a trap (OutOfFuel). Used to compare the split's fuel-trap point to
/// the monolithic emit's — both use the identical safepoint convention (entry + taken back-edges).
fn run_fuel(wasm: &[u8], args: &[i64], budget: i64) -> Option<i64> {
    let engine = Engine::default();
    let mut store: Store<i32> = Store::new(&engine, 0);
    let memory = Memory::new(&mut store, MemoryType::new(4, None)).unwrap();
    let mut linker: Linker<i32> = Linker::new(&engine);
    linker.define("env", "memory", memory).unwrap();
    linker
        .func_wrap("env", "trap", |mut c: wasmi::Caller<'_, i32>, code: i32| {
            *c.data_mut() = code;
        })
        .unwrap();
    linker
        .func_wrap::<_, ()>(
            "env",
            "call_interp",
            |_: wasmi::Caller<'_, i32>, _f: i32, _a: i32| unreachable!(),
        )
        .unwrap();
    let module = WModule::new(&engine, wasm).expect("wasm validates");
    let inst = linker
        .instantiate(&mut store, &module)
        .unwrap()
        .start(&mut store)
        .unwrap();
    let fuel = inst.get_global(&store, "fuel").expect("fuel global");
    fuel.set(&mut store, Val::I64(budget)).unwrap();
    let f0 = inst.get_func(&store, "f0").expect("f0");
    let mut params = vec![Val::I32(WIN_BASE), Val::I32(ENV_PTR)];
    params.extend(args.iter().map(|&a| Val::I64(a)));
    let mut results = [Val::I64(0)];
    match f0.call(&mut store, &params, &mut results) {
        Ok(()) => Some(results[0].i64().expect("i64")),
        Err(_) => None,
    }
}

/// The split traps `OutOfFuel` at the *same* budget as the monolithic emit (same safepoint charges), and
/// returns the same value when it doesn't trap — across a budget sweep straddling the trap threshold.
#[test]
fn split_fuel_trap_parity_with_monolithic() {
    let m = parse(LOOP_SUM);
    let mono = compile_module_with(&m, false).expect("monolithic emits");
    let nblocks = m.funcs[0].blocks.len();
    for &n in &[0i64, 1, 3, 7] {
        for budget in 0..=(n + 4) {
            let want = run_fuel(&mono, &[n], budget);
            for k in 1..=nblocks {
                let split = compile_split_fn(&m, 0, k, false).expect("split emits");
                assert_eq!(
                    run_fuel(&split, &[n], budget),
                    want,
                    "fuel parity k={k} n={n} budget={budget}"
                );
            }
        }
    }
}

/// #1120 Slice 2a — a **multi-function** guest: func 0 loops calling helper func 1 each iteration; the
/// helper is itself multi-block (a branch). Splitting either function must stay correct, proving
/// cross-function `Call`s work in both directions (a call *out of* a split function's group body, and a
/// call *into* a split function via its wrapper).
const CALLER_AND_HELPER: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (vn: i64) {
  vacc = i64.const 0
  br 1(vn, vacc)
}
block 1 (vi: i64, vacc: i64) {
  vz = i64.const 0
  vcmp = i64.eq vi vz
  br_if vcmp 2(vacc) 3(vi, vacc)
}
block 2 (vr: i64) {
  return vr
}
block 3 (vi3: i64, vacc3: i64) {
  vd = call 1 (vi3)
  vsum = i64.add vacc3 vd
  vone = i64.const 1
  vim1 = i64.sub vi3 vone
  br 1(vim1, vsum)
}
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vten = i64.const 10
  vgt = i64.gt_s vx vten
  br_if vgt 1(vx) 2(vx)
}
block 1 (va: i64) {
  vtwo = i64.const 2
  vr = i64.mul va vtwo
  return vr
}
block 2 (vb: i64) {
  vc = i64.const 100
  vr = i64.add vb vc
  return vr
}
}
"#;

/// Split the **caller** (func 0, whose group body holds the `call 1`): the cross-function call emits as a
/// direct wasm call to the monolithic helper.
#[test]
fn split_caller_of_helper_matches_interp() {
    assert_split_parity_fn(
        CALLER_AND_HELPER,
        0,
        &[&[0], &[1], &[2], &[5], &[12], &[100]],
    );
}

/// Split the **callee** (func 1, the helper): func 0 calls it via its wrapper, which marshals params and
/// tail-calls the helper's groups.
#[test]
fn split_helper_callee_matches_interp() {
    assert_split_parity_fn(
        CALLER_AND_HELPER,
        1,
        &[&[0], &[1], &[2], &[5], &[12], &[100]],
    );
}

/// #1120 Slice 3 — generate a function that threads `width` i64 values through a chain of `nblocks`
/// blocks, so every inter-block edge carries `width` block params (`width` scratch slots). `param 0` is a
/// data-dependent accumulator (each block folds a ballast value into it); params `1..width` are ballast
/// threaded unchanged, purely to fatten the boundary. `f0(vn) = a well-defined function of vn` the
/// interpreter oracle computes independently. This is the shape the intra-function split's group-edge
/// marshalling must carry — and with `width` > 64 it exceeds the old cross-tier scratch cap, so it is the
/// case Slice 3's dedicated group-edge scratch (256 slots) unlocks.
fn wide_thread_fn(width: usize, nblocks: usize) -> String {
    assert!(width >= 2 && nblocks >= 3);
    let mut s = String::from("memory 16\nfunc (i64) -> (i64) {\n");
    // block 0: acc0 = vn; ballast c0_k = const; br 1(vn, c0_1..c0_{width-1})
    s.push_str("block 0 (vn: i64) {\n");
    let mut a0 = vec!["vn".to_string()];
    for k in 1..width {
        s.push_str(&format!("  c0_{k} = i64.const {}\n", (k as i64) * 7 + 1));
        a0.push(format!("c0_{k}"));
    }
    s.push_str(&format!("  br 1({})\n}}\n", a0.join(", ")));
    // middle blocks 1..nblocks-1: fold one ballast into the accumulator, re-thread all width params.
    for b in 1..nblocks - 1 {
        let decl: Vec<String> = (0..width).map(|i| format!("p{b}_{i}: i64")).collect();
        s.push_str(&format!("block {b} ({}) {{\n", decl.join(", ")));
        let pick = 1 + (b % (width - 1));
        s.push_str(&format!("  acc{b} = i64.add p{b}_0 p{b}_{pick}\n"));
        let mut nexta = vec![format!("acc{b}")];
        nexta.extend((1..width).map(|i| format!("p{b}_{i}")));
        s.push_str(&format!("  br {}({})\n}}\n", b + 1, nexta.join(", ")));
    }
    // final block: sum every param, return.
    let b = nblocks - 1;
    let decl: Vec<String> = (0..width).map(|i| format!("q{i}: i64")).collect();
    s.push_str(&format!("block {b} ({}) {{\n", decl.join(", ")));
    s.push_str("  s1 = i64.add q0 q1\n");
    for i in 2..width {
        s.push_str(&format!("  s{i} = i64.add s{} q{i}\n", i - 1));
    }
    s.push_str(&format!("  return s{}\n}}\n}}\n", width - 1));
    s
}

/// #1120 Slice 3 — a function with **80-slot block params** (> the old 64-slot cross-tier cap) splits at
/// every K and matches the interpreter oracle. Before Slice 3's dedicated group-edge scratch this declined
/// (`plan_fn_split` bailed on any entry block over 64 slots); now the group edge marshals up to 256 slots.
#[test]
fn split_wide_block_params_matches_interp() {
    let src = wide_thread_fn(80, 6);
    assert_split_parity(&src, &[&[0], &[1], &[7], &[100], &[-3]]);
}

/// #1120 Slice 3 — the group-edge scratch is 256 slots; a function whose boundary blocks exceed that still
/// declines **gracefully** (an `Unsupported` error, never a miscompile). 300-slot blocks, cut so a boundary
/// lands on one.
#[test]
fn split_over_scratch_declines_gracefully() {
    let m = parse(&wide_thread_fn(300, 4));
    assert!(
        compile_split_fn(&m, 0, 4, false).is_err(),
        "300-slot boundary blocks must exceed the 256-slot group-edge scratch and decline"
    );
}

#[test]
fn split_loop_sum_matches_interp() {
    assert_split_parity(
        LOOP_SUM,
        &[&[0], &[1], &[2], &[3], &[5], &[10], &[100], &[1000]],
    );
}

#[test]
fn split_br_table_matches_interp() {
    assert_split_parity(
        BR_TABLE,
        &[
            &[0, 7],
            &[1, 7],
            &[2, 7],
            &[3, 7],
            &[9, 7],
            &[0, 0],
            &[2, 100],
        ],
    );
}

#[test]
fn split_mem_loop_matches_interp() {
    assert_split_parity(MEM_LOOP, &[&[0], &[1], &[4], &[10], &[50]]);
}
