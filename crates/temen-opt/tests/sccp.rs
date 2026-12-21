//! Differential + structural spec for SCCP (OPT.md Phase 2). Each case is built so the constant is
//! only discoverable *across* blocks — a join value constant on multiple predecessors, a branch
//! whose selector is a cross-block-constant parameter, a loop-invariant constant — i.e. exactly what
//! the per-block passes cannot fold. We assert (1) `optimize_module` preserves behavior on the
//! reference interpreter (results + traps) and (2) SCCP actually fired (the arithmetic/branch it
//! targets is gone).

use temen_interp::{Trap, Value};
use temen_ir::{BinOp, Func, Inst, IntTy, Memory, Module, ValType};
use temen_opt::optimize_module;
use temen_verify::verify_module;

fn module(f: Func) -> Module {
    crate::flat(Module {
        data_ptrs: Vec::new(),
        data_funcrefs: Vec::new(),
        data_funcref_slots: Vec::new(),
        tls: Vec::new(),
        types: vec![],
        funcs: vec![f],
        memory: Some(Memory { size_log2: 16 }),
        data: vec![],
        imports: vec![],
        exports: vec![],
        data_exports: vec![],
        impl_exports: vec![],
        debug_info: None,
    })
}

fn run(m: &Module, args: &[Value]) -> Result<Vec<Value>, Trap> {
    let mut fuel = 1_000_000u64;
    temen_interp::run(m, 0, args, &mut fuel)
}

/// Verify original + optimized, then assert byte-identical behavior over all arg sets. Returns the
/// optimized module for structural follow-up assertions.
fn check_equiv(orig: &Module, argsets: &[Vec<Value>]) -> Module {
    verify_module(orig).expect("original verifies");
    let opt = optimize_module(orig);
    verify_module(&opt).expect("optimized re-verifies");
    for args in argsets {
        assert_eq!(
            run(orig, args),
            run(&opt, args),
            "behavioral divergence on args {args:?}"
        );
    }
    opt
}

fn count<F: Fn(&Inst) -> bool>(m: &Module, pred: F) -> usize {
    m.funcs
        .iter()
        .flat_map(|f| f.blocks.iter().flat_map(|b| f.insts_of(b).iter()))
        .filter(|i| pred(i))
        .count()
}

fn add(a: u32, b: u32) -> Inst {
    Inst::IntBin {
        ty: IntTy::I32,
        op: BinOp::Add,
        a,
        b,
    }
}

#[test]
fn constant_through_multi_pred_block_param() {
    // b0(a): both br_if arms pass const 5 to b1 → b1's param is 5 regardless of `a`. The block has
    // two predecessors, so merge/fold can't reach it; only SCCP's phi meet can.
    //   b1(x): return x + 10   → always 15.
    let mut f = Func::new(vec![ValType::I32], vec![ValType::I32]);
    let t0 = f.br_if(0, 1, &[1], 1, &[1]);
    f.push_block(0, &[ValType::I32], &[Inst::ConstI32(5)], t0);
    let t1 = f.ret(&[2]);
    f.push_block(0, &[ValType::I32], &[Inst::ConstI32(10), add(0, 1)], t1);
    let m = module(f);
    assert_eq!(count(&m, |i| matches!(i, Inst::IntBin { .. })), 1);
    let opt = check_equiv(
        &m,
        &[
            vec![Value::I32(0)],
            vec![Value::I32(1)],
            vec![Value::I32(-9)],
        ],
    );
    // SCCP proved x == 5, so x + 10 folded to 15 — no arithmetic survives.
    assert_eq!(count(&opt, |i| matches!(i, Inst::IntBin { .. })), 0);
    assert_eq!(run(&opt, &[Value::I32(42)]), Ok(vec![Value::I32(15)]));
}

#[test]
fn conditional_branch_resolved_by_cross_block_constant() {
    // b0(a): both arms pass const 1 to b3 → b3's selector param is 1 → the branch always takes b4.
    // b3 has two preds (can't merge), so only SCCP can resolve the branch and kill b5.
    let mut f = Func::new(vec![ValType::I32], vec![ValType::I32]);
    let t0 = f.br_if(0, 1, &[1], 1, &[1]);
    f.push_block(0, &[ValType::I32], &[Inst::ConstI32(1)], t0);
    let t1 = f.br_if(0, 2, &[], 3, &[]);
    f.push_block(0, &[ValType::I32], &[], t1);
    let t2 = f.ret(&[0]);
    f.push_block(0, &[], &[Inst::ConstI32(100)], t2);
    let t3 = f.ret(&[0]);
    f.push_block(0, &[], &[Inst::ConstI32(200)], t3);
    let m = module(f);
    assert_eq!(m.funcs[0].blocks.len(), 4);
    let opt = check_equiv(
        &m,
        &[
            vec![Value::I32(0)],
            vec![Value::I32(1)],
            vec![Value::I32(7)],
        ],
    );
    // b3 (the const 200 arm) is unreachable after SCCP → pruned; result is always 100.
    assert!(opt.funcs[0].blocks.len() < 4, "dead arm should be pruned");
    assert!(
        count(&opt, |i| matches!(i, Inst::ConstI32(200))) == 0,
        "the dead const 200 should be gone"
    );
    assert_eq!(run(&opt, &[Value::I32(3)]), Ok(vec![Value::I32(100)]));
}

#[test]
fn loop_invariant_constant_folds_inside_the_loop() {
    // b0(n): enter the loop with k = 7 (invariant) and i = n.
    // b1(k, i): d = k + k;  i2 = i - 1;  if i2 { loop back with (k, i2) } else { exit with d }.
    // b2(r): return r.  SCCP proves k == 7 around the back edge, so d = k + k folds to 14 — a fold
    // the per-block pass can't make (k is a parameter, unknown locally).
    let sub = |a: u32, b: u32| Inst::IntBin {
        ty: IntTy::I32,
        op: BinOp::Sub,
        a,
        b,
    };
    let mut f = Func::new(vec![ValType::I32], vec![ValType::I32]);
    let t0 = f.br(1, &[1, 0]);
    f.push_block(0, &[ValType::I32], &[Inst::ConstI32(7)], t0);
    let t1 = f.br_if(4, 1, &[0, 4], 2, &[2]);
    f.push_block(
        0,
        &[ValType::I32, ValType::I32],
        &[
            add(0, 0),         // v2 = k + k     (SCCP: 14)
            Inst::ConstI32(1), // v3 = 1
            sub(1, 3),         // v4 = i - 1
        ],
        t1,
    );
    let t2 = f.ret(&[0]);
    f.push_block(0, &[ValType::I32], &[], t2);
    let m = module(f);
    // n = 0 loops forever (i-1 never hits 0) → both original and optimized exhaust fuel identically;
    // n >= 1 terminates returning 14.
    let opt = check_equiv(
        &m,
        &[
            vec![Value::I32(1)],
            vec![Value::I32(2)],
            vec![Value::I32(5)],
            vec![Value::I32(0)],
        ],
    );
    // The loop-invariant `k + k` folded to the constant 14, so only the loop-decrement op survives
    // (`i - 1`, which reassociation normalizes to `i + (-1)`). Two integer ops → one.
    // (The decrement's `-1` is its immediate in the output, #2585.)
    assert_eq!(
        count(&opt, |i| matches!(
            i,
            Inst::IntBin { .. } | Inst::IntBinImm { .. }
        )),
        1,
        "loop-invariant k + k should fold, leaving only the loop decrement"
    );
    assert_eq!(run(&opt, &[Value::I32(3)]), Ok(vec![Value::I32(14)]));
}

#[test]
fn trapping_op_is_never_marked_constant() {
    // A cross-block-constant divisor of 0: SCCP must NOT fold `x / 0` (it would trap), so the
    // residual still traps identically. b0 passes const 0 to b1 on both arms.
    let mut f = Func::new(vec![ValType::I32], vec![ValType::I32]);
    let t0 = f.br_if(0, 1, &[2, 1], 1, &[2, 1]);
    f.push_block(
        0,
        &[ValType::I32],
        &[Inst::ConstI32(0), Inst::ConstI32(100)],
        t0,
    );
    let t1 = f.ret(&[2]);
    f.push_block(
        0,
        &[ValType::I32, ValType::I32],
        &[Inst::IntBin {
            ty: IntTy::I32,
            op: BinOp::DivS,
            a: 0,
            b: 1,
        }],
        t1,
    );
    let m = module(f);
    let opt = check_equiv(&m, &[vec![Value::I32(0)], vec![Value::I32(1)]]);
    // The div must survive (folding it would have changed a trap into a constant).
    assert_eq!(
        count(&opt, |i| matches!(
            i,
            Inst::IntBin {
                op: BinOp::DivS,
                ..
            } | Inst::IntBinImm {
                op: BinOp::DivS,
                ..
            }
        )),
        1,
        "a trapping div-by-zero must not be folded away"
    );
    assert!(run(&opt, &[Value::I32(0)]).is_err(), "still traps");
}
