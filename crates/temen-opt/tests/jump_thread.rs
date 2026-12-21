//! Spec for jump threading (OPT.md Phase 2). A branch that computes a flag and, through an empty
//! forwarder block, immediately re-tests that flag — the *correlated-branch* pattern SCCP cannot
//! catch, since the forwarder's selector parameter is a different constant on each incoming edge —
//! must (1) still produce identical results on the reference interpreter, and (2) have the empty
//! forwarder eliminated (the edge threaded straight to the resolved target).

use temen_interp::{Trap, Value};
use temen_ir::{BinOp, Block, CmpOp, Func, Inst, IntTy, Module, Terminator, ValType};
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
        memory: None,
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

/// A block that is empty (no instructions) and ends in a conditional branch on one of its own
/// parameters — the forwarder jump threading targets.
fn is_empty_conditional_forwarder(b: &Block) -> bool {
    b.insts.is_empty() && matches!(b.term, Terminator::BrIf { .. } | Terminator::BrTable { .. })
}

/// `f(x)`:
///   b0(x):  z = (x == 5); flag = z ? 1 : 0; br_if z, b1(x, 1), b1(x, 0)
///   b1(x', flag): br_if flag, b2(x'), b3(x')          // empty forwarder; SCCP sees flag = ⊥
///   b2(y): return y + 100
///   b3(y): return y + 200
/// So x == 5 → 105, otherwise x + 200. The flag passed into b1 is a *distinct* constant on each
/// edge, so SCCP's meet is not constant — only threading resolves b1's branch per edge.
fn correlated_branch() -> Module {
    let mut f = Func::new(vec![ValType::I32], vec![ValType::I32]);
    let t0 = f.br_if(2, 1, &[0, 3], 1, &[0, 4]);
    f.push_block(
        0,
        &[ValType::I32],
        &[
            Inst::ConstI32(5), // v1
            Inst::IntCmp {
                ty: IntTy::I32,
                op: CmpOp::Eq,
                a: 0,
                b: 1,
            }, // v2 = (x == 5)
            Inst::ConstI32(1), // v3
            Inst::ConstI32(0), // v4
        ],
        t0,
    );
    let t1 = f.br_if(1, 2, &[0], 3, &[0]);
    f.push_block(0, &[ValType::I32, ValType::I32], &[], t1);
    let t2 = f.ret(&[2]);
    f.push_block(
        0,
        &[ValType::I32],
        &[
            Inst::ConstI32(100), // v1
            Inst::IntBin {
                ty: IntTy::I32,
                op: BinOp::Add,
                a: 0,
                b: 1,
            }, // v2
        ],
        t2,
    );
    let t3 = f.ret(&[2]);
    f.push_block(
        0,
        &[ValType::I32],
        &[
            Inst::ConstI32(200), // v1
            Inst::IntBin {
                ty: IntTy::I32,
                op: BinOp::Add,
                a: 0,
                b: 1,
            }, // v2
        ],
        t3,
    );
    module(f)
}

#[test]
fn correlated_branch_is_threaded_through_the_forwarder() {
    let m = correlated_branch();
    verify_module(&m).expect("verifies");
    assert!(
        m.funcs[0].blocks.iter().any(is_empty_conditional_forwarder),
        "precondition: the module starts with an empty conditional forwarder (b1)"
    );

    let opt = optimize_module(&m);
    verify_module(&opt).expect("optimized (threaded) re-verifies");

    // Behavior is preserved on the reference interpreter across both branch outcomes.
    for x in [-3i32, 0, 4, 5, 6, 100] {
        let args = [Value::I32(x)];
        assert_eq!(run(&m, &args), run(&opt, &args), "divergence at x={x}");
    }

    // The forwarder is gone: threading redirected b0's edges straight to b2 / b3, leaving b1 with no
    // predecessors, and the cleanup pruned it.
    assert!(
        !opt.funcs[0]
            .blocks
            .iter()
            .any(is_empty_conditional_forwarder),
        "jump threading should eliminate the empty conditional forwarder"
    );
    assert!(
        opt.funcs[0].blocks.len() < m.funcs[0].blocks.len(),
        "threading + prune should drop the forwarder block"
    );
}
