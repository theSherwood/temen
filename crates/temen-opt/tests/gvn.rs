//! Spec for global value numbering / CSE with cross-block threading (OPT.md Phase 2). These are the
//! redundancies `merge_blocks` + `local_cse` cannot reach — recomputations at **multi-predecessor
//! joins**, where GVN's value-number congruence proves the join's fresh parameters equal the original
//! operands. Asserts (1) `optimize_module` preserves behavior on the reference interpreter, (2) the
//! threaded output re-verifies, and (3) GVN actually fired (the redundant computation is gone).

use temen_interp::{Trap, Value};
use temen_ir::{BinOp, Func, Inst, IntTy, LoadOp, Memory, Module, Terminator, ValType};
use temen_opt::{optimize_module, optimize_module_with, OptConfig};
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

fn check_equiv(orig: &Module, argsets: &[Vec<Value>]) -> Module {
    verify_module(orig).expect("original verifies");
    let opt = optimize_module(orig);
    verify_module(&opt).expect("optimized (threaded) re-verifies");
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

fn argsets() -> Vec<Vec<Value>> {
    vec![
        vec![Value::I32(0), Value::I32(0)],
        vec![Value::I32(1), Value::I32(0)], // cond true
        vec![Value::I32(0), Value::I32(9)], // cond false
        vec![Value::I32(7), Value::I32(-3)],
        vec![Value::I32(i32::MAX), Value::I32(1)], // wrapping
    ]
}

#[test]
fn diamond_join_redundancy_eliminated() {
    // b0(a,b): v2 = a+b ; if a { b1(a,b) } else { b2(a,b) }.  b1/b2 forward to b3.
    // b3(x,y): w = x+y  — congruent to a+b, but x,y are fresh params so only GVN can prove it.
    // b3 has two predecessors, so merge_blocks cannot fuse it.
    let mut f = Func::new(vec![ValType::I32, ValType::I32], vec![ValType::I32]);
    let t0 = f.br_if(0, 1, &[0, 1], 2, &[0, 1]);
    f.push_block(0, &[ValType::I32, ValType::I32], &[add(0, 1)], t0);
    let t1 = f.br(3, &[0, 1]);
    f.push_block(0, &[ValType::I32, ValType::I32], &[], t1);
    let t2 = f.br(3, &[0, 1]);
    f.push_block(0, &[ValType::I32, ValType::I32], &[], t2);
    let t3 = f.ret(&[2]);
    f.push_block(0, &[ValType::I32, ValType::I32], &[add(0, 1)], t3);
    let m = module(f);
    assert_eq!(count(&m, |i| matches!(i, Inst::IntBin { .. })), 2);
    let opt = check_equiv(&m, &argsets());
    // GVN proved w == a+b and threaded the b0 value to b3; the recomputation is gone.
    assert_eq!(
        count(&opt, |i| matches!(i, Inst::IntBin { .. })),
        1,
        "the join recomputation should be eliminated by GVN"
    );
}

#[test]
fn join_recomputation_of_a_derived_expression() {
    // A two-level expression recomputed at a join: b0 computes (a+b) then (a+b)+a; the join recomputes
    // the same, threaded across the diamond. Behavior must be identical and the duplicates gone.
    let mut f = Func::new(vec![ValType::I32, ValType::I32], vec![ValType::I32]);
    let t0 = f.br_if(1, 1, &[0, 1], 2, &[0, 1]);
    f.push_block(
        0,
        &[ValType::I32, ValType::I32],
        &[add(0, 1), add(2, 0)],
        t0,
    );
    let t1 = f.br(3, &[0, 1]);
    f.push_block(0, &[ValType::I32, ValType::I32], &[], t1);
    let t2 = f.br(3, &[0, 1]);
    f.push_block(0, &[ValType::I32, ValType::I32], &[], t2);
    let t3 = f.ret(&[3]);
    f.push_block(
        0,
        &[ValType::I32, ValType::I32],
        &[add(0, 1), add(2, 0)],
        t3,
    );
    let m = module(f);
    assert_eq!(count(&m, |i| matches!(i, Inst::IntBin { .. })), 4);
    let opt = check_equiv(&m, &argsets());
    // Both recomputations in the join collapse to the b0 values.
    assert_eq!(
        count(&opt, |i| matches!(i, Inst::IntBin { .. })),
        2,
        "both join recomputations should be eliminated"
    );
}

fn count_params(m: &Module) -> usize {
    m.funcs
        .iter()
        .flat_map(|f| f.blocks.iter())
        .map(|b| b.params.len())
        .sum()
}

#[test]
fn a_redundant_constant_is_not_threaded() {
    // b0(a): k=5; s=a+5; if a { b1(a) } else { b2(a) }.  b1/b2 forward to b3.
    // b3(x): k'=5; return x+5.  k' is congruent to b0's k=5 and b0 dominates b3, so *plain* GVN would
    // thread b0's constant into b3 (adding a block parameter on every edge between). But a constant is
    // free to rematerialize — threading it is pure overhead — so GVN leaves it local: no new params.
    let mut f = Func::new(vec![ValType::I32], vec![ValType::I32]);
    let t0 = f.br_if(0, 1, &[0], 2, &[0]);
    f.push_block(0, &[ValType::I32], &[Inst::ConstI32(5), add(0, 1)], t0);
    let t1 = f.br(3, &[0]);
    f.push_block(0, &[ValType::I32], &[], t1);
    let t2 = f.br(3, &[0]);
    f.push_block(0, &[ValType::I32], &[], t2);
    let t3 = f.ret(&[2]);
    f.push_block(0, &[ValType::I32], &[Inst::ConstI32(5), add(0, 1)], t3);
    let m = module(f);
    let before = count_params(&m);
    let gvn_only = optimize_module_with(
        &m,
        &OptConfig {
            gvn: true,
            ..OptConfig::none()
        },
    );
    verify_module(&gvn_only).expect("gvn-only re-verifies");
    for a in [0i32, 1, -7, 100] {
        assert_eq!(run(&m, &[Value::I32(a)]), run(&gvn_only, &[Value::I32(a)]));
    }
    assert!(
        count_params(&gvn_only) <= before,
        "GVN threaded a constant (params grew {before} -> {}) — constants must stay local",
        count_params(&gvn_only)
    );
}

#[test]
fn a_dispatch_loop_is_de_relooped() {
    // A hand-built *relooped* loop: an empty dispatch block (`block1`) whose `br_table` switches on a
    // dispatch parameter that every predecessor supplies as a **local constant** — exactly the shape
    // LLVM's relooper emits for irreducible control flow. `jump_thread` can resolve each edge and drop
    // the dispatch (recovering the TEMEN-legal irreducible CFG) — but *only* if GVN hasn't first threaded
    // those dispatch constants into parameters. With GVN leaving constants local, the full pipeline
    // de-reloops: no `br_table` survives, and behavior is unchanged.
    let mut f = Func::new(vec![ValType::I32], vec![ValType::I32]);
    let t0 = f.br(1, &[0, 1, 2, 3]);
    f.push_block(
        0,
        &[ValType::I32],
        &[Inst::ConstI32(0), Inst::ConstI32(0), Inst::ConstI32(0)],
        t0,
    );
    // block1: the dispatch — empty, br_table on `disp` (v3).
    let a0 = f.push_vals(&[0, 1, 2]);
    let a1 = f.push_vals(&[0, 1, 2]);
    let ad = f.push_vals(&[0, 1, 2]);
    let targets = f.push_edges(&[(2, a0), (3, a1)]);
    let t1 = Terminator::BrTable {
        idx: 3,
        targets,
        default: (3, ad),
    };
    f.push_block(
        0,
        &[ValType::I32, ValType::I32, ValType::I32, ValType::I32],
        &[],
        t1,
    );
    // block2 (state A): if i<n do work (-> block4) else exit (-> block5).
    let t2 = f.br_if(3, 4, &[0, 1, 2], 5, &[1]);
    f.push_block(
        0,
        &[ValType::I32, ValType::I32, ValType::I32],
        &[Inst::IntCmp {
            ty: IntTy::I32,
            op: temen_ir::CmpOp::LtS,
            a: 2,
            b: 0,
        }],
        t2,
    );
    // block3 (state B): acc+=2, i++, dispatch back to state A (disp=0, a local const).
    let t3 = f.br(1, &[0, 4, 6, 7]);
    f.push_block(
        0,
        &[ValType::I32, ValType::I32, ValType::I32],
        &[
            Inst::ConstI32(2),
            add(1, 3), // acc+2
            Inst::ConstI32(1),
            add(2, 5),         // i+1
            Inst::ConstI32(0), // disp=0
        ],
        t3,
    );
    // block4 (state A work): acc+=i, i++, dispatch to state B (disp=1, a local const).
    let t4 = f.br(1, &[0, 3, 5, 6]);
    f.push_block(
        0,
        &[ValType::I32, ValType::I32, ValType::I32],
        &[
            add(1, 2), // acc+i
            Inst::ConstI32(1),
            add(2, 4),         // i+1
            Inst::ConstI32(1), // disp=1
        ],
        t4,
    );
    // block5: exit.
    let t5 = f.ret(&[0]);
    f.push_block(0, &[ValType::I32], &[], t5);
    let m = module(f);
    assert_eq!(count(&m, |i| matches!(i, Inst::Load { .. })), 0, "sanity");
    assert!(
        m.funcs[0]
            .blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::BrTable { .. })),
        "precondition: the input has a dispatch br_table"
    );
    let args: Vec<Vec<Value>> = [0i32, 1, 2, 3, 6, 9]
        .iter()
        .map(|&n| vec![Value::I32(n)])
        .collect();
    let opt = check_equiv(&m, &args);
    assert!(
        !opt.funcs[0]
            .blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::BrTable { .. })),
        "the dispatch br_table must be threaded away (de-relooped)"
    );
}

#[test]
fn impure_loads_at_a_join_are_not_deduped_by_gvn() {
    // GVN's safety line: a load has a unique value number (it may trap / read changing memory), so GVN
    // never treats a join recomputation of a load as redundant, even when the address is congruent.
    // (The *cross-block load* pass — OPT.md Phase 4 — does soundly remove such a reload; that this
    // diamond is one is asserted at the end via the full pipeline.)
    let ld = |addr: u32| Inst::Load {
        op: LoadOp::I32,
        addr,
        offset: 0,
    };
    let mut f = Func::new(vec![ValType::I32, ValType::I64], vec![ValType::I32]);
    let t0 = f.br_if(0, 1, &[1], 2, &[1]);
    f.push_block(0, &[ValType::I32, ValType::I64], &[ld(1)], t0);
    let t1 = f.br(3, &[0]);
    f.push_block(0, &[ValType::I64], &[], t1);
    let t2 = f.br(3, &[0]);
    f.push_block(0, &[ValType::I64], &[], t2);
    let t3 = f.ret(&[1]);
    f.push_block(0, &[ValType::I64], &[ld(0)], t3);
    let m = module(f);
    let args = [
        vec![Value::I32(1), Value::I64(0)],
        vec![Value::I32(0), Value::I64(0)],
    ];
    // GVN alone (cross-block load elimination off) leaves both loads — its safety line.
    let gvn_only = optimize_module_with(
        &m,
        &OptConfig {
            gvn: true,
            load_elim: false,
            ..OptConfig::none()
        },
    );
    verify_module(&gvn_only).expect("gvn-only re-verifies");
    assert_eq!(
        count(&gvn_only, |i| matches!(i, Inst::Load { .. })),
        2,
        "GVN itself must not dedup impure loads"
    );
    // The full pipeline's cross-block load pass soundly removes the dominated join reload.
    let opt = check_equiv(&m, &args);
    assert_eq!(
        count(&opt, |i| matches!(i, Inst::Load { .. })),
        1,
        "load_elim removes the join reload the diamond makes redundant"
    );
}

// ---- randomized differential: branchy DAGs stress GVN congruence + threading ----

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn upto(&mut self, n: u32) -> u32 {
        (self.next() % n as u64) as u32
    }
}

/// A random **forward-only** CFG (a DAG — block `i` only branches to blocks `> i`, the last returns),
/// so it always terminates and there is no fuel divergence to confuse the differential. Every block
/// has `P` `i32` parameters and passes `P` `i32` args on each edge, so types trivially check.
/// Diamonds (two blocks targeting the same later block) arise naturally, exercising congruence and
/// the threading lowering. Instructions are pure, non-trapping `i32` arithmetic.
fn random_dag(rng: &mut Lcg, nparams: u32, nblocks: u32) -> Func {
    let p = nparams.max(1);
    let ops = [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::And,
        BinOp::Or,
        BinOp::Xor,
        BinOp::Shl,
    ];
    let mut f = Func::new(vec![ValType::I32; p as usize], vec![ValType::I32]);
    for b in 0..nblocks {
        let params = vec![ValType::I32; p as usize];
        let mut slots = p;
        let mut insts = Vec::new();
        for _ in 0..rng.upto(4) {
            let a = rng.upto(slots);
            let b2 = rng.upto(slots);
            let op = ops[rng.upto(ops.len() as u32) as usize];
            insts.push(Inst::IntBin {
                ty: IntTy::I32,
                op,
                a,
                b: b2,
            });
            slots += 1;
        }
        let arg = |rng: &mut Lcg| rng.upto(slots);
        let mkargs = |rng: &mut Lcg| (0..p).map(|_| arg(rng)).collect::<Vec<_>>();
        let term = if b + 1 >= nblocks {
            let r = arg(rng);
            f.ret(&[r])
        } else {
            let remaining = nblocks - (b + 1);
            match rng.upto(3) {
                0 => {
                    let target = b + 1 + rng.upto(remaining);
                    let args = mkargs(rng);
                    f.br(target, &args)
                }
                _ => {
                    let t = b + 1 + rng.upto(remaining);
                    let e = b + 1 + rng.upto(remaining);
                    let c = arg(rng);
                    let ta = mkargs(rng);
                    let ea = mkargs(rng);
                    f.br_if(c, t, &ta, e, &ea)
                }
            }
        };
        f.push_block(0, &params, &insts, term);
    }
    f
}

#[test]
fn randomized_branchy_dags_preserve_behavior() {
    let mut rng = Lcg(0xc0ff_ee12_3456_789a);
    let mut fired = 0usize;
    for _ in 0..600 {
        let nparams = 1 + rng.upto(3);
        let nblocks = 2 + rng.upto(6);
        let f = random_dag(&mut rng, nparams, nblocks);
        let m = module(f);
        if verify_module(&m).is_err() {
            continue; // skip any that don't verify (should be rare/none by construction)
        }
        let before = count(&m, |i| matches!(i, Inst::IntBin { .. }));
        let args: Vec<Value> = (0..nparams)
            .map(|k| Value::I32((rng.next() as i32) ^ k as i32))
            .collect();
        let opt = optimize_module(&m);
        verify_module(&opt).expect("optimized (threaded) module must re-verify");
        assert_eq!(
            run(&m, &args),
            run(&opt, &args),
            "GVN/optimize changed behavior on a random DAG"
        );
        if count(&opt, |i| matches!(i, Inst::IntBin { .. })) < before {
            fired += 1;
        }
    }
    // Sanity: across 600 random branchy modules, the optimizer eliminated arithmetic in a good share
    // (confirms the pipeline — including GVN — is actually doing work, not vacuously passing).
    assert!(
        fired > 50,
        "expected the optimizer to fire on many DAGs, only {fired}"
    );
}

#[test]
fn diamond_join_redundant_wide_mul_and_wide_add_sub_eliminated_3543() {
    // b0(c, a, b): compute WideMul(a, b) and WideAddSub(a, b, a, b); branch on c to b1/b2 -> b3.
    // b3(x, y): recompute WideMul(y, x) and WideAddSub(y, x, x, y) (commuted).
    // GVN must prove congruence across the diamond and thread both results, eliminating duplicates.
    let mut f = Func::new(
        vec![ValType::I32, ValType::I64, ValType::I64],
        vec![ValType::I64],
    );
    let t0 = f.br_if(0, 1, &[1, 2], 2, &[1, 2]);
    f.push_block(
        0,
        &[ValType::I32, ValType::I64, ValType::I64],
        &[
            Inst::WideMul {
                signed: true,
                a: 1,
                b: 2,
            }, // v3, v4
            Inst::WideAddSub {
                sub: false,
                a_lo: 3,
                a_hi: 4,
                b_lo: 1,
                b_hi: 2,
            }, // v5, v6
        ],
        t0,
    );
    let t1 = f.br(3, &[0, 1]);
    f.push_block(0, &[ValType::I64, ValType::I64], &[], t1);
    let t2 = f.br(3, &[0, 1]);
    f.push_block(0, &[ValType::I64, ValType::I64], &[], t2);
    let t3 = f.ret(&[6]);
    f.push_block(
        0,
        &[ValType::I64, ValType::I64],
        &[
            Inst::WideMul {
                signed: true,
                a: 1,
                b: 0,
            }, // v2, v3 (commuted congruent)
            Inst::WideAddSub {
                sub: false,
                a_lo: 0,
                a_hi: 1,
                b_lo: 2,
                b_hi: 3,
            }, // v4, v5 (commuted congruent)
            Inst::IntBin {
                ty: IntTy::I64,
                op: BinOp::Xor,
                a: 4,
                b: 5,
            }, // v6
        ],
        t3,
    );
    let m = module(f);
    assert_eq!(count(&m, |i| matches!(i, Inst::WideMul { .. })), 2);
    assert_eq!(count(&m, |i| matches!(i, Inst::WideAddSub { .. })), 2);
    let opt = check_equiv(
        &m,
        &[
            vec![Value::I32(0), Value::I64(i64::MIN), Value::I64(-1)],
            vec![Value::I32(1), Value::I64(i64::MAX), Value::I64(19)],
            vec![
                Value::I32(1),
                Value::I64(-7),
                Value::I64(0x1234_5678_9abc_def0),
            ],
        ],
    );
    assert_eq!(
        count(&opt, |i| matches!(i, Inst::WideMul { .. })),
        1,
        "join WideMul recomputation must be eliminated by GVN"
    );
    assert_eq!(
        count(&opt, |i| matches!(i, Inst::WideAddSub { .. })),
        1,
        "join WideAddSub recomputation must be eliminated by GVN"
    );
}
