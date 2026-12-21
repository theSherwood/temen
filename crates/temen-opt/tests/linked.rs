//! Spec for the whole-program passes a linker runs (#2147). [`Module::raise`] numbers each function's
//! blocks in reverse postorder, so the only branch to an equal-or-earlier block is a loop's back
//! edge — the branch every engine charges fuel on (INVARIANTS #9). The inliner's one-pass driver
//! inlines what its splices bring in, and stops at its size limit. [`optimize_linked`] runs the two
//! with a cleanup between them that folds no floats. Every transform is checked against the reference
//! interpreter: same results, output that re-verifies.

use temen_interp::Value;
use temen_ir::{
    BinOp, Block, CmpOp, DebugInfo, FBinOp, FloatTy, Func, FuncName, Inst, IntTy, Loc, Module,
    SsaLoc, Terminator, ValType, VarInfo, VarLoc,
};
use temen_opt::cfg::{successors, Cfg};
use temen_opt::interproc::{inline_calls, inline_calls_with, InlineLimits};
use temen_opt::{optimize_linked, LinkOpt, LINKED_SPEED_MAX_CALLEE, LINKED_SPEED_MAX_CALLER};
use temen_verify::verify_module;

/// Run `func` on the reference interpreter: its results and the fuel it burned.
fn run(m: &Module, func: u32, args: &[Value]) -> (Vec<Value>, u64) {
    let start = 1_000_000u64;
    let mut fuel = start;
    let out = temen_interp::run(m, func, args, &mut fuel).expect("runs");
    (out, start - fuel)
}

/// The branches in `f` to an equal-or-earlier block, `(from, to)`: where INVARIANTS #9 charges fuel.
fn index_back_edges(f: &Func) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for (b, blk) in f.blocks.iter().enumerate() {
        for t in successors(&blk.term) {
            if t <= b as u32 {
                out.push((b as u32, t));
            }
        }
    }
    out
}

/// Whether block `a` dominates block `b` in `f`.
fn dominates(f: &Func, a: u32, b: u32) -> bool {
    let idom = Cfg::new(&f.blocks).dominators();
    let mut at = Some(b);
    while let Some(x) = at {
        if x == a {
            return true;
        }
        at = idom[x as usize];
    }
    false
}

fn n_calls(m: &Module) -> usize {
    m.funcs
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i, Inst::Call { .. }))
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

fn sub(a: u32, b: u32) -> Inst {
    Inst::IntBin {
        ty: IntTy::I32,
        op: BinOp::Sub,
        a,
        b,
    }
}

fn cmp(op: CmpOp, a: u32, b: u32) -> Inst {
    Inst::IntCmp {
        ty: IntTy::I32,
        op,
        a,
        b,
    }
}

fn call(func: u32, args: Vec<u32>) -> Inst {
    Inst::Call {
        func,
        args: args.into(),
    }
}

fn func(params: usize, blocks: Vec<Block>) -> Func {
    Func {
        params: vec![ValType::I32; params],
        results: vec![ValType::I32],
        blocks,
    }
}

fn block(params: usize, insts: Vec<Inst>, term: Terminator) -> Block {
    Block {
        parent: 0,
        params: vec![ValType::I32; params],
        insts,
        term,
    }
}

fn br(target: u32, args: Vec<u32>) -> Terminator {
    Terminator::Br { target, args }
}

fn br_if(cond: u32, then: (u32, Vec<u32>), els: (u32, Vec<u32>)) -> Terminator {
    Terminator::BrIf {
        cond,
        then_blk: then.0,
        then_args: then.1,
        else_blk: els.0,
        else_args: els.1,
    }
}

fn module(funcs: Vec<Func>) -> Module {
    let m = crate::flat(Module {
        funcs,
        ..Default::default()
    });
    verify_module(&m).expect("input verifies");
    m
}

/// `pick(a) = a != 0 ? 10 : 20`, laid out the way leng lays out an `if`: the join block (1) before
/// the arms (2, 3) that branch to it.
fn early_join() -> Func {
    func(
        1,
        vec![
            // b0(a): a != 0 ? b2 : b3
            block(
                1,
                vec![Inst::ConstI32(0), cmp(CmpOp::Ne, 0, 1)],
                br_if(2, (2, vec![]), (3, vec![])),
            ),
            // b1(x): the join
            block(1, vec![], Terminator::Return(vec![0])),
            block(0, vec![Inst::ConstI32(10)], br(1, vec![0])),
            block(0, vec![Inst::ConstI32(20)], br(1, vec![0])),
        ],
    )
}

#[test]
fn an_early_join_moves_after_its_arms_and_stops_charging_fuel() {
    let m = module(vec![early_join()]);
    assert_eq!(
        index_back_edges(&m.funcs[0]),
        vec![(2, 1), (3, 1)],
        "both arms branch back to the early join"
    );
    let mut o = m.clone();
    o.raise();
    verify_module(&o).expect("ordered module verifies");
    assert!(
        index_back_edges(&o.funcs[0]).is_empty(),
        "an `if` has no loop, so no back edge"
    );
    assert_eq!(
        o.funcs[0].blocks[0].insts, m.funcs[0].blocks[0].insts,
        "the entry stays block 0"
    );
    for a in [0, 1, -5] {
        let (want, fuel_before) = run(&m, 0, &[Value::I32(a)]);
        let (got, fuel_after) = run(&o, 0, &[Value::I32(a)]);
        assert_eq!(got, want, "a={a}");
        assert_eq!(
            fuel_before - fuel_after,
            1,
            "a={a}: the arm's branch to the join no longer charges a fuel"
        );
    }
}

/// `sum(n) = n + (n-1) + ... + 1`, with the loop's exit (1) placed before its header (2):
/// `b0(n): br b2(n, 0)` / `b1(acc): return acc` / `b2(i, acc): i != 0 ? b3(i, acc) : b1(acc)` /
/// `b3(i, acc): br b2(i-1, acc+i)`.
fn loop_with_early_exit() -> Func {
    func(
        1,
        vec![
            block(1, vec![Inst::ConstI32(0)], br(2, vec![0, 1])),
            block(1, vec![], Terminator::Return(vec![0])),
            block(
                2,
                vec![Inst::ConstI32(0), cmp(CmpOp::Ne, 0, 2)],
                br_if(3, (3, vec![0, 1]), (1, vec![1])),
            ),
            block(
                2,
                vec![Inst::ConstI32(1), sub(0, 2), add(1, 0)],
                br(2, vec![3, 4]),
            ),
        ],
    )
}

#[test]
fn a_loop_keeps_exactly_its_back_edge() {
    let m = module(vec![loop_with_early_exit()]);
    assert_eq!(
        index_back_edges(&m.funcs[0]),
        vec![(2, 1), (3, 2)],
        "the exit edge counts as a back edge, besides the latch"
    );
    let mut o = m.clone();
    o.raise();
    verify_module(&o).expect("ordered module verifies");
    let back = index_back_edges(&o.funcs[0]);
    assert_eq!(back.len(), 1, "only the latch is left: {back:?}");
    let (from, to) = back[0];
    assert!(
        dominates(&o.funcs[0], to, from),
        "the one back edge goes to the loop header"
    );
    for n in 0..6 {
        let (want, fuel_before) = run(&m, 0, &[Value::I32(n)]);
        let (got, fuel_after) = run(&o, 0, &[Value::I32(n)]);
        assert_eq!(got, want, "n={n}");
        assert_eq!(got, vec![Value::I32((1..=n).sum())], "n={n}");
        assert_eq!(
            fuel_before - fuel_after,
            1,
            "n={n}: leaving the loop no longer charges; every iteration still does"
        );
    }
}

#[test]
fn unreachable_blocks_are_dropped() {
    // b0(a): br b2(a) / b1: unreachable from the entry, br b2(7) / b2(x): return x
    let m = module(vec![func(
        1,
        vec![
            block(1, vec![], br(2, vec![0])),
            block(0, vec![Inst::ConstI32(7)], br(2, vec![0])),
            block(1, vec![], Terminator::Return(vec![0])),
        ],
    )]);
    let mut o = m.clone();
    o.raise();
    verify_module(&o).expect("ordered module verifies");
    let f = &o.funcs[0];
    assert_eq!(f.blocks.len(), 2, "the unreachable block is gone");
    assert_eq!(
        f.blocks[1].term,
        Terminator::Return(vec![0]),
        "the return block follows the entry"
    );
    assert_eq!(
        run(&o, 0, &[Value::I32(3)]).0,
        run(&m, 0, &[Value::I32(3)]).0
    );
}

#[test]
fn debug_positions_move_with_their_blocks() {
    let mut m = module(vec![early_join()]);
    let orig_fn_results: Vec<usize> = m.funcs.iter().map(|g| g.results.len()).collect();
    let orig_starts = m.funcs[0].block_val_starts(&orig_fn_results, &m.imports, &m.types);
    let loc = |block: u32, line: u32| Loc {
        func: 0,
        block,
        inst: 0,
        file: 0,
        line,
        col: 1,
    };
    m.debug_info = Some(DebugInfo {
        files: vec!["pick.nim".into()],
        locs: vec![loc(2, 10), loc(3, 20), loc(1, 30)],
        vars: vec![VarInfo {
            func: 0,
            name: "x".into(),
            ty: "int".into(),
            loc: VarLoc::SsaList(vec![SsaLoc {
                block: 1,
                inst: 0,
                value: orig_starts[1],
            }]),
            type_id: None,
            scope: None,
        }],
        ..Default::default()
    });
    let mut o = m.clone();
    o.raise();
    let f = &o.funcs[0];
    // Find each block by what it holds: the `10` arm, the `20` arm, the join.
    let at_const = |c: i32| {
        f.blocks
            .iter()
            .position(|b| b.insts == [Inst::ConstI32(c)])
            .unwrap() as u32
    };
    let ten = at_const(10);
    let twenty = at_const(20);
    let join = at_join(f);
    let fn_results: Vec<usize> = o.funcs.iter().map(|g| g.results.len()).collect();
    let starts = f.block_val_starts(&fn_results, &o.imports, &o.types);
    let d = o.debug_info.as_ref().expect("debug info kept");
    let lines: Vec<(u32, u32)> = d.locs.iter().map(|l| (l.block, l.line)).collect();
    assert_eq!(lines, vec![(ten, 10), (twenty, 20), (join, 30)]);
    assert_eq!(
        d.vars[0].loc,
        VarLoc::SsaList(vec![SsaLoc {
            block: join,
            inst: 0,
            value: starts[join as usize],
        }])
    );
}

/// The index of `f`'s join block (the one `return`).
fn at_join(f: &Func) -> u32 {
    f.blocks
        .iter()
        .position(|b| matches!(b.term, Terminator::Return(_)))
        .unwrap() as u32
}

/// `leaf(a) = a + 1 + 1 + …`, a one-block leaf of exactly `n` instructions.
fn leaf_of(n: usize) -> Func {
    let mut insts = vec![Inst::ConstI32(1)];
    for k in 1..n as u32 {
        // v1 = 1, v2 = v0 + v1, v3 = v2 + v1, …
        insts.push(add(if k == 1 { 0 } else { k }, 1));
    }
    let last = n as u32;
    func(1, vec![block(1, insts, Terminator::Return(vec![last]))])
}

fn entry_calling(callee: u32) -> Func {
    func(
        1,
        vec![block(
            1,
            vec![call(callee, vec![0])],
            Terminator::Return(vec![1]),
        )],
    )
}

#[test]
fn the_inliner_stops_at_its_size_limit() {
    let m = module(vec![entry_calling(1), leaf_of(7)]);
    let six = InlineLimits {
        max_callee: 6,
        budget: 1000,
        max_caller: usize::MAX,
    };
    let seven = InlineLimits {
        max_callee: 7,
        budget: 1000,
        max_caller: usize::MAX,
    };
    assert_eq!(
        n_calls(&inline_calls_with(&m, six)),
        1,
        "7 > 6: not inlined"
    );
    let inl = inline_calls_with(&m, seven);
    verify_module(&inl).expect("inlined module verifies");
    assert_eq!(n_calls(&inl), 0, "7 <= 7: inlined");
    assert_eq!(
        run(&inl, 0, &[Value::I32(5)]).0,
        run(&m, 0, &[Value::I32(5)]).0
    );
}

#[test]
fn a_splice_brings_its_calls_into_the_pass() {
    // entry(a) = f(a); f(a) = g(a) + 1; g(a) = a + 1. One pass inlines f, then the call to g that
    // f's body brought along.
    let f = func(
        1,
        vec![block(
            1,
            vec![call(2, vec![0]), Inst::ConstI32(1), add(1, 2)],
            Terminator::Return(vec![3]),
        )],
    );
    let m = module(vec![entry_calling(1), f, leaf_of(2)]);
    let inl = inline_calls(&m);
    verify_module(&inl).expect("inlined module verifies");
    assert_eq!(n_calls(&inl), 0);
    assert_eq!(
        run(&inl, 0, &[Value::I32(5)]).0,
        vec![Value::I32(7)],
        "g(5) + 1"
    );

    // entry(a) = add1(abs(a)): the call after the multi-block `abs` lands in the appended
    // continuation, which the pass reaches too.
    let abs = func(
        1,
        vec![
            block(
                1,
                vec![Inst::ConstI32(0), cmp(CmpOp::LtS, 0, 1)],
                br_if(2, (1, vec![0]), (2, vec![0])),
            ),
            block(
                1,
                vec![Inst::ConstI32(0), sub(1, 0)],
                Terminator::Return(vec![2]),
            ),
            block(1, vec![], Terminator::Return(vec![0])),
        ],
    );
    let entry = func(
        1,
        vec![block(
            1,
            vec![call(1, vec![0]), call(2, vec![1])],
            Terminator::Return(vec![2]),
        )],
    );
    let m = module(vec![entry, abs, leaf_of(2)]);
    let inl = inline_calls(&m);
    verify_module(&inl).expect("inlined module verifies");
    assert_eq!(n_calls(&inl), 0);
    for a in [-3, 0, 4] {
        assert_eq!(
            run(&inl, 0, &[Value::I32(a)]).0,
            vec![Value::I32(a.abs() + 1)]
        );
    }
}

#[test]
fn inlining_keeps_the_debug_info_that_still_holds() {
    let mut m = module(vec![entry_calling(1), leaf_of(2), leaf_of(3)]);
    let loc = |func: u32, line: u32| Loc {
        func,
        block: 0,
        inst: 0,
        file: 0,
        line,
        col: 1,
    };
    let name = |func: u32, name: &str| FuncName {
        func,
        name: name.into(),
    };
    m.debug_info = Some(DebugInfo {
        files: vec!["p.nim".into()],
        locs: vec![loc(0, 1), loc(1, 2), loc(2, 3)],
        func_names: vec![name(0, "main"), name(1, "inc"), name(2, "unused")],
        ..Default::default()
    });
    let inl = inline_calls(&m);
    assert_eq!(n_calls(&inl), 0);
    let d = inl.debug_info.as_ref().expect("debug info kept");
    assert_eq!(d.func_names.len(), 3, "no function was renumbered");
    let lines: Vec<u32> = d.locs.iter().map(|l| l.line).collect();
    assert_eq!(
        lines,
        vec![2, 3],
        "only the caller's positions went stale: the callee and the uncalled function keep theirs"
    );
}

#[test]
fn optimize_linked_inlines_tiny_callees_and_orders_blocks() {
    // `early_join` whose arms each call a 2-instruction leaf: both calls are inlined, and the join
    // moves after the arms that branch to it.
    let mut entry = early_join();
    for arm in [2usize, 3] {
        entry.blocks[arm].insts.push(call(1, vec![0]));
        entry.blocks[arm].term = br(1, vec![1]);
    }
    let m = module(vec![entry, leaf_of(2)]);
    let o = optimize_linked(&m, LinkOpt::Default);
    verify_module(&o).expect("linked output verifies");
    assert_eq!(n_calls(&o), 0, "the tiny leaf is inlined at both sites");
    assert!(
        index_back_edges(&o.funcs[0]).is_empty(),
        "no loop, no back edge"
    );
    for a in [0, 1] {
        let (want, fuel_before) = run(&m, 0, &[Value::I32(a)]);
        let (got, fuel_after) = run(&o, 0, &[Value::I32(a)]);
        assert_eq!(got, want, "a={a}");
        assert_eq!(
            fuel_before - fuel_after,
            2,
            "a={a}: neither the call's entry nor the branch to the join charges"
        );
    }
}

#[test]
fn optimize_linked_cleans_up_after_its_splices() {
    // entry(a) = abs(-5) + a. Inlining threads -5 into `abs`'s branch; the cleanup resolves the
    // branch, prunes the arm it never takes and merges what is left into one block.
    let abs = func(
        1,
        vec![
            block(
                1,
                vec![Inst::ConstI32(0), cmp(CmpOp::LtS, 0, 1)],
                br_if(2, (1, vec![0]), (2, vec![0])),
            ),
            block(
                1,
                vec![Inst::ConstI32(0), sub(1, 0)],
                Terminator::Return(vec![2]),
            ),
            block(1, vec![], Terminator::Return(vec![0])),
        ],
    );
    let entry = func(
        1,
        vec![block(
            1,
            vec![Inst::ConstI32(-5), call(1, vec![1]), add(2, 0)],
            Terminator::Return(vec![3]),
        )],
    );
    // The uncalled leaf makes the program big enough for the inline budget, half the program, to
    // cover the splice.
    let m = module(vec![entry, abs, leaf_of(8)]);
    let o = optimize_linked(&m, LinkOpt::Default);
    verify_module(&o).expect("linked output verifies");
    assert_eq!(n_calls(&o), 0, "abs is inlined");
    assert_eq!(
        o.funcs[0].blocks.len(),
        1,
        "the branch on a constant is gone"
    );
    for a in [-3, 0, 4] {
        assert_eq!(
            run(&o, 0, &[Value::I32(a)]).0,
            run(&m, 0, &[Value::I32(a)]).0,
            "a={a}"
        );
    }
}

#[test]
fn a_speed_link_inlines_callees_a_default_link_leaves() {
    // A 40-instruction leaf is past the default's limit and within a speed link's (#2816); one just
    // past a speed link's limit stays a call either way. The uncalled pad makes the program big
    // enough that a round's budget, half the program, is not what stops either.
    for (n, inlined) in [(40, true), (LINKED_SPEED_MAX_CALLEE + 1, false)] {
        let m = module(vec![entry_calling(1), leaf_of(n), leaf_of(400)]);
        let default = optimize_linked(&m, LinkOpt::Default);
        assert_eq!(n_calls(&default), 1, "n={n}: the default leaves the call");
        let speed = optimize_linked(&m, LinkOpt::Speed);
        verify_module(&speed).expect("a speed link verifies");
        assert_eq!(n_calls(&speed), usize::from(!inlined), "n={n}");
        for a in [0, 7, -3] {
            let want = run(&m, 0, &[Value::I32(a)]).0;
            assert_eq!(run(&speed, 0, &[Value::I32(a)]).0, want, "n={n}, a={a}");
        }
    }
}

#[test]
fn a_speed_link_inlines_the_smallest_callees_first() {
    // entry(a) = big(a) + small(a), with big's call first. One inlining round at a speed link's
    // limit spends its budget, half the program, on `big`, and then cannot afford `small`: on
    // nisaba's regex kernel that left the hot loop's helpers as calls. A speed link's rounds double
    // the limit from the default's, so `small` goes in before `big` is considered.
    let entry = func(
        1,
        vec![block(
            1,
            vec![call(1, vec![0]), call(2, vec![0]), add(1, 2)],
            Terminator::Return(vec![3]),
        )],
    );
    let m = module(vec![entry, leaf_of(80), leaf_of(10), leaf_of(75)]);
    let size: usize = m
        .funcs
        .iter()
        .flat_map(|f| &f.blocks)
        .map(|b| b.insts.len())
        .sum();
    let one_round = inline_calls_with(
        &m,
        InlineLimits {
            max_callee: LINKED_SPEED_MAX_CALLEE,
            budget: size / 2,
            max_caller: usize::MAX,
        },
    );
    assert_eq!(n_calls(&one_round), 1, "one round leaves `small` a call");
    let speed = optimize_linked(&m, LinkOpt::Speed);
    verify_module(&speed).expect("a speed link verifies");
    assert_eq!(n_calls(&speed), 0, "a speed link inlines both");
    for a in [0, 7, -3] {
        let want = run(&m, 0, &[Value::I32(a)]).0;
        assert_eq!(run(&speed, 0, &[Value::I32(a)]).0, want, "a={a}");
    }
}

/// `node(a) = callee(callee(a))` and five adds: seven instructions, two of them calls to `callee`.
fn node(callee: u32) -> Func {
    let mut insts = vec![call(callee, vec![0]), call(callee, vec![1])];
    for v in 2..7 {
        insts.push(add(v, 1));
    }
    func(1, vec![block(1, insts, Terminator::Return(vec![7]))])
}

/// `entry → n1 → … → n7 → leaf`, each node calling the next twice: a DAG of nine functions that
/// unfolds into a tree of 256 leaves.
fn dag() -> Module {
    let mut funcs: Vec<Func> = (0..8).map(|k| node(k + 1)).collect();
    funcs.push(leaf_of(8));
    module(funcs)
}

fn size(f: &Func) -> usize {
    f.blocks.iter().map(|b| b.insts.len()).sum()
}

#[test]
fn the_inliner_stops_growing_a_caller_at_its_limit() {
    // A splice is rescanned so its own calls inline too, so in index order the entry reaches n1
    // before n1's calls are inlined and copies the DAG's whole tree, 256 leaves, as far as the
    // budget goes. Under a speed link that grew two functions of unir's store unit to 494,265 and
    // 88,032 instructions (#2833). `max_caller` stops each caller at its limit instead.
    let m = dag();
    let limits = InlineLimits {
        max_callee: 96,
        budget: 1_000_000,
        max_caller: usize::MAX,
    };
    let unbounded = inline_calls_with(&m, limits);
    assert!(
        size(&unbounded.funcs[0]) > 3000,
        "the tree unfolds into the entry"
    );
    let bounded = inline_calls_with(
        &m,
        InlineLimits {
            max_caller: 300,
            ..limits
        },
    );
    verify_module(&bounded).expect("bounded output verifies");
    for (i, f) in bounded.funcs.iter().enumerate() {
        assert!(size(f) <= 300, "function {i} grew to {}", size(f));
    }
    for a in [0, 7, -3] {
        let want = run(&m, 0, &[Value::I32(a)]).0;
        assert_eq!(run(&bounded, 0, &[Value::I32(a)]).0, want, "a={a}");
    }
}

#[test]
fn a_speed_link_stops_growing_a_caller_at_its_limit() {
    // A caller of `n` instructions whose last is a call to a 40-instruction leaf, which a speed
    // link's rounds inline unless that takes the caller past `LINKED_SPEED_MAX_CALLER` (#2833).
    let caller = |n: usize| -> Func {
        let mut f = leaf_of(n - 1);
        let last = (n - 1) as u32;
        f.blocks[0].insts.push(call(1, vec![last]));
        f.blocks[0].term = Terminator::Return(vec![last + 1]);
        f
    };
    for (n, inlined) in [
        (LINKED_SPEED_MAX_CALLER - 100, true),
        (LINKED_SPEED_MAX_CALLER - 10, false),
    ] {
        let m = module(vec![caller(n), leaf_of(40)]);
        let speed = optimize_linked(&m, LinkOpt::Speed);
        verify_module(&speed).expect("a speed link verifies");
        assert_eq!(n_calls(&speed), usize::from(!inlined), "n={n}");
        assert!(size(&speed.funcs[0]) <= LINKED_SPEED_MAX_CALLER, "n={n}");
        let want = run(&m, 0, &[Value::I32(3)]).0;
        assert_eq!(run(&speed, 0, &[Value::I32(3)]).0, want, "n={n}");
    }
}

#[test]
fn optimize_linked_folds_no_floats() {
    // f() = (1.5 + 2.25, 2 + 3): the link folds the integer add and leaves the float add, because a
    // host linker and an in-guest one must produce the same module and a float fold need not.
    let f = Func {
        params: vec![],
        results: vec![ValType::F64, ValType::I32],
        blocks: vec![Block {
            parent: 0,
            params: vec![],
            insts: vec![
                Inst::ConstF64(1.5f64.to_bits()),
                Inst::ConstF64(2.25f64.to_bits()),
                Inst::FBin {
                    ty: FloatTy::F64,
                    op: FBinOp::Add,
                    a: 0,
                    b: 1,
                },
                Inst::ConstI32(2),
                Inst::ConstI32(3),
                add(3, 4),
            ],
            term: Terminator::Return(vec![2, 5]),
        }],
    };
    let m = module(vec![f]);
    let o = optimize_linked(&m, LinkOpt::Default);
    verify_module(&o).expect("linked output verifies");
    let insts = &o.funcs[0].blocks[0].insts;
    assert!(
        insts.iter().any(|i| matches!(i, Inst::FBin { .. })),
        "the float add stays: {insts:?}"
    );
    assert!(
        !insts.iter().any(|i| matches!(i, Inst::IntBin { .. })),
        "the integer add folds: {insts:?}"
    );
    assert_eq!(run(&o, 0, &[]).0, run(&m, 0, &[]).0);
}

#[test]
fn the_cleanup_drops_only_the_positions_it_made_stale() {
    // f0 folds `2 + 3`, so its positions go stale; nothing in f1 changes, so its stay.
    let folds = func(
        1,
        vec![block(
            1,
            vec![Inst::ConstI32(2), Inst::ConstI32(3), add(1, 2)],
            Terminator::Return(vec![3]),
        )],
    );
    // f1's position is its first add's: its constant becomes the add's immediate (#2585), which
    // moves the add to instruction 0.
    let mut m = module(vec![folds, leaf_of(3)]);
    let loc = |func: u32, inst: u32, line: u32| Loc {
        func,
        block: 0,
        inst,
        file: 0,
        line,
        col: 1,
    };
    m.debug_info = Some(DebugInfo {
        files: vec!["p.nim".into()],
        locs: vec![loc(0, 0, 1), loc(1, 1, 2)],
        ..Default::default()
    });
    let o = optimize_linked(&m, LinkOpt::Default);
    let d = o.debug_info.as_ref().expect("debug info kept");
    let lines: Vec<(u32, u32)> = d.locs.iter().map(|l| (l.inst, l.line)).collect();
    assert_eq!(lines, vec![(0, 2)], "only f0's position went stale");
}

#[test]
fn a_call_that_does_not_match_its_callee_stays_unverifiable() {
    // f1 calls f0 with three arguments where f0 takes two, as a linker finds when two units disagree
    // on a function's ABI (#2719): a C library passes the data-stack pointer to a callback that takes
    // none. The verifier refuses that call. Inlining it would bind the arguments by position, `1 + 2`,
    // and ship a module that verifies and computes something else.
    let callee = func(
        2,
        vec![block(2, vec![add(0, 1)], Terminator::Return(vec![2]))],
    );
    let caller = func(
        0,
        vec![block(
            0,
            vec![
                Inst::ConstI32(1),
                Inst::ConstI32(2),
                Inst::ConstI32(3),
                call(0, vec![0, 1, 2]),
            ],
            Terminator::Return(vec![3]),
        )],
    );
    let m = crate::flat(Module {
        funcs: vec![callee, caller],
        ..Default::default()
    });
    assert!(
        matches!(
            verify_module(&m),
            Err(temen_verify::VerifyError::CallArgCountMismatch { .. })
        ),
        "the input is the ill-typed call"
    );
    assert_eq!(n_calls(&inline_calls(&m)), 1, "the inliner leaves the call");
    assert!(
        matches!(
            verify_module(&optimize_linked(&m, LinkOpt::Default)),
            Err(temen_verify::VerifyError::CallArgCountMismatch { .. })
        ),
        "the linked program still fails to verify"
    );
}
