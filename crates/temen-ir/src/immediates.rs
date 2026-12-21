//! Immediate operands (#2585, #3496): an integer op whose operand is a dominating constant carries
//! the constant ([`Inst::IntBinImm`], [`Inst::IntCmpImm`]) instead of naming it, and the constant,
//! read by nothing else, goes. Fewer instructions to load, and fewer for the interpreters to run.
//!
//! Producers run [`Module::fold_immediates`] after [`Module::raise`]. Their own lowerings keep
//! emitting a constant and the register form. A pass that reasons about constants as values
//! (temen-opt's) reads the register form: [`Module::unfold_immediates`] gives it back.

use alloc::vec;
use alloc::vec::Vec;

use crate::{
    BlockIdx, DebugInfo, Func, Import, Inst, IntTy, Module, SsaLoc, TypeEntry, ValIdx, VarLoc,
};

/// Where [`Func::fold_immediates`] or [`Func::unfold_immediates`] moved a function's flat SSA
/// values and per-block instructions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Renumbered {
    /// Each old flat [`ValIdx`]'s new flat [`ValIdx`], or `None` for a deleted constant.
    values: Vec<Option<ValIdx>>,
    /// Per-block instruction index remapping.
    blocks: Vec<BlockInstMoves>,
}

#[derive(Clone, Debug, PartialEq)]
struct BlockInstMoves {
    /// Whether each old instruction was deleted.
    dead: Vec<bool>,
    /// The new index of each old instruction (that of the next kept one, for a deleted one), and of
    /// one past the last (the terminator).
    before: Vec<u32>,
}

impl BlockInstMoves {
    /// The new index of old instruction `i`, or `None` if it was deleted.
    fn inst(&self, i: u32) -> Option<u32> {
        match self.dead.get(i as usize) {
            Some(true) => None,
            _ => Some(self.from(i)),
        }
    }

    /// The new index of the first kept instruction at or after old instruction `i`.
    fn from(&self, i: u32) -> u32 {
        let last = self.before.len() - 1;
        match self.before.get(i as usize) {
            Some(&n) => n,
            None => self.before[last] + (i - last as u32),
        }
    }
}

impl Renumbered {
    /// Whether nothing moved.
    pub fn is_empty(&self) -> bool {
        (self.blocks.iter()).all(|b| b.before.iter().enumerate().all(|(i, &n)| n == i as u32))
    }

    /// The new flat index of old value `v`, or `None` if it was deleted.
    fn value(&self, v: ValIdx) -> Option<ValIdx> {
        match self.values.get(v as usize) {
            Some(&n) => n,
            None => Some(v),
        }
    }
}

impl Func {
    /// Fold each integer op's constant operand into the op ([`Inst::IntBinImm`],
    /// [`Inst::IntCmpImm`]), then delete the constants nothing reads any more. A constant on the
    /// left moves right where the op allows: a commutative op swaps its operands, and a compare
    /// swaps them and turns around ([`CmpOp::swapped`](crate::CmpOp::swapped)). A constant `keep`
    /// names stays (debug info's).
    ///
    /// Semantics-preserving: an immediate is the constant it replaces. The output verifies wherever
    /// the input did. `fn_results`, `imports`, and `types` count each instruction's results, as
    /// [`Inst::result_count`] does.
    pub fn fold_immediates(
        &mut self,
        fn_results: &[usize],
        imports: &[Import],
        types: &[TypeEntry],
        keep: impl Fn(BlockIdx, ValIdx) -> bool,
    ) -> Renumbered {
        // Each block's result count per instruction, and the flat ValIdx of each inst's first result.
        let mut counts: Vec<Vec<u32>> = Vec::with_capacity(self.blocks.len());
        let mut firsts: Vec<Vec<ValIdx>> = Vec::with_capacity(self.blocks.len());
        let mut cur: ValIdx = 0;
        for b in &self.blocks {
            cur += b.params.len() as ValIdx;
            let mut bc = Vec::with_capacity(b.insts.len());
            let mut bf = Vec::with_capacity(b.insts.len());
            for inst in self.insts_of(b) {
                let n = inst.result_count(fn_results, imports, types) as u32;
                bf.push(cur);
                bc.push(n);
                cur += n;
            }
            counts.push(bc);
            firsts.push(bf);
        }
        let total_vals = cur as usize;

        // Collect all integer constants across the function (flat ValIdx).
        let mut constant: Vec<Option<(IntTy, i64)>> = vec![None; total_vals];
        for (b, first) in self.blocks.iter().zip(&firsts) {
            for (inst, &v) in self.insts_of(b).iter().zip(first) {
                match *inst {
                    Inst::ConstI32(c) => constant[v as usize] = Some((IntTy::I32, i64::from(c))),
                    Inst::ConstI64(c) => constant[v as usize] = Some((IntTy::I64, c)),
                    _ => {}
                }
            }
        }
        let k = |v: ValIdx, ty: IntTy| match constant.get(v as usize) {
            Some(&Some((t, c))) if t == ty => Some(c),
            _ => None,
        };

        // Fold integer ops whose operand is a constant.
        for bi in 0..self.blocks.len() {
            let span = self.blocks[bi].insts;
            for inst in span.slice_mut(&mut self.insts) {
                *inst = match *inst {
                    Inst::IntBin { ty, op, a, b } => match (k(a, ty), k(b, ty)) {
                        (_, Some(imm)) => Inst::IntBinImm { ty, op, a, imm },
                        (Some(imm), None) if op.commutes() => Inst::IntBinImm { ty, op, a: b, imm },
                        _ => continue,
                    },
                    Inst::IntCmp { ty, op, a, b } => match (k(a, ty), k(b, ty)) {
                        (_, Some(imm)) => Inst::IntCmpImm { ty, op, a, imm },
                        (Some(imm), None) => Inst::IntCmpImm {
                            ty,
                            op: op.swapped(),
                            a: b,
                            imm,
                        },
                        _ => continue,
                    },
                    _ => continue,
                };
            }
        }

        // What is still read across all blocks.
        let mut read = vec![false; total_vals];
        let mut mark = |&v: &ValIdx| {
            if let Some(r) = read.get_mut(v as usize) {
                *r = true;
            }
        };
        for b in &self.blocks {
            for inst in self.insts_of(b) {
                inst.for_each_operand(&self.vals, &self.cap_calls, &mut mark);
            }
            b.term.for_each_operand(&self.vals, &self.edges, &mut mark);
        }

        // Delete constants nothing reads, and compute one flat renumbering table for the function.
        let mut values: Vec<Option<ValIdx>> = Vec::with_capacity(total_vals);
        let mut blocks = Vec::with_capacity(self.blocks.len());
        let mut next: ValIdx = 0;
        let mut any_dead = false;
        for bi in 0..self.blocks.len() {
            let b = self.blocks[bi];
            for _ in 0..b.params.len() {
                values.push(Some(next));
                next += 1;
            }
            let first = &firsts[bi];
            let bc = &counts[bi];
            let dead: Vec<bool> = (b.insts.slice(&self.insts).iter().zip(first))
                .map(|(inst, &v)| {
                    matches!(inst, Inst::ConstI32(_) | Inst::ConstI64(_))
                        && !read[v as usize]
                        && !keep(bi as BlockIdx, v)
                })
                .collect();
            let mut before = Vec::with_capacity(dead.len() + 1);
            let mut kept = 0u32;
            for (&d, &count) in dead.iter().zip(bc) {
                before.push(kept);
                for _ in 0..count {
                    values.push((!d).then_some(next));
                    next += !d as ValIdx;
                }
                kept += !d as u32;
            }
            before.push(kept);
            if dead.contains(&true) {
                any_dead = true;
                let lo = b.insts.start as usize;
                let mut write = lo;
                for (j, &d) in dead.iter().enumerate() {
                    if !d {
                        self.insts[write] = self.insts[lo + j];
                        write += 1;
                    }
                }
                self.blocks[bi].insts.len = (write - lo) as u32;
            }
            blocks.push(BlockInstMoves { dead, before });
        }

        if any_dead {
            let mut to = |v: &mut ValIdx| {
                if let Some(&Some(n)) = values.get(*v as usize) {
                    *v = n;
                }
            };
            for bi in 0..self.blocks.len() {
                let span = self.blocks[bi].insts;
                for i in span.range() {
                    self.insts[i].for_each_operand_mut(
                        &mut self.vals,
                        &mut self.cap_calls,
                        &mut to,
                    );
                }
                self.blocks[bi]
                    .term
                    .for_each_operand_mut(&mut self.vals, &self.edges, &mut to);
            }
        }

        Renumbered { values, blocks }
    }

    /// Undo [`Func::fold_immediates`]: each immediate op becomes the constant it carries, just
    /// before it, and the register form.
    pub fn unfold_immediates(
        &mut self,
        fn_results: &[usize],
        imports: &[Import],
        types: &[TypeEntry],
    ) -> Renumbered {
        let mut values: Vec<Option<ValIdx>> = Vec::new();
        let mut blocks = Vec::with_capacity(self.blocks.len());
        let mut next: ValIdx = 0;
        let old_insts = core::mem::take(&mut self.insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for bi in 0..self.blocks.len() {
            let b = self.blocks[bi];
            for _ in 0..b.params.len() {
                values.push(Some(next));
                next += 1;
            }
            let old_slice = b.insts.slice(&old_insts);
            let start = new_insts.len() as u32;
            let mut before = Vec::with_capacity(old_slice.len() + 1);
            for mut inst in old_slice.iter().copied() {
                let count = inst.result_count(fn_results, imports, types);
                inst.for_each_operand_mut(&mut self.vals, &mut self.cap_calls, &mut |v| {
                    if let Some(&Some(n)) = values.get(*v as usize) {
                        *v = n;
                    }
                });
                let inst = match inst {
                    Inst::IntBinImm { ty, op, a, imm } => {
                        new_insts.push(constant(ty, imm));
                        next += 1;
                        Inst::IntBin {
                            ty,
                            op,
                            a,
                            b: next - 1,
                        }
                    }
                    Inst::IntCmpImm { ty, op, a, imm } => {
                        new_insts.push(constant(ty, imm));
                        next += 1;
                        Inst::IntCmp {
                            ty,
                            op,
                            a,
                            b: next - 1,
                        }
                    }
                    other => other,
                };
                before.push((new_insts.len() as u32) - start);
                new_insts.push(inst);
                for _ in 0..count {
                    values.push(Some(next));
                    next += 1;
                }
            }
            let len = (new_insts.len() as u32) - start;
            before.push(len);
            self.blocks[bi].insts = crate::InstSpan { start, len };
            self.blocks[bi]
                .term
                .for_each_operand_mut(&mut self.vals, &self.edges, &mut |v| {
                    if let Some(&Some(n)) = values.get(*v as usize) {
                        *v = n;
                    }
                });
            blocks.push(BlockInstMoves {
                dead: vec![false; old_slice.len()],
                before,
            });
        }
        self.insts = new_insts;
        Renumbered { values, blocks }
    }
}

/// The constant an immediate of type `ty` stands for.
fn constant(ty: IntTy, imm: i64) -> Inst {
    match ty {
        IntTy::I32 => Inst::ConstI32(imm as i32),
        IntTy::I64 => Inst::ConstI64(imm),
    }
}

impl Module {
    /// [`Func::fold_immediates`] every function, keeping the constants debug info names a variable
    /// by, and re-point the debug info at where each function's instructions and values went.
    pub fn fold_immediates(&mut self) {
        let fn_results: Vec<usize> = self.funcs.iter().map(|f| f.results.len()).collect();
        let named = named_values(self.debug_info.as_ref(), self.funcs.len());
        let folded: Vec<Renumbered> = (self.funcs.iter_mut().zip(&named))
            .map(|(f, named)| {
                f.fold_immediates(&fn_results, &self.imports, &self.types, |b, v| {
                    named.holds(b, v)
                })
            })
            .collect();
        if let Some(di) = &mut self.debug_info {
            remap_debug(di, &folded);
        }
    }

    /// [`Func::unfold_immediates`] every function, and re-point the debug info at where each
    /// function's instructions and values went.
    pub fn unfold_immediates(&mut self) {
        let fn_results: Vec<usize> = self.funcs.iter().map(|f| f.results.len()).collect();
        let moved: Vec<Renumbered> = (self.funcs.iter_mut())
            .map(|f| f.unfold_immediates(&fn_results, &self.imports, &self.types))
            .collect();
        if let Some(di) = &mut self.debug_info {
            remap_debug(di, &moved);
        }
    }
}

/// The values a function's variables live in, per its debug info.
#[derive(Default)]
struct Named {
    /// `(block, value)` pairs, sorted.
    at: Vec<(BlockIdx, ValIdx)>,
    /// Flat values named anywhere ([`VarLoc::Ssa`]), sorted.
    everywhere: Vec<ValIdx>,
}

impl Named {
    fn holds(&self, b: BlockIdx, v: ValIdx) -> bool {
        self.at.binary_search(&(b, v)).is_ok() || self.everywhere.binary_search(&v).is_ok()
    }
}

/// Each of `funcs` functions' [`Named`] values.
fn named_values(di: Option<&DebugInfo>, funcs: usize) -> Vec<Named> {
    let mut named: Vec<Named> = (0..funcs).map(|_| Named::default()).collect();
    for var in di.iter().flat_map(|di| &di.vars) {
        let Some(n) = named.get_mut(var.func as usize) else {
            continue;
        };
        match &var.loc {
            VarLoc::Ssa { value } => n.everywhere.push(*value),
            VarLoc::SsaList(locs) | VarLoc::WindowVia { base: locs, .. } => {
                n.at.extend(locs.iter().map(|l| (l.block, l.value)));
            }
            _ => {}
        }
    }
    for n in &mut named {
        n.at.sort_unstable();
        n.everywhere.sort_unstable();
    }
    named
}

/// Re-point debug info at where [`Func::fold_immediates`] or [`Func::unfold_immediates`] moved each
/// function's instructions and values (`folded[func]`).
fn remap_debug(di: &mut DebugInfo, folded: &[Renumbered]) {
    let func_renum = |func: u32| folded.get(func as usize).filter(|f| !f.is_empty());
    di.locs.retain_mut(|l| {
        match func_renum(l.func)
            .and_then(|f| f.blocks.get(l.block as usize))
            .map(|b| b.inst(l.inst))
        {
            Some(Some(i)) => {
                l.inst = i;
                true
            }
            Some(None) => false,
            None => true,
        }
    });
    for var in &mut di.vars {
        let Some(f) = func_renum(var.func) else {
            continue;
        };
        let remap = |locs: &mut Vec<SsaLoc>| {
            for l in locs.iter_mut() {
                if let Some(b) = f.blocks.get(l.block as usize) {
                    l.inst = b.from(l.inst);
                }
                l.value = f.value(l.value).unwrap_or(l.value);
            }
        };
        match &mut var.loc {
            VarLoc::Ssa { value } => {
                if let Some(nv) = f.value(*value) {
                    *value = nv;
                }
            }
            VarLoc::SsaList(locs) => remap(locs),
            VarLoc::WindowVia { base, .. } => remap(base),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BinOp, CmpOp, DebugInfo, Loc, Terminator, ValType, VarInfo};
    use alloc::string::String;

    fn bin(ty: IntTy, op: BinOp, a: ValIdx, b: ValIdx) -> Inst {
        Inst::IntBin { ty, op, a, b }
    }

    fn ret_vals(f: &Func, bi: usize) -> &[ValIdx] {
        match f.blocks[bi].term {
            Terminator::Return(s) => f.vals(s),
            other => panic!("expected Return, got {other:?}"),
        }
    }

    #[test]
    fn a_constant_of_the_block_folds_and_goes() {
        let i32 = IntTy::I32;
        let mut f = Func::new(vec![ValType::I32], vec![ValType::I32]);
        let ret8 = f.ret(&[8]);
        f.push_block(
            0,
            &[ValType::I32],
            &[
                Inst::ConstI32(5),          // v1
                bin(i32, BinOp::Add, 0, 1), // v2 = v0 + 5
                Inst::ConstI32(7),          // v3
                bin(i32, BinOp::Sub, 3, 0), // v4 = 7 - v0: stays
                Inst::ConstI32(-2),         // v5
                bin(i32, BinOp::Mul, 5, 2), // v6 = -2 * v2
                Inst::ConstI32(10),         // v7
                Inst::IntCmp {
                    ty: i32,
                    op: CmpOp::LtS,
                    a: 7,
                    b: 6,
                }, // v8 = 10 < v6
            ],
            ret8,
        );
        let folded = f.fold_immediates(&[], &[], &[], |_, _| false);
        assert!(!folded.is_empty());
        assert_eq!(
            f.block_insts(0),
            &[
                Inst::IntBinImm {
                    ty: i32,
                    op: BinOp::Add,
                    a: 0,
                    imm: 5
                },
                Inst::ConstI32(7),
                bin(i32, BinOp::Sub, 2, 0),
                Inst::IntBinImm {
                    ty: i32,
                    op: BinOp::Mul,
                    a: 1,
                    imm: -2
                },
                Inst::IntCmpImm {
                    ty: i32,
                    op: CmpOp::GtS,
                    a: 4,
                    imm: 10
                },
            ]
        );
        assert_eq!(ret_vals(&f, 0), &[5]);
    }

    /// A constant used in a dominated block folds there too, and operands across blocks follow
    /// renumbered values cleanly.
    #[test]
    fn cross_block_constant_and_operand_follow_fold() {
        let i64 = IntTy::I64;
        let mut f = Func::new(vec![ValType::I64], vec![ValType::I64]);
        let br1 = f.br(1, &[]);
        f.push_block(
            0,
            &[ValType::I64],
            &[
                Inst::ConstI64(8),          // v1: used in block 1 (folds to imm!)
                bin(i64, BinOp::Add, 0, 1), // v2
                Inst::ConstI64(16),         // v3: goes
                bin(i64, BinOp::Xor, 3, 2), // v4 = 16 ^ v2
            ],
            br1,
        );
        let ret5 = f.ret(&[5]);
        f.push_block(0, &[], &[bin(i64, BinOp::Sub, 1, 4)], ret5);
        f.fold_immediates(&[], &[], &[], |_, _| false);
        assert_eq!(
            f.block_insts(0),
            &[
                Inst::ConstI64(8),
                Inst::IntBinImm {
                    ty: i64,
                    op: BinOp::Add,
                    a: 0,
                    imm: 8
                },
                Inst::IntBinImm {
                    ty: i64,
                    op: BinOp::Xor,
                    a: 2,
                    imm: 16
                },
            ]
        );
        // v4 shifted down to v3; v5 shifted down to v4.
        assert_eq!(f.block_insts(1), &[bin(i64, BinOp::Sub, 1, 3)]);
        assert_eq!(ret_vals(&f, 1), &[4]);
    }

    /// Unfolding gives the register form back: each immediate is a constant just before its op, and
    /// cross-block references to later values follow cleanly.
    #[test]
    fn unfold_puts_each_constant_back_before_its_op() {
        let i64 = IntTy::I64;
        let folded = [
            Inst::IntBinImm {
                ty: i64,
                op: BinOp::Add,
                a: 0,
                imm: 8,
            }, // v1
            Inst::IntCmpImm {
                ty: i64,
                op: CmpOp::GeU,
                a: 1,
                imm: -1,
            }, // v2
        ];
        let mut f = Func::new(vec![ValType::I64], vec![ValType::I64]);
        let br1 = f.br(1, &[]);
        f.push_block(0, &[ValType::I64], &folded, br1);
        let ret1 = f.ret(&[1]);
        f.push_block(0, &[], &[], ret1);
        let moved = f.unfold_immediates(&[], &[], &[]);
        assert!(!moved.is_empty());
        assert_eq!(
            f.block_insts(0),
            &[
                Inst::ConstI64(8),
                bin(i64, BinOp::Add, 0, 1),
                Inst::ConstI64(-1),
                Inst::IntCmp {
                    ty: i64,
                    op: CmpOp::GeU,
                    a: 2,
                    b: 3
                },
            ]
        );
        assert_eq!(ret_vals(&f, 1), &[2]);
        // And folding again gives the folded form back.
        f.fold_immediates(&[], &[], &[], |_, _| false);
        assert_eq!(
            f.block_insts(0)[0],
            Inst::IntBinImm {
                ty: i64,
                op: BinOp::Add,
                a: 0,
                imm: 8
            }
        );
        assert_eq!(ret_vals(&f, 1), &[1]);
    }

    #[test]
    fn debug_info_follows_the_fold() {
        let i32 = IntTy::I32;
        let mut f = Func::new(vec![ValType::I32], vec![ValType::I32]);
        let ret4 = f.ret(&[4]);
        f.push_block(
            0,
            &[ValType::I32],
            &[
                Inst::ConstI32(3),          // v1: a variable's value; stays
                bin(i32, BinOp::Shl, 0, 1), // v2
                Inst::ConstI32(1),          // v3: goes
                bin(i32, BinOp::Add, 2, 3), // v4
            ],
            ret4,
        );
        let mut m = Module {
            funcs: vec![f],
            ..Default::default()
        };
        let loc = |inst: u32| Loc {
            func: 0,
            block: 0,
            inst,
            file: 0,
            line: 10 + inst,
            col: 0,
        };
        let var = |name: &str, inst: u32, value: ValIdx| VarInfo {
            func: 0,
            name: String::from(name),
            ty: String::from("int"),
            loc: VarLoc::SsaList(vec![SsaLoc {
                block: 0,
                inst,
                value,
            }]),
            type_id: None,
            scope: None,
        };
        m.debug_info = Some(DebugInfo {
            locs: (0..=4).map(loc).collect(),
            vars: vec![var("k", 0, 1), var("sum", 2, 4)],
            ..Default::default()
        });
        m.fold_immediates();
        assert_eq!(
            m.funcs[0].block_insts(0),
            &[
                Inst::ConstI32(3),
                Inst::IntBinImm {
                    ty: i32,
                    op: BinOp::Shl,
                    a: 0,
                    imm: 3
                },
                Inst::IntBinImm {
                    ty: i32,
                    op: BinOp::Add,
                    a: 2,
                    imm: 1
                },
            ]
        );
        let di = m.debug_info.as_ref().unwrap();
        let lines: Vec<(u32, u32)> = di.locs.iter().map(|l| (l.inst, l.line)).collect();
        assert_eq!(lines, [(0, 10), (1, 11), (2, 13), (3, 14)]);
        let at = |i: usize| match &di.vars[i].loc {
            VarLoc::SsaList(l) => (l[0].inst, l[0].value),
            other => panic!("{other:?}"),
        };
        assert_eq!(at(0), (0, 1), "the variable's constant stays");
        assert_eq!(
            at(1),
            (2, 3),
            "from the deleted constant on: the next instruction"
        );
    }
}
