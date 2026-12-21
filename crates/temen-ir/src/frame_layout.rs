//! Canonical flat SSA register layout for verified IR functions (`#3318`, `#3319`, `#3496`, Invariant #15).
//!
//! Under function-flat SSA (`#3496`), every SSA [`ValIdx`](crate::ValIdx) IS ALREADY its canonical
//! flat register index (`0..num_regs`) matching `FrameSnap.values`, so both `temen-bytecode` and
//! `temen-jit` share the exact same 1:1 register assignment with zero per-block remapping tables.

use alloc::vec::Vec;

use crate::{Func, Inst, Module, ValType};

/// Per-function canonical flat register layout matching `FrameSnap.values` (`#3473`, `#3496`).
/// Every flat `ValIdx` maps 1:1 to `reg_idx = val_idx`.
#[derive(Clone, Debug, Default)]
pub struct FuncRegLayout {
    /// `1:1` with `0..num_regs`: defining `inst + 1` within its block (`0` for block params,
    /// `ii + 1` for instruction `ii`).
    pub val_def_inst: Vec<u32>,
    /// `1:1` with `0..num_regs`: defining block index.
    pub val_def_blk: Vec<u32>,
    /// Per-block `(start, end)` range of flat `ValIdx`es defined in block `bi`.
    /// Block `bi`'s parameters start at `block_val_spans[bi].0`.
    pub block_val_spans: Vec<(u32, u32)>,
    /// `1:1` with `0..num_regs`: verified [`ValType`] of each register slot.
    pub reg_types: Vec<ValType>,
    /// Total number of register slots (`== reg_types.len()`).
    pub num_regs: u32,
}

impl FuncRegLayout {
    /// Starting register / flat `ValIdx` of block `bi`'s parameters.
    #[inline]
    pub fn param_base(&self, bi: usize) -> Option<u32> {
        self.block_val_spans.get(bi).map(|&(lo, _)| lo)
    }

    /// Slice of defining `inst + 1` (`0` for block params) for values defined in block `bi`.
    #[inline]
    pub fn block_defs(&self, bi: usize) -> Option<&[u32]> {
        let &(lo, hi) = self.block_val_spans.get(bi)?;
        self.val_def_inst.get(lo as usize..hi as usize)
    }

    /// Register assigned to flat `val_idx` (`val_idx` itself when in range).
    #[inline]
    pub fn val_reg(&self, val_idx: usize) -> Option<u32> {
        (val_idx < self.num_regs as usize).then_some(val_idx as u32)
    }

    /// Defining `inst + 1` (`0` for block params) of flat `val_idx`.
    #[inline]
    pub fn val_def(&self, val_idx: usize) -> Option<u32> {
        self.val_def_inst.get(val_idx).copied()
    }

    /// Return the `(first_reg, &[ValType])` assigned to instruction `inst_idx` in block `bi`.
    /// Empty slice for 0-result instructions.
    pub fn inst_results(&self, bi: usize, inst_idx: usize) -> Option<(u32, &[ValType])> {
        let &(lo, hi) = self.block_val_spans.get(bi)?;
        let defs = self.val_def_inst.get(lo as usize..hi as usize)?;
        let target = (inst_idx as u32).checked_add(1)?;
        let rel = defs.iter().position(|&d| d == target)?;
        let mut count = 0usize;
        while defs.get(rel + count) == Some(&target) {
            count += 1;
        }
        let first_reg = lo + rel as u32;
        let end = (first_reg as usize).checked_add(count)?;
        let tys = self.reg_types.get(first_reg as usize..end)?;
        Some((first_reg, tys))
    }
}

/// Compute the canonical flat register layout for verified function `f` in `m`.
/// Returns `None` if an instruction references an invalid type/import index or `num_regs` overflows
/// `u32`.
pub fn compute_func_regs(m: &Module, f: &Func) -> Option<FuncRegLayout> {
    let mut out = FuncRegLayout::default();
    compute_func_regs_into(m, f, &mut out)?;
    Some(out)
}

/// Like [`compute_func_regs`], reusing caller-owned flat pool buffers across functions (`#3473`).
pub fn compute_func_regs_into(m: &Module, f: &Func, out: &mut FuncRegLayout) -> Option<()> {
    out.val_def_inst.clear();
    out.val_def_blk.clear();
    out.block_val_spans.clear();
    out.reg_types.clear();
    out.num_regs = 0;

    let total_est: usize = f
        .blocks
        .iter()
        .map(|b| b.params.len() + b.insts.len())
        .sum();
    out.val_def_inst.reserve(total_est);
    out.val_def_blk.reserve(total_est);
    out.block_val_spans.reserve(f.blocks.len());
    out.reg_types.reserve(total_est);

    let mut next_reg: u32 = 0;
    for (bi, b) in f.blocks.iter().enumerate() {
        let bi_u32 = bi as u32;
        let lo = next_reg;
        for &pty in &b.params {
            out.val_def_inst.push(0);
            out.val_def_blk.push(bi_u32);
            out.reg_types.push(pty);
            next_reg = next_reg.checked_add(1)?;
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            let n = push_inst_result_types(m, inst, &mut out.reg_types)?;
            let def_after = (ii as u32).saturating_add(1);
            for _ in 0..n {
                out.val_def_inst.push(def_after);
                out.val_def_blk.push(bi_u32);
                next_reg = next_reg.checked_add(1)?;
            }
        }
        out.block_val_spans.push((lo, next_reg));
    }
    debug_assert_eq!(out.reg_types.len(), next_reg as usize);
    out.num_regs = next_reg;
    Some(())
}

fn push_inst_result_types(m: &Module, inst: &Inst, reg_types: &mut Vec<ValType>) -> Option<u32> {
    let res = inst.result_types(
        |func| m.funcs.get(func as usize).map(|f| f.results.as_slice()),
        &m.imports,
        &m.types,
        |a| reg_types.get(a as usize).copied(),
    )?;
    let n = res.len() as u32;
    res.append_to(reg_types);
    Some(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BinOp, Block, IntTy, Terminator};
    use alloc::vec;

    #[test]
    fn flat_func_reg_layout_reuses_buffers_3473() {
        let f0 = Func {
            params: vec![ValType::I64],
            results: vec![ValType::I64],
            blocks: vec![
                Block {
                    parent: 0,
                    params: vec![ValType::I64],
                    insts: vec![Inst::ConstI64(1)],
                    term: Terminator::Br {
                        target: 1,
                        args: vec![1],
                    },
                },
                Block {
                    parent: 0,
                    params: vec![ValType::I64],
                    insts: vec![Inst::IntBin {
                        ty: IntTy::I64,
                        op: BinOp::Add,
                        a: 2,
                        b: 0,
                    }],
                    term: Terminator::Return(vec![3]),
                },
            ],
        };
        let f1 = Func {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
            blocks: vec![Block {
                parent: 0,
                params: vec![ValType::I32],
                insts: vec![],
                term: Terminator::Return(vec![0]),
            }],
        };
        let m = Module {
            funcs: vec![f0.clone(), f1.clone()],
            ..Default::default()
        };

        let mut reuse = FuncRegLayout::default();
        compute_func_regs_into(&m, &f0, &mut reuse).expect("f0");
        assert_eq!(reuse.num_regs, 4);
        assert_eq!(reuse.param_base(0), Some(0));
        assert_eq!(reuse.param_base(1), Some(2));
        assert_eq!(reuse.val_reg(0), Some(0));
        assert_eq!(reuse.val_def(2), Some(0));
        assert_eq!(reuse.inst_results(1, 0), Some((3, &[ValType::I64][..])));

        compute_func_regs_into(&m, &f1, &mut reuse).expect("f1");
        assert_eq!(reuse.num_regs, 1);
        assert_eq!(reuse.block_val_spans.len(), 1);
        assert_eq!(reuse.val_reg(0), Some(0));
        assert_eq!(reuse.val_reg(1), None);
    }
}
