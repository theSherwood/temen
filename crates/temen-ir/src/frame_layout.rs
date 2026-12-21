//! Canonical flat SSA register layout for verified IR functions (`#3318`, `#3319`, Invariant #15).
//!
//! Shared by `temen-bytecode` and `temen-jit` so both backends assign the exact same register
//! indices (`0..num_regs`) and verified [`ValType`]s to every block-local [`ValIdx`] when
//! capturing and restoring canonical `FrameSnap` continuations.

use alloc::vec::Vec;

use crate::{Func, Inst, Module, ValType};

/// Per-function canonical flat register layout matching `FrameSnap.values` (`#3473`: stored as
/// contiguous flat pools indexed by `block_val_spans` to eliminate per-block heap allocations).
#[derive(Clone, Debug, Default)]
pub struct FuncRegLayout {
    /// Flat per-block `ValIdx -> reg_idx` (captures alias their dominating ancestor's `reg_idx`),
    /// sliced per block by `block_val_spans[bi]`.
    pub val_regs: Vec<u32>,
    /// Flat per-block `ValIdx -> defining inst + 1` (`0` for params & captures, `ii + 1` for
    /// inst `ii`), sliced per block by `block_val_spans[bi]`.
    pub val_def_inst: Vec<u32>,
    /// Per-block `(start, end)` range into `val_regs` and `val_def_inst`.
    pub block_val_spans: Vec<(u32, u32)>,
    /// Starting register index of each block's parameters.
    pub param_bases: Vec<u32>,
    /// `1:1` with `0..num_regs`: verified [`ValType`] of each register slot.
    pub reg_types: Vec<ValType>,
    /// Total number of register slots (`== reg_types.len()`).
    pub num_regs: u32,
}

impl FuncRegLayout {
    /// Slice of `ValIdx -> reg_idx` for block `bi`.
    #[inline]
    pub fn block_regs(&self, bi: usize) -> Option<&[u32]> {
        let &(lo, hi) = self.block_val_spans.get(bi)?;
        self.val_regs.get(lo as usize..hi as usize)
    }

    /// Slice of `ValIdx -> defining inst + 1` for block `bi`.
    #[inline]
    pub fn block_defs(&self, bi: usize) -> Option<&[u32]> {
        let &(lo, hi) = self.block_val_spans.get(bi)?;
        self.val_def_inst.get(lo as usize..hi as usize)
    }

    /// Register assigned to `(bi, val_idx)`.
    #[inline]
    pub fn val_reg(&self, bi: usize, val_idx: usize) -> Option<u32> {
        self.block_regs(bi)?.get(val_idx).copied()
    }

    /// Defining `inst + 1` (`0` for params/captures) of `(bi, val_idx)`.
    #[inline]
    pub fn val_def(&self, bi: usize, val_idx: usize) -> Option<u32> {
        self.block_defs(bi)?.get(val_idx).copied()
    }

    /// Return the `(first_reg, &[ValType])` assigned to instruction `inst_idx` in block `bi`.
    /// Empty slice for 0-result instructions.
    pub fn inst_results(&self, bi: usize, inst_idx: usize) -> Option<(u32, &[ValType])> {
        let defs = self.block_defs(bi)?;
        let regs = self.block_regs(bi)?;
        let target = (inst_idx as u32).checked_add(1)?;
        let start_val = defs.iter().position(|&d| d == target)?;
        let mut count = 0usize;
        while defs.get(start_val + count) == Some(&target) {
            count += 1;
        }
        let first_reg = regs[start_val];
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
    out.val_regs.clear();
    out.val_def_inst.clear();
    out.block_val_spans.clear();
    out.param_bases.clear();
    out.reg_types.clear();
    out.num_regs = 0;

    let total_vals: usize = f
        .blocks
        .iter()
        .map(|b| b.params.len() + b.captures.len() + b.insts.len())
        .sum();
    out.val_regs.reserve(total_vals);
    out.val_def_inst.reserve(total_vals);
    out.block_val_spans.reserve(f.blocks.len());
    out.param_bases.reserve(f.blocks.len());

    let mut next_reg: u32 = 0;
    for b in &f.blocks {
        let lo = out.val_regs.len();
        out.param_bases.push(next_reg);
        for &pty in &b.params {
            out.val_regs.push(next_reg);
            out.val_def_inst.push(0);
            out.reg_types.push(pty);
            next_reg = next_reg.checked_add(1)?;
        }
        for &(anc_blk, anc_val) in &b.captures {
            let &(alo, ahi) = out.block_val_spans.get(anc_blk as usize)?;
            let r = *out
                .val_regs
                .get(alo as usize..ahi as usize)?
                .get(anc_val as usize)?;
            out.val_regs.push(r);
            out.val_def_inst.push(0);
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            let n = push_inst_result_types(m, inst, &out.val_regs[lo..], &mut out.reg_types)?;
            let def_after = (ii as u32).saturating_add(1);
            for _ in 0..n {
                out.val_regs.push(next_reg);
                out.val_def_inst.push(def_after);
                next_reg = next_reg.checked_add(1)?;
            }
        }
        let hi = out.val_regs.len();
        out.block_val_spans
            .push((u32::try_from(lo).ok()?, u32::try_from(hi).ok()?));
    }
    debug_assert_eq!(out.reg_types.len(), next_reg as usize);
    out.num_regs = next_reg;
    Some(())
}

fn push_inst_result_types(
    m: &Module,
    inst: &Inst,
    cur_regs: &[u32],
    reg_types: &mut Vec<ValType>,
) -> Option<u32> {
    let res = inst.result_types(
        |func| m.funcs.get(func as usize).map(|f| f.results.as_slice()),
        &m.imports,
        &m.types,
        |a| {
            let reg = *cur_regs.get(a as usize)?;
            reg_types.get(reg as usize).copied()
        },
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
                    captures: vec![],
                    insts: vec![Inst::ConstI64(1)],
                    term: Terminator::Br {
                        target: 1,
                        args: vec![1],
                    },
                },
                Block {
                    parent: 0,
                    params: vec![ValType::I64],
                    captures: vec![(0, 0)],
                    insts: vec![Inst::IntBin {
                        ty: IntTy::I64,
                        op: BinOp::Add,
                        a: 0,
                        b: 1,
                    }],
                    term: Terminator::Return(vec![2]),
                },
            ],
        };
        let f1 = Func {
            params: vec![ValType::I32],
            results: vec![ValType::I32],
            blocks: vec![Block {
                parent: 0,
                params: vec![ValType::I32],
                captures: vec![],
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
        // Block 1 capture (0, 0) aliases block 0 param 0 (reg 0).
        assert_eq!(reuse.val_reg(1, 1), Some(0));
        assert_eq!(reuse.val_def(1, 1), Some(0));
        assert_eq!(reuse.inst_results(1, 0), Some((3, &[ValType::I64][..])));

        compute_func_regs_into(&m, &f1, &mut reuse).expect("f1");
        assert_eq!(reuse.num_regs, 1);
        assert_eq!(reuse.block_val_spans.len(), 1);
        assert_eq!(reuse.val_reg(0, 0), Some(0));
        assert_eq!(reuse.val_reg(1, 0), None);
    }
}
