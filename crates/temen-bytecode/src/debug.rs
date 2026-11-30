//! Optional zero-overhead debugger inspection helpers for `Engine::Bytecode` (`#3203`).
//!
//! Provides:
//! - Canonical [`IrPc`] (`func`, `block`, `inst`) mapped 1:1 from bytecode PCs.
//! - Source-line breakpoint binding ([`bind_line`]) and reverse [`source_loc`] lookup.
//! - Memory-access inspection ([`inspect_mem_access`]) for `Read`/`Write`/`ReadWrite` watchpoints.
//! - Full `debug.var` resolution ([`read_var`], [`var_addr`]) for **all 6** [`temen_ir::VarLoc`]
//!   forms (`Window`, `Ssa`, `SsaList`, `WindowVia`, `Fixed`, `Tls`) and lexical scopes.
//! - SSA value watchpoint evaluation ([`ValueWatch`]).
//!
//! Pure, `#![forbid(unsafe_code)]`, wasm32-clean, and 100% inert on the non-debug hot path
//! (Invariant 9b).

use crate::compile::{BcOp, Code};
use crate::ops::Reg;
use crate::vm::ExecState;
use temen_ir::{DebugInfo, IntTy, LoadOp, SsaLoc, StoreOp, VarInfo, VarLoc, GLOBAL_SCOPE};
use temen_kernel::GuestMem;

/// Canonical IR program counter `(func, block, inst)` (`inst == block.insts.len()` for
/// terminators).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct IrPc {
    pub func: u32,
    pub block: u32,
    pub inst: u32,
}

/// Memory watchpoint trigger mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WatchKind {
    Read,
    Write,
    ReadWrite,
}

impl WatchKind {
    #[inline]
    pub fn matches(self, write: bool) -> bool {
        match self {
            WatchKind::Read => !write,
            WatchKind::Write => write,
            WatchKind::ReadWrite => true,
        }
    }
}

/// Guest memory access about to be performed by the next bytecode instruction.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MemAccess {
    pub addr: u64,
    pub len: u64,
    pub write: bool,
}

/// Registered guest memory watchpoint over `[addr, addr + len)`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MemWatch {
    pub id: u32,
    pub addr: u64,
    pub len: u64,
    pub kind: WatchKind,
}

impl MemWatch {
    #[inline]
    pub fn matches(&self, access: MemAccess) -> bool {
        if !self.kind.matches(access.write) || self.len == 0 || access.len == 0 {
            return false;
        }
        let a_end = access.addr.saturating_add(access.len);
        let w_end = self.addr.saturating_add(self.len);
        access.addr < w_end && self.addr < a_end
    }
}

/// Site of an SSA value watchpoint (`#1229`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValueSite {
    Single(u32),
    List(Vec<SsaLoc>),
}

/// Registered SSA value watchpoint in `func` that triggers whenever the observed value changes.
#[derive(Clone, Debug)]
pub struct ValueWatch {
    pub id: u32,
    pub func: u32,
    pub site: ValueSite,
    pub last: Option<Reg>,
}

/// Value read for a source variable by [`read_var`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum VarValue {
    /// Register-resident SSA variable (`VarLoc::Ssa` / `VarLoc::SsaList`).
    Reg(Reg),
    /// Guest-memory-resident variable (`VarLoc::Window` / `WindowVia` / `Fixed` / `Tls`).
    Bytes(Vec<u8>),
}

fn load_width(op: LoadOp) -> u64 {
    match op {
        LoadOp::I32_8S | LoadOp::I32_8U | LoadOp::I64_8S | LoadOp::I64_8U => 1,
        LoadOp::I32_16S | LoadOp::I32_16U | LoadOp::I64_16S | LoadOp::I64_16U => 2,
        LoadOp::I32 | LoadOp::I64_32S | LoadOp::I64_32U | LoadOp::F32 => 4,
        LoadOp::I64 | LoadOp::F64 => 8,
    }
}

fn store_width(op: StoreOp) -> u64 {
    match op {
        StoreOp::I32_8 | StoreOp::I64_8 => 1,
        StoreOp::I32_16 | StoreOp::I64_16 => 2,
        StoreOp::I32 | StoreOp::I64_32 | StoreOp::F32 => 4,
        StoreOp::I64 | StoreOp::F64 => 8,
    }
}

fn int_width(ty: IntTy) -> u64 {
    match ty {
        IntTy::I32 => 4,
        IntTy::I64 => 8,
    }
}

/// Inspect the upcoming bytecode op at `state.current_pc()` to report any guest memory access
/// it will perform (for hardware-free memory watchpoints).
///
/// For `MemCopy` / `MemMove`, returns up to two accesses (`[src_read, dst_write]`).
pub fn inspect_mem_access(code: &Code, state: &ExecState) -> [Option<MemAccess>; 2] {
    let Some((func, pc)) = state.current_pc() else {
        return [None, None];
    };
    let Some(cf) = code.funcs.get(func as usize) else {
        return [None, None];
    };
    let Some(op) = cf.ops.get(pc as usize) else {
        return [None, None];
    };
    let reg_u64 = |r: u32| state.read_frame_reg(0, r).map(|v| v.i64() as u64);

    match *op {
        BcOp::Load {
            op, addr, offset, ..
        } => {
            let Some(a) = reg_u64(addr) else {
                return [None, None];
            };
            [
                Some(MemAccess {
                    addr: a.wrapping_add(offset),
                    len: load_width(op),
                    write: false,
                }),
                None,
            ]
        }
        BcOp::Store {
            op, addr, offset, ..
        } => {
            let Some(a) = reg_u64(addr) else {
                return [None, None];
            };
            [
                Some(MemAccess {
                    addr: a.wrapping_add(offset),
                    len: store_width(op),
                    write: true,
                }),
                None,
            ]
        }
        BcOp::AtomicLoad {
            ty, addr, offset, ..
        } => {
            let Some(a) = reg_u64(addr) else {
                return [None, None];
            };
            [
                Some(MemAccess {
                    addr: a.wrapping_add(offset),
                    len: int_width(ty),
                    write: false,
                }),
                None,
            ]
        }
        BcOp::AtomicStore {
            ty, addr, offset, ..
        }
        | BcOp::AtomicRmw {
            ty, addr, offset, ..
        }
        | BcOp::AtomicCmpxchg {
            ty, addr, offset, ..
        } => {
            let Some(a) = reg_u64(addr) else {
                return [None, None];
            };
            [
                Some(MemAccess {
                    addr: a.wrapping_add(offset),
                    len: int_width(ty),
                    write: true,
                }),
                None,
            ]
        }
        BcOp::V128Load { addr, offset, .. } => {
            let Some(a) = reg_u64(addr) else {
                return [None, None];
            };
            [
                Some(MemAccess {
                    addr: a.wrapping_add(offset),
                    len: 16,
                    write: false,
                }),
                None,
            ]
        }
        BcOp::V128Store { addr, offset, .. } => {
            let Some(a) = reg_u64(addr) else {
                return [None, None];
            };
            [
                Some(MemAccess {
                    addr: a.wrapping_add(offset),
                    len: 16,
                    write: true,
                }),
                None,
            ]
        }
        BcOp::MemCopy {
            dst_addr,
            src_addr,
            len,
        }
        | BcOp::MemMove {
            dst_addr,
            src_addr,
            len,
        } => {
            let (Some(d), Some(s), Some(l)) = (reg_u64(dst_addr), reg_u64(src_addr), reg_u64(len))
            else {
                return [None, None];
            };
            [
                Some(MemAccess {
                    addr: s,
                    len: l,
                    write: false,
                }),
                Some(MemAccess {
                    addr: d,
                    len: l,
                    write: true,
                }),
            ]
        }
        BcOp::MemFill { dst_addr, len, .. } => {
            let (Some(d), Some(l)) = (reg_u64(dst_addr), reg_u64(len)) else {
                return [None, None];
            };
            [
                Some(MemAccess {
                    addr: d,
                    len: l,
                    write: true,
                }),
                None,
            ]
        }
        _ => [None, None],
    }
}

/// Match a user-supplied source path against a `DebugInfo` file entry (exact, path-suffix, or
/// basename).
fn file_matches(entry: &str, query: &str) -> bool {
    if entry == query {
        return true;
    }
    if entry.ends_with(query) {
        let prefix_len = entry.len() - query.len();
        if prefix_len == 0 || matches!(entry.as_bytes()[prefix_len - 1], b'/' | b'\\') {
            return true;
        }
    }
    false
}

/// Resolve a `(file, line)` breakpoint to the first IR PC on or after `line` in a matching file.
pub fn bind_line(di: &DebugInfo, file: &str, line: u32) -> Option<IrPc> {
    let mut best: Option<(u32, IrPc)> = None;
    for loc in &di.locs {
        let Some(f) = di.files.get(loc.file as usize) else {
            continue;
        };
        if !file_matches(f, file) || loc.line < line {
            continue;
        }
        let pc = IrPc {
            func: loc.func,
            block: loc.block,
            inst: loc.inst,
        };
        if best.is_none_or(|(bl, bpc)| (loc.line, pc) < (bl, bpc)) {
            best = Some((loc.line, pc));
        }
    }
    best.map(|(_, pc)| pc)
}

/// Reverse lookup: source `(file, line, col)` at `pc` (nearest-preceding `Loc` in the same
/// `(func, block)`).
pub fn source_loc(di: &DebugInfo, pc: IrPc) -> Option<(&str, u32, u32)> {
    let loc = di
        .locs
        .iter()
        .filter(|l| l.func == pc.func && l.block == pc.block && l.inst <= pc.inst)
        .max_by_key(|l| l.inst)?;
    let file = di.files.get(loc.file as usize)?;
    Some((file.as_str(), loc.line, loc.col))
}

fn source_line_at(di: &DebugInfo, func: u32, block: u32, inst: u32) -> Option<u32> {
    di.locs
        .iter()
        .filter(|l| l.func == func && l.block == block && l.inst <= inst)
        .max_by_key(|l| l.inst)
        .map(|l| l.line)
}

fn scope_covers(scope: Option<(u32, u32)>, line: Option<u32>) -> bool {
    match (scope, line) {
        (None, _) => true,
        (Some((lo, hi)), Some(l)) => l >= lo && l <= hi,
        (Some(_), None) => false,
    }
}

/// Pick the innermost in-scope [`VarInfo`] matching `name` at `(func, block, inst)`.
pub fn pick_var<'a>(
    di: &'a DebugInfo,
    frame_func: u32,
    name: &str,
    block: u32,
    inst: u32,
) -> Option<&'a VarInfo> {
    let line = source_line_at(di, frame_func, block, inst);
    let mut best: Option<&'a VarInfo> = None;
    for v in di.vars.iter().filter(|v| {
        (v.func == frame_func || v.func == GLOBAL_SCOPE)
            && v.name == name
            && scope_covers(v.scope, line)
    }) {
        let depth = v.scope.map_or(0, |(s, _)| s);
        let best_depth = best.map_or(0, |b| b.scope.map_or(0, |(s, _)| s));
        if best.is_none() || depth > best_depth {
            best = Some(v);
        }
    }
    best
}

/// Resolve a location list (`VarLoc::SsaList` / `VarLoc::WindowVia`) to the nearest-preceding
/// SSA `ValIdx` in `(block, inst)`.
pub fn loclist_value(locs: &[SsaLoc], block: u32, inst: u32) -> Option<u32> {
    locs.iter()
        .filter(|l| l.block == block && l.inst <= inst)
        .max_by_key(|l| l.inst)
        .map(|l| l.value)
}

/// Read source variable `name` in `frame_from_top` (`0` = innermost active frame), supporting
/// **all 6** [`VarLoc`] forms (`Window`, `Ssa`, `SsaList`, `WindowVia`, `Fixed`, `Tls`).
pub fn read_var(
    code: &Code,
    state: &ExecState,
    mem: Option<&dyn GuestMem>,
    tls: i64,
    frame_from_top: usize,
    name: &str,
    width: usize,
) -> Option<VarValue> {
    let di = code.debug_info.as_deref()?;
    let pcs = state.frames_ir(code);
    let pc = *pcs.get(frame_from_top)?;
    let var = pick_var(di, pc.func, name, pc.block, pc.inst)?;

    let window_read = |addr: u64| -> Option<VarValue> {
        let m = mem?;
        let mut buf = vec![0u8; width];
        m.read_bytes(addr, &mut buf).ok()?;
        Some(VarValue::Bytes(buf))
    };

    match &var.loc {
        VarLoc::Ssa { value } => {
            let reg = state.read_ssa(code, frame_from_top, pc.block, *value)?;
            Some(VarValue::Reg(reg))
        }
        VarLoc::SsaList(locs) => {
            let val_idx = loclist_value(locs, pc.block, pc.inst)?;
            let reg = state.read_ssa(code, frame_from_top, pc.block, val_idx)?;
            Some(VarValue::Reg(reg))
        }
        VarLoc::Window { off } => {
            let sp = state.read_frame_reg(frame_from_top, 0)?.i64() as u64;
            window_read(sp.wrapping_add(*off as u64))
        }
        VarLoc::WindowVia { base, off } => {
            let base_idx = loclist_value(base, pc.block, pc.inst)?;
            let base_val = state
                .read_ssa(code, frame_from_top, pc.block, base_idx)?
                .i64() as u64;
            window_read(base_val.wrapping_add(*off as u64))
        }
        VarLoc::Fixed { addr } => window_read(*addr),
        VarLoc::Tls { off } => window_read(di.tls_addr(tls, *off)?),
    }
}

/// Resolve the guest-window address of a memory-located source variable (`Window`, `WindowVia`,
/// `Fixed`, `Tls`). Returns `None` for register-only SSA variables.
pub fn var_addr(
    code: &Code,
    state: &ExecState,
    tls: i64,
    frame_from_top: usize,
    name: &str,
) -> Option<u64> {
    let di = code.debug_info.as_deref()?;
    let pcs = state.frames_ir(code);
    let pc = *pcs.get(frame_from_top)?;
    let var = pick_var(di, pc.func, name, pc.block, pc.inst)?;
    match &var.loc {
        VarLoc::Window { off } => {
            let sp = state.read_frame_reg(frame_from_top, 0)?.i64() as u64;
            Some(sp.wrapping_add(*off as u64))
        }
        VarLoc::WindowVia { base, off } => {
            let base_idx = loclist_value(base, pc.block, pc.inst)?;
            let base_val = state
                .read_ssa(code, frame_from_top, pc.block, base_idx)?
                .i64() as u64;
            Some(base_val.wrapping_add(*off as u64))
        }
        VarLoc::Fixed { addr } => Some(*addr),
        VarLoc::Tls { off } => di.tls_addr(tls, *off),
        VarLoc::Ssa { .. } | VarLoc::SsaList(_) => None,
    }
}

/// Poll an SSA [`ValueWatch`] against the active frame stack; returns `Some(new_val)` if the
/// watched SSA value changed since the last observation.
pub fn poll_value_watch(code: &Code, state: &ExecState, watch: &mut ValueWatch) -> Option<Reg> {
    let pcs = state.frames_ir(code);
    for (frame_from_top, pc) in pcs.iter().enumerate() {
        if pc.func != watch.func {
            continue;
        }
        let val_idx = match &watch.site {
            ValueSite::Single(v) => Some(*v),
            ValueSite::List(locs) => loclist_value(locs, pc.block, pc.inst),
        };
        let Some(v) = val_idx else {
            continue;
        };
        let Some(cur) = state.read_ssa(code, frame_from_top, pc.block, v) else {
            continue;
        };
        if let Some(prev) = watch.last {
            if prev != cur {
                watch.last = Some(cur);
                return Some(cur);
            }
        } else {
            watch.last = Some(cur);
        }
        return None;
    }
    None
}
