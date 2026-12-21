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
        LoadOp::V128 => 16,
    }
}

fn store_width(op: StoreOp) -> u64 {
    match op {
        StoreOp::I32_8 | StoreOp::I64_8 => 1,
        StoreOp::I32_16 | StoreOp::I64_16 => 2,
        StoreOp::I32 | StoreOp::I64_32 | StoreOp::F32 => 4,
        StoreOp::I64 | StoreOp::F64 => 8,
        StoreOp::V128 => 16,
    }
}

fn int_width(ty: IntTy) -> u64 {
    match ty {
        IntTy::I32 => 4,
        IntTy::I64 => 8,
    }
}

/// Structured memory-access event emitted before an op touches guest memory (drives `MemModel`,
/// `RaceModel`, watchpoints, and undo-journal pre-image capture through one single decoder —
/// Invariant 15).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemEvent {
    Load { addr: u64, width: u8 },
    Store { addr: u64, width: u8 },
    Copy { dst: u64, src: u64, len: u64 },
    Fill { dst: u64, len: u64 },
    AtomicLoad { addr: u64, width: u8 },
    AtomicStore { addr: u64, width: u8 },
    AtomicRmw { addr: u64, width: u8 },
    AtomicCmpxchg { addr: u64, width: u8 },
}

impl MemEvent {
    /// Primary guest window address targeted by this memory event (used for `fault_addr` reporting).
    pub fn fault_addr(&self) -> u64 {
        match *self {
            MemEvent::Load { addr, .. }
            | MemEvent::Store { addr, .. }
            | MemEvent::AtomicLoad { addr, .. }
            | MemEvent::AtomicStore { addr, .. }
            | MemEvent::AtomicRmw { addr, .. }
            | MemEvent::AtomicCmpxchg { addr, .. } => addr,
            MemEvent::Copy { dst, .. } | MemEvent::Fill { dst, .. } => dst,
        }
    }
}

/// Inspect the upcoming bytecode op at `state.current_pc()` to classify any guest memory event it
/// will perform.
pub fn inspect_mem_event(code: &Code, state: &ExecState) -> Option<MemEvent> {
    inspect_mem_event_at(code, state, 0)
}

/// Inspect the bytecode op `pc_back` instructions before `state.current_pc()` (`0` = upcoming op
/// before stepping; `1` = the faulting op just fetched before trapping with `MemoryFault`).
pub fn inspect_mem_event_at(code: &Code, state: &ExecState, pc_back: usize) -> Option<MemEvent> {
    let (func, pc) = state.current_pc()?;
    let idx = (pc as usize).checked_sub(pc_back)?;
    let cf = code.funcs.get(func as usize)?;
    let op = cf.ops.get(idx)?;
    let reg_u64 = |r: u32| state.read_frame_reg(0, r).map(|v| v.i64() as u64);

    match *op {
        BcOp::Load32 { addr, offset, .. } => Some(MemEvent::Load {
            addr: reg_u64(addr)?.wrapping_add(offset),
            width: 4,
        }),
        BcOp::Load64 { addr, offset, .. } => Some(MemEvent::Load {
            addr: reg_u64(addr)?.wrapping_add(offset),
            width: 8,
        }),
        BcOp::Store32 { addr, offset, .. } => Some(MemEvent::Store {
            addr: reg_u64(addr)?.wrapping_add(offset),
            width: 4,
        }),
        BcOp::Store64 { addr, offset, .. } => Some(MemEvent::Store {
            addr: reg_u64(addr)?.wrapping_add(offset),
            width: 8,
        }),
        BcOp::Load {
            op, addr, offset, ..
        } => Some(MemEvent::Load {
            addr: reg_u64(addr)?.wrapping_add(offset),
            width: load_width(op) as u8,
        }),
        BcOp::Store {
            op, addr, offset, ..
        } => Some(MemEvent::Store {
            addr: reg_u64(addr)?.wrapping_add(offset),
            width: store_width(op) as u8,
        }),
        BcOp::AtomicLoad {
            ty, addr, offset, ..
        } => Some(MemEvent::AtomicLoad {
            addr: reg_u64(addr)?.wrapping_add(offset),
            width: int_width(ty) as u8,
        }),
        BcOp::AtomicStore {
            ty, addr, offset, ..
        } => Some(MemEvent::AtomicStore {
            addr: reg_u64(addr)?.wrapping_add(offset),
            width: int_width(ty) as u8,
        }),
        BcOp::AtomicRmw {
            ty, addr, offset, ..
        } => Some(MemEvent::AtomicRmw {
            addr: reg_u64(addr)?.wrapping_add(offset),
            width: int_width(ty) as u8,
        }),
        BcOp::AtomicCmpxchg { idx } => {
            let cx = cf.cmpxchg_ops.get(idx as usize)?;
            Some(MemEvent::AtomicCmpxchg {
                addr: reg_u64(cx.addr)?.wrapping_add(cx.offset),
                width: int_width(cx.ty) as u8,
            })
        }
        BcOp::V128Load { addr, offset, .. } => Some(MemEvent::Load {
            addr: reg_u64(addr)?.wrapping_add(offset),
            width: 16,
        }),
        BcOp::V128Store { addr, offset, .. } => Some(MemEvent::Store {
            addr: reg_u64(addr)?.wrapping_add(offset),
            width: 16,
        }),
        BcOp::MemCopy {
            dst_addr,
            src_addr,
            len,
        }
        | BcOp::MemMove {
            dst_addr,
            src_addr,
            len,
        } => Some(MemEvent::Copy {
            dst: reg_u64(dst_addr)?,
            src: reg_u64(src_addr)?,
            len: reg_u64(len)?,
        }),
        BcOp::MemFill { dst_addr, len, .. } => Some(MemEvent::Fill {
            dst: reg_u64(dst_addr)?,
            len: reg_u64(len)?,
        }),
        _ => None,
    }
}

impl MemEvent {
    /// Project a decoded [`MemEvent`] into up to two [`MemAccess`] descriptors for watchpoint
    /// matching (`[src_read, dst_write]` for bulk copy/move; `[write, read]` for atomic RMW).
    pub fn to_accesses(self) -> [Option<MemAccess>; 2] {
        match self {
            MemEvent::Load { addr, width } | MemEvent::AtomicLoad { addr, width } => [
                Some(MemAccess {
                    addr,
                    len: u64::from(width),
                    write: false,
                }),
                None,
            ],
            MemEvent::Store { addr, width } | MemEvent::AtomicStore { addr, width } => [
                Some(MemAccess {
                    addr,
                    len: u64::from(width),
                    write: true,
                }),
                None,
            ],
            MemEvent::AtomicRmw { addr, width } | MemEvent::AtomicCmpxchg { addr, width } => [
                Some(MemAccess {
                    addr,
                    len: u64::from(width),
                    write: true,
                }),
                Some(MemAccess {
                    addr,
                    len: u64::from(width),
                    write: false,
                }),
            ],
            MemEvent::Copy { dst, src, len } => [
                Some(MemAccess {
                    addr: src,
                    len,
                    write: false,
                }),
                Some(MemAccess {
                    addr: dst,
                    len,
                    write: true,
                }),
            ],
            MemEvent::Fill { dst, len } => [
                Some(MemAccess {
                    addr: dst,
                    len,
                    write: true,
                }),
                None,
            ],
        }
    }
}

/// Inspect the upcoming bytecode op at `state.current_pc()` to report any guest memory access
/// it will perform (for hardware-free memory watchpoints).
///
/// For `MemCopy` / `MemMove`, returns up to two accesses (`[src_read, dst_write]`).
pub fn inspect_mem_access(code: &Code, state: &ExecState) -> [Option<MemAccess>; 2] {
    inspect_mem_event(code, state).map_or([None, None], MemEvent::to_accesses)
}

fn suffix_path_match(haystack: &str, needle: &str) -> bool {
    if haystack.ends_with(needle) {
        let prefix_len = haystack.len() - needle.len();
        return prefix_len == 0 || matches!(haystack.as_bytes()[prefix_len - 1], b'/' | b'\\');
    }
    false
}

/// Match a user-supplied source path against a `DebugInfo` file entry (exact, symmetric
/// path-suffix, or basename).
fn file_matches(entry: &str, query: &str) -> bool {
    entry == query || suffix_path_match(entry, query) || suffix_path_match(query, entry)
}

/// Resolve a `(file, line)` breakpoint to `(bound_line, IrPc)` on or after `line` in a matching
/// file.
pub fn bind_line_with_line(di: &DebugInfo, file: &str, line: u32) -> Option<(u32, IrPc)> {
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
    best
}

/// Resolve a `(file, line)` breakpoint to the first IR PC on or after `line` in a matching file.
pub fn bind_line(di: &DebugInfo, file: &str, line: u32) -> Option<IrPc> {
    bind_line_with_line(di, file, line).map(|(_, pc)| pc)
}

/// Look up the `-g` source name of `func` in `di`, if recorded.
pub fn func_name(di: &DebugInfo, func: u32) -> Option<&str> {
    di.func_names
        .iter()
        .find(|f| f.func == func)
        .map(|f| f.name.as_str())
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
            let reg = state.read_ssa_at(code, frame_from_top, pc.block, pc.inst, *value)?;
            Some(VarValue::Reg(reg))
        }
        VarLoc::SsaList(locs) => {
            let val_idx = loclist_value(locs, pc.block, pc.inst)?;
            let reg = state.read_ssa_at(code, frame_from_top, pc.block, pc.inst, val_idx)?;
            Some(VarValue::Reg(reg))
        }
        VarLoc::Window { off } => {
            let sp = state.read_frame_reg(frame_from_top, 0)?.i64() as u64;
            window_read(sp.wrapping_add(*off as u64))
        }
        VarLoc::WindowVia { base, off } => {
            let base_idx = loclist_value(base, pc.block, pc.inst)?;
            let base_val = state
                .read_ssa_at(code, frame_from_top, pc.block, pc.inst, base_idx)?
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
                .read_ssa_at(code, frame_from_top, pc.block, pc.inst, base_idx)?
                .i64() as u64;
            Some(base_val.wrapping_add(*off as u64))
        }
        VarLoc::Fixed { addr } => Some(*addr),
        VarLoc::Tls { off } => di.tls_addr(tls, *off),
        VarLoc::Ssa { .. } | VarLoc::SsaList(_) => None,
    }
}

/// Mutate source variable `name` in `frame_from_top` (`0` = innermost active frame), supporting
/// **all 6** [`VarLoc`] forms. For memory-resident variables, writes the low `width.min(8)` bytes
/// of `value` (little-endian). Returns `false` if the variable is out of scope or unwritable.
#[allow(clippy::too_many_arguments)]
pub fn write_var(
    code: &Code,
    state: &mut ExecState,
    mem: Option<&dyn GuestMem>,
    tls: i64,
    frame_from_top: usize,
    name: &str,
    value: i64,
    width: usize,
) -> bool {
    let Some(di) = code.debug_info.as_deref() else {
        return false;
    };
    let pcs = state.frames_ir(code);
    let Some(&pc) = pcs.get(frame_from_top) else {
        return false;
    };
    let Some(var) = pick_var(di, pc.func, name, pc.block, pc.inst) else {
        return false;
    };

    let window_write = |addr: u64| -> bool {
        let Some(m) = mem else {
            return false;
        };
        let n = width.min(8);
        if n == 0 {
            return false;
        }
        let bytes = value.to_le_bytes();
        m.write_bytes(addr, &bytes[..n]).is_ok()
    };

    match &var.loc {
        VarLoc::Ssa { value: val_idx } => state.write_ssa(
            code,
            frame_from_top,
            pc.block,
            *val_idx,
            Reg::from_i64(value),
        ),
        VarLoc::SsaList(locs) => {
            let Some(val_idx) = loclist_value(locs, pc.block, pc.inst) else {
                return false;
            };
            state.write_ssa(
                code,
                frame_from_top,
                pc.block,
                val_idx,
                Reg::from_i64(value),
            )
        }
        VarLoc::Window { off } => {
            let Some(sp) = state
                .read_frame_reg(frame_from_top, 0)
                .map(|r| r.i64() as u64)
            else {
                return false;
            };
            window_write(sp.wrapping_add(*off as u64))
        }
        VarLoc::WindowVia { base, off } => {
            let Some(base_idx) = loclist_value(base, pc.block, pc.inst) else {
                return false;
            };
            let Some(base_val) = state
                .read_ssa(code, frame_from_top, pc.block, base_idx)
                .map(|r| r.i64() as u64)
            else {
                return false;
            };
            window_write(base_val.wrapping_add(*off as u64))
        }
        VarLoc::Fixed { addr } => window_write(*addr),
        VarLoc::Tls { off } => di.tls_addr(tls, *off).is_some_and(window_write),
    }
}

/// Resolve an SSA-resident source variable `name` in `frame_from_top` into a `(func, ValueSite)`
/// target for [`ValueWatch`] (`None` for memory-resident or unknown variables).
pub fn resolve_value_watch(
    code: &Code,
    state: &ExecState,
    frame_from_top: usize,
    name: &str,
) -> Option<(u32, ValueSite)> {
    let di = code.debug_info.as_deref()?;
    let pcs = state.frames_ir(code);
    let pc = *pcs.get(frame_from_top)?;
    let var = pick_var(di, pc.func, name, pc.block, pc.inst)?;
    match &var.loc {
        VarLoc::Ssa { value } => Some((pc.func, ValueSite::Single(*value))),
        VarLoc::SsaList(locs) => Some((pc.func, ValueSite::List(locs.clone()))),
        _ => None,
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
        let Some(cur) = state.read_ssa_at(code, frame_from_top, pc.block, pc.inst, v) else {
            continue;
        };
        if watch.last != Some(cur) {
            watch.last = Some(cur);
            return Some(cur);
        }
        return None;
    }
    None
}
