//! Stackless register-window VM loop for `Engine::Bytecode` (`#3187` / `#3195`).
//!
//! Pure, `#![forbid(unsafe_code)]`, wasm32/wasm64-clean. Steps a single [`ExecState`] up to a
//! kernel boundary and returns [`temen_kernel::Step`]; never blocks OS threads or locks domain
//! tables.

use core::sync::atomic::{AtomicBool, Ordering};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, RwLock};
use temen_ir::{IntTy, LoadOp, Ordering as IrOrdering, StoreOp, ValType};
use temen_kernel::sync::AtomicU64;
use temen_kernel::{
    ContextExit, FuelCell, PageProt, PollFlags, SharedBacking, Step, Trap, TypeId, YieldReason,
    MAX_CAP_ARGS, MAX_SIG_HANDLER_NEST,
};
use temen_mask::Window;
use temen_mem::Region;
use temen_snapshot::runtime::{
    ContextFramesKind, ContextFramesSnap, FrameSnap, FrameVal, SetJmpSnap, MAX_FRAME_DEPTH,
    MAX_SETJMPS,
};

use crate::compile::{BcOp, BranchEdge, Code, CompiledFunc, RegMove, CAP_NO_HANDLE};
use crate::ops::{
    bin32, bin64, cast, cmp32, cmp64, convert, extract_lane, fbin32, fbin64, fcmp32, fcmp64,
    fto_i_sat, fto_i_trap, fun32, fun64, i_to_f, intun32, intun64, replace_lane, rmw_op, splat,
    vall_true, vany_true, vavgr, vbit_bin, vbitmask, vconvert, vdot, vdot_i8, vextadd_pairwise,
    vextmul, vfloat_bin, vfloat_cmp, vfloat_un, vfma, vint_bin, vint_cmp, vint_un, vnarrow,
    vpminmax, vpopcnt, vq15mulr_sat, vsat_bin, vshift, vshuffle, vswizzle, vwiden, Reg,
};

/// Default call-frame depth cap (prevents unbounded host stack/Vec growth on infinite recursion).
pub const DEFAULT_MAX_CALL_DEPTH: usize = 4096;

/// Per-step configuration passed by the Carrier.
#[derive(Clone, Copy, Debug)]
pub struct StepConfig {
    /// Maximum IR-anchored safepoints to run before yielding `YieldReason::Quantum`
    /// (`u32::MAX` for parallel Carriers that do not cooperatively time-slice).
    pub quantum: u32,
    /// Maximum call-frame nesting depth before trapping `Trap::StackOverflow`.
    pub max_call_depth: usize,
}

impl Default for StepConfig {
    fn default() -> StepConfig {
        StepConfig {
            quantum: 4096,
            max_call_depth: DEFAULT_MAX_CALL_DEPTH,
        }
    }
}

/// One page of a domain's linear memory window aliased to a §13 `SharedRegion`.
pub struct BackedPage {
    pub backing: Arc<dyn SharedBacking>,
    pub region_off: u64,
    /// Current effective writability (may be downgraded to `false` by `protect(RO)`).
    pub writable: bool,
    /// Maximum writability established at `map_region` time; `protect(RW)` cannot exceed this,
    /// and while `true` this page holds one active write-mapping lease on `backing` (`#3272`).
    pub max_writable: bool,
}

impl Clone for BackedPage {
    fn clone(&self) -> Self {
        if self.max_writable {
            self.backing.retain_write_mapping_pages_unchecked(1);
        }
        BackedPage {
            backing: Arc::clone(&self.backing),
            region_off: self.region_off,
            writable: self.writable,
            max_writable: self.max_writable,
        }
    }
}

impl Drop for BackedPage {
    fn drop(&mut self) {
        if self.max_writable {
            self.backing.release_write_mapping_pages(1);
        }
    }
}

/// Borrowed view of a domain's linear memory window for one VM step.
pub struct MemView<'a> {
    pub region: Option<&'a Region>,
    pub window: Option<Window>,
    /// Inclusive-exclusive `[start, end)` byte ranges marked read-only (sub-page const data).
    pub readonly_ranges: &'a [(u64, u64)],
    /// Optional per-page protection table (overrides `Rw` for dynamic `protect`/`unmap`).
    pub page_prots: Option<&'a [PageProt]>,
    /// Invariant 13 NULL-guard extent (`[0, null_guard)` is unmapped and traps `MemoryFault`).
    pub null_guard: u64,
    /// Virtual-memory page size (power of two, matches `GuestMem::page_size()`).
    pub page_size: u64,
    /// Optional map from page index (`eff / page_size`) to a §13 `SharedRegion` alias (`None` on
    /// the common unaliased or flat-backed fast path).
    pub backed_pages: Option<&'a BTreeMap<u64, BackedPage>>,
    /// Base page index covered by [`Self::backed_flat`] (`0` when `backed_flat` is empty).
    pub backed_base_page: u64,
    /// Flat page-indexed slice of §13 `SharedRegion` aliases covering
    /// `[backed_base_page .. backed_base_page + backed_flat.len())` (`#2969`).
    pub backed_flat: &'a [Option<BackedPage>],
    /// §2.2 demand-paged declared window byte limit (`0` when not demand-paged). Unmapped pages
    /// (`PageProt::None`) in `[null_guard, demand_limit)` surface as [`Step::PageFault`] instead
    /// of trapping `MemoryFault`.
    pub demand_limit: u64,
}

#[derive(Clone, Copy, Debug)]
enum MemErr {
    Trap(Trap),
    PageFault(u64),
}

impl<'a> MemView<'a> {
    pub const NONE: MemView<'static> = MemView {
        region: None,
        window: None,
        readonly_ranges: &[],
        page_prots: None,
        null_guard: 0,
        page_size: 4096,
        backed_pages: None,
        backed_base_page: 0,
        backed_flat: &[],
        demand_limit: 0,
    };

    #[inline]
    fn page(&self) -> u64 {
        if self.page_size.is_power_of_two() {
            self.page_size
        } else {
            4096
        }
    }

    #[inline(always)]
    fn check_page_prots(&self, eff: u64, len: u64, write: bool) -> Result<(), MemErr> {
        let Some(prots) = self.page_prots else {
            return Ok(());
        };
        if len == 0 {
            return Ok(());
        }
        let shift = self.page().trailing_zeros();
        let first = (eff >> shift) as usize;
        let last = ((eff + len - 1) >> shift) as usize;
        if first == last {
            return match prots.get(first).copied().unwrap_or(PageProt::None) {
                PageProt::Rw => Ok(()),
                PageProt::Ro if !write => Ok(()),
                PageProt::Ro => Err(MemErr::Trap(Trap::MemoryFault)),
                PageProt::None => {
                    let pg_base = (first as u64) << shift;
                    if self.demand_limit > 0
                        && pg_base >= self.null_guard
                        && pg_base < self.demand_limit
                    {
                        Err(MemErr::PageFault(eff.max(pg_base)))
                    } else {
                        Err(MemErr::Trap(Trap::MemoryFault))
                    }
                }
            };
        }
        for pg in first..=last {
            match prots.get(pg).copied().unwrap_or(PageProt::None) {
                PageProt::Rw => {}
                PageProt::Ro if !write => {}
                PageProt::Ro => return Err(MemErr::Trap(Trap::MemoryFault)),
                PageProt::None => {
                    let pg_base = (pg as u64) << shift;
                    if self.demand_limit > 0
                        && pg_base >= self.null_guard
                        && pg_base < self.demand_limit
                    {
                        return Err(MemErr::PageFault(eff.max(pg_base)));
                    }
                    return Err(MemErr::Trap(Trap::MemoryFault));
                }
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn check_access(
        &self,
        addr: u64,
        offset: u64,
        width: u32,
        write: bool,
    ) -> Result<(&'a Region, u64), MemErr> {
        let (Some(region), Some(win)) = (self.region, self.window) else {
            return Err(MemErr::Trap(Trap::MemoryFault));
        };
        if self.demand_limit > 0 {
            let eff = addr
                .checked_add(offset)
                .ok_or(MemErr::Trap(Trap::MemoryFault))?;
            if eff < self.null_guard {
                return Err(MemErr::Trap(Trap::MemoryFault));
            }
            if eff < self.demand_limit {
                let end = eff
                    .checked_add(u64::from(width))
                    .ok_or(MemErr::Trap(Trap::MemoryFault))?;
                let check_end = end.min(self.demand_limit);
                self.check_page_prots(eff, check_end - eff, write)?;
            }
        }
        let eff = win
            .checked(addr, offset, width)
            .ok_or(MemErr::Trap(Trap::MemoryFault))?;
        if eff < self.null_guard {
            return Err(MemErr::Trap(Trap::MemoryFault));
        }
        self.check_page_prots(eff, u64::from(width), write)?;
        if write && !self.readonly_ranges.is_empty() {
            let end = eff + u64::from(width);
            for &(ro_start, ro_end) in self.readonly_ranges {
                if eff < ro_end && end > ro_start {
                    return Err(MemErr::Trap(Trap::MemoryFault));
                }
            }
        }
        Ok((region, eff))
    }

    #[inline(always)]
    fn check_read(&self, addr: u64, offset: u64, width: u32) -> Result<(&'a Region, u64), MemErr> {
        self.check_access(addr, offset, width, false)
    }

    #[inline(always)]
    fn check_write(&self, addr: u64, offset: u64, width: u32) -> Result<(&'a Region, u64), MemErr> {
        self.check_access(addr, offset, width, true)
    }

    #[inline]
    fn check_span(&self, ptr: u64, len: u64, write: bool) -> Result<&'a Region, MemErr> {
        let (Some(region), Some(win)) = (self.region, self.window) else {
            return Err(MemErr::Trap(Trap::MemoryFault));
        };
        if len == 0 {
            return Ok(region);
        }
        let eff = win
            .span_checked(ptr, len)
            .ok_or(MemErr::Trap(Trap::MemoryFault))?;
        if eff < self.null_guard {
            return Err(MemErr::Trap(Trap::MemoryFault));
        }
        let end = eff
            .checked_add(len)
            .ok_or(MemErr::Trap(Trap::MemoryFault))?;
        if end > win.mapped() {
            return Err(MemErr::Trap(Trap::MemoryFault));
        }
        self.check_page_prots(eff, len, write)?;
        if write && !self.readonly_ranges.is_empty() {
            for &(ro_start, ro_end) in self.readonly_ranges {
                if eff < ro_end && end > ro_start {
                    return Err(MemErr::Trap(Trap::MemoryFault));
                }
            }
        }
        Ok(region)
    }

    #[inline]
    fn confine_for_notify(&self, addr: u64) -> Result<u64, Trap> {
        let Some(win) = self.window else {
            return Err(Trap::MemoryFault);
        };
        win.checked_reserved(addr, 0, 1).ok_or(Trap::MemoryFault)
    }

    #[inline]
    fn lookup_backed(&self, pg: u64) -> Option<(&dyn SharedBacking, u64)> {
        if !self.backed_flat.is_empty() {
            let rel = pg.checked_sub(self.backed_base_page)? as usize;
            let bp = self.backed_flat.get(rel)?.as_ref()?;
            return Some((bp.backing.as_ref(), bp.region_off));
        }
        let bp = self.backed_pages?.get(&pg)?;
        Some((bp.backing.as_ref(), bp.region_off))
    }

    #[inline]
    fn read_bytes_raw(&self, region: &Region, eff: u64, out: &mut [u8]) -> Result<(), MemErr> {
        if self.backed_pages.is_none() && self.backed_flat.is_empty() {
            region.read_into(eff, out);
            return Ok(());
        }
        let page = self.page();
        let shift = page.trailing_zeros();
        let mask = page - 1;
        let mut cur = eff;
        let mut done = 0usize;
        while done < out.len() {
            let pg = cur >> shift;
            let pg_off = cur & mask;
            let chunk = ((page - pg_off) as usize).min(out.len() - done);
            if let Some((backing, region_off)) = self.lookup_backed(pg) {
                if !backing.try_read_into(region_off + pg_off, &mut out[done..done + chunk]) {
                    return Err(MemErr::Trap(Trap::MemoryFault));
                }
            } else {
                region.read_into(cur, &mut out[done..done + chunk]);
            }
            cur += chunk as u64;
            done += chunk;
        }
        Ok(())
    }

    #[inline]
    fn write_bytes_raw(&self, region: &Region, eff: u64, src: &[u8]) -> Result<(), MemErr> {
        if self.backed_pages.is_none() && self.backed_flat.is_empty() {
            region.write_from(eff, src);
            return Ok(());
        }
        let page = self.page();
        let shift = page.trailing_zeros();
        let mask = page - 1;
        let mut cur = eff;
        let mut done = 0usize;
        while done < src.len() {
            let pg = cur >> shift;
            let pg_off = cur & mask;
            let chunk = ((page - pg_off) as usize).min(src.len() - done);
            if let Some((backing, region_off)) = self.lookup_backed(pg) {
                if !backing.try_write_from(region_off + pg_off, &src[done..done + chunk]) {
                    return Err(MemErr::Trap(Trap::MemoryFault));
                }
            } else {
                region.write_from(cur, &src[done..done + chunk]);
            }
            cur += chunk as u64;
            done += chunk;
        }
        Ok(())
    }

    #[inline]
    fn read_word_raw(&self, region: &Region, eff: u64, width: u32) -> Result<u64, MemErr> {
        if self.backed_pages.is_none() && self.backed_flat.is_empty() {
            return Ok(region.read_word(eff, width));
        }
        let page = self.page();
        let pg_off = eff & (page - 1);
        if pg_off + u64::from(width) <= page {
            let pg = eff >> page.trailing_zeros();
            if let Some((backing, region_off)) = self.lookup_backed(pg) {
                return backing
                    .try_read_word(region_off + pg_off, width)
                    .ok_or(MemErr::Trap(Trap::MemoryFault));
            }
            return Ok(region.read_word(eff, width));
        }
        let mut buf = [0u8; 8];
        self.read_bytes_raw(region, eff, &mut buf[..width as usize])?;
        Ok(u64::from_le_bytes(buf))
    }

    #[inline]
    fn write_word_raw(
        &self,
        region: &Region,
        eff: u64,
        width: u32,
        val: u64,
    ) -> Result<(), MemErr> {
        if self.backed_pages.is_none() && self.backed_flat.is_empty() {
            region.write_word(eff, width, val);
            return Ok(());
        }
        let page = self.page();
        let pg_off = eff & (page - 1);
        if pg_off + u64::from(width) <= page {
            let pg = eff >> page.trailing_zeros();
            if let Some((backing, region_off)) = self.lookup_backed(pg) {
                if !backing.try_write_word(region_off + pg_off, width, val) {
                    return Err(MemErr::Trap(Trap::MemoryFault));
                }
                return Ok(());
            }
            region.write_word(eff, width, val);
            return Ok(());
        }
        let bytes = val.to_le_bytes();
        self.write_bytes_raw(region, eff, &bytes[..width as usize])
    }

    #[inline]
    fn copy_within_raw(&self, region: &Region, d: u64, s: u64, n: u64) -> Result<(), MemErr> {
        if n == 0 || d == s {
            return Ok(());
        }
        if self.backed_pages.is_none() && self.backed_flat.is_empty() {
            region.copy_within(d, s, n);
            return Ok(());
        }
        // `#2976`: bound host memory to a fixed 4 KiB stack buffer rather than allocating `n`
        // bytes per guest `mem.copy`. Small copies (<= 4 KiB) snapshot the entire source first
        // before writing; larger copies walk forward when `d < s` and backward when `d > s`,
        // matching `krt_mem_copy`'s `memmove` direction.
        let mut buf = [0u8; 4096];
        if n <= buf.len() as u64 {
            let k = n as usize;
            self.read_bytes_raw(region, s, &mut buf[..k])?;
            return self.write_bytes_raw(region, d, &buf[..k]);
        }
        if d < s {
            let mut off = 0u64;
            while off < n {
                let k = ((n - off) as usize).min(buf.len());
                self.read_bytes_raw(region, s + off, &mut buf[..k])?;
                self.write_bytes_raw(region, d + off, &buf[..k])?;
                off += k as u64;
            }
        } else {
            let mut rem = n;
            while rem > 0 {
                let k = (rem as usize).min(buf.len());
                let off = rem - k as u64;
                self.read_bytes_raw(region, s + off, &mut buf[..k])?;
                self.write_bytes_raw(region, d + off, &buf[..k])?;
                rem = off;
            }
        }
        Ok(())
    }

    #[inline]
    fn fill_raw(&self, region: &Region, d: u64, n: u64, b: u8) -> Result<(), MemErr> {
        if self.backed_pages.is_none() && self.backed_flat.is_empty() {
            region.fill(d, n, b);
            return Ok(());
        }
        let page = self.page();
        let shift = page.trailing_zeros();
        let mask = page - 1;
        let buf = [b; 4096];
        let mut cur = d;
        let mut rem = n;
        while rem > 0 {
            let pg = cur >> shift;
            let pg_off = cur & mask;
            let chunk = (page - pg_off).min(rem);
            if let Some((backing, region_off)) = self.lookup_backed(pg) {
                let mut left = chunk;
                let mut roff = region_off + pg_off;
                while left > 0 {
                    let k = (left as usize).min(buf.len());
                    if !backing.try_write_from(roff, &buf[..k]) {
                        return Err(MemErr::Trap(Trap::MemoryFault));
                    }
                    roff += k as u64;
                    left -= k as u64;
                }
            } else {
                region.fill(cur, chunk, b);
            }
            cur += chunk;
            rem -= chunk;
        }
        Ok(())
    }

    #[inline]
    fn atomic_load_raw(&self, region: &Region, eff: u64, width: u32) -> Result<u64, MemErr> {
        let page = self.page();
        if let Some((backing, region_off)) = self.lookup_backed(eff >> page.trailing_zeros()) {
            return backing
                .try_atomic_load(region_off + (eff & (page - 1)), width)
                .ok_or(MemErr::Trap(Trap::MemoryFault));
        }
        Ok(region.atomic_load(eff, width))
    }

    #[inline]
    fn atomic_store_raw(
        &self,
        region: &Region,
        eff: u64,
        width: u32,
        val: u64,
    ) -> Result<(), MemErr> {
        let page = self.page();
        if let Some((backing, region_off)) = self.lookup_backed(eff >> page.trailing_zeros()) {
            if !backing.try_atomic_store(region_off + (eff & (page - 1)), width, val) {
                return Err(MemErr::Trap(Trap::MemoryFault));
            }
            return Ok(());
        }
        region.atomic_store(eff, width, val);
        Ok(())
    }

    #[inline]
    fn atomic_rmw_raw(
        &self,
        region: &Region,
        eff: u64,
        width: u32,
        op: temen_ir::AtomicRmwOp,
        val: u64,
    ) -> Result<u64, MemErr> {
        let page = self.page();
        if let Some((backing, region_off)) = self.lookup_backed(eff >> page.trailing_zeros()) {
            let code = match op {
                temen_ir::AtomicRmwOp::Add => 0,
                temen_ir::AtomicRmwOp::Sub => 1,
                temen_ir::AtomicRmwOp::And => 2,
                temen_ir::AtomicRmwOp::Or => 3,
                temen_ir::AtomicRmwOp::Xor => 4,
                temen_ir::AtomicRmwOp::Xchg => 5,
            };
            return backing
                .try_atomic_rmw(region_off + (eff & (page - 1)), width, code, val)
                .ok_or(MemErr::Trap(Trap::MemoryFault));
        }
        Ok(region.atomic_rmw(eff, width, rmw_op(op), val))
    }

    #[inline]
    fn atomic_cmpxchg_raw(
        &self,
        region: &Region,
        eff: u64,
        width: u32,
        expected: u64,
        replacement: u64,
    ) -> Result<u64, MemErr> {
        let page = self.page();
        if let Some((backing, region_off)) = self.lookup_backed(eff >> page.trailing_zeros()) {
            return backing
                .try_atomic_cmpxchg(
                    region_off + (eff & (page - 1)),
                    width,
                    expected,
                    replacement,
                )
                .ok_or(MemErr::Trap(Trap::MemoryFault));
        }
        Ok(region.atomic_cmpxchg(eff, width, expected, replacement))
    }
}

const BC_SLOT_EMPTY: u64 = u64::MAX;

#[inline]
fn pack_bc_slot(unit_id: u32, func_idx: u32) -> u64 {
    (u64::from(unit_id) << 32) | u64::from(func_idx)
}

#[inline]
fn unpack_bc_slot(raw: u64) -> Option<(u32, u32)> {
    (raw != BC_SLOT_EMPTY).then_some(((raw >> 32) as u32, raw as u32))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BcSlotAlloc {
    Free,
    Reserved,
    Occupied,
}

/// Per-domain mutable indirect dispatch table (`#2680`-safe, `#![forbid(unsafe_code)]`) for
/// `Engine::Bytecode`.
///
/// Each slot atomically packs `(unit_id << 32) | func_idx` (or `BC_SLOT_EMPTY`). `units` is
/// append-only (`units[0]` = base module, `units[k]` = §22 guest-JIT unit `k`), so concurrent
/// One resolved `CallSym` target in a linked [`BytecodeGot`] (`#3192`).
#[derive(Clone, Copy, Debug)]
pub enum BytecodeGotCall {
    /// Direct cross-library call to `linked_codes[lib_idx].funcs[func_idx]`.
    LibFunc { lib_idx: u32, func_idx: u32 },
    /// Retained host capability import at domain merged manifest slot `domain_import_slot`.
    Import { domain_import_slot: u32 },
}

/// Immutable per-domain-instance Global Offset Table for a linked PIC library on `Engine::Bytecode`
/// (`#3192`). Mirrors Cranelift's `LibraryGot` layout 1:1.
#[derive(Clone, Debug)]
pub struct BytecodeGot {
    pub data_base: u64,
    pub tls_base: u64,
    pub data_top: u64,
    pub ref_func_base: u32,
    pub type_base: u32,
    pub data_syms: Box<[u64]>,
    pub ref_syms: Box<[u32]>,
    pub call_syms: Box<[BytecodeGotCall]>,
    pub import_slots: Box<[u32]>,
}

/// Sentinel `unit_id` returned by `PicThreadSpawn` (`func_idx` holds a `fn_table` slot index),
/// matching Cranelift's `PIC_SLOT_UNIT_ID`.
pub const PIC_SLOT_UNIT_ID: u32 = u32::MAX;

/// Per-domain mutable indirect dispatch table (`#2680`) for `Engine::Bytecode`.
///
/// Each slot packs `(unit_id, func_idx)` into one `AtomicU64` (`BC_SLOT_EMPTY` when empty) so
/// `Jit.install` / `Jit.uninstall` and `call.dyn` across parallel threads can never tear or
/// confuse types.
pub struct BytecodeFnTable {
    slots: Box<[AtomicU64]>,
    n_own: usize,
    base: Arc<Code>,
    /// Stage 4 linked PIC libraries (`unit_id == lib_idx`, lock-free slice lookup).
    linked_codes: Box<[Arc<Code>]>,
    /// Stage 4 per-library immutable GOTs aligned 1:1 with `linked_codes`.
    linked_gots: Box<[BytecodeGot]>,
    /// Fast gate so non-PIC and static-linked domains never touch `dynamic_gots`.
    has_dynamic_gots: AtomicBool,
    /// Append-only per-unit GOTs for dynamic §22 `Jit.compile_linked` PIC units (`#3192`).
    dynamic_gots: RwLock<Vec<Option<BytecodeGot>>>,
    units: RwLock<Vec<Arc<Code>>>,
    alloc: Mutex<Vec<BcSlotAlloc>>,
}

impl BytecodeFnTable {
    /// Allocate a per-domain bytecode dispatch table seeded with `base`'s own functions and padded
    /// to `max(next_pow2(base.funcs.len().max(1)), 1 << table_log2)` slots.
    pub fn new(base: Arc<Code>, table_log2: u8) -> Arc<BytecodeFnTable> {
        let clamped_log2 = table_log2.min(temen_ir::MAX_TABLE_LOG2);
        let min_len = 1usize << clamped_log2;
        let n_own = base.funcs.len();
        let len = n_own.max(1).next_power_of_two().max(min_len);
        let slots: Box<[AtomicU64]> = (0..len)
            .map(|i| {
                let v = if i < n_own {
                    pack_bc_slot(0, i as u32)
                } else {
                    BC_SLOT_EMPTY
                };
                AtomicU64::new(v)
            })
            .collect();
        let alloc: Vec<BcSlotAlloc> = (0..len)
            .map(|i| {
                if i < n_own {
                    BcSlotAlloc::Occupied
                } else if table_log2 == 0 {
                    BcSlotAlloc::Reserved
                } else {
                    BcSlotAlloc::Free
                }
            })
            .collect();
        Arc::new(BytecodeFnTable {
            slots,
            n_own,
            base: Arc::clone(&base),
            linked_codes: Box::new([]),
            linked_gots: Box::new([]),
            has_dynamic_gots: AtomicBool::new(false),
            dynamic_gots: RwLock::new(Vec::new()),
            units: RwLock::new(vec![base]),
            alloc: Mutex::new(alloc),
        })
    }

    /// Build a per-domain [`BytecodeFnTable`] for Stage 4 compile-once PIC shared libraries
    /// (`#3192`), assigning contiguous dispatch slots `[fbases[i] .. fbases[i] + n)` and storing
    /// each library's immutable [`BytecodeGot`] lock-free by `unit_id == lib_idx`.
    pub fn new_linked(
        libs: Vec<Arc<Code>>,
        gots: Vec<BytecodeGot>,
        entry_lib: usize,
        table_log2: u8,
    ) -> (Arc<BytecodeFnTable>, Vec<u32>) {
        assert!(!libs.is_empty());
        assert_eq!(libs.len(), gots.len());
        let mut fbases: Vec<u32> = Vec::with_capacity(libs.len());
        let mut total_funcs: usize = 0;
        for lib in &libs {
            fbases.push(total_funcs as u32);
            total_funcs += lib.funcs.len();
        }
        let clamped_log2 = table_log2.min(temen_ir::MAX_TABLE_LOG2);
        let min_len = 1usize << clamped_log2;
        let len = total_funcs.max(1).next_power_of_two().max(min_len);
        let mut slots_vec: Vec<AtomicU64> =
            (0..len).map(|_| AtomicU64::new(BC_SLOT_EMPTY)).collect();
        for (lib_idx, lib) in libs.iter().enumerate() {
            let fbase = fbases[lib_idx] as usize;
            for fi in 0..lib.funcs.len() {
                slots_vec[fbase + fi] = AtomicU64::new(pack_bc_slot(lib_idx as u32, fi as u32));
            }
        }
        let alloc: Vec<BcSlotAlloc> = (0..len)
            .map(|i| {
                if i < total_funcs {
                    BcSlotAlloc::Occupied
                } else if table_log2 == 0 {
                    BcSlotAlloc::Reserved
                } else {
                    BcSlotAlloc::Free
                }
            })
            .collect();
        let base = Arc::clone(&libs[entry_lib]);
        let units = libs.clone();
        let table = Arc::new(BytecodeFnTable {
            slots: slots_vec.into_boxed_slice(),
            n_own: total_funcs,
            base,
            linked_codes: libs.into_boxed_slice(),
            linked_gots: gots.into_boxed_slice(),
            has_dynamic_gots: AtomicBool::new(false),
            dynamic_gots: RwLock::new(Vec::new()),
            units: RwLock::new(units),
            alloc: Mutex::new(alloc),
        });
        (table, fbases)
    }

    #[inline]
    pub fn is_linked(&self) -> bool {
        !self.linked_gots.is_empty()
    }

    #[inline]
    pub fn linked_count(&self) -> usize {
        self.linked_codes.len()
    }

    #[inline]
    pub fn linked_codes(&self) -> &[Arc<Code>] {
        &self.linked_codes
    }

    #[inline]
    pub fn linked_gots(&self) -> &[BytecodeGot] {
        &self.linked_gots
    }

    #[inline]
    pub fn linked_got(&self, unit_id: u32) -> Option<&BytecodeGot> {
        self.linked_gots.get(unit_id as usize)
    }

    #[cold]
    #[inline(never)]
    fn pic_data_base(&self, unit_id: u32, tls: bool) -> Option<u64> {
        if let Some(g) = self.linked_gots.get(unit_id as usize) {
            return Some(if tls { g.tls_base } else { g.data_base });
        }
        if self.has_dynamic_gots.load(Ordering::Acquire) {
            let gots = self.dynamic_gots.read().unwrap_or_else(|p| p.into_inner());
            let g = gots.get(unit_id as usize)?.as_ref()?;
            return Some(if tls { g.tls_base } else { g.data_base });
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn pic_data_sym(&self, unit_id: u32, sym_idx: u32) -> Option<u64> {
        if let Some(g) = self.linked_gots.get(unit_id as usize) {
            return g.data_syms.get(sym_idx as usize).copied();
        }
        if self.has_dynamic_gots.load(Ordering::Acquire) {
            let gots = self.dynamic_gots.read().unwrap_or_else(|p| p.into_inner());
            let g = gots.get(unit_id as usize)?.as_ref()?;
            return g.data_syms.get(sym_idx as usize).copied();
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn pic_data_top(&self, unit_id: u32) -> Option<u64> {
        if let Some(g) = self.linked_gots.get(unit_id as usize) {
            return Some(g.data_top);
        }
        if self.has_dynamic_gots.load(Ordering::Acquire) {
            let gots = self.dynamic_gots.read().unwrap_or_else(|p| p.into_inner());
            let g = gots.get(unit_id as usize)?.as_ref()?;
            return Some(g.data_top);
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn pic_ref_func_base(&self, unit_id: u32) -> Option<u32> {
        if let Some(g) = self.linked_gots.get(unit_id as usize) {
            return Some(g.ref_func_base);
        }
        if self.has_dynamic_gots.load(Ordering::Acquire) {
            let gots = self.dynamic_gots.read().unwrap_or_else(|p| p.into_inner());
            let g = gots.get(unit_id as usize)?.as_ref()?;
            return Some(g.ref_func_base);
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn pic_ref_sym(&self, unit_id: u32, sym_idx: u32) -> Option<u32> {
        if let Some(g) = self.linked_gots.get(unit_id as usize) {
            return g.ref_syms.get(sym_idx as usize).copied();
        }
        if self.has_dynamic_gots.load(Ordering::Acquire) {
            let gots = self.dynamic_gots.read().unwrap_or_else(|p| p.into_inner());
            let g = gots.get(unit_id as usize)?.as_ref()?;
            return g.ref_syms.get(sym_idx as usize).copied();
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn pic_call_sym(&self, unit_id: u32, sym_idx: u32) -> Option<BytecodeGotCall> {
        if let Some(g) = self.linked_gots.get(unit_id as usize) {
            return g.call_syms.get(sym_idx as usize).copied();
        }
        if self.has_dynamic_gots.load(Ordering::Acquire) {
            let gots = self.dynamic_gots.read().unwrap_or_else(|p| p.into_inner());
            let g = gots.get(unit_id as usize)?.as_ref()?;
            return g.call_syms.get(sym_idx as usize).copied();
        }
        None
    }

    #[cold]
    #[inline(never)]
    fn pic_call_target_code(&self, lib_idx: u32) -> Option<Arc<Code>> {
        self.get_unit(lib_idx)
    }

    #[inline]
    pub fn linked_code(&self, unit_id: u32) -> Option<&Arc<Code>> {
        self.linked_codes.get(unit_id as usize)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    pub fn n_own(&self) -> usize {
        self.n_own
    }

    /// Append a compiled §22 guest-JIT unit to the domain's append-only unit registry and return
    /// its `unit_id >= 1`.
    pub fn register_unit(&self, code: Arc<Code>) -> u32 {
        let mut units = self.units.write().unwrap_or_else(|p| p.into_inner());
        let id = units.len() as u32;
        units.push(code);
        id
    }

    /// Append a dynamic §22 `Jit.compile_linked` PIC unit and its per-instance [`BytecodeGot`]
    /// (`#3192`), returning its assigned `unit_id`.
    pub fn register_pic_unit(&self, code: Arc<Code>, got: BytecodeGot) -> u32 {
        let mut units = self.units.write().unwrap_or_else(|p| p.into_inner());
        let id = units.len() as u32;
        units.push(code);
        let mut gots = self.dynamic_gots.write().unwrap_or_else(|p| p.into_inner());
        if gots.len() <= id as usize {
            gots.resize(id as usize + 1, None);
        }
        gots[id as usize] = Some(got);
        self.has_dynamic_gots.store(true, Ordering::Release);
        id
    }

    /// Look up the compiled [`Code`] for `unit_id` (`0` = base module or linked library 0, `>= 1`
    /// = linked library or §22 unit).
    pub fn get_unit(&self, unit_id: u32) -> Option<Arc<Code>> {
        if self.linked_gots.is_empty() && unit_id == 0 {
            return Some(Arc::clone(&self.base));
        }
        if let Some(c) = self.linked_codes.get(unit_id as usize) {
            return Some(Arc::clone(c));
        }
        let units = self.units.read().unwrap_or_else(|p| p.into_inner());
        units.get(unit_id as usize).cloned()
    }

    /// Fast zero-`Arc` indirect call check for same-unit calls inside `run_hot`.
    #[inline]
    fn resolve_indirect_same_unit(
        &self,
        cur_unit_id: u32,
        cur_code: &Code,
        idx: i32,
        expected: TypeId,
    ) -> IndirectFast {
        let mask = (self.slots.len() - 1) as u32;
        let slot = (idx as u32) & mask;
        let Some((unit_id, func_idx)) =
            unpack_bc_slot(self.slots[slot as usize].load(Ordering::Acquire))
        else {
            return IndirectFast::Trap;
        };
        if unit_id != cur_unit_id {
            return IndirectFast::CrossUnit;
        }
        match cur_code.func_type_ids.get(func_idx as usize) {
            Some(&got) if got == expected => IndirectFast::SameUnit(func_idx),
            _ => IndirectFast::Trap,
        }
    }

    /// Resolve a `call.dyn` index with power-of-two masking and canonical 64-bit structural
    /// [`TypeId`] check. Returns `(unit_code_if_needed, unit_id, func_idx)`.
    pub fn resolve_indirect(
        &self,
        idx: i32,
        expected: TypeId,
    ) -> Option<(Option<Arc<Code>>, u32, u32)> {
        let mask = (self.slots.len() - 1) as u32;
        let slot = (idx as u32) & mask;
        let (unit_id, func_idx) =
            unpack_bc_slot(self.slots[slot as usize].load(Ordering::Acquire))?;
        if self.linked_gots.is_empty() && unit_id == 0 {
            let &got = self.base.func_type_ids.get(func_idx as usize)?;
            return (got == expected).then_some((None, 0, func_idx));
        }
        if let Some(lib) = self.linked_codes.get(unit_id as usize) {
            let &got = lib.func_type_ids.get(func_idx as usize)?;
            return (got == expected).then_some((Some(Arc::clone(lib)), unit_id, func_idx));
        }
        let unit = {
            let units = self.units.read().unwrap_or_else(|p| p.into_inner());
            Arc::clone(units.get(unit_id as usize)?)
        };
        let &got = unit.func_type_ids.get(func_idx as usize)?;
        (got == expected).then_some((Some(unit), unit_id, func_idx))
    }

    /// Resolve a live dispatch slot to `(unit_code, unit_id, func_idx)` (for `cont.new(funcref)`).
    pub fn resolve_slot(&self, slot: u32) -> Option<(Arc<Code>, u32, u32)> {
        let raw = self.slots.get(slot as usize)?.load(Ordering::Acquire);
        let (unit_id, func_idx) = unpack_bc_slot(raw)?;
        let code = self.get_unit(unit_id)?;
        Some((code, unit_id, func_idx))
    }

    /// Structural [`TypeId`] currently installed at `slot`, or `None` if OOB / empty.
    pub fn slot_type_id(&self, slot: u32) -> Option<TypeId> {
        let (code, _, func_idx) = self.resolve_slot(slot)?;
        code.func_type_ids.get(func_idx as usize).copied()
    }

    /// Install `(unit_id, func_idx)` into the first free padding slot `>= n_own`.
    pub fn install(&self, unit_id: u32, func_idx: u32) -> Option<u32> {
        let mut alloc = self.alloc.lock().unwrap_or_else(|p| p.into_inner());
        let slot = (self.n_own..alloc.len()).find(|&i| alloc[i] == BcSlotAlloc::Free)?;
        alloc[slot] = BcSlotAlloc::Occupied;
        self.slots[slot].store(pack_bc_slot(unit_id, func_idx), Ordering::Release);
        Some(slot as u32)
    }

    /// Install `(unit_id, func_idx)` at an explicit slot `>= n_own` (thaw re-apply).
    pub fn install_at(&self, slot: u32, unit_id: u32, func_idx: u32) -> bool {
        let idx = slot as usize;
        if idx < self.n_own || idx >= self.slots.len() {
            return false;
        }
        let mut alloc = self.alloc.lock().unwrap_or_else(|p| p.into_inner());
        if alloc[idx] != BcSlotAlloc::Free {
            return false;
        }
        alloc[idx] = BcSlotAlloc::Occupied;
        self.slots[idx].store(pack_bc_slot(unit_id, func_idx), Ordering::Release);
        true
    }

    /// Atomically reserve `count` free padding slots `>= n_own` for a §22 unit's `ref.func` table.
    pub fn reserve_slots(&self, count: usize) -> Option<Vec<u32>> {
        let mut alloc = self.alloc.lock().unwrap_or_else(|p| p.into_inner());
        let free: Vec<usize> = (self.n_own..alloc.len())
            .filter(|&i| alloc[i] == BcSlotAlloc::Free)
            .take(count)
            .collect();
        if free.len() < count {
            return None;
        }
        for &s in &free {
            alloc[s] = BcSlotAlloc::Reserved;
        }
        Some(free.into_iter().map(|s| s as u32).collect())
    }

    /// Atomically reserve a **contiguous** run `[base .. base + count)` of free padding slots
    /// `>= n_own` for a dynamic PIC unit (`got.ref_func_base = base`, `#3192`).
    pub fn reserve_contiguous_slots(&self, count: usize) -> Option<Vec<u32>> {
        if count == 0 {
            return Some(Vec::new());
        }
        let mut alloc = self.alloc.lock().unwrap_or_else(|p| p.into_inner());
        let len = alloc.len();
        let mut run_start = self.n_own;
        let mut run_len = 0usize;
        for i in self.n_own..len {
            if alloc[i] == BcSlotAlloc::Free {
                if run_len == 0 {
                    run_start = i;
                }
                run_len += 1;
                if run_len == count {
                    let end = run_start + count;
                    for s in run_start..end {
                        alloc[s] = BcSlotAlloc::Reserved;
                    }
                    return Some((run_start as u32..end as u32).collect());
                }
            } else {
                run_len = 0;
            }
        }
        None
    }

    /// Reserve explicit slot indices (thaw reconstruction for units with persisted `ref_slots`).
    pub fn reserve_exact_slots(&self, slots: &[u32]) -> bool {
        let mut alloc = self.alloc.lock().unwrap_or_else(|p| p.into_inner());
        for &s in slots {
            let idx = s as usize;
            if idx < self.n_own || idx >= alloc.len() || alloc[idx] != BcSlotAlloc::Free {
                return false;
            }
        }
        for i in 0..slots.len() {
            if slots[i + 1..].contains(&slots[i]) {
                return false;
            }
        }
        for &s in slots {
            alloc[s as usize] = BcSlotAlloc::Reserved;
        }
        true
    }

    /// Release previously reserved slots if compilation or data-image write fails.
    pub fn cancel_reserved_slots(&self, slots: &[u32]) {
        let mut alloc = self.alloc.lock().unwrap_or_else(|p| p.into_inner());
        for &s in slots {
            let idx = s as usize;
            if idx >= self.n_own && idx < alloc.len() && alloc[idx] == BcSlotAlloc::Reserved {
                alloc[idx] = BcSlotAlloc::Free;
            }
        }
    }

    /// Publish all functions of `unit_id` into its reserved slots (`slots[i]` -> `(unit_id, i)`).
    pub fn publish_reserved_slots(&self, slots: &[u32], unit_id: u32) {
        let mut alloc = self.alloc.lock().unwrap_or_else(|p| p.into_inner());
        for (fi, &s) in slots.iter().enumerate() {
            let idx = s as usize;
            if idx >= self.n_own && idx < alloc.len() {
                alloc[idx] = BcSlotAlloc::Occupied;
                self.slots[idx].store(pack_bc_slot(unit_id, fi as u32), Ordering::Release);
            }
        }
    }

    /// Clear an installed slot `>= n_own` back to `BC_SLOT_EMPTY`.
    pub fn uninstall(&self, slot: u32) -> bool {
        let idx = slot as usize;
        if idx < self.n_own || idx >= self.slots.len() {
            return false;
        }
        let mut alloc = self.alloc.lock().unwrap_or_else(|p| p.into_inner());
        if alloc[idx] != BcSlotAlloc::Occupied {
            return false;
        }
        self.slots[idx].store(BC_SLOT_EMPTY, Ordering::Release);
        alloc[idx] = BcSlotAlloc::Free;
        true
    }
}

#[derive(Clone, Copy)]
enum IndirectFast {
    SameUnit(u32),
    CrossUnit,
    Trap,
}

#[cold]
#[inline(never)]
fn grow_regs(regs: &mut Vec<Reg>, need: usize) {
    regs.resize(need, Reg::default());
}

#[cold]
#[inline(never)]
fn apply_aliasing_edge(regs: &mut [Reg], scratch: &mut Vec<Reg>, moves: &[RegMove], base: usize) {
    scratch.clear();
    for mv in moves {
        scratch.push(regs[base + mv.src as usize]);
    }
    for (mv, &val) in moves.iter().zip(scratch.iter()) {
        regs[base + mv.dst as usize] = val;
    }
}

const FRAME_JIT_INVOKE: u8 = 1;

#[derive(Clone, Copy, Debug)]
struct Frame {
    unit_id: u32,
    func: u32,
    pc: u32,
    num_regs: u32,
    base_reg: usize,
    /// Where to write results in the *caller's* register window (`usize::MAX` for root frame).
    ret_dst: usize,
    /// Bitflags: `FRAME_JIT_INVOKE` (pushed by `Jit.invoke`, floors `longjmp`) and
    /// `FRAME_INVOKE_BARRIER` (strict `Jit.invoke` barrier, forbids `Instantiator`/`suspend`).
    invoke_flags: u8,
}

/// One intra-Context `setjmp` checkpoint (never crosses Context boundaries).
#[derive(Clone, Debug)]
struct SetJmpCheckpoint {
    token: u64,
    frame_depth: usize,
    resume_pc: u32,
    dst_reg: usize,
    saved_regs: Vec<Reg>,
}

/// Pending destination register(s) waiting on a kernel step result before resuming.
#[derive(Clone, Copy, Debug)]
struct PendingResult {
    base_reg: usize,
    dst_reg: u32,
    count: u8,
    /// PC of the op that yielded (for `rewind_for_reexec` per Invariant 7).
    op_pc: u32,
}

/// Mutable execution state of one `Engine::Bytecode` context (Root, Thread, GuestFiber, or
/// ServeHandler). Owned exclusively by the Carrier while running; zero locks on the hot loop.
///
/// Boxed internally (`size_of::<ExecState>() == size_of::<usize>()`) so swapping contexts on
/// `cont.resume` / `suspend` / `svc.wait` is an 8-byte pointer move instead of copying ~200 bytes.
#[derive(Clone, Debug)]
pub struct ExecState(Box<ExecStateInner>);

const _: () = assert!(core::mem::size_of::<ExecState>() == core::mem::size_of::<usize>());

#[derive(Clone, Debug)]
struct ExecStateInner {
    regs: Vec<Reg>,
    frames: Vec<Frame>,
    /// LIFO stack of `(frame_index, Arc<Code>)` for non-base frames (§22 guest-JIT units and
    /// Stage 4 PIC libraries). Empty on plain base-module runs so `Frame` stays `Copy` with zero
    /// `Arc` refcounting or `Drop` glue in the hot call/return loop.
    frame_units: Vec<(usize, Arc<Code>)>,
    /// Whether the very first function entry safepoint still needs to be charged.
    entry_pending_safepoint: bool,
    pending: Option<PendingResult>,
    setjmps: Vec<SetJmpCheckpoint>,
    next_setjmp_token: u64,
    scratch_moves: Vec<Reg>,
    /// 1-indexed `frames.len()` depth of each live injected async upcall frame (e.g. POSIX signal
    /// handler). Popped on normal `Return` or unwound past by `LongJmp` (`Step::UpcallFinished`).
    upcall_frames: Vec<usize>,
    /// Optional browser wasm-JIT tier-up tracker (`None` on all non-tier-up paths).
    tierup: Option<Box<crate::tierup::TierUpTracker>>,
    /// True when this `ExecState` drives a `GuestFiber` (`(i64, i64) -> i64`); top-level return
    /// emits `Step::FiberReturn { val }` with zero heap allocation.
    is_fiber: bool,
    /// Staged arguments for the active `Step::CallCap` boundary (`[..nargs]`), keeping `Step`
    /// <= 32 bytes and avoiding 128-byte zero-fill/memcpy per hostcall.
    cap_args: [i64; MAX_CAP_ARGS],
}

impl ExecStateInner {
    #[inline]
    fn ensure_regs(&mut self, need: usize) {
        if need > self.regs.len() {
            grow_regs(&mut self.regs, need);
        }
    }

    #[inline]
    fn next_reg_base(&self) -> usize {
        self.frames
            .last()
            .map_or(0, |fr| fr.base_reg + fr.num_regs as usize)
    }

    #[inline]
    fn frame_code<'a>(&'a self, frame_idx: usize, base: &'a Code) -> &'a Code {
        if self.frame_units.is_empty() {
            return base;
        }
        self.frame_code_slow(frame_idx, base)
    }

    #[cold]
    #[inline(never)]
    fn frame_code_slow<'a>(&'a self, frame_idx: usize, base: &'a Code) -> &'a Code {
        for &(idx, ref arc) in self.frame_units.iter().rev() {
            if idx == frame_idx {
                return arc.as_ref();
            }
            if idx < frame_idx {
                break;
            }
        }
        base
    }

    #[inline]
    fn frame_unit_arc(&self, frame_idx: usize) -> Option<Arc<Code>> {
        if self.frame_units.is_empty() {
            return None;
        }
        for &(idx, ref arc) in self.frame_units.iter().rev() {
            if idx == frame_idx {
                return Some(Arc::clone(arc));
            }
            if idx < frame_idx {
                break;
            }
        }
        None
    }

    #[inline]
    fn push_frame_unit(&mut self, frame_idx: usize, unit: Option<Arc<Code>>) {
        if let Some(arc) = unit {
            self.frame_units.push((frame_idx, arc));
        }
    }

    #[inline]
    fn set_top_frame_unit(&mut self, unit: Option<Arc<Code>>) {
        let Some(top_idx) = self.frames.len().checked_sub(1) else {
            return;
        };
        if self
            .frame_units
            .last()
            .is_some_and(|&(idx, _)| idx == top_idx)
        {
            self.frame_units.pop();
        }
        if let Some(arc) = unit {
            self.frame_units.push((top_idx, arc));
        }
    }

    #[inline]
    fn truncate_frame_units(&mut self, new_frame_len: usize) {
        if !self.frame_units.is_empty() {
            while self
                .frame_units
                .last()
                .is_some_and(|&(idx, _)| idx >= new_frame_len)
            {
                self.frame_units.pop();
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn crosses_jit_invoke(&self, frame_depth: usize) -> bool {
        self.frames[frame_depth..]
            .iter()
            .any(|f| (f.invoke_flags & FRAME_JIT_INVOKE) != 0)
    }

    #[inline(always)]
    fn apply_edge(&mut self, moves: &[RegMove], base: usize, edge: &BranchEdge) {
        let len = edge.moves_len as usize;
        if len == 0 {
            return;
        }
        let start = edge.moves_start as usize;
        if !edge.aliasing {
            if len == 1 {
                let mv = moves[start];
                self.regs[base + mv.dst as usize] = self.regs[base + mv.src as usize];
            } else if len == 2 {
                let m0 = moves[start];
                let m1 = moves[start + 1];
                self.regs[base + m0.dst as usize] = self.regs[base + m0.src as usize];
                self.regs[base + m1.dst as usize] = self.regs[base + m1.src as usize];
            } else {
                for mv in &moves[start..start + len] {
                    self.regs[base + mv.dst as usize] = self.regs[base + mv.src as usize];
                }
            }
            return;
        }
        apply_aliasing_edge(
            &mut self.regs,
            &mut self.scratch_moves,
            &moves[start..start + len],
            base,
        );
    }
}

impl ExecState {
    /// Prepare a fresh execution state positioned at the entry of `code.funcs[func_idx]`.
    pub fn new_entry(code: &Code, func_idx: u32, args: &[i64]) -> Result<ExecState, Trap> {
        Self::new_entry_inner(None, 0, code, func_idx, args)
    }

    /// Prepare a fresh execution state positioned at `unit_code.funcs[func_idx]` for a §22
    /// guest-JIT unit (`unit_id >= 1`, e.g. `thread.spawn` from an invoked/installed unit).
    pub fn new_unit_entry(
        unit_code: Arc<Code>,
        unit_id: u32,
        func_idx: u32,
        args: &[i64],
    ) -> Result<ExecState, Trap> {
        let f_ref: &Code = &unit_code;
        let mut s = Self::new_entry_inner(None, unit_id, f_ref, func_idx, args)?;
        s.0.push_frame_unit(0, Some(unit_code));
        Ok(s)
    }

    fn new_entry_inner(
        unit_code: Option<Arc<Code>>,
        unit_id: u32,
        code: &Code,
        func_idx: u32,
        args: &[i64],
    ) -> Result<ExecState, Trap> {
        let f = code
            .funcs
            .get(func_idx as usize)
            .ok_or(Trap::IndirectCallType)?;
        if args.len() != f.num_params as usize {
            return Err(Trap::IndirectCallType);
        }
        let mut regs = vec![Reg::default(); f.num_regs as usize];
        for (i, &a) in args.iter().enumerate() {
            regs[i] = Reg::from_i64(a);
        }
        let mut frame_units = Vec::new();
        if let Some(arc) = unit_code {
            frame_units.push((0, arc));
        }
        Ok(ExecState(Box::new(ExecStateInner {
            regs,
            frames: vec![Frame {
                unit_id,
                func: func_idx,
                pc: 0,
                num_regs: f.num_regs,
                base_reg: 0,
                ret_dst: usize::MAX,
                invoke_flags: 0,
            }],
            frame_units,
            entry_pending_safepoint: true,
            pending: None,
            setjmps: Vec::new(),
            next_setjmp_token: temen_ir::SETJMP_INITIAL_TOKEN,
            scratch_moves: Vec::new(),
            upcall_frames: Vec::new(),
            tierup: None,
            is_fiber: false,
            cap_args: [0i64; MAX_CAP_ARGS],
        })))
    }

    /// Borrow the `nargs` staged `Step::CallCap` arguments directly from this `ExecState`.
    #[inline]
    pub fn cap_args(&self, nargs: u8) -> &[i64] {
        let len = (nargs as usize).min(MAX_CAP_ARGS);
        &self.0.cap_args[..len]
    }

    /// Copy the staged `Step::CallCap` argument buffer (for cold paths like JIT unit invocation
    /// that also need `&mut ExecState`).
    #[inline]
    pub fn cap_args_copy(&self) -> [i64; MAX_CAP_ARGS] {
        self.0.cap_args
    }

    /// Attach wasm-JIT tier-up tracking for program `module` under `emit`.
    pub fn set_tierup(&mut self, module: u32, emit: crate::tierup::ProgramEmit) {
        self.0.tierup = Some(Box::new(crate::tierup::TierUpTracker::new(module, emit)));
    }

    /// Return the attached tier-up `(module, emit)` configuration, if any.
    pub fn tierup_info(&self) -> Option<(u32, crate::tierup::ProgramEmit)> {
        self.0
            .tierup
            .as_ref()
            .map(|tu| (tu.module, tu.emit.clone()))
    }

    /// Temporarily detach the tier-up tracker (e.g. to lend it to a `ServeHandler` fiber).
    pub fn take_tierup(&mut self) -> Option<Box<crate::tierup::TierUpTracker>> {
        self.0.tierup.take()
    }

    /// Restore a previously detached tier-up tracker.
    pub fn restore_tierup(&mut self, tu: Option<Box<crate::tierup::TierUpTracker>>) {
        self.0.tierup = tu;
    }

    /// True if this task's attached tier-up emit carries per-access page checks (`#750`).
    #[inline]
    pub fn tierup_page_checked(&self) -> bool {
        self.0
            .tierup
            .as_ref()
            .is_some_and(|tu| tu.emit.page_checked)
    }

    /// Record an emitted tier-up call returning after burning `work` safepoints (`#2474`).
    pub fn emitted_returned(&mut self, module: u32, func: u32, work: u64) {
        if let Some(ref mut tu) = self.0.tierup {
            tu.emitted_returned(module, func, work);
        }
    }

    /// Decline a [`Step::TierUp`] pause (e.g. window not tier-up representable) and push an
    /// ordinary interpreted frame for `code.funcs[func](args)` into the pending destination.
    pub fn decline_tierup(
        &mut self,
        code: &Code,
        func: u32,
        args: &[i64],
        max_call_depth: usize,
    ) -> Result<(), Trap> {
        let s = &mut *self.0;
        let Some(callee) = code.funcs.get(func as usize) else {
            return Err(Trap::IndirectCallType);
        };
        let Some(p) = s.pending.take() else {
            return Err(Trap::Malformed);
        };
        if args.len() != callee.num_params as usize || p.count != callee.num_results {
            return Err(Trap::Malformed);
        }
        if s.frames.len() >= max_call_depth {
            return Err(Trap::StackOverflow);
        }
        let new_base = s.next_reg_base();
        s.ensure_regs(new_base + callee.num_regs as usize);
        for (i, &a) in args.iter().enumerate() {
            s.regs[new_base + i] = Reg::from_i64(a);
        }
        s.frames.push(Frame {
            unit_id: 0,
            func,
            pc: 0,
            num_regs: callee.num_regs,
            base_reg: new_base,
            ret_dst: p.base_reg + p.dst_reg as usize,
            invoke_flags: 0,
        });
        if let Some(ref mut tu) = s.tierup {
            if tu.samples_interp(func) {
                tu.enter_interp(s.frames.len(), func);
            }
        }
        Ok(())
    }

    /// Decision 31 (#3155): push an ordinary call frame for a §22 `Jit.invoke` unit entry
    /// (`unit_code.funcs[0](args)`) directly onto this `ExecState`'s call stack, writing its
    /// results into the pending `Step::CallCap` destination registers on return.
    ///
    /// Charges the IR-anchored function-entry safepoint (1 unit of fuel + poll check) on the next
    /// `step`, matching `BcOp::Call` and Cranelift's function-entry `emit_safepoint` bit-for-bit.
    pub fn push_invoke_frame(
        &mut self,
        unit_code: Arc<Code>,
        unit_id: u32,
        args: &[i64],
        max_call_depth: usize,
    ) -> Result<(), Trap> {
        let s = &mut *self.0;
        let Some(callee) = unit_code.funcs.first() else {
            return Err(Trap::CapFault);
        };
        let Some(p) = s.pending.take() else {
            return Err(Trap::CapFault);
        };
        if args.len() != callee.num_params as usize || p.count != callee.num_results {
            return Err(Trap::CapFault);
        }
        if s.frames.len() >= max_call_depth {
            return Err(Trap::StackOverflow);
        }
        let num_regs = callee.num_regs;
        let new_base = s.next_reg_base();
        s.ensure_regs(new_base + num_regs as usize);
        for (i, &a) in args.iter().enumerate() {
            s.regs[new_base + i] = Reg::from_i64(a);
        }
        let frame_idx = s.frames.len();
        s.frames.push(Frame {
            unit_id,
            func: 0,
            pc: 0,
            num_regs,
            base_reg: new_base,
            ret_dst: p.base_reg + p.dst_reg as usize,
            invoke_flags: FRAME_JIT_INVOKE,
        });
        s.push_frame_unit(frame_idx, Some(unit_code));
        s.entry_pending_safepoint = true;
        Ok(())
    }

    /// Current call-stack depth (`0` when finished).
    #[inline]
    pub fn frame_depth(&self) -> usize {
        self.0.frames.len()
    }

    /// Current `(func, pc)` of the top frame, if any.
    #[inline]
    pub fn current_pc(&self) -> Option<(u32, u32)> {
        self.0.frames.last().map(|f| (f.func, f.pc))
    }

    /// Current `(func, block, inst)` IR PC of the top frame, if any.
    pub fn current_ir_pc(&self, code: &Code) -> Option<crate::debug::IrPc> {
        let s = &*self.0;
        let idx = s.frames.len().checked_sub(1)?;
        let fr = s.frames.get(idx)?;
        let cur = s.frame_code(idx, code);
        let cf = cur.funcs.get(fr.func as usize)?;
        let pc = s.pending.as_ref().map_or(fr.pc, |p| p.op_pc);
        let &(block, inst) = cf.pc_to_ir.get(pc as usize)?;
        Some(crate::debug::IrPc {
            func: fr.func,
            block,
            inst,
        })
    }

    /// Full call stack of `IrPc`s from top frame (`0`) down to root.
    pub fn frames_ir(&self, code: &Code) -> Vec<crate::debug::IrPc> {
        let s = &*self.0;
        let top = s.frames.len().saturating_sub(1);
        s.frames
            .iter()
            .enumerate()
            .rev()
            .filter_map(|(idx, fr)| {
                let cur = s.frame_code(idx, code);
                let cf = cur.funcs.get(fr.func as usize)?;
                let raw_pc = if idx == top {
                    s.pending.as_ref().map_or(fr.pc, |p| p.op_pc)
                } else {
                    fr.pc
                };
                let pc = (raw_pc as usize).min(cf.pc_to_ir.len().saturating_sub(1));
                let &(block, inst) = cf.pc_to_ir.get(pc)?;
                Some(crate::debug::IrPc {
                    func: fr.func,
                    block,
                    inst,
                })
            })
            .collect()
    }

    /// Read register `reg` in frame `frame_from_top` (`0` = innermost/active frame).
    pub fn read_frame_reg(&self, frame_from_top: usize, reg: u32) -> Option<Reg> {
        let s = &*self.0;
        let idx = s.frames.len().checked_sub(1 + frame_from_top)?;
        let fr = s.frames.get(idx)?;
        s.regs.get(fr.base_reg + reg as usize).copied()
    }

    /// Write register `reg` in frame `frame_from_top` (`0` = innermost/active frame).
    pub fn write_frame_reg(&mut self, frame_from_top: usize, reg: u32, val: Reg) -> bool {
        let s = &mut *self.0;
        let Some(idx) = s.frames.len().checked_sub(1 + frame_from_top) else {
            return false;
        };
        let Some(fr) = s.frames.get(idx) else {
            return false;
        };
        let slot = fr.base_reg + reg as usize;
        if let Some(r) = s.regs.get_mut(slot) {
            *r = val;
            true
        } else {
            false
        }
    }

    /// Read SSA value `(block, val_idx)` in frame `frame_from_top` using `CompiledFunc::val_regs`.
    pub fn read_ssa(
        &self,
        code: &Code,
        frame_from_top: usize,
        block: u32,
        val_idx: u32,
    ) -> Option<Reg> {
        let s = &*self.0;
        let idx = s.frames.len().checked_sub(1 + frame_from_top)?;
        let fr = s.frames.get(idx)?;
        let cur = s.frame_code(idx, code);
        let reg = cur.val_reg(fr.func, block, val_idx)?;
        s.regs.get(fr.base_reg + reg as usize).copied()
    }

    /// Like [`Self::read_ssa`], returning `None` if `val_idx` is defined by an instruction at or
    /// after `inst` (not yet executed at this stop).
    pub fn read_ssa_at(
        &self,
        code: &Code,
        frame_from_top: usize,
        block: u32,
        inst: u32,
        val_idx: u32,
    ) -> Option<Reg> {
        let s = &*self.0;
        let idx = s.frames.len().checked_sub(1 + frame_from_top)?;
        let fr = s.frames.get(idx)?;
        let cur = s.frame_code(idx, code);
        let def_inst = cur.val_def(fr.func, block, val_idx)?;
        if def_inst > inst {
            return None;
        }
        let reg = cur.val_reg(fr.func, block, val_idx)?;
        s.regs.get(fr.base_reg + reg as usize).copied()
    }

    /// Write SSA value `(block, val_idx)` in frame `frame_from_top` using `CompiledFunc::val_regs`.
    pub fn write_ssa(
        &mut self,
        code: &Code,
        frame_from_top: usize,
        block: u32,
        val_idx: u32,
        val: Reg,
    ) -> bool {
        let s = &mut *self.0;
        let Some(idx) = s.frames.len().checked_sub(1 + frame_from_top) else {
            return false;
        };
        let Some(&fr) = s.frames.get(idx) else {
            return false;
        };
        let cur = s.frame_code(idx, code);
        let Some(reg) = cur.val_reg(fr.func, block, val_idx) else {
            return false;
        };
        let slot = fr.base_reg + reg as usize;
        if let Some(r) = s.regs.get_mut(slot) {
            *r = val;
            true
        } else {
            false
        }
    }

    /// Function index of the innermost active frame, if any.
    #[inline]
    pub fn top_func(&self) -> Option<u32> {
        self.0.frames.last().map(|fr| fr.func)
    }

    /// Current async upcall nesting depth on this context (capped at `MAX_SIG_HANDLER_NEST`).
    #[inline]
    pub fn upcall_depth(&self) -> usize {
        self.0.upcall_frames.len()
    }

    /// Inject an async upcall frame (`void handler(int)` = `(i64 alt_data_sp, i32 arg) -> ()`)
    /// on top of the current frame so normal return resumes the interrupted instruction and
    /// `longjmp` can unwind cleanly out to an enclosing `setjmp`.
    ///
    /// Returns `Ok(true)` if the frame was pushed, `Ok(false)` if `func_idx` is invalid or has a
    /// mismatched signature (caller drops the delivery cleanly and calls `upcall_finished`), or
    /// `Err(Trap::StackOverflow)` if the call stack is full.
    pub fn inject_upcall(
        &mut self,
        code: &Code,
        func_idx: u32,
        arg: i64,
        alt_data_sp: u64,
        max_call_depth: usize,
    ) -> Result<bool, Trap> {
        let s = &mut *self.0;
        let Some(callee) = code.funcs.get(func_idx as usize) else {
            return Ok(false);
        };
        let want_ty = TypeId::of_sig(&[ValType::I64, ValType::I32], &[]);
        if callee.type_id != want_ty {
            return Ok(false);
        }
        if s.frames.len() >= max_call_depth {
            return Err(Trap::StackOverflow);
        }
        let new_base = s.next_reg_base();
        s.ensure_regs(new_base + callee.num_regs as usize);
        s.regs[new_base] = Reg::from_i64(alt_data_sp as i64);
        s.regs[new_base + 1] = Reg::from_i32(arg as i32);
        s.frames.push(Frame {
            unit_id: 0,
            func: func_idx,
            pc: 0,
            num_regs: callee.num_regs,
            base_reg: new_base,
            ret_dst: usize::MAX,
            invoke_flags: 0,
        });
        s.entry_pending_safepoint = false;
        s.upcall_frames.push(s.frames.len());
        Ok(true)
    }

    /// Prepare a fresh `GuestFiber` entry (`(i64, i64) -> i64`) binding `arg0`; the first
    /// `cont.resume` supplies `arg1` via [`Self::set_entry_arg1`].
    pub fn new_fiber_entry(code: &Code, func_idx: u32, arg0: i64) -> Result<ExecState, Trap> {
        let f = code
            .funcs
            .get(func_idx as usize)
            .ok_or(Trap::IndirectCallType)?;
        if f.type_id != TypeId::fiber_entry() {
            return Err(Trap::IndirectCallType);
        }
        let mut s = Self::new_entry(code, func_idx, &[arg0, 0])?;
        // `cont.resume` already charges the IR-anchored safepoint on entry to the fiber (Invariant 9).
        s.0.entry_pending_safepoint = false;
        s.0.is_fiber = true;
        Ok(s)
    }

    /// Prepare a fresh `GuestFiber` entry whose entry function lives in a §22 guest-JIT unit.
    pub fn new_unit_fiber_entry(
        unit_code: Arc<Code>,
        unit_id: u32,
        func_idx: u32,
        arg0: i64,
    ) -> Result<ExecState, Trap> {
        let f = unit_code
            .funcs
            .get(func_idx as usize)
            .ok_or(Trap::IndirectCallType)?;
        if f.type_id != TypeId::fiber_entry() {
            return Err(Trap::IndirectCallType);
        }
        let mut s = Self::new_unit_entry(unit_code, unit_id, func_idx, &[arg0, 0])?;
        s.0.entry_pending_safepoint = false;
        s.0.is_fiber = true;
        Ok(s)
    }

    /// Re-initialize a pooled `ExecState` in place as a fresh `GuestFiber` entry without allocating
    /// once its `frames`/`regs` capacities have warmed.
    pub fn reset_fiber_entry(&mut self, code: &Code, func_idx: u32, arg0: i64) -> Result<(), Trap> {
        self.reset_fiber_entry_inner(None, 0, code, func_idx, arg0)
    }

    /// Re-initialize a pooled `ExecState` in place as a §22 guest-JIT unit `GuestFiber` entry.
    pub fn reset_unit_fiber_entry(
        &mut self,
        unit_code: Arc<Code>,
        unit_id: u32,
        func_idx: u32,
        arg0: i64,
    ) -> Result<(), Trap> {
        let f_ref: &Code = &unit_code;
        self.reset_fiber_entry_inner(None, unit_id, f_ref, func_idx, arg0)?;
        self.0.push_frame_unit(0, Some(unit_code));
        Ok(())
    }

    fn reset_fiber_entry_inner(
        &mut self,
        unit_code: Option<Arc<Code>>,
        unit_id: u32,
        code: &Code,
        func_idx: u32,
        arg0: i64,
    ) -> Result<(), Trap> {
        let s = &mut *self.0;
        let f = code
            .funcs
            .get(func_idx as usize)
            .ok_or(Trap::IndirectCallType)?;
        if f.type_id != TypeId::fiber_entry() || f.num_params != 2 {
            return Err(Trap::IndirectCallType);
        }
        s.frames.clear();
        s.frame_units.clear();
        s.frames.push(Frame {
            unit_id,
            func: func_idx,
            pc: 0,
            num_regs: f.num_regs,
            base_reg: 0,
            ret_dst: usize::MAX,
            invoke_flags: 0,
        });
        s.push_frame_unit(0, unit_code);
        s.ensure_regs(f.num_regs as usize);
        s.regs[0] = Reg::from_i64(arg0);
        s.regs[1] = Reg::from_i64(0);
        s.entry_pending_safepoint = false;
        s.pending = None;
        s.setjmps.clear();
        s.next_setjmp_token = temen_ir::SETJMP_INITIAL_TOKEN;
        s.scratch_moves.clear();
        s.upcall_frames.clear();
        s.tierup = None;
        s.is_fiber = true;
        Ok(())
    }

    /// Drop any held `Arc<Code>` / transient state while preserving `frames`/`regs` Vec capacity
    /// before placing this `ExecState` in a domain's fiber pool.
    pub fn clear_for_pool(&mut self) {
        let s = &mut *self.0;
        s.frames.clear();
        s.frame_units.clear();
        s.pending = None;
        s.setjmps.clear();
        s.scratch_moves.clear();
        s.upcall_frames.clear();
        s.tierup = None;
    }

    /// Clear `entry_pending_safepoint` when the caller already charged the entry safepoint
    /// (e.g. `thread.spawn` charges the spawned thread's entry safepoint at spawn time per #1642).
    pub fn clear_entry_pending_safepoint(&mut self) {
        self.0.entry_pending_safepoint = false;
    }

    /// Deliver `arg1` on a `GuestFiber`'s very first resume before stepping it.
    pub fn set_entry_arg1(&mut self, arg1: i64) {
        if self.0.regs.len() > 1 {
            self.0.regs[1] = Reg::from_i64(arg1);
        }
    }

    /// Write result words from a completed kernel step (`FutexWait`, `FutexNotify`, `CallCap`,
    /// `FiberNew`, `FiberResume`, `FiberSuspend`, `ThreadSpawn`, `ThreadJoin`) into the waiting
    /// register(s).
    #[inline]
    pub fn deliver_results(&mut self, vals: &[i64]) {
        let s = &mut *self.0;
        if let Some(p) = s.pending.take() {
            let count = p.count as usize;
            let n = count.min(vals.len());
            let dst = p.base_reg + p.dst_reg as usize;
            for (i, &v) in vals.iter().take(n).enumerate() {
                s.regs[dst + i] = Reg::from_i64(v);
            }
            for i in n..count {
                s.regs[dst + i] = Reg::default();
            }
        }
    }

    /// Write packed raw-slot results (`1` `i64` per scalar, `2` little-endian `i64`s per `v128`)
    /// into the waiting register(s) according to `result_types` (`#3346`).
    #[cold]
    #[inline(never)]
    pub fn deliver_typed_results(&mut self, result_types: &[ValType], raw_slots: &[i64]) {
        let s = &mut *self.0;
        if let Some(p) = s.pending.take() {
            let count = p.count as usize;
            let dst = p.base_reg + p.dst_reg as usize;
            unpack_typed_slots(result_types, raw_slots, &mut s.regs[dst..dst + count]);
        }
    }

    /// If the top frame is a base-module frame with no pending op, active `setjmp`, async upcall,
    /// or fiber stack, and is either at `(block, 0)` or poised at a back-edge `Br`/`BrIf` whose
    /// taken target is `(header_block, 0)`, return `Some((func, header_block))` without mutating
    /// `self` (`#3346`).
    #[cold]
    #[inline(never)]
    pub fn peek_osr_header(&self, base_code: &Code) -> Option<(u32, u32)> {
        let s = &*self.0;
        if s.is_fiber || s.pending.is_some() || !s.setjmps.is_empty() || !s.upcall_frames.is_empty()
        {
            return None;
        }
        let fr = s.frames.last()?;
        if fr.unit_id != 0 {
            return None;
        }
        let cf = base_code.funcs.get(fr.func as usize)?;
        let &(block, inst) = cf.pc_to_ir.get(fr.pc as usize)?;
        if inst == 0 {
            return Some((fr.func, block));
        }
        let edge_idx = match *cf.ops.get(fr.pc as usize)? {
            BcOp::Br { edge } => edge,
            BcOp::BrIf {
                cond,
                then_edge,
                else_edge,
            } => {
                if s.regs[fr.base_reg + cond as usize].i32() != 0 {
                    then_edge
                } else {
                    else_edge
                }
            }
            _ => return None,
        };
        let edge = cf.edges.get(edge_idx as usize)?;
        if !edge.is_back_edge {
            return None;
        }
        let &(target_block, target_inst) = cf.pc_to_ir.get(edge.target_pc as usize)?;
        (target_inst == 0).then_some((fr.func, target_block))
    }

    /// Commit a back-edge `Br`/`BrIf` transition into `(header_block, 0)` right before entering
    /// compiled OSR code (`#3346`). Returns `Ok(already_at_header)`:
    /// - `true`: `self` was already at `(header_block, 0)` (caller should credit +1 fuel to match
    ///   `F_osr`'s entry safepoint),
    /// - `false`: `self` just stepped across the uncharged back-edge `Br`/`BrIf` into
    ///   `(header_block, 0)` (`F_osr`'s entry safepoint charges that exact back-edge).
    #[cold]
    #[inline(never)]
    pub fn commit_osr_header(&mut self, base_code: &Code) -> Option<bool> {
        let s = &mut *self.0;
        let fr = s.frames.last_mut()?;
        if fr.unit_id != 0 {
            return None;
        }
        let cf = base_code.funcs.get(fr.func as usize)?;
        let &(_, inst) = cf.pc_to_ir.get(fr.pc as usize)?;
        if inst == 0 {
            return Some(true);
        }
        let base = fr.base_reg;
        let edge_idx = match *cf.ops.get(fr.pc as usize)? {
            BcOp::Br { edge } => edge,
            BcOp::BrIf {
                cond,
                then_edge,
                else_edge,
            } => {
                if s.regs[base + cond as usize].i32() != 0 {
                    then_edge
                } else {
                    else_edge
                }
            }
            _ => return None,
        };
        let edge = cf.edges.get(edge_idx as usize)?;
        if !edge.is_back_edge {
            return None;
        }
        let ms = edge.moves_start as usize;
        let ml = edge.moves_len as usize;
        let slice = &cf.moves[ms..ms + ml];
        if edge.aliasing {
            let tmp: Vec<Reg> = slice
                .iter()
                .map(|mv| s.regs[base + mv.src as usize])
                .collect();
            for (mv, val) in slice.iter().zip(tmp) {
                s.regs[base + mv.dst as usize] = val;
            }
        } else {
            for mv in slice {
                s.regs[base + mv.dst as usize] = s.regs[base + mv.src as usize];
            }
        }
        fr.pc = edge.target_pc;
        Some(false)
    }

    /// Read the requested `(reg_idx, ty)` values from the top frame and pack them into raw `i64`
    /// slots (`1` slot per scalar, `2` little-endian `i64`s per `v128`) for OSR entry (`#3346`).
    #[cold]
    #[inline(never)]
    pub fn pack_top_frame_regs(&self, regs: &[(u32, ValType)]) -> Option<Vec<i64>> {
        let s = &*self.0;
        let fr = s.frames.last()?;
        let mut out = Vec::with_capacity(regs.len());
        for &(ridx, ty) in regs {
            if ridx >= fr.num_regs {
                return None;
            }
            let reg = *s.regs.get(fr.base_reg + ridx as usize)?;
            if ty == ValType::V128 {
                let bytes = reg.v128();
                out.push(i64::from_le_bytes(bytes[0..8].try_into().ok()?));
                out.push(i64::from_le_bytes(bytes[8..16].try_into().ok()?));
            } else {
                out.push(reg.i64());
            }
        }
        Some(out)
    }

    /// Complete the top frame after a native OSR loop finishes via `Return`, either finishing the
    /// whole context (`Some(ContextExit::Returned(..))`) or delivering typed results into the
    /// caller frame (`None`) (`#3346`).
    #[cold]
    #[inline(never)]
    pub fn finish_top_frame_osr(
        &mut self,
        result_types: &[ValType],
        raw_slots: &[i64],
    ) -> Option<ContextExit> {
        let s = &mut *self.0;
        let fr = s.frames.pop()?;
        s.truncate_frame_units(s.frames.len());
        if s.frames.is_empty() {
            return Some(ContextExit::Returned(raw_slots.to_vec()));
        }
        let count = result_types.len();
        if fr.ret_dst != usize::MAX && count > 0 {
            unpack_typed_slots(
                result_types,
                raw_slots,
                &mut s.regs[fr.ret_dst..fr.ret_dst + count],
            );
        }
        None
    }

    /// Update the top frame's PC and live SSA registers in place from a remapped OSR `TRAP_FREEZE`
    /// capture so a subsequent `capture_frames` produces a canonical multi-frame snapshot
    /// (`#3346`). Registers in `zero_regs` (defined inside the OSR region) are cleared first to
    /// honour sparse zero-elision; outer-block registers stay intact.
    #[cold]
    #[inline(never)]
    pub fn update_top_frame_from_osr_freeze(
        &mut self,
        base_code: &Code,
        orig_block: u32,
        orig_inst: u32,
        zero_regs: &[u32],
        mapped_values: &[(u32, FrameVal)],
    ) -> Result<(), &'static str> {
        let s = &mut *self.0;
        let fr = s
            .frames
            .last_mut()
            .ok_or("no active frame for OSR freeze")?;
        if fr.unit_id != 0 {
            return Err("OSR freeze top frame must be base module");
        }
        let cf = base_code
            .funcs
            .get(fr.func as usize)
            .ok_or("OSR freeze func out of range")?;
        let reg_types = base_code
            .func_reg_types
            .get(fr.func as usize)
            .ok_or("OSR freeze reg_types out of range")?;
        let op_pc = cf
            .pc_to_ir
            .iter()
            .position(|&loc| loc == (orig_block, orig_inst))
            .ok_or("OSR freeze (block, inst) not found")? as u32;
        fr.pc = op_pc;
        let dst = s
            .regs
            .get_mut(fr.base_reg..fr.base_reg + fr.num_regs as usize)
            .ok_or("OSR freeze register window out of range")?;
        for &ridx in zero_regs {
            if let Some(slot) = dst.get_mut(ridx as usize) {
                *slot = Reg::default();
            }
        }
        for &(reg_idx, val) in mapped_values {
            let &expected_ty = reg_types
                .get(reg_idx as usize)
                .ok_or("OSR freeze register index out of range")?;
            let reg = match (expected_ty, val) {
                (ValType::I32 | ValType::Cap, FrameVal::I32(x)) => Reg::from_i32(x),
                (ValType::I64 | ValType::Ref, FrameVal::I64(x)) => Reg::from_i64(x),
                (ValType::F32, FrameVal::F32(bits)) => Reg::from_f32_bits(bits),
                (ValType::F64, FrameVal::F64(bits)) => Reg::from_f64_bits(bits),
                (ValType::V128, FrameVal::V128(bytes)) => Reg::from_v128(bytes),
                _ => return Err("OSR freeze register ValType mismatch"),
            };
            dst[reg_idx as usize] = reg;
        }
        Ok(())
    }

    /// Convenience helper for delivering a single `i32` result (e.g. `memory.wait` status).
    #[inline]
    pub fn deliver_i32(&mut self, val: i32) {
        let s = &mut *self.0;
        if let Some(p) = s.pending.take() {
            if p.count >= 1 {
                s.regs[p.base_reg + p.dst_reg as usize] = Reg::from_i32(val);
            }
        }
    }

    /// Convenience helper for delivering a `(status: i32, value: i64)` fiber resume pair.
    #[inline]
    pub fn deliver_fiber_resume(&mut self, status: i32, value: i64) {
        let s = &mut *self.0;
        if let Some(p) = s.pending.take() {
            if p.count >= 2 {
                s.regs[p.base_reg + p.dst_reg as usize] = Reg::from_i32(status);
                s.regs[p.base_reg + p.dst_reg as usize + 1] = Reg::from_i64(value);
            }
        }
    }

    /// Rewind the current frame's `pc` back to the op that yielded, so a parked op re-executes
    /// cleanly on wake (Invariant 7).
    pub fn rewind_for_reexec(&mut self) {
        let s = &mut *self.0;
        if let Some(p) = s.pending.take() {
            if let Some(frame) = s.frames.last_mut() {
                frame.pc = p.op_pc;
            }
        }
    }

    /// Whether this context still has active frames (not finished).
    pub fn has_frames(&self) -> bool {
        !self.0.frames.is_empty()
    }

    /// Whether this context has a pending yield/suspend result slot waiting for delivery.
    #[inline]
    pub fn has_pending_result(&self) -> bool {
        self.0.pending.is_some()
    }

    /// Whether this context has any active `setjmp` checkpoints on its stack.
    #[inline]
    pub fn has_setjmps(&self) -> bool {
        !self.0.setjmps.is_empty()
    }

    /// Capture this context's live call stack, typed SSA registers, `setjmp` checkpoints, and
    /// async upcall markers into a canonical [`ContextFramesSnap`] (`#3318`).
    ///
    /// Pure and non-destructive: leaves `self` completely untouched so both freeze capture and
    /// non-destructive debugger snapshots (`RuntimeDebugSession::freeze_artifact`) share one path.
    #[cold]
    #[inline(never)]
    pub fn capture_frames(
        &self,
        base_code: &Code,
        kind: ContextFramesKind,
    ) -> Result<ContextFramesSnap, &'static str> {
        let s = &*self.0;
        if s.frames.is_empty() {
            return Err("cannot capture finished ExecState with no frames");
        }
        let nframes = s.frames.len();
        let mut out_frames = Vec::with_capacity(nframes);
        let mut pending_resume = false;

        for (i, fr) in s.frames.iter().enumerate() {
            let cur_code = s.frame_code(i, base_code);
            let cf = cur_code
                .funcs
                .get(fr.func as usize)
                .ok_or("frame func out of range")?;
            let reg_types = cur_code
                .func_reg_types
                .get(fr.func as usize)
                .ok_or("frame func reg_types out of range")?;
            let is_top = i + 1 == nframes;
            let op_pc: u32 = if !is_top {
                // Non-top frame: if frame `i + 1` (1-indexed depth `i + 2`) is an async upcall,
                // `fr.pc` was not incremented and points directly at the interrupted op. Otherwise
                // `fr.pc` points one past the call / `Jit.invoke` op (`call_pc + 1`).
                if s.upcall_frames.contains(&(i + 2)) {
                    fr.pc
                } else {
                    fr.pc.checked_sub(1).ok_or("non-top frame pc == 0")?
                }
            } else if let Some(p) = s.pending {
                if matches!(cf.ops.get(p.op_pc as usize), Some(BcOp::Suspend { .. })) {
                    pending_resume = true;
                }
                p.op_pc
            } else {
                fr.pc
            };
            let &(block, inst) = cf
                .pc_to_ir
                .get(op_pc as usize)
                .ok_or("frame pc out of pc_to_ir range")?;
            let regs_slice = s
                .regs
                .get(fr.base_reg..fr.base_reg + fr.num_regs as usize)
                .ok_or("frame register window out of range")?;
            let values = encode_typed_regs(regs_slice, reg_types)?;
            out_frames.push(FrameSnap {
                unit_id: fr.unit_id,
                func: fr.func,
                block,
                inst,
                invoke_flags: fr.invoke_flags,
                values,
            });
        }

        let mut out_setjmps = Vec::with_capacity(s.setjmps.len());
        for sj in &s.setjmps {
            if sj.frame_depth == 0 || sj.frame_depth > nframes {
                return Err("setjmp frame_depth out of range");
            }
            let fidx = sj.frame_depth - 1;
            let fr = &s.frames[fidx];
            let cur_code = s.frame_code(fidx, base_code);
            let cf = cur_code
                .funcs
                .get(fr.func as usize)
                .ok_or("setjmp frame func out of range")?;
            let reg_types = cur_code
                .func_reg_types
                .get(fr.func as usize)
                .ok_or("setjmp frame reg_types out of range")?;
            let sj_pc = sj.resume_pc.checked_sub(1).ok_or("setjmp resume_pc == 0")?;
            let &(block, inst) = cf
                .pc_to_ir
                .get(sj_pc as usize)
                .ok_or("setjmp pc out of pc_to_ir range")?;
            let saved_values = encode_typed_regs(&sj.saved_regs, reg_types)?;
            out_setjmps.push(SetJmpSnap {
                token: sj.token,
                frame_depth: sj.frame_depth as u32,
                block,
                inst,
                saved_values,
            });
        }

        let upcall_depths: Vec<u32> = s.upcall_frames.iter().map(|&d| d as u32).collect();

        Ok(ContextFramesSnap {
            kind,
            frames: out_frames,
            setjmps: out_setjmps,
            next_setjmp_token: s.next_setjmp_token,
            upcall_depths,
            pending_resume,
            entry_pending_safepoint: s.entry_pending_safepoint,
            is_fiber: s.is_fiber,
        })
    }

    /// Reconstruct an [`ExecState`] from an untrusted [`ContextFramesSnap`], validating every
    /// unit, function, IR PC, call-site opcode and result signature, `Jit.invoke` barrier, async
    /// upcall signature, `Suspend` resume flag, `setjmp` site, and SSA register [`ValType`]
    /// against compiled verified IR (`#3318`, `#3034`).
    #[cold]
    #[inline(never)]
    pub fn restore_frames(
        base_code: &Code,
        fn_table: Option<&BytecodeFnTable>,
        snap: &ContextFramesSnap,
        max_call_depth: usize,
    ) -> Result<ExecState, &'static str> {
        const MAX_TOTAL_REGS: usize = 4_194_304;

        let nframes = snap.frames.len();
        if nframes == 0 || nframes > max_call_depth.min(MAX_FRAME_DEPTH) {
            return Err("invalid frame stack depth");
        }
        if snap.setjmps.len() > MAX_SETJMPS {
            return Err("too many setjmp checkpoints");
        }
        if snap.pending_resume && !snap.is_fiber {
            return Err("pending_resume set on non-fiber context");
        }
        if snap.upcall_depths.len() > MAX_SIG_HANDLER_NEST {
            return Err("upcall nesting exceeds MAX_SIG_HANDLER_NEST");
        }

        // Validate strictly ascending upcall depths in `2..=nframes`.
        let mut prev_upcall: Option<u32> = None;
        for &d in &snap.upcall_depths {
            if d < 2 || (d as usize) > nframes {
                return Err("upcall depth out of range");
            }
            if prev_upcall.is_some_and(|p| d <= p) {
                return Err("non-ascending upcall_depths");
            }
            prev_upcall = Some(d);
        }

        // Pass 1: resolve every frame's `Code`, `CompiledFunc`, and entry `op_pc`.
        let mut resolved_units: Vec<Option<Arc<Code>>> = Vec::with_capacity(nframes);
        let mut resolved_op_pcs: Vec<u32> = Vec::with_capacity(nframes);
        let mut frames: Vec<Frame> = Vec::with_capacity(nframes);
        let mut frame_units: Vec<(usize, Arc<Code>)> = Vec::new();
        let mut total_regs: usize = 0;

        let resolve_unit = |unit_id: u32| -> Result<Option<Arc<Code>>, &'static str> {
            if unit_id == 0 {
                if let Some(tbl) = fn_table {
                    if tbl.is_linked() {
                        let u = tbl.get_unit(0).ok_or("missing linked unit 0")?;
                        return Ok(Some(u));
                    }
                }
                Ok(None)
            } else {
                let u = fn_table
                    .and_then(|t| t.get_unit(unit_id))
                    .ok_or("unknown frame unit_id")?;
                Ok(Some(u))
            }
        };

        for (i, fs) in snap.frames.iter().enumerate() {
            if fs.invoke_flags > FRAME_JIT_INVOKE {
                return Err("invalid frame invoke_flags");
            }
            if i == 0 && (fs.invoke_flags & FRAME_JIT_INVOKE) != 0 {
                return Err("bottom frame cannot carry FRAME_JIT_INVOKE");
            }
            let unit_arc = resolve_unit(fs.unit_id)?;
            let code_ref: &Code = unit_arc.as_deref().unwrap_or(base_code);
            let cf = code_ref
                .funcs
                .get(fs.func as usize)
                .ok_or("frame func out of range")?;
            if i == 0 && snap.is_fiber && cf.result_types.as_slice() != [ValType::I64] {
                return Err("fiber bottom frame does not return i64");
            }
            let op_pc =
                cf.pc_to_ir
                    .iter()
                    .position(|&loc| loc == (fs.block, fs.inst))
                    .ok_or("frame ir_pc not found in verified function")? as u32;
            let num_regs = cf.num_regs;
            let base_reg = total_regs;
            total_regs = total_regs
                .checked_add(num_regs as usize)
                .ok_or("restored register count overflow")?;
            if total_regs > MAX_TOTAL_REGS {
                return Err("restored register file exceeds limit");
            }
            if let Some(ref arc) = unit_arc {
                frame_units.push((i, Arc::clone(arc)));
            }
            resolved_units.push(unit_arc);
            resolved_op_pcs.push(op_pc);
            frames.push(Frame {
                unit_id: fs.unit_id,
                func: fs.func,
                pc: op_pc,
                num_regs,
                base_reg,
                ret_dst: usize::MAX,
                invoke_flags: fs.invoke_flags,
            });
        }

        // Pass 2: validate caller -> callee edges and derive exact `caller.pc` & `callee.ret_dst`,
        // plus validate top-frame `pending_resume` (`Suspend`).
        let mut pending: Option<PendingResult> = None;
        for i in 0..nframes {
            let caller_code: &Code = resolved_units[i].as_deref().unwrap_or(base_code);
            let f_caller = &caller_code.funcs[frames[i].func as usize];
            let caller_reg_types = &caller_code.func_reg_types[frames[i].func as usize];
            let op_pc = resolved_op_pcs[i];

            if i + 1 < nframes {
                let callee_code: &Code = resolved_units[i + 1].as_deref().unwrap_or(base_code);
                let f_callee = &callee_code.funcs[frames[i + 1].func as usize];
                let callee_depth = (i + 2) as u32;

                if snap.upcall_depths.contains(&callee_depth) {
                    if frames[i + 1].unit_id != 0 || frames[i + 1].invoke_flags != 0 {
                        return Err("upcall frame must be plain base-module frame");
                    }
                    let want_sig = TypeId::of_sig(&[ValType::I64, ValType::I32], &[]);
                    if f_callee.type_id != want_sig {
                        return Err("upcall frame signature mismatch");
                    }
                    frames[i].pc = op_pc;
                    frames[i + 1].ret_dst = usize::MAX;
                } else {
                    let caller_op = f_caller
                        .ops
                        .get(op_pc as usize)
                        .ok_or("caller op_pc out of range")?;
                    let (dst, nresults) = if (frames[i + 1].invoke_flags & FRAME_JIT_INVOKE) != 0 {
                        if frames[i + 1].unit_id == 0 || frames[i + 1].func != 0 {
                            return Err("FRAME_JIT_INVOKE callee must be unit >= 1 func 0");
                        }
                        match *caller_op {
                            BcOp::CapCall { dst, nresults, .. } => (dst, nresults),
                            _ => return Err("FRAME_JIT_INVOKE caller op is not CapCall"),
                        }
                    } else {
                        match *caller_op {
                            // Note: `ReturnCall` / `ReturnCallIndirect` replaces the callee frame
                            // with any verified function carrying identical `result_types` (which
                            // we strictly validate immediately below against `caller_reg_types`),
                            // so `frames[i + 1]` need not match the original direct call target
                            // or parameter `TypeId`.
                            BcOp::Call { dst, nresults, .. }
                            | BcOp::CallIndirect { dst, nresults, .. }
                            | BcOp::PicCallSym { dst, nresults, .. } => (dst, nresults),
                            _ => return Err("non-top caller op is not a call instruction"),
                        }
                    };
                    if nresults != f_callee.num_results {
                        return Err("call-site result count mismatch");
                    }
                    if nresults > 0 {
                        let start = dst as usize;
                        let end = start + nresults as usize;
                        if caller_reg_types.get(start..end)
                            != Some(f_callee.result_types.as_slice())
                        {
                            return Err("call-site result types mismatch");
                        }
                    }
                    let next_pc = op_pc
                        .checked_add(1)
                        .filter(|&p| (p as usize) < f_caller.ops.len())
                        .ok_or("caller next_pc out of range")?;
                    frames[i].pc = next_pc;
                    frames[i + 1].ret_dst = frames[i].base_reg + dst as usize;
                }
            } else if snap.pending_resume {
                match f_caller.ops.get(op_pc as usize) {
                    Some(&BcOp::Suspend { dst, .. }) => {
                        let next_pc = op_pc
                            .checked_add(1)
                            .filter(|&p| (p as usize) < f_caller.ops.len())
                            .ok_or("suspend next_pc out of range")?;
                        frames[i].pc = next_pc;
                        pending = Some(PendingResult {
                            base_reg: frames[i].base_reg,
                            dst_reg: dst,
                            count: 1,
                            op_pc,
                        });
                    }
                    _ => return Err("pending_resume top op is not Suspend"),
                }
            } else {
                frames[i].pc = op_pc;
            }
        }

        // Pass 3: populate flat register file, validating every `(reg_idx, FrameVal)` against the
        // verified function's `reg_types`.
        let mut regs = vec![Reg::default(); total_regs];
        for (i, fs) in snap.frames.iter().enumerate() {
            let code_ref: &Code = resolved_units[i].as_deref().unwrap_or(base_code);
            let cf = &code_ref.funcs[frames[i].func as usize];
            let reg_types = &code_ref.func_reg_types[frames[i].func as usize];
            let slice = &mut regs[frames[i].base_reg..frames[i].base_reg + cf.num_regs as usize];
            decode_typed_regs(&fs.values, reg_types, slice)?;
        }

        // Pass 4: validate and reconstruct every `SetJmpCheckpoint`.
        let mut setjmps: Vec<SetJmpCheckpoint> = Vec::with_capacity(snap.setjmps.len());
        let mut prev_sj_depth: Option<u32> = None;
        for sj in &snap.setjmps {
            if sj.token == 0 {
                return Err("zero setjmp token");
            }
            if sj.frame_depth == 0 || (sj.frame_depth as usize) > nframes {
                return Err("setjmp frame_depth out of range");
            }
            if prev_sj_depth.is_some_and(|p| sj.frame_depth < p) {
                return Err("out-of-order setjmp frame_depth");
            }
            if setjmps.iter().any(|prev| prev.token == sj.token) {
                return Err("duplicate setjmp token");
            }
            prev_sj_depth = Some(sj.frame_depth);
            let fidx = sj.frame_depth as usize - 1;
            let code_ref: &Code = resolved_units[fidx].as_deref().unwrap_or(base_code);
            let cf = &code_ref.funcs[frames[fidx].func as usize];
            let reg_types = &code_ref.func_reg_types[frames[fidx].func as usize];
            let sj_pc =
                cf.pc_to_ir
                    .iter()
                    .position(|&loc| loc == (sj.block, sj.inst))
                    .ok_or("setjmp ir_pc not found in verified function")? as u32;
            let dst = match cf.ops.get(sj_pc as usize) {
                Some(&BcOp::SetJmp { dst, .. }) => dst,
                _ => return Err("setjmp ir_pc is not SetJmp"),
            };
            let resume_pc = sj_pc
                .checked_add(1)
                .filter(|&p| (p as usize) < cf.ops.len())
                .ok_or("setjmp resume_pc out of range")?;
            let mut saved_regs = vec![Reg::default(); cf.num_regs as usize];
            decode_typed_regs(&sj.saved_values, reg_types, &mut saved_regs)?;
            setjmps.push(SetJmpCheckpoint {
                token: sj.token,
                frame_depth: sj.frame_depth as usize,
                resume_pc,
                dst_reg: frames[fidx].base_reg + dst as usize,
                saved_regs,
            });
        }

        let upcall_frames: Vec<usize> = snap.upcall_depths.iter().map(|&d| d as usize).collect();

        Ok(ExecState(Box::new(ExecStateInner {
            regs,
            frames,
            frame_units,
            entry_pending_safepoint: snap.entry_pending_safepoint,
            pending,
            setjmps,
            next_setjmp_token: snap.next_setjmp_token,
            scratch_moves: Vec::new(),
            upcall_frames,
            tierup: None,
            is_fiber: snap.is_fiber,
            cap_args: [0i64; MAX_CAP_ARGS],
        })))
    }
}

#[cold]
#[inline(never)]
fn encode_typed_regs(
    regs: &[Reg],
    reg_types: &[ValType],
) -> Result<Vec<(u32, FrameVal)>, &'static str> {
    if regs.len() != reg_types.len() {
        return Err("register slice length does not match reg_types");
    }
    let mut out = Vec::new();
    for (idx, (&reg, &ty)) in regs.iter().zip(reg_types.iter()).enumerate() {
        if reg.0 == 0 {
            continue;
        }
        let val = match ty {
            ValType::I32 | ValType::Cap => FrameVal::I32(reg.i32()),
            ValType::I64 | ValType::Ref => FrameVal::I64(reg.i64()),
            ValType::F32 => FrameVal::F32(reg.0 as u32),
            ValType::F64 => FrameVal::F64(reg.0 as u64),
            ValType::V128 => FrameVal::V128(reg.v128()),
        };
        out.push((idx as u32, val));
    }
    Ok(out)
}

#[cold]
#[inline(never)]
fn decode_typed_regs(
    values: &[(u32, FrameVal)],
    reg_types: &[ValType],
    dst: &mut [Reg],
) -> Result<(), &'static str> {
    let mut prev: Option<u32> = None;
    for &(reg_idx, val) in values {
        if prev.is_some_and(|p| reg_idx <= p) {
            return Err("non-ascending frame register index");
        }
        prev = Some(reg_idx);
        let &expected_ty = reg_types
            .get(reg_idx as usize)
            .ok_or("frame register index out of range")?;
        let reg = match (expected_ty, val) {
            (ValType::I32 | ValType::Cap, FrameVal::I32(x)) => Reg::from_i32(x),
            (ValType::I64 | ValType::Ref, FrameVal::I64(x)) => Reg::from_i64(x),
            (ValType::F32, FrameVal::F32(bits)) => Reg::from_f32_bits(bits),
            (ValType::F64, FrameVal::F64(bits)) => Reg::from_f64_bits(bits),
            (ValType::V128, FrameVal::V128(bytes)) => Reg::from_v128(bytes),
            _ => return Err("frame register ValType mismatch"),
        };
        dst[reg_idx as usize] = reg;
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn unpack_typed_slots(result_types: &[ValType], raw_slots: &[i64], dst: &mut [Reg]) {
    let mut slot_i = 0usize;
    for (i, reg_out) in dst.iter_mut().enumerate() {
        let ty = result_types.get(i).copied().unwrap_or(ValType::I64);
        if ty == ValType::V128 {
            if let (Some(&lo), Some(&hi)) = (raw_slots.get(slot_i), raw_slots.get(slot_i + 1)) {
                let mut bytes = [0u8; 16];
                bytes[0..8].copy_from_slice(&lo.to_le_bytes());
                bytes[8..16].copy_from_slice(&hi.to_le_bytes());
                *reg_out = Reg::from_v128(bytes);
            } else {
                *reg_out = Reg::default();
            }
            slot_i += 2;
        } else {
            *reg_out = raw_slots
                .get(slot_i)
                .copied()
                .map_or(Reg::default(), Reg::from_i64);
            slot_i += 1;
        }
    }
}

#[cold]
#[inline(never)]
fn pack_tierup_args(
    callee_reg_types: &[ValType],
    regs: &[Reg],
    base: usize,
    arg_regs: &[u32],
    a_start: usize,
    a_len: usize,
) -> Box<[i64]> {
    let mut args = Vec::with_capacity(a_len);
    for i in 0..a_len {
        let reg = regs[base + arg_regs[a_start + i] as usize];
        if callee_reg_types.get(i).copied() == Some(ValType::V128) {
            let bytes = reg.v128();
            args.push(i64::from_le_bytes(bytes[0..8].try_into().unwrap()));
            args.push(i64::from_le_bytes(bytes[8..16].try_into().unwrap()));
        } else {
            args.push(reg.i64());
        }
    }
    args.into_boxed_slice()
}

#[inline]
fn load_val(mem: &MemView<'_>, region: &Region, eff: u64, op: LoadOp) -> Result<Reg, MemErr> {
    Ok(match op {
        LoadOp::I32 => Reg::from_i32(mem.read_word_raw(region, eff, 4)? as u32 as i32),
        LoadOp::I64 => Reg::from_i64(mem.read_word_raw(region, eff, 8)? as i64),
        LoadOp::F32 => Reg::from_f32_bits(mem.read_word_raw(region, eff, 4)? as u32),
        LoadOp::F64 => Reg::from_f64_bits(mem.read_word_raw(region, eff, 8)?),
        LoadOp::I32_8S => Reg::from_i32(mem.read_word_raw(region, eff, 1)? as u8 as i8 as i32),
        LoadOp::I32_8U => Reg::from_i32(mem.read_word_raw(region, eff, 1)? as u8 as i32),
        LoadOp::I32_16S => Reg::from_i32(mem.read_word_raw(region, eff, 2)? as u16 as i16 as i32),
        LoadOp::I32_16U => Reg::from_i32(mem.read_word_raw(region, eff, 2)? as u16 as i32),
        LoadOp::I64_8S => Reg::from_i64(mem.read_word_raw(region, eff, 1)? as u8 as i8 as i64),
        LoadOp::I64_8U => Reg::from_i64(mem.read_word_raw(region, eff, 1)? as u8 as i64),
        LoadOp::I64_16S => Reg::from_i64(mem.read_word_raw(region, eff, 2)? as u16 as i16 as i64),
        LoadOp::I64_16U => Reg::from_i64(mem.read_word_raw(region, eff, 2)? as u16 as i64),
        LoadOp::I64_32S => Reg::from_i64(mem.read_word_raw(region, eff, 4)? as u32 as i32 as i64),
        LoadOp::I64_32U => Reg::from_i64(mem.read_word_raw(region, eff, 4)? as u32 as i64),
        LoadOp::V128 => {
            let mut b = [0u8; 16];
            mem.read_bytes_raw(region, eff, &mut b)?;
            Reg::from_v128(b)
        }
    })
}

#[inline]
fn store_val(
    mem: &MemView<'_>,
    region: &Region,
    eff: u64,
    op: StoreOp,
    val: Reg,
) -> Result<(), MemErr> {
    match op {
        StoreOp::I32 | StoreOp::F32 => mem.write_word_raw(region, eff, 4, val.0 as u64),
        StoreOp::I64 | StoreOp::F64 => mem.write_word_raw(region, eff, 8, val.0 as u64),
        StoreOp::I32_8 | StoreOp::I64_8 => mem.write_word_raw(region, eff, 1, val.0 as u64),
        StoreOp::I32_16 | StoreOp::I64_16 => mem.write_word_raw(region, eff, 2, val.0 as u64),
        StoreOp::I64_32 => mem.write_word_raw(region, eff, 4, val.0 as u64),
        StoreOp::V128 => mem.write_bytes_raw(region, eff, &val.v128()),
    }
}

#[inline]
fn atomic_width(ty: IntTy) -> u32 {
    match ty {
        IntTy::I32 => 4,
        IntTy::I64 => 8,
    }
}

/// Step `state` forward on `code` until it hits a kernel boundary, completes, or traps.
///
/// - `fuel` is the active **Carrier's** [`FuelCell`] (Decision 30).
/// - `poll_word` is the enclosing [`temen_kernel::Domain`]'s shared `AtomicU64`.
/// - `carrier_tls` is the executing Carrier's per-vCPU TLS word (so migrated fibers see their new
///   Carrier's TLS word on `vcpu.tls.get`/`set`).
pub fn step(
    code: &Code,
    state: &mut ExecState,
    mem: &MemView<'_>,
    fuel: &mut FuelCell,
    poll_word: &AtomicU64,
    carrier_tls: &mut i64,
    cfg: StepConfig,
) -> Step {
    step_inner::<false>(
        code,
        None,
        &mut state.0,
        mem,
        fuel,
        poll_word,
        carrier_tls,
        cfg,
    )
}

/// Like [`step`], resolving `call.dyn` / `return_call.dyn` through a per-domain mutable
/// [`BytecodeFnTable`] (for §22 `Jit.install` / `Jit.uninstall` + `ref.func` dispatch).
#[allow(clippy::too_many_arguments)]
pub fn step_with_table(
    code: &Code,
    fn_table: Option<&BytecodeFnTable>,
    state: &mut ExecState,
    mem: &MemView<'_>,
    fuel: &mut FuelCell,
    poll_word: &AtomicU64,
    carrier_tls: &mut i64,
    cfg: StepConfig,
) -> Step {
    step_inner::<false>(
        code,
        fn_table,
        &mut state.0,
        mem,
        fuel,
        poll_word,
        carrier_tls,
        cfg,
    )
}

/// Step at most **one** bytecode instruction through the identical [`step`] execution loop
/// (Invariant 15 & Invariant 9b: zero debug overhead on the hot path, bit-identical semantics).
pub fn step_one(
    code: &Code,
    state: &mut ExecState,
    mem: &MemView<'_>,
    fuel: &mut FuelCell,
    poll_word: &AtomicU64,
    carrier_tls: &mut i64,
    cfg: StepConfig,
) -> Step {
    step_inner::<true>(
        code,
        None,
        &mut state.0,
        mem,
        fuel,
        poll_word,
        carrier_tls,
        cfg,
    )
}

/// Like [`step_one`], with an optional per-domain [`BytecodeFnTable`].
#[allow(clippy::too_many_arguments)]
pub fn step_one_with_table(
    code: &Code,
    fn_table: Option<&BytecodeFnTable>,
    state: &mut ExecState,
    mem: &MemView<'_>,
    fuel: &mut FuelCell,
    poll_word: &AtomicU64,
    carrier_tls: &mut i64,
    cfg: StepConfig,
) -> Step {
    step_inner::<true>(
        code,
        fn_table,
        &mut state.0,
        mem,
        fuel,
        poll_word,
        carrier_tls,
        cfg,
    )
}

#[derive(Clone, Copy)]
enum HotExit {
    ColdOp,
    Yield(YieldReason),
    Trap(Trap),
    PageFault(u64),
    SingleStep,
}

#[derive(Clone, Copy)]
struct FastMem<'a> {
    region: &'a Region,
    window: Window,
    null_guard: u64,
    write_fast: bool,
}

#[derive(Clone, Copy)]
struct BackedFast<'a> {
    backed_flat: &'a [Option<BackedPage>],
    backed_base_page: u64,
    backed_lo_byte: u64,
    backed_hi_byte: u64,
    page_shift: u32,
    page_mask: u64,
}

impl<'a> BackedFast<'a> {
    #[inline(always)]
    fn read_word(
        &self,
        region: &Region,
        mem: &MemView<'_>,
        eff: u64,
        width: u32,
    ) -> Result<u64, MemErr> {
        if eff >= self.backed_hi_byte || eff + u64::from(width) <= self.backed_lo_byte {
            return Ok(region.read_word(eff, width));
        }
        self.read_word_aliased(region, mem, eff, width)
    }

    #[inline]
    fn read_word_aliased(
        &self,
        region: &Region,
        mem: &MemView<'_>,
        eff: u64,
        width: u32,
    ) -> Result<u64, MemErr> {
        let poff = eff & self.page_mask;
        if poff + u64::from(width) <= self.page_mask + 1 {
            let pg = eff >> self.page_shift;
            if let Some(Some(bp)) = self.backed_flat.get((pg - self.backed_base_page) as usize) {
                return bp
                    .backing
                    .try_read_word(bp.region_off + poff, width)
                    .ok_or(MemErr::Trap(Trap::MemoryFault));
            }
            return Ok(region.read_word(eff, width));
        }
        mem.read_word_raw(region, eff, width)
    }

    #[inline(always)]
    fn write_word(
        &self,
        region: &Region,
        mem: &MemView<'_>,
        eff: u64,
        width: u32,
        val: u64,
    ) -> Result<(), MemErr> {
        if eff >= self.backed_hi_byte || eff + u64::from(width) <= self.backed_lo_byte {
            region.write_word(eff, width, val);
            return Ok(());
        }
        self.write_word_aliased(region, mem, eff, width, val)
    }

    #[inline]
    fn write_word_aliased(
        &self,
        region: &Region,
        mem: &MemView<'_>,
        eff: u64,
        width: u32,
        val: u64,
    ) -> Result<(), MemErr> {
        let poff = eff & self.page_mask;
        if poff + u64::from(width) <= self.page_mask + 1 {
            let pg = eff >> self.page_shift;
            if let Some(Some(bp)) = self.backed_flat.get((pg - self.backed_base_page) as usize) {
                if !bp.writable || !bp.backing.try_write_word(bp.region_off + poff, width, val) {
                    return Err(MemErr::Trap(Trap::MemoryFault));
                }
                return Ok(());
            }
            region.write_word(eff, width, val);
            return Ok(());
        }
        mem.write_word_raw(region, eff, width, val)
    }
}

#[cold]
#[inline(never)]
fn slow_load32(mem: &MemView<'_>, addr: u64, offset: u64) -> Result<Reg, MemErr> {
    let (region, eff) = mem.check_read(addr, offset, 4)?;
    Ok(Reg::from_i32(
        mem.read_word_raw(region, eff, 4)? as u32 as i32
    ))
}

#[cold]
#[inline(never)]
fn slow_load64(mem: &MemView<'_>, addr: u64, offset: u64) -> Result<Reg, MemErr> {
    let (region, eff) = mem.check_read(addr, offset, 8)?;
    Ok(Reg::from_i64(mem.read_word_raw(region, eff, 8)? as i64))
}

#[cold]
#[inline(never)]
fn slow_store32(mem: &MemView<'_>, addr: u64, offset: u64, val: u64) -> Result<(), MemErr> {
    let (region, eff) = mem.check_write(addr, offset, 4)?;
    mem.write_word_raw(region, eff, 4, val)
}

#[cold]
#[inline(never)]
fn slow_store64(mem: &MemView<'_>, addr: u64, offset: u64, val: u64) -> Result<(), MemErr> {
    let (region, eff) = mem.check_write(addr, offset, 8)?;
    mem.write_word_raw(region, eff, 8, val)
}

#[cold]
#[inline(never)]
fn slow_load_any(mem: &MemView<'_>, op: LoadOp, addr: u64, offset: u64) -> Result<Reg, MemErr> {
    let width = op.info().2;
    let (region, eff) = mem.check_read(addr, offset, width)?;
    load_val(mem, region, eff, op)
}

#[cold]
#[inline(never)]
fn slow_store_any(
    mem: &MemView<'_>,
    op: StoreOp,
    addr: u64,
    offset: u64,
    val: Reg,
) -> Result<(), MemErr> {
    let width = op.info().2;
    let (region, eff) = mem.check_write(addr, offset, width)?;
    store_val(mem, region, eff, op, val)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_hot_dispatch<const SINGLE_STEP: bool>(
    code: &Code,
    cur_unit_id: u32,
    fn_table: Option<&BytecodeFnTable>,
    state: &mut ExecStateInner,
    mem: &MemView<'_>,
    fuel: &mut FuelCell,
    poll_word: &AtomicU64,
    carrier_tls: &mut i64,
    quantum: &mut u32,
    max_call_depth: usize,
) -> HotExit {
    if SINGLE_STEP || !mem.backed_flat.is_empty() {
        run_hot::<SINGLE_STEP, true>(
            code,
            cur_unit_id,
            fn_table,
            state,
            mem,
            fuel,
            poll_word,
            carrier_tls,
            quantum,
            max_call_depth,
        )
    } else {
        run_hot::<SINGLE_STEP, false>(
            code,
            cur_unit_id,
            fn_table,
            state,
            mem,
            fuel,
            poll_word,
            carrier_tls,
            quantum,
            max_call_depth,
        )
    }
}

/// Zero-`Drop` register-cached hot dispatch loop (`#3247`).
///
/// Keeps `(pc, base, f, ops, budget, fast_mem)` in locals across instructions and never
/// clones/drops `Arc<Code>` or touches `state.frames` on intra-function ops. Returns a `Copy`
/// [`HotExit`] whenever a cold op, cross-unit transition, safepoint yield, trap, page fault, or
/// single-step boundary is reached.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_hot<const SINGLE_STEP: bool, const HAS_BACKED: bool>(
    code: &Code,
    cur_unit_id: u32,
    fn_table: Option<&BytecodeFnTable>,
    state: &mut ExecStateInner,
    mem: &MemView<'_>,
    fuel: &mut FuelCell,
    poll_word: &AtomicU64,
    carrier_tls: &mut i64,
    quantum: &mut u32,
    max_call_depth: usize,
) -> HotExit {
    let top = *state.frames.last().unwrap();
    let mut pc: usize = top.pc as usize;
    let mut base: usize = top.base_reg;
    let mut f: &CompiledFunc = &code.funcs[top.func as usize];
    let mut ops: &[BcOp] = &f.ops;

    let poll_mask: u64 = if state.upcall_frames.len() >= MAX_SIG_HANDLER_NEST {
        !PollFlags::UPCALL
    } else {
        u64::MAX
    };
    let metered = fuel.metered;
    let initial_budget: u64 = if metered {
        fuel.remaining.min(u64::from(*quantum))
    } else {
        u64::from(*quantum)
    };
    let mut budget = initial_budget;

    let fast_mem = if mem.demand_limit == 0
        && mem.page_prots.is_none()
        && (mem.backed_pages.is_none() || (HAS_BACKED && !mem.backed_flat.is_empty()))
    {
        match (mem.region, mem.window) {
            (Some(region), Some(window)) => Some(FastMem {
                region,
                window,
                null_guard: mem.null_guard,
                write_fast: mem.readonly_ranges.is_empty(),
            }),
            _ => None,
        }
    } else {
        None
    };
    let backed_fast = if HAS_BACKED && !mem.backed_flat.is_empty() {
        let page = mem.page();
        Some(BackedFast {
            backed_flat: mem.backed_flat,
            backed_base_page: mem.backed_base_page,
            backed_lo_byte: mem.backed_base_page.saturating_mul(page),
            backed_hi_byte: mem
                .backed_base_page
                .saturating_add(mem.backed_flat.len() as u64)
                .saturating_mul(page),
            page_shift: page.trailing_zeros(),
            page_mask: page - 1,
        })
    } else {
        None
    };

    let has_tierup = state.tierup.is_some();
    let has_setjmps = !state.setjmps.is_empty();
    let has_upcalls = !state.upcall_frames.is_empty();
    let no_frame_units = state.frame_units.is_empty();
    let base_unlinked = cur_unit_id == 0 && fn_table.is_none_or(|t| !t.is_linked());

    macro_rules! sync_state {
        ($save_pc:expr) => {{
            if let Some(fr) = state.frames.last_mut() {
                fr.pc = $save_pc as u32;
            }
            let spent = initial_budget - budget;
            *quantum -= spent as u32;
            if metered {
                fuel.remaining -= spent;
            }
            if has_tierup {
                if let Some(ref mut tu) = state.tierup {
                    tu.work = tu.work.wrapping_add(spent);
                }
            }
        }};
    }

    macro_rules! hot_safepoint {
        ($op_pc:expr) => {{
            let p = poll_word.load(Ordering::Relaxed) & poll_mask;
            if p != 0 || budget == 0 {
                sync_state!($op_pc);
                if p != 0 {
                    return HotExit::Yield(YieldReason::Poll(PollFlags(p)));
                }
                if *quantum == 0 {
                    return HotExit::Yield(YieldReason::Quantum);
                }
                return HotExit::Yield(YieldReason::FuelRefill);
            }
            budget -= 1;
        }};
    }

    macro_rules! r {
        ($idx:expr) => {
            state.regs[base + ($idx) as usize]
        };
    }
    macro_rules! w {
        ($idx:expr, $val:expr) => {
            state.regs[base + ($idx) as usize] = $val
        };
    }

    macro_rules! hot_mem_try {
        ($expr:expr) => {
            match $expr {
                Ok(v) => v,
                Err(MemErr::Trap(t)) => {
                    sync_state!(pc + 1);
                    return HotExit::Trap(t);
                }
                Err(MemErr::PageFault(addr)) => {
                    sync_state!(pc);
                    return HotExit::PageFault(addr);
                }
            }
        };
    }

    loop {
        match ops[pc] {
            // ---- Constants & refs ----
            BcOp::ConstI32 { dst, val } => {
                w!(dst, Reg::from_i32(val));
                pc += 1;
            }
            BcOp::ConstI64 { dst, val } => {
                w!(dst, Reg::from_i64(val));
                pc += 1;
            }
            BcOp::ConstF32 { dst, bits } => {
                w!(dst, Reg::from_f32_bits(bits));
                pc += 1;
            }
            BcOp::ConstF64 { dst, bits } => {
                w!(dst, Reg::from_f64_bits(bits));
                pc += 1;
            }
            BcOp::RefFunc { dst, func } => {
                w!(dst, Reg::from_i32(func as i32));
                pc += 1;
            }

            // ---- Hot specialized scalar integers ----
            BcOp::Add32 { dst, a, b } => {
                w!(dst, Reg::from_i32(r!(a).i32().wrapping_add(r!(b).i32())));
                pc += 1;
            }
            BcOp::Sub32 { dst, a, b } => {
                w!(dst, Reg::from_i32(r!(a).i32().wrapping_sub(r!(b).i32())));
                pc += 1;
            }
            BcOp::Add64 { dst, a, b } => {
                w!(dst, Reg::from_i64(r!(a).i64().wrapping_add(r!(b).i64())));
                pc += 1;
            }
            BcOp::Sub64 { dst, a, b } => {
                w!(dst, Reg::from_i64(r!(a).i64().wrapping_sub(r!(b).i64())));
                pc += 1;
            }

            // ---- General scalar integers ----
            BcOp::IntBin32 { dst, op, a, b } => match bin32(op, r!(a).i32(), r!(b).i32()) {
                Ok(v) => {
                    w!(dst, Reg::from_i32(v));
                    pc += 1;
                }
                Err(t) => {
                    sync_state!(pc + 1);
                    return HotExit::Trap(t);
                }
            },
            BcOp::IntBin64 { dst, op, a, b } => match bin64(op, r!(a).i64(), r!(b).i64()) {
                Ok(v) => {
                    w!(dst, Reg::from_i64(v));
                    pc += 1;
                }
                Err(t) => {
                    sync_state!(pc + 1);
                    return HotExit::Trap(t);
                }
            },
            BcOp::IntBinImm32 { dst, op, a, imm } => match bin32(op, r!(a).i32(), imm) {
                Ok(v) => {
                    w!(dst, Reg::from_i32(v));
                    pc += 1;
                }
                Err(t) => {
                    sync_state!(pc + 1);
                    return HotExit::Trap(t);
                }
            },
            BcOp::IntBinImm64 { dst, op, a, imm } => match bin64(op, r!(a).i64(), imm) {
                Ok(v) => {
                    w!(dst, Reg::from_i64(v));
                    pc += 1;
                }
                Err(t) => {
                    sync_state!(pc + 1);
                    return HotExit::Trap(t);
                }
            },
            BcOp::IntCmp32 { dst, op, a, b } => {
                w!(
                    dst,
                    Reg::from_i32(i32::from(cmp32(op, r!(a).i32(), r!(b).i32())))
                );
                pc += 1;
            }
            BcOp::IntCmp64 { dst, op, a, b } => {
                w!(
                    dst,
                    Reg::from_i32(i32::from(cmp64(op, r!(a).i64(), r!(b).i64())))
                );
                pc += 1;
            }
            BcOp::IntCmpImm32 { dst, op, a, imm } => {
                w!(dst, Reg::from_i32(i32::from(cmp32(op, r!(a).i32(), imm))));
                pc += 1;
            }
            BcOp::IntCmpImm64 { dst, op, a, imm } => {
                w!(dst, Reg::from_i32(i32::from(cmp64(op, r!(a).i64(), imm))));
                pc += 1;
            }
            BcOp::IntUn32 { dst, op, a } => {
                w!(dst, Reg::from_i32(intun32(op, r!(a).i32())));
                pc += 1;
            }
            BcOp::IntUn64 { dst, op, a } => {
                w!(dst, Reg::from_i64(intun64(op, r!(a).i64())));
                pc += 1;
            }
            BcOp::Eqz32 { dst, a } => {
                w!(dst, Reg::from_i32(i32::from(r!(a).i32() == 0)));
                pc += 1;
            }
            BcOp::Eqz64 { dst, a } => {
                w!(dst, Reg::from_i32(i32::from(r!(a).i64() == 0)));
                pc += 1;
            }
            BcOp::Convert { dst, op, a } => {
                w!(dst, convert(op, r!(a)));
                pc += 1;
            }
            BcOp::Select { dst, cond, a, b } => {
                let chosen = if r!(cond).i32() != 0 { r!(a) } else { r!(b) };
                w!(dst, chosen);
                pc += 1;
            }

            // ---- Hot specialized linear memory ----
            BcOp::Load32 { dst, addr, offset } => {
                let a = r!(addr).u64();
                let v = if let Some(fm) = fast_mem {
                    let eff = match fm.window.checked(a, offset, 4) {
                        Some(e) if e >= fm.null_guard => e,
                        _ => {
                            sync_state!(pc + 1);
                            return HotExit::Trap(Trap::MemoryFault);
                        }
                    };
                    if HAS_BACKED {
                        if let Some(bm) = backed_fast {
                            Reg::from_i32(
                                hot_mem_try!(bm.read_word(fm.region, mem, eff, 4)) as u32 as i32
                            )
                        } else {
                            Reg::from_i32(fm.region.read_word(eff, 4) as u32 as i32)
                        }
                    } else {
                        Reg::from_i32(fm.region.read_word(eff, 4) as u32 as i32)
                    }
                } else {
                    hot_mem_try!(slow_load32(mem, a, offset))
                };
                w!(dst, v);
                pc += 1;
            }
            BcOp::Load64 { dst, addr, offset } => {
                let a = r!(addr).u64();
                let v = if let Some(fm) = fast_mem {
                    let eff = match fm.window.checked(a, offset, 8) {
                        Some(e) if e >= fm.null_guard => e,
                        _ => {
                            sync_state!(pc + 1);
                            return HotExit::Trap(Trap::MemoryFault);
                        }
                    };
                    if HAS_BACKED {
                        if let Some(bm) = backed_fast {
                            Reg::from_i64(hot_mem_try!(bm.read_word(fm.region, mem, eff, 8)) as i64)
                        } else {
                            Reg::from_i64(fm.region.read_word(eff, 8) as i64)
                        }
                    } else {
                        Reg::from_i64(fm.region.read_word(eff, 8) as i64)
                    }
                } else {
                    hot_mem_try!(slow_load64(mem, a, offset))
                };
                w!(dst, v);
                pc += 1;
            }
            BcOp::Store32 { addr, val, offset } => {
                let a = r!(addr).u64();
                let v = r!(val).0 as u64;
                if let Some(fm) = fast_mem {
                    if fm.write_fast {
                        let eff = match fm.window.checked(a, offset, 4) {
                            Some(e) if e >= fm.null_guard => e,
                            _ => {
                                sync_state!(pc + 1);
                                return HotExit::Trap(Trap::MemoryFault);
                            }
                        };
                        if HAS_BACKED {
                            if let Some(bm) = backed_fast {
                                hot_mem_try!(bm.write_word(fm.region, mem, eff, 4, v));
                            } else {
                                fm.region.write_word(eff, 4, v);
                            }
                        } else {
                            fm.region.write_word(eff, 4, v);
                        }
                    } else {
                        hot_mem_try!(slow_store32(mem, a, offset, v));
                    }
                } else {
                    hot_mem_try!(slow_store32(mem, a, offset, v));
                }
                pc += 1;
            }
            BcOp::Store64 { addr, val, offset } => {
                let a = r!(addr).u64();
                let v = r!(val).0 as u64;
                if let Some(fm) = fast_mem {
                    if fm.write_fast {
                        let eff = match fm.window.checked(a, offset, 8) {
                            Some(e) if e >= fm.null_guard => e,
                            _ => {
                                sync_state!(pc + 1);
                                return HotExit::Trap(Trap::MemoryFault);
                            }
                        };
                        if HAS_BACKED {
                            if let Some(bm) = backed_fast {
                                hot_mem_try!(bm.write_word(fm.region, mem, eff, 8, v));
                            } else {
                                fm.region.write_word(eff, 8, v);
                            }
                        } else {
                            fm.region.write_word(eff, 8, v);
                        }
                    } else {
                        hot_mem_try!(slow_store64(mem, a, offset, v));
                    }
                } else {
                    hot_mem_try!(slow_store64(mem, a, offset, v));
                }
                pc += 1;
            }
            BcOp::Load {
                dst,
                op,
                addr,
                offset,
            } => {
                let a = r!(addr).u64();
                let v = hot_mem_try!(slow_load_any(mem, op, a, offset));
                w!(dst, v);
                pc += 1;
            }
            BcOp::Store {
                op,
                addr,
                val,
                offset,
            } => {
                let a = r!(addr).u64();
                hot_mem_try!(slow_store_any(mem, op, a, offset, r!(val)));
                pc += 1;
            }

            // ---- TLS ----
            BcOp::VcpuTlsGet { dst } => {
                w!(dst, Reg::from_i64(*carrier_tls));
                pc += 1;
            }
            BcOp::VcpuTlsSet { val } => {
                *carrier_tls = r!(val).i64();
                pc += 1;
            }

            // ---- Control flow ----
            BcOp::Br { edge } => {
                let e = f.edges[edge as usize];
                if e.is_back_edge {
                    hot_safepoint!(pc);
                }
                state.apply_edge(&f.moves, base, &e);
                pc = e.target_pc as usize;
            }
            BcOp::BrIf {
                cond,
                then_edge,
                else_edge,
            } => {
                let edge_idx = if r!(cond).i32() != 0 {
                    then_edge
                } else {
                    else_edge
                };
                let e = f.edges[edge_idx as usize];
                if e.is_back_edge {
                    hot_safepoint!(pc);
                }
                state.apply_edge(&f.moves, base, &e);
                pc = e.target_pc as usize;
            }
            BcOp::BrTable {
                idx,
                edges_start,
                edges_len,
                default_edge,
            } => {
                let raw = r!(idx).i32() as u32;
                let edge_idx = if raw < edges_len {
                    edges_start + raw
                } else {
                    default_edge
                };
                let e = f.edges[edge_idx as usize];
                if e.is_back_edge {
                    hot_safepoint!(pc);
                }
                state.apply_edge(&f.moves, base, &e);
                pc = e.target_pc as usize;
            }

            // ---- Same-unit direct / indirect calls & returns ----
            BcOp::Call {
                dst,
                func,
                args_start,
                args_len,
                ..
            } => {
                if !no_frame_units || (has_tierup && base_unlinked) {
                    sync_state!(pc);
                    return HotExit::ColdOp;
                }
                hot_safepoint!(pc);
                if state.frames.len() >= max_call_depth {
                    sync_state!(pc + 1);
                    return HotExit::Trap(Trap::StackOverflow);
                }
                #[cfg(feature = "callprof")]
                if base_unlinked {
                    crate::callprof::hit(func);
                }
                state.frames.last_mut().unwrap().pc = (pc + 1) as u32;
                let callee = &code.funcs[func as usize];
                let new_base = base + f.num_regs as usize;
                state.ensure_regs(new_base + callee.num_regs as usize);
                let a_start = args_start as usize;
                let a_len = args_len as usize;
                let caller_args = &f.arg_regs;
                for i in 0..a_len {
                    let src_reg = caller_args[a_start + i] as usize;
                    state.regs[new_base + i] = state.regs[base + src_reg];
                }
                state.frames.push(Frame {
                    unit_id: cur_unit_id,
                    func,
                    pc: 0,
                    num_regs: callee.num_regs,
                    base_reg: new_base,
                    ret_dst: base + dst as usize,
                    invoke_flags: 0,
                });
                f = callee;
                ops = &f.ops;
                base = new_base;
                pc = 0;
            }
            BcOp::CallIndirect {
                dst,
                expected_type,
                idx,
                args_start,
                args_len,
                ..
            } => {
                if !no_frame_units || has_tierup {
                    sync_state!(pc);
                    return HotExit::ColdOp;
                }
                let idx_val = r!(idx).i32();
                let target = if let Some(tbl) = fn_table {
                    tbl.resolve_indirect_same_unit(cur_unit_id, code, idx_val, expected_type)
                } else {
                    match code.resolve_indirect(idx_val, expected_type) {
                        Some(func) => IndirectFast::SameUnit(func),
                        None => IndirectFast::Trap,
                    }
                };
                let func = match target {
                    IndirectFast::SameUnit(func) => func,
                    IndirectFast::CrossUnit => {
                        sync_state!(pc);
                        return HotExit::ColdOp;
                    }
                    IndirectFast::Trap => {
                        hot_safepoint!(pc);
                        sync_state!(pc + 1);
                        return HotExit::Trap(Trap::IndirectCallType);
                    }
                };
                hot_safepoint!(pc);
                if state.frames.len() >= max_call_depth {
                    sync_state!(pc + 1);
                    return HotExit::Trap(Trap::StackOverflow);
                }
                #[cfg(feature = "callprof")]
                if base_unlinked {
                    crate::callprof::hit(func);
                }
                state.frames.last_mut().unwrap().pc = (pc + 1) as u32;
                let callee = &code.funcs[func as usize];
                let new_base = base + f.num_regs as usize;
                state.ensure_regs(new_base + callee.num_regs as usize);
                let a_start = args_start as usize;
                let a_len = args_len as usize;
                let caller_args = &f.arg_regs;
                for i in 0..a_len {
                    let src_reg = caller_args[a_start + i] as usize;
                    state.regs[new_base + i] = state.regs[base + src_reg];
                }
                state.frames.push(Frame {
                    unit_id: cur_unit_id,
                    func,
                    pc: 0,
                    num_regs: callee.num_regs,
                    base_reg: new_base,
                    ret_dst: base + dst as usize,
                    invoke_flags: 0,
                });
                f = callee;
                ops = &f.ops;
                base = new_base;
                pc = 0;
            }
            BcOp::Return {
                vals_start,
                vals_len,
            } => {
                if state.frames.len() <= 1
                    || !no_frame_units
                    || has_setjmps
                    || has_upcalls
                    || has_tierup
                {
                    sync_state!(pc);
                    return HotExit::ColdOp;
                }
                let finished = state.frames.pop().unwrap();
                let v_start = vals_start as usize;
                let v_len = vals_len as usize;
                let ret_dst = finished.ret_dst;
                let callee_args = &f.arg_regs;
                for i in 0..v_len {
                    let reg = callee_args[v_start + i] as usize;
                    state.regs[ret_dst + i] = state.regs[base + reg];
                }
                let caller = *state.frames.last().unwrap();
                f = &code.funcs[caller.func as usize];
                ops = &f.ops;
                base = caller.base_reg;
                pc = caller.pc as usize;
            }
            BcOp::ReturnCall {
                func,
                args_start,
                args_len,
            } => {
                if !no_frame_units || has_setjmps {
                    sync_state!(pc);
                    return HotExit::ColdOp;
                }
                hot_safepoint!(pc);
                let callee = &code.funcs[func as usize];
                let a_start = args_start as usize;
                let a_len = args_len as usize;
                let cur_args = &f.arg_regs;
                state.scratch_moves.clear();
                for i in 0..a_len {
                    let src_reg = cur_args[a_start + i] as usize;
                    state.scratch_moves.push(state.regs[base + src_reg]);
                }
                state.ensure_regs(base + callee.num_regs as usize);
                for (i, &v) in state.scratch_moves.iter().enumerate() {
                    state.regs[base + i] = v;
                }
                let fr = state.frames.last_mut().unwrap();
                fr.func = func;
                fr.pc = 0;
                fr.num_regs = callee.num_regs;
                f = callee;
                ops = &f.ops;
                pc = 0;
            }

            // ---- Cold ops: hand off cleanly to `step_inner` ----
            _ => {
                sync_state!(pc);
                return HotExit::ColdOp;
            }
        }
        if SINGLE_STEP {
            sync_state!(pc);
            return HotExit::SingleStep;
        }
    }
}

#[inline]
fn poll_mask_of(state: &ExecStateInner) -> u64 {
    if state.upcall_frames.len() >= MAX_SIG_HANDLER_NEST {
        !PollFlags::UPCALL
    } else {
        u64::MAX
    }
}

#[inline]
fn charge_safepoint(
    state: &mut ExecStateInner,
    fuel: &mut FuelCell,
    poll_word: &AtomicU64,
    quantum: &mut u32,
    restore_pc: u32,
) -> Option<Step> {
    let p = poll_word.load(Ordering::Relaxed) & poll_mask_of(state);
    if p != 0 {
        if let Some(fr) = state.frames.last_mut() {
            fr.pc = restore_pc;
        }
        return Some(Step::Yield(YieldReason::Poll(PollFlags(p))));
    }
    if *quantum == 0 {
        if let Some(fr) = state.frames.last_mut() {
            fr.pc = restore_pc;
        }
        return Some(Step::Yield(YieldReason::Quantum));
    }
    if !fuel.charge_one() {
        if let Some(fr) = state.frames.last_mut() {
            fr.pc = restore_pc;
        }
        return Some(Step::Yield(YieldReason::FuelRefill));
    }
    if let Some(ref mut tu) = state.tierup {
        tu.work = tu.work.wrapping_add(1);
    }
    *quantum -= 1;
    None
}

#[allow(clippy::too_many_arguments)]
fn step_inner<const SINGLE_STEP: bool>(
    code: &Code,
    fn_table: Option<&BytecodeFnTable>,
    state: &mut ExecStateInner,
    mem: &MemView<'_>,
    fuel: &mut FuelCell,
    poll_word: &AtomicU64,
    carrier_tls: &mut i64,
    cfg: StepConfig,
) -> Step {
    let mut quantum = cfg.quantum.max(1);

    // Charge initial entry safepoint once before running the first instruction.
    if state.entry_pending_safepoint {
        let p = poll_word.load(Ordering::Relaxed) & poll_mask_of(state);
        if p != 0 {
            return Step::Yield(YieldReason::Poll(PollFlags(p)));
        }
        if !fuel.charge_one() {
            return Step::Yield(YieldReason::FuelRefill);
        }
        state.entry_pending_safepoint = false;
    }

    loop {
        if state.frames.is_empty() {
            return Step::Finished(ContextExit::Returned(Vec::new()));
        }
        if !state.frame_units.is_empty() {
            if let Some(step) = step_non_base::<SINGLE_STEP>(
                code,
                fn_table,
                state,
                mem,
                fuel,
                poll_word,
                carrier_tls,
                &mut quantum,
                cfg.max_call_depth,
            ) {
                return step;
            }
            continue;
        }

        match run_hot_dispatch::<SINGLE_STEP>(
            code,
            0,
            fn_table,
            state,
            mem,
            fuel,
            poll_word,
            carrier_tls,
            &mut quantum,
            cfg.max_call_depth,
        ) {
            HotExit::ColdOp => {}
            HotExit::Yield(r) => return Step::Yield(r),
            HotExit::Trap(t) => return Step::Finished(ContextExit::Trapped(t)),
            HotExit::PageFault(addr) => return Step::PageFault { addr },
            HotExit::SingleStep => return Step::Yield(YieldReason::Quantum),
        }

        let (func_idx, pc, base) = {
            let frame = state.frames.last_mut().unwrap();
            let func_idx = frame.func as usize;
            let pc = frame.pc;
            let base = frame.base_reg;
            frame.pc = pc + 1;
            (func_idx, pc, base)
        };
        let f = &code.funcs[func_idx];
        match f.ops[pc as usize] {
            BcOp::CapCall {
                dst,
                nresults,
                type_id,
                op: cap_op,
                handle,
                args_start,
                args_len,
            } => {
                let h = if handle == CAP_NO_HANDLE {
                    0
                } else {
                    state.regs[base + handle as usize].i32()
                };
                let a_start = args_start as usize;
                let a_len = (args_len as usize).min(MAX_CAP_ARGS);
                for i in 0..a_len {
                    let src_reg = f.arg_regs[a_start + i] as usize;
                    state.cap_args[i] = state.regs[base + src_reg].i64();
                }
                let eff_op = if let Some(got) = fn_table.and_then(|t| t.linked_got(0)) {
                    remap_pic_cap_op(got, type_id, cap_op)
                } else {
                    cap_op
                };
                state.pending = Some(PendingResult {
                    base_reg: base,
                    dst_reg: dst,
                    count: nresults,
                    op_pc: pc,
                });
                return Step::CallCap {
                    handle: h,
                    type_id,
                    op: eff_op,
                    nargs: a_len as u8,
                    nresults,
                };
            }
            BcOp::ContResume { dst, k, arg, block } => {
                if let Some(y) = charge_safepoint(state, fuel, poll_word, &mut quantum, pc) {
                    return y;
                }
                let handle = state.regs[base + k as usize].i64();
                let val = state.regs[base + arg as usize].i64();
                state.pending = Some(PendingResult {
                    base_reg: base,
                    dst_reg: dst,
                    count: 2,
                    op_pc: pc,
                });
                return Step::FiberResume { handle, val, block };
            }
            BcOp::Suspend { dst, val } => {
                let v = state.regs[base + val as usize].i64();
                state.pending = Some(PendingResult {
                    base_reg: base,
                    dst_reg: dst,
                    count: 1,
                    op_pc: pc,
                });
                return Step::FiberSuspend { val: v };
            }
            BcOp::MemoryWait {
                dst,
                ty,
                addr,
                expected,
                timeout,
            } => {
                let width = atomic_width(ty);
                let eff = match mem.check_read(state.regs[base + addr as usize].u64(), 0, width) {
                    Ok((_, eff)) if eff % u64::from(width) == 0 => eff,
                    _ => return Step::Finished(ContextExit::Trapped(Trap::MemoryFault)),
                };
                let exp = match ty {
                    IntTy::I32 => state.regs[base + expected as usize].i32() as u32 as i64,
                    IntTy::I64 => state.regs[base + expected as usize].i64(),
                };
                let timeout_ns = state.regs[base + timeout as usize].i64();
                state.pending = Some(PendingResult {
                    base_reg: base,
                    dst_reg: dst,
                    count: 1,
                    op_pc: pc,
                });
                return Step::FutexWait {
                    addr: eff,
                    expected: exp,
                    width64: ty == IntTy::I64,
                    timeout_ns,
                };
            }
            BcOp::MemoryNotify { dst, addr, count } => {
                let eff = match mem.confine_for_notify(state.regs[base + addr as usize].u64()) {
                    Ok(eff) => eff,
                    Err(t) => return Step::Finished(ContextExit::Trapped(t)),
                };
                let c = state.regs[base + count as usize].i32() as u32;
                state.pending = Some(PendingResult {
                    base_reg: base,
                    dst_reg: dst,
                    count: 1,
                    op_pc: pc,
                });
                return Step::FutexNotify {
                    addr: eff,
                    count: c,
                };
            }
            op => {
                if let Some(step) = step_cold_op(
                    code,
                    None,
                    0,
                    fn_table,
                    state,
                    mem,
                    fuel,
                    poll_word,
                    &mut quantum,
                    cfg.max_call_depth,
                    func_idx,
                    pc,
                    base,
                    op,
                ) {
                    return step;
                }
                if SINGLE_STEP {
                    return Step::Yield(YieldReason::Quantum);
                }
            }
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn step_non_base<const SINGLE_STEP: bool>(
    code: &Code,
    fn_table: Option<&BytecodeFnTable>,
    state: &mut ExecStateInner,
    mem: &MemView<'_>,
    fuel: &mut FuelCell,
    poll_word: &AtomicU64,
    carrier_tls: &mut i64,
    quantum: &mut u32,
    max_call_depth: usize,
) -> Option<Step> {
    let top_idx = state.frames.len() - 1;
    let cur_unit_code = state.frame_unit_arc(top_idx);
    let cur_unit_id = state.frames[top_idx].unit_id;
    let cur_code: &Code = cur_unit_code.as_deref().unwrap_or(code);

    match run_hot_dispatch::<SINGLE_STEP>(
        cur_code,
        cur_unit_id,
        fn_table,
        state,
        mem,
        fuel,
        poll_word,
        carrier_tls,
        quantum,
        max_call_depth,
    ) {
        HotExit::ColdOp => {}
        HotExit::Yield(r) => return Some(Step::Yield(r)),
        HotExit::Trap(t) => return Some(Step::Finished(ContextExit::Trapped(t))),
        HotExit::PageFault(addr) => return Some(Step::PageFault { addr }),
        HotExit::SingleStep => return Some(Step::Yield(YieldReason::Quantum)),
    }

    let (func_idx, pc, base) = {
        let frame = state.frames.last_mut().unwrap();
        let func_idx = frame.func as usize;
        let pc = frame.pc;
        let base = frame.base_reg;
        frame.pc = pc + 1;
        (func_idx, pc, base)
    };
    let op = cur_code.funcs[func_idx].ops[pc as usize];
    if let Some(step) = step_cold_op(
        code,
        cur_unit_code,
        cur_unit_id,
        fn_table,
        state,
        mem,
        fuel,
        poll_word,
        quantum,
        max_call_depth,
        func_idx,
        pc,
        base,
        op,
    ) {
        return Some(step);
    }
    if SINGLE_STEP {
        return Some(Step::Yield(YieldReason::Quantum));
    }
    None
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn step_cold_op(
    code: &Code,
    cur_unit_code: Option<Arc<Code>>,
    cur_unit_id: u32,
    fn_table: Option<&BytecodeFnTable>,
    state: &mut ExecStateInner,
    mem: &MemView<'_>,
    fuel: &mut FuelCell,
    poll_word: &AtomicU64,
    quantum: &mut u32,
    max_call_depth: usize,
    func_idx: usize,
    pc: u32,
    base: usize,
    op: BcOp,
) -> Option<Step> {
    let cur_code: &Code = cur_unit_code.as_deref().unwrap_or(code);
    let f = &cur_code.funcs[func_idx];

    macro_rules! safepoint {
        ($restore_pc:expr) => {{
            if let Some(y) = charge_safepoint(state, fuel, poll_word, quantum, $restore_pc) {
                return Some(y);
            }
        }};
    }

    macro_rules! r {
        ($idx:expr) => {
            state.regs[base + ($idx) as usize]
        };
    }
    macro_rules! w {
        ($idx:expr, $val:expr) => {
            state.regs[base + ($idx) as usize] = $val
        };
    }

    macro_rules! mem_try {
        ($expr:expr) => {
            match $expr {
                Ok(v) => v,
                Err(MemErr::Trap(t)) => return Some(Step::Finished(ContextExit::Trapped(t))),
                Err(MemErr::PageFault(addr)) => {
                    if let Some(fr) = state.frames.last_mut() {
                        fr.pc = pc;
                    }
                    return Some(Step::PageFault { addr });
                }
            }
        };
    }

    match op {
        // ---- Unconditionally handled inside `run_hot` ----
        BcOp::ConstI32 { .. }
        | BcOp::ConstI64 { .. }
        | BcOp::ConstF32 { .. }
        | BcOp::ConstF64 { .. }
        | BcOp::RefFunc { .. }
        | BcOp::Add32 { .. }
        | BcOp::Sub32 { .. }
        | BcOp::Add64 { .. }
        | BcOp::Sub64 { .. }
        | BcOp::IntBin32 { .. }
        | BcOp::IntBin64 { .. }
        | BcOp::IntBinImm32 { .. }
        | BcOp::IntBinImm64 { .. }
        | BcOp::IntCmp32 { .. }
        | BcOp::IntCmp64 { .. }
        | BcOp::IntCmpImm32 { .. }
        | BcOp::IntCmpImm64 { .. }
        | BcOp::IntUn32 { .. }
        | BcOp::IntUn64 { .. }
        | BcOp::Eqz32 { .. }
        | BcOp::Eqz64 { .. }
        | BcOp::Convert { .. }
        | BcOp::Select { .. }
        | BcOp::Load32 { .. }
        | BcOp::Load64 { .. }
        | BcOp::Store32 { .. }
        | BcOp::Store64 { .. }
        | BcOp::Load { .. }
        | BcOp::Store { .. }
        | BcOp::VcpuTlsGet { .. }
        | BcOp::VcpuTlsSet { .. }
        | BcOp::Br { .. }
        | BcOp::BrIf { .. }
        | BcOp::BrTable { .. } => unreachable!("handled in run_hot"),

        BcOp::ConstV128 { dst, idx } => {
            w!(dst, Reg::from_v128(f.v128_pool[idx as usize]));
        }

        // ---- Scalar floats ----
        BcOp::FBin32 { dst, op, a, b } => {
            w!(dst, Reg::from_f32(fbin32(op, r!(a).f32(), r!(b).f32())))
        }
        BcOp::FBin64 { dst, op, a, b } => {
            w!(dst, Reg::from_f64(fbin64(op, r!(a).f64(), r!(b).f64())))
        }
        BcOp::FUn32 { dst, op, a } => w!(dst, Reg::from_f32(fun32(op, r!(a).f32()))),
        BcOp::FUn64 { dst, op, a } => w!(dst, Reg::from_f64(fun64(op, r!(a).f64()))),
        BcOp::Fma32 { dst, a, b, c } => {
            w!(
                dst,
                Reg::from_f32(libm::fmaf(r!(a).f32(), r!(b).f32(), r!(c).f32()))
            )
        }
        BcOp::Fma64 { dst, a, b, c } => {
            w!(
                dst,
                Reg::from_f64(libm::fma(r!(a).f64(), r!(b).f64(), r!(c).f64()))
            )
        }
        BcOp::WideMulU { dst, a, b } => {
            let p = u128::from(r!(a).i64() as u64) * u128::from(r!(b).i64() as u64);
            w!(dst, Reg::from_i64(p as i64));
            w!(dst + 1, Reg::from_i64((p >> 64) as i64));
        }
        BcOp::WideMulS { dst, a, b } => {
            let p = i128::from(r!(a).i64()) * i128::from(r!(b).i64());
            w!(dst, Reg::from_i64(p as i64));
            w!(dst + 1, Reg::from_i64((p >> 64) as i64));
        }
        BcOp::WideAdd128 {
            dst,
            a_lo,
            a_hi,
            b_lo,
            b_hi,
        } => {
            let av = (u128::from(r!(a_hi).i64() as u64) << 64) | u128::from(r!(a_lo).i64() as u64);
            let bv = (u128::from(r!(b_hi).i64() as u64) << 64) | u128::from(r!(b_lo).i64() as u64);
            let s = av.wrapping_add(bv);
            w!(dst, Reg::from_i64(s as i64));
            w!(dst + 1, Reg::from_i64((s >> 64) as i64));
        }
        BcOp::WideSub128 {
            dst,
            a_lo,
            a_hi,
            b_lo,
            b_hi,
        } => {
            let av = (u128::from(r!(a_hi).i64() as u64) << 64) | u128::from(r!(a_lo).i64() as u64);
            let bv = (u128::from(r!(b_hi).i64() as u64) << 64) | u128::from(r!(b_lo).i64() as u64);
            let d = av.wrapping_sub(bv);
            w!(dst, Reg::from_i64(d as i64));
            w!(dst + 1, Reg::from_i64((d >> 64) as i64));
        }
        BcOp::FCmp32 { dst, op, a, b } => {
            w!(
                dst,
                Reg::from_i32(i32::from(fcmp32(op, r!(a).f32(), r!(b).f32())))
            )
        }
        BcOp::FCmp64 { dst, op, a, b } => {
            w!(
                dst,
                Reg::from_i32(i32::from(fcmp64(op, r!(a).f64(), r!(b).f64())))
            )
        }
        BcOp::FToISat { dst, op, a } => w!(dst, fto_i_sat(op, r!(a))),
        BcOp::FToITrap { dst, op, a } => match fto_i_trap(op, r!(a)) {
            Ok(v) => w!(dst, v),
            Err(t) => return Some(Step::Finished(ContextExit::Trapped(t))),
        },
        BcOp::IToF { dst, op, a } => w!(dst, i_to_f(op, r!(a))),
        BcOp::Cast { dst, op, a } => w!(dst, cast(op, r!(a))),

        // ---- Bulk linear memory ----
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
            let d = r!(dst_addr).u64();
            let s = r!(src_addr).u64();
            let n = r!(len).u64();
            mem_try!(mem.check_span(s, n, false));
            let region = mem_try!(mem.check_span(d, n, true));
            if n > 0 {
                mem_try!(mem.copy_within_raw(region, d, s, n));
            }
        }
        BcOp::MemFill { dst_addr, val, len } => {
            let d = r!(dst_addr).u64();
            let b = r!(val).i32() as u8;
            let n = r!(len).u64();
            let region = mem_try!(mem.check_span(d, n, true));
            if n > 0 {
                mem_try!(mem.fill_raw(region, d, n, b));
            }
        }

        // ---- Atomics & futex ----
        BcOp::AtomicLoad {
            dst,
            ty,
            addr,
            offset,
        } => {
            let width = atomic_width(ty);
            let a = r!(addr).u64();
            if a.checked_add(offset)
                .is_none_or(|e| e % u64::from(width) != 0)
            {
                return Some(Step::Finished(ContextExit::Trapped(Trap::MemoryFault)));
            }
            let (region, eff) = mem_try!(mem.check_read(a, offset, width));
            let v = mem_try!(mem.atomic_load_raw(region, eff, width));
            w!(
                dst,
                match ty {
                    IntTy::I32 => Reg::from_i32(v as u32 as i32),
                    IntTy::I64 => Reg::from_i64(v as i64),
                }
            );
        }
        BcOp::AtomicStore {
            ty,
            addr,
            val,
            offset,
        } => {
            let width = atomic_width(ty);
            let a = r!(addr).u64();
            if a.checked_add(offset)
                .is_none_or(|e| e % u64::from(width) != 0)
            {
                return Some(Step::Finished(ContextExit::Trapped(Trap::MemoryFault)));
            }
            let (region, eff) = mem_try!(mem.check_write(a, offset, width));
            mem_try!(mem.atomic_store_raw(region, eff, width, r!(val).u64()));
        }
        BcOp::AtomicRmw {
            dst,
            ty,
            op,
            addr,
            val,
            offset,
        } => {
            let width = atomic_width(ty);
            let a = r!(addr).u64();
            if a.checked_add(offset)
                .is_none_or(|e| e % u64::from(width) != 0)
            {
                return Some(Step::Finished(ContextExit::Trapped(Trap::MemoryFault)));
            }
            let (region, eff) = mem_try!(mem.check_write(a, offset, width));
            let old = mem_try!(mem.atomic_rmw_raw(region, eff, width, op, r!(val).u64()));
            w!(
                dst,
                match ty {
                    IntTy::I32 => Reg::from_i32(old as u32 as i32),
                    IntTy::I64 => Reg::from_i64(old as i64),
                }
            );
        }
        BcOp::AtomicCmpxchg { idx } => {
            let cx = f.cmpxchg_ops[idx as usize];
            let width = atomic_width(cx.ty);
            let a = r!(cx.addr).u64();
            if a.checked_add(cx.offset)
                .is_none_or(|e| e % u64::from(width) != 0)
            {
                return Some(Step::Finished(ContextExit::Trapped(Trap::MemoryFault)));
            }
            let (region, eff) = mem_try!(mem.check_write(a, cx.offset, width));
            let old = mem_try!(mem.atomic_cmpxchg_raw(
                region,
                eff,
                width,
                r!(cx.expected).u64(),
                r!(cx.replacement).u64(),
            ));
            w!(
                cx.dst,
                match cx.ty {
                    IntTy::I32 => Reg::from_i32(old as u32 as i32),
                    IntTy::I64 => Reg::from_i64(old as i64),
                }
            );
        }
        BcOp::AtomicFence { order } => {
            let ord = match order {
                IrOrdering::Relaxed => None,
                IrOrdering::Acquire => Some(Ordering::Acquire),
                IrOrdering::Release => Some(Ordering::Release),
                IrOrdering::AcqRel => Some(Ordering::AcqRel),
                IrOrdering::SeqCst => Some(Ordering::SeqCst),
            };
            if let Some(o) = ord {
                core::sync::atomic::fence(o);
            }
        }
        BcOp::MemoryWait {
            dst,
            ty,
            addr,
            expected,
            timeout,
        } => {
            let width = atomic_width(ty);
            let eff = match mem.check_read(r!(addr).u64(), 0, width) {
                Ok((_, eff)) if eff % u64::from(width) == 0 => eff,
                _ => return Some(Step::Finished(ContextExit::Trapped(Trap::MemoryFault))),
            };
            let exp = match ty {
                IntTy::I32 => r!(expected).i32() as u32 as i64,
                IntTy::I64 => r!(expected).i64(),
            };
            let timeout_ns = r!(timeout).i64();
            state.pending = Some(PendingResult {
                base_reg: base,
                dst_reg: dst,
                count: 1,
                op_pc: pc,
            });
            return Some(Step::FutexWait {
                addr: eff,
                expected: exp,
                width64: ty == IntTy::I64,
                timeout_ns,
            });
        }
        BcOp::MemoryNotify { dst, addr, count } => {
            let eff = match mem.confine_for_notify(r!(addr).u64()) {
                Ok(eff) => eff,
                Err(t) => return Some(Step::Finished(ContextExit::Trapped(t))),
            };
            let c = r!(count).i32() as u32;
            state.pending = Some(PendingResult {
                base_reg: base,
                dst_reg: dst,
                count: 1,
                op_pc: pc,
            });
            return Some(Step::FutexNotify {
                addr: eff,
                count: c,
            });
        }

        // ---- Threads & fibers ----
        BcOp::ThreadSpawn {
            dst,
            func,
            arg0,
            arg1,
        } => {
            let a0 = r!(arg0).i64();
            let a1 = r!(arg1).i64();
            state.pending = Some(PendingResult {
                base_reg: base,
                dst_reg: dst,
                count: 1,
                op_pc: pc,
            });
            return Some(Step::ThreadSpawn {
                unit_id: cur_unit_id,
                func_idx: func,
                arg0: a0,
                arg1: a1,
            });
        }
        BcOp::ThreadJoin { dst, handle } => {
            let h = r!(handle).i32();
            state.pending = Some(PendingResult {
                base_reg: base,
                dst_reg: dst,
                count: 2,
                op_pc: pc,
            });
            return Some(Step::ThreadJoin { handle: h });
        }
        BcOp::ContNew { dst, func, arg0 } => {
            let func_idx = r!(func).i32() as u32;
            let a0 = r!(arg0).i64();
            state.pending = Some(PendingResult {
                base_reg: base,
                dst_reg: dst,
                count: 1,
                op_pc: pc,
            });
            return Some(Step::FiberNew { func_idx, arg0: a0 });
        }
        BcOp::ContResume { dst, k, arg, block } => {
            safepoint!(pc);
            let handle = r!(k).i64();
            let val = r!(arg).i64();
            state.pending = Some(PendingResult {
                base_reg: base,
                dst_reg: dst,
                count: 2,
                op_pc: pc,
            });
            return Some(Step::FiberResume { handle, val, block });
        }
        BcOp::Suspend { dst, val } => {
            let v = r!(val).i64();
            state.pending = Some(PendingResult {
                base_reg: base,
                dst_reg: dst,
                count: 1,
                op_pc: pc,
            });
            return Some(Step::FiberSuspend { val: v });
        }

        // ---- Intra-Context setjmp/longjmp ----
        BcOp::SetJmp { dst, buf } => {
            if state.setjmps.len() >= MAX_SETJMPS {
                return Some(Step::Finished(ContextExit::Trapped(Trap::StackOverflow)));
            }
            let (region, eff) = mem_try!(mem.check_write(r!(buf).u64(), 0, 8));
            let token = state.next_setjmp_token;
            state.next_setjmp_token = state.next_setjmp_token.wrapping_add(1).max(1);
            mem_try!(mem.write_word_raw(region, eff, 8, token));
            let frame_depth = state.frames.len();
            let saved_regs = state.regs[base..base + f.num_regs as usize].to_vec();
            state.setjmps.push(SetJmpCheckpoint {
                token,
                frame_depth,
                resume_pc: pc + 1,
                dst_reg: base + dst as usize,
                saved_regs,
            });
            w!(dst, Reg::from_i32(0));
        }
        BcOp::LongJmp { buf, val } => {
            let (region, eff) = mem_try!(mem.check_read(r!(buf).u64(), 0, 8));
            let token = mem_try!(mem.read_word_raw(region, eff, 8));
            let jump_val = {
                let v = r!(val).i32();
                if v == 0 {
                    1
                } else {
                    v
                }
            };
            let Some(pos) = state.setjmps.iter().rposition(|c| c.token == token) else {
                return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed)));
            };
            let cp = state.setjmps[pos].clone();
            if cp.frame_depth == 0
                || cp.frame_depth > state.frames.len()
                || state.crosses_jit_invoke(cp.frame_depth)
            {
                return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed)));
            }
            state.setjmps.truncate(pos + 1);
            let crossed_upcalls = state
                .upcall_frames
                .iter()
                .filter(|&&d| d > cp.frame_depth)
                .count() as u32;
            state.upcall_frames.retain(|&d| d <= cp.frame_depth);
            if let Some(ref mut tu) = state.tierup {
                tu.leave_interp(cp.frame_depth + 1);
            }
            state.frames.truncate(cp.frame_depth);
            state.truncate_frame_units(cp.frame_depth);
            let target_frame = state.frames.last_mut().unwrap();
            let target_base = target_frame.base_reg;
            target_frame.pc = cp.resume_pc;
            state.ensure_regs(target_base + cp.saved_regs.len());
            state.regs[target_base..target_base + cp.saved_regs.len()]
                .copy_from_slice(&cp.saved_regs);
            state.regs[cp.dst_reg] = Reg::from_i32(jump_val);
            if crossed_upcalls > 0 {
                return Some(Step::UpcallFinished(crossed_upcalls));
            }
        }

        // ---- Slow-path calls, returns, & capability dispatch ----
        BcOp::Call {
            dst,
            nresults,
            func,
            args_start,
            args_len,
        } => {
            safepoint!(pc);
            let a_start = args_start as usize;
            let a_len = args_len as usize;
            let is_base_unlinked = cur_unit_id == 0 && fn_table.is_none_or(|t| !t.is_linked());
            let tierup_slot = if is_base_unlinked {
                Some(func)
            } else {
                fn_table
                    .filter(|t| t.is_linked())
                    .and_then(|t| t.linked_got(cur_unit_id))
                    .map(|g| g.ref_func_base.wrapping_add(func))
            };
            if let Some(slot) = tierup_slot {
                if let Some(ref tu) = state.tierup {
                    if tu.should_tierup(slot) {
                        let callee_rt = cur_code
                            .func_reg_types
                            .get(func as usize)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]);
                        let args = pack_tierup_args(
                            callee_rt,
                            &state.regs,
                            base,
                            &f.arg_regs,
                            a_start,
                            a_len,
                        );
                        state.pending = Some(PendingResult {
                            base_reg: base,
                            dst_reg: dst,
                            count: nresults,
                            op_pc: pc,
                        });
                        return Some(Step::TierUp {
                            module: tu.module,
                            func: slot,
                            args,
                        });
                    }
                }
            }
            if state.frames.len() >= max_call_depth {
                return Some(Step::Finished(ContextExit::Trapped(Trap::StackOverflow)));
            }
            #[cfg(feature = "callprof")]
            if is_base_unlinked {
                crate::callprof::hit(func);
            }
            let callee = &cur_code.funcs[func as usize];
            let new_base = base + f.num_regs as usize;
            state.ensure_regs(new_base + callee.num_regs as usize);
            for i in 0..a_len {
                let src_reg = f.arg_regs[a_start + i] as usize;
                state.regs[new_base + i] = state.regs[base + src_reg];
            }
            let frame_idx = state.frames.len();
            state.frames.push(Frame {
                unit_id: cur_unit_id,
                func,
                pc: 0,
                num_regs: callee.num_regs,
                base_reg: new_base,
                ret_dst: base + dst as usize,
                invoke_flags: 0,
            });
            state.push_frame_unit(frame_idx, cur_unit_code.clone());
            if let Some(slot) = tierup_slot {
                if let Some(ref mut tu) = state.tierup {
                    if tu.samples_interp(slot) {
                        tu.enter_interp(state.frames.len(), slot);
                    }
                }
            }
        }
        BcOp::CallIndirect {
            dst,
            nresults,
            expected_type,
            idx,
            args_start,
            args_len,
        } => {
            safepoint!(pc);
            let resolved = if let Some(tbl) = fn_table {
                tbl.resolve_indirect(r!(idx).i32(), expected_type)
            } else {
                code.resolve_indirect(r!(idx).i32(), expected_type)
                    .map(|func| (None, 0, func))
            };
            let Some((target_unit_code, target_unit_id, func)) = resolved else {
                return Some(Step::Finished(ContextExit::Trapped(Trap::IndirectCallType)));
            };
            let a_start = args_start as usize;
            let a_len = args_len as usize;
            let is_base_unlinked = target_unit_id == 0 && fn_table.is_none_or(|t| !t.is_linked());
            let tierup_slot = if is_base_unlinked {
                Some(func)
            } else {
                fn_table
                    .filter(|t| t.is_linked())
                    .and_then(|t| t.linked_got(target_unit_id))
                    .map(|g| g.ref_func_base.wrapping_add(func))
            };
            let target_code: &Code = target_unit_code.as_deref().unwrap_or(code);
            if let Some(slot) = tierup_slot {
                if let Some(ref tu) = state.tierup {
                    if tu.should_tierup(slot) {
                        let callee_rt = target_code
                            .func_reg_types
                            .get(func as usize)
                            .map(Vec::as_slice)
                            .unwrap_or(&[]);
                        let args = pack_tierup_args(
                            callee_rt,
                            &state.regs,
                            base,
                            &f.arg_regs,
                            a_start,
                            a_len,
                        );
                        state.pending = Some(PendingResult {
                            base_reg: base,
                            dst_reg: dst,
                            count: nresults,
                            op_pc: pc,
                        });
                        return Some(Step::TierUp {
                            module: tu.module,
                            func: slot,
                            args,
                        });
                    }
                }
            }
            if state.frames.len() >= max_call_depth {
                return Some(Step::Finished(ContextExit::Trapped(Trap::StackOverflow)));
            }
            #[cfg(feature = "callprof")]
            if is_base_unlinked {
                crate::callprof::hit(func);
            }
            let callee = &target_code.funcs[func as usize];
            let new_base = base + f.num_regs as usize;
            state.ensure_regs(new_base + callee.num_regs as usize);
            for i in 0..a_len {
                let src_reg = f.arg_regs[a_start + i] as usize;
                state.regs[new_base + i] = state.regs[base + src_reg];
            }
            let frame_idx = state.frames.len();
            state.frames.push(Frame {
                unit_id: target_unit_id,
                func,
                pc: 0,
                num_regs: callee.num_regs,
                base_reg: new_base,
                ret_dst: base + dst as usize,
                invoke_flags: 0,
            });
            state.push_frame_unit(frame_idx, target_unit_code);
            if let Some(slot) = tierup_slot {
                if let Some(ref mut tu) = state.tierup {
                    if tu.samples_interp(slot) {
                        tu.enter_interp(state.frames.len(), slot);
                    }
                }
            }
        }
        BcOp::CapCall {
            dst,
            nresults,
            type_id,
            op: cap_op,
            handle,
            args_start,
            args_len,
        } => {
            let h = if handle == CAP_NO_HANDLE {
                0
            } else {
                r!(handle).i32()
            };
            let a_start = args_start as usize;
            let a_len = (args_len as usize).min(MAX_CAP_ARGS);
            for i in 0..a_len {
                let src_reg = f.arg_regs[a_start + i] as usize;
                state.cap_args[i] = state.regs[base + src_reg].i64();
            }
            let eff_op = if let Some(got) = fn_table.and_then(|t| t.linked_got(cur_unit_id)) {
                remap_pic_cap_op(got, type_id, cap_op)
            } else {
                cap_op
            };
            state.pending = Some(PendingResult {
                base_reg: base,
                dst_reg: dst,
                count: nresults,
                op_pc: pc,
            });
            return Some(Step::CallCap {
                handle: h,
                type_id,
                op: eff_op,
                nargs: a_len as u8,
                nresults,
            });
        }

        // ---- Slow-path terminators ----
        BcOp::Return {
            vals_start,
            vals_len,
        } => {
            let popped_depth = state.frames.len();
            let finished = state.frames.pop().unwrap();
            let new_depth = state.frames.len();
            state.truncate_frame_units(new_depth);
            if !state.setjmps.is_empty() {
                state.setjmps.retain(|c| c.frame_depth <= new_depth);
            }
            if let Some(ref mut tu) = state.tierup {
                tu.leave_interp(popped_depth);
            }

            if state.upcall_frames.last() == Some(&popped_depth) {
                state.upcall_frames.pop();
                return Some(Step::UpcallFinished(1));
            }

            let v_start = vals_start as usize;
            let v_len = vals_len as usize;
            if state.frames.is_empty() {
                if state.is_fiber {
                    let val = if v_len > 0 {
                        let reg = f.arg_regs[v_start] as usize;
                        state.regs[base + reg].i64()
                    } else {
                        0
                    };
                    return Some(Step::FiberReturn { val });
                }
                let mut out = Vec::with_capacity(v_len);
                for i in 0..v_len {
                    let reg = f.arg_regs[v_start + i] as usize;
                    let raw = state.regs[base + reg];
                    let val = if f.result_types.get(i) == Some(&ValType::I32) {
                        i64::from(raw.i32())
                    } else {
                        raw.i64()
                    };
                    out.push(val);
                }
                return Some(Step::Finished(ContextExit::Returned(out)));
            }
            let ret_dst = finished.ret_dst;
            for i in 0..v_len {
                let reg = f.arg_regs[v_start + i] as usize;
                let val = state.regs[base + reg];
                state.regs[ret_dst + i] = val;
            }
        }
        BcOp::ReturnCall {
            func,
            args_start,
            args_len,
        } => {
            safepoint!(pc);
            let callee = &cur_code.funcs[func as usize];
            let a_start = args_start as usize;
            let a_len = args_len as usize;
            state.scratch_moves.clear();
            for i in 0..a_len {
                let src_reg = f.arg_regs[a_start + i] as usize;
                state.scratch_moves.push(state.regs[base + src_reg]);
            }
            let cur_depth = state.frames.len();
            if !state.setjmps.is_empty() {
                state.setjmps.retain(|c| c.frame_depth < cur_depth);
            }
            state.ensure_regs(base + callee.num_regs as usize);
            for (i, &v) in state.scratch_moves.iter().enumerate() {
                state.regs[base + i] = v;
            }
            let fr = state.frames.last_mut().unwrap();
            fr.func = func;
            fr.pc = 0;
            fr.num_regs = callee.num_regs;
        }
        BcOp::ReturnCallIndirect {
            expected_type,
            idx,
            args_start,
            args_len,
        } => {
            safepoint!(pc);
            let resolved = if let Some(tbl) = fn_table {
                tbl.resolve_indirect(r!(idx).i32(), expected_type)
            } else {
                code.resolve_indirect(r!(idx).i32(), expected_type)
                    .map(|func| (None, 0, func))
            };
            let Some((target_unit_code, target_unit_id, func)) = resolved else {
                return Some(Step::Finished(ContextExit::Trapped(Trap::IndirectCallType)));
            };
            let target_code: &Code = target_unit_code.as_deref().unwrap_or(code);
            let callee = &target_code.funcs[func as usize];
            let a_start = args_start as usize;
            let a_len = args_len as usize;
            state.scratch_moves.clear();
            for i in 0..a_len {
                let src_reg = f.arg_regs[a_start + i] as usize;
                state.scratch_moves.push(state.regs[base + src_reg]);
            }
            let cur_depth = state.frames.len();
            if !state.setjmps.is_empty() {
                state.setjmps.retain(|c| c.frame_depth < cur_depth);
            }
            state.ensure_regs(base + callee.num_regs as usize);
            for (i, &v) in state.scratch_moves.iter().enumerate() {
                state.regs[base + i] = v;
            }
            let fr = state.frames.last_mut().unwrap();
            fr.unit_id = target_unit_id;
            fr.func = func;
            fr.pc = 0;
            fr.num_regs = callee.num_regs;
            state.set_top_frame_unit(target_unit_code);
        }
        BcOp::Unreachable => return Some(Step::Finished(ContextExit::Trapped(Trap::Unreachable))),

        // ---- Core SIMD ----
        BcOp::V128Load { dst, addr, offset } => {
            let (region, eff) = mem_try!(mem.check_read(r!(addr).u64(), offset, 16));
            let mut bytes = [0u8; 16];
            mem_try!(mem.read_bytes_raw(region, eff, &mut bytes));
            w!(dst, Reg::from_v128(bytes));
        }
        BcOp::V128Store { addr, val, offset } => {
            let (region, eff) = mem_try!(mem.check_write(r!(addr).u64(), offset, 16));
            let bytes = r!(val).v128();
            mem_try!(mem.write_bytes_raw(region, eff, &bytes));
        }
        BcOp::Splat { dst, shape, a } => w!(dst, splat(shape, r!(a))),
        BcOp::ExtractLane {
            dst,
            shape,
            lane,
            signed,
            a,
        } => w!(dst, extract_lane(shape, lane, signed, r!(a))),
        BcOp::ReplaceLane {
            dst,
            shape,
            lane,
            a,
            val,
        } => w!(dst, replace_lane(shape, lane, r!(a), r!(val))),
        BcOp::VIntBin {
            dst,
            shape,
            op,
            a,
            b,
        } => match vint_bin(shape, op, r!(a), r!(b)) {
            Some(v) => w!(dst, v),
            None => return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed))),
        },
        BcOp::VFloatBin {
            dst,
            shape,
            op,
            a,
            b,
        } => match vfloat_bin(shape, op, r!(a), r!(b)) {
            Some(v) => w!(dst, v),
            None => return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed))),
        },
        BcOp::VBitBin { dst, op, a, b } => w!(dst, vbit_bin(op, r!(a), r!(b))),
        BcOp::VNot { dst, a } => w!(dst, Reg(!r!(a).0)),
        BcOp::Bitselect { dst, a, b, mask } => {
            let m = r!(mask).0;
            w!(dst, Reg((r!(a).0 & m) | (r!(b).0 & !m)));
        }
        BcOp::Shuffle {
            dst,
            lanes_idx,
            a,
            b,
        } => {
            let lanes = &f.v128_pool[lanes_idx as usize];
            w!(dst, vshuffle(lanes, r!(a), r!(b)));
        }
        BcOp::Swizzle { dst, a, b } => w!(dst, vswizzle(r!(a), r!(b))),
        // ---- Extended SIMD ----
        BcOp::VIntCmp {
            dst,
            shape,
            op,
            a,
            b,
        } => w!(dst, vint_cmp(shape, op, r!(a), r!(b))),
        BcOp::VFloatCmp {
            dst,
            shape,
            op,
            a,
            b,
        } => w!(dst, vfloat_cmp(shape, op, r!(a), r!(b))),
        BcOp::VShift {
            dst,
            shape,
            op,
            a,
            amt,
        } => w!(dst, vshift(shape, op, r!(a), r!(amt).i32() as u32)),
        BcOp::VIntUn { dst, shape, op, a } => w!(dst, vint_un(shape, op, r!(a))),
        BcOp::VSatBin {
            dst,
            shape,
            op,
            a,
            b,
        } => w!(dst, vsat_bin(shape, op, r!(a), r!(b))),
        BcOp::VWiden { dst, shape, op, a } => w!(dst, vwiden(shape, op, r!(a))),
        BcOp::VNarrow {
            dst,
            shape,
            op,
            a,
            b,
        } => w!(dst, vnarrow(shape, op, r!(a), r!(b))),
        BcOp::VConvert { dst, op, a } => w!(dst, vconvert(op, r!(a))),
        BcOp::VPMinMax {
            dst,
            shape,
            op,
            a,
            b,
        } => w!(dst, vpminmax(shape, op, r!(a), r!(b))),
        BcOp::VPopcnt { dst, a } => w!(dst, vpopcnt(r!(a))),
        BcOp::VAvgr { dst, shape, a, b } => w!(dst, vavgr(shape, r!(a), r!(b))),
        BcOp::VDot { dst, a, b } => w!(dst, vdot(r!(a), r!(b))),
        BcOp::VDotI8 { dst, a, b } => w!(dst, vdot_i8(r!(a), r!(b))),
        BcOp::VExtMul {
            dst,
            shape,
            op,
            a,
            b,
        } => w!(dst, vextmul(shape, op, r!(a), r!(b))),
        BcOp::VExtAddPairwise {
            dst,
            shape,
            signed,
            a,
        } => w!(dst, vextadd_pairwise(shape, signed, r!(a))),
        BcOp::VQ15MulrSat { dst, a, b } => w!(dst, vq15mulr_sat(r!(a), r!(b))),
        BcOp::VFma {
            dst,
            shape,
            neg,
            a,
            b,
            c,
        } => w!(dst, vfma(shape, neg, r!(a), r!(b), r!(c))),
        BcOp::VAnyTrue { dst, a } => w!(dst, vany_true(r!(a))),
        BcOp::VAllTrue { dst, shape, a } => w!(dst, vall_true(shape, r!(a))),
        BcOp::VBitmask { dst, shape, a } => w!(dst, vbitmask(shape, r!(a))),
        BcOp::VFloatUn { dst, shape, op, a } => w!(dst, vfloat_un(shape, op, r!(a))),
        BcOp::PicDataSelf { dst, offset, tls } => {
            let Some(b_addr) = fn_table.and_then(|t| t.pic_data_base(cur_unit_id, tls)) else {
                return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed)));
            };
            w!(dst, Reg::from_i64(b_addr.wrapping_add(offset) as i64));
        }
        BcOp::PicDataSym {
            dst,
            sym_idx,
            addend,
        } => {
            let Some(sym_addr) = fn_table.and_then(|t| t.pic_data_sym(cur_unit_id, sym_idx)) else {
                return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed)));
            };
            w!(
                dst,
                Reg::from_i64(sym_addr.wrapping_add(addend as u64) as i64)
            );
        }
        BcOp::PicDataTop { dst } => {
            let Some(data_top) = fn_table.and_then(|t| t.pic_data_top(cur_unit_id)) else {
                return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed)));
            };
            w!(dst, Reg::from_i64(data_top as i64));
        }
        BcOp::PicRefFunc { dst, func } => {
            let Some(ref_base) = fn_table.and_then(|t| t.pic_ref_func_base(cur_unit_id)) else {
                return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed)));
            };
            w!(dst, Reg::from_i32(ref_base.wrapping_add(func) as i32));
        }
        BcOp::PicRefSym { dst, sym_idx } => {
            let Some(slot) = fn_table.and_then(|t| t.pic_ref_sym(cur_unit_id, sym_idx)) else {
                return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed)));
            };
            w!(dst, Reg::from_i32(slot as i32));
        }
        BcOp::PicCallSym {
            dst,
            sym_idx,
            args_start,
            args_len,
            nresults,
        } => {
            let Some(tbl) = fn_table else {
                return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed)));
            };
            let Some(target) = tbl.pic_call_sym(cur_unit_id, sym_idx) else {
                return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed)));
            };
            let a_start = args_start as usize;
            let a_len = args_len as usize;
            match target {
                BytecodeGotCall::LibFunc { lib_idx, func_idx } => {
                    safepoint!(pc);
                    let Some(target_code) = tbl.pic_call_target_code(lib_idx) else {
                        return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed)));
                    };
                    let tierup_slot = tbl
                        .is_linked()
                        .then(|| tbl.linked_got(lib_idx))
                        .flatten()
                        .map(|g| g.ref_func_base.wrapping_add(func_idx));
                    if let Some(slot) = tierup_slot {
                        if let Some(ref tu) = state.tierup {
                            if tu.should_tierup(slot) {
                                let callee_rt = target_code
                                    .func_reg_types
                                    .get(func_idx as usize)
                                    .map(Vec::as_slice)
                                    .unwrap_or(&[]);
                                let args = pack_tierup_args(
                                    callee_rt,
                                    &state.regs,
                                    base,
                                    &f.arg_regs,
                                    a_start,
                                    a_len,
                                );
                                state.pending = Some(PendingResult {
                                    base_reg: base,
                                    dst_reg: dst,
                                    count: nresults,
                                    op_pc: pc,
                                });
                                return Some(Step::TierUp {
                                    module: tu.module,
                                    func: slot,
                                    args,
                                });
                            }
                        }
                    }
                    if state.frames.len() >= max_call_depth {
                        return Some(Step::Finished(ContextExit::Trapped(Trap::StackOverflow)));
                    }
                    let callee_num_regs = target_code.funcs[func_idx as usize].num_regs;
                    let new_base = base + f.num_regs as usize;
                    state.ensure_regs(new_base + callee_num_regs as usize);
                    for i in 0..a_len {
                        let src_reg = f.arg_regs[a_start + i] as usize;
                        state.regs[new_base + i] = state.regs[base + src_reg];
                    }
                    let frame_code = if !tbl.is_linked() && lib_idx == 0 {
                        None
                    } else {
                        Some(target_code)
                    };
                    let frame_idx = state.frames.len();
                    state.frames.push(Frame {
                        unit_id: lib_idx,
                        func: func_idx,
                        pc: 0,
                        num_regs: callee_num_regs,
                        base_reg: new_base,
                        ret_dst: base + dst as usize,
                        invoke_flags: 0,
                    });
                    state.push_frame_unit(frame_idx, frame_code);
                    if let Some(slot) = tierup_slot {
                        if let Some(ref mut tu) = state.tierup {
                            if tu.samples_interp(slot) {
                                tu.enter_interp(state.frames.len(), slot);
                            }
                        }
                    }
                }
                BytecodeGotCall::Import { domain_import_slot } => {
                    let n = a_len.min(MAX_CAP_ARGS);
                    for i in 0..n {
                        let src_reg = f.arg_regs[a_start + i] as usize;
                        state.cap_args[i] = state.regs[base + src_reg].i64();
                    }
                    state.pending = Some(PendingResult {
                        base_reg: base,
                        dst_reg: dst,
                        count: nresults,
                        op_pc: pc,
                    });
                    return Some(Step::CallCap {
                        handle: 0,
                        type_id: temen_ir::CAP_IMPORT_TYPE_ID,
                        op: domain_import_slot,
                        nargs: n as u8,
                        nresults,
                    });
                }
            }
        }
        BcOp::PicThreadSpawn {
            dst,
            func,
            arg0,
            arg1,
        } => {
            let Some(ref_base) = fn_table.and_then(|t| t.pic_ref_func_base(cur_unit_id)) else {
                return Some(Step::Finished(ContextExit::Trapped(Trap::Malformed)));
            };
            let slot = ref_base.wrapping_add(func);
            let a0 = r!(arg0).i64();
            let a1 = r!(arg1).i64();
            state.pending = Some(PendingResult {
                base_reg: base,
                dst_reg: dst,
                count: 1,
                op_pc: pc,
            });
            return Some(Step::ThreadSpawn {
                unit_id: PIC_SLOT_UNIT_ID,
                func_idx: slot,
                arg0: a0,
                arg1: a1,
            });
        }
    }
    None
}

#[cold]
#[inline(never)]
fn remap_pic_cap_op(got: &BytecodeGot, type_id: u32, cap_op: u32) -> u32 {
    if type_id == temen_ir::CAP_IMPORT_TYPE_ID {
        let imp = (cap_op & 0xffff) as usize;
        let op = cap_op >> 16;
        let slot = got.import_slots.get(imp).copied().unwrap_or(imp as u32);
        slot | (op << 16)
    } else if type_id == temen_ir::CAP_IMPORT_ATTACH_TYPE_ID {
        let imp = cap_op as usize;
        got.import_slots.get(imp).copied().unwrap_or(cap_op)
    } else if type_id == temen_ir::CAP_DYN_TYPE_ID {
        let ty = cap_op & 0xffff;
        let op = cap_op >> 16;
        ty.wrapping_add(got.type_base) | (op << 16)
    } else if type_id == temen_ir::CAP_SELF_TYPE_ID && matches!(cap_op & 0xff, 6 | 7) {
        let sub = cap_op & 0xff;
        let ty = cap_op >> 8;
        sub | (ty.wrapping_add(got.type_base) << 8)
    } else {
        cap_op
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::compile_module;
    use temen_ir::{Func, FuncType, Inst, Memory, Module, Terminator, TypeEntry, ValSpan, ValType};
    use temen_kernel::sync::AtomicU64;

    fn run_simple(m: &Module, args: &[i64], fuel_limit: Option<u64>) -> (Step, u64) {
        let code = compile_module(m).expect("compile");
        let region = m
            .memory
            .as_ref()
            .map(|mem| Region::new(1u64 << mem.size_log2, 4096));
        let window = m.memory.as_ref().map(|mem| Window::new(mem.size_log2));
        let mut ro = Vec::new();
        if let Some(ref reg) = region {
            for d in &code.initial_data {
                reg.write_from(d.offset, &d.bytes);
                if d.readonly {
                    ro.push((d.offset, d.offset + d.bytes.len() as u64));
                }
            }
        }
        let mem = MemView {
            region: region.as_ref(),
            window,
            readonly_ranges: &ro,
            page_prots: None,
            null_guard: 0,
            page_size: 4096,
            backed_pages: None,
            backed_base_page: 0,
            backed_flat: &[],
            demand_limit: 0,
        };
        let mut state = ExecState::new_entry(&code, 0, args).expect("entry");
        let mut fuel = match fuel_limit {
            Some(n) => FuelCell::metered(n),
            None => FuelCell::unlimited(),
        };
        let poll = AtomicU64::new(0);
        let mut tls = 0i64;
        let out = step(
            &code,
            &mut state,
            &mem,
            &mut fuel,
            &poll,
            &mut tls,
            StepConfig {
                quantum: u32::MAX,
                max_call_depth: 1024,
            },
        );
        (out, fuel.remaining)
    }

    #[test]
    fn loop_sum_and_exact_fuel_metering() {
        // sum(n): loop i=0, acc=0; while i < n { acc += i; i += 1 } return acc
        let mut f = Func::new(vec![ValType::I64], vec![ValType::I64]);
        let a0 = f.push_vals(&[1, 1]);
        f.push_block(
            0,
            &[ValType::I64],
            &[Inst::ConstI64(0)],
            Terminator::Br {
                target: 1,
                args: a0,
            },
        );
        f.push_block(
            0,
            &[ValType::I64, ValType::I64],
            &[Inst::IntCmp {
                ty: IntTy::I64,
                op: temen_ir::CmpOp::LtS,
                a: 2,
                b: 0,
            }],
            Terminator::BrIf {
                cond: 4,
                then_blk: 2,
                then_args: ValSpan::EMPTY,
                else_blk: 3,
                else_args: ValSpan::EMPTY,
            },
        );
        let a2 = f.push_vals(&[6, 5]);
        f.push_block(
            1,
            &[],
            &[
                Inst::IntBin {
                    ty: IntTy::I64,
                    op: temen_ir::BinOp::Add,
                    a: 3,
                    b: 2,
                },
                Inst::IntBinImm {
                    ty: IntTy::I64,
                    op: temen_ir::BinOp::Add,
                    a: 2,
                    imm: 1,
                },
            ],
            Terminator::Br {
                target: 1,
                args: a2,
            },
        );
        let r3 = f.push_vals(&[3]);
        f.push_block(1, &[], &[], Terminator::Return(r3));
        let m = Module {
            funcs: vec![f],
            ..Module::default()
        };
        // Entry = 1 fuel, 10 back-edges = 10 fuel => total 11 fuel.
        let (out, rem) = run_simple(&m, &[10], Some(20));
        assert_eq!(out, Step::Finished(ContextExit::Returned(vec![45])));
        assert_eq!(rem, 9);

        // With only 5 fuel, yields FuelRefill before finishing.
        let (out2, rem2) = run_simple(&m, &[10], Some(5));
        assert_eq!(out2, Step::Yield(YieldReason::FuelRefill));
        assert_eq!(rem2, 0);
    }

    #[test]
    fn tail_recursion_runs_deep_in_constant_frames() {
        // f(n, acc) = if n == 0 { acc } else { return_call f(n - 1, acc + n) }
        let mut f = Func::new(vec![ValType::I64, ValType::I64], vec![ValType::I64]);
        f.push_block(
            0,
            &[ValType::I64, ValType::I64],
            &[Inst::IntCmpImm {
                ty: IntTy::I64,
                op: temen_ir::CmpOp::Eq,
                a: 0,
                imm: 0,
            }],
            Terminator::BrIf {
                cond: 2,
                then_blk: 1,
                then_args: ValSpan::EMPTY,
                else_blk: 2,
                else_args: ValSpan::EMPTY,
            },
        );
        let r1 = f.push_vals(&[1]);
        f.push_block(0, &[], &[], Terminator::Return(r1));
        let rc = f.push_vals(&[3, 4]);
        f.push_block(
            0,
            &[],
            &[
                Inst::IntBinImm {
                    ty: IntTy::I64,
                    op: temen_ir::BinOp::Sub,
                    a: 0,
                    imm: 1,
                },
                Inst::IntBin {
                    ty: IntTy::I64,
                    op: temen_ir::BinOp::Add,
                    a: 1,
                    b: 0,
                },
            ],
            Terminator::ReturnCall { func: 0, args: rc },
        );
        let m = Module {
            funcs: vec![f],
            ..Module::default()
        };
        // Depth 2000 exceeds max_call_depth (1024), proving O(1) tail-call frame reuse!
        let (out, _) = run_simple(&m, &[2000, 0], None);
        assert_eq!(
            out,
            Step::Finished(ContextExit::Returned(vec![2000 * 2001 / 2]))
        );
    }

    #[test]
    fn indirect_call_checks_structural_type_id() {
        let mut f0 = Func::new(vec![ValType::I32, ValType::I64], vec![ValType::I64]);
        let ci = f0.call_indirect(0, 0, &[1]);
        let r0 = f0.push_vals(&[2]);
        f0.push_block(
            0,
            &[ValType::I32, ValType::I64],
            &[ci],
            Terminator::Return(r0),
        );
        let mut f1 = Func::new(vec![ValType::I64], vec![ValType::I64]);
        let r1 = f1.push_vals(&[1]);
        f1.push_block(
            0,
            &[ValType::I64],
            &[Inst::IntBinImm {
                ty: IntTy::I64,
                op: temen_ir::BinOp::Add,
                a: 0,
                imm: 7,
            }],
            Terminator::Return(r1),
        );
        let m = Module {
            types: vec![
                TypeEntry::Func(FuncType {
                    params: vec![ValType::I64],
                    results: vec![ValType::I64],
                }),
                TypeEntry::Func(FuncType {
                    params: vec![ValType::I32],
                    results: vec![ValType::I32],
                }),
            ],
            funcs: vec![f0, f1],
            ..Module::default()
        };
        // Slot 1 matches `(i64) -> (i64)`.
        assert_eq!(
            run_simple(&m, &[1, 35], None).0,
            Step::Finished(ContextExit::Returned(vec![42]))
        );
        // Slot 0 has signature `(i32, i64) -> (i64)` -> traps IndirectCallType.
        assert_eq!(
            run_simple(&m, &[0, 35], None).0,
            Step::Finished(ContextExit::Trapped(Trap::IndirectCallType))
        );
    }

    #[test]
    fn setjmp_and_longjmp_unwind_callee_within_context() {
        // f0(): if setjmp(buf=0) == 0 { call f1(0, 99); return -1 } else { return r }
        // f1(buf, v): longjmp(buf, v)
        let mut f0 = Func::new(vec![], vec![ValType::I32]);
        f0.push_block(
            0,
            &[],
            &[
                Inst::ConstI64(0),
                Inst::SetJmp { buf: 0 }, // v1 = 0 first time, 99 on longjmp
                Inst::IntCmpImm {
                    ty: IntTy::I32,
                    op: temen_ir::CmpOp::Eq,
                    a: 1,
                    imm: 0,
                }, // v2
            ],
            Terminator::BrIf {
                cond: 2,
                then_blk: 1,
                then_args: ValSpan::EMPTY,
                else_blk: 2,
                else_args: ValSpan::EMPTY,
            },
        );
        let call1 = f0.call(1, &[0, 3]);
        let r4 = f0.push_vals(&[4]);
        f0.push_block(
            0,
            &[],
            &[Inst::ConstI32(99), call1, Inst::ConstI32(-1)],
            Terminator::Return(r4),
        );
        let r1 = f0.push_vals(&[1]);
        f0.push_block(0, &[], &[], Terminator::Return(r1));
        let mut f1 = Func::new(vec![ValType::I64, ValType::I32], vec![]);
        f1.push_block(
            0,
            &[ValType::I64, ValType::I32],
            &[],
            Terminator::LongJmp { buf: 0, val: 1 },
        );
        let m = Module {
            memory: Some(Memory { size_log2: 16 }),
            funcs: vec![f0, f1],
            ..Module::default()
        };
        assert_eq!(
            run_simple(&m, &[], None).0,
            Step::Finished(ContextExit::Returned(vec![99]))
        );
    }

    #[test]
    fn negative_i32_return_sign_extends_to_i64() {
        let mut f = Func::new(vec![], vec![ValType::I32]);
        let r0 = f.push_vals(&[0]);
        f.push_block(0, &[], &[Inst::ConstI32(-7)], Terminator::Return(r0));
        let m = Module {
            funcs: vec![f],
            ..Module::default()
        };
        assert_eq!(
            run_simple(&m, &[], None).0,
            Step::Finished(ContextExit::Returned(vec![-7]))
        );
    }

    #[test]
    fn capture_and_restore_frames_mid_recursion_and_setjmp() {
        // Recursive factorial + setjmp/longjmp across a capture/restore boundary.
        // f0(n): if setjmp(0) == 0 { call f1(n) } else { return r }
        // f1(n): if n <= 1 { longjmp(0, 77) } else { call f1(n - 1); return 0 }
        let mut f0 = Func::new(vec![ValType::I64], vec![ValType::I32]);
        f0.push_block(
            0,
            &[ValType::I64],
            &[
                Inst::ConstI64(0),
                Inst::SetJmp { buf: 1 },
                Inst::IntCmpImm {
                    ty: IntTy::I32,
                    op: temen_ir::CmpOp::Eq,
                    a: 2,
                    imm: 0,
                },
            ],
            Terminator::BrIf {
                cond: 3,
                then_blk: 1,
                then_args: ValSpan::EMPTY,
                else_blk: 2,
                else_args: ValSpan::EMPTY,
            },
        );
        let call1 = f0.call(1, &[0]);
        let r5 = f0.push_vals(&[5]);
        f0.push_block(0, &[], &[call1, Inst::ConstI32(-1)], Terminator::Return(r5));
        let r2 = f0.push_vals(&[2]);
        f0.push_block(0, &[], &[], Terminator::Return(r2));

        let mut f1 = Func::new(vec![ValType::I64], vec![ValType::I64]);
        f1.push_block(
            0,
            &[ValType::I64],
            &[Inst::IntCmpImm {
                ty: IntTy::I64,
                op: temen_ir::CmpOp::LeS,
                a: 0,
                imm: 1,
            }],
            Terminator::BrIf {
                cond: 1,
                then_blk: 1,
                then_args: ValSpan::EMPTY,
                else_blk: 2,
                else_args: ValSpan::EMPTY,
            },
        );
        f1.push_block(
            0,
            &[],
            &[Inst::ConstI64(0), Inst::ConstI32(77)],
            Terminator::LongJmp { buf: 2, val: 3 },
        );
        let call_rec = f1.call(1, &[4]);
        let r5 = f1.push_vals(&[5]);
        f1.push_block(
            0,
            &[],
            &[
                Inst::IntBinImm {
                    ty: IntTy::I64,
                    op: temen_ir::BinOp::Sub,
                    a: 0,
                    imm: 1,
                },
                call_rec,
            ],
            Terminator::Return(r5),
        );

        let m = Module {
            memory: Some(Memory { size_log2: 16 }),
            funcs: vec![f0, f1],
            ..Module::default()
        };

        let code = crate::compile::compile_module(&m).expect("compile");
        let region = Region::new(1 << 16, 4096);
        let win = Window::new(16);
        let mem = MemView {
            region: Some(&region),
            window: Some(win),
            readonly_ranges: &[],
            page_prots: None,
            null_guard: 0,
            page_size: 4096,
            backed_pages: None,
            backed_base_page: 0,
            backed_flat: &[],
            demand_limit: 0,
        };
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::metered(1_000);
        let mut st = ExecState::new_entry(&code, 0, &[5]).expect("entry");
        // Run just 4 safepoints so we are deep inside recursive `f1` with a live `setjmp`.
        let step_mid = step(
            &code,
            &mut st,
            &mem,
            &mut fuel,
            &poll,
            &mut 0,
            StepConfig {
                quantum: 4,
                ..StepConfig::default()
            },
        );
        assert_eq!(step_mid, Step::Yield(YieldReason::Quantum));
        assert!(st.frame_depth() >= 3);

        let snap = st
            .capture_frames(&code, ContextFramesKind::Root)
            .expect("capture_frames");
        assert_eq!(snap.frames.len(), st.frame_depth());
        assert_eq!(snap.setjmps.len(), 1);

        // Restore into a fresh ExecState and run to completion.
        let mut restored = ExecState::restore_frames(&code, None, &snap, DEFAULT_MAX_CALL_DEPTH)
            .expect("restore_frames");
        let step_end = step(
            &code,
            &mut restored,
            &mem,
            &mut fuel,
            &poll,
            &mut 0,
            StepConfig::default(),
        );
        assert_eq!(step_end, Step::Finished(ContextExit::Returned(vec![77])));

        // ---- Tamper rejections (`#3034`) ----
        // 1. Wrong register ValType (I64 supplied for an I32 register).
        let mut bad_ty = snap.clone();
        bad_ty.frames[0].values = vec![(0, FrameVal::I32(1))]; // reg 0 is I64 param
        assert!(ExecState::restore_frames(&code, None, &bad_ty, DEFAULT_MAX_CALL_DEPTH).is_err());

        // 2. Out-of-range register index.
        let mut bad_reg = snap.clone();
        bad_reg.frames[0].values = vec![(999, FrameVal::I64(1))];
        assert!(ExecState::restore_frames(&code, None, &bad_reg, DEFAULT_MAX_CALL_DEPTH).is_err());

        // 3. Forged caller PC pointing at a non-call op.
        let mut bad_caller = snap.clone();
        bad_caller.frames[0].block = 0;
        bad_caller.frames[0].inst = 0; // ConstI64, not Call
        assert!(
            ExecState::restore_frames(&code, None, &bad_caller, DEFAULT_MAX_CALL_DEPTH).is_err()
        );

        // 4. Forged SetJmp PC pointing at a non-SetJmp op.
        let mut bad_sj = snap.clone();
        bad_sj.setjmps[0].inst = 0; // ConstI64, not SetJmp
        assert!(ExecState::restore_frames(&code, None, &bad_sj, DEFAULT_MAX_CALL_DEPTH).is_err());

        // 5. Forged pending_resume on a non-fiber context.
        let mut bad_pending = snap;
        bad_pending.pending_resume = true;
        assert!(
            ExecState::restore_frames(&code, None, &bad_pending, DEFAULT_MAX_CALL_DEPTH).is_err()
        );
    }

    #[test]
    fn capture_and_restore_frames_fiber_suspend_and_simd_floats() {
        // Fiber f0(a0: i64, a1: i64) -> i64: computes f32/f64/v128 values, suspends, then uses them.
        let mut f = Func::new(vec![ValType::I64, ValType::I64], vec![ValType::I64]);
        let r8 = f.push_vals(&[8]);
        f.push_block(
            0,
            &[ValType::I64, ValType::I64],
            &[
                Inst::ConstF32(1.5f32.to_bits()),
                Inst::ConstF64(2.5f64.to_bits()),
                Inst::ConstV128([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]),
                Inst::Suspend { value: 0 }, // v5 = resume arg
                Inst::ExtractLane {
                    shape: temen_ir::VShape::I32x4,
                    lane: 0,
                    signed: false,
                    a: 4,
                }, // v6 = 0x0403_0201
                Inst::Convert {
                    op: temen_ir::ConvOp::ExtendI32U,
                    a: 6,
                }, // v7
                Inst::IntBin {
                    ty: IntTy::I64,
                    op: temen_ir::BinOp::Add,
                    a: 5,
                    b: 7,
                }, // v8
            ],
            Terminator::Return(r8),
        );
        let m = Module {
            funcs: vec![f],
            ..Module::default()
        };
        let code = crate::compile::compile_module(&m).expect("compile");
        let poll = AtomicU64::new(0);
        let mut fuel = FuelCell::metered(1_000);
        let mut st = ExecState::new_fiber_entry(&code, 0, 123).expect("fiber");
        st.set_entry_arg1(999);
        let s1 = step(
            &code,
            &mut st,
            &MemView::NONE,
            &mut fuel,
            &poll,
            &mut 0,
            StepConfig::default(),
        );
        assert_eq!(s1, Step::FiberSuspend { val: 123 });

        let snap = st
            .capture_frames(&code, ContextFramesKind::Fiber(0))
            .expect("capture fiber");
        assert!(snap.pending_resume);
        assert!(snap.is_fiber);

        // Restore suspended fiber, deliver resume arg = 100, and run to FiberReturn.
        let mut restored = ExecState::restore_frames(&code, None, &snap, DEFAULT_MAX_CALL_DEPTH)
            .expect("restore fiber");
        restored.deliver_results(&[100]);
        let s2 = step(
            &code,
            &mut restored,
            &MemView::NONE,
            &mut fuel,
            &poll,
            &mut 0,
            StepConfig::default(),
        );
        assert_eq!(
            s2,
            Step::FiberReturn {
                val: 100 + 0x0403_0201
            }
        );

        // Tampered pending_resume pointing at non-Suspend op must fail closed.
        let mut bad = snap;
        bad.frames[0].inst = 0; // ConstF32, not Suspend
        assert!(ExecState::restore_frames(&code, None, &bad, DEFAULT_MAX_CALL_DEPTH).is_err());
    }
}
