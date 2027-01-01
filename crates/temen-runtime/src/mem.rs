//! Safe [`GuestMem`] implementation for `Engine::Bytecode` (`#3200` / `#3191`).
//!
//! Wraps [`temen_mem::Region`] (lazy `mmap` on unix, lock-free `Sparse`/`Paged` on wasm/windows)
//! with dynamic `mapped` length tracking, per-page [`PageProt`] permissions, and §13
//! `SharedRegion` page aliases ([`BackedPage`]) so `Engine::Bytecode` and `Engine::Cranelift`
//! expose the exact same [`GuestMem`] contract to capabilities and embedders
//! (`#![forbid(unsafe_code)]`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use temen_bytecode::compile::InitialData;
use temen_bytecode::{BackedPage, MemView};
use temen_ir::errno;
use temen_kernel::{
    va_reservation_insert, va_reservation_overlaps, va_reservation_remove, BackedRun, GuestMem,
    MemSpaceId, PageProt, PageRun, ProtTable, SharedBacking, Trap, VaReservation,
    MAX_VA_RESERVATIONS,
};
use temen_mask::Window;
use temen_mem::{host_page_size, host_region_granularity, Region};

/// SoftMMU `u32` PTE permission bit for read access (`PROT_RO` = `phys_base | 1`).
pub const SOFTMMU_PTE_READ: u32 = 1;
/// SoftMMU `u32` PTE permission bits for read+write access (`PROT_RW` = `phys_base | 3`).
pub const SOFTMMU_PTE_RW: u32 = 3;
/// SoftMMU `u32` PTE dirty bit (`#3547`, bit 2 = `4`), set by `temen-wasm-jit` on guest stores.
pub const SOFTMMU_PTE_DIRTY: u32 = 4;

/// Maximum span (in pages) stored in flat page-indexed form (`#2969`, 65,536 pages = 256 MiB at
/// 4 KiB pages). Spans wider than this automatically spill to `BTreeMap`.
const MAX_BACKED_FLAT_SPAN: u64 = 65_536;

/// Single-source-of-truth storage for §13 `SharedRegion` page aliases (`#2969`, Invariant 13).
///
/// Stores **exactly one** [`BackedPage`] (and thus one `Arc<dyn SharedBacking>` and one write-lease)
/// per mapped page so R4 snapshot closure `Arc::strong_count` accounting stays exact, while keeping
/// common-case aliased windows in a contiguous `&[Option<BackedPage>]` slice for O(1) dispatch.
type BackedViewParts<'a> = (
    Option<&'a BTreeMap<u64, BackedPage>>,
    u64,
    &'a [Option<BackedPage>],
);

#[derive(Clone)]
enum BackedPageTable {
    Flat {
        base: u64,
        pages: Vec<Option<BackedPage>>,
        count: usize,
    },
    Sparse(BTreeMap<u64, BackedPage>),
}

impl BackedPageTable {
    fn new() -> Self {
        Self::Flat {
            base: 0,
            pages: Vec::new(),
            count: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Flat { count, .. } => *count == 0,
            Self::Sparse(m) => m.is_empty(),
        }
    }

    #[inline]
    fn get(&self, pg: &u64) -> Option<&BackedPage> {
        match self {
            Self::Flat { base, pages, .. } => {
                let rel = pg.checked_sub(*base)? as usize;
                pages.get(rel)?.as_ref()
            }
            Self::Sparse(m) => m.get(pg),
        }
    }

    #[inline]
    fn get_mut(&mut self, pg: &u64) -> Option<&mut BackedPage> {
        match self {
            Self::Flat { base, pages, .. } => {
                let rel = pg.checked_sub(*base)? as usize;
                pages.get_mut(rel)?.as_mut()
            }
            Self::Sparse(m) => m.get_mut(pg),
        }
    }

    #[inline]
    fn contains_key(&self, pg: &u64) -> bool {
        self.get(pg).is_some()
    }

    fn insert(&mut self, pg: u64, bp: BackedPage) -> Option<BackedPage> {
        match self {
            Self::Flat { base, pages, count } => {
                if *count == 0 {
                    *base = pg;
                    pages.clear();
                    pages.push(Some(bp));
                    *count = 1;
                    return None;
                }
                let end = *base + pages.len() as u64;
                if pg >= *base && pg < end {
                    let slot = &mut pages[(pg - *base) as usize];
                    let prev = slot.replace(bp);
                    if prev.is_none() {
                        *count += 1;
                    }
                    return prev;
                }
                let new_base = (*base).min(pg);
                let new_end = end.max(pg + 1);
                let new_span = new_end.saturating_sub(new_base);
                if new_span <= MAX_BACKED_FLAT_SPAN {
                    if pg < *base {
                        let prepend = (*base - pg) as usize;
                        let mut grown = Vec::with_capacity(prepend + pages.len());
                        grown.resize_with(prepend, || None);
                        grown.append(pages);
                        *pages = grown;
                        *base = pg;
                    } else {
                        pages.resize_with(new_span as usize, || None);
                    }
                    pages[(pg - *base) as usize] = Some(bp);
                    *count += 1;
                    return None;
                }
                // Spill to Sparse without cloning Arcs.
                let old_base = *base;
                let mut map = BTreeMap::new();
                for (i, slot) in pages.drain(..).enumerate() {
                    if let Some(p) = slot {
                        map.insert(old_base + i as u64, p);
                    }
                }
                let prev = map.insert(pg, bp);
                *self = Self::Sparse(map);
                prev
            }
            Self::Sparse(m) => m.insert(pg, bp),
        }
    }

    fn remove(&mut self, pg: &u64) -> Option<BackedPage> {
        match self {
            Self::Flat { base, pages, count } => {
                let rel = pg.checked_sub(*base)? as usize;
                let prev = pages.get_mut(rel)?.take();
                if prev.is_some() {
                    *count -= 1;
                    if *count == 0 {
                        pages.clear();
                        *base = 0;
                    }
                }
                prev
            }
            Self::Sparse(m) => {
                let prev = m.remove(pg);
                if m.is_empty() {
                    *self = Self::new();
                }
                prev
            }
        }
    }

    fn clear(&mut self) {
        *self = Self::new();
    }

    fn first_in_range(&self, pg_lo: u64, pg_hi: u64) -> Option<u64> {
        if pg_lo >= pg_hi || self.is_empty() {
            return None;
        }
        match self {
            Self::Flat { base, pages, .. } => {
                let start = pg_lo.max(*base);
                let end = pg_hi.min(*base + pages.len() as u64);
                if start >= end {
                    return None;
                }
                let rel_start = (start - *base) as usize;
                let rel_end = (end - *base) as usize;
                for (i, slot) in pages[rel_start..rel_end].iter().enumerate() {
                    if slot.is_some() {
                        return Some(start + i as u64);
                    }
                }
                None
            }
            Self::Sparse(m) => m.range(pg_lo..pg_hi).next().map(|(&pg, _)| pg),
        }
    }

    fn last_key(&self) -> Option<u64> {
        match self {
            Self::Flat { base, pages, count } => {
                if *count == 0 {
                    return None;
                }
                pages
                    .iter()
                    .rposition(Option::is_some)
                    .map(|i| *base + i as u64)
            }
            Self::Sparse(m) => m.keys().next_back().copied(),
        }
    }

    fn any_value(&self, mut f: impl FnMut(&BackedPage) -> bool) -> bool {
        match self {
            Self::Flat { pages, .. } => pages.iter().flatten().any(&mut f),
            Self::Sparse(m) => m.values().any(f),
        }
    }

    fn for_each(&self, mut f: impl FnMut(u64, &BackedPage)) {
        match self {
            Self::Flat { base, pages, .. } => {
                for (i, slot) in pages.iter().enumerate() {
                    if let Some(bp) = slot {
                        f(*base + i as u64, bp);
                    }
                }
            }
            Self::Sparse(m) => {
                for (&pg, bp) in m {
                    f(pg, bp);
                }
            }
        }
    }

    fn to_btree_map(&self) -> BTreeMap<u64, BackedPage> {
        let mut out = BTreeMap::new();
        self.for_each(|pg, bp| {
            out.insert(pg, bp.clone());
        });
        out
    }

    fn from_btree_map(map: BTreeMap<u64, BackedPage>) -> Self {
        let Some((&min_pg, _)) = map.first_key_value() else {
            return Self::new();
        };
        let (&max_pg, _) = map.last_key_value().expect("non-empty map");
        let span = max_pg.saturating_sub(min_pg).saturating_add(1);
        if span > MAX_BACKED_FLAT_SPAN {
            return Self::Sparse(map);
        }
        let count = map.len();
        let mut pages = vec![None; span as usize];
        for (pg, bp) in map {
            pages[(pg - min_pg) as usize] = Some(bp);
        }
        Self::Flat {
            base: min_pg,
            pages,
            count,
        }
    }

    #[inline]
    fn as_mem_view_parts(&self) -> BackedViewParts<'_> {
        match self {
            Self::Flat { base, pages, count } => {
                if *count == 0 {
                    (None, 0, &[])
                } else {
                    (None, *base, pages.as_slice())
                }
            }
            Self::Sparse(m) => ((!m.is_empty()).then_some(m), 0, &[]),
        }
    }
}

struct MemState {
    prots: ProtTable,
    backed: BackedPageTable,
    /// Sorted, disjoint uncommitted `PROT_NONE` VA reservations (`#3443`).
    reservations: Vec<VaReservation>,
    /// True when every page in `[null_guard, mapped)` is `PageProt::Rw` (so `MemView` can omit
    /// per-access `page_prots` checks when not demand-paged).
    all_rw_above_guard: bool,
}

impl MemState {
    fn compute_all_rw(prots: &ProtTable, null_guard: u64, mapped: u64, page_size: u64) -> bool {
        let first_pg = null_guard / page_size;
        let total_pgs = mapped.div_ceil(page_size);
        prots.all_rw_in(first_pg, total_pgs)
    }

    fn recompute_all_rw(&mut self, null_guard: u64, mapped: u64, page_size: u64) {
        self.all_rw_above_guard = Self::compute_all_rw(&self.prots, null_guard, mapped, page_size);
    }
}

/// Safe linear-memory window backing `Engine::Bytecode` and implementing [`GuestMem`].
pub struct BytecodeMem {
    region: Arc<Region>,
    page_size: u64,
    reserved_log2: u8,
    reserved: u64,
    /// Declared initial mapped byte extent (`1 << initial_log2`).
    initial_mapped: u64,
    mapped: AtomicU64,
    /// Monotonic version counter bumped on any page-map mutation (`map`/`unmap`/`protect`/
    /// `map_region`/`supply_page`/`restore_from`), so browser wasm-JIT caches its PTE table.
    map_version: AtomicU64,
    /// Monotonic cursor bumped whenever dirty pages are drained or cleared (`#3317`).
    dirty_epoch: AtomicU64,
    state: RwLock<MemState>,
    null_guard: u64,
    /// §2.2 demand-paged declared window byte limit (`0` when not demand-paged).
    demand_limit: AtomicU64,
    /// Base offset in linear memory for `Region::Foreign` (or flat identity PTE fallback).
    pte_base: AtomicU32,
    /// Lazily allocated shared 1-level SoftMMU `u32` PTE table (`0 = PROT_NONE`,
    /// `phys_base | 1 = PROT_RO`, `phys_base | 3 = PROT_RW`) updated in place under `state`'s
    /// write lock so all threads in the domain observe `vm_unmap`/`vm_protect`/`vm_map`
    /// immediately without bouncing (`#2592`, `#3446`).
    live_pte: OnceLock<Box<[AtomicU32]>>,
}

fn validate_page_range(
    off: u64,
    len: u64,
    reserved: u64,
    null_guard: u64,
    page: u64,
) -> Result<(u64, u64, u64), i64> {
    if len == 0 || !off.is_multiple_of(page) || off < null_guard {
        return Err(errno::EINVAL);
    }
    let end = off.checked_add(len).ok_or(errno::EINVAL)?;
    let rounded_end = end
        .checked_add(page - 1)
        .map(|x| x & !(page - 1))
        .ok_or(errno::EINVAL)?;
    if rounded_end > reserved {
        return Err(errno::EINVAL);
    }
    let first = off / page;
    let last = (rounded_end / page) - 1;
    Ok((first, last, rounded_end))
}

impl BytecodeMem {
    /// Allocate a growable safe linear-memory window backed for `1 << initial_log2` bytes inside
    /// a virtual reservation of `1 << reserved_log2.max(initial_log2)` bytes, seeding
    /// `initial_data`, read-only segments, and the Invariant 13 `POWERBOX_NULL_GUARD`.
    pub fn new(
        initial_log2: u8,
        reserved_log2: u8,
        initial_data: &[InitialData],
    ) -> Result<Arc<BytecodeMem>, Trap> {
        let page = host_page_size();
        let res_log2 = reserved_log2.max(initial_log2);
        let reserved_bytes = 1u64
            .checked_shl(u32::from(res_log2))
            .ok_or(Trap::MemoryFault)?;
        let region = if initial_log2 > 26 {
            Region::sparse_paged(reserved_bytes, page)
                .unwrap_or_else(|| Region::new(reserved_bytes, page))
        } else {
            Region::new(reserved_bytes, page)
        };
        Self::new_over_region(Arc::new(region), initial_log2, res_log2, initial_data)
    }

    /// Wrap an embedder-supplied [`temen_mem::Region`] (e.g. `browser/`'s `Region::Foreign` or
    /// `Region::shared`) as a [`BytecodeMem`] implementing [`GuestMem`], seeding `initial_data`,
    /// read-only segments, and the Invariant 13 `POWERBOX_NULL_GUARD`.
    pub fn new_over_region(
        region: Arc<Region>,
        initial_log2: u8,
        reserved_log2: u8,
        initial_data: &[InitialData],
    ) -> Result<Arc<BytecodeMem>, Trap> {
        Self::new_over_region_with_opts(
            region,
            initial_log2,
            reserved_log2,
            initial_data,
            true,
            None,
        )
    }

    /// Wrap an embedder-supplied [`temen_mem::Region`] with explicit data-seeding and optional
    /// initial page-map restoration (used by `browser/` warm-snapshot sessions and reactors).
    ///
    /// `initial_page_map` entries use `(byte_offset, kind)` matching [`Self::map_info`] (`0 = Ro`,
    /// `1 = Rw`, `2 = Unmapped`).
    pub fn new_over_region_with_opts(
        region: Arc<Region>,
        initial_log2: u8,
        reserved_log2: u8,
        initial_data: &[InitialData],
        seed_data: bool,
        initial_page_map: Option<&[(u64, u8)]>,
    ) -> Result<Arc<BytecodeMem>, Trap> {
        let page = host_page_size();
        let initial_bytes = 1u64
            .checked_shl(u32::from(initial_log2))
            .ok_or(Trap::MemoryFault)?;
        let res_log2 = reserved_log2.max(initial_log2);
        let reserved_bytes = 1u64
            .checked_shl(u32::from(res_log2))
            .ok_or(Trap::MemoryFault)?;
        if region.len() < initial_bytes {
            return Err(Trap::MemoryFault);
        }
        let reserved_bytes = if region.can_grow() {
            reserved_bytes.max(initial_bytes)
        } else {
            reserved_bytes.min(region.len()).max(initial_bytes)
        };

        let npages = initial_bytes.div_ceil(page) as usize;
        let mut prots = ProtTable::from_fill(npages, PageProt::Rw);
        let mut mapped_bytes = initial_bytes;

        if seed_data {
            for d in initial_data {
                let end = d
                    .offset
                    .checked_add(d.bytes.len() as u64)
                    .ok_or(Trap::MemoryFault)?;
                if end > initial_bytes {
                    return Err(Trap::MemoryFault);
                }
                region.write_from(d.offset, &d.bytes);
                if d.readonly && !d.bytes.is_empty() {
                    let aligned_off = d.offset & !(page - 1);
                    let aligned_end = end.div_ceil(page) * page;
                    let first_pg = aligned_off / page;
                    let last_pg = (aligned_end / page).min(npages as u64);
                    prots.set_range(first_pg, last_pg, PageProt::Ro);
                }
            }
        }

        // Invariant 13 (#1094): guard [0, POWERBOX_NULL_GUARD) when the window is at least that
        // large.
        let guard = temen_ir::module_null_guard();
        let null_guard = if guard > 0 && guard <= initial_bytes {
            let guard_pages = (guard / page).min(npages as u64);
            prots.set_range(0, guard_pages, PageProt::None);
            guard
        } else {
            0
        };

        if let Some(entries) = initial_page_map {
            for &(off, kind) in entries {
                if !off.is_multiple_of(page) || off >= reserved_bytes {
                    continue;
                }
                let pg = off / page;
                let prot = match kind {
                    0 => PageProt::Ro,
                    1 => PageProt::Rw,
                    2 => PageProt::None,
                    _ => continue,
                };
                if (pg as usize) >= prots.len() {
                    if prot == PageProt::None {
                        continue;
                    }
                    let needed = off.saturating_add(page);
                    if region.can_grow() && needed > region.len() && !region.grow_to(needed) {
                        return Err(Trap::MemoryFault);
                    }
                    if needed > region.len() {
                        return Err(Trap::MemoryFault);
                    }
                    prots.resize((pg + 1) as usize, PageProt::None);
                    mapped_bytes = mapped_bytes.max(needed);
                }
                prots.set_one(pg, prot);
            }
        }

        let all_rw_above_guard = MemState::compute_all_rw(&prots, null_guard, mapped_bytes, page);
        Ok(Arc::new(BytecodeMem {
            region,
            page_size: page,
            reserved_log2: res_log2,
            reserved: reserved_bytes,
            initial_mapped: initial_bytes,
            mapped: AtomicU64::new(mapped_bytes),
            map_version: AtomicU64::new(0),
            dirty_epoch: AtomicU64::new(0),
            state: RwLock::new(MemState {
                prots,
                backed: BackedPageTable::new(),
                reservations: Vec::new(),
                all_rw_above_guard,
            }),
            null_guard,
            demand_limit: AtomicU64::new(0),
            pte_base: AtomicU32::new(0),
            live_pte: OnceLock::new(),
        }))
    }

    /// Deep-copy anonymous pages and preserve §13 `SharedRegion` aliases for `fork()` (`#3202`).
    /// Zero anonymous pages stay unallocated in the new sparse `Region`.
    pub fn clone_snapshot(&self) -> Arc<BytecodeMem> {
        let page = self.page_size;
        let mapped = self.mapped();
        let new_region = Arc::new(if mapped > (1u64 << 26) {
            Region::sparse_paged(self.reserved, page)
                .unwrap_or_else(|| Region::new(self.reserved, page))
        } else {
            Region::new(self.reserved, page)
        });
        self.clone_snapshot_into(new_region)
    }

    /// Deep-copy anonymous pages and preserve §13 `SharedRegion` aliases into a caller-supplied
    /// backing `Region` (e.g. a browser detached child `WebAssembly.Memory` from
    /// `RunConfig::child_window`, `#2376`).
    pub fn clone_snapshot_into(&self, new_region: Arc<Region>) -> Arc<BytecodeMem> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let page = self.page_size;
        let mapped = self.mapped();
        let mut buf = vec![0u8; page as usize];
        let mut off = 0u64;
        for (idx, &prot) in st.prots.as_slice().iter().enumerate() {
            if off >= mapped {
                break;
            }
            if prot != PageProt::None
                && !st.backed.contains_key(&(idx as u64))
                && !self.region.is_unallocated_at(off)
            {
                let len = (mapped - off).min(page) as usize;
                self.region.read_into(off, &mut buf[..len]);
                if buf[..len].iter().any(|&b| b != 0) {
                    new_region.write_from(off, &buf[..len]);
                }
            }
            off += page;
        }
        Arc::new(BytecodeMem {
            region: new_region,
            page_size: page,
            reserved_log2: self.reserved_log2,
            reserved: self.reserved,
            initial_mapped: self.initial_mapped,
            mapped: AtomicU64::new(mapped),
            map_version: AtomicU64::new(0),
            dirty_epoch: AtomicU64::new(0),
            state: RwLock::new(MemState {
                prots: st.prots.clone(),
                backed: st.backed.clone(),
                reservations: st.reservations.clone(),
                all_rw_above_guard: st.all_rw_above_guard,
            }),
            null_guard: self.null_guard,
            demand_limit: AtomicU64::new(self.demand_limit.load(Ordering::Acquire)),
            pte_base: AtomicU32::new(0),
            live_pte: OnceLock::new(),
        })
    }

    /// Re-alias any mapped §13 `SharedRegion` pages matching `(old_region_id, new_backing)` onto
    /// `new_backing` in place (used by `fork()` to isolate `<slot>.msg` regions on twins, `#2970`).
    pub fn remap_aliased_regions(&self, remaps: &[(u64, Arc<dyn SharedBacking>)]) {
        if remaps.is_empty() {
            return;
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let mut changed = false;
        let remap_page = |bp: &mut BackedPage| {
            let old_id = bp.backing.region_id();
            if let Some((_, new_backing)) = remaps.iter().find(|(id, _)| *id == old_id) {
                if bp.max_writable {
                    new_backing.retain_write_mapping_pages_unchecked(1);
                }
                *bp = BackedPage {
                    backing: Arc::clone(new_backing),
                    region_off: bp.region_off,
                    writable: bp.writable,
                    max_writable: bp.max_writable,
                };
                return true;
            }
            false
        };
        match &mut st.backed {
            BackedPageTable::Flat { pages, .. } => {
                for bp in pages.iter_mut().flatten() {
                    changed |= remap_page(bp);
                }
            }
            BackedPageTable::Sparse(map) => {
                for bp in map.values_mut() {
                    changed |= remap_page(bp);
                }
            }
        }
        if changed {
            self.map_version.fetch_add(1, Ordering::Release);
        }
    }

    /// Debugger inspection read over `[0, reserved)` — reads data-segment / variable bytes even
    /// within the NULL guard prefix without weakening guest memory confinement (Invariant 13).
    /// Uncommitted pages in `[mapped, reserved)` read as zero without faulting or materializing
    /// backing storage, matching `DEBUGGING.md` W2 inspection semantics.
    pub fn read_bytes_debug(&self, offset: u64, out: &mut [u8]) -> Result<(), Trap> {
        if out.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(out.len() as u64)
            .ok_or(Trap::MemoryFault)?;
        if end > self.reserved {
            return Err(Trap::MemoryFault);
        }
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mapped = self.mapped();
        let region_len = self.region.len();
        let backed_limit = mapped.min(region_len);
        let page = self.page_size;
        let mut cur = offset;
        let mut dst_off = 0usize;
        while dst_off < out.len() {
            let pg = cur / page;
            let pg_off = cur % page;
            let chunk = ((page - pg_off) as usize).min(out.len() - dst_off);
            if let Some(bp) = st.backed.get(&pg) {
                if !bp
                    .backing
                    .try_read_into(bp.region_off + pg_off, &mut out[dst_off..dst_off + chunk])
                {
                    out[dst_off..dst_off + chunk].fill(0);
                }
            } else if cur < backed_limit {
                let avail = (backed_limit - cur) as usize;
                let n = chunk.min(avail);
                self.region.read_into(cur, &mut out[dst_off..dst_off + n]);
                if n < chunk {
                    out[dst_off + n..dst_off + chunk].fill(0);
                }
            } else {
                out[dst_off..dst_off + chunk].fill(0);
            }
            cur += chunk as u64;
            dst_off += chunk;
        }
        Ok(())
    }

    #[inline]
    pub fn region(&self) -> &Arc<Region> {
        &self.region
    }

    /// True if this window's backing is directly addressable by SoftMMU emitted wasm (a flat
    /// linear-memory span, a `Region::Foreign`, or a `wasm32` `FramePool`-backed `Region::Sparse`).
    #[inline]
    pub fn one_span(&self) -> bool {
        self.region.raw_base().is_some()
            || self.region.foreign_id().is_some()
            || (cfg!(target_pointer_width = "32") && self.region.is_frame_pooled())
    }

    /// Foreign memory id if backed by a browser `Region::Foreign` (`None` otherwise).
    #[inline]
    pub fn foreign_id(&self) -> Option<u32> {
        self.region.foreign_id()
    }

    /// True if any page of this window is currently aliased to a §13 `SharedRegion`.
    pub fn has_aliased(&self) -> bool {
        !self
            .state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .backed
            .is_empty()
    }

    /// True if any aliased §13 `SharedRegion` page cannot be directly mapped into this window's
    /// 32-bit SoftMMU PTE table (e.g., cross-memory `Region::Foreign` or 64-bit native hosts).
    /// On `wasm32` in-process domains, `SharedRegion` pages live in the same `SharedArrayBuffer`
    /// and map directly into PTEs with zero copies (`false`).
    pub fn has_untranslatable_alias(&self) -> bool {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        if st.backed.is_empty() {
            return false;
        }
        if self.region.is_foreign() {
            return true;
        }
        let mask = (self.page_size as u32).saturating_sub(1);
        st.backed.any_value(|bp| {
            bp.backing
                .ensure_page_phys_u32(bp.region_off)
                .is_none_or(|p| (p & mask) != 0)
        })
    }

    /// Configure the linear-memory base offset used when translating flat / `Region::Foreign`
    /// pages into SoftMMU `u32` PTEs (e.g. `WindowHeader::base` for a detached child).
    pub fn set_pte_base(&self, base: u32) {
        let prev = self.pte_base.swap(base, Ordering::AcqRel);
        if prev != base {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            self.sync_live_pagestate_all(&st);
            self.map_version.fetch_add(1, Ordering::Release);
        }
    }

    /// Admitted byte set as a single `[0, H)` scalar bound for non-page-checked wasm-JIT tier-up,
    /// or `None` when any page outside `[0, null_guard)` is `Ro`, `Unmapped` below a higher `Rw`,
    /// or aliased to a `SharedRegion`.
    pub fn scalar_extent(&self) -> Option<u64> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        if !st.backed.is_empty() {
            return None;
        }
        let page = self.page_size;
        let guard_pages = self.null_guard.div_ceil(page) as usize;
        let init_pages = self.initial_mapped.div_ceil(page) as usize;
        let mut high = self.initial_mapped;
        for (pg, &prot) in st.prots.as_slice().iter().enumerate() {
            if pg < guard_pages {
                if prot != PageProt::None {
                    return None;
                }
                continue;
            }
            let start = (pg as u64).saturating_mul(page);
            if pg < init_pages {
                if prot != PageProt::Rw {
                    return None;
                }
            } else {
                match prot {
                    PageProt::None => {}
                    PageProt::Rw if start == high => high = high.saturating_add(page),
                    _ => return None,
                }
            }
        }
        let ext = high.min(self.reserved);
        (ext <= self.region.len()).then_some(ext)
    }

    /// Monotonic page-map mutation counter for browser wasm-JIT PTE table caching.
    #[inline]
    pub fn map_version(&self) -> u64 {
        self.map_version.load(Ordering::Acquire)
    }

    /// Compute the SoftMMU `u32` PTE for virtual page `pg`:
    /// - `0`: `PROT_NONE` (unmapped, null guard, reservation, or untranslatable foreign alias)
    /// - `phys_base | 1`: `PROT_RO`
    /// - `phys_base | 3`: `PROT_RW`
    ///
    /// Every non-zero PTE's `phys_base` is verified `self.page_size`-aligned (`INVARIANTS.md` #2).
    fn pte_for_page(&self, st: &MemState, pg: usize, fallback_base: u32) -> u32 {
        let prot = st.prots.get(pg).unwrap_or(PageProt::None);
        let flags = match prot {
            PageProt::None => return 0,
            PageProt::Ro => SOFTMMU_PTE_READ,
            PageProt::Rw => SOFTMMU_PTE_RW,
        };
        let page = self.page_size;
        let mask = (page as u32).saturating_sub(1);
        if let Some(bp) = st.backed.get(&(pg as u64)) {
            if self.region.is_foreign() {
                return 0;
            }
            if let Some(phys) = bp.backing.ensure_page_phys_u32(bp.region_off) {
                if (phys & mask) == 0 {
                    return phys | flags;
                }
            }
            #[cfg(not(target_pointer_width = "32"))]
            {
                let off = (pg as u64).saturating_mul(page);
                if let Ok(off32) = u32::try_from(off) {
                    if let Some(phys) = fallback_base.checked_add(off32) {
                        if (phys & mask) == 0 {
                            return phys | flags;
                        }
                    }
                }
            }
            return 0;
        }
        let off = (pg as u64).saturating_mul(page);
        if self.region.is_frame_pooled() {
            let Some(ptr) = self.region.ensure_page_ptr(off) else {
                // `#3509`: `FramePool` OOM or offset out of range — fail closed as `PROT_NONE`
                // rather than synthesizing an unbacked PTE from `fallback_base`.
                return 0;
            };
            if let Ok(phys) = u32::try_from(ptr as usize) {
                return if (phys & mask) == 0 { phys | flags } else { 0 };
            }
            // On 64-bit native hosts where heap pointers don't fit in `u32`, synthesize an
            // identity PTE relative to `fallback_base` for `wasmi` host test harnesses.
            let Ok(off32) = u32::try_from(off) else {
                return 0;
            };
            let Some(phys) = fallback_base.checked_add(off32) else {
                return 0;
            };
            return if (phys & mask) == 0 { phys | flags } else { 0 };
        }
        if off.saturating_add(page) > self.region.len() {
            return 0;
        }
        let base = if let Some(fb) = self.region.foreign_base() {
            if fb != 0 {
                fb
            } else {
                fallback_base
            }
        } else {
            self.region
                .raw_base()
                .and_then(|p| u32::try_from(p as usize).ok())
                .unwrap_or(fallback_base)
        };
        let Ok(off32) = u32::try_from(off) else {
            return 0;
        };
        let Some(phys) = base.checked_add(off32) else {
            return 0;
        };
        if (phys & mask) == 0 {
            phys | flags
        } else {
            0
        }
    }

    fn sync_live_pagestate_all(&self, st: &MemState) {
        let Some(table) = self.live_pte.get() else {
            return;
        };
        let base = self.pte_base.load(Ordering::Acquire);
        for (pg, slot) in table.iter().enumerate() {
            let prev = slot.swap(self.pte_for_page(st, pg, base), Ordering::AcqRel);
            if (prev & SOFTMMU_PTE_DIRTY) != 0 {
                self.region
                    .mark_dirty_range((pg as u64).saturating_mul(self.page_size), self.page_size);
            }
        }
    }

    fn sync_live_pagestate_range(&self, st: &MemState, first: usize, end_excl: usize) {
        let Some(table) = self.live_pte.get() else {
            return;
        };
        let base = self.pte_base.load(Ordering::Acquire);
        let lim = end_excl.min(table.len());
        for (pg, slot) in table.iter().enumerate().take(lim).skip(first) {
            let prev = slot.swap(self.pte_for_page(st, pg, base), Ordering::AcqRel);
            if (prev & SOFTMMU_PTE_DIRTY) != 0 {
                self.region
                    .mark_dirty_range((pg as u64).saturating_mul(self.page_size), self.page_size);
            }
        }
    }

    /// Build a compact 1-level SoftMMU `u32` PTE table covering `[0, mapped)` for cooperative /
    /// single-threaded wasm-JIT execution (`#3446`). Returns `(ptes, va_limit_bytes)`.
    pub fn build_pte_table(&self, fallback_base: u32) -> (Vec<u32>, u64) {
        let page = self.page_size;
        if page == 0 {
            return (Vec::new(), 0);
        }
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let active_bytes = self.mapped().min(self.reserved);
        let active_pages = (active_bytes / page) as usize;
        let mut ptes = Vec::with_capacity(active_pages);
        for pg in 0..active_pages {
            ptes.push(self.pte_for_page(&st, pg, fallback_base));
        }
        let cover = (active_pages as u64).saturating_mul(page);
        (ptes, cover)
    }

    /// Live shared 1-level SoftMMU `u32` PTE table `(byte_ptr, byte_len, covered_va_bytes)` for
    /// parallel wasm-JIT execution (`#2592`, `#3446`). Lazily allocated once per domain under
    /// `self.state`'s read lock and updated in place under every page-map mutation's write lock so
    /// sibling threads in Executor 2 observe `vm_unmap`/`vm_protect`/`vm_map`/`SharedRegion`
    /// mutations immediately without bouncing.
    pub fn live_pagestate(&self) -> (*const u8, usize, u64) {
        let page = self.page_size;
        if page == 0 {
            return (core::ptr::null(), 0, 0);
        }
        let table: &[AtomicU32] = if let Some(t) = self.live_pte.get() {
            t
        } else {
            // Hold `self.state.read()` across `get_or_init` so no writer can slip a mutation in
            // between observing `live_pte.get() == None` and the initial fill completing.
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            let base = self.pte_base.load(Ordering::Acquire);
            // Cap the flat live table at 2 GiB VA on 32-bit (512 KiB at 16 KiB pages) and
            // 256 MiB VA on 64-bit native tests (256 KiB at 4 KiB pages) so huge 128 GiB
            // reservations don't eagerly allocate hundreds of MiB.
            let max_va: u64 = if cfg!(target_pointer_width = "32") {
                1u64 << 31
            } else {
                1u64 << 28
            };
            self.live_pte.get_or_init(|| {
                let total_pages = (self.reserved.min(max_va) / page) as usize;
                (0..total_pages)
                    .map(|pg| AtomicU32::new(self.pte_for_page(&st, pg, base)))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            })
        };
        let backed_lim = if self.region.is_frame_pooled() {
            self.reserved
        } else {
            self.region.len()
        };
        let active_bytes = self
            .mapped()
            .min(backed_lim)
            .min((table.len() as u64).saturating_mul(page));
        let active_pages = (active_bytes / page) as usize;
        let cover = (active_pages as u64).saturating_mul(page);
        // `AtomicU32` has the exact layout and 4-byte alignment of `u32`.
        (table.as_ptr().cast::<u8>(), active_pages * 4, cover)
    }

    /// Page-map snapshot `(page_size, declared_mapped, reserved, entries)` matching
    /// `build_pagestate_table` (`0 = Ro`, `1 = Rw`, `2 = Unmapped`, `3 = Backed`).
    pub fn map_info(&self) -> (u64, u64, u64, Vec<(u64, u8)>) {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let page = self.page_size;
        let init_pages = self.initial_mapped.div_ceil(page) as usize;
        let mut entries = Vec::new();
        for (pg, &prot) in st.prots.as_slice().iter().enumerate() {
            let off = (pg as u64).saturating_mul(page);
            if st.backed.contains_key(&(pg as u64)) {
                entries.push((off, 3u8));
            } else if pg < init_pages {
                match prot {
                    PageProt::Ro => entries.push((off, 0u8)),
                    PageProt::None => entries.push((off, 2u8)),
                    PageProt::Rw => {}
                }
            } else {
                match prot {
                    PageProt::Ro => entries.push((off, 0u8)),
                    PageProt::Rw => entries.push((off, 1u8)),
                    PageProt::None => {}
                }
            }
        }
        (page, self.initial_mapped, self.reserved, entries)
    }

    #[inline]
    pub fn mapped(&self) -> u64 {
        self.mapped.load(Ordering::Acquire)
    }

    /// Host page granularity of this window.
    #[inline]
    pub fn page_size(&self) -> u64 {
        self.page_size
    }

    /// Log2 virtual reservation size of this window.
    #[inline]
    pub fn reserved_log2(&self) -> u8 {
        self.reserved_log2
    }

    /// Guard prefix length `[0, null_guard)` (`POWERBOX_NULL_GUARD` when applicable).
    #[inline]
    pub(crate) fn null_guard(&self) -> u64 {
        self.null_guard
    }

    /// Arm opt-in lock-free 4 KiB dirty-page tracking on the underlying [`Region`] (`#1459`, `#3317`).
    /// Completely inert to guest observation (`INVARIANTS.md` #9b).
    pub fn enable_dirty_tracking(&self) -> bool {
        self.region.enable_dirty_tracking()
    }

    /// Whether lock-free 4 KiB dirty-page tracking is armed on the underlying [`Region`].
    #[inline]
    pub fn is_dirty_tracking_enabled(&self) -> bool {
        self.region.is_dirty_tracking_enabled()
    }

    /// Monotonic cursor incremented every time dirty pages are drained or cleared.
    #[inline]
    pub fn dirty_epoch(&self) -> u64 {
        self.dirty_epoch.load(Ordering::Acquire)
    }

    /// Atomically drain the sorted list of 4 KiB page indices dirtied in `[0, mapped)` since the
    /// last drain/clear, advancing [`Self::dirty_epoch`]. Merges both `Region` interpreter/host
    /// dirty bits and `temen-wasm-jit` SoftMMU PTE dirty bits (`#3547`). Returns `None` if
    /// tracking is unarmed or overflowed (signaling a full compare-by-page fallback).
    pub fn take_dirty_pages(&self) -> Option<Vec<u64>> {
        let mapped = self.mapped();
        let mut out = self.region.take_dirty_pages(mapped);
        if let Some(table) = self.live_pte.get() {
            let page = self.page_size.max(4096);
            let active_pages = ((mapped.min(self.reserved)) / page) as usize;
            let lim = active_pages.min(table.len());
            let sub_pages = (page / 4096).max(1);
            let mut softmmu_dirty = Vec::new();
            for (pg, slot) in table.iter().enumerate().take(lim) {
                if (slot.load(Ordering::Acquire) & SOFTMMU_PTE_DIRTY) != 0 {
                    slot.fetch_and(!SOFTMMU_PTE_DIRTY, Ordering::AcqRel);
                    let base_4k = (pg as u64).saturating_mul(sub_pages);
                    for s in 0..sub_pages {
                        softmmu_dirty.push(base_4k + s);
                    }
                }
            }
            if !softmmu_dirty.is_empty() {
                if let Some(ref mut pages) = out {
                    pages.extend_from_slice(&softmmu_dirty);
                    pages.sort_unstable();
                    pages.dedup();
                }
            }
        }
        self.dirty_epoch.fetch_add(1, Ordering::AcqRel);
        out
    }

    /// Clear all recorded dirty-page bits (both `Region` and SoftMMU PTEs) and advance
    /// [`Self::dirty_epoch`].
    pub fn clear_dirty_pages(&self) {
        self.region.clear_dirty_pages();
        if let Some(table) = self.live_pte.get() {
            for slot in table.iter() {
                if (slot.load(Ordering::Acquire) & SOFTMMU_PTE_DIRTY) != 0 {
                    slot.fetch_and(!SOFTMMU_PTE_DIRTY, Ordering::AcqRel);
                }
            }
        }
        self.dirty_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Force the next [`Self::take_dirty_pages`] to return `None` (full compare-by-page resync)
    /// and advance [`Self::dirty_epoch`].
    pub fn mark_all_dirty(&self) {
        self.region.mark_all_dirty();
        self.dirty_epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// Snapshot `(mapped, map_version, prots, backed)` under a single read lock for
    /// [`crate::page_image::PageImage`] capture.
    #[allow(clippy::type_complexity)]
    pub(crate) fn snapshot_state_meta(
        &self,
    ) -> (u64, u64, Vec<PageProt>, BTreeMap<u64, BackedPage>) {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mapped = self.mapped();
        let ver = self.map_version();
        (mapped, ver, st.prots.to_vec(), st.backed.to_btree_map())
    }

    /// Ensure the backing `Region` covers `mapped_bytes` (growing a growable region if needed).
    /// Returns `false` if `mapped_bytes` exceeds `self.reserved` or cannot be backed.
    pub(crate) fn ensure_mapped_backing(&self, mapped_bytes: u64) -> bool {
        if mapped_bytes > self.reserved {
            return false;
        }
        if mapped_bytes > self.region.len()
            && (!self.region.can_grow() || !self.region.grow_to(mapped_bytes))
        {
            return false;
        }
        true
    }

    /// Install restored page protections, mapped extent, and live `BackedPage` aliases
    /// atomically under the write lock, bumping `map_version`.
    pub(crate) fn apply_restored_layout(
        &self,
        mapped: u64,
        prots: Vec<PageProt>,
        backed: BTreeMap<u64, BackedPage>,
    ) {
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.prots = ProtTable::from_vec(prots);
        st.backed = BackedPageTable::from_btree_map(backed);
        st.recompute_all_rw(self.null_guard, mapped, self.page_size);
        self.mapped.store(mapped, Ordering::Release);
        self.sync_live_pagestate_all(&st);
        self.map_version.fetch_add(1, Ordering::Release);
    }

    /// §2.2 / #2164 / #2438: switch this window into demand-paged mode before launching a paged
    /// child. Marks every page in `[0, mapped)` as `PageProt::None` and sets `demand_limit = mapped`.
    pub fn enable_demand_paging(&self) {
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let initial_bytes = self.mapped();
        let page = self.page_size;
        let npages = initial_bytes.div_ceil(page) as usize;
        st.prots.resize(npages, PageProt::None);
        st.prots.fill(PageProt::None);
        st.all_rw_above_guard = false;
        self.demand_limit.store(initial_bytes, Ordering::Release);
        self.sync_live_pagestate_all(&st);
        self.map_version.fetch_add(1, Ordering::Release);
    }

    /// §2.2 / #2489: re-enable demand paging on a thawed child window after `PageImage` restore,
    /// preserving already-supplied `Ro`/`Rw` pages while keeping unsupplied `PageProt::None` pages
    /// faulting into the re-linked pager.
    pub fn restore_demand_paging(&self, demand_limit: u64) -> bool {
        if demand_limit == 0 || demand_limit > self.mapped() {
            return false;
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.all_rw_above_guard = false;
        self.demand_limit.store(demand_limit, Ordering::Release);
        self.sync_live_pagestate_all(&st);
        self.map_version.fetch_add(1, Ordering::Release);
        true
    }

    /// Declared window byte limit for §2.2 demand paging (`0` when not demand-paged).
    #[inline]
    pub fn demand_limit(&self) -> u64 {
        self.demand_limit.load(Ordering::Acquire)
    }

    /// §2.2: write `bytes` into an unsupplied demand page at child-relative `page_base` and
    /// mark it `PageProt::Rw`. Returns `true` if supplied (or already supplied by a racing thread).
    pub fn supply_page(&self, page_base: u64, bytes: &[u8]) -> bool {
        let page = self.page_size;
        let demand_limit = self.demand_limit();
        if demand_limit == 0
            || !page_base.is_multiple_of(page)
            || page_base < self.null_guard
            || page_base >= demand_limit
        {
            return false;
        }
        let expected_len = page.min(demand_limit - page_base) as usize;
        if bytes.len() != expected_len {
            return false;
        }
        let pg = (page_base / page) as usize;
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        if st.prots.get(pg) != Some(PageProt::None) {
            return true;
        }
        self.region.write_from(page_base, bytes);
        st.prots.set_one(pg as u64, PageProt::Rw);
        st.recompute_all_rw(self.null_guard, self.mapped(), page);
        self.sync_live_pagestate_range(&st, pg, pg + 1);
        self.map_version.fetch_add(1, Ordering::Release);
        true
    }

    /// Release all `SharedBacking` references held by aliased pages on domain teardown.
    pub fn clear_backed(&self) {
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.backed.clear();
        self.sync_live_pagestate_all(&st);
        self.map_version.fetch_add(1, Ordering::Release);
    }

    /// Borrow a [`MemView`] holding a shared read guard on page state for one bytecode step.
    /// The read guard is dropped as soon as `f` returns, so capability handlers invoked between
    /// steps can call [`GuestMem::protect`], [`GuestMem::grow`], or [`GuestMem::map_region`]
    /// without deadlocking.
    #[inline]
    pub(crate) fn with_mem_view<R>(&self, f: impl FnOnce(&MemView<'_>) -> R) -> R {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mapped = self.mapped();
        let demand_limit = self.demand_limit();
        let page_prots = if demand_limit == 0 && st.all_rw_above_guard {
            None
        } else {
            Some(st.prots.as_slice())
        };
        let (backed_pages, backed_base_page, backed_flat) = st.backed.as_mem_view_parts();
        let view = MemView {
            region: Some(self.region.as_ref()),
            window: Some(Window::with_mapped(self.reserved_log2, mapped)),
            readonly_ranges: &[],
            page_prots,
            null_guard: self.null_guard,
            page_size: self.page_size,
            backed_pages,
            backed_base_page,
            backed_flat,
            demand_limit,
        };
        f(&view)
    }

    /// Checked atomic load for `WaitIndex` futex compare predicates (routing backed pages through
    /// their `SharedBacking`).
    pub(crate) fn atomic_load(&self, addr: u64, width64: bool) -> Option<u64> {
        let width = if width64 { 8u64 } else { 4u64 };
        let mapped = self.mapped();
        if addr < self.null_guard
            || !addr.is_multiple_of(width)
            || addr.checked_add(width).is_none_or(|e| e > mapped)
        {
            return None;
        }
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let pg = addr / self.page_size;
        if matches!(st.prots.prot_or_none(pg), PageProt::None) {
            return None;
        }
        if let Some(bp) = st.backed.get(&pg) {
            return bp
                .backing
                .try_atomic_load(bp.region_off + addr % self.page_size, width as u32);
        }
        Some(self.region.atomic_load(addr, width as u32))
    }

    fn check_span_prots(
        &self,
        prots: &[PageProt],
        offset: u64,
        len: u64,
        write: bool,
    ) -> Result<(), Trap> {
        if len == 0 {
            return Ok(());
        }
        let end = offset.checked_add(len).ok_or(Trap::MemoryFault)?;
        let mapped = self.mapped();
        if offset < self.null_guard || end > mapped {
            return Err(Trap::MemoryFault);
        }
        let shift = self.page_size.trailing_zeros();
        let first = (offset >> shift) as usize;
        let last = ((end - 1) >> shift) as usize;
        for pg in first..=last {
            match prots.get(pg).copied().unwrap_or(PageProt::None) {
                PageProt::None => return Err(Trap::MemoryFault),
                PageProt::Ro if write => return Err(Trap::MemoryFault),
                PageProt::Ro | PageProt::Rw => {}
            }
        }
        Ok(())
    }

    /// `#3509`: on a `FramePool`-backed region where SoftMMU PTEs are live (or on `wasm32` /
    /// slab-capped test regions), commit frames for `[first..=last]` up front so host OOM surfaces
    /// deterministically as `-ENOMEM` with full rollback instead of leaving `PROT_RW` pages with
    /// `PROT_NONE` PTEs.
    fn commit_pooled_pages(&self, st: &MemState, first: u64, last: u64) -> Result<(), i64> {
        if !self.region.is_frame_pooled()
            || (self.live_pte.get().is_none()
                && !self.region.is_slab_capped()
                && !cfg!(target_arch = "wasm32"))
        {
            return Ok(());
        }
        let page = self.page_size;
        let mut newly_committed = Vec::new();
        for pg in first..=last {
            if st.backed.contains_key(&pg) {
                continue;
            }
            let pg_off = pg * page;
            let was_committed = self.region.has_committed_page(pg_off);
            if self.region.ensure_page_ptr(pg_off).is_none() {
                for committed_off in newly_committed {
                    self.region.free_page(committed_off);
                }
                return Err(errno::ENOMEM);
            }
            if !was_committed {
                newly_committed.push(pg_off);
            }
        }
        Ok(())
    }

    fn map_anon_inner(&self, offset: u64, len: u64, prot: PageProt, excl: bool) -> Result<(), i64> {
        let page = self.page_size;
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let (first, last, rounded_end) =
            validate_page_range(offset, len, self.reserved, self.null_guard, page)?;
        let span_len = (last - first + 1) * page;
        if excl && va_reservation_overlaps(&st.reservations, offset, rounded_end) {
            return Err(errno::EEXIST);
        }
        for pg in first..=last {
            if st.backed.contains_key(&pg) {
                return Err(errno::EEXIST);
            }
            if excl && st.prots.prot_or_none(pg) != PageProt::None {
                return Err(errno::EEXIST);
            }
        }
        if prot == PageProt::None {
            let lim = (st.prots.len() as u64).min(last + 1);
            if first < lim {
                st.prots.set_range(first, lim, PageProt::None);
            }
            st.recompute_all_rw(self.null_guard, self.mapped(), page);
            // Clear live SoftMMU PTEs BEFORE recycling or zeroing physical frames.
            self.sync_live_pagestate_range(&st, first as usize, (last + 1) as usize);
            if self.region.is_frame_pooled() {
                for pg in first..=last {
                    self.region.free_page(pg * page);
                }
            } else {
                let cur_mapped = self.mapped().min(self.region.len());
                let zero_end = rounded_end.min(cur_mapped);
                if zero_end > offset {
                    self.region.zero(offset, zero_end - offset);
                }
            }
            self.map_version.fetch_add(1, Ordering::Release);
            return Ok(());
        }
        self.commit_anon_span(&mut st, offset, span_len, first, last, rounded_end, prot)
    }

    /// Commit, zero (skipping redundant re-zeroing of freshly grown `Growable`/`Foreign` tails),
    /// update protections, sync live SoftMMU PTEs, and bump `map_version` for an anonymous span.
    #[allow(clippy::too_many_arguments)]
    fn commit_anon_span(
        &self,
        st: &mut MemState,
        addr: u64,
        span_len: u64,
        first: u64,
        last: u64,
        rounded_end: u64,
        prot: PageProt,
    ) -> Result<(), i64> {
        let page = self.page_size;
        let prev_base = self.region.raw_base();
        let prev_len = self.region.len();
        let grew = self.region.can_grow() && rounded_end > prev_len;
        if grew && !self.region.grow_to(rounded_end) {
            return Err(errno::ENOMEM);
        }
        let relocated = prev_base != self.region.raw_base();
        self.commit_pooled_pages(st, first, last)?;
        if grew {
            // `Growable::grow` / `ForeignOps::grow` already zero-initialize `[prev_len, rounded_end)`;
            // only zero any reused prefix below `prev_len`, and mark the newly grown tail dirty.
            if addr < prev_len {
                self.region.zero(addr, prev_len - addr);
            }
            let tail_lo = addr.max(prev_len);
            if rounded_end > tail_lo {
                self.region.mark_dirty_range(tail_lo, rounded_end - tail_lo);
            }
        } else {
            self.region.zero(addr, span_len);
        }
        st.prots.set_range(first, last + 1, prot);
        let old = self.mapped();
        let new_mapped = if rounded_end > old {
            self.mapped.store(rounded_end, Ordering::Release);
            rounded_end
        } else {
            old
        };
        st.recompute_all_rw(self.null_guard, new_mapped, page);
        if relocated {
            self.sync_live_pagestate_all(st);
        } else {
            self.sync_live_pagestate_range(st, first as usize, (last + 1) as usize);
        }
        self.map_version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn unmap_range_inner(
        &self,
        offset: u64,
        len: u64,
        release_reservation: bool,
    ) -> Result<(), i64> {
        let page = self.page_size;
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let (first, last, _rounded_end) =
            validate_page_range(offset, len, self.reserved, self.null_guard, page)?;
        let span_len = (last - first + 1) * page;
        if release_reservation {
            va_reservation_remove(&mut st.reservations, offset, span_len);
        }
        let cur_mapped = self.mapped().min(self.region.len());
        let mut non_backed_pages = Vec::new();
        for pg in first..=last {
            if st.backed.remove(&pg).is_none() {
                non_backed_pages.push(pg);
            }
        }
        let lim = (st.prots.len() as u64).min(last + 1);
        if first < lim {
            st.prots.set_range(first, lim, PageProt::None);
        }
        st.recompute_all_rw(self.null_guard, self.mapped(), page);
        // Clear live SoftMMU PTEs BEFORE recycling or zeroing physical frames.
        self.sync_live_pagestate_range(&st, first as usize, (last + 1) as usize);
        if self.region.is_frame_pooled() {
            for pg in non_backed_pages {
                self.region.free_page(pg * page);
            }
        } else {
            for pg in non_backed_pages {
                let pg_off = pg * page;
                if pg_off < cur_mapped {
                    let zlen = (cur_mapped - pg_off).min(page);
                    self.region.zero(pg_off, zlen);
                }
            }
        }
        self.map_version.fetch_add(1, Ordering::Release);
        Ok(())
    }
}

impl GuestMem for BytecodeMem {
    fn window_size(&self) -> u64 {
        self.mapped()
    }

    fn reserved_size(&self) -> u64 {
        self.reserved
    }

    fn page_size(&self) -> u64 {
        self.page_size
    }

    fn region_page_size(&self) -> u64 {
        host_region_granularity()
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), Trap> {
        if out.is_empty() {
            return Ok(());
        }
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        self.check_span_prots(st.prots.as_slice(), offset, out.len() as u64, false)?;
        if st.backed.is_empty() {
            self.region.read_into(offset, out);
            return Ok(());
        }
        let page = self.page_size;
        let mut cur = offset;
        let mut done = 0usize;
        while done < out.len() {
            let pg = cur / page;
            let pg_off = cur % page;
            let chunk = ((page - pg_off) as usize).min(out.len() - done);
            if let Some(bp) = st.backed.get(&pg) {
                if !bp
                    .backing
                    .try_read_into(bp.region_off + pg_off, &mut out[done..done + chunk])
                {
                    return Err(Trap::MemoryFault);
                }
            } else {
                self.region.read_into(cur, &mut out[done..done + chunk]);
            }
            cur += chunk as u64;
            done += chunk;
        }
        Ok(())
    }

    fn write_bytes(&self, offset: u64, src: &[u8]) -> Result<(), Trap> {
        if src.is_empty() {
            return Ok(());
        }
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        self.check_span_prots(st.prots.as_slice(), offset, src.len() as u64, true)?;
        if st.backed.is_empty() {
            self.region.write_from(offset, src);
            return Ok(());
        }
        let page = self.page_size;
        let mut cur = offset;
        let mut done = 0usize;
        while done < src.len() {
            let pg = cur / page;
            let pg_off = cur % page;
            let chunk = ((page - pg_off) as usize).min(src.len() - done);
            if let Some(bp) = st.backed.get(&pg) {
                if !bp
                    .backing
                    .try_write_from(bp.region_off + pg_off, &src[done..done + chunk])
                {
                    return Err(Trap::MemoryFault);
                }
            } else {
                self.region.write_from(cur, &src[done..done + chunk]);
            }
            cur += chunk as u64;
            done += chunk;
        }
        Ok(())
    }

    fn protect(&self, offset: u64, len: u64, prot: PageProt) -> Result<(), Trap> {
        if len == 0 {
            return Ok(());
        }
        let page = self.page_size;
        if !offset.is_multiple_of(page) || !len.is_multiple_of(page) {
            return Err(Trap::MemoryFault);
        }
        let end = offset.checked_add(len).ok_or(Trap::MemoryFault)?;
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        if end > self.mapped() {
            return Err(Trap::MemoryFault);
        }
        let first = (offset / page) as usize;
        let last = (end / page) as usize;
        if prot == PageProt::Rw {
            for pg in first..last {
                if st
                    .backed
                    .get(&(pg as u64))
                    .is_some_and(|bp| !bp.max_writable)
                {
                    return Err(Trap::MemoryFault);
                }
            }
        }
        let lim = st.prots.len().min(last);
        if first < lim {
            st.prots.set_range(first as u64, lim as u64, prot);
        }
        for pg in first..last {
            let pg_u64 = pg as u64;
            match prot {
                PageProt::None => {
                    st.backed.remove(&pg_u64);
                }
                PageProt::Ro => {
                    if let Some(bp) = st.backed.get_mut(&pg_u64) {
                        bp.writable = false;
                    }
                }
                PageProt::Rw => {
                    if let Some(bp) = st.backed.get_mut(&pg_u64) {
                        bp.writable = true;
                    }
                }
            }
        }
        st.recompute_all_rw(self.null_guard, self.mapped(), page);
        self.sync_live_pagestate_range(&st, first, last);
        self.map_version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn grow(&self, new_size: u64) -> Result<u64, Trap> {
        let page = self.page_size;
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let old = self.mapped();
        if new_size <= old {
            return Ok(old);
        }
        let rounded = new_size
            .checked_add(page - 1)
            .map(|x| x & !(page - 1))
            .ok_or(Trap::MemoryFault)?;
        if rounded > self.reserved {
            return Err(Trap::MemoryFault);
        }
        let prev_base = self.region.raw_base();
        if self.region.can_grow() && rounded > self.region.len() && !self.region.grow_to(rounded) {
            return Err(Trap::MemoryFault);
        }
        let relocated = prev_base != self.region.raw_base();
        let old_pages = (old / page) as usize;
        let target_pages = (rounded / page) as usize;
        if target_pages > old_pages {
            self.commit_pooled_pages(&st, old_pages as u64, (target_pages - 1) as u64)
                .map_err(|_| Trap::MemoryFault)?;
        }
        if target_pages > st.prots.len() {
            st.prots.resize(target_pages, PageProt::Rw);
        }
        st.recompute_all_rw(self.null_guard, rounded, page);
        self.mapped.store(rounded, Ordering::Release);
        if relocated {
            self.sync_live_pagestate_all(&st);
        } else {
            self.sync_live_pagestate_range(&st, old_pages, target_pages);
        }
        self.map_version.fetch_add(1, Ordering::Release);
        Ok(old)
    }

    fn page_runs(&self) -> Vec<PageRun> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        st.prots.page_runs(self.page_size)
    }

    fn page_run_count(&self) -> u64 {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .prots
            .run_count()
    }

    fn projected_page_run_count(&self, at: u64, len: u64, prot: PageProt) -> u64 {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .prots
            .projected_run_count(at, len, prot, self.page_size)
    }

    fn futex_key(&self, addr: u64, default_space: MemSpaceId) -> (MemSpaceId, u64) {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let pg = addr / self.page_size;
        if let Some(bp) = st.backed.get(&pg) {
            return (
                bp.backing.mem_space(),
                bp.region_off + addr % self.page_size,
            );
        }
        (default_space, addr)
    }

    fn map_anon(&self, offset: u64, len: u64, prot: PageProt) -> Result<(), i64> {
        self.map_anon_inner(offset, len, prot, false)
    }

    fn map_anon_excl(&self, offset: u64, len: u64, prot: PageProt) -> Result<(), i64> {
        self.map_anon_inner(offset, len, prot, true)
    }

    fn find_free_va(&self, search_lo: u64, search_hi: u64, len: u64, align: u64) -> Option<u64> {
        let page = self.page_size;
        let eff_align = if align == 0 { page } else { align };
        let demand = self.demand_limit.load(Ordering::Acquire);
        let lo = search_lo.max(self.null_guard).max(demand);
        let hi = search_hi.min(self.reserved);
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        st.prots.find_free_va_range(
            |pg_lo, pg_hi| st.backed.first_in_range(pg_lo, pg_hi),
            st.backed.last_key(),
            &st.reservations,
            lo,
            hi,
            len,
            eff_align,
            page,
        )
    }

    fn map_anon_any(
        &self,
        search_lo: u64,
        search_hi: u64,
        len: u64,
        align: u64,
        prot: PageProt,
    ) -> Result<u64, i64> {
        let page = self.page_size;
        if len == 0 {
            return Err(errno::EINVAL);
        }
        let eff_align = if align == 0 { page } else { align };
        if !eff_align.is_power_of_two() || eff_align < page {
            return Err(errno::EINVAL);
        }
        let span_len = len
            .checked_add(page - 1)
            .map(|x| x & !(page - 1))
            .ok_or(errno::EINVAL)?;
        let demand = self.demand_limit.load(Ordering::Acquire);
        let lo = search_lo.max(self.null_guard).max(demand);
        let hi = search_hi.min(self.reserved);
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let addr = st
            .prots
            .find_free_va_range(
                |pg_lo, pg_hi| st.backed.first_in_range(pg_lo, pg_hi),
                st.backed.last_key(),
                &st.reservations,
                lo,
                hi,
                span_len,
                eff_align,
                page,
            )
            .ok_or(errno::ENOMEM)?;
        if prot == PageProt::None {
            va_reservation_insert(&mut st.reservations, addr, span_len, MAX_VA_RESERVATIONS)?;
            self.map_version.fetch_add(1, Ordering::Release);
            return Ok(addr);
        }
        let rounded_end = addr.checked_add(span_len).ok_or(errno::EINVAL)?;
        let first = addr / page;
        let last = rounded_end / page - 1;
        self.commit_anon_span(&mut st, addr, span_len, first, last, rounded_end, prot)?;
        Ok(addr)
    }

    fn unmap_range(&self, offset: u64, len: u64) -> Result<(), i64> {
        self.unmap_range_inner(offset, len, true)
    }

    fn unmap_region(&self, offset: u64, len: u64) -> Result<(), i64> {
        self.unmap_range_inner(offset, len, false)
    }

    fn tail_anon_bytes(&self, declared: u64) -> u64 {
        if self.region.can_grow() {
            return self.region.len().saturating_sub(declared);
        }
        let page = self.page_size;
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let first_tail = declared.div_ceil(page);
        let non_none = st.prots.non_none_pages_from(first_tail);
        if non_none == 0 {
            return 0;
        }
        let mut backed_non_none = 0u64;
        st.backed.for_each(|pg, _| {
            if pg >= first_tail && st.prots.prot_or_none(pg) != PageProt::None {
                backed_non_none += 1;
            }
        });
        non_none.saturating_sub(backed_non_none) * page
    }

    fn tail_unheld_bytes(&self, declared: u64, offset: u64, len: u64) -> u64 {
        if len == 0 {
            return 0;
        }
        let page = self.page_size;
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let Ok((first, last, rounded_end)) =
            validate_page_range(offset, len, self.reserved, self.null_guard, page)
        else {
            return 0;
        };
        if self.region.can_grow() {
            return rounded_end.saturating_sub(self.region.len().max(declared));
        }
        let first_tail = declared.div_ceil(page);
        let start = first.max(first_tail);
        if start > last {
            return 0;
        }
        let mut pages = 0u64;
        for pg in start..=last {
            if st.backed.contains_key(&pg) {
                continue;
            }
            if st.prots.prot_or_none(pg) == PageProt::None {
                pages += 1;
            }
        }
        pages * page
    }

    fn protect_range(&self, offset: u64, len: u64, prot: PageProt) -> Result<(), i64> {
        let page = self.page_size;
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let (first, last, rounded_end) =
            validate_page_range(offset, len, self.reserved, self.null_guard, page)?;
        if prot == PageProt::Rw {
            for pg in first..=last {
                if st.backed.get(&pg).is_some_and(|bp| !bp.max_writable) {
                    return Err(errno::EACCES);
                }
            }
        }
        let mut relocated = false;
        if prot != PageProt::None {
            let prev_base = self.region.raw_base();
            if self.region.can_grow()
                && rounded_end > self.region.len()
                && !self.region.grow_to(rounded_end)
            {
                return Err(errno::ENOMEM);
            }
            self.commit_pooled_pages(&st, first, last)?;
            relocated = prev_base != self.region.raw_base();
            let old = self.mapped();
            if rounded_end > old {
                self.mapped.store(rounded_end, Ordering::Release);
            }
            st.prots.set_range(first, last + 1, prot);
        } else {
            let lim = (st.prots.len() as u64).min(last + 1);
            if first < lim {
                st.prots.set_range(first, lim, PageProt::None);
            }
        }
        for pg in first..=last {
            match prot {
                PageProt::None => {
                    st.backed.remove(&pg);
                }
                PageProt::Ro => {
                    if let Some(bp) = st.backed.get_mut(&pg) {
                        bp.writable = false;
                    }
                }
                PageProt::Rw => {
                    if let Some(bp) = st.backed.get_mut(&pg) {
                        bp.writable = true;
                    }
                }
            }
        }
        st.recompute_all_rw(self.null_guard, self.mapped(), page);
        if relocated {
            self.sync_live_pagestate_all(&st);
        } else {
            self.sync_live_pagestate_range(&st, first as usize, (last + 1) as usize);
        }
        self.map_version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn map_region(
        &self,
        win_off: u64,
        region_off: u64,
        len: u64,
        writable: bool,
        backing: Arc<dyn SharedBacking>,
    ) -> Result<(), i64> {
        let page = self.page_size;
        let gran = self.region_page_size();
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let (first, last, rounded_end) =
            validate_page_range(win_off, len, self.reserved, self.null_guard, page)?;
        if !region_off.is_multiple_of(page) {
            return Err(errno::EINVAL);
        }
        if gran > page
            && (!win_off.is_multiple_of(gran)
                || !region_off.is_multiple_of(gran)
                || !len.is_multiple_of(gran))
        {
            return Err(errno::EINVAL);
        }
        match region_off.checked_add(len) {
            Some(end) if end <= backing.len() => {}
            _ => return Err(errno::EINVAL),
        }
        let npages = last - first + 1;
        if writable {
            backing.retain_write_mapping_pages(npages)?;
        }
        let prot = if writable { PageProt::Rw } else { PageProt::Ro };
        let cur_mapped = self.mapped();
        let zero_lim = cur_mapped.min(self.region.len());
        for pg in first..=last {
            let pg_off = pg * page;
            if !st.backed.contains_key(&pg) && pg_off < zero_lim {
                let zlen = (zero_lim - pg_off).min(page);
                self.region.zero(pg_off, zlen);
            }
            let rel = (pg - first) * page;
            st.backed.insert(
                pg,
                BackedPage {
                    backing: Arc::clone(&backing),
                    region_off: region_off + rel,
                    writable,
                    max_writable: writable,
                },
            );
        }
        st.prots.set_range(first, last + 1, prot);
        let new_mapped = if rounded_end > cur_mapped {
            self.mapped.store(rounded_end, Ordering::Release);
            rounded_end
        } else {
            cur_mapped
        };
        st.recompute_all_rw(self.null_guard, new_mapped, page);
        self.sync_live_pagestate_range(&st, first as usize, (last + 1) as usize);
        self.map_version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn map_region_any(
        &self,
        search_lo: u64,
        search_hi: u64,
        region_off: u64,
        len: u64,
        writable: bool,
        repeat: u32,
        backing: Arc<dyn SharedBacking>,
    ) -> Result<u64, i64> {
        const MAX_REPEAT: u32 = 16;
        let page = self.page_size;
        let gran = self.region_page_size().max(page);
        if len == 0 || repeat == 0 || repeat > MAX_REPEAT {
            return Err(errno::EINVAL);
        }
        if !region_off.is_multiple_of(gran) || !len.is_multiple_of(gran) {
            return Err(errno::EINVAL);
        }
        match region_off.checked_add(len) {
            Some(end) if end <= backing.len() => {}
            _ => return Err(errno::EINVAL),
        }
        let total_len = len.checked_mul(u64::from(repeat)).ok_or(errno::EINVAL)?;
        let demand = self.demand_limit.load(Ordering::Acquire);
        let lo = search_lo.max(self.null_guard).max(demand);
        let hi = search_hi.min(self.reserved);
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let addr = st
            .prots
            .find_free_va_range(
                |pg_lo, pg_hi| st.backed.first_in_range(pg_lo, pg_hi),
                st.backed.last_key(),
                &st.reservations,
                lo,
                hi,
                total_len,
                gran,
                page,
            )
            .ok_or(errno::ENOMEM)?;
        let rounded_end = addr.checked_add(total_len).ok_or(errno::EINVAL)?;
        let first = addr / page;
        let last = rounded_end / page - 1;
        let total_npages = last - first + 1;
        if writable {
            backing.retain_write_mapping_pages(total_npages)?;
        }
        let prot = if writable { PageProt::Rw } else { PageProt::Ro };
        let cur_mapped = self.mapped();
        let zero_lim = cur_mapped.min(self.region.len());
        let pages_per_copy = len / page;
        for copy in 0..u64::from(repeat) {
            let copy_first = first + copy * pages_per_copy;
            for rel_pg in 0..pages_per_copy {
                let pg = copy_first + rel_pg;
                let pg_off = pg * page;
                if !st.backed.contains_key(&pg) && pg_off < zero_lim {
                    let zlen = (zero_lim - pg_off).min(page);
                    self.region.zero(pg_off, zlen);
                }
                st.backed.insert(
                    pg,
                    BackedPage {
                        backing: Arc::clone(&backing),
                        region_off: region_off + rel_pg * page,
                        writable,
                        max_writable: writable,
                    },
                );
            }
        }
        st.prots.set_range(first, last + 1, prot);
        let new_mapped = if rounded_end > cur_mapped {
            self.mapped.store(rounded_end, Ordering::Release);
            rounded_end
        } else {
            cur_mapped
        };
        st.recompute_all_rw(self.null_guard, new_mapped, page);
        self.sync_live_pagestate_range(&st, first as usize, (last + 1) as usize);
        self.map_version.fetch_add(1, Ordering::Release);
        Ok(addr)
    }

    fn va_reservations(&self) -> Vec<VaReservation> {
        self.state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .reservations
            .clone()
    }

    fn restore_va_reservations(&self, res: &[VaReservation]) -> Result<(), i64> {
        if res.len() > MAX_VA_RESERVATIONS {
            return Err(errno::EINVAL);
        }
        let page = self.page_size;
        let mut prev_end = self.null_guard;
        for r in res {
            if r.len == 0
                || !r.start.is_multiple_of(page)
                || !r.len.is_multiple_of(page)
                || r.start < prev_end
            {
                return Err(errno::EINVAL);
            }
            let end = r.start.checked_add(r.len).ok_or(errno::EINVAL)?;
            if end > self.reserved {
                return Err(errno::EINVAL);
            }
            prev_end = end;
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.reservations = res.to_vec();
        self.map_version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn maps_region(&self, region_id: u64) -> bool {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        st.backed
            .any_value(|bp| bp.backing.region_id() == region_id)
    }

    fn backed_runs(&self) -> Vec<BackedRun> {
        let page = self.page_size;
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut runs: Vec<BackedRun> = Vec::new();
        st.backed.for_each(|pg, bp| {
            let win_start = pg * page;
            let rid = bp.backing.region_id();
            if let Some(last) = runs.last_mut() {
                if last.win_start + last.len == win_start
                    && last.region_id == rid
                    && last.region_off + last.len == bp.region_off
                    && last.writable == bp.writable
                {
                    last.len += page;
                    return;
                }
            }
            runs.push(BackedRun {
                win_start,
                len: page,
                region_id: rid,
                region_off: bp.region_off,
                writable: bp.writable,
            });
        });
        runs
    }

    fn snapshot_prefix(&self, len: usize) -> Option<Vec<u8>> {
        let mut out = vec![0u8; len];
        let page = self.page_size;
        let mapped = self.mapped().min(len as u64);
        if mapped == 0 {
            return Some(out);
        }
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let pages = mapped.div_ceil(page);
        for pg in 0..pages {
            let off = pg * page;
            if off < self.null_guard {
                continue;
            }
            let chunk = ((mapped - off) as usize).min(page as usize);
            let dst = &mut out[off as usize..off as usize + chunk];
            if let Some(bp) = st.backed.get(&pg) {
                bp.backing.read_into(bp.region_off, dst);
            } else if off + chunk as u64 <= self.region.len() {
                self.region.read_into(off, dst);
            }
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #2592 / #3446: `BytecodeMem::live_pagestate` allocates one shared SoftMMU `AtomicU32` PTE
    /// table whose pointer never moves across `protect_range` / `unmap_range` / `map_anon`, and
    /// updates each page's PTE in place so sibling Executor 2 threads observe page-table mutations
    /// without bouncing.
    #[test]
    fn live_pagestate_updates_in_place_on_protect_unmap_and_remap() {
        let bm = BytecodeMem::new(17, 18, &[]).expect("BytecodeMem::new");
        let page = bm.page_size();
        let target_off = 65536u64;
        let pg = (target_off / page) as usize;

        let (ptr0, len0, cover0) = bm.live_pagestate();
        assert!(!ptr0.is_null());
        assert_eq!(len0, (((1u64 << 17) / page) as usize) * 4);
        assert_eq!(cover0, 1u64 << 17);
        let slice = bm.live_pte.get().expect("initialized");
        // Guard pages are 0, mapped anonymous pages above guard carry SOFTMMU_PTE_RW (3).
        if bm.null_guard() > 0 {
            assert_eq!(slice[0].load(Ordering::Acquire), 0);
        }
        assert_eq!(slice[pg].load(Ordering::Acquire) & 3, SOFTMMU_PTE_RW);
        assert_eq!(
            slice[pg].load(Ordering::Acquire) & !((page as u32) - 1),
            target_off as u32
        );

        // Protect to Ro -> low permission bits become SOFTMMU_PTE_READ (1) in place; pointer unchanged.
        bm.protect_range(target_off, page, PageProt::Ro)
            .expect("protect Ro");
        assert_eq!(bm.live_pagestate().0, ptr0);
        assert_eq!(slice[pg].load(Ordering::Acquire) & 3, SOFTMMU_PTE_READ);

        // Unmap -> PTE becomes 0 (`PROT_NONE`) in place; pointer unchanged.
        bm.unmap_range(target_off, page).expect("unmap");
        assert_eq!(bm.live_pagestate().0, ptr0);
        assert_eq!(slice[pg].load(Ordering::Acquire), 0);

        // Re-map Rw -> PTE carries SOFTMMU_PTE_RW (3) in place; pointer unchanged.
        bm.map_anon(target_off, page, PageProt::Rw)
            .expect("remap Rw");
        assert_eq!(bm.live_pagestate().0, ptr0);
        assert_eq!(slice[pg].load(Ordering::Acquire) & 3, SOFTMMU_PTE_RW);

        // Mapping a page above the initial mapped prefix grows (len, cover) while keeping ptr0 pinned.
        bm.map_anon(1u64 << 17, page, PageProt::Rw)
            .expect("map above initial");
        let (ptr1, len1, cover1) = bm.live_pagestate();
        assert_eq!(ptr1, ptr0);
        assert!(len1 > len0);
        assert!(cover1 > cover0);
    }

    #[test]
    fn frame_pooled_bytecode_mem_recycles_frames_on_unmap_and_zero_cost_reservations() {
        let page = host_page_size();
        let region = Arc::new(Region::sparse_paged(1u64 << 28, page).expect("sparse_paged"));
        let bm = BytecodeMem::new_over_region(Arc::clone(&region), 17, 28, &[]).expect("bm");

        // Zero-cost PROT_NONE reservation allocates zero physical frames and charges zero tail bytes.
        let res_va = bm
            .map_anon_any(1 << 20, 1 << 27, 4 << 20, page, PageProt::None)
            .expect("reserve 4 MiB PROT_NONE");
        assert_eq!(bm.tail_anon_bytes(1 << 17), 0);
        let live_before = region.live_frame_bytes().unwrap();

        // Commit a single page inside the reservation, write data, then unmap and recycle 50 times.
        let va0 = res_va + (2 << 20);
        bm.protect_range(va0, page, PageProt::Rw)
            .expect("commit page");
        bm.write_bytes(va0, &[0x5A; 16]).expect("write");
        assert_eq!(bm.tail_anon_bytes(1 << 17), page);
        assert_eq!(region.live_frame_bytes().unwrap(), live_before + page);

        bm.unmap_range(va0, page).expect("unmap page");
        assert_eq!(bm.tail_anon_bytes(1 << 17), 0);
        assert_eq!(region.live_frame_bytes().unwrap(), live_before);
        let slabs_after_first = region.pool_slab_bytes().unwrap();

        for i in 0..50u64 {
            let va = bm
                .map_anon_any(1 << 20, 1 << 27, page, page, PageProt::Rw)
                .expect("map_any");
            bm.write_bytes(va, &[i as u8; 8]).expect("write");
            bm.unmap_range(va, page).expect("unmap");
        }
        assert_eq!(
            region.pool_slab_bytes().unwrap(),
            slabs_after_first,
            "50 map_any/unmap cycles must recycle physical frames without growing slabs"
        );
        assert_eq!(bm.tail_anon_bytes(1 << 17), 0);
    }

    #[test]
    fn unmap_region_preserves_prot_none_reservation() {
        let page = host_page_size();
        let region = Arc::new(Region::sparse_paged(1u64 << 28, page).expect("sparse_paged"));
        let bm = BytecodeMem::new_over_region(Arc::clone(&region), 17, 28, &[]).expect("bm");

        // Reserve a 4-page PROT_NONE band (e.g. a guest's SharedRegion arena).
        let gran = bm.region_page_size();
        let band_len = gran * 4;
        let band = bm
            .map_anon_any(1 << 20, 1 << 27, band_len, gran, PageProt::None)
            .expect("reserve band");

        // Alias a SharedRegion at `band` and unmap it via `unmap_region` (SharedRegion op 1).
        let sr = crate::RuntimeSharedRegion::try_new_embedder(gran, 1, MemSpaceId(0), false)
            .expect("shared region");
        let backing: Arc<dyn SharedBacking> = sr;
        bm.map_region(band, 0, gran, true, Arc::clone(&backing))
            .expect("map_region inside band");
        bm.write_bytes(band, &[0xAB; 8]).expect("write");
        bm.unmap_region(band, gran).expect("unmap_region");

        // `map_anon_any` MUST NOT allocate inside `[band, band + band_len)` because the
        // PROT_NONE reservation is still held.
        let other = bm
            .map_anon_any(1 << 20, 1 << 27, page, page, PageProt::Rw)
            .expect("map_anon_any");
        assert!(
            other < band || other >= band + band_len,
            "map_anon_any must not invade reserved band [{band:#x}, {:#x}) after unmap_region; got {other:#x}",
            band + band_len
        );
        bm.unmap_range(other, page).expect("unmap other");

        // Unreserved `map_region_any` + `unmap_region` DOES release its VA for reuse.
        let free_va = bm
            .map_region_any(1 << 20, 1 << 27, 0, gran, true, 1, backing)
            .expect("map_region_any");
        assert!(free_va < band || free_va >= band + band_len);
        bm.unmap_region(free_va, gran)
            .expect("unmap_region free_va");
        let reused = bm
            .map_anon_any(1 << 20, 1 << 27, gran, gran, PageProt::Rw)
            .expect("reuse unreserved region VA");
        assert_eq!(reused, free_va);
        bm.unmap_range(reused, gran).expect("unmap reused");

        // Explicit `unmap_range` (AddressSpace op 1) releases the reservation so `band` is reusable.
        bm.unmap_range(band, band_len).expect("release band");
        let after = bm
            .map_anon_any(1 << 20, 1 << 27, gran, gran, PageProt::Rw)
            .expect("reuse released band");
        assert_eq!(after, band);
    }

    #[test]
    fn frame_pooled_bytecode_mem_oom_returns_enomem_and_rolls_back() {
        let page = host_page_size();
        // Cap the pool at 1 slab (64 KiB) so we have `frames_per_slab` frames available (e.g. 16
        // on 4 KiB Linux, 4 on 16 KiB macOS/wasm32).
        let cap_bytes = 65536u64.max(4 * page);
        let frames_cap = cap_bytes / page;
        let region =
            Arc::new(Region::sparse_paged_capped(1u64 << 24, page, cap_bytes).expect("capped"));
        let bm = BytecodeMem::new_over_region(Arc::clone(&region), 16, 24, &[]).expect("bm");

        // Map `frames_cap - 1` pages at 1 MiB -> fits within the cap with 1 frame left.
        let fill_pages = frames_cap - 1;
        let base_va = 1u64 << 20;
        bm.map_anon(base_va, fill_pages * page, PageProt::Rw)
            .expect("fill_pages fit within slab cap");
        assert_eq!(region.live_frame_bytes(), Some(fill_pages * page));

        // Mapping 2 more pages at 2 MiB needs `frames_cap + 1` frames: must return -ENOMEM and
        // roll back the 1st frame it committed during the failed call!
        let oom_va = 2u64 << 20;
        assert_eq!(
            bm.map_anon(oom_va, 2 * page, PageProt::Rw),
            Err(errno::ENOMEM),
            "exceeding slab_cap must return -ENOMEM"
        );
        assert_eq!(
            region.live_frame_bytes(),
            Some(fill_pages * page),
            "failed map_anon must roll back newly committed frames"
        );
        assert!(
            bm.read_bytes(oom_va, &mut [0u8; 8]).is_err(),
            "rolled-back pages must remain PROT_NONE"
        );

        // `map_anon_any` exceeding the cap also returns -ENOMEM without leaking frames.
        assert_eq!(
            bm.map_anon_any(4u64 << 20, 8u64 << 20, 2 * page, page, PageProt::Rw),
            Err(errno::ENOMEM)
        );
        assert_eq!(region.live_frame_bytes(), Some(fill_pages * page));

        // `protect_range` promoting a 2-page PROT_NONE reservation past cap also fails -ENOMEM.
        let res_va = bm
            .map_anon_any(4u64 << 20, 8u64 << 20, 2 * page, page, PageProt::None)
            .expect("PROT_NONE reservation uses 0 frames");
        assert_eq!(
            bm.protect_range(res_va, 2 * page, PageProt::Rw),
            Err(errno::ENOMEM)
        );
        assert_eq!(region.live_frame_bytes(), Some(fill_pages * page));

        // Unmapping 2 pages recycles their frames so the 2-page map at `oom_va` now succeeds.
        bm.unmap_range(base_va, 2 * page).expect("unmap 2 pages");
        assert_eq!(region.live_frame_bytes(), Some((fill_pages - 2) * page));
        bm.map_anon(oom_va, 2 * page, PageProt::Rw)
            .expect("recycled frames satisfy map_anon");
        assert_eq!(region.live_frame_bytes(), Some(fill_pages * page));
        assert_eq!(region.pool_slab_bytes(), Some(cap_bytes));
    }

    /// Regression test & microbenchmark for `#2456` (362 `vm_map_any` growths of 768 KiB = 278 MiB
    /// on `BytecodeMem` across `Mapped`, `Mapped + live_pagestate`, and `Growable + live_pagestate`),
    /// plus a reuse-after-unmap zeroing pin for `commit_anon_span`.
    #[test]
    fn vm_map_any_growth_362_spans_2456() {
        use std::time::Instant;
        let page = host_page_size();
        let n_growths = 362u64;
        let chunk = 768u64 * 1024;
        let lo = 1u64 << 17;
        let hi = 1u64 << 30;

        // 1. Native `Mapped` backing (default on Unix), no live PTE table.
        let mapped_ms = {
            let bm = BytecodeMem::new(17, 30, &[]).expect("mapped");
            let t0 = Instant::now();
            for _ in 0..n_growths {
                let va = bm
                    .map_anon_any(lo, hi, chunk, page, PageProt::Rw)
                    .expect("mapped map_anon_any");
                bm.write_bytes(va, &[0x5a]).expect("touch mapped");
            }
            let elapsed = t0.elapsed().as_secs_f64() * 1e3;
            assert_eq!(bm.mapped(), lo + n_growths * chunk);
            assert!(
                bm.page_run_count() <= 4,
                "contiguous growths must coalesce into O(1) runs, got {}",
                bm.page_run_count()
            );
            elapsed
        };

        // 2. Native `Mapped` backing with live SoftMMU PTE table armed.
        let pte_ms = {
            let bm = BytecodeMem::new(17, 30, &[]).expect("mapped pte");
            let _ = bm.live_pagestate();
            let t1 = Instant::now();
            for _ in 0..n_growths {
                let va = bm
                    .map_anon_any(lo, hi, chunk, page, PageProt::Rw)
                    .expect("pte map_anon_any");
                bm.write_bytes(va, &[0x5a]).expect("touch pte");
            }
            let elapsed = t1.elapsed().as_secs_f64() * 1e3;
            assert_eq!(bm.mapped(), lo + n_growths * chunk);
            assert!(bm.page_run_count() <= 4);
            elapsed
        };

        // 3. `Growable` backing (browser/heap style) with live SoftMMU PTE table armed.
        let grow_ms = {
            let g_region = Arc::new(Region::growable(1 << 17, page).expect("growable"));
            let bm = BytecodeMem::new_over_region(g_region, 17, 30, &[]).expect("growable bm");
            let _ = bm.live_pagestate();
            let t2 = Instant::now();
            let mut last_va = 0u64;
            for _ in 0..n_growths {
                let va = bm
                    .map_anon_any(lo, hi, chunk, page, PageProt::Rw)
                    .expect("growable map_anon_any");
                bm.write_bytes(va, &[0x5a]).expect("touch growable");
                last_va = va;
            }
            let elapsed = t2.elapsed().as_secs_f64() * 1e3;
            assert_eq!(bm.mapped(), lo + n_growths * chunk);
            assert!(bm.page_run_count() <= 4);
            // Reuse-after-unmap pin: a span below `prev_len` (and one straddling `prev_len`)
            // MUST be zeroed cleanly even though `commit_anon_span` skips re-zeroing freshly
            // grown tails.
            bm.unmap_range(last_va, chunk).expect("unmap last span");
            let remapped = bm
                .map_anon_any(lo, hi, chunk + page, page, PageProt::Rw)
                .expect("remap straddling prev_len");
            assert_eq!(remapped, last_va);
            let mut b = [0xffu8; 1];
            bm.read_bytes(remapped, &mut b).expect("read remapped");
            assert_eq!(b[0], 0, "reused Growable prefix must be zeroed");
            elapsed
        };

        eprintln!(
            "#2456 362x768KiB map_anon_any: mapped={mapped_ms:.2}ms ({:.1}us/op), mapped+pte={pte_ms:.2}ms ({:.1}us/op), growable+pte={grow_ms:.2}ms ({:.1}us/op)",
            mapped_ms * 1e3 / n_growths as f64,
            pte_ms * 1e3 / n_growths as f64,
            grow_ms * 1e3 / n_growths as f64,
        );
    }
}
