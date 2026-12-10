//! Safe [`GuestMem`] implementation for `Engine::Bytecode` (`#3200` / `#3191`).
//!
//! Wraps [`temen_mem::Region`] (lazy `mmap` on unix, lock-free `Sparse`/`Paged` on wasm/windows)
//! with dynamic `mapped` length tracking, per-page [`PageProt`] permissions, and §13
//! `SharedRegion` page aliases ([`BackedPage`]) so `Engine::Bytecode` and `Engine::Cranelift`
//! expose the exact same [`GuestMem`] contract to capabilities and embedders
//! (`#![forbid(unsafe_code)]`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use temen_bytecode::compile::InitialData;
use temen_bytecode::{BackedPage, MemView};
use temen_ir::durable_abi::ShadowArena;
use temen_ir::errno;
use temen_kernel::{BackedRun, GuestMem, MemSpaceId, PageProt, PageRun, SharedBacking, Trap};
use temen_mask::Window;
use temen_mem::{host_page_size, host_region_granularity, Region};

struct MemState {
    prots: Vec<PageProt>,
    backed: BTreeMap<u64, BackedPage>,
    shadow: Option<ShadowArena>,
    /// True when every page in `[null_guard, mapped)` is `PageProt::Rw` (so `MemView` can omit
    /// per-access `page_prots` checks when not demand-paged).
    all_rw_above_guard: bool,
}

impl MemState {
    fn compute_all_rw(prots: &[PageProt], null_guard: u64, mapped: u64, page_size: u64) -> bool {
        let first_pg = (null_guard / page_size) as usize;
        let total_pgs = mapped.div_ceil(page_size) as usize;
        first_pg <= total_pgs
            && prots.len() >= total_pgs
            && prots[first_pg..total_pgs]
                .iter()
                .all(|&p| p == PageProt::Rw)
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
    /// `map_region`/`supply_page`/`restore_from`), so browser wasm-JIT caches its page-state table.
    map_version: AtomicU64,
    state: RwLock<MemState>,
    null_guard: u64,
    /// §2.2 demand-paged declared window byte limit (`0` when not demand-paged).
    demand_limit: AtomicU64,
}

fn validate_page_range(
    off: u64,
    len: u64,
    reserved: u64,
    null_guard: u64,
    page: u64,
    shadow: Option<ShadowArena>,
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
    if let Some(sh) = shadow {
        if sh.fences(first, last, page) {
            return Err(errno::EINVAL);
        }
    }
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
            Region::sparse(reserved_bytes).unwrap_or_else(|| Region::new(reserved_bytes, page))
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
        let mut prots = vec![PageProt::Rw; npages];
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
                    let first_pg = (aligned_off / page) as usize;
                    let last_pg = (aligned_end / page) as usize;
                    for p in prots.iter_mut().take(last_pg.min(npages)).skip(first_pg) {
                        *p = PageProt::Ro;
                    }
                }
            }
        }

        // Invariant 13 (#1094): guard [0, POWERBOX_NULL_GUARD) when the window is at least that
        // large.
        let guard = temen_ir::module_null_guard();
        let null_guard = if guard > 0 && guard <= initial_bytes {
            let guard_pages = (guard / page) as usize;
            for p in prots.iter_mut().take(guard_pages.min(npages)) {
                *p = PageProt::None;
            }
            guard
        } else {
            0
        };

        if let Some(entries) = initial_page_map {
            for &(off, kind) in entries {
                if !off.is_multiple_of(page) || off >= reserved_bytes {
                    continue;
                }
                let pg = (off / page) as usize;
                let prot = match kind {
                    0 => PageProt::Ro,
                    1 => PageProt::Rw,
                    2 => PageProt::None,
                    _ => continue,
                };
                if pg >= prots.len() {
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
                    prots.resize(pg + 1, PageProt::None);
                    mapped_bytes = mapped_bytes.max(needed);
                }
                prots[pg] = prot;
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
            state: RwLock::new(MemState {
                prots,
                backed: BTreeMap::new(),
                shadow: None,
                all_rw_above_guard,
            }),
            null_guard,
            demand_limit: AtomicU64::new(0),
        }))
    }

    /// Deep-copy anonymous pages and preserve §13 `SharedRegion` aliases for `fork()` (`#3202`).
    /// Zero anonymous pages stay unallocated in the new sparse `Region`.
    pub fn clone_snapshot(&self) -> Arc<BytecodeMem> {
        let page = self.page_size;
        let mapped = self.mapped();
        let new_region = Arc::new(if mapped > (1u64 << 26) {
            Region::sparse(self.reserved).unwrap_or_else(|| Region::new(self.reserved, page))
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
        for (idx, &prot) in st.prots.iter().enumerate() {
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
            state: RwLock::new(MemState {
                prots: st.prots.clone(),
                backed: st.backed.clone(),
                shadow: st.shadow,
                all_rw_above_guard: st.all_rw_above_guard,
            }),
            null_guard: self.null_guard,
            demand_limit: AtomicU64::new(self.demand_limit.load(Ordering::Acquire)),
        })
    }

    /// Restore this window's mapped extent, page protections, backed aliases, and non-zero bytes
    /// in-place from a previously captured [`Self::clone_snapshot`] (debugger rollback).
    pub fn restore_from(&self, snap: &BytecodeMem) {
        let page = self.page_size;
        let old_mapped = self.mapped();
        let snap_mapped = snap.mapped();
        let snap_st = snap.state.read().unwrap_or_else(|e| e.into_inner());
        let snap_prots = snap_st.prots.clone();
        let snap_backed = snap_st.backed.clone();
        let snap_shadow = snap_st.shadow;
        drop(snap_st);

        let max_pages = old_mapped.max(snap_mapped).div_ceil(page);
        let zeros = vec![0u8; page as usize];
        let mut buf = vec![0u8; page as usize];
        for idx in 0..max_pages {
            let off = idx * page;
            if off < snap_mapped {
                let len = (snap_mapped - off).min(page) as usize;
                let prot = snap_prots
                    .get(idx as usize)
                    .copied()
                    .unwrap_or(PageProt::Rw);
                if prot != PageProt::None && !snap_backed.contains_key(&idx) {
                    if snap.region.is_unallocated_at(off) {
                        if !self.region.is_unallocated_at(off) {
                            self.region.write_from(off, &zeros[..len]);
                        }
                    } else {
                        snap.region.read_into(off, &mut buf[..len]);
                        self.region.write_from(off, &buf[..len]);
                    }
                } else if !self.region.is_unallocated_at(off) && off >= self.null_guard {
                    self.region.write_from(off, &zeros[..len]);
                }
            } else if off < old_mapped && !self.region.is_unallocated_at(off) {
                let len = (old_mapped - off).min(page) as usize;
                self.region.write_from(off, &zeros[..len]);
            }
        }
        self.mapped.store(snap_mapped, Ordering::Release);
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.prots = snap_prots;
        st.backed = snap_backed;
        st.shadow = snap_shadow;
        st.recompute_all_rw(self.null_guard, snap_mapped, page);
        self.map_version.fetch_add(1, Ordering::Release);
    }

    /// Snapshot the current bytes of every `SharedBacking`-aliased page so debugger rollback can
    /// restore §13 shared-region writes alongside anonymous window pages.
    pub fn snapshot_backed_bytes(&self) -> Vec<(Arc<dyn SharedBacking>, u64, Vec<u8>)> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let page = self.page_size as usize;
        let mut out = Vec::with_capacity(st.backed.len());
        for bp in st.backed.values() {
            let mut buf = vec![0u8; page];
            bp.backing.read_into(bp.region_off, &mut buf);
            if buf.iter().any(|&b| b != 0) {
                out.push((Arc::clone(&bp.backing), bp.region_off, buf));
            } else {
                out.push((Arc::clone(&bp.backing), bp.region_off, Vec::new()));
            }
        }
        out
    }

    /// Restore previously captured `SharedBacking`-aliased page contents (debugger rollback).
    pub fn restore_backed_bytes(&self, backed: &[(Arc<dyn SharedBacking>, u64, Vec<u8>)]) {
        let zeros = vec![0u8; self.page_size as usize];
        for (backing, off, data) in backed {
            if data.is_empty() {
                backing.write_from(*off, &zeros);
            } else {
                backing.write_from(*off, data);
            }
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
                bp.backing
                    .read_into(bp.region_off + pg_off, &mut out[dst_off..dst_off + chunk]);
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

    /// True if this window's backing is addressable as one contiguous flat byte span (required by
    /// browser wasm-JIT emitted code: either raw pointer in host linear memory or a `Region::Foreign`).
    #[inline]
    pub fn one_span(&self) -> bool {
        self.region.raw_base().is_some() || self.region.foreign_id().is_some()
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
        for (pg, &prot) in st.prots.iter().enumerate() {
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

    /// Monotonic page-map mutation counter for browser wasm-JIT page-state table caching.
    #[inline]
    pub fn map_version(&self) -> u64 {
        self.map_version.load(Ordering::Acquire)
    }

    /// Page-map snapshot `(page_size, declared_mapped, reserved, entries)` matching
    /// `build_pagestate_table` (`0 = Ro`, `1 = Rw`, `2 = Unmapped`, `3 = Backed`).
    pub fn map_info(&self) -> (u64, u64, u64, Vec<(u64, u8)>) {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let page = self.page_size;
        let init_pages = self.initial_mapped.div_ceil(page) as usize;
        let mut entries = Vec::new();
        for (pg, &prot) in st.prots.iter().enumerate() {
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

    /// Restore a previously captured window image's page protections and mapped extent in-place
    /// (for reactor moments). Grows a growable backing if needed; refuses if the window is too
    /// small or `entries` contains a `Backed` alias (`kind == 3`).
    pub fn restore_page_map(&self, mapped_bytes: u64, entries: &[(u64, u8)]) -> bool {
        let page = self.page_size;
        if mapped_bytes > self.reserved {
            return false;
        }
        let mut top = mapped_bytes.max(self.initial_mapped);
        for &(off, kind) in entries {
            if kind == 3 {
                return false;
            }
            if !off.is_multiple_of(page) || off >= self.reserved {
                return false;
            }
            if kind != 2 {
                top = top.max(off.saturating_add(page));
            }
        }
        if top > self.region.len() && (!self.region.can_grow() || !self.region.grow_to(top)) {
            return false;
        }
        let init_pages = self.initial_mapped.div_ceil(page) as usize;
        let total_pages = top.div_ceil(page) as usize;
        let mut prots = vec![PageProt::None; total_pages];
        for p in prots.iter_mut().take(init_pages.min(total_pages)) {
            *p = PageProt::Rw;
        }
        for &(off, kind) in entries {
            let pg = (off / page) as usize;
            if pg < prots.len() {
                prots[pg] = match kind {
                    0 => PageProt::Ro,
                    1 => PageProt::Rw,
                    _ => PageProt::None,
                };
            }
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.prots = prots;
        st.backed.clear();
        st.recompute_all_rw(self.null_guard, top, page);
        self.mapped.store(top, Ordering::Release);
        self.map_version.fetch_add(1, Ordering::Release);
        true
    }

    /// §2.2 / #2164 / #2438: switch this window into demand-paged mode before launching a paged
    /// child. Marks every page in `[0, mapped)` as `PageProt::None` except pages fenced by the
    /// declared shadow arena (`ShadowArena::fences`), and sets `demand_limit = mapped`.
    pub fn enable_demand_paging(&self) {
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let initial_bytes = self.mapped();
        let page = self.page_size;
        let npages = initial_bytes.div_ceil(page) as usize;
        let shadow = st.shadow;
        st.prots.resize(npages, PageProt::None);
        for (pg, p) in st.prots.iter_mut().take(npages).enumerate() {
            if !shadow.is_some_and(|sh| sh.fences(pg as u64, pg as u64, page)) {
                *p = PageProt::None;
            }
        }
        st.all_rw_above_guard = false;
        self.demand_limit.store(initial_bytes, Ordering::Release);
        self.map_version.fetch_add(1, Ordering::Release);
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
        if st.prots.get(pg).copied() != Some(PageProt::None) {
            return true;
        }
        self.region.write_from(page_base, bytes);
        st.prots[pg] = PageProt::Rw;
        st.recompute_all_rw(self.null_guard, self.mapped(), page);
        self.map_version.fetch_add(1, Ordering::Release);
        true
    }

    /// Release all `SharedBacking` references held by aliased pages on domain teardown.
    pub fn clear_backed(&self) {
        self.state
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .backed
            .clear();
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
        let view = MemView {
            region: Some(self.region.as_ref()),
            window: Some(Window::with_mapped(self.reserved_log2, mapped)),
            readonly_ranges: &[],
            page_prots,
            null_guard: self.null_guard,
            page_size: self.page_size,
            backed_pages: (!st.backed.is_empty()).then_some(&st.backed),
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
        if matches!(
            st.prots.get(pg as usize).copied().unwrap_or(PageProt::None),
            PageProt::None
        ) {
            return None;
        }
        if let Some(bp) = st.backed.get(&pg) {
            return Some(
                bp.backing
                    .atomic_load(bp.region_off + addr % self.page_size, width as u32),
            );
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
        self.check_span_prots(&st.prots, offset, out.len() as u64, false)?;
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
                bp.backing
                    .read_into(bp.region_off + pg_off, &mut out[done..done + chunk]);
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
        self.check_span_prots(&st.prots, offset, src.len() as u64, true)?;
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
                bp.backing
                    .write_from(bp.region_off + pg_off, &src[done..done + chunk]);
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
        for pg in first..last {
            if let Some(slot) = st.prots.get_mut(pg) {
                *slot = prot;
            }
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
        if self.region.can_grow() && rounded > self.region.len() && !self.region.grow_to(rounded) {
            return Err(Trap::MemoryFault);
        }
        let target_pages = (rounded / page) as usize;
        if target_pages > st.prots.len() {
            st.prots.resize(target_pages, PageProt::Rw);
        }
        st.recompute_all_rw(self.null_guard, rounded, page);
        self.mapped.store(rounded, Ordering::Release);
        Ok(old)
    }

    fn page_runs(&self) -> Vec<PageRun> {
        let page = self.page_size;
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut runs: Vec<PageRun> = Vec::new();
        for (i, &prot) in st.prots.iter().enumerate() {
            let start = (i as u64) * page;
            if let Some(last) = runs.last_mut() {
                if last.prot == prot {
                    last.len += page;
                    continue;
                }
            }
            runs.push(PageRun {
                start,
                len: page,
                prot,
            });
        }
        runs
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
        let page = self.page_size;
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let (first, last, rounded_end) =
            validate_page_range(offset, len, self.reserved, self.null_guard, page, st.shadow)?;
        for pg in first..=last {
            if st.backed.contains_key(&pg) {
                return Err(errno::EEXIST);
            }
        }
        let span_len = (last - first + 1) * page;
        if prot == PageProt::None {
            let cur_mapped = self.mapped().min(self.region.len());
            let zero_end = rounded_end.min(cur_mapped);
            if zero_end > offset {
                self.region.zero(offset, zero_end - offset);
            }
            let lim = (st.prots.len() as u64).min(last + 1);
            for pg in first..lim {
                st.prots[pg as usize] = PageProt::None;
            }
            st.recompute_all_rw(self.null_guard, self.mapped(), page);
            return Ok(());
        }
        if self.region.can_grow()
            && rounded_end > self.region.len()
            && !self.region.grow_to(rounded_end)
        {
            return Err(errno::ENOMEM);
        }
        let target_pages = (rounded_end / page) as usize;
        if target_pages > st.prots.len() {
            st.prots.resize(target_pages, PageProt::None);
        }
        self.region.zero(offset, span_len);
        for pg in first..=last {
            st.prots[pg as usize] = prot;
        }
        let old = self.mapped();
        let new_mapped = if rounded_end > old {
            self.mapped.store(rounded_end, Ordering::Release);
            rounded_end
        } else {
            old
        };
        st.recompute_all_rw(self.null_guard, new_mapped, page);
        self.map_version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn unmap_range(&self, offset: u64, len: u64) -> Result<(), i64> {
        let page = self.page_size;
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let (first, last, rounded_end) =
            validate_page_range(offset, len, self.reserved, self.null_guard, page, st.shadow)?;
        let cur_mapped = self.mapped().min(self.region.len());
        for pg in first..=last {
            let was_backed = st.backed.remove(&pg).is_some();
            let pg_off = pg * page;
            if !was_backed && pg_off < cur_mapped {
                let zlen = (cur_mapped - pg_off).min(page);
                self.region.zero(pg_off, zlen);
            }
            if (pg as usize) < st.prots.len() {
                st.prots[pg as usize] = PageProt::None;
            }
        }
        let _ = rounded_end;
        st.recompute_all_rw(self.null_guard, self.mapped(), page);
        self.map_version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn tail_anon_bytes(&self, declared: u64) -> u64 {
        if self.region.can_grow() {
            return self.region.len().saturating_sub(declared);
        }
        let page = self.page_size;
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let first_tail = declared.div_ceil(page) as usize;
        if first_tail >= st.prots.len() {
            return 0;
        }
        let mut pages = 0u64;
        for (pg, &prot) in st.prots.iter().enumerate().skip(first_tail) {
            if prot != PageProt::None && !st.backed.contains_key(&(pg as u64)) {
                pages += 1;
            }
        }
        pages * page
    }

    fn tail_unheld_bytes(&self, declared: u64, offset: u64, len: u64) -> u64 {
        if len == 0 {
            return 0;
        }
        let page = self.page_size;
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let Ok((first, last, rounded_end)) =
            validate_page_range(offset, len, self.reserved, self.null_guard, page, st.shadow)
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
            let prot = st.prots.get(pg as usize).copied().unwrap_or(PageProt::None);
            if prot == PageProt::None {
                pages += 1;
            }
        }
        pages * page
    }

    fn protect_range(&self, offset: u64, len: u64, prot: PageProt) -> Result<(), i64> {
        let page = self.page_size;
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let (first, last, rounded_end) =
            validate_page_range(offset, len, self.reserved, self.null_guard, page, st.shadow)?;
        if prot == PageProt::Rw {
            for pg in first..=last {
                if st.backed.get(&pg).is_some_and(|bp| !bp.max_writable) {
                    return Err(errno::EACCES);
                }
            }
        }
        if prot != PageProt::None {
            if self.region.can_grow()
                && rounded_end > self.region.len()
                && !self.region.grow_to(rounded_end)
            {
                return Err(errno::ENOMEM);
            }
            let target_pages = (rounded_end / page) as usize;
            if target_pages > st.prots.len() {
                st.prots.resize(target_pages, PageProt::None);
            }
            let old = self.mapped();
            if rounded_end > old {
                self.mapped.store(rounded_end, Ordering::Release);
            }
        }
        for pg in first..=last {
            if (pg as usize) < st.prots.len() {
                st.prots[pg as usize] = prot;
            }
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
        let (first, last, rounded_end) = validate_page_range(
            win_off,
            len,
            self.reserved,
            self.null_guard,
            page,
            st.shadow,
        )?;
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
        let target_pages = (rounded_end / page) as usize;
        if target_pages > st.prots.len() {
            st.prots.resize(target_pages, PageProt::None);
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
            st.prots[pg as usize] = prot;
        }
        let new_mapped = if rounded_end > cur_mapped {
            self.mapped.store(rounded_end, Ordering::Release);
            rounded_end
        } else {
            cur_mapped
        };
        st.recompute_all_rw(self.null_guard, new_mapped, page);
        self.map_version.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn maps_region(&self, region_id: u64) -> bool {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        st.backed
            .values()
            .any(|bp| bp.backing.region_id() == region_id)
    }

    fn backed_runs(&self) -> Vec<BackedRun> {
        let page = self.page_size;
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        let mut runs: Vec<BackedRun> = Vec::new();
        for (&pg, bp) in &st.backed {
            let win_start = pg * page;
            let rid = bp.backing.region_id();
            if let Some(last) = runs.last_mut() {
                if last.win_start + last.len == win_start
                    && last.region_id == rid
                    && last.region_off + last.len == bp.region_off
                    && last.writable == bp.writable
                {
                    last.len += page;
                    continue;
                }
            }
            runs.push(BackedRun {
                win_start,
                len: page,
                region_id: rid,
                region_off: bp.region_off,
                writable: bp.writable,
            });
        }
        runs
    }

    fn set_shadow_arena(&self, shadow: Option<ShadowArena>) {
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.shadow = shadow;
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
