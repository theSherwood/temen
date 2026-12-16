//! Engine-agnostic safe linear-memory interface ([`GuestMem`]) and internal process-wide host
//! resource caps ([`HostMemCaps`]) (`#3187` §7 / `#3200`).
//!
//! `temen-kernel` stays `#![forbid(unsafe_code)]`:
//! - `temen-runtime`'s `Engine::Bytecode` implements [`GuestMem`] over `temen_mem::Region` + a
//!   safe per-page protection map.
//! - `temen-jit::kernel_engine::KernelMemory` implements [`GuestMem`] over hardware `GuestWindow`
//!   + `mem::try_access` / `mprotect`.
//! - Capabilities (`CapHandler`) read, write, protect, grow, and snapshot guest memory uniformly
//!   across every engine through `&dyn GuestMem` with zero `unsafe` in `temen-runtime`.

use crate::sync::{AtomicU64, Ordering};
use crate::{MemSpaceId, Trap};
use std::sync::Arc as StdArc;

/// Effective access protection for a guest page range.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PageProt {
    /// Inaccessible (NULL guard or explicitly unmapped).
    None,
    /// Read-only (const data segment or `Memory.protect(RO)`).
    Ro,
    /// Read-write (normal backed linear memory).
    Rw,
}

/// Contiguous run of guest pages sharing one protection (used by `GuestMem::page_runs` and
/// Stage 2d uniform durable snapshots, closing `#2628`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PageRun {
    pub start: u64,
    pub len: u64,
    pub prot: PageProt,
}

/// Contiguous span of guest window pages aliased to a §13 `SharedRegion` (for durable R4
/// co-snapshots and cross-domain aliasing inspection).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BackedRun {
    pub win_start: u64,
    pub len: u64,
    pub region_id: u64,
    pub region_off: u64,
    pub writable: bool,
}

/// Maximum number of disjoint uncommitted `PROT_NONE` virtual-address reservations per domain
/// (`#3443`, `#3444`; DoS guard for both live tracking and snapshot decoding).
pub const MAX_VA_RESERVATIONS: usize = 4096;

/// Half-open page-aligned virtual-address reservation `[start, start + len)` created via
/// `AddressSpace::map_any(..., PageProt::None)` (`#3443`).
///
/// Reserves virtual address space at zero `Budget.mem` cost until pages within it are committed
/// via `vm_protect` / `vm_map`, and prevents any other allocator's `map_any` or `SharedRegion`
/// placement from colliding with the reserved span until `vm_unmap` releases it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VaReservation {
    pub start: u64,
    pub len: u64,
}

/// True if `[start, end)` overlaps any sorted, disjoint interval in `res`.
pub fn va_reservation_overlaps(res: &[VaReservation], start: u64, end: u64) -> bool {
    if start >= end {
        return false;
    }
    let idx = res.partition_point(|r| r.start.saturating_add(r.len) <= start);
    res.get(idx).is_some_and(|r| r.start < end)
}

/// Insert a disjoint, page-aligned reservation `[start, start + len)` into a sorted reservation
/// list, coalescing adjacent intervals and enforcing `max` disjoint entries.
pub fn va_reservation_insert(
    res: &mut Vec<VaReservation>,
    start: u64,
    len: u64,
    max: usize,
) -> Result<(), i64> {
    if len == 0 {
        return Err(temen_ir::errno::EINVAL);
    }
    let end = start.checked_add(len).ok_or(temen_ir::errno::EINVAL)?;
    let idx = res.partition_point(|r| r.start < start);
    if idx > 0 {
        let prev = res[idx - 1];
        if prev.start.saturating_add(prev.len) > start {
            return Err(temen_ir::errno::EEXIST);
        }
    }
    if let Some(next) = res.get(idx) {
        if next.start < end {
            return Err(temen_ir::errno::EEXIST);
        }
    }
    let merge_prev = idx > 0 && res[idx - 1].start.saturating_add(res[idx - 1].len) == start;
    let merge_next = res.get(idx).is_some_and(|next| end == next.start);
    match (merge_prev, merge_next) {
        (true, true) => {
            let next_len = res[idx].len;
            res[idx - 1].len = res[idx - 1]
                .len
                .saturating_add(len)
                .saturating_add(next_len);
            res.remove(idx);
        }
        (true, false) => {
            res[idx - 1].len = res[idx - 1].len.saturating_add(len);
        }
        (false, true) => {
            res[idx].start = start;
            res[idx].len = res[idx].len.saturating_add(len);
        }
        (false, false) => {
            if res.len() >= max {
                return Err(temen_ir::errno::ENOMEM);
            }
            res.insert(idx, VaReservation { start, len });
        }
    }
    Ok(())
}

/// Remove `[start, start + len)` from a sorted reservation list, trimming or splitting any
/// overlapping intervals.
pub fn va_reservation_remove(res: &mut Vec<VaReservation>, start: u64, len: u64) {
    if len == 0 || res.is_empty() {
        return;
    }
    let end = start.saturating_add(len);
    let mut i = res.partition_point(|r| r.start.saturating_add(r.len) <= start);
    while i < res.len() {
        let r = res[i];
        if r.start >= end {
            break;
        }
        let r_end = r.start.saturating_add(r.len);
        if start <= r.start && r_end <= end {
            res.remove(i);
        } else if r.start < start && end < r_end {
            res[i].len = start - r.start;
            res.insert(
                i + 1,
                VaReservation {
                    start: end,
                    len: r_end - end,
                },
            );
            break;
        } else if start <= r.start {
            res[i].start = end;
            res[i].len = r_end - end;
            break;
        } else {
            res[i].len = start - r.start;
            i += 1;
        }
    }
}

/// Deterministic low-address first-fit search for a free, non-overlapping VA span of `len` bytes
/// (rounded up to `page`) aligned to `align` inside `[search_lo, search_hi)` (`#3443`).
///
/// A page `pg` is occupied if `prots[pg] != PageProt::None`, `is_backed(pg)` is true, or its
/// byte span overlaps any active [`VaReservation`]. Skips reservations and trailing unmapped tail
/// pages in O(1).
#[allow(clippy::too_many_arguments)]
pub fn find_free_va_range<F>(
    prots: &[PageProt],
    is_backed: F,
    max_backed_pg: Option<u64>,
    reservations: &[VaReservation],
    search_lo: u64,
    search_hi: u64,
    len: u64,
    align: u64,
    page: u64,
) -> Option<u64>
where
    F: Fn(u64) -> bool,
{
    if len == 0 || !page.is_power_of_two() || !align.is_power_of_two() || align < page {
        return None;
    }
    let span = len.checked_add(page - 1)? & !(page - 1);
    if span == 0 || search_lo >= search_hi {
        return None;
    }
    let align_up = |v: u64| -> Option<u64> { v.checked_add(align - 1).map(|x| x & !(align - 1)) };
    let occupied_hi_pg = (prots.len() as u64).max(max_backed_pg.map_or(0, |m| m.saturating_add(1)));
    let mut cur = align_up(search_lo)?;
    while let Some(end) = cur.checked_add(span) {
        if end > search_hi {
            return None;
        }
        // O(1) skip past any overlapping uncommitted VA reservation.
        let r_idx = reservations.partition_point(|r| r.start.saturating_add(r.len) <= cur);
        if let Some(r) = reservations.get(r_idx) {
            if r.start < end {
                cur = align_up(r.start.checked_add(r.len)?)?;
                continue;
            }
        }
        let pg_first = cur / page;
        let pg_end = (end / page).min(occupied_hi_pg);
        let mut hit = None;
        for pg in pg_first..pg_end {
            let prot_occ = prots.get(pg as usize).is_some_and(|&p| p != PageProt::None);
            if prot_occ || is_backed(pg) {
                hit = Some(pg);
                break;
            }
        }
        if let Some(pg) = hit {
            let next_byte = pg.checked_add(1)?.checked_mul(page)?;
            cur = align_up(next_byte)?;
            continue;
        }
        return Some(cur);
    }
    None
}

/// Safe, engine-agnostic handle to a §13 `SharedRegion` backing store (`#![forbid(unsafe_code)]`).
///
/// Implemented in `temen-runtime` over `temen_mem::SharedMem` so `Engine::Bytecode` aliases it
/// via safe byte/atomic methods while `Engine::Cranelift` aliases `os_fd()` / `os_section()`
/// directly into hardware `GuestWindow` pages.
pub trait SharedBacking: Send + Sync {
    /// Runtime-unique monotonic identifier of this shared region.
    fn region_id(&self) -> u64;

    /// Canonical [`MemSpaceId`] keying `WaitKey::Futex` across every aliased mapping of this region.
    fn mem_space(&self) -> MemSpaceId;

    /// Logical byte length of the region.
    fn len(&self) -> u64;

    /// Returns `true` if `len() == 0`.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True if host actors outside the VM (e.g. a host file mapping) may mutate bytes concurrently,
    /// disqualifying the region from R4 durable co-snapshots and `seal_write()`.
    fn outside_writers(&self) -> bool {
        false
    }

    /// Atomically check that this backing is not write-sealed and reserve `pages` active writable
    /// page-mapping leases (`#3272`, `F_SEAL_WRITE`). Returns `Err(errno::EACCES)` if sealed.
    fn retain_write_mapping_pages(&self, _pages: u64) -> Result<(), i64> {
        Ok(())
    }

    /// Increment active writable page-mapping leases when duplicating an already-live writable
    /// mapping (e.g. fork twin or rollback snapshot).
    fn retain_write_mapping_pages_unchecked(&self, _pages: u64) {}

    /// Release `pages` active writable page-mapping leases when writable pages are unmapped or
    /// dropped.
    fn release_write_mapping_pages(&self, _pages: u64) {}

    /// Copy `out.len()` bytes starting at `off` into `out` (out-of-bounds tail reads zero).
    fn read_into(&self, off: u64, out: &mut [u8]);

    /// Copy `src` starting at `off` into the region (out-of-bounds tail ignored).
    fn write_from(&self, off: u64, src: &[u8]);

    /// SeqCst atomic load of `width` (1, 2, 4, or 8) bytes at aligned `off`.
    fn atomic_load(&self, off: u64, width: u32) -> u64;

    /// SeqCst atomic store of `width` (1, 2, 4, or 8) bytes at aligned `off`.
    fn atomic_store(&self, off: u64, width: u32, val: u64);

    /// SeqCst atomic RMW returning the previous value (`op`: 0=Add, 1=Sub, 2=And, 3=Or, 4=Xor, 5=Xchg).
    fn atomic_rmw(&self, off: u64, width: u32, op: u8, val: u64) -> u64;

    /// SeqCst atomic compare-exchange returning the previous value.
    fn atomic_cmpxchg(&self, off: u64, width: u32, expected: u64, replacement: u64) -> u64;

    /// Unix `memfd`/`shm` fd for hardware `MAP_SHARED | MAP_FIXED` aliasing (`None` on non-Unix).
    fn os_fd(&self) -> Option<i32> {
        None
    }

    /// Windows section `HANDLE` for hardware `MapViewOfFile3` aliasing (`None` on non-Windows).
    fn os_section(&self) -> Option<isize> {
        None
    }

    /// Page-aligned 32-bit linear-memory physical address for page offset `off` when this backing
    /// lives in the same 32-bit linear address space (`wasm32` engine memory). Used by SoftMMU
    /// PTE construction for zero-copy `SharedRegion` aliasing and `repeat=2` circular queues.
    fn ensure_page_phys_u32(&self, _off: u64) -> Option<u32> {
        None
    }

    /// Snapshot the full logical contents `[0, len)` into a byte buffer.
    fn snapshot_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.len() as usize];
        if !out.is_empty() {
            self.read_into(0, &mut out);
        }
        out
    }
}

/// Safe, engine-agnostic interface to a domain's linear memory window.
pub trait GuestMem: Send + Sync {
    /// Current backed/mapped byte extent (`[0, window_size)`).
    fn window_size(&self) -> u64;

    /// Virtual reservation ceiling (`>= window_size`).
    fn reserved_size(&self) -> u64;

    /// Protection / growth granularity in bytes (power of two, typically 4096 or 16384).
    fn page_size(&self) -> u64;

    /// Shared-region mapping alignment granularity in bytes (`page_size()` on Unix/wasm,
    /// 64 KiB `dwAllocationGranularity` on Windows).
    fn region_page_size(&self) -> u64 {
        self.page_size()
    }

    /// Copy `out.len()` guest bytes starting at `offset` into `out`.
    /// Traps `MemoryFault` if out of bounds, unmapped, or inside the NULL guard.
    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), Trap>;

    /// Copy `len` guest bytes starting at `offset` into a newly allocated `Vec<u8>`.
    ///
    /// Rejects ranges outside `[0, reserved_size())` up front and reads in 64 KiB chunks so an
    /// unmapped or huge guest-supplied length (`1 << 40`, or an unmapped hole inside a 4 GiB
    /// reservation) faults before the host allocates `len` bytes.
    fn read_vec(&self, offset: u64, len: u64) -> Result<Vec<u8>, Trap> {
        const CHUNK: usize = 64 * 1024;
        let end = offset.checked_add(len).ok_or(Trap::MemoryFault)?;
        if end > self.reserved_size() {
            return Err(Trap::MemoryFault);
        }
        let total = usize::try_from(len).map_err(|_| Trap::MemoryFault)?;
        if total <= CHUNK {
            let mut buf = vec![0u8; total];
            self.read_bytes(offset, &mut buf)?;
            return Ok(buf);
        }
        let mut out = Vec::new();
        let mut scratch = vec![0u8; CHUNK];
        let mut done = 0usize;
        while done < total {
            let take = (total - done).min(CHUNK);
            self.read_bytes(offset + done as u64, &mut scratch[..take])?;
            out.extend_from_slice(&scratch[..take]);
            done += take;
        }
        Ok(out)
    }

    /// Copy `src` into guest memory starting at `offset`.
    /// Traps `MemoryFault` if out of bounds, unmapped, read-only, or inside the NULL guard.
    fn write_bytes(&self, offset: u64, src: &[u8]) -> Result<(), Trap>;

    /// Change access protection of `[offset, offset + len)` (must be page-aligned and within
    /// `[0, window_size)`).
    fn protect(&self, offset: u64, len: u64, prot: PageProt) -> Result<(), Trap>;

    /// Grow the backed linear-memory extent to at least `new_size` (rounded up to `page_size`,
    /// bounded by `reserved_size`). Returns the previous `window_size()`.
    fn grow(&self, new_size: u64) -> Result<u64, Trap>;

    /// Describe the current protection layout of `[0, window_size)` as contiguous [`PageRun`]s.
    fn page_runs(&self) -> Vec<PageRun>;

    /// Resolve a guest linear address to its canonical `(MemSpaceId, offset)` futex identity:
    /// if the page at `addr` is aliased to a §13 `SharedRegion`, returns `(region.mem_space(),
    /// region_off + addr % page_size)`; otherwise returns `(default_space, addr)`.
    fn futex_key(&self, addr: u64, default_space: MemSpaceId) -> (MemSpaceId, u64) {
        (default_space, addr)
    }

    /// `AddressSpace` op 0 (`map`): sparsely commit & zero-fill anonymous pages over
    /// `[offset, offset + len)` (rounded up to whole pages) with `prot`, rejecting `-EEXIST`
    /// over any `SharedRegion`-aliased page and enforcing NULL-guard fences.
    /// Returns `Ok(())` or a negative errno (`-EINVAL`, `-EEXIST`, `-ENOMEM`).
    fn map_anon(&self, _offset: u64, _len: u64, _prot: PageProt) -> Result<(), i64> {
        Err(temen_ir::errno::EINVAL)
    }

    /// Exclusive variant of [`GuestMem::map_anon`] (`PROT_EXCL = 0x10`): rejects `-EEXIST` if any
    /// page in `[offset, offset + len)` is already mapped (private anon or `SharedRegion`) or
    /// overlaps an active uncommitted [`VaReservation`].
    fn map_anon_excl(&self, _offset: u64, _len: u64, _prot: PageProt) -> Result<(), i64> {
        Err(temen_ir::errno::EINVAL)
    }

    /// Non-mutating low-address first-fit query for a free, non-overlapping VA span of `len` bytes
    /// aligned to `align` (`0` = page size) within `[search_lo, search_hi)`.
    fn find_free_va(
        &self,
        _search_lo: u64,
        _search_hi: u64,
        _len: u64,
        _align: u64,
    ) -> Option<u64> {
        None
    }

    /// `AddressSpace` op 5 (`map_any`): atomically pick a free, non-overlapping, `align`-aligned
    /// VA range inside `[search_lo, search_hi)`, commit & zero-fill (when `prot != None`) or
    /// record a zero-`Budget.mem` [`VaReservation`] (when `prot == None`), and return the chosen
    /// window offset (`#3443`).
    fn map_anon_any(
        &self,
        _search_lo: u64,
        _search_hi: u64,
        _len: u64,
        _align: u64,
        _prot: PageProt,
    ) -> Result<u64, i64> {
        Err(temen_ir::errno::EINVAL)
    }

    /// `AddressSpace` op 1 (`unmap`): zero & decommit `[offset, offset + len)`, dropping any
    /// `SharedRegion` aliases, removing any overlapping [`VaReservation`]s, and setting protection
    /// to `PageProt::None`.
    fn unmap_range(&self, _offset: u64, _len: u64) -> Result<(), i64> {
        Err(temen_ir::errno::EINVAL)
    }

    /// `SharedRegion` op 1 (`unmap`): drop `SharedRegion` aliases in `[offset, offset + len)` and
    /// restore protection to `PageProt::None` WITHOUT removing any enclosing `AddressSpace`
    /// [`VaReservation`], so a caller that reserved a VA band via `AddressSpace::map_any(..., None)`
    /// (e.g. a guest managing its own `SharedRegion` free list inside a reserved band) never loses
    /// reservation ownership to concurrent `map_any` callers when unmapping an alias.
    fn unmap_region(&self, offset: u64, len: u64) -> Result<(), i64> {
        self.unmap_range(offset, len)
    }

    /// `AddressSpace` op 2 (`protect`): update protection of `[offset, offset + len)` without
    /// zeroing; preserves `SharedRegion` aliases when granting read/write (drops alias on `None`),
    /// and commits tail anonymous pages when granting access past current `window_size()`.
    fn protect_range(&self, _offset: u64, _len: u64, _prot: PageProt) -> Result<(), i64> {
        Err(temen_ir::errno::EINVAL)
    }

    /// Total bytes of private anonymous pages currently mapped (`prot != None && !backed`) at or
    /// above `declared` (the growable tail past the initially charged window).
    fn tail_anon_bytes(&self, _declared: u64) -> u64 {
        0
    }

    /// Bytes of currently-unheld private anonymous pages within `[offset, offset + len)` (rounded
    /// up to whole pages) at or above `declared`. Used by `AddressSpace` to charge `Budget.mem`
    /// before committing tail pages without over-charging already-mapped pages.
    fn tail_unheld_bytes(&self, _declared: u64, _offset: u64, _len: u64) -> u64 {
        0
    }

    /// `SharedRegion` op 0 (`map`): alias `backing[region_off .. region_off + len)` into
    /// window `[win_off .. win_off + len)` with `writable` permission.
    fn map_region(
        &self,
        _win_off: u64,
        _region_off: u64,
        _len: u64,
        _writable: bool,
        _backing: StdArc<dyn SharedBacking>,
    ) -> Result<(), i64> {
        Err(temen_ir::errno::EINVAL)
    }

    /// `SharedRegion` op 9 (`map_any`): atomically pick a free, non-overlapping VA span of
    /// `len * repeat` bytes aligned to `region_page_size()` inside `[search_lo, search_hi)`, and
    /// alias `repeat` adjacent copies of `backing[region_off .. region_off + len)` (`repeat = 1`
    /// normal shared mapping; `repeat = 2` hardware double-mapped circular queue, `#3443`).
    #[allow(clippy::too_many_arguments)]
    fn map_region_any(
        &self,
        _search_lo: u64,
        _search_hi: u64,
        _region_off: u64,
        _len: u64,
        _writable: bool,
        _repeat: u32,
        _backing: StdArc<dyn SharedBacking>,
    ) -> Result<u64, i64> {
        Err(temen_ir::errno::EINVAL)
    }

    /// Snapshot active sorted, disjoint uncommitted `PROT_NONE` VA reservations (`#3444`).
    fn va_reservations(&self) -> Vec<VaReservation> {
        Vec::new()
    }

    /// Restore validated sorted, disjoint uncommitted `PROT_NONE` VA reservations on thaw (`#3444`).
    fn restore_va_reservations(&self, _res: &[VaReservation]) -> Result<(), i64> {
        Ok(())
    }

    /// True if any page of this window is currently aliased to `region_id` (used by
    /// `SharedRegion` op 5 `close` -> `-EBUSY`).
    fn maps_region(&self, _region_id: u64) -> bool {
        false
    }

    /// Describe all contiguous spans of pages currently aliased to §13 `SharedRegion`s.
    fn backed_runs(&self) -> Vec<BackedRun> {
        Vec::new()
    }

    /// Capture the low `len` bytes of guest memory for post-run inspection, including bytes
    /// preserved underneath `protect(PageProt::None)` pages (unmapped pages read as zero).
    fn snapshot_prefix(&self, _len: usize) -> Option<Vec<u8>> {
        None
    }
}

/// Process-wide internal host caps outside the guest-visible 3-dimension `BudgetTree` (`#3187` §7).
///
/// Guards OS-level limits (`vm.max_map_count` headroom and 64-bit VA reservation headroom)
/// without leaking host implementation details into the guest `Budget` ABI.
pub struct HostMemCaps {
    maps_used: AtomicU64,
    maps_limit: u64,
    va_used: AtomicU64,
    va_limit: u64,
}

impl HostMemCaps {
    /// Default process-wide limits (conservative Linux `vm.max_map_count` headroom + 64 TiB VA).
    pub const DEFAULT_MAPS_LIMIT: u64 = 50_000;
    pub const DEFAULT_VA_LIMIT: u64 = 64 * 1024 * 1024 * 1024 * 1024;

    pub fn new(maps_limit: u64, va_limit: u64) -> HostMemCaps {
        HostMemCaps {
            maps_used: AtomicU64::new(0),
            maps_limit,
            va_used: AtomicU64::new(0),
            va_limit,
        }
    }

    /// Try to charge `count` OS memory mappings against `maps_limit`.
    pub fn try_charge_maps(&self, count: u64) -> bool {
        try_add_bounded(&self.maps_used, count, self.maps_limit)
    }

    /// Refund `count` OS memory mappings.
    pub fn refund_maps(&self, count: u64) {
        sub_saturating(&self.maps_used, count);
    }

    /// Try to charge `bytes` of virtual address reservation against `va_limit`.
    pub fn try_charge_va(&self, bytes: u64) -> bool {
        try_add_bounded(&self.va_used, bytes, self.va_limit)
    }

    /// Refund `bytes` of virtual address reservation.
    pub fn refund_va(&self, bytes: u64) {
        sub_saturating(&self.va_used, bytes);
    }

    #[inline]
    pub fn maps_used(&self) -> u64 {
        self.maps_used.load(Ordering::Acquire)
    }

    #[inline]
    pub fn va_used(&self) -> u64 {
        self.va_used.load(Ordering::Acquire)
    }
}

impl Default for HostMemCaps {
    fn default() -> HostMemCaps {
        HostMemCaps::new(Self::DEFAULT_MAPS_LIMIT, Self::DEFAULT_VA_LIMIT)
    }
}

fn try_add_bounded(cell: &AtomicU64, delta: u64, limit: u64) -> bool {
    if delta == 0 {
        return true;
    }
    let mut cur = cell.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur.checked_add(delta) else {
            return false;
        };
        if next > limit {
            return false;
        }
        match cell.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

fn sub_saturating(cell: &AtomicU64, delta: u64) {
    if delta == 0 {
        return;
    }
    let mut cur = cell.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(delta);
        match cell.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return,
            Err(actual) => cur = actual,
        }
    }
}

/// In-memory [`GuestMem`] backed by a safe `Mutex<Vec<u8>>` for capability unit tests and
/// host-side helpers (`#![forbid(unsafe_code)]`, wasm32- and Loom-clean).
pub struct SliceGuestMem {
    bytes: crate::sync::Mutex<Vec<u8>>,
    page_size: u64,
}

impl SliceGuestMem {
    /// Create a zeroed window of `len` bytes with 4 KiB pages.
    pub fn new(len: usize) -> SliceGuestMem {
        Self::from_vec(vec![0u8; len])
    }

    /// Wrap an existing byte buffer as a read-write [`GuestMem`].
    pub fn from_vec(bytes: Vec<u8>) -> SliceGuestMem {
        SliceGuestMem {
            bytes: crate::sync::Mutex::new(bytes),
            page_size: 4096,
        }
    }

    /// Copy the current buffer contents out.
    pub fn to_vec(&self) -> Vec<u8> {
        crate::sync::lock_unpoisoned(&self.bytes).clone()
    }

    /// Borrow the underlying byte slice under the lock.
    pub fn with_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R {
        let g = crate::sync::lock_unpoisoned(&self.bytes);
        f(&g)
    }

    /// Mutably borrow the underlying byte slice under the lock.
    pub fn with_bytes_mut<R>(&self, f: impl FnOnce(&mut [u8]) -> R) -> R {
        let mut g = crate::sync::lock_unpoisoned(&self.bytes);
        f(&mut g)
    }
}

impl GuestMem for SliceGuestMem {
    fn window_size(&self) -> u64 {
        crate::sync::lock_unpoisoned(&self.bytes).len() as u64
    }

    fn reserved_size(&self) -> u64 {
        self.window_size()
    }

    fn page_size(&self) -> u64 {
        self.page_size
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), Trap> {
        let g = crate::sync::lock_unpoisoned(&self.bytes);
        let start = usize::try_from(offset).map_err(|_| Trap::MemoryFault)?;
        let end = start.checked_add(out.len()).ok_or(Trap::MemoryFault)?;
        if end > g.len() {
            return Err(Trap::MemoryFault);
        }
        out.copy_from_slice(&g[start..end]);
        Ok(())
    }

    fn write_bytes(&self, offset: u64, src: &[u8]) -> Result<(), Trap> {
        let mut g = crate::sync::lock_unpoisoned(&self.bytes);
        let start = usize::try_from(offset).map_err(|_| Trap::MemoryFault)?;
        let end = start.checked_add(src.len()).ok_or(Trap::MemoryFault)?;
        if end > g.len() {
            return Err(Trap::MemoryFault);
        }
        g[start..end].copy_from_slice(src);
        Ok(())
    }

    fn protect(&self, _offset: u64, _len: u64, _prot: PageProt) -> Result<(), Trap> {
        Ok(())
    }

    fn grow(&self, new_size: u64) -> Result<u64, Trap> {
        let mut g = crate::sync::lock_unpoisoned(&self.bytes);
        let old = g.len() as u64;
        if new_size > old {
            let target = usize::try_from(new_size).map_err(|_| Trap::MemoryFault)?;
            g.resize(target, 0);
        }
        Ok(old)
    }

    fn page_runs(&self) -> Vec<PageRun> {
        let len = self.window_size();
        if len == 0 {
            Vec::new()
        } else {
            vec![PageRun {
                start: 0,
                len,
                prot: PageProt::Rw,
            }]
        }
    }
}

#[cfg(all(test, not(any(loom, shuttle))))]
mod tests {
    use super::*;

    #[test]
    fn host_mem_caps_enforce_and_refund() {
        let caps = HostMemCaps::new(4, 1024);
        assert!(caps.try_charge_maps(3));
        assert!(!caps.try_charge_maps(2));
        assert_eq!(caps.maps_used(), 3);
        caps.refund_maps(2);
        assert!(caps.try_charge_maps(3));
        assert_eq!(caps.maps_used(), 4);

        assert!(caps.try_charge_va(512));
        assert!(!caps.try_charge_va(513));
        caps.refund_va(512);
        assert!(caps.try_charge_va(1024));
    }

    #[test]
    fn slice_guest_mem_bounds_checked() {
        let m = SliceGuestMem::new(16);
        m.write_bytes(4, b"hello").expect("write");
        let mut buf = [0u8; 5];
        m.read_bytes(4, &mut buf).expect("read");
        assert_eq!(&buf, b"hello");
        assert_eq!(m.read_bytes(14, &mut buf), Err(Trap::MemoryFault));
        assert_eq!(m.write_bytes(14, b"12345"), Err(Trap::MemoryFault));
    }

    #[test]
    fn va_reservation_coalesce_split_and_cap() {
        let p = 4096u64;
        let mut res = Vec::new();
        va_reservation_insert(&mut res, 4 * p, 2 * p, 4).unwrap();
        va_reservation_insert(&mut res, 8 * p, 2 * p, 4).unwrap();
        // Overlap rejected with -EEXIST.
        assert_eq!(
            va_reservation_insert(&mut res, 5 * p, 2 * p, 4),
            Err(temen_ir::errno::EEXIST)
        );
        // Bridge adjacent intervals -> coalesces into single [4p, 10p).
        va_reservation_insert(&mut res, 6 * p, 2 * p, 4).unwrap();
        assert_eq!(
            res,
            vec![VaReservation {
                start: 4 * p,
                len: 6 * p
            }]
        );
        assert!(va_reservation_overlaps(&res, 5 * p, 6 * p));
        assert!(!va_reservation_overlaps(&res, 10 * p, 12 * p));
        // Punch a hole in the middle -> splits into [4p, 5p) and [7p, 10p).
        va_reservation_remove(&mut res, 5 * p, 2 * p);
        assert_eq!(
            res,
            vec![
                VaReservation {
                    start: 4 * p,
                    len: p
                },
                VaReservation {
                    start: 7 * p,
                    len: 3 * p
                },
            ]
        );
        // Trim head + tail across both spans.
        va_reservation_remove(&mut res, 4 * p, 4 * p);
        assert_eq!(
            res,
            vec![VaReservation {
                start: 8 * p,
                len: 2 * p
            }]
        );
        // Cap enforcement on disjoint inserts.
        assert_eq!(
            va_reservation_insert(&mut res, 12 * p, p, 1),
            Err(temen_ir::errno::ENOMEM)
        );
    }

    #[test]
    fn find_free_va_range_holes_align_and_reservations() {
        let p = 4096u64;
        // Pages 0..4 occupied, 4..8 free, 8..10 occupied, 10..16 reserved.
        let mut prots = vec![PageProt::None; 10];
        for pg in [0, 1, 2, 3, 8, 9] {
            prots[pg] = PageProt::Rw;
        }
        let res = vec![VaReservation {
            start: 10 * p,
            len: 6 * p,
        }];
        // Low-address first-fit finds hole at page 4.
        assert_eq!(
            find_free_va_range(&prots, |_| false, None, &res, p, 64 * p, 2 * p, p, p),
            Some(4 * p)
        );
        // Backed page at page 4 forces skip to page 5.
        assert_eq!(
            find_free_va_range(&prots, |pg| pg == 4, Some(4), &res, p, 64 * p, 2 * p, p, p),
            Some(5 * p)
        );
        // 32 KiB (8-page) alignment cannot fit at 8p (occupied) or 16p (fits right after reservation).
        assert_eq!(
            find_free_va_range(&prots, |_| false, None, &res, p, 64 * p, 4 * p, 8 * p, p),
            Some(16 * p)
        );
        // Bound enforcement returns None when span cannot fit in [search_lo, search_hi).
        assert_eq!(
            find_free_va_range(&prots, |_| false, None, &res, p, 16 * p, 5 * p, p, p),
            None
        );
    }
}
