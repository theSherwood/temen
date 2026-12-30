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
use std::collections::BTreeMap;
use std::ops::Bound;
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

/// Per-page protection table maintaining both a flat `Vec<PageProt>` (for O(1) indexed access by
/// interpreters and snapshot capture) and a maximally coalesced `BTreeMap` of page runs (for
/// O(1) run counts, O(log R) projected run counts, O(log R)-per-run `find_free_va_range`, and
/// O(R) `page_runs` / `tail_anon_bytes`, `#3525`).
///
/// Invariant: `runs` is an exact, contiguous, maximally coalesced partition of `[0, prots.len())`
/// where every entry `(start_pg, (end_pg, prot))` has `start_pg < end_pg`, `prots[start_pg..end_pg]`
/// equals `prot`, and adjacent runs have distinct protections.
#[derive(Clone, Debug, Default)]
pub struct ProtTable {
    prots: Vec<PageProt>,
    runs: BTreeMap<u64, (u64, PageProt)>,
}

impl ProtTable {
    /// Create an empty protection table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a protection table of `npages` pages all initialized to `prot`.
    pub fn from_fill(npages: usize, prot: PageProt) -> Self {
        let mut runs = BTreeMap::new();
        if npages > 0 {
            runs.insert(0, (npages as u64, prot));
        }
        Self {
            prots: vec![prot; npages],
            runs,
        }
    }

    /// Build a protection table from an existing flat `Vec<PageProt>` in one O(N) pass.
    pub fn from_vec(prots: Vec<PageProt>) -> Self {
        let mut runs = BTreeMap::new();
        let mut i = 0usize;
        while i < prots.len() {
            let prot = prots[i];
            let start = i as u64;
            i += 1;
            while i < prots.len() && prots[i] == prot {
                i += 1;
            }
            runs.insert(start, (i as u64, prot));
        }
        Self { prots, runs }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.prots.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.prots.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[PageProt] {
        &self.prots
    }

    #[inline]
    pub fn to_vec(&self) -> Vec<PageProt> {
        self.prots.clone()
    }

    #[inline]
    pub fn get(&self, pg: usize) -> Option<PageProt> {
        self.prots.get(pg).copied()
    }

    #[inline]
    pub fn prot_or_none(&self, pg: u64) -> PageProt {
        usize::try_from(pg)
            .ok()
            .and_then(|i| self.prots.get(i).copied())
            .unwrap_or(PageProt::None)
    }

    /// Resize the table to `new_len`, filling any newly added tail pages with `fill`.
    pub fn resize(&mut self, new_len: usize, fill: PageProt) {
        let old_len = self.prots.len();
        if new_len == old_len {
            return;
        }
        self.prots.resize(new_len, fill);
        let old_u = old_len as u64;
        let new_u = new_len as u64;
        if new_len > old_len {
            if let Some((_, (end, prot))) = self.runs.iter_mut().next_back() {
                if *prot == fill {
                    *end = new_u;
                    return;
                }
            }
            self.runs.insert(old_u, (new_u, fill));
        } else {
            let to_remove: Vec<u64> = self.runs.range(new_u..).map(|(&k, _)| k).collect();
            for k in to_remove {
                self.runs.remove(&k);
            }
            if let Some((_, (end, _))) = self.runs.iter_mut().next_back() {
                if *end > new_u {
                    *end = new_u;
                }
            }
        }
    }

    /// Overwrite every existing page `[0, len())` with `prot`.
    pub fn fill(&mut self, prot: PageProt) {
        self.prots.fill(prot);
        self.runs.clear();
        if !self.prots.is_empty() {
            self.runs.insert(0, (self.prots.len() as u64, prot));
        }
    }

    /// Set `[start_pg, end_pg)` to `prot`, growing with `PageProt::None` if `end_pg > len()`.
    pub fn set_range(&mut self, start_pg: u64, end_pg: u64, prot: PageProt) {
        if start_pg >= end_pg {
            return;
        }
        let end_usize = end_pg as usize;
        if end_usize > self.prots.len() {
            self.resize(end_usize, PageProt::None);
        }
        self.prots[start_pg as usize..end_usize].fill(prot);

        // Save any right remnant before mutating any straddling run.
        let right_remnant = self
            .runs
            .range(..end_pg)
            .next_back()
            .and_then(|(_, &(re, rp))| (re > end_pg).then_some((end_pg, re, rp)));

        // Truncate any run starting strictly before `start_pg` that extends past `start_pg`.
        if let Some((_, (le, _))) = self.runs.range_mut(..start_pg).next_back() {
            if *le > start_pg {
                *le = start_pg;
            }
        }

        // Remove all runs whose start falls inside `[start_pg, end_pg)`.
        let to_remove: Vec<u64> = self.runs.range(start_pg..end_pg).map(|(&k, _)| k).collect();
        for k in to_remove {
            self.runs.remove(&k);
        }

        // Insert the new run and any preserved right tail.
        self.runs.insert(start_pg, (end_pg, prot));
        if let Some((rs, re, rp)) = right_remnant {
            self.runs.insert(rs, (re, rp));
        }

        // Coalesce with immediate predecessor if protections match.
        let mut cur_start = start_pg;
        let mut cur_end = end_pg;
        if let Some((&ps, &(pe, pp))) = self.runs.range(..cur_start).next_back() {
            if pe == cur_start && pp == prot {
                self.runs.remove(&cur_start);
                self.runs.insert(ps, (cur_end, prot));
                cur_start = ps;
            }
        }

        // Coalesce with immediate successor if protections match.
        if let Some(&(ne, np)) = self.runs.get(&cur_end) {
            if np == prot {
                self.runs.remove(&cur_end);
                cur_end = ne;
                self.runs.insert(cur_start, (cur_end, prot));
            }
        }
    }

    /// Set a single page `pg` to `prot`, growing with `PageProt::None` if `pg >= len()`.
    #[inline]
    pub fn set_one(&mut self, pg: u64, prot: PageProt) {
        self.set_range(pg, pg.saturating_add(1), prot);
    }

    /// Set a single page `pg` to `prot` only if `pg < len()`.
    #[inline]
    pub fn set_if_in_bounds(&mut self, pg: u64, prot: PageProt) {
        if (pg as usize) < self.prots.len() {
            self.set_range(pg, pg + 1, prot);
        }
    }

    /// O(1) number of contiguous page runs currently in the table.
    #[inline]
    pub fn run_count(&self) -> u64 {
        self.runs.len() as u64
    }

    /// O(R) materialization of contiguous [`PageRun`]s across `[0, len() * page)`.
    pub fn page_runs(&self, page: u64) -> Vec<PageRun> {
        let mut out = Vec::with_capacity(self.runs.len());
        for (&start_pg, &(end_pg, prot)) in &self.runs {
            out.push(PageRun {
                start: start_pg * page,
                len: (end_pg - start_pg) * page,
                prot,
            });
        }
        out
    }

    /// Zero-allocation O(log R + k_touched) exact run count after setting `[at, at + len)` to
    /// `prot` (growing `[old_len, end_pg)` with `PageProt::None` if `end_pg > old_len`).
    pub fn projected_run_count(&self, at: u64, len: u64, prot: PageProt, page: u64) -> u64 {
        if len == 0 || page == 0 {
            return self.runs.len() as u64;
        }
        let start_pg = at / page;
        let end_pg = at.saturating_add(len).div_ceil(page);
        if start_pg >= end_pg {
            return self.runs.len() as u64;
        }
        let old_len = self.prots.len() as u64;
        let new_len = old_len.max(end_pg);
        let tail_transition = old_len > 0
            && new_len > old_len
            && self.prots[(old_len - 1) as usize] != PageProt::None;
        let base_count = if old_len == 0 {
            1i64
        } else if tail_transition {
            self.runs.len() as i64 + 1
        } else {
            self.runs.len() as i64
        };
        let vprot = |pg: u64| -> PageProt {
            if pg < old_len {
                self.prots[pg as usize]
            } else {
                PageProt::None
            }
        };

        let mut internal_removed = self
            .runs
            .range((Bound::Excluded(start_pg), Bound::Excluded(end_pg)))
            .count() as i64;
        if tail_transition && old_len > start_pg && old_len < end_pg {
            internal_removed += 1;
        }

        let left_delta = if start_pg > 0 {
            let prev = vprot(start_pg - 1);
            let old_tr = i64::from(prev != vprot(start_pg));
            let new_tr = i64::from(prev != prot);
            new_tr - old_tr
        } else {
            0
        };

        let right_delta = if end_pg < new_len {
            let next = vprot(end_pg);
            let old_tr = i64::from(vprot(end_pg - 1) != next);
            let new_tr = i64::from(prot != next);
            new_tr - old_tr
        } else {
            0
        };

        (base_count - internal_removed + left_delta + right_delta).max(0) as u64
    }

    /// O(log R) check that every page in `[first_pg, total_pgs)` has `PageProt::Rw`.
    pub fn all_rw_in(&self, first_pg: u64, total_pgs: u64) -> bool {
        if first_pg > total_pgs || (self.prots.len() as u64) < total_pgs {
            return false;
        }
        if first_pg == total_pgs {
            return true;
        }
        self.runs
            .range(..=first_pg)
            .next_back()
            .is_some_and(|(_, &(r_end, prot))| prot == PageProt::Rw && r_end >= total_pgs)
    }

    /// O(R) count of pages at or above `first_pg` whose protection is not `PageProt::None`.
    pub fn non_none_pages_from(&self, first_pg: u64) -> u64 {
        let len = self.prots.len() as u64;
        if first_pg >= len {
            return 0;
        }
        let mut total = 0u64;
        // Include any run starting before `first_pg` that extends past it.
        if let Some((_, &(r_end, prot))) = self.runs.range(..first_pg).next_back() {
            if r_end > first_pg && prot != PageProt::None {
                total += r_end - first_pg;
            }
        }
        for (&r_start, &(r_end, prot)) in self.runs.range(first_pg..) {
            if prot != PageProt::None {
                total += r_end - r_start;
            }
        }
        total
    }

    /// Deterministic low-address first-fit search for a free, non-overlapping VA span of `len`
    /// bytes (rounded up to `page`) aligned to `align` inside `[search_lo, search_hi)` (`#3443`,
    /// `#3525`).
    ///
    /// Skips uncommitted [`VaReservation`]s in O(log V), entire non-`None` protection runs in
    /// O(log R), and backed pages via `next_backed_in(pg_first, pg_end)` in O(log B).
    #[allow(clippy::too_many_arguments)]
    pub fn find_free_va_range<F>(
        &self,
        next_backed_in: F,
        max_backed_pg: Option<u64>,
        reservations: &[VaReservation],
        search_lo: u64,
        search_hi: u64,
        len: u64,
        align: u64,
        page: u64,
    ) -> Option<u64>
    where
        F: Fn(u64, u64) -> Option<u64>,
    {
        if len == 0 || !page.is_power_of_two() || !align.is_power_of_two() || align < page {
            return None;
        }
        let span = len.checked_add(page - 1)? & !(page - 1);
        if span == 0 || search_lo >= search_hi {
            return None;
        }
        let align_up =
            |v: u64| -> Option<u64> { v.checked_add(align - 1).map(|x| x & !(align - 1)) };
        let prots_len = self.prots.len() as u64;
        let mut cur = align_up(search_lo)?;
        while let Some(end) = cur.checked_add(span) {
            if end > search_hi {
                return None;
            }
            // O(log V) skip past any overlapping uncommitted VA reservation.
            let r_idx = reservations.partition_point(|r| r.start.saturating_add(r.len) <= cur);
            if let Some(r) = reservations.get(r_idx) {
                if r.start < end {
                    cur = align_up(r.start.checked_add(r.len)?)?;
                    continue;
                }
            }
            let pg_first = cur / page;
            let pg_end = end / page;

            // O(log R) skip past any overlapping non-`None` protection run in one jump.
            if pg_first < prots_len {
                if let Some((_, &(r_end, r_prot))) = self.runs.range(..=pg_first).next_back() {
                    if r_prot != PageProt::None {
                        let next_byte = r_end.checked_mul(page)?;
                        cur = align_up(next_byte)?;
                        continue;
                    }
                    // `r_prot == PageProt::None`. If this `None` run ends before `pg_end`, the
                    // maximally coalesced next run starts at `r_end < pg_end` and is guaranteed
                    // non-`None`; jump directly past that run.
                    if r_end < pg_end {
                        if let Some(&(next_end, _)) = self.runs.get(&r_end) {
                            let next_byte = next_end.checked_mul(page)?;
                            cur = align_up(next_byte)?;
                            continue;
                        }
                    }
                }
            }

            // O(log B) check for any backed page inside `[pg_first, pg_end)`.
            if let Some(max_b) = max_backed_pg {
                if pg_first <= max_b {
                    if let Some(b_pg) = next_backed_in(pg_first, pg_end) {
                        let next_byte = b_pg.checked_add(1)?.checked_mul(page)?;
                        cur = align_up(next_byte)?;
                        continue;
                    }
                }
            }

            return Some(cur);
        }
        None
    }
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

    /// Fault-safe read returning `false` when an externally truncated host file cannot satisfy
    /// `[off, off + out.len())` (`#3005`).
    fn try_read_into(&self, off: u64, out: &mut [u8]) -> bool {
        self.read_into(off, out);
        true
    }

    /// Fault-safe write returning `false` when an externally truncated host file cannot satisfy
    /// `[off, off + src.len())` (`#3005`).
    fn try_write_from(&self, off: u64, src: &[u8]) -> bool {
        self.write_from(off, src);
        true
    }

    /// Fault-safe single-word little-endian read of `width` (`1|2|4|8`) bytes (`#2969`).
    #[inline]
    fn try_read_word(&self, off: u64, width: u32) -> Option<u64> {
        let mut buf = [0u8; 8];
        let w = (width as usize).min(8);
        if !self.try_read_into(off, &mut buf[..w]) {
            return None;
        }
        Some(u64::from_le_bytes(buf))
    }

    /// Fault-safe single-word little-endian write of `width` (`1|2|4|8`) bytes (`#2969`).
    #[inline]
    fn try_write_word(&self, off: u64, width: u32, val: u64) -> bool {
        let bytes = val.to_le_bytes();
        self.try_write_from(off, &bytes[..(width as usize).min(8)])
    }

    /// Fault-safe SeqCst atomic load returning `None` when an externally truncated host file
    /// cannot satisfy `[off, off + width)` (`#3005`).
    fn try_atomic_load(&self, off: u64, width: u32) -> Option<u64> {
        Some(self.atomic_load(off, width))
    }

    /// Fault-safe SeqCst atomic store returning `false` on external file truncation (`#3005`).
    fn try_atomic_store(&self, off: u64, width: u32, val: u64) -> bool {
        self.atomic_store(off, width, val);
        true
    }

    /// Fault-safe SeqCst atomic RMW returning `None` on external file truncation (`#3005`).
    fn try_atomic_rmw(&self, off: u64, width: u32, op: u8, val: u64) -> Option<u64> {
        Some(self.atomic_rmw(off, width, op, val))
    }

    /// Fault-safe SeqCst atomic cmpxchg returning `None` on external file truncation (`#3005`).
    fn try_atomic_cmpxchg(
        &self,
        off: u64,
        width: u32,
        expected: u64,
        replacement: u64,
    ) -> Option<u64> {
        Some(self.atomic_cmpxchg(off, width, expected, replacement))
    }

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

    /// Number of contiguous protection runs currently in `[0, window_size)` (`O(1)` on
    /// `ProtTable`-backed engines, `#3525`).
    fn page_run_count(&self) -> u64 {
        self.page_runs().len() as u64
    }

    /// Projected number of contiguous protection runs after setting `[at, at + len)` to `prot`
    /// (`O(log R)` with zero allocation on `ProtTable`-backed engines, `#3525`).
    fn projected_page_run_count(&self, at: u64, len: u64, prot: PageProt) -> u64 {
        let page = self.page_size();
        let runs = self.page_runs();
        let total_pages =
            runs.last()
                .map_or(0, |r| r.start.saturating_add(r.len).div_ceil(page)) as usize;
        let mut table = ProtTable::from_fill(total_pages, PageProt::None);
        for r in runs {
            let s = r.start / page;
            let e = r.start.saturating_add(r.len).div_ceil(page);
            table.set_range(s, e, r.prot);
        }
        table.projected_run_count(at, len, prot, page)
    }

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
        let mut prots = ProtTable::from_fill(10, PageProt::None);
        prots.set_range(0, 4, PageProt::Rw);
        prots.set_range(8, 10, PageProt::Rw);
        let res = vec![VaReservation {
            start: 10 * p,
            len: 6 * p,
        }];
        // Low-address first-fit finds hole at page 4.
        assert_eq!(
            prots.find_free_va_range(|_, _| None, None, &res, p, 64 * p, 2 * p, p, p),
            Some(4 * p)
        );
        // Backed page at page 4 forces skip to page 5.
        assert_eq!(
            prots.find_free_va_range(
                |lo, hi| (lo <= 4 && 4 < hi).then_some(4),
                Some(4),
                &res,
                p,
                64 * p,
                2 * p,
                p,
                p,
            ),
            Some(5 * p)
        );
        // 32 KiB (8-page) alignment cannot fit at 8p (occupied) or 16p (fits right after reservation).
        assert_eq!(
            prots.find_free_va_range(|_, _| None, None, &res, p, 64 * p, 4 * p, 8 * p, p),
            Some(16 * p)
        );
        // Bound enforcement returns None when span cannot fit in [search_lo, search_hi).
        assert_eq!(
            prots.find_free_va_range(|_, _| None, None, &res, p, 16 * p, 5 * p, p, p),
            None
        );
    }

    #[test]
    fn prot_table_matches_brute_force_oracle_randomized_3525() {
        fn oracle_runs(v: &[PageProt], page: u64) -> Vec<PageRun> {
            let mut out: Vec<PageRun> = Vec::new();
            for (i, &prot) in v.iter().enumerate() {
                let start = i as u64 * page;
                if let Some(last) = out.last_mut() {
                    if last.prot == prot {
                        last.len += page;
                        continue;
                    }
                }
                out.push(PageRun {
                    start,
                    len: page,
                    prot,
                });
            }
            out
        }

        fn oracle_find_free(
            v: &[PageProt],
            res: &[VaReservation],
            search_lo: u64,
            search_hi: u64,
            len: u64,
            align: u64,
            page: u64,
        ) -> Option<u64> {
            let span = len.checked_add(page - 1)? & !(page - 1);
            let mut cur = (search_lo + align - 1) & !(align - 1);
            while let Some(end) = cur.checked_add(span) {
                if end > search_hi {
                    return None;
                }
                if va_reservation_overlaps(res, cur, end) {
                    cur += align;
                    continue;
                }
                let pg_lo = (cur / page) as usize;
                let pg_hi = (end / page) as usize;
                let ok = (pg_lo..pg_hi)
                    .all(|pg| v.get(pg).copied().unwrap_or(PageProt::None) == PageProt::None);
                if ok {
                    return Some(cur);
                }
                cur += align;
            }
            None
        }

        let page = 4096u64;
        let prots_all = [PageProt::None, PageProt::Ro, PageProt::Rw];
        let mut rng: u64 = 0x5EED_3525_CAFE_BABEu64;
        let mut next = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            rng >> 32
        };

        let mut table = ProtTable::new();
        let mut oracle: Vec<PageProt> = Vec::new();
        let res = vec![
            VaReservation {
                start: 12 * page,
                len: 3 * page,
            },
            VaReservation {
                start: 28 * page,
                len: 4 * page,
            },
        ];

        for _ in 0..2000 {
            let op = next() % 6;
            match op {
                0..=3 => {
                    let s = next() % 48;
                    let e = s + (next() % 16);
                    let prot = prots_all[(next() % 3) as usize];
                    // Verify projected_run_count BEFORE mutation matches post-mutation oracle.
                    let projected = table.projected_run_count(s * page, (e - s) * page, prot, page);
                    table.set_range(s, e, prot);
                    if s < e {
                        if (e as usize) > oracle.len() {
                            oracle.resize(e as usize, PageProt::None);
                        }
                        oracle[s as usize..e as usize].fill(prot);
                    }
                    let expected_runs = oracle_runs(&oracle, page);
                    assert_eq!(projected, expected_runs.len() as u64, "projected mismatch");
                }
                4 => {
                    let new_len = (next() % 48) as usize;
                    let fill = prots_all[(next() % 3) as usize];
                    table.resize(new_len, fill);
                    oracle.resize(new_len, fill);
                }
                _ => {
                    let fill = prots_all[(next() % 3) as usize];
                    table.fill(fill);
                    oracle.fill(fill);
                }
            }

            assert_eq!(table.as_slice(), oracle.as_slice());
            let expected_runs = oracle_runs(&oracle, page);
            assert_eq!(table.page_runs(page), expected_runs);
            assert_eq!(table.run_count(), expected_runs.len() as u64);

            // Check all_rw_in and non_none_pages_from on random boundaries.
            let lo = next() % 50;
            let hi = lo + (next() % 10);
            let exp_rw = (oracle.len() as u64) >= hi
                && oracle[lo as usize..hi as usize]
                    .iter()
                    .all(|&p| p == PageProt::Rw);
            assert_eq!(table.all_rw_in(lo, hi), exp_rw);
            let exp_nn = oracle
                .iter()
                .skip(lo as usize)
                .filter(|&&p| p != PageProt::None)
                .count() as u64;
            assert_eq!(table.non_none_pages_from(lo), exp_nn);

            // Check find_free_va_range against brute-force oracle.
            let len_pgs = 1 + (next() % 6);
            let align_pgs = 1u64 << (next() % 3);
            let got = table.find_free_va_range(
                |_, _| None,
                None,
                &res,
                page,
                64 * page,
                len_pgs * page,
                align_pgs * page,
                page,
            );
            let exp = oracle_find_free(
                &oracle,
                &res,
                page,
                64 * page,
                len_pgs * page,
                align_pgs * page,
                page,
            );
            assert_eq!(got, exp);
        }
    }
}
