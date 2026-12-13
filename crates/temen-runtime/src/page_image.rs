//! Canonical 4 KiB page-deduplicated guest memory image (`#3316`, `#3317`).
//!
//! One shared representation for every state-capture consumer in Temen:
//! - reactor timelines ([`crate::moment::Moment`]),
//! - time-travel debugger checkpoints ([`crate::debug::RuntimeDebugSession`]), and
//! - durable freeze/thaw artifacts ([`crate::durable`]).
//!
//! Pages are indexed in canonical 4 KiB units ([`PAGE`] = 4096) regardless of host page size
//! (4 KiB Linux/Windows/wasm or 16 KiB Apple Silicon macOS). All-zero `ReadWrite` pages are
//! elided from the sparse `BTreeMap`; unchanged non-zero pages are deduplicated across adjacent
//! snapshots via `Arc<[u8]>` pointer sharing. When lock-free dirty-page tracking is armed on a
//! [`BytecodeMem`]'s backing [`temen_mem::Region`], incremental capture reads only the 4 KiB
//! pages written since the previous image (`#1459`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use temen_bytecode::BackedPage;
use temen_kernel::{GuestMem, PageProt, PageRun, SharedBacking};
use temen_snapshot::runtime::{PageSnap, PageSnapState, RegionSnap, RuntimeSnapshotError};
use temen_snapshot::PAGE;

use crate::durable::BackedMapping;
use crate::mem::BytecodeMem;
use crate::region::RuntimeSharedRegion;

/// Canonical page size in bytes (`4096`).
pub const PAGE_SIZE: u64 = PAGE as u64;

/// State of a single canonical 4 KiB page in a [`PageImage`].
///
/// Absent keys in `[0, mapped_bytes.div_ceil(4096))` represent all-zero `ReadWrite` pages
/// (canonical zero-elision matching [`temen_snapshot::runtime::PageSnap`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PageEntry {
    /// Non-zero `ReadWrite` 4 KiB page.
    ReadWrite(Arc<[u8]>),
    /// `ReadOnly` 4 KiB page (`None` when all-zero).
    ReadOnly(Option<Arc<[u8]>>),
    /// `Unmapped` (`PageProt::None`) 4 KiB page.
    Unmapped,
    /// Serialized §13 `SharedRegion` page reference (wire snapshot form).
    Backed {
        region_idx: u32,
        offset: u64,
        writable: bool,
    },
}

/// Live in-process §13 `SharedRegion` page alias and its deduplicated byte contents.
///
/// Preserved by in-process [`PageImage::capture_bytecode_mem`] / [`PageImage::restore_bytecode_mem`]
/// so both `RuntimeDebugSession` checkpoints and reactor `Moment`s can capture and restore windows
/// with active `SharedRegion` aliases without refusing.
#[derive(Clone)]
pub struct LiveBackedPage {
    pub host_page_idx: u64,
    pub host_page_size: u64,
    pub backing: Arc<dyn SharedBacking>,
    pub region_off: u64,
    pub writable: bool,
    pub max_writable: bool,
    /// Non-zero host-page contents (`None` when all-zero).
    pub bytes: Option<Arc<[u8]>>,
}

/// Canonical sparse, zero-elided, `Arc<[u8]>`-deduplicated guest memory image.
#[derive(Clone)]
pub struct PageImage {
    mapped_bytes: u64,
    pages: BTreeMap<u64, PageEntry>,
    live_backed: Vec<LiveBackedPage>,
    /// `(map_version, dirty_epoch)` cursor when captured via [`Self::capture_bytecode_mem_tracked`].
    source_state: Option<(u64, u64)>,
}

fn is_all_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == 0)
}

fn reuse_or_alloc(buf: &[u8], prev: Option<&Arc<[u8]>>) -> Arc<[u8]> {
    if let Some(p) = prev {
        if **p == *buf {
            return Arc::clone(p);
        }
    }
    Arc::from(buf)
}

fn prot_at(runs: &[PageRun], off: u64) -> PageProt {
    let idx = runs.partition_point(|r| r.start + r.len <= off);
    if let Some(r) = runs.get(idx) {
        if off >= r.start && off < r.start + r.len {
            return r.prot;
        }
    }
    PageProt::None
}

fn capture_live_backed(
    backed: &BTreeMap<u64, BackedPage>,
    host_page: u64,
    prev: Option<&PageImage>,
) -> Vec<LiveBackedPage> {
    if backed.is_empty() {
        return Vec::new();
    }
    let mut buf = vec![0u8; host_page as usize];
    let mut out = Vec::with_capacity(backed.len());
    for (&hp, bp) in backed {
        buf.fill(0);
        bp.backing.read_into(bp.region_off, &mut buf);
        let bytes = if is_all_zero(&buf) {
            None
        } else {
            let prev_arc = prev.and_then(|p| {
                p.live_backed
                    .iter()
                    .find(|lb| lb.host_page_idx == hp && lb.host_page_size == host_page)
                    .and_then(|lb| lb.bytes.as_ref())
            });
            Some(reuse_or_alloc(&buf, prev_arc))
        };
        out.push(LiveBackedPage {
            host_page_idx: hp,
            host_page_size: host_page,
            backing: Arc::clone(&bp.backing),
            region_off: bp.region_off,
            writable: bp.writable,
            max_writable: bp.max_writable,
            bytes,
        });
    }
    out
}

fn capture_one_anon_4k(
    bmem: &BytecodeMem,
    pg_4k: u64,
    mapped: u64,
    prot: PageProt,
    prev_entry: Option<&PageEntry>,
    buf: &mut [u8; PAGE],
) -> Option<PageEntry> {
    let off = pg_4k * PAGE_SIZE;
    let span = (mapped - off).min(PAGE_SIZE) as usize;
    match prot {
        PageProt::None => Some(PageEntry::Unmapped),
        PageProt::Ro => {
            if bmem.region().is_unallocated_at(off) {
                return Some(PageEntry::ReadOnly(None));
            }
            buf[span..].fill(0);
            bmem.region().read_into(off, &mut buf[..span]);
            if is_all_zero(buf) {
                Some(PageEntry::ReadOnly(None))
            } else {
                let prev_arc = match prev_entry {
                    Some(PageEntry::ReadOnly(Some(a))) => Some(a),
                    _ => None,
                };
                Some(PageEntry::ReadOnly(Some(reuse_or_alloc(buf, prev_arc))))
            }
        }
        PageProt::Rw => {
            if bmem.region().is_unallocated_at(off) {
                return None;
            }
            buf[span..].fill(0);
            bmem.region().read_into(off, &mut buf[..span]);
            if is_all_zero(buf) {
                None
            } else {
                let prev_arc = match prev_entry {
                    Some(PageEntry::ReadWrite(a)) => Some(a),
                    _ => None,
                };
                Some(PageEntry::ReadWrite(reuse_or_alloc(buf, prev_arc)))
            }
        }
    }
}

impl PageImage {
    /// Mapped byte extent `[0, mapped_bytes)` covered by this image.
    #[inline]
    pub fn mapped_bytes(&self) -> u64 {
        self.mapped_bytes
    }

    /// Sparse canonical 4 KiB page table.
    #[inline]
    pub fn pages(&self) -> &BTreeMap<u64, PageEntry> {
        &self.pages
    }

    /// Live in-process §13 `SharedRegion` page aliases captured with this image.
    #[inline]
    pub fn live_backed(&self) -> &[LiveBackedPage] {
        &self.live_backed
    }

    /// True if this image holds no mapped bytes and no pages.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.mapped_bytes == 0 && self.pages.is_empty() && self.live_backed.is_empty()
    }

    /// Total heap payload bytes held by this image as a standalone snapshot (excluding pages
    /// zero-elided to empty).
    pub fn held_bytes(&self) -> usize {
        self.unique_bytes_beyond(None)
    }

    /// Payload bytes unique to `self` beyond pages pointer-shared (`Arc::ptr_eq`) with `below`.
    pub fn unique_bytes_beyond(&self, below: Option<&PageImage>) -> usize {
        let mut total = 0usize;
        for (pg, entry) in &self.pages {
            let payload = match entry {
                PageEntry::ReadWrite(a) => Some(a),
                PageEntry::ReadOnly(Some(a)) => Some(a),
                PageEntry::ReadOnly(None) | PageEntry::Unmapped | PageEntry::Backed { .. } => None,
            };
            if let Some(a) = payload {
                let shared = below.and_then(|b| b.pages.get(pg)).is_some_and(|prev| {
                    matches!(
                        prev,
                        PageEntry::ReadWrite(p) | PageEntry::ReadOnly(Some(p)) if Arc::ptr_eq(a, p)
                    )
                });
                if !shared {
                    total += a.len();
                }
            }
        }
        for lb in &self.live_backed {
            if let Some(a) = &lb.bytes {
                let shared = below.is_some_and(|b| {
                    b.live_backed.iter().any(|prev| {
                        prev.host_page_idx == lb.host_page_idx
                            && prev.host_page_size == lb.host_page_size
                            && prev.bytes.as_ref().is_some_and(|p| Arc::ptr_eq(a, p))
                    })
                });
                if !shared {
                    total += a.len();
                }
            }
        }
        total
    }

    /// Replace any page payload in `self` that is byte-equal to `below`'s corresponding page with
    /// an `Arc::clone` of `below`'s page (`#1459`).
    pub fn share_with(&mut self, below: &PageImage) {
        for (pg, entry) in &mut self.pages {
            let Some(prev) = below.pages.get(pg) else {
                continue;
            };
            match (entry, prev) {
                (PageEntry::ReadWrite(a), PageEntry::ReadWrite(b)) if **a == **b => {
                    *a = Arc::clone(b);
                }
                (PageEntry::ReadOnly(Some(a)), PageEntry::ReadOnly(Some(b))) if **a == **b => {
                    *a = Arc::clone(b);
                }
                _ => {}
            }
        }
        for lb in &mut self.live_backed {
            let Some(a) = lb.bytes.as_mut() else {
                continue;
            };
            if let Some(prev_bytes) = below
                .live_backed
                .iter()
                .find(|p| {
                    p.host_page_idx == lb.host_page_idx && p.host_page_size == lb.host_page_size
                })
                .and_then(|p| p.bytes.as_ref())
            {
                if **a == **prev_bytes {
                    *a = Arc::clone(prev_bytes);
                }
            }
        }
    }

    /// Capture a [`BytecodeMem`] without touching its dirty-page bitmap (pure read-only capture,
    /// safe to interleave with any dirty-tracked observer). Deduplicates unchanged pages against
    /// `prev` when supplied.
    pub fn capture_bytecode_mem(bmem: &BytecodeMem, prev: Option<&PageImage>) -> PageImage {
        let (mapped, _map_ver, prots, backed) = bmem.snapshot_state_meta();
        Self::capture_bytecode_mem_full(bmem, mapped, &prots, &backed, prev, None)
    }

    /// Capture a [`BytecodeMem`] using its lock-free 4 KiB dirty-page bitmap when armed and
    /// synchronized with `prev` (`#1459`, `#3317`).
    ///
    /// Falls back transparently to a full compare-by-page capture (still deduplicating against
    /// `prev` via `Arc::clone`) whenever tracking is unarmed, `prev` is `None`, the page map
    /// changed (`map_version`), another caller drained the dirty bitmap (`dirty_epoch`), or
    /// writes/growth overflowed the bitmap.
    pub fn capture_bytecode_mem_tracked(bmem: &BytecodeMem, prev: Option<&PageImage>) -> PageImage {
        let cur_epoch = bmem.dirty_epoch();
        let (mapped, map_ver, prots, backed) = bmem.snapshot_state_meta();
        let can_incremental = prev.is_some_and(|p| {
            p.mapped_bytes == mapped && p.source_state == Some((map_ver, cur_epoch))
        });
        let tracked = bmem.is_dirty_tracking_enabled();
        let dirty = if tracked {
            bmem.take_dirty_pages()
        } else {
            None
        };
        let next_state = tracked.then(|| (bmem.map_version(), bmem.dirty_epoch()));

        if can_incremental {
            if let (Some(prev_img), Some(dirty_pages)) = (prev, dirty) {
                let host_page = bmem.page_size();
                let mut pages = prev_img.pages.clone();
                let mut buf = [0u8; PAGE];
                for pg_4k in dirty_pages {
                    let off = pg_4k * PAGE_SIZE;
                    if off >= mapped {
                        continue;
                    }
                    let hp = off / host_page;
                    if backed.contains_key(&hp) {
                        continue;
                    }
                    let prot = prots.get(hp as usize).copied().unwrap_or(PageProt::None);
                    match capture_one_anon_4k(
                        bmem,
                        pg_4k,
                        mapped,
                        prot,
                        prev_img.pages.get(&pg_4k),
                        &mut buf,
                    ) {
                        Some(entry) => {
                            pages.insert(pg_4k, entry);
                        }
                        None => {
                            pages.remove(&pg_4k);
                        }
                    }
                }
                let live_backed = capture_live_backed(&backed, host_page, Some(prev_img));
                return PageImage {
                    mapped_bytes: mapped,
                    pages,
                    live_backed,
                    source_state: next_state,
                };
            }
        }

        Self::capture_bytecode_mem_full(bmem, mapped, &prots, &backed, prev, next_state)
    }

    fn capture_bytecode_mem_full(
        bmem: &BytecodeMem,
        mapped: u64,
        prots: &[PageProt],
        backed: &BTreeMap<u64, BackedPage>,
        prev: Option<&PageImage>,
        source_state: Option<(u64, u64)>,
    ) -> PageImage {
        let host_page = bmem.page_size();
        let npages_4k = mapped.div_ceil(PAGE_SIZE);
        let mut pages = BTreeMap::new();
        let mut buf = [0u8; PAGE];

        for pg_4k in 0..npages_4k {
            let off = pg_4k * PAGE_SIZE;
            let hp = off / host_page;
            if backed.contains_key(&hp) {
                continue;
            }
            let prot = prots.get(hp as usize).copied().unwrap_or(PageProt::None);
            let prev_entry = prev.and_then(|p| p.pages.get(&pg_4k));
            if let Some(entry) =
                capture_one_anon_4k(bmem, pg_4k, mapped, prot, prev_entry, &mut buf)
            {
                pages.insert(pg_4k, entry);
            }
        }

        let live_backed = capture_live_backed(backed, host_page, prev);
        PageImage {
            mapped_bytes: mapped,
            pages,
            live_backed,
            source_state,
        }
    }

    /// Restore this image (anonymous pages, protections, mapped extent, and live §13 `SharedRegion`
    /// aliases + bytes) into `bmem` in-place, taking the `O(|dirty|)` dirty-page fast path when
    /// `bmem`'s dirty bitmap is synchronized with `self` (`#3337`).
    ///
    /// Returns `false` if `self.mapped_bytes` exceeds `bmem`'s reservation or cannot be backed.
    pub fn restore_bytecode_mem(&self, bmem: &BytecodeMem) -> bool {
        self.restore_bytecode_mem_inner(bmem).0
    }

    /// Like [`Self::restore_bytecode_mem`], and re-synchronizes `self`'s `(map_version,
    /// dirty_epoch)` cursor with `bmem` after restoring so consecutive rewinds to this same
    /// checkpoint continue hitting the `O(|dirty|)` dirty-page fast path (`#3337`).
    ///
    /// Returns `(ok, used_dirty_fast_path)`.
    pub fn restore_bytecode_mem_tracked(&mut self, bmem: &BytecodeMem) -> (bool, bool) {
        let (ok, fast) = self.restore_bytecode_mem_inner(bmem);
        if ok && bmem.is_dirty_tracking_enabled() {
            self.source_state = Some((bmem.map_version(), bmem.dirty_epoch()));
        }
        (ok, fast)
    }

    fn restore_bytecode_mem_inner(&self, bmem: &BytecodeMem) -> (bool, bool) {
        let null_guard = bmem.null_guard();
        let region = bmem.region();

        // Fast path (#3337): if `bmem` has dirty tracking armed and no page-map / extent / alias
        // changes occurred since this `PageImage` was captured (or last restored), restore ONLY
        // the 4 KiB pages written since then — O(|dirty|) instead of scanning `[0, mapped_bytes)`.
        if bmem.is_dirty_tracking_enabled()
            && self.live_backed.is_empty()
            && !bmem.has_aliased()
            && bmem.mapped() == self.mapped_bytes
            && self.source_state == Some((bmem.map_version(), bmem.dirty_epoch()))
        {
            if let Some(dirty_pages) = bmem.take_dirty_pages() {
                for pg_4k in dirty_pages {
                    let off = pg_4k * PAGE_SIZE;
                    if off >= self.mapped_bytes {
                        continue;
                    }
                    let span = (self.mapped_bytes - off).min(PAGE_SIZE) as usize;
                    match self.pages.get(&pg_4k) {
                        Some(PageEntry::ReadWrite(bytes))
                        | Some(PageEntry::ReadOnly(Some(bytes))) => {
                            region.write_from(off, &bytes[..span]);
                        }
                        Some(PageEntry::ReadOnly(None)) | Some(PageEntry::Unmapped) | None => {
                            if off >= null_guard && !region.is_unallocated_at(off) {
                                region.zero(off, span as u64);
                            }
                        }
                        Some(PageEntry::Backed { .. }) => {}
                    }
                }
                bmem.clear_dirty_pages();
                return (true, true);
            }
        }

        if !bmem.ensure_mapped_backing(self.mapped_bytes) {
            return (false, false);
        }
        let host_page = bmem.page_size();
        let old_mapped = bmem.mapped();

        // Build live backed map and restore each aliased host page's SharedBacking contents.
        let mut backed_map: BTreeMap<u64, BackedPage> = BTreeMap::new();
        let mut backed_host_pages: BTreeSet<u64> = BTreeSet::new();
        let mut zero_host: Vec<u8> = Vec::new();
        for lb in &self.live_backed {
            backed_host_pages.insert(lb.host_page_idx);
            backed_map.insert(
                lb.host_page_idx,
                BackedPage {
                    backing: Arc::clone(&lb.backing),
                    region_off: lb.region_off,
                    writable: lb.writable,
                    max_writable: lb.max_writable,
                },
            );
            if let Some(bytes) = &lb.bytes {
                lb.backing.write_from(lb.region_off, bytes);
            } else {
                let len = lb.host_page_size as usize;
                if zero_host.len() != len {
                    zero_host.resize(len, 0);
                }
                lb.backing.write_from(lb.region_off, &zero_host);
            }
        }

        // Restore anonymous 4 KiB pages within `[0, self.mapped_bytes)`.
        let npages_4k = self.mapped_bytes.div_ceil(PAGE_SIZE);
        let mut scratch = [0u8; PAGE];
        for pg_4k in 0..npages_4k {
            let off = pg_4k * PAGE_SIZE;
            let hp = off / host_page;
            if backed_host_pages.contains(&hp) {
                continue;
            }
            let span = (self.mapped_bytes - off).min(PAGE_SIZE) as usize;
            match self.pages.get(&pg_4k) {
                Some(PageEntry::ReadWrite(bytes)) | Some(PageEntry::ReadOnly(Some(bytes))) => {
                    region.write_from(off, &bytes[..span]);
                }
                Some(PageEntry::ReadOnly(None)) | Some(PageEntry::Unmapped) | None => {
                    if off >= null_guard && !region.is_unallocated_at(off) {
                        region.read_into(off, &mut scratch[..span]);
                        if !is_all_zero(&scratch[..span]) {
                            region.zero(off, span as u64);
                        }
                    }
                }
                Some(PageEntry::Backed { .. }) => {}
            }
        }

        // Zero any shrunk tail `[self.mapped_bytes, old_mapped)`.
        if old_mapped > self.mapped_bytes {
            let tail_end = old_mapped.min(region.len());
            if tail_end > self.mapped_bytes {
                region.zero(self.mapped_bytes, tail_end - self.mapped_bytes);
            }
        }

        // Reconstruct host-page `prots` table (works identically on 4 KiB and 16 KiB hosts).
        let host_pages = self.mapped_bytes.div_ceil(host_page) as usize;
        let sub_per_host = (host_page / PAGE_SIZE).max(1);
        let mut prots = vec![PageProt::None; host_pages];
        for (hp, slot) in prots.iter_mut().enumerate() {
            let hp_u64 = hp as u64;
            if let Some(bp) = backed_map.get(&hp_u64) {
                *slot = if bp.writable {
                    PageProt::Rw
                } else {
                    PageProt::Ro
                };
                continue;
            }
            let first_4k = hp_u64 * sub_per_host;
            let last_4k = (first_4k + sub_per_host).min(npages_4k);
            let mut saw_rw = false;
            let mut saw_ro = false;
            for pg_4k in first_4k..last_4k {
                match self.pages.get(&pg_4k) {
                    None | Some(PageEntry::ReadWrite(_)) => saw_rw = true,
                    Some(PageEntry::ReadOnly(_)) => saw_ro = true,
                    Some(PageEntry::Backed { writable, .. }) => {
                        if *writable {
                            saw_rw = true;
                        } else {
                            saw_ro = true;
                        }
                    }
                    Some(PageEntry::Unmapped) => {}
                }
            }
            *slot = if saw_rw {
                PageProt::Rw
            } else if saw_ro {
                PageProt::Ro
            } else {
                PageProt::None
            };
        }

        bmem.apply_restored_layout(self.mapped_bytes, prots, backed_map);
        bmem.clear_dirty_pages();
        (true, false)
    }

    /// Capture any [`GuestMem`] (`BytecodeMem` or Cranelift `KernelMemory`) plus its serialized
    /// `BackedMapping`s into a canonical [`PageImage`] (replaces duplicated snapshot loops).
    pub fn capture_guest_mem(mem: &dyn GuestMem, backed: &[BackedMapping]) -> PageImage {
        let mapped = mem.window_size();
        let runs = mem.page_runs();
        let npages = mapped.div_ceil(PAGE_SIZE);
        let mut pages = BTreeMap::new();
        let mut buf = [0u8; PAGE];

        for idx in 0..npages {
            let off = idx * PAGE_SIZE;
            let span = (mapped - off).min(PAGE_SIZE) as usize;
            if let Some(bm) = backed
                .iter()
                .find(|b| idx >= b.start_page && idx < b.start_page + b.num_pages)
            {
                let delta = (idx - bm.start_page) * PAGE_SIZE;
                pages.insert(
                    idx,
                    PageEntry::Backed {
                        region_idx: bm.region_idx,
                        offset: bm.region_offset + delta,
                        writable: bm.writable,
                    },
                );
                continue;
            }
            buf[span..].fill(0);
            match prot_at(&runs, off) {
                PageProt::None => {
                    pages.insert(idx, PageEntry::Unmapped);
                }
                PageProt::Ro => {
                    if mem.read_bytes(off, &mut buf[..span]).is_ok() {
                        let payload = if is_all_zero(&buf) {
                            None
                        } else {
                            Some(Arc::from(buf.as_slice()))
                        };
                        pages.insert(idx, PageEntry::ReadOnly(payload));
                    } else {
                        pages.insert(idx, PageEntry::Unmapped);
                    }
                }
                PageProt::Rw => {
                    if mem.read_bytes(off, &mut buf[..span]).is_ok() && !is_all_zero(&buf) {
                        pages.insert(idx, PageEntry::ReadWrite(Arc::from(buf.as_slice())));
                    }
                }
            }
        }

        PageImage {
            mapped_bytes: mapped,
            pages,
            live_backed: Vec::new(),
            source_state: None,
        }
    }

    /// Capture a Cranelift [`temen_jit::kernel_engine::KernelMemory`] using its opt-in native
    /// write-protect `DirtyBitmap` when armed and synchronized with `prev` (`#3314`).
    ///
    /// Reads only the 4 KiB pages dirtied since `prev`, sharing unchanged `Arc<[u8]>` payloads
    /// (and deduplicating untouched 4 KiB sub-pages on 16 KiB Apple Silicon host pages). Falls
    /// back transparently to a full compare-by-page scan (still sharing `Arc<[u8]>` against
    /// `prev`) whenever dirty tracking is unarmed, `prev` is `None`, `map_version` changed,
    /// `backed` is non-empty, or the bitmap overflowed.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn capture_kernel_mem_tracked(
        kmem: &temen_jit::kernel_engine::KernelMemory,
        backed: &[BackedMapping],
        prev: Option<&PageImage>,
    ) -> PageImage {
        let cur_epoch = kmem.dirty_epoch();
        let (mapped, map_ver, prots) = kmem.snapshot_state_meta();
        let can_incremental = backed.is_empty()
            && prev.is_some_and(|p| {
                p.mapped_bytes == mapped && p.source_state == Some((map_ver, cur_epoch))
            });
        let tracked = kmem.is_dirty_tracking_enabled();
        let dirty = if tracked {
            kmem.take_dirty_pages_and_rearm()
        } else {
            None
        };
        let next_state = tracked.then(|| (kmem.map_version(), kmem.dirty_epoch()));
        let host_page = kmem.page_size();

        let capture_one = |pg_4k: u64,
                           prot: PageProt,
                           prev_entry: Option<&PageEntry>,
                           buf: &mut [u8; PAGE]|
         -> Option<PageEntry> {
            let off = pg_4k * PAGE_SIZE;
            let span = (mapped - off).min(PAGE_SIZE) as usize;
            buf[span..].fill(0);
            match prot {
                PageProt::None => Some(PageEntry::Unmapped),
                PageProt::Ro => {
                    if kmem.read_bytes(off, &mut buf[..span]).is_ok() {
                        if is_all_zero(buf) {
                            Some(PageEntry::ReadOnly(None))
                        } else {
                            let prev_arc = match prev_entry {
                                Some(PageEntry::ReadOnly(Some(a))) => Some(a),
                                _ => None,
                            };
                            Some(PageEntry::ReadOnly(Some(reuse_or_alloc(buf, prev_arc))))
                        }
                    } else {
                        Some(PageEntry::Unmapped)
                    }
                }
                PageProt::Rw => {
                    if kmem.read_bytes(off, &mut buf[..span]).is_ok() && !is_all_zero(buf) {
                        let prev_arc = match prev_entry {
                            Some(PageEntry::ReadWrite(a)) => Some(a),
                            _ => None,
                        };
                        Some(PageEntry::ReadWrite(reuse_or_alloc(buf, prev_arc)))
                    } else {
                        None
                    }
                }
            }
        };

        if can_incremental {
            if let (Some(prev_img), Some(dirty_pages)) = (prev, dirty) {
                let mut pages = prev_img.pages.clone();
                let mut buf = [0u8; PAGE];
                for pg_4k in dirty_pages {
                    let off = pg_4k * PAGE_SIZE;
                    if off >= mapped {
                        continue;
                    }
                    let hp = (off / host_page) as usize;
                    let prot = prots.get(hp).copied().unwrap_or(PageProt::None);
                    match capture_one(pg_4k, prot, prev_img.pages.get(&pg_4k), &mut buf) {
                        Some(entry) => {
                            pages.insert(pg_4k, entry);
                        }
                        None => {
                            pages.remove(&pg_4k);
                        }
                    }
                }
                return PageImage {
                    mapped_bytes: mapped,
                    pages,
                    live_backed: Vec::new(),
                    source_state: next_state,
                };
            }
        }

        // Full compare-by-page fallback (still deduplicating unchanged pages against `prev`).
        let npages = mapped.div_ceil(PAGE_SIZE);
        let mut pages = BTreeMap::new();
        let mut buf = [0u8; PAGE];
        for idx in 0..npages {
            let off = idx * PAGE_SIZE;
            if let Some(bm) = backed
                .iter()
                .find(|b| idx >= b.start_page && idx < b.start_page + b.num_pages)
            {
                let delta = (idx - bm.start_page) * PAGE_SIZE;
                pages.insert(
                    idx,
                    PageEntry::Backed {
                        region_idx: bm.region_idx,
                        offset: bm.region_offset + delta,
                        writable: bm.writable,
                    },
                );
                continue;
            }
            let hp = (off / host_page) as usize;
            let prot = prots.get(hp).copied().unwrap_or(PageProt::None);
            let prev_entry = prev.and_then(|p| p.pages.get(&idx));
            if let Some(entry) = capture_one(idx, prot, prev_entry, &mut buf) {
                pages.insert(idx, entry);
            }
        }

        PageImage {
            mapped_bytes: mapped,
            pages,
            live_backed: Vec::new(),
            source_state: next_state,
        }
    }

    fn entry_eq_fast(a: &PageEntry, b: &PageEntry) -> bool {
        match (a, b) {
            (PageEntry::ReadWrite(x), PageEntry::ReadWrite(y)) => Arc::ptr_eq(x, y) || **x == **y,
            (PageEntry::ReadOnly(Some(x)), PageEntry::ReadOnly(Some(y))) => {
                Arc::ptr_eq(x, y) || **x == **y
            }
            (PageEntry::ReadOnly(None), PageEntry::ReadOnly(None))
            | (PageEntry::Unmapped, PageEntry::Unmapped) => true,
            (
                PageEntry::Backed {
                    region_idx: r1,
                    offset: o1,
                    writable: w1,
                },
                PageEntry::Backed {
                    region_idx: r2,
                    offset: o2,
                    writable: w2,
                },
            ) => r1 == r2 && o1 == o2 && w1 == w2,
            _ => false,
        }
    }

    fn entry_to_snap_state(entry: &PageEntry) -> PageSnapState {
        match entry {
            PageEntry::ReadWrite(bytes) => PageSnapState::ReadWrite(Some(bytes.to_vec())),
            PageEntry::ReadOnly(opt) => PageSnapState::ReadOnly(opt.as_ref().map(|b| b.to_vec())),
            PageEntry::Unmapped => PageSnapState::Unmapped,
            PageEntry::Backed {
                region_idx,
                offset,
                writable,
            } => PageSnapState::Backed {
                region_idx: *region_idx,
                offset: *offset,
                writable: *writable,
            },
        }
    }

    /// Encode this image's sparse 4 KiB page table into canonical wire [`PageSnap`]s (already
    /// sorted by `page_idx` and zero-elided).
    pub fn to_page_snaps(&self) -> Vec<PageSnap> {
        let mut out = Vec::with_capacity(self.pages.len());
        for (&page_idx, entry) in &self.pages {
            out.push(PageSnap {
                page_idx,
                state: Self::entry_to_snap_state(entry),
            });
        }
        out
    }

    /// Compute the minimal canonical wire [`PageSnap`] delta transforming `base` into `self`,
    /// using `Arc::ptr_eq` to skip pointer-shared clean pages in O(1) without touching their
    /// 4 KiB payloads (`#3314`).
    pub fn diff_against(&self, base: &PageImage) -> Vec<PageSnap> {
        let base_max = base.mapped_bytes.div_ceil(PAGE_SIZE);
        let self_max = self.mapped_bytes.div_ceil(PAGE_SIZE);
        let mut delta = Vec::new();

        for (&pg, entry) in &self.pages {
            if pg >= self_max {
                continue;
            }
            let same = pg < base_max
                && base
                    .pages
                    .get(&pg)
                    .is_some_and(|prev| Self::entry_eq_fast(entry, prev));
            if !same {
                delta.push(PageSnap {
                    page_idx: pg,
                    state: Self::entry_to_snap_state(entry),
                });
            }
        }

        // Pages present in `base` (< `self_max`) that became all-zero `ReadWrite` (absent) in
        // `self` require an explicit `ReadWrite(None)` tombstone.
        for &pg in base.pages.keys() {
            if pg < base_max && pg < self_max && !self.pages.contains_key(&pg) {
                delta.push(PageSnap {
                    page_idx: pg,
                    state: PageSnapState::ReadWrite(None),
                });
            }
        }

        delta.sort_by_key(|p| p.page_idx);
        delta
    }

    /// Decode and validate wire [`PageSnap`]s into a [`PageImage`] (fail-closed on out-of-bounds
    /// indices or malformed page payload lengths).
    pub fn from_page_snaps(
        mapped_bytes: u64,
        snaps: &[PageSnap],
    ) -> Result<PageImage, RuntimeSnapshotError> {
        let total_4k = mapped_bytes.div_ceil(PAGE_SIZE) as usize;
        let mut pages = BTreeMap::new();
        for p in snaps {
            let off = p
                .page_idx
                .checked_mul(PAGE_SIZE)
                .ok_or(RuntimeSnapshotError::Malformed("page_idx overflow"))?;
            if off >= mapped_bytes || (p.page_idx as usize) >= total_4k {
                return Err(RuntimeSnapshotError::Malformed(
                    "page_idx past mapped_bytes",
                ));
            }
            match &p.state {
                PageSnapState::ReadWrite(opt_bytes) => {
                    if let Some(bytes) = opt_bytes {
                        if bytes.len() != PAGE {
                            return Err(RuntimeSnapshotError::Malformed("bad RW page payload len"));
                        }
                        if !is_all_zero(bytes) {
                            pages.insert(
                                p.page_idx,
                                PageEntry::ReadWrite(Arc::from(bytes.as_slice())),
                            );
                        } else {
                            pages.remove(&p.page_idx);
                        }
                    } else {
                        pages.remove(&p.page_idx);
                    }
                }
                PageSnapState::ReadOnly(opt_bytes) => {
                    let payload = match opt_bytes {
                        Some(bytes) => {
                            if bytes.len() != PAGE {
                                return Err(RuntimeSnapshotError::Malformed(
                                    "bad RO page payload len",
                                ));
                            }
                            if is_all_zero(bytes) {
                                None
                            } else {
                                Some(Arc::from(bytes.as_slice()))
                            }
                        }
                        None => None,
                    };
                    pages.insert(p.page_idx, PageEntry::ReadOnly(payload));
                }
                PageSnapState::Unmapped => {
                    pages.insert(p.page_idx, PageEntry::Unmapped);
                }
                PageSnapState::Backed {
                    region_idx,
                    offset,
                    writable,
                } => {
                    if off.checked_add(PAGE_SIZE).is_none_or(|e| e > mapped_bytes) {
                        return Err(RuntimeSnapshotError::Malformed(
                            "backed page past mapped_bytes",
                        ));
                    }
                    pages.insert(
                        p.page_idx,
                        PageEntry::Backed {
                            region_idx: *region_idx,
                            offset: *offset,
                            writable: *writable,
                        },
                    );
                }
            }
        }
        Ok(PageImage {
            mapped_bytes,
            pages,
            live_backed: Vec::new(),
            source_state: None,
        })
    }

    /// Restore this [`PageImage`] onto any fresh [`GuestMem`] (`BytecodeMem` or `KernelMemory`),
    /// growing past declared initial memory, reconciling 4 KiB sub-pages onto 4 KiB or 16 KiB
    /// host pages, and re-aliasing contiguous `PageEntry::Backed` runs onto `live_regions` when
    /// provided (`#2628`, `#3191`, `#3317`).
    pub fn restore_guest_mem_with_regions(
        &self,
        mem: &dyn GuestMem,
        regions: &[RegionSnap],
        live_regions: Option<&[Arc<RuntimeSharedRegion>]>,
    ) -> Result<(), RuntimeSnapshotError> {
        let mapped_bytes = self.mapped_bytes;
        if mapped_bytes > mem.reserved_size() {
            return Err(RuntimeSnapshotError::Malformed(
                "snapshot mapped_bytes exceeds window reservation",
            ));
        }
        if mapped_bytes > mem.window_size() {
            mem.grow(mapped_bytes)
                .map_err(|_| RuntimeSnapshotError::Malformed("failed to grow restored window"))?;
        }

        let host_page = mem.page_size().max(PAGE_SIZE);
        let host_pages = mapped_bytes.div_ceil(host_page) as usize;
        let guard = temen_ir::module_null_guard();
        let null_guard = if guard > 0 && guard <= mapped_bytes {
            guard
        } else {
            0
        };
        let mut final_prots: Vec<PageProt> = vec![PageProt::Rw; host_pages];
        let guard_hpages = (null_guard / host_page) as usize;
        for p in final_prots.iter_mut().take(guard_hpages.min(host_pages)) {
            *p = PageProt::None;
        }

        let mut saw_rw = vec![false; host_pages];
        let mut saw_ro = vec![false; host_pages];
        let mut saw_none = vec![false; host_pages];
        let mut is_live_backed = vec![false; host_pages];

        if mapped_bytes > null_guard {
            let rw_start = null_guard.div_ceil(host_page) * host_page;
            let rw_end = (mapped_bytes / host_page) * host_page;
            if rw_end > rw_start {
                let _ = mem.protect(rw_start, rw_end - rw_start, PageProt::Rw);
            }
        }

        let total_4k = mapped_bytes.div_ceil(PAGE_SIZE) as usize;
        let mut explicit_4k = vec![false; total_4k];
        let mut live_backed_pages: Vec<(u64, u32, u64, bool)> = Vec::new();

        for (&page_idx, entry) in &self.pages {
            let off = page_idx
                .checked_mul(PAGE_SIZE)
                .ok_or(RuntimeSnapshotError::Malformed("page_idx overflow"))?;
            if off >= mapped_bytes || (page_idx as usize) >= total_4k {
                return Err(RuntimeSnapshotError::Malformed(
                    "page_idx past mapped_bytes",
                ));
            }
            let write_len = (mapped_bytes - off).min(PAGE_SIZE) as usize;
            explicit_4k[page_idx as usize] = true;
            let hp = (off / host_page) as usize;
            match entry {
                PageEntry::ReadWrite(bytes) => {
                    saw_rw[hp] = true;
                    if bytes.len() != PAGE {
                        return Err(RuntimeSnapshotError::Malformed("bad RW page payload len"));
                    }
                    if off >= null_guard {
                        mem.write_bytes(off, &bytes[..write_len]).map_err(|_| {
                            RuntimeSnapshotError::Malformed("write_bytes failed on RW page")
                        })?;
                    }
                }
                PageEntry::ReadOnly(opt_bytes) => {
                    saw_ro[hp] = true;
                    if let Some(bytes) = opt_bytes {
                        if bytes.len() != PAGE {
                            return Err(RuntimeSnapshotError::Malformed("bad RO page payload len"));
                        }
                        if off >= null_guard {
                            mem.write_bytes(off, &bytes[..write_len]).map_err(|_| {
                                RuntimeSnapshotError::Malformed("write_bytes failed on RO page")
                            })?;
                        }
                    }
                }
                PageEntry::Unmapped => {
                    saw_none[hp] = true;
                }
                PageEntry::Backed {
                    region_idx,
                    offset,
                    writable,
                } => {
                    if off.checked_add(PAGE_SIZE).is_none_or(|e| e > mapped_bytes) {
                        return Err(RuntimeSnapshotError::Malformed(
                            "backed page past mapped_bytes",
                        ));
                    }
                    let reg = regions
                        .get(*region_idx as usize)
                        .ok_or(RuntimeSnapshotError::Malformed("backed region_idx OOB"))?;
                    let end = offset
                        .checked_add(PAGE_SIZE)
                        .ok_or(RuntimeSnapshotError::Malformed("backed offset overflow"))?;
                    if (end as usize) > reg.bytes.len() {
                        return Err(RuntimeSnapshotError::Malformed(
                            "backed span exceeds region bytes",
                        ));
                    }
                    if live_regions.is_some() {
                        is_live_backed[hp] = true;
                        if off >= null_guard {
                            live_backed_pages.push((off, *region_idx, *offset, *writable));
                        }
                    } else {
                        if *writable {
                            saw_rw[hp] = true;
                        } else {
                            saw_ro[hp] = true;
                        }
                        if off >= null_guard {
                            mem.write_bytes(off, &reg.bytes[*offset as usize..end as usize])
                                .map_err(|_| {
                                    RuntimeSnapshotError::Malformed(
                                        "write_bytes failed on Backed page",
                                    )
                                })?;
                        }
                    }
                }
            }
        }

        // Any unmentioned 4 KiB page is an elided zero RW page.
        for (i, &ex) in explicit_4k.iter().enumerate() {
            if !ex {
                let off = (i as u64) * PAGE_SIZE;
                let hp = (off / host_page) as usize;
                saw_rw[hp] = true;
            }
        }

        // Apply final host-page protections on non-live-backed pages first.
        for hp in 0..host_pages {
            if is_live_backed[hp] {
                continue;
            }
            let off = (hp as u64) * host_page;
            if off < null_guard {
                final_prots[hp] = PageProt::None;
            } else if saw_rw[hp] {
                final_prots[hp] = PageProt::Rw;
            } else if saw_ro[hp] {
                final_prots[hp] = PageProt::Ro;
            } else if saw_none[hp] {
                final_prots[hp] = PageProt::None;
            }
            if final_prots[hp] != PageProt::Rw && off + host_page <= mapped_bytes {
                mem.protect(off, host_page, final_prots[hp]).map_err(|_| {
                    RuntimeSnapshotError::Malformed("protect failed on restored page")
                })?;
            }
        }

        // Re-alias contiguous `PageEntry::Backed` runs onto live `RuntimeSharedRegion`s.
        if let Some(live) = live_regions {
            live_backed_pages.sort_by_key(|x| x.0);
            let mut runs: Vec<(u64, u32, u64, u64, bool)> = Vec::new();
            for (win_off, ridx, roff, writable) in live_backed_pages {
                if let Some(last) = runs.last_mut() {
                    if last.0 + last.3 == win_off
                        && last.1 == ridx
                        && last.2 + last.3 == roff
                        && last.4 == writable
                    {
                        last.3 += PAGE_SIZE;
                        continue;
                    }
                }
                runs.push((win_off, ridx, roff, PAGE_SIZE, writable));
            }
            for (win_off, ridx, roff, len, writable) in runs {
                let reg = live
                    .get(ridx as usize)
                    .ok_or(RuntimeSnapshotError::Malformed("live region_idx OOB"))?;
                let backing: Arc<dyn SharedBacking> = Arc::clone(reg) as Arc<dyn SharedBacking>;
                mem.map_region(win_off, roff, len, writable, backing)
                    .map_err(|_| RuntimeSnapshotError::Malformed("map_region failed on thaw"))?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moment::Moment;
    use temen_mem::{host_page_size, Region, RmwOp};

    fn make_mem(initial_log2: u8, reserved_log2: u8, growable: bool) -> Arc<BytecodeMem> {
        let page = host_page_size();
        let region = if growable {
            Arc::new(Region::growable(1u64 << initial_log2, page).expect("growable"))
        } else {
            Arc::new(Region::new(1u64 << reserved_log2, page))
        };
        BytecodeMem::new_over_region(region, initial_log2, reserved_log2, &[]).expect("BytecodeMem")
    }

    fn xs(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn page_image_dirty_tracking_matches_full_capture_and_restore() {
        let page = host_page_size();
        let gran = temen_mem::host_region_granularity().max(page);
        let guard = temen_ir::module_null_guard();
        let base_off = guard.max(gran);

        for growable in [false, true] {
            let tracked = make_mem(19, 20, growable);
            let oracle = make_mem(19, 20, growable);
            assert!(tracked.enable_dirty_tracking());
            assert!(!oracle.is_dirty_tracking_enabled());

            // SharedRegion alias on a granularity-aligned offset (4 KiB Linux, 16 KiB macOS, 64 KiB Windows).
            let zeros = vec![0u8; gran as usize];
            let reg_t =
                RuntimeSharedRegion::from_bytes(&zeros, 101, temen_kernel::MemSpaceId(101), false)
                    .expect("region tracked");
            let reg_o =
                RuntimeSharedRegion::from_bytes(&zeros, 101, temen_kernel::MemSpaceId(101), false)
                    .expect("region oracle");
            let alias_off = base_off + gran * 2;
            tracked
                .map_region(
                    alias_off,
                    0,
                    gran,
                    true,
                    Arc::clone(&reg_t) as Arc<dyn SharedBacking>,
                )
                .expect("map_region tracked");
            oracle
                .map_region(
                    alias_off,
                    0,
                    gran,
                    true,
                    Arc::clone(&reg_o) as Arc<dyn SharedBacking>,
                )
                .expect("map_region oracle");

            let mut prev_tracked: Option<PageImage> = None;
            let mut prev_oracle: Option<PageImage> = None;
            let mut history_tracked: Vec<PageImage> = Vec::new();
            let mut history_oracle: Vec<PageImage> = Vec::new();

            let mut seed = 0xfeed_face_cafe_babe_u64 ^ (growable as u64);
            for step in 0..24 {
                let mapped = tracked.mapped();
                for _ in 0..6 {
                    let op = xs(&mut seed) % 8;
                    let rel = base_off + (xs(&mut seed) % (mapped - base_off - 64));
                    let rel_aligned = rel & !7;
                    // Skip the aliased region for raw region ops (tested via write_bytes below).
                    if rel_aligned >= alias_off && rel_aligned < alias_off + gran {
                        continue;
                    }
                    let val = xs(&mut seed);
                    match op {
                        0 => {
                            tracked.region().set_byte(rel_aligned, val as u8);
                            oracle.region().set_byte(rel_aligned, val as u8);
                        }
                        1 => {
                            let w = [1u32, 2, 4, 8][(xs(&mut seed) % 4) as usize];
                            tracked.region().write_word(rel_aligned, w, val);
                            oracle.region().write_word(rel_aligned, w, val);
                        }
                        2 => {
                            let len = (xs(&mut seed) % 32) + 1;
                            tracked.region().fill(rel_aligned, len, val as u8);
                            oracle.region().fill(rel_aligned, len, val as u8);
                        }
                        3 => {
                            let len = (xs(&mut seed) % 24) + 1;
                            tracked.region().zero(rel_aligned, len);
                            oracle.region().zero(rel_aligned, len);
                        }
                        4 => {
                            let dst = base_off + ((xs(&mut seed) % (mapped - base_off - 64)) & !7);
                            if dst < alias_off || dst >= alias_off + gran {
                                tracked.region().copy_within(dst, rel_aligned, 16);
                                oracle.region().copy_within(dst, rel_aligned, 16);
                            }
                        }
                        5 => {
                            let bytes = val.to_le_bytes();
                            tracked.region().write_from(rel_aligned, &bytes);
                            oracle.region().write_from(rel_aligned, &bytes);
                        }
                        6 => {
                            tracked.region().atomic_store(rel_aligned, 8, val);
                            oracle.region().atomic_store(rel_aligned, 8, val);
                        }
                        _ => {
                            let _ = tracked.region().atomic_rmw(rel_aligned, 8, RmwOp::Add, val);
                            let _ = oracle.region().atomic_rmw(rel_aligned, 8, RmwOp::Add, val);
                            let _ =
                                tracked
                                    .region()
                                    .atomic_cmpxchg(rel_aligned, 8, val, val ^ 0x55);
                            let _ = oracle
                                .region()
                                .atomic_cmpxchg(rel_aligned, 8, val, val ^ 0x55);
                        }
                    }
                }
                // Mutate the aliased SharedRegion page directly on every odd step.
                if step % 2 == 1 {
                    let b = (step as u64).to_le_bytes();
                    tracked
                        .write_bytes(alias_off + 16, &b)
                        .expect("write alias t");
                    oracle
                        .write_bytes(alias_off + 16, &b)
                        .expect("write alias o");
                }
                // Exercise map_version changes (protect + grow) mid-sequence.
                if step == 7 {
                    tracked.protect(base_off, page, PageProt::Ro).expect("ro t");
                    oracle.protect(base_off, page, PageProt::Ro).expect("ro o");
                }
                if step == 12 {
                    tracked.protect(base_off, page, PageProt::Rw).expect("rw t");
                    oracle.protect(base_off, page, PageProt::Rw).expect("rw o");
                }
                if step == 15 {
                    let grown = tracked.mapped() + page * 2;
                    tracked.grow(grown).expect("grow t");
                    oracle.grow(grown).expect("grow o");
                    tracked
                        .write_bytes(grown - page + 8, &0xdead_beef_u64.to_le_bytes())
                        .expect("write grown t");
                    oracle
                        .write_bytes(grown - page + 8, &0xdead_beef_u64.to_le_bytes())
                        .expect("write grown o");
                }
                // Interleave an untracked read-only capture (must NOT corrupt tracked dirty_epoch).
                if step == 10 {
                    let ro_snap = PageImage::capture_bytecode_mem(&tracked, None);
                    assert_eq!(ro_snap.mapped_bytes(), tracked.mapped());
                }

                let img_t =
                    PageImage::capture_bytecode_mem_tracked(&tracked, prev_tracked.as_ref());
                let img_o = PageImage::capture_bytecode_mem(&oracle, prev_oracle.as_ref());
                assert_eq!(img_t.mapped_bytes(), img_o.mapped_bytes());
                assert_eq!(
                    img_t.to_page_snaps(),
                    img_o.to_page_snaps(),
                    "dirty-tracked PageImage diverged from full capture at step {step} (growable={growable})"
                );
                assert_eq!(img_t.live_backed().len(), img_o.live_backed().len());
                for (lt, lo) in img_t.live_backed().iter().zip(img_o.live_backed().iter()) {
                    assert_eq!(lt.bytes.as_deref(), lo.bytes.as_deref());
                }

                prev_tracked = Some(img_t.clone());
                prev_oracle = Some(img_o.clone());
                history_tracked.push(img_t);
                history_oracle.push(img_o);
            }

            // Rewind to an earlier step, verify exact byte + prot restoration, then keep mutating
            // and capturing incrementally (self-healing after restore).
            assert!(history_tracked[5].restore_bytecode_mem(&tracked));
            assert!(history_oracle[5].restore_bytecode_mem(&oracle));
            assert_eq!(tracked.mapped(), oracle.mapped());
            assert_eq!(tracked.page_runs(), oracle.page_runs());
            let mut bt = vec![0u8; (tracked.mapped() - base_off) as usize];
            let mut bo = vec![0u8; (oracle.mapped() - base_off) as usize];
            tracked.read_bytes_debug(base_off, &mut bt).expect("read t");
            oracle.read_bytes_debug(base_off, &mut bo).expect("read o");
            assert_eq!(bt, bo, "restored bytes must match oracle byte-for-byte");

            // Post-rewind incremental capture must self-heal and still match oracle.
            tracked
                .write_bytes(base_off + 32, &[0xAB; 16])
                .expect("post-rewind write t");
            oracle
                .write_bytes(base_off + 32, &[0xAB; 16])
                .expect("post-rewind write o");
            let post_t =
                PageImage::capture_bytecode_mem_tracked(&tracked, Some(&history_tracked[5]));
            let post_o = PageImage::capture_bytecode_mem(&oracle, Some(&history_oracle[5]));
            assert_eq!(post_t.to_page_snaps(), post_o.to_page_snaps());
        }
    }

    #[test]
    fn dirty_page_tracking_is_inert_to_guest_observation() {
        let page = host_page_size();
        let guard = temen_ir::module_null_guard();
        let off = guard.max(page * 2);

        let a = make_mem(18, 20, false);
        let b = make_mem(18, 20, false);
        assert!(a.enable_dirty_tracking());
        assert!(!b.is_dirty_tracking_enabled());

        // Identical writes and protections on both.
        a.write_bytes(off, &[0x42; 128]).expect("write a");
        b.write_bytes(off, &[0x42; 128]).expect("write b");
        a.protect(off + page, page, PageProt::Ro).expect("prot a");
        b.protect(off + page, page, PageProt::Ro).expect("prot b");

        // Invariant #9b: dirty tracking must be 100% invisible to all guest-observable queries.
        assert_eq!(a.mapped(), b.mapped());
        assert_eq!(a.map_info(), b.map_info());
        assert_eq!(a.page_runs(), b.page_runs());
        assert_eq!(a.scalar_extent(), b.scalar_extent());
        assert_eq!(a.has_aliased(), b.has_aliased());
        let mut ba = vec![0u8; 256];
        let mut bb = vec![0u8; 256];
        a.read_bytes(off, &mut ba).expect("read a");
        b.read_bytes(off, &mut bb).expect("read b");
        assert_eq!(ba, bb);

        let dirty = a.take_dirty_pages().expect("tracked");
        assert!(!dirty.is_empty());
        // Draining dirty pages must also leave all guest-observable state identical.
        assert_eq!(a.map_info(), b.map_info());
        assert_eq!(a.page_runs(), b.page_runs());
        assert_eq!(a.scalar_extent(), b.scalar_extent());
    }

    #[test]
    fn moment_captures_and_restores_shared_region_aliases() {
        let page = host_page_size();
        let gran = temen_mem::host_region_granularity().max(page);
        let guard = temen_ir::module_null_guard();
        let anon_off = guard.max(gran);
        let alias_off = anon_off + gran;

        let mem = make_mem(19, 20, false);
        let zeros = vec![0u8; gran as usize];
        let reg = RuntimeSharedRegion::from_bytes(&zeros, 77, temen_kernel::MemSpaceId(77), false)
            .expect("region");
        mem.map_region(
            alias_off,
            0,
            gran,
            true,
            Arc::clone(&reg) as Arc<dyn SharedBacking>,
        )
        .expect("map_region");

        mem.write_bytes(anon_off, b"anon-before")
            .expect("write anon");
        mem.write_bytes(alias_off, b"region-before")
            .expect("write alias");

        // Moment::capture_mem must succeed even with a live SharedRegion alias (no Refusal::Region).
        let m = Moment::capture_mem(&mem, None, Vec::new()).expect("moment with SharedRegion");

        mem.write_bytes(anon_off, b"anon-MUTATE")
            .expect("mutate anon");
        mem.write_bytes(alias_off, b"region-MUTATE")
            .expect("mutate alias");
        assert!(m.restore_mem(&mem));

        let mut got_anon = [0u8; 11];
        let mut got_alias = [0u8; 13];
        mem.read_bytes(anon_off, &mut got_anon).expect("read anon");
        mem.read_bytes(alias_off, &mut got_alias)
            .expect("read alias");
        assert_eq!(&got_anon, b"anon-before");
        assert_eq!(&got_alias, b"region-before");
        assert!(mem.maps_region(77), "SharedRegion alias must stay mapped");
    }
}
