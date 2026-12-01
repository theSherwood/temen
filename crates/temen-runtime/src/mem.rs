//! Safe [`GuestMem`] implementation for `Engine::Bytecode` (`#3200`).
//!
//! Wraps [`temen_mem::Region`] (lazy `mmap` on unix, lock-free `Sparse`/`Paged` on wasm/windows)
//! with dynamic `mapped` length tracking and per-4 KiB-page [`PageProt`] permissions so
//! `Engine::Bytecode` and `Engine::Cranelift` expose the exact same [`GuestMem`] contract to
//! capabilities and embedders (`#![forbid(unsafe_code)]`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use temen_bytecode::compile::InitialData;
use temen_bytecode::MemView;
use temen_kernel::{GuestMem, PageProt, PageRun, Trap};
use temen_mask::Window;
use temen_mem::Region;

const PAGE_SIZE: u64 = 4096;

/// Safe linear-memory window backing `Engine::Bytecode` and implementing [`GuestMem`].
pub struct BytecodeMem {
    region: Arc<Region>,
    reserved_log2: u8,
    reserved: u64,
    mapped: AtomicU64,
    prots: RwLock<Vec<PageProt>>,
    readonly_ranges: Vec<(u64, u64)>,
    null_guard: u64,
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
        let res_log2 = reserved_log2.max(initial_log2);
        let reserved_bytes = 1u64
            .checked_shl(u32::from(res_log2))
            .ok_or(Trap::MemoryFault)?;
        let region = Arc::new(Region::new(reserved_bytes, PAGE_SIZE));
        Self::new_over_region(region, initial_log2, res_log2, initial_data)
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
        let reserved_bytes = reserved_bytes.min(region.len()).max(initial_bytes);

        let npages = initial_bytes.div_ceil(PAGE_SIZE) as usize;
        let mut prots = vec![PageProt::Rw; npages];
        let mut readonly_ranges = Vec::new();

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
                readonly_ranges.push((d.offset, end));
                // Also mark page-aligned spans in `prots` so `page_runs()` reports them matching
                // `KernelMemory`.
                let aligned_off = d.offset & !(PAGE_SIZE - 1);
                let aligned_end = end.div_ceil(PAGE_SIZE) * PAGE_SIZE;
                let first_pg = (aligned_off / PAGE_SIZE) as usize;
                let last_pg = (aligned_end / PAGE_SIZE) as usize;
                for p in prots.iter_mut().take(last_pg.min(npages)).skip(first_pg) {
                    *p = PageProt::Ro;
                }
            }
        }

        // Invariant 13 (#1094): guard [0, POWERBOX_NULL_GUARD) when the window is at least that
        // large.
        let guard = temen_ir::module_null_guard();
        let null_guard = if guard > 0 && guard <= initial_bytes {
            let guard_pages = (guard / PAGE_SIZE) as usize;
            for p in prots.iter_mut().take(guard_pages.min(npages)) {
                *p = PageProt::None;
            }
            guard
        } else {
            0
        };

        Ok(Arc::new(BytecodeMem {
            region,
            reserved_log2: res_log2,
            reserved: reserved_bytes,
            mapped: AtomicU64::new(initial_bytes),
            prots: RwLock::new(prots),
            readonly_ranges,
            null_guard,
        }))
    }

    /// Deep-copy this linear memory window (bytes, dynamic `mapped` extent, per-page protections,
    /// and read-only ranges) for `fork()` (`#3202`). Zero pages stay unallocated in the new
    /// sparse `Region`.
    pub fn clone_snapshot(&self) -> Arc<BytecodeMem> {
        let prots = self.prots.read().unwrap_or_else(|e| e.into_inner()).clone();
        let mapped = self.mapped();
        let new_region = Arc::new(Region::new(self.reserved, PAGE_SIZE));
        let mut buf = [0u8; PAGE_SIZE as usize];
        let mut off = 0u64;
        for &prot in &prots {
            if off >= mapped {
                break;
            }
            if prot != PageProt::None {
                let len = (mapped - off).min(PAGE_SIZE) as usize;
                self.region.read_into(off, &mut buf[..len]);
                if buf[..len].iter().any(|&b| b != 0) {
                    new_region.write_from(off, &buf[..len]);
                }
            }
            off += PAGE_SIZE;
        }
        Arc::new(BytecodeMem {
            region: new_region,
            reserved_log2: self.reserved_log2,
            reserved: self.reserved,
            mapped: AtomicU64::new(mapped),
            prots: RwLock::new(prots),
            readonly_ranges: self.readonly_ranges.clone(),
            null_guard: self.null_guard,
        })
    }

    /// Restore this window's mapped extent, page protections, and non-zero bytes in-place from a
    /// previously captured [`Self::clone_snapshot`] (used by debugger checkpoint-ladder rollback).
    pub fn restore_from(&self, snap: &BytecodeMem) {
        let old_mapped = self.mapped();
        let snap_mapped = snap.mapped();
        let snap_prots = snap.prots.read().unwrap_or_else(|e| e.into_inner()).clone();
        let max_pages = old_mapped.max(snap_mapped).div_ceil(PAGE_SIZE);
        let zeros = [0u8; PAGE_SIZE as usize];
        let mut buf = [0u8; PAGE_SIZE as usize];
        for idx in 0..max_pages {
            let off = idx * PAGE_SIZE;
            if off < snap_mapped {
                let len = (snap_mapped - off).min(PAGE_SIZE) as usize;
                let prot = snap_prots
                    .get(idx as usize)
                    .copied()
                    .unwrap_or(PageProt::Rw);
                if prot != PageProt::None {
                    snap.region.read_into(off, &mut buf[..len]);
                    self.region.write_from(off, &buf[..len]);
                } else {
                    self.region.write_from(off, &zeros[..len]);
                }
            } else if off < old_mapped {
                let len = (old_mapped - off).min(PAGE_SIZE) as usize;
                self.region.write_from(off, &zeros[..len]);
            }
        }
        self.mapped.store(snap_mapped, Ordering::Release);
        *self.prots.write().unwrap_or_else(|e| e.into_inner()) = snap_prots;
    }

    #[inline]
    pub fn region(&self) -> &Arc<Region> {
        &self.region
    }

    #[inline]
    pub fn mapped(&self) -> u64 {
        self.mapped.load(Ordering::Acquire)
    }

    /// Borrow a [`MemView`] holding a shared read guard on page protections for one bytecode step.
    /// The read guard is dropped as soon as `f` returns, so capability handlers invoked between
    /// steps can call [`GuestMem::protect`] and [`GuestMem::grow`] without deadlocking.
    #[inline]
    pub(crate) fn with_mem_view<R>(&self, f: impl FnOnce(&MemView<'_>) -> R) -> R {
        let prots = self.prots.read().unwrap_or_else(|e| e.into_inner());
        let mapped = self.mapped();
        let view = MemView {
            region: Some(self.region.as_ref()),
            window: Some(Window::with_mapped(self.reserved_log2, mapped)),
            readonly_ranges: &self.readonly_ranges,
            page_prots: Some(prots.as_slice()),
            null_guard: self.null_guard,
        };
        f(&view)
    }

    /// Checked atomic load for `WaitIndex` futex compare predicates.
    pub(crate) fn atomic_load(&self, addr: u64, width64: bool) -> Option<u64> {
        let width = if width64 { 8u64 } else { 4u64 };
        let mapped = self.mapped();
        if addr < self.null_guard
            || !addr.is_multiple_of(width)
            || addr.checked_add(width).is_none_or(|e| e > mapped)
        {
            return None;
        }
        let prots = self.prots.read().unwrap_or_else(|e| e.into_inner());
        let pg = (addr / PAGE_SIZE) as usize;
        if matches!(
            prots.get(pg).copied().unwrap_or(PageProt::None),
            PageProt::None
        ) {
            return None;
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
        let first = (offset / PAGE_SIZE) as usize;
        let last = ((end - 1) / PAGE_SIZE) as usize;
        for pg in first..=last {
            match prots.get(pg).copied().unwrap_or(PageProt::None) {
                PageProt::None => return Err(Trap::MemoryFault),
                PageProt::Ro if write => return Err(Trap::MemoryFault),
                PageProt::Ro | PageProt::Rw => {}
            }
        }
        if write {
            for &(ro_start, ro_end) in &self.readonly_ranges {
                if offset < ro_end && end > ro_start {
                    return Err(Trap::MemoryFault);
                }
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
        PAGE_SIZE
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), Trap> {
        if out.is_empty() {
            return Ok(());
        }
        let prots = self.prots.read().unwrap_or_else(|e| e.into_inner());
        self.check_span_prots(&prots, offset, out.len() as u64, false)?;
        self.region.read_into(offset, out);
        Ok(())
    }

    fn write_bytes(&self, offset: u64, src: &[u8]) -> Result<(), Trap> {
        if src.is_empty() {
            return Ok(());
        }
        let prots = self.prots.read().unwrap_or_else(|e| e.into_inner());
        self.check_span_prots(&prots, offset, src.len() as u64, true)?;
        self.region.write_from(offset, src);
        Ok(())
    }

    fn protect(&self, offset: u64, len: u64, prot: PageProt) -> Result<(), Trap> {
        if len == 0 {
            return Ok(());
        }
        if !offset.is_multiple_of(PAGE_SIZE) || !len.is_multiple_of(PAGE_SIZE) {
            return Err(Trap::MemoryFault);
        }
        let end = offset.checked_add(len).ok_or(Trap::MemoryFault)?;
        let mut prots = self.prots.write().unwrap_or_else(|e| e.into_inner());
        if end > self.mapped() {
            return Err(Trap::MemoryFault);
        }
        let first = (offset / PAGE_SIZE) as usize;
        let last = (end / PAGE_SIZE) as usize;
        for p in prots.iter_mut().take(last).skip(first) {
            *p = prot;
        }
        Ok(())
    }

    fn grow(&self, new_size: u64) -> Result<u64, Trap> {
        let mut prots = self.prots.write().unwrap_or_else(|e| e.into_inner());
        let old = self.mapped();
        if new_size <= old {
            return Ok(old);
        }
        let rounded = new_size
            .checked_add(PAGE_SIZE - 1)
            .map(|x| x & !(PAGE_SIZE - 1))
            .ok_or(Trap::MemoryFault)?;
        if rounded > self.reserved {
            return Err(Trap::MemoryFault);
        }
        let target_pages = (rounded / PAGE_SIZE) as usize;
        if target_pages > prots.len() {
            prots.resize(target_pages, PageProt::Rw);
        }
        self.mapped.store(rounded, Ordering::Release);
        Ok(old)
    }

    fn page_runs(&self) -> Vec<PageRun> {
        let prots = self.prots.read().unwrap_or_else(|e| e.into_inner());
        let mut runs: Vec<PageRun> = Vec::new();
        for (i, &prot) in prots.iter().enumerate() {
            let start = (i as u64) * PAGE_SIZE;
            if let Some(last) = runs.last_mut() {
                if last.prot == prot {
                    last.len += PAGE_SIZE;
                    continue;
                }
            }
            runs.push(PageRun {
                start,
                len: PAGE_SIZE,
                prot,
            });
        }
        runs
    }
}
