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
use crate::Trap;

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

/// Safe, engine-agnostic interface to a domain's linear memory window.
pub trait GuestMem: Send + Sync {
    /// Current backed/mapped byte extent (`[0, window_size)`).
    fn window_size(&self) -> u64;

    /// Virtual reservation ceiling (`>= window_size`).
    fn reserved_size(&self) -> u64;

    /// Protection / growth granularity in bytes (power of two, typically 4096 or 16384).
    fn page_size(&self) -> u64;

    /// Copy `out.len()` guest bytes starting at `offset` into `out`.
    /// Traps `MemoryFault` if out of bounds, unmapped, or inside the NULL guard.
    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), Trap>;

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

#[cfg(all(test, not(loom)))]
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
}
