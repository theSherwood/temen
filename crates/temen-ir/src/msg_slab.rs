//! Lock-free `no_std` slab allocator for Universal B `<slot>.msg` `SharedRegion`s (`#3571`).
//!
//! Partitions a mapped `<slot>.msg` region of length `region_len` into up to 64 equal
//! 64-byte-aligned slabs tracked by a single `AtomicU64` occupancy bitmap (`trailing_zeros` +
//! `compare_exchange_weak`), mirroring `#2964`'s 64-slot lock-free serve stack pool. Usable by
//! `no_std` Rust guests and consumer runtime libraries (`unir`, `jacl_impl`) with zero
//! allocations and zero `unsafe`.

use core::sync::atomic::{AtomicU64, Ordering};

/// Maximum number of concurrent slabs tracked by a single [`MsgSlabPool`].
pub const MAX_MSG_SLABS: u32 = 64;

/// Required byte alignment of every slab inside `<slot>.msg` (one cache line).
pub const MSG_SLAB_ALIGN: u64 = 64;

/// One claimed slice of a `<slot>.msg` region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MsgSlab {
    /// Zero-based slab index in `0..pool.slab_count()`.
    pub idx: u32,
    /// Byte offset inside `<slot>.msg` (64-byte aligned) to pass to Universal B interface ops.
    pub off: u64,
    /// Byte capacity of this slab.
    pub cap: u64,
}

/// Lock-free bitmap slab allocator over a `<slot>.msg` region (`#3571`).
pub struct MsgSlabPool {
    mask: AtomicU64,
    nslabs: u32,
    slab_size: u64,
    region_len: u64,
}

impl MsgSlabPool {
    /// Partition a `<slot>.msg` region of `region_len` bytes into up to `desired_slabs`
    /// (clamped to `1..=64`) 64-byte-aligned slabs. Returns `None` if `region_len < 64`.
    pub fn new(region_len: u64, desired_slabs: u32) -> Option<Self> {
        if region_len < MSG_SLAB_ALIGN {
            return None;
        }
        let mut n = desired_slabs.clamp(1, MAX_MSG_SLABS);
        while n > 1 && (region_len / u64::from(n)) < MSG_SLAB_ALIGN {
            n -= 1;
        }
        let mut slab_size = (region_len / u64::from(n)) & !(MSG_SLAB_ALIGN - 1);
        if slab_size < MSG_SLAB_ALIGN {
            n = 1;
            slab_size = region_len;
        }
        Some(Self {
            mask: AtomicU64::new(0),
            nslabs: n,
            slab_size,
            region_len,
        })
    }

    #[inline]
    pub fn slab_count(&self) -> u32 {
        self.nslabs
    }

    #[inline]
    pub fn slab_size(&self) -> u64 {
        self.slab_size
    }

    #[inline]
    pub fn region_len(&self) -> u64 {
        self.region_len
    }

    #[inline]
    fn full_mask(&self) -> u64 {
        if self.nslabs >= 64 {
            u64::MAX
        } else {
            (1u64 << self.nslabs) - 1
        }
    }

    /// Lock-free non-blocking claim of a disjoint 64-byte-aligned slab.
    /// Returns `None` if all `slab_count()` slabs are currently claimed.
    pub fn try_alloc(&self) -> Option<MsgSlab> {
        let full = self.full_mask();
        let mut cur = self.mask.load(Ordering::Relaxed);
        loop {
            let avail = (!cur) & full;
            if avail == 0 {
                return None;
            }
            let idx = avail.trailing_zeros();
            let next = cur | (1u64 << idx);
            match self
                .mask
                .compare_exchange_weak(cur, next, Ordering::Acquire, Ordering::Relaxed)
            {
                Ok(_) => {
                    return Some(MsgSlab {
                        idx,
                        off: u64::from(idx) * self.slab_size,
                        cap: self.slab_size,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Release a previously claimed slab.
    pub fn free(&self, slab: MsgSlab) {
        if slab.idx < self.nslabs {
            self.mask.fetch_and(!(1u64 << slab.idx), Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partitions_and_reclaims_all_slabs_disjointly() {
        let pool = MsgSlabPool::new(64 * 1024, 16).expect("64 KiB / 16");
        assert_eq!(pool.slab_count(), 16);
        assert_eq!(pool.slab_size(), 4096);
        let mut held = alloc::vec::Vec::new();
        for i in 0..16 {
            let s = pool.try_alloc().expect("slab");
            assert_eq!(s.idx, i);
            assert_eq!(s.off, u64::from(i) * 4096);
            assert_eq!(s.off % MSG_SLAB_ALIGN, 0);
            assert_eq!(s.cap, 4096);
            held.push(s);
        }
        assert_eq!(pool.try_alloc(), None, "17th claim exhausted");
        pool.free(held[5]);
        let reused = pool.try_alloc().expect("reused slab 5");
        assert_eq!(reused.idx, 5);
        assert_eq!(reused.off, 5 * 4096);
    }

    #[test]
    fn handles_64_slabs_and_tiny_regions() {
        assert!(MsgSlabPool::new(32, 4).is_none());
        let p64 = MsgSlabPool::new(64 * 1024, 64).expect("64 slabs");
        assert_eq!(p64.slab_count(), 64);
        assert_eq!(p64.slab_size(), 1024);
        for _ in 0..64 {
            assert!(p64.try_alloc().is_some());
        }
        assert!(p64.try_alloc().is_none());
    }
}
