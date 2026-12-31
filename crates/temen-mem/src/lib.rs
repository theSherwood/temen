//! The shared guest-memory substrate (`DESIGN.md` §12/§13).
//!
//! A [`Region`] is the backing store for a guest window's **anonymous** pages: a flat,
//! demand-zeroed, raw-addressable byte range of the window's *reserved* size. Confinement/masking
//! (§4) is the caller's job ([`temen_mask::Window`]); a `Region` only sees an already-confined offset
//! and bounds-checks it against its own length as defense-in-depth.
//!
//! Why a separate crate: the parallel interpreter (and later the JIT) must run **multiple OS-thread
//! vCPUs over one shared region with real hardware atomics** (§12). A shared raw region + real
//! width-4/8 atomics inherently need `unsafe`, but the interpreter is the `#![forbid(unsafe_code)]`
//! reference oracle. So all the `unsafe` lives *here*, behind a safe API, and is audited/fuzzed in
//! isolation — exactly the role [`temen_mask`] plays for masking.
//!
//! ## Sharing across vCPUs
//!
//! A `Region` is [`Send`] + [`Sync`]: several vCPU threads hold `&Region` and run over the *one*
//! guest memory image — that shared image is what makes them threads of one guest rather than
//! isolated programs. Every accessor therefore takes `&self`. `Region` itself adds **no** locking or
//! ordering policy beyond what each op needs to be language-level sound; the concurrency *semantics*
//! (the memory model, scheduling, `wait`/`notify`) live above it. What each op guarantees:
//! - **atomic ops** (`atomic_*`) — real seq-cst hardware atomics; the sound primitive for concurrent
//!   access to a *shared* location.
//! - **single-byte plain ops** (`byte`/`set_byte`) — relaxed atomics, so even a same-byte race is
//!   *defined* (no UB), just unordered (the guest's responsibility, per the §12 C11-style model).
//! - **bulk ops** (`zero`/`read_into`) — control-plane (`map`/`unmap`/snapshot); they assume no
//!   concurrent access to *their own range*, which holds for steady-state guest execution.
//!
//! Beyond that, a guest data race corrupts only the guest's own confined memory and can never escape
//! the window (§12) — masking + bounds still gate every access.
//!
//! Three lazy backings:
//! - **`Mapped`** (unix): one anonymous `mmap` of the reserved size (lazy: pages cost nothing until
//!   touched, then the kernel zero-fills). Page-aligned, so **real** `AtomicU32`/`AtomicU64` ops
//!   (the §12 hardware atomics the JIT already emits) are sound on it. The substrate parallel
//!   execution runs on.
//! - **`Sparse`** (no `mmap`: wasm, native Windows; #1710): a two-level table of 64 KiB segments,
//!   each allocated zeroed on first write and installed with a compare-and-swap. The software
//!   stand-in for a page table: lock-free, with `Mapped`'s atomics (each segment is served by the
//!   raw body in `Shared`), but not contiguous, so not flat-addressable.
//! - **`Paged`**: a `BTreeMap` of zeroed pages behind a `Mutex`. Correct but serialized, and written
//!   in safe code: the reference every other backing is fuzzed against, and the fallback for a
//!   reservation too large for `Sparse`'s table.
//!
//! Plus two flat wrappers around the same raw accessor bodies: **`Shared`** (borrowed,
//! embedder-owned memory — the browser's window-in-linear-memory shape) and **`Owned`** (an
//! eagerly-allocated heap buffer — the portable flat backing a fork twin's private window needs
//! where the non-flat `Sparse` would apply, #816).
//!
//! And one **proxied** backing: **`Foreign`** (#1284, `DETACHED_JIT.md` §3.3) — a region whose bytes
//! live in memory this process cannot address (a detached child's own `WebAssembly.Memory` on
//! wasm32, where the engine's pointers are offsets into *its* one linear memory). Every accessor
//! calls through a caller-supplied [`ForeignOps`] table; the browser cdylib fills it with the
//! functions of a small wasm instance over that memory, a native test with a mock. Not flat-addressable (`raw_base` is `None`), so a
//! consumer that needs a `base + off` pointer view declines it, as for `Paged`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub mod shared_mem;
pub mod wasm_foreign;

pub use shared_mem::{host_page_size, host_region_granularity, SharedMem};

/// Canonical dirty-page tracking granularity (4 KiB, independent of host 4 KiB vs 16 KiB pages).
pub const DIRTY_PAGE_SIZE: u64 = 4096;
const DIRTY_PAGE_SHIFT: u32 = 12;
/// Cap the in-memory dirty-page bitmap at 4 GiB (1M 4 KiB pages = 128 KiB bitmap); writes beyond
/// this span set `overflow = true` so callers fall back cleanly to compare-by-page.
const MAX_DIRTY_BITMAP_PAGES: usize = 1 << 20;

/// Lock-free, async-signal-safe 4 KiB dirty-page bitmap shared by [`Region`] (software writes)
/// and Cranelift `KernelMemory` (native write-protect faults, `#3314`, Invariant #15).
///
/// [`DirtyBitmap::mark_range`] performs only atomic loads/stores/`fetch_or` with zero locks and
/// zero allocations, so it is safe to call directly from a Unix `SIGSEGV`/`SIGBUS` signal handler
/// or Windows Vectored Exception Handler.
pub struct DirtyBitmap {
    words: Vec<AtomicU64>,
    overflow: AtomicBool,
}

impl DirtyBitmap {
    /// Allocate a cleared bitmap covering at least `len_bytes` (capped at 4 GiB = 128 KiB bitmap).
    pub fn new(len_bytes: u64) -> Self {
        let pages =
            (len_bytes.div_ceil(DIRTY_PAGE_SIZE) as usize).clamp(64, MAX_DIRTY_BITMAP_PAGES);
        let nwords = pages.div_ceil(64);
        let mut words = Vec::with_capacity(nwords);
        for _ in 0..nwords {
            words.push(AtomicU64::new(0));
        }
        Self {
            words,
            overflow: AtomicBool::new(false),
        }
    }

    /// Maximum byte extent tracked before setting the overflow fallback bit.
    #[inline]
    pub fn capacity_bytes(&self) -> u64 {
        (self.words.len() as u64).saturating_mul(64 * DIRTY_PAGE_SIZE)
    }

    /// Mark all 4 KiB pages intersecting `[off, off + len)` dirty (lock-free, async-signal-safe).
    pub fn mark_range(&self, off: u64, len: u64) {
        if len == 0 {
            return;
        }
        let first_pg = (off >> DIRTY_PAGE_SHIFT) as usize;
        let last_pg = (off.saturating_add(len - 1) >> DIRTY_PAGE_SHIFT) as usize;
        let cap_pages = self.words.len() * 64;
        if last_pg >= cap_pages {
            self.overflow.store(true, Ordering::Release);
            return;
        }
        let first_word = first_pg >> 6;
        let last_word = last_pg >> 6;
        if first_word == last_word {
            let lo = first_pg & 63;
            let hi = last_pg & 63;
            let mask = if hi - lo == 63 {
                !0u64
            } else {
                ((1u64 << (hi - lo + 1)) - 1) << lo
            };
            let w = &self.words[first_word];
            if (w.load(Ordering::Relaxed) & mask) != mask {
                w.fetch_or(mask, Ordering::Release);
            }
            return;
        }
        let first_mask = !0u64 << (first_pg & 63);
        let w0 = &self.words[first_word];
        if (w0.load(Ordering::Relaxed) & first_mask) != first_mask {
            w0.fetch_or(first_mask, Ordering::Release);
        }
        for w in &self.words[first_word + 1..last_word] {
            if w.load(Ordering::Relaxed) != !0u64 {
                w.store(!0u64, Ordering::Release);
            }
        }
        let last_shift = 63 - (last_pg & 63);
        let last_mask = !0u64 >> last_shift;
        let wl = &self.words[last_word];
        if (wl.load(Ordering::Relaxed) & last_mask) != last_mask {
            wl.fetch_or(last_mask, Ordering::Release);
        }
    }

    /// Clear all recorded dirty bits and reset the overflow flag.
    pub fn clear(&self) {
        for w in &self.words {
            if w.load(Ordering::Relaxed) != 0 {
                w.store(0, Ordering::Release);
            }
        }
        self.overflow.store(false, Ordering::Release);
    }

    /// Force the next [`Self::take_pages`] to return `None` (full compare-by-page resync).
    #[inline]
    pub fn mark_all_dirty(&self) {
        self.overflow.store(true, Ordering::Release);
    }

    /// Atomically drain and return the sorted list of dirtied 4 KiB page indices in
    /// `[0, max_bytes)`. Returns `None` if overflowed or `max_bytes > capacity_bytes()`.
    pub fn take_pages(&self, max_bytes: u64) -> Option<Vec<u64>> {
        if self.overflow.swap(false, Ordering::AcqRel) || max_bytes > self.capacity_bytes() {
            self.clear();
            return None;
        }
        let max_pages = (max_bytes.div_ceil(DIRTY_PAGE_SIZE) as usize).min(self.words.len() * 64);
        let max_words = max_pages.div_ceil(64).min(self.words.len());
        let mut out = Vec::new();
        for (wi, w) in self.words[..max_words].iter().enumerate() {
            if w.load(Ordering::Relaxed) == 0 {
                continue;
            }
            let mut bits = w.swap(0, Ordering::AcqRel);
            let base_pg = (wi as u64) * 64;
            while bits != 0 {
                let tz = bits.trailing_zeros() as u64;
                let pg = base_pg + tz;
                if (pg as usize) < max_pages {
                    out.push(pg);
                }
                bits &= bits - 1;
            }
        }
        Some(out)
    }
}

/// The six read-modify-write operations (§12), mirrored from `temen_ir::AtomicRmwOp` without taking a
/// dependency on the IR crate (this crate sits below it). Each returns the **old** value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RmwOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Xchg,
}

impl RmwOp {
    /// The wire code a [`ForeignOps::atomic`] call carries: `2 + discriminant` (0/1 are load/store,
    /// 8 is compare-exchange — see [`ForeignOps`]).
    pub fn code(self) -> u32 {
        2 + self as u32
    }
}

/// A guest window's anonymous-page backing store. See the crate docs for the backing variants and
/// the sharing contract. All accessors take `&self`: a `Region` is shared by reference across
/// vCPUs.
///
/// Includes an opt-in, lock-free 4 KiB dirty-page tracking bitmap (`#1459` / `#3317`) that stays
/// completely unallocated and inert to guest observation until armed via
/// [`Region::enable_dirty_tracking`].
pub struct Region {
    kind: RegionKind,
    dirty_armed: AtomicBool,
    dirty: OnceLock<DirtyBitmap>,
}

enum RegionKind {
    /// Unix: one demand-zeroed anonymous `mmap` of `[0, len)` (page-rounded). Real atomics.
    #[cfg(unix)]
    Mapped(Mapped),
    /// A borrowed, **externally-owned** region (e.g. a span of wasm shared linear memory): the same
    /// raw-pointer hardware atomics as `Mapped`, but it does not own its backing (no `mmap`, no
    /// `Drop`). The parallel-wasm path — every instance's `Region::shared` over the same shared-memory
    /// address is one shared cell. Built via the `unsafe` [`Region::shared`].
    Shared(Shared),
    /// An **owned, eagerly-allocated** flat heap buffer: the same raw-pointer hardware atomics as
    /// `Shared`, with the backing's lifecycle owned here (like `Mapped`, but plain `alloc`, so it
    /// exists on every target). Flat-addressable where [`Region::new`]'s non-unix fallback
    /// (`Sparse`) is not — the #816 twin-backing seam: a fork twin's private window must be a single
    /// contiguous span for emitted `win + addr` code to serve it. Built via
    /// [`Region::owned_zeroed`]; eager allocation is the cost, so callers bound the size.
    Owned(Owned),
    /// An owned flat buffer that **grows in place, relocating** (#1312): like `Owned`, but
    /// [`Region::grow_to`] enlarges it (`realloc` + zero the new tail), so a window over it can
    /// `vm_map`-commit past its initial size instead of `-EINVAL`ing at a pre-sized reservation. The
    /// base address **may move** on a grow, so — unlike every other variant — a raw pointer taken
    /// from [`Region::raw_base`] is valid only until the next `grow_to`.
    Growable(Growable),
    /// **Lazy and lock-free** (#1710): the reservation is split into 64 KiB segments, reached through
    /// a two-level table and allocated zeroed on first write; an unwritten segment reads zero and
    /// costs nothing.
    Sparse(Sparse),
    /// The safe reference: zeroed pages in a `Mutex`-guarded map.
    Paged(Paged),
    /// **Proxied**: bytes in memory this process cannot address, reached through a [`ForeignOps`]
    /// table (a detached child's own `WebAssembly.Memory`, #1284).
    Foreign(Foreign),
}

/// The accessor table behind [`Region::Foreign`]: how to reach the bytes of a foreign backing. Every
/// call passes the backing's `id`: an embedder that serves several backings with one table keys on
/// it, and one whose table belongs to a single backing can ignore it (the browser's, #1414 5d).
/// Offsets are region-relative and already bounded to `[0, len)` by `Region` before the call, so an
/// implementation may trust them. `read`/`write` copy a span; `load`/`store` move one little-endian
/// word of `width` 1, 2, 4 or 8 bytes, zero-extended on load and truncated on store, and serve every
/// byte and word access, so an embedder can answer them without a buffer (#2416). `atomic` is the
/// one seq-cst primitive: `kind` 0 = load, 1 = store
/// (`a` = value), 2..=7 = read-modify-write ([`RmwOp::code`], `a` = operand), 8 = compare-exchange
/// (`a` = expected, `b` = replacement); it returns the **old** value (`width` 4 or 8, `off` aligned).
/// `grow` asks the embedder to make at least `len` bytes addressable (a `memory.grow` of the foreign
/// memory); 0 = refused, the region keeps its old length. `release` tells the embedder, once, as the
/// region drops, that nothing reaches the memory through it again: it may let the memory go.
///
/// The functions are `extern "C"`, so the embedder can fill the table with functions it did not
/// compile: the browser's are another wasm instance's, called by their index in the engine's own
/// function table. That is also why a span is a pointer and a length, and `grow` answers a `u32`
/// where Rust would use a `bool`.
#[derive(Clone, Copy)]
pub struct ForeignOps {
    /// Copy `[off, off + len)` out to `dst`. SAFETY (caller): `dst` is valid for `len` bytes of writes.
    pub read: unsafe extern "C" fn(id: u32, off: u64, dst: *mut u8, len: usize),
    /// Copy `len` bytes from `src` into `[off, off + len)`. SAFETY (caller): `src` is valid for `len`
    /// bytes of reads.
    pub write: unsafe extern "C" fn(id: u32, off: u64, src: *const u8, len: usize),
    pub load: extern "C" fn(id: u32, off: u64, width: u32) -> u64,
    pub store: extern "C" fn(id: u32, off: u64, width: u32, val: u64),
    pub fill: extern "C" fn(id: u32, off: u64, len: u64, b: u8),
    pub copy_within: extern "C" fn(id: u32, dst: u64, src: u64, len: u64),
    pub atomic: extern "C" fn(id: u32, kind: u32, off: u64, width: u32, a: u64, b: u64) -> u64,
    pub grow: extern "C" fn(id: u32, len: u64) -> u32,
    /// Retire foreign memory `id`, reporting the high-water byte extent `dirty_len` the region
    /// ever made addressable (`[0, dirty_len)`), so the embedder need only zero that prefix when
    /// recycling the backing (#2651).
    pub release: extern "C" fn(id: u32, dirty_len: u64),
}

/// The [`ForeignOps::atomic`] kind for a plain load / store / compare-exchange.
pub const FOREIGN_ATOMIC_LOAD: u32 = 0;
pub const FOREIGN_ATOMIC_STORE: u32 = 1;
pub const FOREIGN_ATOMIC_CMPXCHG: u32 = 8;

/// A proxied backing (see [`Region::Foreign`]): the foreign memory's id in the embedder's registry,
/// its current addressable length (the foreign memory can grow; the owner bumps it with
/// [`Region::set_foreign_len`]), and the accessor table, held by value so an access reads its
/// function straight from the region.
pub struct Foreign {
    id: u32,
    base: u32,
    len: AtomicU64,
    ops: ForeignOps,
}

impl Drop for Foreign {
    fn drop(&mut self) {
        (self.ops.release)(self.id, *self.len.get_mut())
    }
}

impl Foreign {
    fn word(&self, off: u64, width: u32) -> u64 {
        (self.ops.load)(self.id, off, width)
    }
    fn set_word(&self, off: u64, width: u32, val: u64) {
        (self.ops.store)(self.id, off, width, val)
    }
}

/// Which accessor body serves a [`Region`]: the one raw-pointer body (`Shared`, which `Mapped` and
/// `Owned` wrap), the safe `Paged` reference, or the proxied `Foreign` table.
enum Backing<'a> {
    /// A **snapshot** of the flat body, by value: `Mapped`/`Shared`/`Owned` hand out their fixed
    /// `(base, size)`, while the relocatable `Growable` reads its current pair atomically. Taken
    /// afresh per access, so it can never outlive a relocation.
    Raw(Shared),
    Sparse(&'a Sparse),
    Paged(&'a Paged),
    Foreign(&'a Foreign),
}

impl Backing<'_> {
    /// The addressable length `[0, size)` of this snapshot.
    #[inline]
    fn len(&self) -> u64 {
        match self {
            Backing::Raw(s) => s.size,
            Backing::Paged(p) => p.size,
            Backing::Sparse(p) => p.size,
            Backing::Foreign(f) => f.len.load(Ordering::Acquire),
        }
    }
}

impl Region {
    #[inline]
    fn wrap(kind: RegionKind) -> Region {
        Region {
            kind,
            dirty_armed: AtomicBool::new(false),
            dirty: OnceLock::new(),
        }
    }

    /// A region addressing `[0, size)` bytes, all reading as zero until written. `page` is the
    /// host page granularity (the unit [`Region::zero`] re-zeroes and the `Paged` chunk size).
    ///
    /// On unix a feasible `size` is `mmap`-backed (the shared substrate). A `size` too large to map,
    /// or any non-unix target, gets the lazy [`Sparse`](Region::sparse) table (#1710), and a `size`
    /// too large even for that gets the paged backing.
    pub fn new(size: u64, page: u64) -> Region {
        #[cfg(unix)]
        {
            if size > 0 {
                if let Some(m) = Mapped::new(size, page) {
                    return Region::wrap(RegionKind::Mapped(m));
                }
            }
        }
        Region::sparse_paged(size, page)
            .unwrap_or_else(|| Region::wrap(RegionKind::Paged(Paged::new(size, page))))
    }

    /// #1710: the lazy, lock-free two-level table [`Region::new`] falls back to without `mmap`,
    /// constructible directly so a unix host can test it. `None` when `size` exceeds what its
    /// top-level table spans ([`Sparse::MAX_SIZE`]).
    pub fn sparse(size: u64) -> Option<Region> {
        Sparse::new(size).map(|s| Region::wrap(RegionKind::Sparse(s)))
    }

    /// `#3446`: a `FramePool`-backed lazy two-level [`Sparse`] region whose physical frames match
    /// `page` (clamped to `4 KiB..=64 KiB`, carved from 64 KiB-aligned slabs with free-list
    /// recycling on [`Region::free_page`]). Every mapped page receives a fixed, never-moving
    /// `page`-aligned linear pointer suitable for SoftMMU `u32` PTEs on `wasm32`.
    pub fn sparse_paged(size: u64, page: u64) -> Option<Region> {
        Sparse::new_with_frame_size(size, page).map(|s| Region::wrap(RegionKind::Sparse(s)))
    }

    /// `#3509`: like [`Region::sparse_paged`], with a hard ceiling `max_slab_bytes` on total
    /// 64 KiB slab bytes the `FramePool` may allocate before returning `None` (host OOM). Used to
    /// test fallible `-ENOMEM` handling deterministically without exhausting host RAM.
    pub fn sparse_paged_capped(size: u64, page: u64, max_slab_bytes: u64) -> Option<Region> {
        Sparse::new_with_frame_size_capped(size, page, max_slab_bytes)
            .map(|s| Region::wrap(RegionKind::Sparse(s)))
    }

    /// Whether this region is backed by a physical `FramePool` (`Region::Sparse`), supporting
    /// O(1) physical frame recycling on `vm_unmap` and exact live-frame byte accounting.
    #[inline]
    pub fn is_frame_pooled(&self) -> bool {
        matches!(self.kind, RegionKind::Sparse(_))
    }

    /// Whether this `FramePool`-backed region carries an explicit slab cap
    /// ([`Region::sparse_paged_capped`]).
    #[inline]
    pub fn is_slab_capped(&self) -> bool {
        matches!(&self.kind, RegionKind::Sparse(s) if s.is_capped())
    }

    /// Whether a physical frame is already committed for byte offset `off` (without allocating).
    #[inline]
    pub fn has_committed_page(&self, off: u64) -> bool {
        match &self.kind {
            RegionKind::Sparse(s) => off < s.size && s.seg(off).is_some(),
            _ => off < self.len(),
        }
    }

    /// Commit (if sparse) and return the fixed `page`-aligned linear pointer for byte offset
    /// `off`, suitable for SoftMMU `u32` PTE translation on `wasm32`. Returns `None` for
    /// non-addressable (`Paged`, `Foreign`), out-of-range offsets, or `FramePool` OOM.
    #[inline]
    pub fn ensure_page_ptr(&self, off: u64) -> Option<*mut u8> {
        match &self.kind {
            RegionKind::Sparse(s) => s.ensure_page_ptr(off),
            _ => self.raw_base_at(off),
        }
    }

    /// Recycle the physical frame backing `off` (called strictly AFTER clearing any SoftMMU PTE
    /// for `off` to `PROT_NONE`). Zeroes the frame and returns it to this domain's `FramePool`
    /// free list for `Region::Sparse`; no-op on other variants.
    #[inline]
    pub fn free_page(&self, off: u64) {
        if let RegionKind::Sparse(s) = &self.kind {
            s.free_page(off);
        }
    }

    /// Exact committed physical frame bytes for a `FramePool`-backed `Region::Sparse`, or `None`
    /// for other variants.
    #[inline]
    pub fn live_frame_bytes(&self) -> Option<u64> {
        match &self.kind {
            RegionKind::Sparse(s) => Some(s.live_bytes()),
            _ => None,
        }
    }

    /// Total 64 KiB slab bytes allocated by a `FramePool`-backed `Region::Sparse` (diagnostics /
    /// frame-recycling tests).
    #[inline]
    pub fn pool_slab_bytes(&self) -> Option<u64> {
        match &self.kind {
            RegionKind::Sparse(s) => Some(s.slab_bytes()),
            _ => None,
        }
    }

    /// Build a region over **caller-owned** memory `[base, base+size)` — real hardware atomics like
    /// `Mapped`, but **non-owning** (the embedder owns the backing). For the parallel-wasm backend,
    /// `base` is an address in the shared linear memory, so each instance's region over the same
    /// address shares one cell. Single-threaded today (the cooperative path); genuinely parallel once
    /// the threads build wires `thread.spawn` to a Worker over this shared backing.
    ///
    /// # Safety
    /// `base` must point to ≥ `size` valid bytes that stay live and are exclusively managed through
    /// this `Region` (and its clones across threads) for its whole lifetime, and be 8-aligned so a
    /// naturally-aligned 4/8-byte atomic at any in-bounds offset is a valid `AtomicU32`/`U64`.
    pub unsafe fn shared(base: *mut u8, size: u64) -> Region {
        Region::wrap(RegionKind::Shared(Shared::new(base, size)))
    }

    /// The portable `Paged` backing, **forced**: the safe reference the other backings are fuzzed
    /// against, and a non-flat region a unix host can build to exercise the non-flat arm of a backing
    /// decision (e.g. the #816 fork-twin seam's tests).
    pub fn paged(size: u64, page: u64) -> Region {
        Region::wrap(RegionKind::Paged(Paged::new(size, page)))
    }

    /// A region addressing `[0, size)` over an **owned, zero-initialized flat buffer** — flat-
    /// addressable ([`Region::raw_base`]) on every target, where [`Region::new`] falls back to the
    /// non-flat `Sparse` on non-unix. The buffer is allocated **eagerly** (a `new` reservation is
    /// lazy), so callers bound `size` — the #816 fork-twin seam bounds it by the parent backing's
    /// length (the run window size). `None` when `size` is 0 or the allocation fails, so callers
    /// fall back (`Region::new`) rather than abort.
    pub fn owned_zeroed(size: u64, page: u64) -> Option<Region> {
        Owned::new(size, page).map(|o| Region::wrap(RegionKind::Owned(o)))
    }

    /// #1312: an owned flat buffer of `size` zero bytes that [`grow_to`](Region::grow_to) can
    /// **enlarge** — the backing a cooperative run's window uses so a guest allocator's `vm_map` can
    /// commit past the declared window (the interpreter oracle reserves 2^37 and grows on demand; a
    /// fixed backing made the same `map` `-EINVAL`). Rounded up to `page`. #2407 — its length is what
    /// was asked for, page-rounded, and no more, so a window's budget can pay for exactly its length.
    ///
    /// `None` when `size` is 0 or the allocation fails, so callers refuse rather than abort. See
    /// [`RegionKind::Growable`] for the single-owner contract the caller must meet — the base moves.
    pub fn growable(size: u64, page: u64) -> Option<Region> {
        Growable::new(size, page).map(|g| Region::wrap(RegionKind::Growable(g)))
    }

    /// A proxied region over foreign backing `id` with `len` addressable bytes, reached through `ops`
    /// (#1284). `len` may later grow ([`Region::set_foreign_len`]); it never shrinks.
    pub fn foreign(id: u32, len: u64, ops: ForeignOps) -> Region {
        Self::foreign_with_base(id, len, 0, ops)
    }

    /// A proxied region over foreign backing `id` whose guest VA `0` starts at byte offset `base`
    /// inside the foreign `WebAssembly.Memory` (`WindowHeader::base`, `#3446`).
    pub fn foreign_with_base(id: u32, len: u64, base: u32, ops: ForeignOps) -> Region {
        Region::wrap(RegionKind::Foreign(Foreign {
            id,
            base,
            len: AtomicU64::new(len),
            ops,
        }))
    }

    /// Record that a `Foreign` backing grew to `len` bytes (the embedder grew the foreign memory).
    /// A no-op on every other variant, and never shrinks.
    pub fn set_foreign_len(&self, len: u64) {
        if let RegionKind::Foreign(f) = &self.kind {
            f.len.fetch_max(len, Ordering::AcqRel);
        }
    }

    /// Whether this is a proxied `Foreign` backing.
    pub fn is_foreign(&self) -> bool {
        matches!(self.kind, RegionKind::Foreign(_))
    }

    /// The embedder's id of a `Foreign` backing, the memory its accesses reach: `None` for
    /// every other variant.
    pub fn foreign_id(&self) -> Option<u32> {
        match &self.kind {
            RegionKind::Foreign(f) => Some(f.id),
            _ => None,
        }
    }

    /// The byte offset of guest VA `0` inside a `Foreign` window's `WebAssembly.Memory`
    /// (`WindowHeader::base`), or `None` for non-foreign regions (`#3446`).
    pub fn foreign_base(&self) -> Option<u32> {
        match &self.kind {
            RegionKind::Foreign(f) => Some(f.base),
            _ => None,
        }
    }

    /// Whether [`grow_to`](Region::grow_to) can actually **extend** this backing past its current
    /// length — the two growable variants (`Foreign`'s embedder memory, and the relocatable
    /// `Growable`). Every other variant is fixed-size, where `grow_to` only reports whether the
    /// length already fits. The `map`-commit path keys on this to decide whether a commit past the
    /// backing is a request to grow or a fail-closed refusal.
    pub fn can_grow(&self) -> bool {
        matches!(self.kind, RegionKind::Foreign(_) | RegionKind::Growable(_))
    }

    /// Make at least `len` bytes addressable. A `Foreign` region asks its embedder to grow the foreign
    /// memory ([`ForeignOps::grow`]) and records the new length; a `Growable` region reallocates its
    /// own buffer (**the base may move**); every other variant is fixed-size, so this is simply
    /// whether `len` already fits. `false` = the backing cannot cover `len` — the caller fails closed
    /// rather than run over a backing shorter than its window (#1191).
    pub fn grow_to(&self, len: u64) -> bool {
        match &self.kind {
            RegionKind::Foreign(f) => {
                if len <= f.len.load(Ordering::Acquire) {
                    return true;
                }
                let ok = (f.ops.grow)(f.id, len) != 0;
                if ok {
                    f.len.fetch_max(len, Ordering::AcqRel);
                }
                ok
            }
            RegionKind::Growable(g) => {
                let ok = g.grow(len);
                if ok {
                    if let Some(bm) = self.dirty.get() {
                        let cap_bytes =
                            (bm.words.len() as u64).saturating_mul(64 * DIRTY_PAGE_SIZE);
                        if len > cap_bytes {
                            bm.overflow.store(true, Ordering::Release);
                        }
                    }
                }
                ok
            }
            _ => len <= self.len(),
        }
    }

    /// Arm opt-in lock-free 4 KiB dirty-page tracking (`#1459` / `#3317`) on this region.
    ///
    /// Returns `true` when tracking is armed. Returns `false` for `Foreign` backings (which can
    /// receive out-of-band writes from browser wasm-JIT); callers that write through
    /// [`Region::raw_base`] directly must either leave tracking unarmed or call
    /// [`Region::mark_all_dirty`] afterwards.
    ///
    /// Completely inert to guest observation (`INVARIANTS.md` #9b): never changes page protections,
    /// `map_info`, `scalar_extent`, or memory contents.
    pub fn enable_dirty_tracking(&self) -> bool {
        if matches!(self.kind, RegionKind::Foreign(_)) {
            return false;
        }
        let len = self.len();
        self.dirty.get_or_init(|| DirtyBitmap::new(len));
        self.dirty_armed.store(true, Ordering::Release);
        true
    }

    /// Whether lock-free 4 KiB dirty-page tracking is currently armed on this region.
    #[inline]
    pub fn is_dirty_tracking_enabled(&self) -> bool {
        self.dirty_armed.load(Ordering::Acquire)
    }

    /// Atomically drain the sorted list of 4 KiB page indices dirtied since the last
    /// `take_dirty_pages` or [`Region::clear_dirty_pages`] within `[0, max_bytes)`.
    ///
    /// Returns `None` if dirty tracking is not armed, or if writes/growth overflowed the bitmap's
    /// tracked span (signaling the caller to fall back cleanly to a full compare-by-page pass).
    pub fn take_dirty_pages(&self, max_bytes: u64) -> Option<Vec<u64>> {
        if !self.dirty_armed.load(Ordering::Acquire) {
            return None;
        }
        let bm = self.dirty.get()?;
        let cap_bytes = (bm.words.len() as u64).saturating_mul(64 * DIRTY_PAGE_SIZE);
        if max_bytes > cap_bytes {
            bm.clear();
            return None;
        }
        bm.take_pages(max_bytes)
    }

    /// Clear all recorded dirty-page bits (including any overflow flag).
    pub fn clear_dirty_pages(&self) {
        if let Some(bm) = self.dirty.get() {
            bm.clear();
        }
    }

    /// Mark the entire region dirty so the next [`Region::take_dirty_pages`] returns `None` and
    /// triggers a full compare-by-page resync.
    pub fn mark_all_dirty(&self) {
        if let Some(bm) = self.dirty.get() {
            bm.overflow.store(true, Ordering::Release);
        }
    }

    /// Mark the 4 KiB pages overlapping `[off, off + len)` dirty when dirty tracking is armed
    /// (`#3547`: used to preserve SoftMMU PTE dirty bits across `vm_protect`/`vm_unmap` rewrites).
    #[inline(always)]
    pub fn mark_dirty_range(&self, off: u64, len: u64) {
        if self.dirty_armed.load(Ordering::Relaxed) {
            self.mark_dirty_range_slow(off, len);
        }
    }

    #[cold]
    #[inline(never)]
    fn mark_dirty_range_slow(&self, off: u64, len: u64) {
        if let Some(bm) = self.dirty.get() {
            bm.mark_range(off, len);
        }
    }

    /// The raw-backed variants (`Mapped`, `Shared`, `Owned`) all dispatch to the one accessor body in
    /// [`Shared`] — `Mapped` *is* a `Shared` plus an owned `mmap` — so a single `Raw` arm serves
    /// them; `Paged` (the safe reference) and `Foreign` (the proxied table) are the other two. No
    /// `Mapped`/`Shared` duplication to keep in step.
    #[inline(always)]
    fn backing(&self) -> Backing<'_> {
        match &self.kind {
            #[cfg(unix)]
            RegionKind::Mapped(m) => Backing::Raw(m.raw),
            RegionKind::Shared(s) => Backing::Raw(*s),
            RegionKind::Owned(o) => Backing::Raw(o.raw),
            RegionKind::Growable(g) => Backing::Raw(g.snapshot()),
            RegionKind::Sparse(p) => Backing::Sparse(p),
            RegionKind::Paged(p) => Backing::Paged(p),
            RegionKind::Foreign(f) => Backing::Foreign(f),
        }
    }

    /// The flat raw body, if this region has one (`Paged`/`Foreign` do not). By value: a `Growable`
    /// region's `(base, size)` is read live, so there is no stable `&Shared` to lend.
    #[inline(always)]
    fn flat(&self) -> Option<Shared> {
        match self.backing() {
            Backing::Raw(s) => Some(s),
            _ => None,
        }
    }

    /// Flat raw body for a write: returns `None` when dirty tracking is armed so writes go through
    /// [`Region::write_word_other`] and mark their 4 KiB dirty bit. Unarmed regions stay inline.
    #[inline(always)]
    fn flat_for_write(&self) -> Option<Shared> {
        if self.dirty_armed.load(Ordering::Relaxed) {
            return None;
        }
        self.flat()
    }

    /// The addressable length `[0, size)`.
    pub fn len(&self) -> u64 {
        self.backing().len()
    }

    /// #816: the raw base address of a **flat** (raw-backed `Shared`/`Mapped`) region — the pointer
    /// `[0, len)` maps to contiguously, for an embedder that must hand emitted code a
    /// `base + offset` view of a window (the browser tier-up driver's per-event `win`). `None` for
    /// the `Paged` fallback, which has no single flat address — callers treat that as
    /// "not flat-addressable" and fail closed (the window then runs on the interpreter only).
    /// Reading or writing through the returned pointer is subject to the same safety contract as
    /// the region's construction; bounds are the caller's to keep.
    ///
    /// #1312: on a `Growable` region the address is only valid until the next
    /// [`grow_to`](Region::grow_to) — re-read it after any operation that may have committed
    /// memory (the browser drivers re-read per event and after every cross-tier bounce).
    pub fn raw_base(&self) -> Option<*mut u8> {
        self.flat().map(|s| s.base_ptr())
    }

    /// #816: the raw address of flat offset `off` — [`raw_base`](Region::raw_base)` + off`,
    /// bounds-checked to the region (`off <= len`; the offset itself, not an access through it).
    /// `None` for `Paged` or an out-of-region offset. Lives here (not in the `unsafe`-free callers)
    /// because the in-allocation pointer add is `unsafe`; the bound makes it sound.
    pub fn raw_base_at(&self, off: u64) -> Option<*mut u8> {
        let s = self.flat()?;
        if off > s.size {
            return None;
        }
        // SAFETY: `off <= size`, so the result stays within (or one past) the allocation the
        // region's construction contract covers.
        Some(unsafe { s.base_ptr().add(off as usize) })
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read one byte; an untouched address reads zero. Out of range reads zero (the caller already
    /// confined into `[0, len)`; this is belt-and-suspenders).
    pub fn byte(&self, off: u64) -> u8 {
        let Some(backing) = self.backing_for(off, 1) else {
            return 0;
        };
        match backing {
            Backing::Raw(s) => s.byte(off),
            Backing::Paged(p) => p.byte(off),
            Backing::Sparse(p) => p.byte(off),
            Backing::Foreign(f) => f.word(off, 1) as u8,
        }
    }

    /// Write one byte. Out-of-range writes are dropped (the caller confines first).
    pub fn set_byte(&self, off: u64, b: u8) {
        let Some(backing) = self.backing_for(off, 1) else {
            return;
        };
        match backing {
            Backing::Raw(s) => s.set_byte(off, b),
            Backing::Paged(p) => p.set_byte(off, b),
            Backing::Sparse(p) => p.set_byte(off, b),
            Backing::Foreign(f) => f.set_word(off, 1, b as u64),
        }
        self.mark_dirty_range(off, 1);
    }

    /// Reset `[off, off+len)` to zero (the `map`/`unmap` "fresh page" semantics). Range is clamped
    /// to `[0, size)`. Control-plane: assumes no concurrent access to the range. The lazy backings
    /// (`Mapped` on Linux, `Sparse`, `Paged`) drop whole pages rather than write them, so a large
    /// zero leaves the range unbacked until it is touched — call it once per range, not per page.
    pub fn zero(&self, off: u64, len: u64) {
        let len = clamp_len(off, len, self.len());
        if len == 0 {
            return;
        }
        self.mark_dirty_range(off, len);
        #[cfg(unix)]
        if let RegionKind::Mapped(m) = &self.kind {
            return m.zero(off, len);
        }
        match self.backing() {
            Backing::Raw(s) => s.zero(off, len),
            Backing::Paged(p) => p.zero(off, len),
            Backing::Sparse(p) => p.zero(off, len),
            Backing::Foreign(f) => (f.ops.fill)(f.id, off, len, 0),
        }
    }

    /// Set `[off, off+len)` to byte `b` — the bulk `memory.fill` primitive (a generalized
    /// [`Region::zero`]). Range clamped to `[0, size)`. Bulk/non-atomic: sound for the single-threaded
    /// cooperative caller (the bytecode interpreter's `memory.fill` fast path), the same contract as
    /// [`Region::read_word`]; the concurrent tree-walker keeps the per-byte [`Region::set_byte`] path.
    pub fn fill(&self, off: u64, len: u64, b: u8) {
        let len = clamp_len(off, len, self.len());
        if len == 0 {
            return;
        }
        match self.backing() {
            Backing::Raw(s) => s.fill(off, len, b),
            Backing::Paged(p) => p.fill(off, len, b),
            Backing::Sparse(p) => p.fill(off, len, b),
            Backing::Foreign(f) => (f.ops.fill)(f.id, off, len, b),
        }
        self.mark_dirty_range(off, len);
    }

    /// Copy `len` bytes `src`→`dst` within the region — the bulk `memory.copy`/`memory.move` primitive.
    /// Overlap-safe (a `memmove`, so it serves both the non-overlapping and overlapping cases). Both
    /// spans clamped to their in-range prefix (defense-in-depth; the caller confined both into
    /// `[0, size)`). Bulk/non-atomic: same single-threaded contract as [`Region::fill`].
    pub fn copy_within(&self, dst: u64, src: u64, len: u64) {
        let size = self.len();
        let len = clamp_len(dst, len, size).min(clamp_len(src, len, size));
        if len == 0 {
            return;
        }
        match self.backing() {
            Backing::Raw(s) => s.copy_within(dst, src, len),
            Backing::Paged(p) => p.copy_within(dst, src, len),
            Backing::Sparse(p) => p.copy_within(dst, src, len),
            Backing::Foreign(f) => (f.ops.copy_within)(f.id, dst, src, len),
        }
        self.mark_dirty_range(dst, len);
    }

    /// Copy `[off, off+out.len())` into `out` (zero past the touched extent / region end). Used for
    /// the escape-oracle window snapshot, which can span the whole mapped extent — so the mmap
    /// backing bulk-copies rather than dispatching per byte.
    pub fn read_into(&self, off: u64, out: &mut [u8]) {
        match self.backing() {
            Backing::Raw(s) => s.read_into(off, out),
            Backing::Paged(p) => p.read_into(off, out),
            Backing::Sparse(p) => p.read_into(off, out),
            Backing::Foreign(f) => {
                // Zero-fill past the end (the flat body's contract), read the in-range prefix.
                let n = clamp_len(off, out.len() as u64, self.len()) as usize;
                out[n..].fill(0);
                if n != 0 {
                    // SAFETY: `out` holds at least `n` writable bytes.
                    unsafe { (f.ops.read)(f.id, off, out.as_mut_ptr(), n) };
                }
            }
        }
    }

    /// Returns `true` when `off` lies in an unallocated (guaranteed all-zero) chunk of a lazy
    /// `Sparse` or `Paged` backing, allowing snapshotters to skip untouched zero pages in O(1).
    pub fn is_unallocated_at(&self, off: u64) -> bool {
        match self.backing() {
            Backing::Sparse(p) => p.seg(off).is_none(),
            Backing::Paged(p) => !p.lock().contains_key(&(off / p.page)),
            Backing::Raw(_) | Backing::Foreign(_) => false,
        }
    }

    /// Copy `data` into `[off, off+data.len())` — the bulk slice-store, mirror of [`Region::read_into`].
    /// The mmap/shared backing does one `memcpy`; the `Paged` fallback locks its map once and writes
    /// page-aligned chunks (vs the per-byte [`Region::set_byte`]). Bytes past the region end are
    /// dropped (the caller confined `[off, off+len) ⊆ [0, size)`). Bulk/non-atomic: same
    /// single-threaded contract as [`Region::fill`].
    pub fn write_from(&self, off: u64, data: &[u8]) {
        let n = clamp_len(off, data.len() as u64, self.len());
        if n == 0 {
            return;
        }
        match self.backing() {
            Backing::Raw(s) => s.write_from(off, data),
            Backing::Paged(p) => p.write_from(off, data),
            Backing::Sparse(p) => p.write_from(off, data),
            Backing::Foreign(f) => {
                // SAFETY: `data` holds at least `n` readable bytes.
                unsafe { (f.ops.write)(f.id, off, data.as_ptr(), n as usize) };
            }
        }
        self.mark_dirty_range(off, n);
    }

    /// The backing, when `[off, off+width)` lies inside the region: the one bound every byte, word
    /// and atomic accessor enforces (#1191). The interpreter confines an access to the window's
    /// *reservation* and its page map, not to this backing, and a caller-provided backing
    /// (`Region::shared` over a browser window slice) can be narrower than the reservation: an
    /// admitted page past the backing's end must read as zero / drop the write here, never touch the
    /// host memory behind the buffer. The bound and the access read the one [`Backing`] this returns:
    /// one dispatch on the variant, and one snapshot of a `Growable` region's `(base, size)` (#2486).
    #[inline]
    fn backing_for(&self, off: u64, width: u32) -> Option<Backing<'_>> {
        let b = self.backing();
        off.checked_add(width as u64)
            .is_some_and(|end| end <= b.len())
            .then_some(b)
    }

    /// **Non-atomic** width-specialized (1/2/4/8) little-endian read — one (possibly unaligned)
    /// machine load instead of `width` per-byte atomic loads. Sound **only for a single-threaded
    /// caller**: the cooperative bytecode interpreter has exactly one vCPU touching the backing at a
    /// time (no race), so it can take this path; the genuinely concurrent tree-walker / §12 atomics
    /// keep the per-byte [`Region::byte`] / [`Region::atomic_load`] paths. Out-of-range reads
    /// return 0 (like [`Region::byte`]); the caller confines to the window, this bounds to the backing.
    ///
    /// #2486: a flat backing's read inlines into the caller as a bound and one load, so the bytecode
    /// engine's loads pay no call and no second dispatch; the others take [`Region::read_word_other`].
    #[inline(always)]
    pub fn read_word(&self, off: u64, width: u32) -> u64 {
        match self.flat() {
            Some(s) if s.holds(off, width) => s.read_word(off, width),
            Some(_) => 0,
            None => self.read_word_other(off, width),
        }
    }

    /// [`Region::read_word`] off a flat backing.
    #[inline(never)]
    fn read_word_other(&self, off: u64, width: u32) -> u64 {
        let Some(backing) = self.backing_for(off, width) else {
            return 0;
        };
        match backing {
            Backing::Raw(s) => s.read_word(off, width),
            Backing::Paged(p) => p.read_word(off, width),
            Backing::Sparse(p) => p.read_word(off, width),
            Backing::Foreign(f) => f.word(off, width),
        }
    }

    /// **Non-atomic** width-specialized little-endian write — the store counterpart of
    /// [`Region::read_word`] (same single-threaded contract). Keeps only the low `width` bytes.
    /// Inlined like [`Region::read_word`] (#2486).
    #[inline(always)]
    pub fn write_word(&self, off: u64, width: u32, val: u64) {
        match self.flat_for_write() {
            Some(s) if s.holds(off, width) => s.write_word(off, width, val),
            Some(_) => {}
            None => self.write_word_other(off, width, val),
        }
    }

    /// [`Region::write_word`] off a flat backing or with dirty-page tracking armed.
    #[inline(never)]
    fn write_word_other(&self, off: u64, width: u32, val: u64) {
        let Some(backing) = self.backing_for(off, width) else {
            return;
        };
        match backing {
            Backing::Raw(s) => s.write_word(off, width, val),
            Backing::Paged(p) => p.write_word(off, width, val),
            Backing::Sparse(p) => p.write_word(off, width, val),
            Backing::Foreign(f) => f.set_word(off, width, val),
        }
        self.mark_dirty_range(off, width as u64);
    }

    /// `width`-byte (4 or 8) sequentially-consistent atomic load (§12). The caller guarantees
    /// natural alignment and in-window bounds.
    pub fn atomic_load(&self, off: u64, width: u32) -> u64 {
        let Some(backing) = self.backing_for(off, width) else {
            return 0;
        };
        match backing {
            Backing::Raw(s) => s.atomic_load(off, width),
            Backing::Paged(p) => p.atomic_load(off, width),
            Backing::Sparse(p) => p.atomic_load(off, width),
            Backing::Foreign(f) => (f.ops.atomic)(f.id, FOREIGN_ATOMIC_LOAD, off, width, 0, 0),
        }
    }

    /// `width`-byte seq-cst atomic store.
    pub fn atomic_store(&self, off: u64, width: u32, val: u64) {
        let Some(backing) = self.backing_for(off, width) else {
            return;
        };
        match backing {
            Backing::Raw(s) => s.atomic_store(off, width, val),
            Backing::Paged(p) => p.atomic_store(off, width, val),
            Backing::Sparse(p) => p.atomic_store(off, width, val),
            Backing::Foreign(f) => {
                (f.ops.atomic)(f.id, FOREIGN_ATOMIC_STORE, off, width, val, 0);
            }
        }
        self.mark_dirty_range(off, width as u64);
    }

    /// `width`-byte seq-cst read-modify-write; returns the **old** value.
    pub fn atomic_rmw(&self, off: u64, width: u32, op: RmwOp, val: u64) -> u64 {
        let Some(backing) = self.backing_for(off, width) else {
            return 0;
        };
        let old = match backing {
            Backing::Raw(s) => s.atomic_rmw(off, width, op, val),
            Backing::Paged(p) => p.atomic_rmw(off, width, op, val),
            Backing::Sparse(p) => p.atomic_rmw(off, width, op, val),
            Backing::Foreign(f) => (f.ops.atomic)(f.id, op.code(), off, width, val, 0),
        };
        self.mark_dirty_range(off, width as u64);
        old
    }

    /// `width`-byte seq-cst compare-exchange: store `replacement` iff the current value equals
    /// `expected`; always return the **old** value.
    pub fn atomic_cmpxchg(&self, off: u64, width: u32, expected: u64, replacement: u64) -> u64 {
        let Some(backing) = self.backing_for(off, width) else {
            return 0;
        };
        let old = match backing {
            Backing::Raw(s) => s.atomic_cmpxchg(off, width, expected, replacement),
            Backing::Paged(p) => p.atomic_cmpxchg(off, width, expected, replacement),
            Backing::Sparse(p) => p.atomic_cmpxchg(off, width, expected, replacement),
            Backing::Foreign(f) => (f.ops.atomic)(
                f.id,
                FOREIGN_ATOMIC_CMPXCHG,
                off,
                width,
                expected,
                replacement,
            ),
        };
        self.mark_dirty_range(off, width as u64);
        old
    }
}

/// Apply an [`RmwOp`] to `(old, v)` truncated to `width` bytes — the value math the `Paged` backing
/// uses (the `Mapped` path uses the hardware `fetch_*` instead).
fn rmw_apply(op: RmwOp, old: u64, v: u64, width: u32) -> u64 {
    let m = width_mask(width);
    let r = match op {
        RmwOp::Add => old.wrapping_add(v),
        RmwOp::Sub => old.wrapping_sub(v),
        RmwOp::And => old & v,
        RmwOp::Or => old | v,
        RmwOp::Xor => old ^ v,
        RmwOp::Xchg => v,
    };
    r & m
}

fn width_mask(width: u32) -> u64 {
    if width >= 8 {
        u64::MAX
    } else {
        (1u64 << (width * 8)) - 1
    }
}

/// Bytes of `[off, off+len)` that lie within `[0, size)`.
fn clamp_len(off: u64, len: u64, size: u64) -> u64 {
    if off >= size {
        0
    } else {
        len.min(size - off)
    }
}

/// **Differential check of one backing against another** (the §18 interp-as-oracle discipline applied
/// to the memory substrate): `ops` seeded-random operations — mixed atomic / non-atomic, 4- and 8-byte
/// widths, cross-page offsets, out-of-range bytes (which both must confine inertly), bulk zero/fill/
/// overlapping copy — applied to both regions, every result compared, then the final images compared
/// byte-for-byte. `Err` names the first divergence. Deterministic in `seed`, so a failure replays.
/// Used by the unit tests (`Shared` vs `Paged`, mock `Foreign` vs `Paged`) and by the browser cdylib's
/// real-Chromium self-test of `Foreign` over a JS-owned `WebAssembly.Memory` (#1284).
pub fn differential(
    a: &Region,
    b: &Region,
    size: u64,
    page: u64,
    ops: usize,
    seed: u64,
) -> Result<(), String> {
    macro_rules! check {
        ($x:expr, $y:expr, $($msg:tt)+) => {{
            let (x, y) = ($x, $y);
            if x != y {
                return Err(format!("{}: {:?} vs {:?}", format!($($msg)+), x, y));
            }
        }};
    }
    fn xs(s: &mut u64) -> u64 {
        let mut x = *s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *s = x;
        x
    }
    let mut s = seed;
    // Atomic location: a `width`-aligned (4 or 8) in-bounds offset (the caller's contract).
    let aligned = |s: &mut u64| -> (u64, u32) {
        let width: u32 = if xs(s) & 1 == 0 { 4 } else { 8 };
        let slots = size / width as u64;
        let off = (xs(s) % slots) * width as u64;
        (off, width)
    };
    for _ in 0..ops {
        match xs(&mut s) % 9 {
            0 => {
                // byte read, sometimes out of range (must read 0 / confine on both).
                let off = xs(&mut s) % (size + 64);
                check!(a.byte(off), b.byte(off), "byte({off}) diverged");
            }
            1 => {
                // byte write, sometimes out of range (must drop on both).
                let off = xs(&mut s) % (size + 64);
                let v = xs(&mut s) as u8;
                a.set_byte(off, v);
                b.set_byte(off, v);
            }
            2 => {
                let (off, w) = aligned(&mut s);
                check!(
                    a.atomic_load(off, w),
                    b.atomic_load(off, w),
                    "atomic_load({off},{w}) diverged"
                );
            }
            3 => {
                let (off, w) = aligned(&mut s);
                let v = xs(&mut s);
                a.atomic_store(off, w, v);
                b.atomic_store(off, w, v);
            }
            4 => {
                let (off, w) = aligned(&mut s);
                let op = [
                    RmwOp::Add,
                    RmwOp::Sub,
                    RmwOp::And,
                    RmwOp::Or,
                    RmwOp::Xor,
                    RmwOp::Xchg,
                ][(xs(&mut s) % 6) as usize];
                let v = xs(&mut s);
                check!(
                    a.atomic_rmw(off, w, op, v),
                    b.atomic_rmw(off, w, op, v),
                    "atomic_rmw({off},{w},{op:?}) diverged"
                );
            }
            5 => {
                let (off, w) = aligned(&mut s);
                // Bias `expected` toward a hit half the time by reading the current value first
                // (both backings agree on it, so this stays a pure differential).
                let expected = if xs(&mut s) & 1 == 0 {
                    a.atomic_load(off, w)
                } else {
                    xs(&mut s)
                };
                let rep = xs(&mut s);
                check!(
                    a.atomic_cmpxchg(off, w, expected, rep),
                    b.atomic_cmpxchg(off, w, expected, rep),
                    "atomic_cmpxchg({off},{w}) diverged"
                );
            }
            6 => {
                // zero a random (clamped) range.
                let off = xs(&mut s) % size;
                let len = xs(&mut s) % (2 * page);
                a.zero(off, len);
                b.zero(off, len);
            }
            7 => {
                // fill a random (clamped) range with an arbitrary byte.
                let off = xs(&mut s) % size;
                let len = xs(&mut s) % (2 * page);
                let byte = xs(&mut s) as u8;
                a.fill(off, len, byte);
                b.fill(off, len, byte);
            }
            _ => {
                // overlap-safe copy of a random (clamped) range — dst/src freely overlap.
                let src = xs(&mut s) % size;
                let dst = xs(&mut s) % size;
                let len = xs(&mut s) % (2 * page);
                a.copy_within(dst, src, len);
                b.copy_within(dst, src, len);
            }
        }
    }
    let mut ai = vec![0u8; size as usize];
    let mut bi = vec![0u8; size as usize];
    a.read_into(0, &mut ai);
    b.read_into(0, &mut bi);
    check!(ai, bi, "final region images diverge");
    Ok(())
}

// ============================== unix: the mmap-backed shared region ==============================

pub use shared::Shared;

/// A region over **caller-owned** memory — the parallel-wasm backing. Available on every target
/// (unlike `Mapped`, which is unix-only): on wasm it spans the shared linear memory. This holds the
/// tree's raw-pointer hardware-atomic accessor bodies **once**: `Mapped` is a thin `mmap`-owning
/// wrapper around a `Shared` and delegates here (so the two cannot drift — it is not a gated
/// invariant, it is unrepresentable). `differential_shared_vs_paged_fuzz` gates these bodies against
/// the safe `Paged` reference.
mod shared {
    use super::RmwOp;
    use core::sync::atomic::{
        AtomicU32, AtomicU64, AtomicU8,
        Ordering::{Relaxed, SeqCst},
    };

    /// Borrowed backing over `[base, base+size)`. `base` must be 8-aligned (so a naturally-aligned
    /// 4/8-byte access is a valid atomic) and outlive every `Region::Shared` over it.
    ///
    /// `Copy` (two words) so a **relocatable** backing can hand out a by-value *snapshot* of its
    /// current `(base, size)` per access ([`Region::Growable`](super::Region::Growable), whose base
    /// moves on grow and therefore cannot lend a `&Shared`). Copying is free relative to the access
    /// it serves, and a snapshot is only ever used within the one call that took it.
    #[derive(Clone, Copy)]
    pub struct Shared {
        base: *mut u8,
        pub(super) size: u64,
    }

    // SAFETY: as `Mapped` — a raw `*mut u8` whose every access is a real seq-cst atomic (`atomic_*`)
    // or a relaxed single byte (`byte`/`set_byte`), both defined under races; bulk `zero`/`read_into`
    // are control-plane. The embedder guarantees the backing is genuinely shared across the threads
    // that hold this region and outlives it; `Region` bounds every access to `[0, size)` before
    // dispatching (`backing_for` for the byte, word and atomic paths, `clamp_len` for the bulk
    // paths).
    unsafe impl Send for Shared {}
    unsafe impl Sync for Shared {}

    impl Shared {
        /// Wrap `[base, base+size)` as the raw backing. The caller guarantees `base` points to ≥ `size`
        /// valid, 8-aligned bytes that **outlive** this `Shared` and are touched *only* through it (and
        /// its clones across threads) — so a naturally-aligned 4/8-byte atomic at any in-bounds offset
        /// is a valid `AtomicU32`/`U64`. Both callers meet it: `Region::shared` (its `unsafe` contract)
        /// over embedder memory, and `Mapped` over an `mmap` reservation it owns for the map's lifetime
        /// (no aliasing beyond `map_len`).
        pub(super) fn new(base: *mut u8, size: u64) -> Shared {
            Shared { base, size }
        }

        /// The raw base pointer — for the owner (`Mapped`) to `munmap` exactly the reservation it
        /// wrapped, and for [`Region::raw_base`] (#816: the browser tier-up driver's flat `win`
        /// view). Not for byte access (that goes through the bounds-checked accessors below).
        pub(super) fn base_ptr(&self) -> *mut u8 {
            self.base
        }

        #[inline]
        fn ptr(&self, off: u64) -> *mut u8 {
            // SAFETY: callers go through `Region`, which bounds `off < size`.
            unsafe { self.base.add(off as usize) }
        }

        /// Whether `[off, off + width)` lies in this body: the bound its unchecked accessors need.
        #[inline(always)]
        pub(super) fn holds(&self, off: u64, width: u32) -> bool {
            off.checked_add(width as u64)
                .is_some_and(|end| end <= self.size)
        }

        pub(super) fn byte(&self, off: u64) -> u8 {
            // SAFETY: `off < size`; `*mut u8` is 1-aligned for `AtomicU8`. Relaxed → defined under races.
            unsafe { AtomicU8::from_ptr(self.ptr(off)).load(Relaxed) }
        }

        pub(super) fn set_byte(&self, off: u64, b: u8) {
            // SAFETY: as `byte`.
            unsafe { AtomicU8::from_ptr(self.ptr(off)).store(b, Relaxed) }
        }

        #[inline]
        pub(super) fn read_word(&self, off: u64, width: u32) -> u64 {
            let p = self.ptr(off);
            // SAFETY: caller confined `[off, off+width) ⊆ [0, size)`; `read_unaligned` needs no align.
            // **Non-atomic** — sound only for the single-threaded (cooperative) caller of this path.
            unsafe {
                match width {
                    1 => p.read() as u64,
                    2 => p.cast::<u16>().read_unaligned() as u64,
                    4 => p.cast::<u32>().read_unaligned() as u64,
                    _ => p.cast::<u64>().read_unaligned(),
                }
            }
        }

        #[inline]
        pub(super) fn write_word(&self, off: u64, width: u32, val: u64) {
            let p = self.ptr(off);
            // SAFETY: as `read_word`.
            unsafe {
                match width {
                    1 => p.write(val as u8),
                    2 => p.cast::<u16>().write_unaligned(val as u16),
                    4 => p.cast::<u32>().write_unaligned(val as u32),
                    _ => p.cast::<u64>().write_unaligned(val),
                }
            }
        }

        pub(super) fn zero(&self, off: u64, len: u64) {
            // SAFETY: `[off, off+len) ⊆ [0, size)` (clamped by caller). Control-plane, not raced.
            unsafe { core::ptr::write_bytes(self.ptr(off), 0, len as usize) }
        }

        pub(super) fn fill(&self, off: u64, len: u64, b: u8) {
            // SAFETY: as `zero`, with an arbitrary fill byte. Non-atomic bulk — single-threaded caller.
            unsafe { core::ptr::write_bytes(self.ptr(off), b, len as usize) }
        }

        pub(super) fn copy_within(&self, dst: u64, src: u64, len: u64) {
            // SAFETY: both spans `⊆ [0, size)` (clamped by caller); `ptr::copy` is overlap-safe
            // (`memmove`). Non-atomic bulk — sound only for the single-threaded cooperative caller.
            unsafe { core::ptr::copy(self.ptr(src), self.ptr(dst), len as usize) }
        }

        pub(super) fn read_into(&self, off: u64, out: &mut [u8]) {
            let avail = self.size.saturating_sub(off) as usize;
            let n = avail.min(out.len());
            if n == 0 {
                return;
            }
            // SAFETY: `[off, off+n) ⊆ [0, size)`; `out[..n]` is a distinct caller buffer.
            unsafe { core::ptr::copy_nonoverlapping(self.ptr(off), out.as_mut_ptr(), n) }
        }

        pub(super) fn write_from(&self, off: u64, data: &[u8]) {
            let avail = self.size.saturating_sub(off) as usize;
            let n = avail.min(data.len());
            if n == 0 {
                return;
            }
            // SAFETY: `[off, off+n) ⊆ [0, size)`; `data[..n]` is a distinct caller buffer. The bulk
            // store counterpart of `read_into` (same single-threaded, non-atomic contract).
            unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr(off), n) }
        }

        pub(super) fn atomic_load(&self, off: u64, width: u32) -> u64 {
            // SAFETY: caller guarantees `off` is `width`-aligned + in-bounds → a valid atomic location.
            unsafe {
                match width {
                    4 => AtomicU32::from_ptr(self.ptr(off) as *mut u32).load(SeqCst) as u64,
                    _ => AtomicU64::from_ptr(self.ptr(off) as *mut u64).load(SeqCst),
                }
            }
        }

        pub(super) fn atomic_store(&self, off: u64, width: u32, val: u64) {
            // SAFETY: aligned + in-bounds as in `atomic_load`.
            unsafe {
                match width {
                    4 => AtomicU32::from_ptr(self.ptr(off) as *mut u32).store(val as u32, SeqCst),
                    _ => AtomicU64::from_ptr(self.ptr(off) as *mut u64).store(val, SeqCst),
                }
            }
        }

        pub(super) fn atomic_rmw(&self, off: u64, width: u32, op: RmwOp, val: u64) -> u64 {
            // SAFETY: aligned + in-bounds as in `atomic_load`.
            unsafe {
                match width {
                    4 => {
                        let a = AtomicU32::from_ptr(self.ptr(off) as *mut u32);
                        let v = val as u32;
                        let old = match op {
                            RmwOp::Add => a.fetch_add(v, SeqCst),
                            RmwOp::Sub => a.fetch_sub(v, SeqCst),
                            RmwOp::And => a.fetch_and(v, SeqCst),
                            RmwOp::Or => a.fetch_or(v, SeqCst),
                            RmwOp::Xor => a.fetch_xor(v, SeqCst),
                            RmwOp::Xchg => a.swap(v, SeqCst),
                        };
                        old as u64
                    }
                    _ => {
                        let a = AtomicU64::from_ptr(self.ptr(off) as *mut u64);
                        match op {
                            RmwOp::Add => a.fetch_add(val, SeqCst),
                            RmwOp::Sub => a.fetch_sub(val, SeqCst),
                            RmwOp::And => a.fetch_and(val, SeqCst),
                            RmwOp::Or => a.fetch_or(val, SeqCst),
                            RmwOp::Xor => a.fetch_xor(val, SeqCst),
                            RmwOp::Xchg => a.swap(val, SeqCst),
                        }
                    }
                }
            }
        }

        pub(super) fn atomic_cmpxchg(
            &self,
            off: u64,
            width: u32,
            expected: u64,
            replacement: u64,
        ) -> u64 {
            // SAFETY: aligned + in-bounds as in `atomic_load`. `compare_exchange` returns the prior
            // value in both arms.
            unsafe {
                match width {
                    4 => {
                        let a = AtomicU32::from_ptr(self.ptr(off) as *mut u32);
                        match a.compare_exchange(
                            expected as u32,
                            replacement as u32,
                            SeqCst,
                            SeqCst,
                        ) {
                            Ok(old) | Err(old) => old as u64,
                        }
                    }
                    _ => {
                        let a = AtomicU64::from_ptr(self.ptr(off) as *mut u64);
                        match a.compare_exchange(expected, replacement, SeqCst, SeqCst) {
                            Ok(old) | Err(old) => old,
                        }
                    }
                }
            }
        }
    }
}

/// #2517 — how many bits of address space the OS gives this process: 47 on most x86-64 and arm64
/// hosts, 39 on many Android phones. Linux and Android put a process's initial stack, and the
/// `AT_RANDOM` bytes on it, just under the top of the space an `mmap` without a hint draws from, so
/// their address rounds up to its size. qemu-user puts the stack lower, a third of the way into the
/// space it gives, so there the size reads smaller, never larger. `None` where it cannot be read:
/// other hosts, and Miri.
pub fn user_address_bits() -> Option<u32> {
    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    {
        // SAFETY: `getauxval` only reads the auxiliary vector the kernel gave the process.
        let at_random = unsafe { libc::getauxval(libc::AT_RANDOM) } as u64;
        (at_random != 0).then(|| u64::BITS - at_random.leading_zeros())
    }
    #[cfg(not(all(any(target_os = "linux", target_os = "android"), not(miri))))]
    None
}

/// Process-wide virtual address space pool (`#2305`) shared across every engine in the process.
///
/// Half of the host's user virtual address space on 64-bit targets (`u64::MAX` on 32-bit/wasm32).
/// Every domain's window reservation (`1 << reserved_log2`) is accounted here at admission and
/// refunded on domain teardown so detached spawns and concurrent runs refuse cleanly before
/// exhausting host VA space.
pub mod va_pool {
    use std::sync::atomic::{AtomicU64, Ordering};

    static IN_USE: AtomicU64 = AtomicU64::new(0);

    /// Total process-wide virtual-address pool ceiling in bytes.
    pub fn limit() -> u64 {
        static POOL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *POOL.get_or_init(|| {
            if cfg!(target_pointer_width = "64") {
                1u64 << (super::user_address_bits().unwrap_or(47) - 1)
            } else {
                u64::MAX
            }
        })
    }

    /// Charge `n` reserved bytes against the process VA pool; returns `false` (charging nothing)
    /// when `check` is true and the charge would exceed [`limit`].
    pub fn try_take(n: u64, check: bool) -> bool {
        if n == 0 {
            return true;
        }
        let max = limit();
        let mut cur = IN_USE.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_add(n);
            if check && next > max {
                return false;
            }
            match IN_USE.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return true,
                Err(now) => cur = now,
            }
        }
    }

    /// Refund `n` reserved bytes back to the process VA pool.
    pub fn give(n: u64) {
        if n == 0 {
            return;
        }
        let mut cur = IN_USE.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(n);
            match IN_USE.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return,
                Err(now) => cur = now,
            }
        }
    }

    /// Adjust a prior reservation from `was` to `now` bytes.
    pub fn settle(was: u64, now: u64) {
        if now > was {
            let _ = try_take(now - was, false);
        } else if was > now {
            give(was - now);
        }
    }
}

#[cfg(unix)]
pub use mapped::Mapped;

#[cfg(unix)]
mod mapped {
    use super::Shared;

    /// One anonymous `mmap` of `[0, size)` (rounded up to `map_len`), owned here — the unix parallel
    /// backing. A **thin owner**: every raw-pointer accessor body lives once in [`Shared`], which this
    /// wraps; `Mapped` adds only the reservation's lifecycle (`mmap` in `new`, `munmap` in `Drop`)
    /// and a page-dropping [`zero`](Mapped::zero).
    /// The base is page-aligned, so any naturally-aligned 4/8-byte access is hardware-atomic-able.
    /// `Send`/`Sync` are **automatic** — a `Shared` (itself declared shareable under the crate's raced-
    /// atomics contract) plus plain `usize`s — so `Mapped` needs no `unsafe impl` of its own.
    pub struct Mapped {
        pub(super) raw: Shared,
        map_len: usize,
        /// The page the mapping was rounded to — the alignment [`zero`](Mapped::zero) drops at. Only
        /// Linux (Android's kernel too) drops pages, so only there is it kept.
        #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
        page: usize,
    }

    impl Mapped {
        pub(super) fn new(size: u64, page: u64) -> Option<Mapped> {
            let page = (page as usize).max(1);
            let map_len = round_up(size as usize, page);

            // Under **miri** (which can't execute the `mmap` FFI), back the region with a heap
            // allocation so the raw-pointer atomic accessors below run *unchanged* — miri then checks
            // their provenance and the data-race freedom of the concurrent atomics, complementing
            // ThreadSanitizer. The production path is the anonymous lazy `mmap`.
            #[cfg(miri)]
            let base = {
                // 8-aligned for the widest (`U64`) atomic; `map_len >= page >= 1` so the layout is
                // non-zero. Freed with the same layout in `Drop`.
                let layout = std::alloc::Layout::from_size_align(map_len, 8).ok()?;
                // SAFETY: non-zero layout.
                let p = unsafe { std::alloc::alloc_zeroed(layout) };
                if p.is_null() {
                    return None;
                }
                p
            };
            #[cfg(not(miri))]
            let base = {
                // SAFETY: a fresh anonymous lazy reservation; `MAP_NORESERVE` so a large `size` costs
                // only virtual address space until pages are touched (then kernel-zeroed).
                // Null/MAP_FAILED → caller falls back to the paged backing.
                let base = unsafe {
                    libc::mmap(
                        core::ptr::null_mut(),
                        map_len,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                        -1,
                        0,
                    )
                };
                if base == libc::MAP_FAILED || base.is_null() {
                    return None;
                }
                base as *mut u8
            };

            // Wrap the owned reservation as the raw backing — the accessor bodies live in `Shared`.
            Some(Mapped {
                raw: Shared::new(base, size),
                map_len,
                #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
                page,
            })
        }

        /// Zero `[off, off+len)` (already clamped to `[0, size)`) — the same contract as `Paged`'s
        /// and `Sparse`'s `zero`: a **whole page is dropped**, a partial one is cleared in place. On
        /// Linux, Android's kernel included, the whole pages go back to the kernel with
        /// `MADV_DONTNEED`, which on this private anonymous mapping guarantees they read zero
        /// (zero-fill on demand). So a `map`/`unmap` of a large range costs no residency: a page is
        /// only backed once the guest touches it (#2267).
        /// Elsewhere — Darwin treats `MADV_DONTNEED` as advisory, and miri has a heap backing — or if
        /// the call fails, zeros are written.
        pub(super) fn zero(&self, off: u64, len: u64) {
            #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
            {
                let page = self.page as u64;
                let (lo, hi) = (off.next_multiple_of(page), (off + len) / page * page);
                // SAFETY: `[lo, hi)` is whole pages inside this mapping (`[off, off+len)` is in
                // range), private and anonymous, so dropping them only makes them read zero.
                if hi > lo
                    && unsafe {
                        libc::madvise(
                            self.raw.base_ptr().add(lo as usize) as *mut libc::c_void,
                            (hi - lo) as usize,
                            libc::MADV_DONTNEED,
                        )
                    } == 0
                {
                    self.raw.zero(off, lo - off);
                    self.raw.zero(hi, off + len - hi);
                    return;
                }
            }
            self.raw.zero(off, len)
        }
    }

    // The mapping outlives every use of the inner `Shared`: nothing hands out the base pointer except
    // this `Drop`, which runs once, after all `&self` accesses have ended (structural via ownership).
    impl Drop for Mapped {
        fn drop(&mut self) {
            let base = self.raw.base_ptr();
            #[cfg(miri)]
            // SAFETY: the exact layout `new` allocated under miri (8-aligned, `map_len` bytes).
            unsafe {
                std::alloc::dealloc(
                    base,
                    std::alloc::Layout::from_size_align_unchecked(self.map_len, 8),
                );
            }
            #[cfg(not(miri))]
            // SAFETY: releasing exactly the reservation created in `new`.
            unsafe {
                libc::munmap(base as *mut libc::c_void, self.map_len);
            }
        }
    }

    fn round_up(n: usize, align: usize) -> usize {
        (n + align - 1) & !(align - 1)
    }
}

pub use owned::Owned;

mod owned {
    use super::Shared;

    /// An eagerly-allocated, zero-initialized flat heap buffer of `[0, size)`, owned here — the
    /// portable flat backing ([`Region::owned_zeroed`](super::Region::owned_zeroed)). A **thin
    /// owner** exactly like `Mapped`: every accessor body lives once in [`Shared`]; `Owned` adds
    /// only the buffer's lifecycle (`alloc_zeroed` in `new`, `dealloc` in `Drop`). 8-aligned so a
    /// naturally-aligned 4/8-byte access is hardware-atomic-able. `Send`/`Sync` are automatic —
    /// a `Shared` plus a `usize`.
    pub struct Owned {
        pub(super) raw: Shared,
        alloc_len: usize,
        align: usize,
    }

    impl Owned {
        pub(super) fn new(size: u64, page: u64) -> Option<Owned> {
            let page = (page as usize).max(1);
            let alloc_len = usize::try_from(size)
                .ok()
                .filter(|&s| s > 0)?
                .checked_next_multiple_of(page)?;
            // Page-aligned (at least 8-aligned for `U64` atomics) so every page inside an `Owned`
            // buffer has a `page`-aligned linear address suitable for SoftMMU `u32` PTEs.
            let align = if page.is_power_of_two() {
                page.max(8)
            } else {
                8
            };
            let layout = std::alloc::Layout::from_size_align(alloc_len, align).ok()?;
            // SAFETY: non-zero layout.
            let base = unsafe { std::alloc::alloc_zeroed(layout) };
            if base.is_null() {
                return None;
            }
            Some(Owned {
                raw: Shared::new(base, size),
                alloc_len,
                align,
            })
        }
    }

    // The buffer outlives every use of the inner `Shared`: nothing hands out the base pointer
    // except through `&self` accessors, and this `Drop` runs once, after those end (structural
    // via ownership).
    impl Drop for Owned {
        fn drop(&mut self) {
            // SAFETY: the exact layout `new` allocated (`self.align`-aligned, `alloc_len` bytes).
            unsafe {
                std::alloc::dealloc(
                    self.raw.base_ptr(),
                    std::alloc::Layout::from_size_align_unchecked(self.alloc_len, self.align),
                );
            }
        }
    }
}

// ===================== #1312: the owned buffer that grows, relocating =====================

pub use growable::Growable;

/// The relocatable owned backing (see [`Region::Growable`]). An [`Owned`] whose buffer `realloc`s on
/// [`grow`](Growable::grow), so a window over it commits past its initial size instead of refusing —
/// the coop tier's answer to "the interpreter oracle grows, the emitted tier's backing could not".
/// Accessor bodies still live once in [`Shared`]; this module owns only the buffer's lifecycle and
/// the atomic `(base, size)` pair each access snapshots.
mod growable {
    use super::Shared;
    use core::sync::atomic::{
        AtomicPtr, AtomicU64, AtomicUsize,
        Ordering::{Acquire, Release},
    };

    /// A growable, **relocating** flat buffer. `size` is the addressable length: what was asked for,
    /// page-rounded, every byte of it zeroed or written since. `alloc_len` is the allocation, the
    /// layout size `Drop`/`realloc` must pass back to the allocator. It grows by at least doubling,
    /// so repeated growth copies little, but its bytes past `size` are neither addressable nor
    /// touched: they are zeroed only as a grow reaches them (#2407), so a window's budget pays for
    /// `size`, which is all the host commits, and never for the allocator's slack.
    ///
    /// `Send`/`Sync` come from the atomics, but soundness under *concurrent* use does not: the
    /// single-owner contract on [`Region::Growable`](super::Region::Growable) is what makes a
    /// relocation safe, since it frees the old buffer.
    pub struct Growable {
        base: AtomicPtr<u8>,
        size: AtomicU64,
        alloc_len: AtomicUsize,
        page: usize,
    }

    impl Growable {
        pub(super) fn new(size: u64, page: u64) -> Option<Growable> {
            let page = (page as usize).max(1);
            let alloc_len = usize::try_from(size)
                .ok()
                .filter(|&s| s > 0)?
                .checked_next_multiple_of(page)?;
            // 8-aligned for the widest (`U64`) atomic; `alloc_len > 0` so the layout is non-zero.
            let layout = std::alloc::Layout::from_size_align(alloc_len, 8).ok()?;
            // SAFETY: non-zero layout.
            let base = unsafe { std::alloc::alloc_zeroed(layout) };
            if base.is_null() {
                return None;
            }
            Some(Growable {
                base: AtomicPtr::new(base),
                size: AtomicU64::new(alloc_len as u64),
                alloc_len: AtomicUsize::new(alloc_len),
                page,
            })
        }

        /// The current `(base, size)` as a by-value [`Shared`] — what every accessor dispatches
        /// through. `size` is loaded **first** so that an (contract-violating) interleaved grow can
        /// only ever pair a *stale, smaller* size with a newer, larger buffer, never the reverse.
        #[inline]
        pub(super) fn snapshot(&self) -> Shared {
            let size = self.size.load(Acquire);
            Shared::new(self.base.load(Acquire), size)
        }

        /// Make `len` bytes addressable, page-rounded, reallocating (and possibly **moving**) the
        /// buffer when the allocation is too short. The new tail is zeroed, so grown pages read as
        /// fresh zeroes exactly like a `map`-committed page elsewhere. `false` = the allocator refused
        /// and **nothing changed**, so the caller answers `-ENOMEM` (probeable) before any protection
        /// state moves.
        pub(super) fn grow(&self, len: u64) -> bool {
            let size = self.size.load(Acquire);
            if len <= size {
                return true;
            }
            let old_alloc = self.alloc_len.load(Acquire);
            let Ok(need) = usize::try_from(len) else {
                return false; // a 64-bit request this host can never address
            };
            let Some(need) = need.checked_next_multiple_of(self.page) else {
                return false;
            };
            if need > old_alloc && !self.reallocate(old_alloc, need) {
                return false;
            }
            // Bytes past the old length were never handed out: `realloc` leaves them uninitialized,
            // and an earlier grow's slack was left untouched. Zero what becomes addressable.
            // SAFETY: the allocation covers `need` bytes and `size < need`.
            unsafe {
                let base = self.base.load(Acquire);
                core::ptr::write_bytes(base.add(size as usize), 0, need - size as usize);
            }
            self.size.store(need as u64, Release);
            true
        }

        /// Reallocate to at least `need > old_alloc` bytes, doubling where the allocator allows.
        /// `false`, the buffer unchanged, when it serves neither.
        fn reallocate(&self, old_alloc: usize, need: usize) -> bool {
            // Amortize repeated allocator growth (a bump allocator commits page by page) by at least
            // doubling — but fall back to the exact requirement if the doubled ask is refused, so a
            // legitimate grow near the address-space limit is not lost to the overshoot.
            // `realloc` requires a size that is a valid `Layout` (at most `isize::MAX`); a request
            // past that is a refusal, never a call.
            let valid = |n: usize| std::alloc::Layout::from_size_align(n, 8).is_ok();
            if !valid(need) {
                return false;
            }
            let doubled = old_alloc.saturating_mul(2).max(need);
            let doubled = if valid(doubled) { doubled } else { need };
            let base = self.base.load(Acquire);
            // SAFETY: `base`/`old_alloc` are the live allocation and its exact layout (8-aligned,
            // non-zero). `realloc` keeps the old block valid when it returns null.
            let old_layout = unsafe { std::alloc::Layout::from_size_align_unchecked(old_alloc, 8) };
            let mut new_alloc = doubled;
            // SAFETY: as above; `new_alloc >= need > old_alloc > 0` and `valid(new_alloc)` (checked
            // above), so the new size is a valid layout size.
            let mut p = unsafe { std::alloc::realloc(base, old_layout, new_alloc) };
            if p.is_null() && doubled > need {
                new_alloc = need;
                // SAFETY: as above — the failed `realloc` left the block untouched.
                p = unsafe { std::alloc::realloc(base, old_layout, new_alloc) };
            }
            if p.is_null() {
                return false;
            }
            // Publish the buffer before the length (`grow` stores it): a reader that races (contract
            // violation) then sees at worst the old, smaller length over the new, larger buffer.
            self.base.store(p, Release);
            self.alloc_len.store(new_alloc, Release);
            true
        }
    }

    // `Send`/`Sync` are automatic — three atomics and a `usize`, no bare pointer field. What they do
    // *not* buy is safe concurrent growth: that rests on the single-owner contract documented on
    // `Region::Growable`, since a relocation frees the buffer a racing reader may hold.

    // The buffer outlives every snapshot taken from it (each is used within the one accessor call
    // that took it), and this `Drop` runs once, after those end.
    impl Drop for Growable {
        fn drop(&mut self) {
            // SAFETY: the exact layout currently allocated (8-aligned, `alloc_len` bytes).
            unsafe {
                std::alloc::dealloc(
                    *self.base.get_mut(),
                    std::alloc::Layout::from_size_align_unchecked(*self.alloc_len.get_mut(), 8),
                );
            }
        }
    }
}

// ================= #1710: the lazy, lock-free two-level table (no `mmap` needed) =================

pub use sparse::Sparse;

/// A software page table: what [`Region::new`] gives a target without `mmap` (see
/// [`Region::Sparse`]). The reservation is cut into [`SEG`](Sparse::SEG)-byte segments. A top-level
/// array sized to the reservation points to second-level tables of `L2_LEN` segment pointers, and
/// both levels are filled in on the first write, with a compare-and-swap so concurrent writers agree
/// on one allocation. A read of an unwritten segment is zero and allocates nothing.
///
/// Every byte access goes through the one raw accessor body in [`Shared`], applied to the segment
/// that holds it, so the atomicity contract is exactly `Mapped`'s. The only `unsafe` here is the
/// tables' lifecycle: install, lookup, and `Drop`. A segment, once installed, lives until the
/// region drops, so a pointer read from a table is valid for the whole `&self` borrow.
mod sparse {
    use super::{RmwOp, Shared};
    use core::ptr;
    use core::sync::atomic::{
        AtomicPtr, AtomicU64, AtomicUsize,
        Ordering::{AcqRel, Acquire, Relaxed},
    };
    use std::alloc::Layout;
    use std::sync::Mutex;

    /// Default segment size: 64 KiB (matches wasm's `memory.grow` page size and `Sparse::SEG`).
    const SEG_LOG2: u32 = 16;
    /// Backing slab size: always 64 KiB, 64 KiB-aligned, carved into `1 << (16 - seg_log2)` frames.
    const SLAB_LOG2: u32 = 16;
    const SLAB_BYTES: usize = 1 << SLAB_LOG2;
    /// Frames per second-level table: 4096.
    const L2_LOG2: u32 = 12;
    const L2_LEN: usize = 1 << L2_LOG2;
    /// Maximum top-level entries: 2^16 (`1 TiB` at 4 KiB frames, `4 TiB` at 16 KiB, `16 TiB` at 64 KiB).
    const L1_MAX_LOG2: u32 = 16;

    type Table = [AtomicPtr<u8>; L2_LEN];

    /// Domain-local physical frame pool: allocates 64 KiB-aligned slabs and recycles freed frames
    /// strictly within this domain's lifetime (slabs are deallocated only in [`Sparse::drop`], so
    /// even a racing intra-domain reader can never observe a host UAF).
    struct FramePool {
        slabs: Vec<*mut u8>,
        free_list: Vec<*mut u8>,
    }

    // SAFETY: `FramePool` owns every slab pointer in `slabs` exclusively and is accessed only under
    // `Sparse::pool`'s `Mutex` or `&mut self` in `Drop`.
    unsafe impl Send for FramePool {}

    pub struct Sparse {
        pub(super) size: u64,
        seg_log2: u32,
        /// Hard cap on allocated 64 KiB slabs (`u32::MAX` = uncapped; packed beside `seg_log2` so
        /// `sizeof(Sparse)` and `sizeof(Region)` stay unchanged on hot paths, `#3509`).
        max_slabs: u32,
        l1: Box<[AtomicPtr<Table>]>,
        pool: Mutex<FramePool>,
        live_frames: AtomicUsize,
    }

    impl Sparse {
        /// The default segment size, in bytes (64 KiB).
        pub const SEG: u64 = 1 << SEG_LOG2;
        /// The largest `size` the default 64 KiB-frame table can span (4 TiB).
        pub const MAX_SIZE: u64 = 1 << (L1_MAX_LOG2 + L2_LOG2 + SEG_LOG2);

        #[inline]
        fn seg_bytes(&self) -> u64 {
            1u64 << self.seg_log2
        }

        #[inline]
        fn seg_mask(&self) -> u64 {
            self.seg_bytes() - 1
        }

        #[inline]
        pub(super) fn is_capped(&self) -> bool {
            self.max_slabs != u32::MAX
        }

        fn slab_layout() -> Layout {
            Layout::from_size_align(SLAB_BYTES, SLAB_BYTES).expect("64 KiB aligned slab layout")
        }

        pub(super) fn new(size: u64) -> Option<Sparse> {
            Self::new_with_frame_log2(size, SEG_LOG2, u32::MAX)
        }

        pub(super) fn new_with_frame_size(size: u64, page: u64) -> Option<Sparse> {
            Self::new_with_frame_size_capped(size, page, u64::MAX)
        }

        pub(super) fn new_with_frame_size_capped(
            size: u64,
            page: u64,
            slab_cap: u64,
        ) -> Option<Sparse> {
            let log2 = if page.is_power_of_two() {
                page.trailing_zeros().clamp(12, SLAB_LOG2)
            } else {
                SEG_LOG2
            };
            let max_slabs = if slab_cap == u64::MAX {
                u32::MAX
            } else {
                u32::try_from(slab_cap / (SLAB_BYTES as u64)).unwrap_or(u32::MAX - 1)
            };
            Self::new_with_frame_log2(size, log2, max_slabs)
        }

        fn new_with_frame_log2(size: u64, seg_log2: u32, max_slabs: u32) -> Option<Sparse> {
            let max_size = 1u64 << (L1_MAX_LOG2 + L2_LOG2 + seg_log2);
            if size > max_size {
                return None;
            }
            let entries = size.div_ceil(1u64 << (L2_LOG2 + seg_log2)) as usize;
            let mut l1_vec: Vec<AtomicPtr<Table>> = Vec::new();
            l1_vec.try_reserve_exact(entries).ok()?;
            l1_vec.resize_with(entries, || AtomicPtr::new(ptr::null_mut()));
            let l1 = l1_vec.into_boxed_slice();
            Some(Sparse {
                size,
                seg_log2,
                max_slabs,
                l1,
                pool: Mutex::new(FramePool {
                    slabs: Vec::new(),
                    free_list: Vec::new(),
                }),
                live_frames: AtomicUsize::new(0),
            })
        }

        /// Allocate one zeroed `page`-aligned frame from this domain's `FramePool`, returning
        /// `None` on host OOM or when `max_slabs` is reached — never calling `handle_alloc_error`
        /// (`INVARIANTS.md` #3, `#3509`).
        fn alloc_frame(&self) -> Option<*mut u8> {
            let frame_bytes = self.seg_bytes() as usize;
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = pool.free_list.pop() {
                self.live_frames.fetch_add(1, Relaxed);
                return Some(p);
            }
            if pool.slabs.len() >= self.max_slabs as usize {
                return None;
            }
            let layout = Self::slab_layout();
            // SAFETY: non-zero 64 KiB-aligned layout; ownership recorded in `pool.slabs` below or
            // freed immediately on metadata OOM.
            let slab = unsafe { std::alloc::alloc_zeroed(layout) };
            if slab.is_null() {
                return None;
            }
            if pool.slabs.try_reserve(1).is_err() {
                // SAFETY: `slab` was just allocated with `layout` and not yet recorded.
                unsafe { std::alloc::dealloc(slab, layout) };
                return None;
            }
            let count = SLAB_BYTES / frame_bytes;
            if count > 1 && pool.free_list.try_reserve(count - 1).is_err() {
                // SAFETY: `slab` was just allocated with `layout` and not yet recorded.
                unsafe { std::alloc::dealloc(slab, layout) };
                return None;
            }
            pool.slabs.push(slab);
            // Push tail frames in reverse so subsequent pops hand out ascending addresses.
            for i in (1..count).rev() {
                // SAFETY: `i * frame_bytes < SLAB_BYTES` within the newly allocated slab.
                pool.free_list.push(unsafe { slab.add(i * frame_bytes) });
            }
            self.live_frames.fetch_add(1, Relaxed);
            Some(slab)
        }

        fn recycle_frame(&self, p: *mut u8, already_zeroed: bool) {
            let frame_bytes = self.seg_bytes() as usize;
            if !already_zeroed {
                // `#3509`: zero with relaxed 64-bit atomic stores rather than non-atomic
                // `ptr::write_bytes`. Under `RunMode::Parallel`, a sibling worker that fetched a
                // PTE just before `vm_unmap` cleared it may still have an in-flight access to this
                // frame; slabs stay allocated until `Sparse::drop`, and atomic zeroing avoids
                // Rust/TSan/Miri data-race UB.
                let words = frame_bytes / core::mem::size_of::<AtomicU64>();
                let base = p as *const AtomicU64;
                for i in 0..words {
                    // SAFETY: `p` is `frame_bytes`-aligned (≥ 4 KiB, hence 8-aligned),
                    // `frame_bytes` is a multiple of 8, and `p..p+frame_bytes` lies inside a slab
                    // owned by `self.pool.slabs` until `Drop`.
                    unsafe { (*base.add(i)).store(0, Relaxed) };
                }
            }
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            pool.free_list.push(p);
            self.live_frames.fetch_sub(1, Relaxed);
        }

        /// The frame holding `off`, if it has been committed.
        #[inline]
        pub(super) fn seg(&self, off: u64) -> Option<Shared> {
            let s = off >> self.seg_log2;
            let t = self.l1[(s >> L2_LOG2) as usize].load(Acquire);
            if t.is_null() {
                return None;
            }
            // SAFETY: a non-null top-level entry is a live `Table` this region installed; tables
            // and slabs are freed only in `Drop`, which `&self` excludes.
            let p = unsafe { (*t)[s as usize & (L2_LEN - 1)].load(Acquire) };
            (!p.is_null()).then(|| Shared::new(p, self.seg_bytes()))
        }

        /// The frame holding `off`, committing a zeroed frame from the `FramePool` if absent.
        /// Returns `None` on host OOM or when the pool's `slab_cap` is exhausted (`#3509`).
        fn try_seg_mut(&self, off: u64) -> Option<Shared> {
            let s = off >> self.seg_log2;
            let t = install_fallible(&self.l1[(s >> L2_LOG2) as usize], new_table, free_table)?;
            // SAFETY: `install_fallible` returned a live `Table` (as in `seg`).
            let slot = unsafe { &(*t)[s as usize & (L2_LEN - 1)] };
            let cur = slot.load(Acquire);
            if !cur.is_null() {
                return Some(Shared::new(cur, self.seg_bytes()));
            }
            let fresh = self.alloc_frame()?;
            let ptr = match slot.compare_exchange(ptr::null_mut(), fresh, AcqRel, Acquire) {
                Ok(_) => fresh,
                Err(winner) => {
                    // Lost the commit race: `fresh` is untouched zeroed memory, recycle directly.
                    self.recycle_frame(fresh, true);
                    winner
                }
            };
            Some(Shared::new(ptr, self.seg_bytes()))
        }

        /// Commit (if absent) and return the fixed, `page`-aligned linear pointer for `off`.
        /// Returns `None` if `off >= self.size` or on `FramePool` OOM (`#3509`).
        pub(super) fn ensure_page_ptr(&self, off: u64) -> Option<*mut u8> {
            if off >= self.size {
                return None;
            }
            let s = self.try_seg_mut(off)?;
            let in_seg = (off & self.seg_mask()) as usize;
            // SAFETY: `in_seg < self.seg_bytes()`, staying within the committed frame.
            Some(unsafe { s.base_ptr().add(in_seg) })
        }

        /// Unmap and recycle the physical frame at `off` into this domain's `FramePool` free list.
        /// Caller must clear any SoftMMU PTE for `off` before calling.
        pub(super) fn free_page(&self, off: u64) {
            if off >= self.size || (off & self.seg_mask()) != 0 {
                return;
            }
            let s = off >> self.seg_log2;
            let t = self.l1[(s >> L2_LOG2) as usize].load(Acquire);
            if t.is_null() {
                return;
            }
            // SAFETY: `t` is a live `Table` owned by `self` until `Drop`.
            let slot = unsafe { &(*t)[s as usize & (L2_LEN - 1)] };
            let old = slot.swap(ptr::null_mut(), AcqRel);
            if !old.is_null() {
                self.recycle_frame(old, false);
            }
        }

        #[inline]
        pub(super) fn live_bytes(&self) -> u64 {
            (self.live_frames.load(Acquire) as u64) << self.seg_log2
        }

        #[inline]
        pub(super) fn slab_bytes(&self) -> u64 {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            (pool.slabs.len() as u64) * (SLAB_BYTES as u64)
        }

        /// Visit `[off, off+len)` (clamped to `size`) frame by frame, as `(frame start, offset in
        /// frame, bytes, bytes already visited)`.
        fn for_segments(&self, off: u64, len: u64, mut f: impl FnMut(u64, u64, usize, usize)) {
            let seg = self.seg_bytes();
            let mask = seg - 1;
            let len = len.min(self.size.saturating_sub(off));
            let mut done = 0u64;
            while done < len {
                let o = off + done;
                let idx = o & mask;
                let take = (seg - idx).min(len - done);
                f(o - idx, idx, take as usize, done as usize);
                done += take;
            }
        }

        /// Whether `[off, off+width)` lies inside one frame, as nearly every access does.
        #[inline]
        fn in_one(&self, off: u64, width: u32) -> bool {
            (off & self.seg_mask()) + width as u64 <= self.seg_bytes()
        }

        pub(super) fn byte(&self, off: u64) -> u8 {
            self.seg(off).map_or(0, |s| s.byte(off & self.seg_mask()))
        }

        pub(super) fn set_byte(&self, off: u64, b: u8) {
            if let Some(s) = self.try_seg_mut(off) {
                s.set_byte(off & self.seg_mask(), b);
            }
        }

        pub(super) fn read_word(&self, off: u64, width: u32) -> u64 {
            if self.in_one(off, width) {
                return self
                    .seg(off)
                    .map_or(0, |s| s.read_word(off & self.seg_mask(), width));
            }
            let mut raw = [0u8; 8];
            self.read_into(off, &mut raw[..width as usize]);
            u64::from_le_bytes(raw)
        }

        pub(super) fn write_word(&self, off: u64, width: u32, val: u64) {
            if self.in_one(off, width) {
                if let Some(s) = self.try_seg_mut(off) {
                    s.write_word(off & self.seg_mask(), width, val);
                }
                return;
            }
            self.write_from(off, &val.to_le_bytes()[..width as usize]);
        }

        /// Zero `[off, off+len)`: only frames already written need it, so this allocates nothing.
        pub(super) fn zero(&self, off: u64, len: u64) {
            self.for_segments(off, len, |base, idx, take, _| {
                if let Some(s) = self.seg(base) {
                    s.zero(idx, take as u64);
                }
            });
        }

        pub(super) fn fill(&self, off: u64, len: u64, b: u8) {
            if b == 0 {
                return self.zero(off, len);
            }
            self.for_segments(off, len, |base, idx, take, _| {
                if let Some(s) = self.try_seg_mut(base) {
                    s.fill(idx, take as u64, b);
                }
            });
        }

        /// Overlap-safe copy in bounded chunks (at most one frame), walked forward when `dst` is
        /// below `src` and backward otherwise, so no chunk reads a byte an earlier chunk overwrote.
        pub(super) fn copy_within(&self, dst: u64, src: u64, len: u64) {
            let step = self.seg_bytes().min(len);
            let mut buf = vec![0u8; step as usize];
            // Copy `[pos, end)` of the range.
            let mut chunk = |pos: u64, end: u64| {
                let n = (end - pos) as usize;
                self.read_into(src + pos, &mut buf[..n]);
                self.write_from(dst + pos, &buf[..n]);
            };
            if dst <= src {
                let mut pos = 0;
                while pos < len {
                    let end = (pos + step).min(len);
                    chunk(pos, end);
                    pos = end;
                }
            } else {
                let mut end = len;
                while end > 0 {
                    let pos = end.saturating_sub(step);
                    chunk(pos, end);
                    end = pos;
                }
            }
        }

        /// Copy out `[off, off+out.len())`: an unwritten frame reads zero; bytes past `size` are
        /// left as they are (the flat body's contract).
        pub(super) fn read_into(&self, off: u64, out: &mut [u8]) {
            self.for_segments(off, out.len() as u64, |base, idx, take, done| {
                let dst = &mut out[done..done + take];
                match self.seg(base) {
                    Some(s) => s.read_into(idx, dst),
                    None => dst.fill(0),
                }
            });
        }

        pub(super) fn write_from(&self, off: u64, data: &[u8]) {
            self.for_segments(off, data.len() as u64, |base, idx, take, done| {
                if let Some(s) = self.try_seg_mut(base) {
                    s.write_from(idx, &data[done..done + take]);
                }
            });
        }

        // The atomics: the caller guarantees natural alignment, so the access lies in one frame.
        pub(super) fn atomic_load(&self, off: u64, width: u32) -> u64 {
            self.seg(off)
                .map_or(0, |s| s.atomic_load(off & self.seg_mask(), width))
        }

        pub(super) fn atomic_store(&self, off: u64, width: u32, val: u64) {
            if let Some(s) = self.try_seg_mut(off) {
                s.atomic_store(off & self.seg_mask(), width, val);
            }
        }

        pub(super) fn atomic_rmw(&self, off: u64, width: u32, op: RmwOp, val: u64) -> u64 {
            self.try_seg_mut(off)
                .map_or(0, |s| s.atomic_rmw(off & self.seg_mask(), width, op, val))
        }

        pub(super) fn atomic_cmpxchg(
            &self,
            off: u64,
            width: u32,
            expected: u64,
            replacement: u64,
        ) -> u64 {
            self.try_seg_mut(off).map_or(0, |s| {
                s.atomic_cmpxchg(off & self.seg_mask(), width, expected, replacement)
            })
        }

        /// Frames installed so far — for tests of laziness & recycling.
        #[cfg(test)]
        pub(super) fn segments(&self) -> usize {
            let mut n = 0;
            for t in self.l1.iter() {
                let t = t.load(Acquire);
                if !t.is_null() {
                    // SAFETY: as in `seg`.
                    n += unsafe { (*t).iter() }
                        .filter(|p| !p.load(Acquire).is_null())
                        .count();
                }
            }
            n
        }
    }

    /// Read `slot`, or install `make()` into it if it is empty. Returns `None` if `make()` returns
    /// null (host OOM). A losing racer frees its own allocation and takes the winner's, so every
    /// thread sees the same pointer.
    fn install_fallible<T>(
        slot: &AtomicPtr<T>,
        make: fn() -> *mut T,
        free: unsafe fn(*mut T),
    ) -> Option<*mut T> {
        let cur = slot.load(Acquire);
        if !cur.is_null() {
            return Some(cur);
        }
        let fresh = make();
        if fresh.is_null() {
            return None;
        }
        match slot.compare_exchange(ptr::null_mut(), fresh, AcqRel, Acquire) {
            Ok(_) => Some(fresh),
            Err(winner) => {
                // SAFETY: `fresh` was never published, so this thread holds the only pointer to it.
                unsafe { free(fresh) };
                Some(winner)
            }
        }
    }

    fn new_table() -> *mut Table {
        let layout = Layout::new::<Table>();
        // SAFETY: `Table` is `[AtomicPtr<u8>; L2_LEN]`; all-zero bytes are valid null
        // `AtomicPtr<u8>` slots. Calling `alloc_zeroed` directly returns null on host OOM rather
        // than aborting (`INVARIANTS.md` #3, `#3509`).
        unsafe { std::alloc::alloc_zeroed(layout) as *mut Table }
    }

    /// # Safety
    /// `t` came from `new_table` and is not reachable from the top level.
    unsafe fn free_table(t: *mut Table) {
        if !t.is_null() {
            // SAFETY: `t` was allocated by `new_table` with `Layout::new::<Table>()`.
            unsafe { std::alloc::dealloc(t as *mut u8, Layout::new::<Table>()) };
        }
    }

    impl Drop for Sparse {
        fn drop(&mut self) {
            for t in self.l1.iter_mut() {
                let t = *t.get_mut();
                if t.is_null() {
                    continue;
                }
                // SAFETY: `&mut self`: no accessor is running, so every installed L2 table is
                // reachable only from here and freed exactly once.
                unsafe { free_table(t) };
            }
            let layout = Self::slab_layout();
            let pool = self.pool.get_mut().unwrap_or_else(|e| e.into_inner());
            for &slab in &pool.slabs {
                // SAFETY: each `slab` was allocated with `Self::slab_layout()` in `alloc_frame`
                // and every frame pointer lives inside one of these slabs.
                unsafe { std::alloc::dealloc(slab, layout) };
            }
        }
    }
}

// ========================= portable fallback: paged, Mutex-serialized =========================

/// The portable backing: zeroed `page`-sized chunks in a `BTreeMap`, committed on first write, all
/// behind a `Mutex`. Used on non-unix targets and for reservations too large to `mmap`. Correct
/// under sharing but fully serialized — the fallback, not the parallel substrate (which is `Mapped`).
pub struct Paged {
    size: u64,
    page: u64,
    pages: Mutex<BTreeMap<u64, Vec<u8>>>,
}

impl Paged {
    fn new(size: u64, page: u64) -> Paged {
        Paged {
            size,
            page: page.max(1),
            pages: Mutex::new(BTreeMap::new()),
        }
    }

    /// Lock the page map, recovering from a poisoned lock (our ops never panic while holding it, so
    /// the data is always consistent) rather than propagating the panic.
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<u64, Vec<u8>>> {
        self.pages.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn byte(&self, off: u64) -> u8 {
        let idx = (off % self.page) as usize;
        self.lock().get(&(off / self.page)).map_or(0, |p| p[idx])
    }

    // The non-mmap fallback has no contiguous backing, so the width-specialized word ops just reuse
    // the per-byte path (this backend is the rare case where `mmap` was unavailable).
    fn read_word(&self, off: u64, width: u32) -> u64 {
        let mut raw = 0u64;
        for k in 0..width as u64 {
            raw |= (self.byte(off + k) as u64) << (8 * k);
        }
        raw
    }

    fn write_word(&self, off: u64, width: u32, val: u64) {
        for k in 0..width as u64 {
            self.set_byte(off + k, (val >> (8 * k)) as u8);
        }
    }

    fn set_byte(&self, off: u64, b: u8) {
        let page = self.page as usize;
        let idx = (off % self.page) as usize;
        let key = off / self.page;
        self.lock().entry(key).or_insert_with(|| vec![0u8; page])[idx] = b;
    }

    /// Walk `[off, off+len)`, clamped to `size`, one page at a time: `f(page key, offset in the page,
    /// bytes, bytes already walked)`. Every bulk op goes through here, so each costs one map lookup
    /// and one slice op per page. A lookup per byte made `Paged` nearly all of each differential's
    /// Miri time, and more of it the larger the region.
    fn for_pages(&self, off: u64, len: u64, mut f: impl FnMut(u64, usize, usize, usize)) {
        let len = len.min(self.size.saturating_sub(off));
        let mut done = 0;
        while done < len {
            let o = off + done;
            let idx = o % self.page;
            let take = (self.page - idx).min(len - done);
            f(o / self.page, idx as usize, take as usize, done as usize);
            done += take;
        }
    }

    fn zero(&self, off: u64, len: u64) {
        let mut map = self.lock();
        // A whole page is dropped (an absent page reads zero); a partial one is cleared in place.
        self.for_pages(off, len, |key, idx, take, _| {
            if take as u64 == self.page {
                map.remove(&key);
            } else if let Some(p) = map.get_mut(&key) {
                p[idx..idx + take].fill(0);
            }
        });
    }

    fn fill(&self, off: u64, len: u64, b: u8) {
        if b == 0 {
            return self.zero(off, len); // a zero fill is exactly the page-dropping `zero`
        }
        let page_sz = self.page as usize;
        let mut map = self.lock();
        self.for_pages(off, len, |key, idx, take, _| {
            map.entry(key).or_insert_with(|| vec![0u8; page_sz])[idx..idx + take].fill(b)
        });
    }

    fn copy_within(&self, dst: u64, src: u64, len: u64) {
        // Snapshot the source first (overlap-safe, mirroring the interpreter oracle), then write it
        // back at `dst`. The portable path has no contiguous backing to `memmove`, so this is the
        // rare-fallback cost.
        let mut buf = vec![0u8; len as usize];
        self.read_into(src, &mut buf);
        self.write_from(dst, &buf);
    }

    // Bytes past `size` are left as they are (audit #6: inert past range).
    fn read_into(&self, off: u64, out: &mut [u8]) {
        let map = self.lock();
        self.for_pages(off, out.len() as u64, |key, idx, take, done| {
            let dst = &mut out[done..done + take];
            match map.get(&key) {
                Some(p) => dst.copy_from_slice(&p[idx..idx + take]),
                None => dst.fill(0),
            }
        });
    }

    // The bulk slice-store (the write counterpart of `read_into`), instead of the per-byte
    // `set_byte` (a lock + `BTreeMap` entry per byte). The hot fork/checkpoint `seed` copies the whole
    // 2 MB window through here, so on the non-mmap `Paged` path this is the difference between ~2 M
    // locked map ops and ~32 page inserts (#1080 browser bash-fork perf). Bytes past `size` are
    // dropped.
    fn write_from(&self, off: u64, data: &[u8]) {
        let page_sz = self.page as usize;
        let mut map = self.lock();
        self.for_pages(off, data.len() as u64, |key, idx, take, done| {
            map.entry(key).or_insert_with(|| vec![0u8; page_sz])[idx..idx + take]
                .copy_from_slice(&data[done..done + take])
        });
    }

    // The atomic ops hold the lock across the whole read-modify-write, so they are atomic with
    // respect to one another (true atomicity vs. other backings comes from `Mapped`).
    fn load_locked(map: &BTreeMap<u64, Vec<u8>>, page: u64, off: u64, width: u32) -> u64 {
        let mut raw = 0u64;
        for k in 0..width as u64 {
            let o = off + k;
            let idx = (o % page) as usize;
            let b = map.get(&(o / page)).map_or(0, |p| p[idx]);
            raw |= (b as u64) << (8 * k);
        }
        raw
    }

    fn store_locked(map: &mut BTreeMap<u64, Vec<u8>>, page: u64, off: u64, width: u32, val: u64) {
        let page_sz = page as usize;
        for k in 0..width as u64 {
            let o = off + k;
            let idx = (o % page) as usize;
            map.entry(o / page).or_insert_with(|| vec![0u8; page_sz])[idx] = (val >> (8 * k)) as u8;
        }
    }

    fn atomic_load(&self, off: u64, width: u32) -> u64 {
        Self::load_locked(&self.lock(), self.page, off, width)
    }

    fn atomic_store(&self, off: u64, width: u32, val: u64) {
        Self::store_locked(&mut self.lock(), self.page, off, width, val);
    }

    fn atomic_rmw(&self, off: u64, width: u32, op: RmwOp, val: u64) -> u64 {
        let mut map = self.lock();
        let old = Self::load_locked(&map, self.page, off, width);
        Self::store_locked(
            &mut map,
            self.page,
            off,
            width,
            rmw_apply(op, old, val, width),
        );
        old
    }

    fn atomic_cmpxchg(&self, off: u64, width: u32, expected: u64, replacement: u64) -> u64 {
        let mut map = self.lock();
        let old = Self::load_locked(&map, self.page, off, width);
        if old == (expected & width_mask(width)) {
            Self::store_locked(&mut map, self.page, off, width, replacement);
        }
        old
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn each_region(size: u64, page: u64, mut f: impl FnMut(Region)) {
        f(Region::new(size, page)); // platform default (mmap on unix)
        f(Region::paged(size, page)); // force the portable path
        f(Region::owned_zeroed(size, page).expect("test sizes allocate")); // the owned flat buffer
    }

    /// #816 item 3 — the owned flat backing's contract: flat-addressable (`raw_base`) on every
    /// target with an 8-aligned base (valid naturally-aligned atomics), zero-initialized, sized
    /// as asked; a zero-size ask is `None` (fail-soft), not a zero-size allocation.
    #[test]
    fn owned_region_is_flat_aligned_zeroed() {
        let r = Region::owned_zeroed(1 << 16, 4096).expect("64 KiB allocates");
        let base = r.raw_base().expect("an owned region is flat-addressable");
        assert_eq!(base as usize % 8, 0, "8-aligned for the widest atomic");
        assert_eq!(r.len(), 1 << 16);
        assert_eq!(r.byte(0), 0, "zero-initialized");
        assert_eq!(r.byte((1 << 16) - 1), 0, "to the last byte");
        assert!(Region::owned_zeroed(0, 4096).is_none(), "zero-size is None");
    }

    #[test]
    fn byte_rw_and_zero_default() {
        each_region(1 << 16, 4096, |r| {
            assert_eq!(r.byte(10), 0);
            r.set_byte(10, 0xAB);
            assert_eq!(r.byte(10), 0xAB);
            r.zero(0, 4096);
            assert_eq!(r.byte(10), 0);
        });
    }

    #[test]
    fn out_of_range_is_inert() {
        let r = Region::new(4096, 4096);
        r.set_byte(1 << 20, 1); // ignored
        assert_eq!(r.byte(1 << 20), 0);
    }

    #[test]
    fn atomics_value_semantics() {
        each_region(1 << 16, 4096, |r| {
            r.atomic_store(8, 8, 0x1122_3344_5566_7788);
            assert_eq!(r.atomic_load(8, 8), 0x1122_3344_5566_7788);
            assert_eq!(r.atomic_rmw(8, 8, RmwOp::Add, 1), 0x1122_3344_5566_7788);
            assert_eq!(r.atomic_load(8, 8), 0x1122_3344_5566_7789);
            // cmpxchg miss leaves it; hit swaps it.
            assert_eq!(r.atomic_cmpxchg(8, 8, 0, 7), 0x1122_3344_5566_7789);
            assert_eq!(r.atomic_load(8, 8), 0x1122_3344_5566_7789);
            assert_eq!(
                r.atomic_cmpxchg(8, 8, 0x1122_3344_5566_7789, 7),
                0x1122_3344_5566_7789
            );
            assert_eq!(r.atomic_load(8, 8), 7);
            // 32-bit width truncates.
            r.atomic_store(16, 4, 0xDEAD_BEEF);
            assert_eq!(r.atomic_load(16, 4), 0xDEAD_BEEF);
            assert_eq!(r.atomic_rmw(16, 4, RmwOp::Xchg, 1), 0xDEAD_BEEF);
        });
    }

    #[test]
    fn read_into_spans_pages() {
        each_region(1 << 16, 4096, |r| {
            r.set_byte(4095, 1);
            r.set_byte(4096, 2);
            let mut out = [0u8; 4];
            r.read_into(4094, &mut out);
            assert_eq!(out, [0, 1, 2, 0]);
            // A read that runs past the end fills the in-range prefix and leaves the rest as it was.
            r.set_byte((1 << 16) - 1, 3);
            let mut tail = [9u8; 4];
            r.read_into((1 << 16) - 2, &mut tail);
            assert_eq!(tail, [0, 3, 9, 9]);
            r.read_into(1 << 16, &mut tail);
            assert_eq!(tail, [0, 3, 9, 9], "a read from the end touches nothing");
        });
    }

    #[test]
    fn write_from_round_trips_across_pages_and_backings() {
        each_region(1 << 16, 4096, |r| {
            // A slice that spans a page boundary (partial head + whole-page interior + partial tail):
            // the bulk store must land byte-identically to a per-byte `set_byte` loop.
            let data: Vec<u8> = (0u32..8200).map(|i| (i % 251) as u8).collect();
            r.write_from(4090, &data);
            let mut out = vec![0u8; data.len()];
            r.read_into(4090, &mut out);
            assert_eq!(out, data, "write_from → read_into round-trips");
            assert_eq!(r.byte(4089), 0, "the byte before the span is untouched");
            assert_eq!(
                r.byte(4090 + data.len() as u64),
                0,
                "the byte after is untouched"
            );
            // A second write over part of it overwrites exactly that sub-span, nothing more.
            r.write_from(4090, &[0xEE; 3]);
            assert_eq!([r.byte(4090), r.byte(4091), r.byte(4092)], [0xEE; 3]);
            assert_eq!(r.byte(4093), data[3], "past the overwrite is unchanged");
            // An out-of-range tail is dropped (the caller confined; belt-and-suspenders), no panic.
            r.write_from((1 << 16) - 2, &[1, 2, 3, 4]);
            assert_eq!([r.byte((1 << 16) - 2), r.byte((1 << 16) - 1)], [1, 2]);
        });
    }

    #[test]
    fn fill_sets_span_and_clamps() {
        each_region(1 << 16, 4096, |r| {
            r.fill(10, 5, 0xAB);
            assert_eq!(r.byte(9), 0);
            for o in 10..15 {
                assert_eq!(r.byte(o), 0xAB);
            }
            assert_eq!(r.byte(15), 0);
            // A zero fill clears it again (the `zero` fast path).
            r.fill(10, 5, 0);
            assert_eq!(r.byte(12), 0);
            // Length past the region end is clamped, not out-of-bounds.
            r.fill((1 << 16) - 2, 100, 0xCD);
            assert_eq!(r.byte((1 << 16) - 1), 0xCD);
        });
    }

    #[test]
    fn copy_within_is_overlap_safe() {
        // Reference: an overlap-safe (memmove) copy against a plain Vec.
        let scalar = |src_off: u64, dst_off: u64, len: u64, seed: &[u8]| -> Vec<u8> {
            let mut v = seed.to_vec();
            let window: Vec<u8> = (0..len).map(|k| v[(src_off + k) as usize]).collect();
            for (k, b) in window.iter().enumerate() {
                v[dst_off as usize + k] = *b;
            }
            v
        };
        let cases = [
            (0u64, 8u64, 8u64), // disjoint forward
            (8, 0, 8),          // disjoint backward
            (0, 4, 8),          // overlap, dst > src (backward memmove)
            (4, 0, 8),          // overlap, dst < src (forward memmove)
            (0, 0, 8),          // self-copy no-op
        ];
        for (src, dst, len) in cases {
            let seed: Vec<u8> = (0..64u8).collect();
            each_region(1 << 16, 4096, |r| {
                for (i, b) in seed.iter().enumerate() {
                    r.set_byte(i as u64, *b);
                }
                r.copy_within(dst, src, len);
                let want = scalar(src, dst, len, &seed);
                for (i, b) in want.iter().enumerate() {
                    assert_eq!(
                        r.byte(i as u64),
                        *b,
                        "case src={src} dst={dst} len={len} at {i}"
                    );
                }
            });
        }
    }

    #[test]
    fn region_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Region>();
    }

    /// The headline Phase-2 capability: many OS threads sharing `&Region` and racing on one atomic
    /// counter still land on the exact total — i.e. the atomic RMWs are genuinely atomic across
    /// threads over the shared substrate, not just value-correct single-threaded.
    #[test]
    fn shared_atomic_counter_across_threads() {
        let threads: u64 = 8;
        let iters: u64 = if cfg!(miri) { 200 } else { 20_000 }; // miri's race detector is slow
        let r = Region::new(1 << 16, 4096);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    for _ in 0..iters {
                        r.atomic_rmw(0, 8, RmwOp::Add, 1);
                    }
                });
            }
        });
        assert_eq!(r.atomic_load(0, 8), threads * iters);
    }

    /// Non-atomic sharing too: threads writing *disjoint* byte ranges through one `&Region` all land
    /// (no data race — distinct addresses), proving the shared image is one backing, not per-thread.
    #[test]
    fn shared_disjoint_plain_writes() {
        let threads: u64 = 8;
        let span: u64 = if cfg!(miri) { 128 } else { 1024 };
        let r = Region::new(1 << 16, 4096);
        std::thread::scope(|s| {
            for t in 0..threads {
                let r = &r;
                s.spawn(move || {
                    let v = (t as u8).wrapping_add(1);
                    for i in 0..span {
                        r.set_byte(t * span + i, v);
                    }
                });
            }
        });
        for t in 0..threads {
            let v = (t as u8).wrapping_add(1);
            assert_eq!(r.byte(t * span), v);
            assert_eq!(r.byte(t * span + span - 1), v);
        }
    }

    /// The parallel-wasm backing carries the same genuine cross-thread atomics as the `mmap` path,
    /// over **caller-owned** memory: 8 OS threads racing one counter through `&Region::Shared` land on
    /// the exact total. This is the native stand-in for the wasm Worker pool — identical
    /// `core::sync::atomic` lowering (`i32`/`i64.atomic.rmw` under `+atomics`), here over a heap
    /// allocation the threads share — so a green run here means the substrate is parallel-ready.
    #[test]
    fn shared_backing_atomic_counter_across_threads() {
        let threads: u64 = 8;
        let iters: u64 = if cfg!(miri) { 200 } else { 20_000 };
        let size = 1u64 << 16;
        let layout = std::alloc::Layout::from_size_align(size as usize, 8).unwrap();
        // SAFETY: 8-aligned (widest atomic) zeroed backing; freed after the region + threads finish.
        // Raw alloc (not `Vec`) so miri checks the raw-pointer atomics with no Rust-reference aliasing
        // — the same discipline `Mapped` uses under miri.
        let base = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!base.is_null());
        {
            // SAFETY: `base` is `size` valid 8-aligned bytes living to the end of this block, touched
            // only through `r` (and `&r` shared across the scoped threads).
            let r = unsafe { Region::shared(base, size) };
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        for _ in 0..iters {
                            r.atomic_rmw(0, 8, RmwOp::Add, 1);
                        }
                    });
                }
            });
            assert_eq!(r.atomic_load(0, 8), threads * iters);
        }
        // SAFETY: same layout; `r` (and all borrows) dropped above.
        unsafe { std::alloc::dealloc(base, layout) };
    }

    /// The in-tree differential ([`differential`]) at the standard op count (miri runs every op
    /// through its interpreter + provenance/race checkers, so far fewer there). **Every** backing's
    /// differential goes through here so the miri budget lives in exactly one place — a test that
    /// hardcodes `20_000` instead silently costs the nightly miri job orders of magnitude more than
    /// the rest of the crate's suite combined. `seed` stays per-caller so each backing still fuzzes
    /// its own op stream.
    pub(super) fn fuzz_against(a: &Region, b: &Region, size: u64, page: u64, seed: u64) {
        let ops = if cfg!(miri) { 400 } else { 20_000 };
        differential(a, b, size, page, ops, seed).unwrap();
    }

    /// The **one** raw-pointer accessor body (`Shared`, which `Mapped` now merely `mmap`-owns and
    /// delegates to) vs the `Paged` safe reference — gates that the `unsafe` atomics/bulk ops agree
    /// with the safe model byte-for-byte across 20k ops. The former `Mapped`-vs-`Paged` twin was a
    /// drift gate between two copies of this body; with the copies merged, drift is unrepresentable,
    /// so that test could no longer fail and was deleted (invariant 1). The unix `mmap` lifecycle
    /// stays covered by `Region::new` in the unit tests + `shared_atomic_counter_across_threads`.
    #[test]
    fn differential_shared_vs_paged_fuzz() {
        let (size, page) = (3 * 4096, 4096);
        let layout = std::alloc::Layout::from_size_align(size as usize, 8).unwrap();
        // SAFETY: an 8-aligned zeroed backing, freed below once `a` (no borrows escape) is dropped.
        let base = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!base.is_null());
        // SAFETY: `base` is `size` valid 8-aligned bytes used only through `a` within this scope.
        let a = unsafe { Region::shared(base, size) };
        fuzz_against(
            &a,
            &Region::paged(size, page),
            size,
            page,
            0x9e37_79b9_7f4a_7c15,
        );
        drop(a);
        // SAFETY: same layout; `a` dropped above.
        unsafe { std::alloc::dealloc(base, layout) };
    }

    /// `Mapped` has its own page-dropping [`zero`](mapped::Mapped::zero) again (#2267), so it can
    /// drift from the `Paged` reference — the twin deleted when `Mapped` only delegated to `Shared`
    /// is back. Three pages, so the fuzz's random zero/fill ranges (up to two pages) hit whole-page
    /// drops and partial edges alike. (Under miri the backing is a heap buffer and `zero` writes.)
    #[cfg(unix)]
    #[test]
    fn differential_mapped_vs_paged_fuzz() {
        let (size, page) = (3 * 4096, 4096);
        let a = Region::new(size, page);
        assert!(
            matches!(a.kind, RegionKind::Mapped(_)),
            "unix Region::new is the mmap backing"
        );
        fuzz_against(
            &a,
            &Region::paged(size, page),
            size,
            page,
            0x2267_0d0e_5a11_d0e5,
        );
    }

    /// The point of `Mapped::zero` on Linux: whole pages are handed back rather than written, so a
    /// large zero — what a `vm_map` commit issues — leaves an untouched range unbacked and releases a
    /// dirty one, while partial edge pages are cleared in place. Checked per page with `mincore`,
    /// which reads only this mapping, so parallel tests cannot perturb it (unlike process RSS).
    /// Residency is read before any byte is: a read of a dropped page maps the zero page back in.
    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    #[test]
    fn mapped_zero_drops_whole_pages() {
        // SAFETY: `sysconf` has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
        let r = Region::new(64 * page, page);
        let RegionKind::Mapped(m) = &r.kind else {
            panic!("unix Region::new is the mmap backing")
        };
        let base = m.raw.base_ptr();
        let resident = |first: u64, n: u64| -> Vec<bool> {
            let mut v = vec![0u8; n as usize];
            // SAFETY: pages `[first, first+n)` lie inside this live mapping; `v` is one byte a page.
            let rc = unsafe {
                libc::mincore(
                    base.add((first * page) as usize) as *mut libc::c_void,
                    (n * page) as usize,
                    v.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0);
            v.iter().map(|b| b & 1 == 1).collect()
        };
        // Zeroing a never-touched range must not back it.
        r.zero(8 * page, 48 * page);
        assert!(
            resident(8, 48).iter().all(|&x| !x),
            "an untouched zero faulted pages in"
        );
        // Dirty pages 1..=6, then zero `[page+100, 6*page-100)`: whole pages 2..=4 are dropped,
        // the partial edges 1 and 5 are cleared in place, page 6 is outside the range.
        for off in page..7 * page {
            r.set_byte(off, 0xAB);
        }
        let (lo, hi) = (page + 100, 6 * page - 100);
        r.zero(lo, hi - lo);
        assert_eq!(resident(1, 6), [true, false, false, false, true, true]);
        for off in page..7 * page {
            let want = if (lo..hi).contains(&off) { 0 } else { 0xAB };
            assert_eq!(r.byte(off), want, "byte {off}");
        }
        // A dropped page is an ordinary page again once written.
        r.set_byte(3 * page + 7, 0x5A);
        assert_eq!(r.byte(3 * page + 7), 0x5A);
    }

    /// #2517 — the address space read from the initial stack holds what the process maps: this
    /// thread's stack and a fresh mapping both lie below its top.
    #[cfg(all(any(target_os = "linux", target_os = "android"), not(miri)))]
    #[test]
    fn the_address_space_holds_the_process_mappings() {
        let bits = user_address_bits().expect("Linux and Android give every process AT_RANDOM");
        assert!(bits >= 32, "{bits} bits");
        let on_stack = &bits as *const u32 as u64;
        // SAFETY: `sysconf` has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
        let r = Region::new(16 * page, page);
        let RegionKind::Mapped(m) = &r.kind else {
            panic!("unix Region::new is the mmap backing")
        };
        for at in [on_stack, m.raw.base_ptr() as u64] {
            assert!(
                at < 1 << bits,
                "{at:#x} lies past a {bits}-bit address space"
            );
        }
    }
}

/// A native stand-in for the browser's JS-backed [`ForeignOps`]: each foreign id is a zeroed `Vec<u8>`
/// behind a `Mutex`, atomics done with the same value math the `Paged` reference uses. Lets the
/// `Foreign` dispatch (bounds, clamping, word assembly, kind codes) be gated natively; the browser's
/// real-Chromium self-test gates the JS half over a real `WebAssembly.Memory`.
#[cfg(test)]
mod mock_foreign {
    use super::{rmw_apply, width_mask, ForeignOps, RmwOp};
    use std::sync::Mutex;

    static MEMS: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

    pub fn new_mem(size: u64) -> u32 {
        let mut g = MEMS.lock().unwrap();
        g.push(vec![0u8; size as usize]);
        (g.len() - 1) as u32
    }

    fn read_span(id: u32, off: u64, out: &mut [u8]) {
        let g = MEMS.lock().unwrap();
        let o = off as usize;
        out.copy_from_slice(&g[id as usize][o..o + out.len()]);
    }
    fn write_span(id: u32, off: u64, data: &[u8]) {
        let mut g = MEMS.lock().unwrap();
        let o = off as usize;
        g[id as usize][o..o + data.len()].copy_from_slice(data);
    }
    unsafe extern "C" fn read(id: u32, off: u64, dst: *mut u8, len: usize) {
        // SAFETY: the caller's contract (`ForeignOps::read`).
        read_span(id, off, unsafe { std::slice::from_raw_parts_mut(dst, len) })
    }
    unsafe extern "C" fn write(id: u32, off: u64, src: *const u8, len: usize) {
        // SAFETY: the caller's contract (`ForeignOps::write`).
        write_span(id, off, unsafe { std::slice::from_raw_parts(src, len) })
    }
    extern "C" fn load(id: u32, off: u64, width: u32) -> u64 {
        let mut b = [0u8; 8];
        read_span(id, off, &mut b[..width as usize]);
        u64::from_le_bytes(b)
    }
    extern "C" fn store(id: u32, off: u64, width: u32, val: u64) {
        write_span(id, off, &val.to_le_bytes()[..width as usize]);
    }
    extern "C" fn fill(id: u32, off: u64, len: u64, b: u8) {
        let mut g = MEMS.lock().unwrap();
        let o = off as usize;
        g[id as usize][o..o + len as usize].fill(b);
    }
    extern "C" fn copy_within(id: u32, dst: u64, src: u64, len: u64) {
        let mut g = MEMS.lock().unwrap();
        let (d, s, n) = (dst as usize, src as usize, len as usize);
        g[id as usize].copy_within(s..s + n, d);
    }
    extern "C" fn atomic(id: u32, kind: u32, off: u64, width: u32, a: u64, b: u64) -> u64 {
        let mut g = MEMS.lock().unwrap();
        let m = &mut g[id as usize];
        let o = off as usize;
        let w = width as usize;
        let mut raw = [0u8; 8];
        raw[..w].copy_from_slice(&m[o..o + w]);
        let old = u64::from_le_bytes(raw) & width_mask(width);
        let new = match kind {
            0 => return old,
            1 => a & width_mask(width),
            8 => {
                if old == (a & width_mask(width)) {
                    b & width_mask(width)
                } else {
                    return old;
                }
            }
            k => {
                let op = [
                    RmwOp::Add,
                    RmwOp::Sub,
                    RmwOp::And,
                    RmwOp::Or,
                    RmwOp::Xor,
                    RmwOp::Xchg,
                ][(k - 2) as usize];
                rmw_apply(op, old, a, width)
            }
        };
        m[o..o + w].copy_from_slice(&new.to_le_bytes()[..w]);
        old
    }

    extern "C" fn grow(id: u32, len: u64) -> u32 {
        let mut g = MEMS.lock().unwrap();
        let m = &mut g[id as usize];
        if m.len() < len as usize {
            m.resize(len as usize, 0);
        }
        1
    }

    static LAST_RELEASED_LEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// A released memory's bytes go; its id is not reused.
    extern "C" fn release(id: u32, dirty_len: u64) {
        LAST_RELEASED_LEN.store(dirty_len, std::sync::atomic::Ordering::SeqCst);
        MEMS.lock().unwrap()[id as usize] = Vec::new();
    }

    pub fn last_released_len() -> u64 {
        LAST_RELEASED_LEN.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Whether memory `id` is still held.
    pub fn held(id: u32) -> bool {
        !MEMS.lock().unwrap()[id as usize].is_empty()
    }

    pub static OPS: ForeignOps = ForeignOps {
        read,
        write,
        load,
        store,
        fill,
        copy_within,
        atomic,
        grow,
        release,
    };
}

#[cfg(test)]
mod foreign_tests {
    use super::*;

    /// The proxied `Foreign` dispatch vs the `Paged` safe reference — the same 20k-op differential the
    /// raw body is gated by. Covers bounds/clamping before the call, word assembly, and the atomic
    /// kind codes the JS side must honour ([`ForeignOps`] contract).
    #[test]
    fn differential_foreign_vs_paged_fuzz() {
        let (size, page) = (3 * 4096, 4096);
        let id = mock_foreign::new_mem(size);
        let a = Region::foreign(id, size, mock_foreign::OPS);
        super::tests::fuzz_against(
            &a,
            &Region::paged(size, page),
            size,
            page,
            0x1234_5678_9abc_def1,
        );
    }

    /// A `Foreign` is not flat-addressable, its length follows the foreign memory's growth (never
    /// shrinking), and accesses past the current length are inert — exactly `Paged`'s contract.
    #[test]
    fn foreign_length_grows_and_is_not_flat() {
        let id = mock_foreign::new_mem(8192);
        let r = Region::foreign(id, 4096, mock_foreign::OPS);
        assert!(r.raw_base().is_none());
        assert!(r.raw_base_at(0).is_none());
        r.set_byte(5000, 7);
        assert_eq!(
            r.byte(5000),
            0,
            "past the current length: dropped / reads zero"
        );
        assert!(r.grow_to(8192), "the mock grows");
        assert_eq!(r.len(), 8192);
        r.set_foreign_len(100);
        assert_eq!(r.len(), 8192, "never shrinks");
        assert!(r.grow_to(100), "already fits");
        assert!(
            !Region::paged(64, 64).grow_to(65),
            "a fixed backing cannot grow"
        );
        r.write_word(5000, 4, 0xdead_beef);
        assert_eq!(r.read_word(5000, 4), 0xdead_beef);
        assert_eq!(r.atomic_rmw(5000, 4, RmwOp::Add, 1), 0xdead_beef);
        assert_eq!(r.atomic_load(5000, 4), 0xdead_bef0);
    }

    /// The embedder hears that a region is gone as it drops, with its high-water `dirty_len`
    /// (#2651), and only then: its memory can go or be recycled after zeroing `[0, dirty_len)`.
    #[test]
    fn a_foreign_region_releases_its_memory_as_it_drops() {
        let id = mock_foreign::new_mem(4096);
        let r = Region::foreign(id, 4096, mock_foreign::OPS);
        r.set_byte(8, 1);
        assert!(mock_foreign::held(id), "a live region holds its memory");
        drop(r);
        assert!(!mock_foreign::held(id), "the dropped region released it");
        assert_eq!(mock_foreign::last_released_len(), 4096);

        let id2 = mock_foreign::new_mem(4096);
        let r2 = Region::foreign(id2, 4096, mock_foreign::OPS);
        assert!(r2.grow_to(16384));
        drop(r2);
        assert!(!mock_foreign::held(id2));
        assert_eq!(mock_foreign::last_released_len(), 16384);
    }
}

#[cfg(test)]
mod growable_tests {
    //! #1312 — the relocatable owned backing a cooperative run's window grows into.

    use super::*;

    /// The whole point: `grow_to` extends the addressable set, **preserving** what was written and
    /// zeroing the new tail (a grown page must read as a fresh `map`-committed page). The base is
    /// allowed to move — callers re-read it, which is the contract this variant trades for growth.
    #[test]
    fn growing_preserves_bytes_and_zeroes_the_new_tail() {
        let page = 4096;
        let r = Region::growable(page, page).expect("growable region");
        assert!(r.can_grow(), "the map-commit path keys on this");
        assert_eq!(r.len(), page);
        r.write_from(0, b"before-the-grow");
        r.write_word(64, 8, 0x0123_4567_89ab_cdef);

        assert!(r.grow_to(5 * page), "the allocator serves a modest grow");
        assert_eq!(r.len(), 5 * page, "the request is now addressable");

        let mut got = [0u8; 15];
        r.read_into(0, &mut got);
        assert_eq!(&got, b"before-the-grow", "prior bytes survive relocation");
        assert_eq!(r.read_word(64, 8), 0x0123_4567_89ab_cdef);
        assert_eq!(r.byte(4 * page), 0, "the grown tail reads as fresh zero");
        assert_eq!(r.read_word(4 * page + 8, 8), 0);

        // Reachable only because the region grew: write high, read it back.
        r.set_byte(4 * page + 3, 0xab);
        assert_eq!(r.byte(4 * page + 3), 0xab);
    }

    /// #2407 — a grow makes addressable what was asked for, page-rounded, and no more: the allocation
    /// may double, but its slack is out of reach, so a write there is dropped, until a later grow
    /// reaches it and zeroes it.
    #[test]
    fn its_length_is_what_was_asked_for() {
        let page = 4096;
        let r = Region::growable(4 * page, page).expect("growable region");
        assert!(r.grow_to(4 * page + 1));
        assert_eq!(r.len(), 5 * page, "page-rounded, and no more");
        r.set_byte(6 * page, 0xab);
        assert_eq!(r.byte(6 * page), 0, "past its length, a write is dropped");
        assert!(r.grow_to(7 * page), "inside the allocation");
        assert_eq!(r.len(), 7 * page);
        let mut grown = vec![0xffu8; 2 * page as usize];
        r.read_into(5 * page, &mut grown);
        assert!(
            grown.iter().all(|&b| b == 0),
            "the bytes it reaches read zero"
        );
    }

    /// A grow the allocator cannot serve leaves the region **exactly** as it was and reports
    /// failure, so `Mem::map` answers `-ENOMEM` before it touches any page state (invariant 5:
    /// errors are values). A grow that already fits is a no-op success.
    #[test]
    fn a_refused_grow_changes_nothing() {
        let page = 4096;
        let r = Region::growable(page, page).expect("growable region");
        r.write_from(0, b"intact");
        let (base, len) = (r.raw_base(), r.len());

        assert!(!r.grow_to(u64::MAX), "no host serves a 2^64-byte buffer");
        assert!(
            !r.grow_to((isize::MAX as u64) + 1),
            "past isize::MAX is not a valid layout: refused, never passed to realloc"
        );
        assert_eq!(r.len(), len, "length unchanged after a refusal");
        assert_eq!(r.raw_base(), base, "buffer unchanged after a refusal");
        let mut got = [0u8; 6];
        r.read_into(0, &mut got);
        assert_eq!(&got, b"intact");

        assert!(r.grow_to(page), "already fits — a no-op success");
        assert!(r.grow_to(0));
        assert_eq!(r.len(), len);
    }

    /// The relocation contract, stated as a test: `raw_base` is a snapshot, not an identity. A
    /// caller that caches it across a grow is the bug this variant's docs forbid — every driver
    /// re-reads it per event and after each cross-tier bounce.
    #[test]
    fn the_base_is_only_valid_until_the_next_grow() {
        let page = 4096;
        let r = Region::growable(page, page).expect("growable region");
        let before = r.raw_base().expect("flat-addressable");
        // Grow far enough that an in-place extension is unlikely (but never assert that it moved —
        // the allocator is free to extend in place, and both outcomes are correct).
        assert!(r.grow_to(64 * page));
        let after = r.raw_base().expect("still flat-addressable");
        assert_eq!(
            r.raw_base_at(32 * page),
            Some(unsafe { after.add(32 * page as usize) }),
            "offsets resolve against the CURRENT base"
        );
        let _ = before; // deliberately unused: reading through it after the grow would be UB
    }

    /// A growable region serves every accessor identically to the safe `Paged` reference — the same
    /// differential the raw and proxied bodies are gated by, run at a size it was grown into (so the
    /// ops land in reallocated memory, not just the original buffer).
    #[test]
    fn differential_growable_vs_paged_fuzz() {
        let (size, page) = (3 * 4096, 4096);
        let a = Region::growable(page, page).expect("growable region");
        assert!(a.grow_to(size), "grow before the differential");
        super::tests::fuzz_against(
            &a,
            &Region::paged(size, page),
            size,
            page,
            0x0f1e_2d3c_4b5a_6978,
        );
    }
}

/// #1710 — the lazy, lock-free two-level table `Region::new` falls back to without `mmap`.
#[cfg(test)]
mod sparse_tests {
    use super::*;

    const SEG: u64 = Sparse::SEG;

    fn sparse(size: u64) -> Region {
        Region::sparse(size).expect("within Sparse::MAX_SIZE")
    }

    fn segments(r: &Region) -> usize {
        match &r.kind {
            RegionKind::Sparse(s) => s.segments(),
            _ => unreachable!("a Sparse region"),
        }
    }

    /// The standard differential every backing is gated by, over a region that spans segment
    /// boundaries, against the safe `Paged` reference.
    #[test]
    fn differential_sparse_vs_paged_fuzz() {
        let (size, page) = (2 * SEG + 3 * 4096, 4096);
        tests::fuzz_against(
            &sparse(size),
            &Region::paged(size, page),
            size,
            page,
            0x5a17_0e5e_1710_0001,
        );
    }

    /// Accesses that straddle a segment boundary, and a second-level table boundary (256 MiB), land
    /// byte-for-byte where `Paged` puts them — and only the touched segments are allocated.
    #[test]
    fn straddling_accesses_match_paged() {
        let table = SEG << 12; // one second-level table's span
        let size = table + 2 * SEG;
        let (s, p) = (sparse(size), Region::paged(size, 4096));
        for edge in [SEG, table] {
            for (off, width) in [(edge - 3, 8u32), (edge - 1, 2), (edge - 2, 4)] {
                s.write_word(off, width, 0x0102_0304_0506_0708);
                p.write_word(off, width, 0x0102_0304_0506_0708);
                assert_eq!(
                    s.read_word(off, width),
                    p.read_word(off, width),
                    "{off}+{width}"
                );
            }
            let data: Vec<u8> = (0..100).collect();
            s.write_from(edge - 50, &data);
            p.write_from(edge - 50, &data);
            s.fill(edge - 7, 14, 0xee);
            p.fill(edge - 7, 14, 0xee);
            let (mut a, mut b) = ([0u8; 128], [0u8; 128]);
            s.read_into(edge - 64, &mut a);
            p.read_into(edge - 64, &mut b);
            assert_eq!(a, b, "bulk ops across the boundary at {edge}");
        }
        assert_eq!(
            segments(&s),
            4,
            "two segments at each boundary, nothing else"
        );
    }

    /// Overlapping copies longer than a segment, in both directions, against a plain `Vec` model
    /// (`slice::copy_within` is the memmove the region must match). The model, not `Paged`, keeps the
    /// test fast under Miri: `Paged` copies byte by byte, and these copies are 64 KiB and up.
    #[test]
    fn overlapping_copies_longer_than_a_segment_match_a_vec() {
        let size = 3 * SEG;
        let s = sparse(size);
        let mut model: Vec<u8> = (0..size).map(|i| (i * 7 + 3) as u8).collect();
        s.write_from(0, &model);
        for (dst, src, len) in [
            (100, 5000, SEG + 17),  // dst below src: forward
            (5000, 100, SEG + 17),  // dst above src: backward
            (SEG - 1, SEG + 1, 64), // short overlap across a boundary
            (7, 7, SEG + 5),        // in place
        ] {
            s.copy_within(dst, src, len);
            let (d, sr, n) = (dst as usize, src as usize, len as usize);
            model.copy_within(sr..sr + n, d);
            let mut got = vec![0u8; size as usize];
            s.read_into(0, &mut got);
            assert!(got == model, "copy_within({dst}, {src}, {len}) diverged");
        }
    }

    /// Reads, zeroing and zero fills allocate nothing; a write allocates only the segment it lands in.
    /// This is what makes a 2^40 reservation affordable.
    #[test]
    fn only_writes_allocate() {
        let r = sparse(1 << 40);
        let far = (1u64 << 39) + 12345;
        assert_eq!(r.read_word(far, 8), 0);
        assert_eq!(r.byte(far), 0);
        assert_eq!(r.atomic_load(far & !7, 8), 0);
        let mut buf = [1u8; 64];
        r.read_into(far, &mut buf);
        assert_eq!(buf, [0u8; 64], "an unwritten range reads zero");
        r.zero(far, 3 * SEG);
        r.fill(far, SEG, 0);
        assert_eq!(segments(&r), 0, "nothing written, nothing allocated");

        r.write_word(far, 8, 42);
        assert_eq!(r.read_word(far, 8), 42);
        assert_eq!(segments(&r), 1);
        assert_eq!(r.len(), 1 << 40);
        assert!(
            r.raw_base().is_none(),
            "segments are not contiguous: not flat-addressable"
        );
    }

    /// The top-level table is bounded: past `MAX_SIZE` there is no `Sparse`, and `Region::new` keeps
    /// the paged backing instead.
    #[test]
    fn the_table_is_bounded() {
        assert!(Region::sparse(Sparse::MAX_SIZE).is_some());
        assert!(Region::sparse(Sparse::MAX_SIZE + 1).is_none());
        assert!(Region::sparse(0).is_some(), "an empty region is valid");
    }

    /// Threads racing to install the same segment agree on one allocation: an atomic counter they all
    /// bump in a fresh region adds up, and disjoint plain writes across many segments all land.
    #[test]
    fn concurrent_first_writes_install_one_segment() {
        let threads: u64 = 8;
        let iters: u64 = if cfg!(miri) { 50 } else { 20_000 };
        let r = sparse(64 * SEG);
        std::thread::scope(|sc| {
            for t in 0..threads {
                let r = &r;
                sc.spawn(move || {
                    for i in 0..iters {
                        r.atomic_rmw(SEG + 8, 8, RmwOp::Add, 1);
                        r.set_byte(t * 7 * SEG + (i % 1024), t as u8 + 1);
                    }
                });
            }
        });
        assert_eq!(r.atomic_load(SEG + 8, 8), threads * iters);
        for t in 0..threads {
            assert_eq!(
                r.byte(t * 7 * SEG),
                t as u8 + 1,
                "thread {t}'s writes landed"
            );
        }
    }
}

#[cfg(test)]
mod backing_bound_tests {
    //! #1191 — the word/atomic accessors are bounded to the backing: an interpreter that admitted a
    //! page past a caller-provided backing (the reservation is wider than a `Region::shared` window
    //! slice) must read zero / drop the write, never touch the host memory behind the buffer.
    use super::*;

    #[test]
    fn word_and_atomic_accessors_stop_at_the_backing_end() {
        // A 32-byte buffer; the region covers only the first 16 — the last 16 are the canary.
        let mut buf = [0u8; 32];
        for (i, b) in buf.iter_mut().enumerate().skip(16) {
            *b = 0xA5 ^ i as u8;
        }
        let canary = buf[16..].to_vec();
        // SAFETY: `buf` outlives the region and is touched only through it below.
        let r = unsafe { Region::shared(buf.as_mut_ptr(), 16) };
        r.write_word(8, 8, 0x1122_3344_5566_7788);
        assert_eq!(
            r.read_word(8, 8),
            0x1122_3344_5566_7788,
            "in-range round-trips"
        );
        // Exactly past the end, and straddling it: reads zero, writes dropped, rmw/cmpxchg inert.
        for (off, width) in [(16u64, 8u32), (12, 8), (15, 2), (u64::MAX - 3, 8)] {
            r.write_word(off, width, u64::MAX);
            assert_eq!(
                r.read_word(off, width),
                0,
                "read past the backing at {off}+{width}"
            );
            r.atomic_store(off, width.max(4), u64::MAX);
            assert_eq!(r.atomic_load(off, width.max(4)), 0);
            assert_eq!(r.atomic_rmw(off, width.max(4), RmwOp::Add, 1), 0);
            assert_eq!(r.atomic_cmpxchg(off, width.max(4), 0, 1), 0);
        }
        assert_eq!(
            r.read_word(8, 8),
            0x1122_3344_5566_7788,
            "a straddling write is dropped whole, not truncated into the in-range prefix"
        );
        drop(r);
        assert_eq!(
            &buf[16..],
            &canary[..],
            "the bytes behind the backing are untouched"
        );
    }

    #[test]
    fn dirty_page_tracking_records_every_write_op_and_respects_clear_and_grow_overflow() {
        let page = 4096u64;
        for r in [
            Region::new(32 * page, page),
            Region::sparse(32 * page).unwrap(),
            Region::paged(32 * page, page),
            Region::owned_zeroed(32 * page, page).unwrap(),
        ] {
            assert!(!r.is_dirty_tracking_enabled());
            assert_eq!(r.take_dirty_pages(32 * page), None);
            assert!(r.enable_dirty_tracking());
            assert!(r.is_dirty_tracking_enabled());
            assert_eq!(r.take_dirty_pages(32 * page), Some(vec![]));

            // Reads must never dirty any page.
            let _ = r.byte(0);
            let _ = r.read_word(4096, 8);
            let _ = r.atomic_load(8192, 8);
            assert_eq!(r.take_dirty_pages(32 * page), Some(vec![]));

            // Every write primitive marks exact 4 KiB pages (including cross-page straddles).
            r.set_byte(10, 1); // page 0
            r.write_word(2 * page - 2, 4, 0x1122_3344); // straddles pages 1 and 2
            r.write_from(4 * page + 4090, &[9u8; 16]); // straddles pages 4 and 5
            r.fill(7 * page + 100, 2 * page, 0x55); // pages 7, 8, 9
            r.copy_within(12 * page + 4000, 7 * page, 200); // pages 12 and 13
            r.zero(15 * page + 10, page); // pages 15 and 16
            r.atomic_store(20 * page, 8, 42); // page 20
            let _ = r.atomic_rmw(22 * page + 8, 4, RmwOp::Add, 1); // page 22
            let _ = r.atomic_cmpxchg(24 * page, 8, 0, 7); // page 24

            assert_eq!(
                r.take_dirty_pages(32 * page),
                Some(vec![0, 1, 2, 4, 5, 7, 8, 9, 12, 13, 15, 16, 20, 22, 24])
            );
            // Taking clears the bitmap cleanly.
            assert_eq!(r.take_dirty_pages(32 * page), Some(vec![]));

            // `mark_all_dirty` forces a `None` fallback once, then resumes tracking cleanly.
            r.mark_all_dirty();
            assert_eq!(r.take_dirty_pages(32 * page), None);
            r.set_byte(3 * page, 7);
            assert_eq!(r.take_dirty_pages(32 * page), Some(vec![3]));

            // `clear_dirty_pages` resets any pending bits.
            r.set_byte(6 * page, 8);
            r.clear_dirty_pages();
            assert_eq!(r.take_dirty_pages(32 * page), Some(vec![]));
        }

        // Growable region growing past its initial bitmap capacity overflows cleanly to `None`.
        let g = Region::growable(4 * page, page).unwrap();
        assert!(g.enable_dirty_tracking());
        assert!(g.grow_to(128 * page));
        g.set_byte(100 * page, 0xAB);
        assert_eq!(g.take_dirty_pages(128 * page), None);
    }

    #[test]
    fn sparse_frame_pool_recycling_and_alignment() {
        for page in [4096u64, 16384u64, 65536u64] {
            let r = Region::sparse_paged(1u64 << 30, page).expect("1 GiB sparse_paged");
            assert!(r.is_frame_pooled());
            assert_eq!(r.live_frame_bytes(), Some(0));
            assert_eq!(r.pool_slab_bytes(), Some(0));

            // Commit one page at 512 MiB: allocates 1 slab (64 KiB) and 1 live frame (`page` bytes).
            let hi = 512u64 << 20;
            let p0 = r.ensure_page_ptr(hi).expect("commit hi");
            assert_eq!((p0 as usize) & ((page as usize) - 1), 0, "page-aligned ptr");
            assert_eq!(r.live_frame_bytes(), Some(page));
            assert_eq!(r.pool_slab_bytes(), Some(65536));
            r.write_word(hi + 8, 8, 0xDEAD_BEEF_CAFE_BABE);
            assert_eq!(r.read_word(hi + 8, 8), 0xDEAD_BEEF_CAFE_BABE);

            // Free and re-commit 200 distinct high VAs: slab count MUST NOT grow past 1 slab (64 KiB)
            // and recycled frames MUST read zeroed!
            r.free_page(hi);
            assert_eq!(r.live_frame_bytes(), Some(0));
            assert_eq!(r.read_word(hi + 8, 8), 0);
            for i in 0..200u64 {
                let va = (64u64 << 20) + i * page;
                let p = r.ensure_page_ptr(va).expect("recycle frame");
                assert_eq!((p as usize) & ((page as usize) - 1), 0);
                assert_eq!(r.read_word(va + 8, 8), 0, "recycled frame must be zeroed");
                r.write_word(va + 8, 8, 0x1111_2222_3333_4444 ^ i);
                assert_eq!(r.live_frame_bytes(), Some(page));
                r.free_page(va);
                assert_eq!(r.live_frame_bytes(), Some(0));
            }
            assert_eq!(
                r.pool_slab_bytes(),
                Some(65536),
                "200 map/unmap cycles recycled frames inside a single 64 KiB slab (page={page})"
            );
        }
    }

    #[test]
    fn sparse_frame_pool_fallible_oom_returns_none_without_abort() {
        let page = 16384u64; // 4 frames per 64 KiB slab
        let r = Region::sparse_paged_capped(1u64 << 28, page, 65536).expect("capped sparse_paged");
        assert!(r.is_frame_pooled());
        assert!(r.is_slab_capped());

        // First 4 distinct pages fit inside the single 64 KiB slab cap.
        for i in 0..4u64 {
            let va = (16u64 << 20) + i * page;
            assert!(r.ensure_page_ptr(va).is_some(), "frame {i} fits in slab");
            r.write_word(va, 8, 0xCAFE_0000 + i);
            assert_eq!(r.read_word(va, 8), 0xCAFE_0000 + i);
        }
        assert_eq!(r.live_frame_bytes(), Some(4 * page));
        assert_eq!(r.pool_slab_bytes(), Some(65536));

        // 5th distinct page would require a second 64 KiB slab -> returns None cleanly (no abort).
        let va5 = (16u64 << 20) + 4 * page;
        assert!(
            r.ensure_page_ptr(va5).is_none(),
            "exceeding slab_cap must return None, not abort"
        );
        assert!(!r.has_committed_page(va5));
        assert_eq!(r.live_frame_bytes(), Some(4 * page));
        assert_eq!(r.pool_slab_bytes(), Some(65536));

        // Direct writes past OOM fail safely without aborting or corrupting committed frames.
        r.write_word(va5, 8, 0xDEAD);
        assert_eq!(r.read_word(va5, 8), 0);

        // Freeing one frame recycles it into the free list so `va5` can now succeed within cap!
        r.free_page(16u64 << 20);
        assert_eq!(r.live_frame_bytes(), Some(3 * page));
        assert!(
            r.ensure_page_ptr(va5).is_some(),
            "freed frame must satisfy next commit within slab_cap"
        );
        assert_eq!(r.read_word(va5, 8), 0, "recycled frame must be zeroed");
        assert_eq!(r.pool_slab_bytes(), Some(65536));
    }

    #[test]
    fn sparse_frame_pool_parallel_recycle_and_read_no_race() {
        let page = 4096u64;
        let r = Region::sparse_paged(1u64 << 24, page).expect("sparse_paged");
        let va = 64 * page;
        let iters: u64 = if cfg!(miri) { 20 } else { 2_000 };
        let done = core::sync::atomic::AtomicBool::new(false);

        std::thread::scope(|sc| {
            let r_ref = &r;
            let done_ref = &done;
            sc.spawn(move || {
                while !done_ref.load(Ordering::Acquire) {
                    // Concurrent 64-bit atomic loads racing against `free_page` atomic zeroing.
                    let v = r_ref.atomic_load(va, 8);
                    assert!(v == 0 || v == 0x5A5A_5A5A_5A5A_5A5A);
                }
            });
            for _ in 0..iters {
                let p = r.ensure_page_ptr(va).expect("commit");
                assert!(!p.is_null());
                r.atomic_store(va, 8, 0x5A5A_5A5A_5A5A_5A5A);
                r.free_page(va);
            }
            done.store(true, Ordering::Release);
        });
    }
}
