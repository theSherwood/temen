//! Audited wasm32 foreign-window minting & function-table dispatch seam (F3 / #3191, #1284,
//! `DETACHED_JIT.md` §3.3).
//!
//! Encapsulates the wasm32 `target_feature = "atomics"` window-minting `unsafe` seam inside
//! `temen-mem` so `browser/` contains zero function-pointer `transmute`s and zero raw
//! `foreign_mint`/`foreign_release` FFI calls.
//!
//! On wasm32 with threads (`atomics`), each detached child or pump root owns a separate
//! `WebAssembly.Memory` that the engine module cannot directly address. `web/foreign-mem.js`
//! populates `FOREIGN_SLOTS` consecutive entries starting at `slot0 + id * FOREIGN_SLOTS` in the
//! engine instance's indirect function table with a small accessor instance over that memory, then
//! registers `slot0` via [`register_slots`]. Every `Region::Foreign` access dispatches straight
//! into those slots; only minting ([`mint_window`]) and releasing on `Drop` cross into JS.

/// Number of function-table slots occupied by one foreign memory's accessor instance (one per
/// [`crate::ForeignOps`] field, in field order — see `browser/web/foreign-mem.js`).
pub const FOREIGN_SLOTS: u32 = 8;

/// Sentinel stored in `SLOT0` before the host agent registers the engine's table base: every
/// derived slot lies past the end of any valid table, so an access before adoption traps cleanly
/// rather than invoking an unrelated function.
pub const UNSET_SLOT0: u32 = 1 << 31;

/// Wasm linear-memory page size (64 KiB).
pub const WASM_PAGE: u64 = 65536;

/// Maximum addressable byte span of a wasm32 linear memory (4 GiB).
pub const WASM32_MAX: u64 = 1 << 32;

/// Compute the indirect-function-table slot index for foreign memory `id`'s `k`-th accessor entry
/// (`k < FOREIGN_SLOTS`) given table base `slot0`. Saturates to `u32::MAX` (never wraps to `0`,
/// the null function pointer).
#[inline]
pub fn slot_index(slot0: u32, id: u32, k: u32) -> usize {
    let at = u64::from(slot0) + u64::from(id) * u64::from(FOREIGN_SLOTS);
    u32::try_from(at + u64::from(k)).unwrap_or(u32::MAX) as usize
}

/// Compute `(initial_pages, maximum_pages)` for a wasm32 window memory whose guest window starts at
/// byte offset `base` (`WindowHeader.base`), starts at `initial` bytes, and may grow to `maximum`
/// bytes (clamped to [`WASM32_MAX`]). Returns `None` if `base + initial` overflows `u64` or the
/// resulting page counts do not fit in `u32`.
pub fn window_page_counts(base: u64, initial: u64, maximum: u64) -> Option<(u32, u32)> {
    let pages = |bytes: u64| u32::try_from(bytes.div_ceil(WASM_PAGE)).ok();
    let initial_pages = pages(base.checked_add(initial)?)?;
    let maximum_pages = pages(base.saturating_add(maximum).min(WASM32_MAX))?;
    Some((initial_pages, maximum_pages))
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
mod imp {
    use core::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use std::sync::Mutex;

    use super::{slot_index, window_page_counts, UNSET_SLOT0};
    use crate::{ForeignOps, Region};

    #[link(wasm_import_module = "temen_host")]
    extern "C" {
        fn foreign_mint(desc: *const u8, initial_pages: u32, maximum_pages: u32) -> i32;
        fn foreign_release(id: u32, dirty_len: u64);
    }

    /// Table base where foreign memory 0's slots start in this engine instance's indirect table.
    static SLOT0: AtomicU32 = AtomicU32::new(UNSET_SLOT0);

    /// Shared monotonic foreign-memory ID counter across all agents sharing this engine memory.
    static NEXT_ID: AtomicU32 = AtomicU32::new(0);

    /// Cross-agent free list of retired foreign-memory IDs whose `Region::Foreign` has dropped and
    /// whose backing memory was not kept as a spare (`#2651` Part 2). Bounded so steady-state
    /// churn of `> SPARE_BYTES` windows reuses table slots without unbounded growth.
    const MAX_FREE_IDS: usize = 4096;
    static FREE_IDS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

    /// Register `slot0`, the indirect-table base where foreign memory 0's accessor slots start.
    /// Returns `1` if accepted (or already equal to `slot0`), `0` if `slot0 == 0` or a different
    /// base was previously registered.
    pub fn register_slots(slot0: u32) -> u32 {
        if slot0 == 0 {
            return 0;
        }
        match SLOT0.compare_exchange(UNSET_SLOT0, slot0, Relaxed, Relaxed) {
            Ok(_) => 1,
            Err(held) => u32::from(held == slot0),
        }
    }

    /// Allocate a foreign memory id, reusing a retired slot from `FREE_IDS` when available before
    /// advancing `NEXT_ID` (`#2651` Part 2).
    pub fn next_id() -> u32 {
        if let Some(id) = FREE_IDS.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return id;
        }
        NEXT_ID.fetch_add(1, Relaxed)
    }

    /// Return a fully retired foreign memory `id` to the cross-agent free list (`#2651` Part 2).
    /// Must be called only after the last `Region::Foreign` owning `id` has dropped and its local
    /// function-table slots have been cleared.
    pub fn recycle_id(id: u32) {
        let mut free = FREE_IDS.lock().unwrap_or_else(|e| e.into_inner());
        if free.len() < MAX_FREE_IDS && !free.contains(&id) {
            free.push(id);
        }
    }

    /// Build the [`ForeignOps`] table for foreign memory `id`, with a no-op `release` (for
    /// borrowed regions whose lifetime is managed by the caller).
    pub fn ops(id: u32) -> ForeignOps {
        let base = SLOT0.load(Relaxed);
        let slot = |k: u32| slot_index(base, id, k);
        // SAFETY: on wasm32, a function pointer is its index in this instance's indirect function
        // table, and every `call_indirect` validates the callee's exact signature. Before the
        // engine uses `id`, `web/foreign-mem.js` installs the 8 accessor functions with the exact
        // signatures of `ForeignOps`'s fields at `slot(0..8)`. An unpopulated or out-of-bounds
        // slot traps at the indirect call rather than executing arbitrary code.
        unsafe {
            ForeignOps {
                read: core::mem::transmute::<usize, _>(slot(0)),
                write: core::mem::transmute::<usize, _>(slot(1)),
                load: core::mem::transmute::<usize, _>(slot(2)),
                store: core::mem::transmute::<usize, _>(slot(3)),
                fill: core::mem::transmute::<usize, _>(slot(4)),
                copy_within: core::mem::transmute::<usize, _>(slot(5)),
                atomic: core::mem::transmute::<usize, _>(slot(6)),
                grow: core::mem::transmute::<usize, _>(slot(7)),
                release: keep,
            }
        }
    }

    extern "C" fn keep(_: u32, _: u64) {}

    extern "C" fn release(id: u32, dirty_len: u64) {
        // SAFETY: host import `temen_host.foreign_release` retires memory `id` in JS without
        // touching Rust linear memory.
        unsafe { foreign_release(id, dirty_len) }
    }

    /// Mint an owned `WebAssembly.Memory`-backed [`Region::Foreign`] with 64-byte header
    /// descriptor `desc` (`WindowHeader::desc`), guest window starting at `base`, `initial`
    /// addressable bytes, and growth cap `maximum`. Returns `None` if the window does not fit in
    /// wasm32 or the host agent declined allocation.
    pub fn mint_window(desc: &[u8; 64], base: u64, initial: u64, maximum: u64) -> Option<Region> {
        let (initial_pages, maximum_pages) = window_page_counts(base, initial, maximum)?;
        // SAFETY: `desc` points to a live 64-byte read-only buffer for the duration of the call.
        let id = unsafe { foreign_mint(desc.as_ptr(), initial_pages, maximum_pages) };
        let id = u32::try_from(id).ok()?;
        let ops = ForeignOps { release, ..ops(id) };
        Some(Region::foreign_with_base(id, initial, base as u32, ops))
    }

    /// Borrow an already-registered foreign memory `id` of length `len` bytes as a
    /// [`Region::Foreign`] that leaves the registration intact on drop.
    pub fn foreign_region(id: u32, len: u64) -> Region {
        Region::foreign(id, len, ops(id))
    }

    /// Fallback bulk read out of foreign memory `id` through its 8-byte and 1-byte `load` accessor
    /// (used on engines without multi-memory `memory.copy`).
    pub fn read_words(id: u32, off: u64, out: &mut [u8]) {
        let load = ops(id).load;
        let mut at = off;
        let mut words = out.chunks_exact_mut(8);
        for w in &mut words {
            w.copy_from_slice(&load(id, at, 8).to_le_bytes());
            at += 8;
        }
        for b in words.into_remainder() {
            *b = load(id, at, 1) as u8;
            at += 1;
        }
    }

    /// Fallback bulk write into foreign memory `id` through its 8-byte and 1-byte `store` accessor
    /// (used on engines without multi-memory `memory.copy`).
    pub fn write_words(id: u32, off: u64, data: &[u8]) {
        let store = ops(id).store;
        let (mut at, words) = (off, data.chunks_exact(8));
        let rest = words.remainder();
        for w in words {
            store(id, at, 8, u64::from_le_bytes(w.try_into().unwrap()));
            at += 8;
        }
        for &b in rest {
            store(id, at, 1, u64::from(b));
            at += 1;
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub use imp::{
    foreign_region, mint_window, next_id, ops, read_words, recycle_id, register_slots, write_words,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_index_layout_and_saturation() {
        assert_eq!(slot_index(100, 0, 0), 100);
        assert_eq!(slot_index(100, 0, 7), 107);
        assert_eq!(slot_index(100, 3, 2), 100 + 3 * 8 + 2);
        // Unset sentinel stays >= 2^31 and never wraps to 0 (null function pointer).
        assert_eq!(slot_index(UNSET_SLOT0, 0, 0), UNSET_SLOT0 as usize);
        assert_eq!(slot_index(UNSET_SLOT0, u32::MAX, 7), u32::MAX as usize);
    }

    #[test]
    fn window_page_counts_rounding_and_clamping() {
        assert_eq!(
            window_page_counts(WASM_PAGE, WASM_PAGE, 4 * WASM_PAGE),
            Some((2, 5))
        );
        // Non-page-aligned initial rounds up; maximum clamps to WASM32_MAX (65536 pages).
        assert_eq!(
            window_page_counts(WASM_PAGE, 1, u64::MAX),
            Some((2, (WASM32_MAX / WASM_PAGE) as u32))
        );
        // Overflow in base + initial fails closed.
        assert_eq!(window_page_counts(u64::MAX, 1, WASM_PAGE), None);
    }
}
