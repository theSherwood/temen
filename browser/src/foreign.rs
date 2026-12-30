//! `Region::Foreign` multi-memory host seam (`#1284`, `DETACHED_JIT.md §3.3`, `#3361`).
//!
//! Holds [`WindowHeader`] (layout descriptor for foreign window memories) and the
//! `cfg(all(target_arch = "wasm32", target_feature = "atomics"))` `temen_foreign_*` exports.

use temen_mem::wasm_foreign::{WASM32_MAX, WASM_PAGE};

use crate::COOP_SPILL_BYTES;

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub mod foreign_mem {
    /// Set where the foreign memories' slots start in this instance's table (`slot0`).
    #[no_mangle]
    pub extern "C" fn temen_foreign_slots(slot0: u32) -> u32 {
        temen_mem::wasm_foreign::register_slots(slot0)
    }

    /// A fresh (or recycled) foreign memory id, for `registerForeign` in `web/foreign-mem.js`.
    #[no_mangle]
    pub extern "C" fn temen_foreign_next_id() -> u32 {
        temen_mem::wasm_foreign::next_id()
    }

    /// Return a retired foreign memory id to the cross-agent free list (`#2651` Part 2).
    #[no_mangle]
    pub extern "C" fn temen_foreign_recycle_id(id: u32) {
        temen_mem::wasm_foreign::recycle_id(id);
    }

    /// Mint a window memory in this agent (#1286, #1414 5d) through the audited
    /// `temen_mem::wasm_foreign` seam (F3 / #3191).
    pub fn mint(
        header: &super::WindowHeader,
        initial: u64,
        maximum: u64,
    ) -> Option<temen_mem::Region> {
        let desc = header.desc();
        temen_mem::wasm_foreign::mint_window(&desc, u64::from(header.base), initial, maximum)
    }

    /// The `read` slot where the agent has no multi-memory: a span out of foreign memory `id`,
    /// through its 8-byte and 1-byte loads.
    ///
    /// # Safety
    /// `dst` is valid for `len` bytes of writes (`ForeignOps::read`).
    #[no_mangle]
    pub unsafe extern "C" fn temen_foreign_read_words(id: u32, off: u64, dst: *mut u8, len: usize) {
        // SAFETY: the caller's contract (`ForeignOps::read`).
        let out = unsafe { core::slice::from_raw_parts_mut(dst, len) };
        temen_mem::wasm_foreign::read_words(id, off, out);
    }

    /// The `write` slot where the agent has no multi-memory: a span into foreign memory `id`,
    /// through its 8-byte and 1-byte stores.
    ///
    /// # Safety
    /// `src` is valid for `len` bytes of reads (`ForeignOps::write`).
    #[no_mangle]
    pub unsafe extern "C" fn temen_foreign_write_words(
        id: u32,
        off: u64,
        src: *const u8,
        len: usize,
    ) {
        // SAFETY: the caller's contract (`ForeignOps::write`).
        let data = unsafe { core::slice::from_raw_parts(src, len) };
        temen_mem::wasm_foreign::write_words(id, off, data);
    }
}

/// The header of a window's own memory (#1285, #1414 5d), a root's or a detached child's: what lies
/// below the window, out of the guest's reach (spans are bounded by `"mapped"` before `win` is
/// added), sized when the memory is made and fixed after, so the window never moves on
/// `memory.grow`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowHeader {
    pub base: u32,
    pub contexts: u32,
    pub context0: u32,
    pub stride: u32,
    pub table_off: u32,
    pub table_bytes: u32,
    pub spill_off: u32,
    pub spill_bytes: u32,
}

/// Emitted-tier execution contexts reserved in a detached child's foreign window header (`#2443`).
pub const DETACHED_CONTEXTS: u32 = 8;

/// The bytes at a window memory's start that hold its [`WindowHeader`]'s descriptor.
pub const HEADER_DESC_BYTES: u64 = 64;
/// The bytes of a context's env cell and its call scratch, the table after them.
const CONTEXT_ENV_BYTES: u64 = 4096;
const _: () = assert!(temen_wasm_jit::ENV_CELL_BYTES as u64 <= CONTEXT_ENV_BYTES);

impl WindowHeader {
    /// The header of a window that grows to at most `maximum` bytes, with one context and a spill
    /// stack in it when `spill`.
    pub fn new(maximum: u64, spill: bool) -> WindowHeader {
        Self::with_contexts(maximum, 1, spill)
    }

    /// The header of a window that grows to at most `maximum` bytes, with `contexts` (`>= 1`)
    /// independent emitted-tier contexts (`#2443`).
    pub fn with_contexts(maximum: u64, contexts: u32, spill: bool) -> WindowHeader {
        let page = temen_mem::host_page_size();
        // #3446: 1-level SoftMMU PTE table is 4 bytes (`u32`) per page, shared by all contexts
        // of the domain (`#2592`), laid out once after the per-context env+spill slots so
        // `table_off = contexts * stride` and `tableAt = context0 + table_off` never overlaps
        // any context's env cell or spill stack.
        let table = maximum
            .min(WASM32_MAX)
            .div_ceil(page)
            .saturating_mul(4)
            .next_multiple_of(8);
        let spill = if spill { COOP_SPILL_BYTES as u64 } else { 0 };
        let contexts = u64::from(contexts.max(1));
        let context0 = HEADER_DESC_BYTES;
        let stride = CONTEXT_ENV_BYTES + spill;
        let table_off = contexts * stride;
        let base = (context0 + table_off + table).next_multiple_of(WASM_PAGE);
        let w = |v: u64| v as u32;
        WindowHeader {
            base: w(base),
            contexts: w(contexts),
            context0: w(context0),
            stride: w(stride),
            table_off: w(table_off),
            table_bytes: w(table),
            spill_off: w(CONTEXT_ENV_BYTES),
            spill_bytes: w(spill),
        }
    }

    /// The descriptor the memory starts with: the fields as little-endian `u32`s, in order.
    pub fn desc(&self) -> [u8; HEADER_DESC_BYTES as usize] {
        let mut d = [0; HEADER_DESC_BYTES as usize];
        let fields = [
            self.base,
            self.contexts,
            self.context0,
            self.stride,
            self.table_off,
            self.table_bytes,
            self.spill_off,
            self.spill_bytes,
        ];
        for (at, v) in d.chunks_exact_mut(4).zip(fields) {
            at.copy_from_slice(&v.to_le_bytes());
        }
        d
    }
}

/// A `Region::Foreign` over the page-registered memory `id` with `len` addressable bytes.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub fn foreign_region(id: u32, len: u64) -> temen_mem::Region {
    temen_mem::wasm_foreign::foreign_region(id, len)
}

/// **Self-test** of the Foreign seam over a real second `WebAssembly.Memory`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_foreign_selftest(id: u32, size: u32, ops: u32) -> u32 {
    let page = 4096u64;
    let a = foreign_region(id, size as u64);
    let b = temen_mem::Region::paged(size as u64, page);
    match temen_mem::differential(
        &a,
        &b,
        size as u64,
        page,
        ops as usize,
        0x1284_c0ff_ee00_0001,
    ) {
        Ok(()) => 0,
        Err(msg) => {
            crate::stash_out(msg.into_bytes());
            1
        }
    }
}

/// Write one 32-bit word into foreign memory `id` at `off`.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_foreign_poke(id: u32, off: u32, val: u32) {
    foreign_region(id, off as u64 + 4).write_word(off as u64, 4, val as u64);
}

/// **Per-access cost probe** for the decline-path gate (#1284).
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
#[no_mangle]
pub extern "C" fn temen_foreign_bench(id: u32, size: u32, kind: u32, iters: u32) -> u64 {
    let size = size as u64;
    let region = if kind & 1 == 0 {
        temen_mem::Region::owned_zeroed(size, 4096).expect("bench region allocation")
    } else {
        foreign_region(id, size)
    };
    region.zero(0, size);
    let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(kind >> 1);
    let mut sum = 0u64;
    for _ in 0..iters {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let off = (s % (size / 8)) * 8;
        if kind < 2 {
            region.write_word(off, 8, s);
            sum = sum.wrapping_add(region.read_word((off + 64) % size, 8));
        } else if kind < 4 {
            region.set_byte(off, s as u8);
            sum = sum.wrapping_add(u64::from(region.byte((off + 64) % size)));
        } else if kind < 6 {
            sum = sum.wrapping_add(region.atomic_rmw(off, 8, temen_mem::RmwOp::Add, s));
        } else {
            let at = off % (size - 128);
            let mut span = [s as u8; 64];
            region.write_from(at, &span);
            region.read_into(at + 64, &mut span);
            sum = sum.wrapping_add(u64::from(span[7]));
        }
    }
    sum
}
