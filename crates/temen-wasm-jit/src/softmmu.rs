//! 64 KiB-page, 1-level flat-PTE Software MMU lowering for `temen-wasm-jit` (`#3445` / `#3446`).
//!
//! Each 64 KiB virtual page `vpn = va >> 16` maps to one `u32` Page Table Entry (PTE) stored in
//! linear memory at `global.get $pagestate + (vpn << 2)`:
//! - `pte == 0`: unmapped / `PROT_NONE` (traps `MemoryFault` on read and write)
//! - `pte = phys_base | 1`: `PROT_RO` (read admitted, write traps)
//! - `pte = phys_base | 3`: `PROT_RW` (read and write admitted)
//!
//! `phys_base` is a 64 KiB-aligned offset (`pte & 0xFFFF_0000`) into `WebAssembly.Memory` pointing
//! to a physical 64 KiB frame owned by this domain (or a granted `SharedRegion`, or a mirrored
//! `repeat=2` alias). Because every admitted single-page access checks `ea < va_limit`,
//! `pte & perm != 0`, and `(ea & 0xFFFF) <= 65536 - width`, the resulting physical address
//! `(pte & 0xFFFF_0000) | (ea & 0xFFFF)` is proven confined to `[phys_base, phys_base + 65536)`
//! with zero masking/clamping (`INVARIANTS.md` #2).
//!
//! Unaligned multi-byte accesses that straddle a 64 KiB boundary (`(ea & 0xFFFF) > 65536 - width`,
//! <0.01% of accesses) call one shared module-internal `$softmmu_load_split` / `$softmmu_store_split`
//! helper, keeping per-access code size minimal while handling non-contiguous and `repeat=2`
//! mirrored frames with exact fault-before-mutation semantics.

use super::*;

/// Default SoftMMU page size exponent (64 KiB for spike/benchmarks; production passes host
/// `page_log2`, e.g. 12 on Linux/Windows, 14 on macOS/wasm32).
pub const SOFTMMU_PAGE_LOG2: u8 = 16;
/// Default SoftMMU page size in bytes (65,536).
pub const SOFTMMU_PAGE_SIZE: u64 = 1u64 << SOFTMMU_PAGE_LOG2;
/// PTE read-permission bit (`PROT_RO` = `phys_base | SOFTMMU_PTE_READ`).
pub const SOFTMMU_PTE_READ: u32 = 1;
/// PTE write-permission bit (`PROT_RW` = `phys_base | SOFTMMU_PTE_READ | SOFTMMU_PTE_WRITE`).
pub const SOFTMMU_PTE_WRITE: u32 = 2;
/// PTE read+write permission bits.
pub const SOFTMMU_PTE_RW: u32 = SOFTMMU_PTE_READ | SOFTMMU_PTE_WRITE;
/// PTE dirty bit (`#3547`, bit 2 = `4`), set lazily on the first write to a clean page.
pub const SOFTMMU_PTE_DIRTY: u32 = 4;
/// Default 64 KiB PTE physical-frame base mask.
pub const SOFTMMU_PTE_ADDR_MASK: u32 = 0xFFFF_0000;

/// Physical-frame base mask for a given `page_log2` (`12..=16`).
#[inline]
pub const fn softmmu_pte_addr_mask(page_log2: u8) -> u32 {
    !((1u32 << page_log2) - 1)
}

/// Default SoftMMU page size exponent matching `temen_mem::host_page_size()` for this target:
/// `14` (16 KiB) on Apple Silicon macOS, `12` (4 KiB) elsewhere (Linux, Windows, wasm32/wasm64).
#[inline]
pub const fn default_softmmu_page_log2() -> u8 {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        14
    } else {
        12
    }
}

/// Build a little-endian `u32` identity SoftMMU PTE table mapping virtual `[0, mapped)` to linear
/// memory `[win_base, win_base + mapped)` with `[0, null_guard)` as `PROT_NONE` and `ro_ranges`
/// as `PROT_RO` (everything else `PROT_RW`). Useful for `wasmi` test harnesses and standalone
/// runners.
pub fn build_identity_pte_table(
    win_base: u32,
    mapped: u64,
    page_log2: u8,
    null_guard: u64,
    ro_ranges: &[(u64, u64)],
) -> Vec<u8> {
    let page = 1u64 << page_log2;
    let mask = (page as u32) - 1;
    let npages = mapped.div_ceil(page) as usize;
    let mut out = Vec::with_capacity(npages * 4);
    for pg in 0..npages {
        let va = (pg as u64) * page;
        let pte = if va < null_guard {
            0u32
        } else {
            let is_ro = ro_ranges.iter().any(|&(start, len)| {
                len > 0 && va < start.saturating_add(len) && va + page > start
            });
            let flags = if is_ro {
                SOFTMMU_PTE_READ
            } else {
                SOFTMMU_PTE_RW
            };
            match win_base.checked_add(va as u32) {
                Some(phys) if (phys & mask) == 0 => phys | flags,
                _ => 0,
            }
        };
        out.extend_from_slice(&pte.to_le_bytes());
    }
    out
}

/// Lazy per-module pool of module-internal SoftMMU helper functions (`#3446`, `#3534`).
///
/// Helpers are allocated and emitted strictly on first use at the tail of the module's function
/// list (`base_widx + bodies.len()`), sharing a single `$softmmu_fault(env, ea)` helper for all
/// `MemoryFault` traps. Provably aligned scalar accesses use branch-free aligned helpers and never
/// pull in `$load_split` / `$store_split`.
pub(crate) struct SoftMmuPool {
    base_widx: u32,
    pub page_log2: u8,
    pub assume_aligned: bool,
    pub shared: bool,
    ti_fault: u32,
    ti_load_split: u32,
    ti_store_split: u32,
    ti_memfill: u32,
    ti_memcopy: u32,
    ti_ld32: u32,
    ti_ld64: u32,
    ti_st32: u32,
    ti_st64: u32,
    fault_slot: Option<u32>,
    load_split_slot: Option<u32>,
    store_split_slot: Option<u32>,
    memfill_slot: Option<u32>,
    memcopy_slot: Option<u32>,
    // Indexed by width_idx (0=1B, 1=2B, 2=4B, 3=8B) * 2 + aligned (0=unaligned, 1=aligned).
    scalar_ld: [Option<u32>; 8],
    scalar_st: [Option<u32>; 8],
    type_idx: Vec<u32>,
    bodies: Vec<Vec<u8>>,
}

impl SoftMmuPool {
    pub(crate) fn new(
        types: &mut Vec<(Vec<u8>, Vec<u8>)>,
        base_widx: u32,
        page_log2: u8,
        assume_aligned: bool,
        shared: bool,
    ) -> Self {
        debug_assert!((12..=16).contains(&page_log2));
        let ti_fault = intern_type(types, (vec![0x7f, 0x7e], vec![]));
        let ti_load_split = intern_type(types, (vec![0x7f, 0x7e, 0x7f], vec![0x7e]));
        let ti_store_split = intern_type(types, (vec![0x7f, 0x7e, 0x7e, 0x7f], vec![]));
        let ti_memfill = intern_type(types, (vec![0x7f, 0x7e, 0x7f, 0x7e], vec![]));
        let ti_memcopy = intern_type(types, (vec![0x7f, 0x7e, 0x7e, 0x7e], vec![]));
        let ti_ld32 = intern_type(types, (vec![0x7f, 0x7e], vec![0x7f]));
        let ti_ld64 = intern_type(types, (vec![0x7f, 0x7e], vec![0x7e]));
        let ti_st32 = intern_type(types, (vec![0x7f, 0x7e, 0x7f], vec![]));
        let ti_st64 = intern_type(types, (vec![0x7f, 0x7e, 0x7e], vec![]));
        Self {
            base_widx,
            page_log2,
            assume_aligned,
            shared,
            ti_fault,
            ti_load_split,
            ti_store_split,
            ti_memfill,
            ti_memcopy,
            ti_ld32,
            ti_ld64,
            ti_st32,
            ti_st64,
            fault_slot: None,
            load_split_slot: None,
            store_split_slot: None,
            memfill_slot: None,
            memcopy_slot: None,
            scalar_ld: [None; 8],
            scalar_st: [None; 8],
            type_idx: Vec::new(),
            bodies: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn page_size(&self) -> u64 {
        1u64 << self.page_log2
    }

    #[inline]
    pub(crate) fn page_mask(&self) -> i32 {
        ((1u32 << self.page_log2) - 1) as i32
    }

    #[inline]
    pub(crate) fn addr_mask(&self) -> i32 {
        softmmu_pte_addr_mask(self.page_log2) as i32
    }

    fn push_helper(&mut self, ti: u32, body: Vec<u8>) -> u32 {
        let widx = self.base_widx + self.bodies.len() as u32;
        self.type_idx.push(ti);
        self.bodies.push(body);
        widx
    }

    pub(crate) fn fault(&mut self) -> u32 {
        if let Some(w) = self.fault_slot {
            return w;
        }
        let w = self.push_helper(self.ti_fault, emit_softmmu_fault_body());
        self.fault_slot = Some(w);
        w
    }

    pub(crate) fn load_split(&mut self) -> u32 {
        if let Some(w) = self.load_split_slot {
            return w;
        }
        let fault = self.fault();
        let w = self.push_helper(
            self.ti_load_split,
            emit_softmmu_load_split_body(self.page_log2, fault),
        );
        self.load_split_slot = Some(w);
        w
    }

    pub(crate) fn store_split(&mut self) -> u32 {
        if let Some(w) = self.store_split_slot {
            return w;
        }
        let fault = self.fault();
        let w = self.push_helper(
            self.ti_store_split,
            emit_softmmu_store_split_body(self.page_log2, fault, self.shared),
        );
        self.store_split_slot = Some(w);
        w
    }

    pub(crate) fn memfill(&mut self) -> u32 {
        if let Some(w) = self.memfill_slot {
            return w;
        }
        let fault = self.fault();
        let w = self.push_helper(
            self.ti_memfill,
            emit_softmmu_memfill_body(self.page_log2, fault, self.shared),
        );
        self.memfill_slot = Some(w);
        w
    }

    pub(crate) fn memcopy(&mut self) -> u32 {
        if let Some(w) = self.memcopy_slot {
            return w;
        }
        let fault = self.fault();
        let w = self.push_helper(
            self.ti_memcopy,
            emit_softmmu_memcopy_body(self.page_log2, fault, self.shared),
        );
        self.memcopy_slot = Some(w);
        w
    }

    pub(crate) fn scalar_load(&mut self, width: u64, aligned: bool) -> u32 {
        let aligned = width == 1 || aligned || self.assume_aligned;
        let wi = match width {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => unreachable!("invalid scalar width"),
        };
        let slot = wi * 2 + usize::from(aligned);
        if let Some(w) = self.scalar_ld[slot] {
            return w;
        }
        let fault = self.fault();
        let load_split = if aligned { 0 } else { self.load_split() };
        let (ti, opcode) = match width {
            1 => (self.ti_ld32, 0x2d), // i32.load8_u
            2 => (self.ti_ld32, 0x2f), // i32.load16_u
            4 => (self.ti_ld32, 0x28), // i32.load
            8 => (self.ti_ld64, 0x29), // i64.load
            _ => unreachable!(),
        };
        let body = emit_softmmu_scalar_load_body(
            self.page_log2,
            width,
            opcode,
            load_split,
            fault,
            aligned,
        );
        let w = self.push_helper(ti, body);
        self.scalar_ld[slot] = Some(w);
        w
    }

    pub(crate) fn scalar_store(&mut self, width: u64, aligned: bool) -> u32 {
        let aligned = width == 1 || aligned || self.assume_aligned;
        let wi = match width {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => unreachable!("invalid scalar width"),
        };
        let slot = wi * 2 + usize::from(aligned);
        if let Some(w) = self.scalar_st[slot] {
            return w;
        }
        let fault = self.fault();
        let store_split = if aligned { 0 } else { self.store_split() };
        let (ti, opcode) = match width {
            1 => (self.ti_st32, 0x3a), // i32.store8
            2 => (self.ti_st32, 0x3b), // i32.store16
            4 => (self.ti_st32, 0x36), // i32.store
            8 => (self.ti_st64, 0x37), // i64.store
            _ => unreachable!(),
        };
        let body = emit_softmmu_scalar_store_body(
            self.page_log2,
            width,
            opcode,
            store_split,
            fault,
            aligned,
            self.shared,
        );
        let w = self.push_helper(ti, body);
        self.scalar_st[slot] = Some(w);
        w
    }

    pub(crate) fn into_parts(self) -> (Vec<u32>, Vec<Vec<u8>>) {
        (self.type_idx, self.bodies)
    }
}

fn emit_softmmu_fault_body() -> Vec<u8> {
    // Params: 0 = env(i32), 1 = ea(i64) -> ()
    let mut body = Vec::new();
    uleb(&mut body, 0); // 0 local groups
    push_u32_local_get(&mut body, 0);
    push_u32_local_get(&mut body, 1);
    body.push(0x37); // i64.store
    uleb(&mut body, 3);
    uleb(&mut body, ENV_FAULT_OFF as u64);
    emit_trap(&mut body, TRAP_MEMORY_FAULT);
    body.push(OP_END);
    body
}

#[inline]
fn emit_call_softmmu_fault(body: &mut Vec<u8>, env_local: u32, addr_local: u32, fault_widx: u32) {
    push_u32_local_get(body, env_local);
    push_u32_local_get(body, addr_local);
    body.push(OP_CALL);
    uleb(body, fault_widx as u64);
    body.push(0x00); // unreachable
}

fn intern_type(types: &mut Vec<(Vec<u8>, Vec<u8>)>, key: (Vec<u8>, Vec<u8>)) -> u32 {
    match types.iter().position(|t| *t == key) {
        Some(i) => i as u32,
        None => {
            types.push(key);
            (types.len() - 1) as u32
        }
    }
}

const OP_GLOBAL_GET: u8 = 0x23;

/// Compute the guaranteed trailing-zero bit count (`0..=64`) of a single-result instruction's
/// output, kept in exact lockstep with `ubs`/`consts` inside `emit_block_body`.
pub(crate) fn tz_of(inst: &temen_ir::Inst, tz: &[u8], consts: &[Option<i64>]) -> u8 {
    use temen_ir::{BinOp, ConvOp, Inst};
    match inst {
        Inst::ConstI64(c) => (*c as u64).trailing_zeros() as u8,
        Inst::ConstI32(c) => (*c as u32).trailing_zeros() as u8,
        Inst::IntBin { op, a, b, .. } => {
            let ta = tz.get(*a as usize).copied().unwrap_or(0);
            let tb = tz.get(*b as usize).copied().unwrap_or(0);
            match op {
                BinOp::Add | BinOp::Sub | BinOp::Or | BinOp::Xor => ta.min(tb),
                BinOp::And => ta.max(tb),
                BinOp::Mul => ta.saturating_add(tb).min(64),
                BinOp::Shl => {
                    let sh = consts
                        .get(*b as usize)
                        .and_then(|o| *o)
                        .filter(|&k| (0..64).contains(&k))
                        .map_or(0, |k| k as u8);
                    ta.saturating_add(sh).min(64)
                }
                _ => 0,
            }
        }
        Inst::Convert { op, a } => {
            let ta = tz.get(*a as usize).copied().unwrap_or(0);
            match op {
                ConvOp::ExtendI32U | ConvOp::ExtendI32S | ConvOp::WrapI64 => ta.min(32),
            }
        }
        _ => 0,
    }
}

/// True if `(addr + offset)` is provably a multiple of `width` (a power of two <= page_size), so
/// the access can never straddle a page boundary.
#[inline]
pub(crate) fn is_provably_aligned(
    tz: &[u8],
    addr: temen_ir::ValIdx,
    offset: u64,
    width: u64,
) -> bool {
    if width <= 1 {
        return true;
    }
    let need = width.trailing_zeros() as u8;
    offset.is_multiple_of(width) && tz.get(addr as usize).copied().unwrap_or(0) >= need
}

/// Emit the SoftMMU straight-line prologue up to leaving `pte` (validated for `write`), `ea32`, and
/// `off` in `cx.{pte_l, ea32_l, off_l}`.
///
/// Confinement proof (`INVARIANTS.md` #2):
/// 1. `ea = addr + offset` (recorded in `cx.ea_l` for `ENV_FAULT_OFF`).
/// 2. `last = ea + (width - 1)`. If `offset + (width - 1)` overflows `u64`, traps unconditionally;
///    if `offset + (width - 1) != 0` and `last < addr`, traps on `u64` wrap.
/// 3. If `last >= va_limit`, traps — proving `0 <= ea <= last < va_limit <= pt_len * page_size <= 2^32`,
///    so `ea32 = i32.wrap_i64(ea)` is exact and `vpn = ea32 >>> page_log2` is strictly within the
///    host-only PTE table (even if `va_limit` is not page-aligned!).
/// 4. Unconditional PTE load is emitted BEFORE any page-crossing split branch so V8 TurboFan
///    CSE/GVN/LICM hoists PTE lookups across struct fields and loop iterations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_softmmu_translate_prefix(
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    addr_local: u32,
    offset: u64,
    width: u64,
    align: bool,
    write: bool,
    helpers: &SoftMmuPool,
) {
    // 1. ea = addr + offset
    code.push(OP_LOCAL_GET);
    uleb(code, addr_local as u64);
    if offset != 0 {
        code.push(OP_I64_CONST);
        sleb64(code, offset as i64);
        code.push(0x7c); // i64.add
    }
    code.push(OP_LOCAL_TEE);
    uleb(code, cx.ea_l as u64);

    // 2. last = ea + (width - 1); check u64 wrap AND `last >= va_limit`.
    let end_off = offset.checked_add(width - 1);
    let Some(end_off) = end_off else {
        code.push(0x1a); // drop ea
        code.push(OP_I32_CONST);
        sleb32(code, 1);
        emit_trap_if(cx, code);
        return;
    };
    if width > 1 {
        code.push(OP_I64_CONST);
        sleb64(code, (width - 1) as i64);
        code.push(0x7c); // i64.add -> last on stack
    }
    if end_off != 0 {
        // Need `last` for both wrap check (`last < addr`) and bounds check (`last >= mapped_l`).
        // Re-derive `last` via stack: store in tmp or recompute? Better: tee into `ea_l`? NO —
        // `ea_l` must preserve `ea` for `ENV_FAULT_OFF`! Check `last < addr` by pushing `addr`
        // and keeping `last`? Wasm has no `dup`, so use `cx.last_l`? Even simpler: check
        // `last < addr` using `cx.ea_l + (width - 1)` only when `width > 1`, or for `width == 1`
        // `last == ea` is already in `cx.ea_l`!
        if width == 1 {
            // Stack has `ea` (== `last`).
            code.push(OP_LOCAL_GET);
            uleb(code, addr_local as u64);
            code.push(0x54); // i64.lt_u (ea < addr)
            emit_trap_if(cx, code);
            code.push(OP_LOCAL_GET);
            uleb(code, cx.ea_l as u64);
        } else {
            // Stack has `last = ea + (width - 1)`. Compare `last < addr`, then recompute or save
            // `last`: save into `cx.last_l`? No extra local needed if we save `last` before
            // checking `ea` — wait: `cx.last_l` doesn't exist, we can just compare `last < addr`
            // using `cx.ea_l + (width - 1)` vs `cx.mapped_l` (or add `last_l` to FnCtx? Actually
            // `ea + (width - 1)` is 1 i64.add, OR we check:
            //   `ea >= mapped_l` (Wait: `ea` is already in `cx.ea_l`!)
            //   NO — stack ALREADY has `last`!
            //   Check `last < addr`:
            code.push(OP_LOCAL_GET);
            uleb(code, addr_local as u64);
            code.push(0x54); // i64.lt_u -> (last < addr)
            emit_trap_if(cx, code);
            // Push `last = ea + (width - 1)` for `last >= mapped_l`:
            code.push(OP_LOCAL_GET);
            uleb(code, cx.ea_l as u64);
            code.push(OP_I64_CONST);
            sleb64(code, (width - 1) as i64);
            code.push(0x7c); // i64.add
        }
    }

    // 3. Bounds check: last >= va_limit -> trap!
    code.push(OP_LOCAL_GET);
    uleb(code, cx.mapped_l as u64);
    code.push(0x5a); // i64.ge_u
    emit_trap_if(cx, code);

    // 4. Natural-alignment trap for §12 atomics.
    if align {
        emit_align_trap(cx, code, width);
    }

    // 5. ea32 = i32.wrap_i64(ea) (exact: ea <= last < va_limit <= 2^32).
    code.push(OP_LOCAL_GET);
    uleb(code, cx.ea_l as u64);
    code.push(0xa7); // i32.wrap_i64
    code.push(OP_LOCAL_TEE);
    uleb(code, cx.ea32_l as u64);

    // 6. Unconditional PTE lookup: pte = i32.load(table_l + ((ea32 >>> page_log2) << 2))
    code.push(OP_I32_CONST);
    sleb32(code, helpers.page_log2 as i32);
    code.push(0x76); // i32.shr_u
    code.push(OP_I32_CONST);
    sleb32(code, 2);
    code.push(0x74); // i32.shl
    code.push(OP_LOCAL_GET);
    uleb(code, cx.table_l as u64);
    code.push(0x6a); // i32.add
    code.push(0x28); // i32.load
    uleb(code, 2); // align=4
    uleb(code, 0); // offset=0
    code.push(OP_LOCAL_TEE);
    uleb(code, cx.pte_l as u64);

    // 7. Permission check: Read requires pte != 0 (RO=phys|1, RW=phys|3); Write requires (pte & 2) != 0.
    if write {
        code.push(OP_I32_CONST);
        sleb32(code, SOFTMMU_PTE_WRITE as i32);
        code.push(0x71); // i32.and
    }
    code.push(0x45); // i32.eqz
    emit_trap_if(cx, code);

    // 8. off = ea32 & page_mask
    code.push(OP_LOCAL_GET);
    uleb(code, cx.ea32_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, helpers.page_mask());
    code.push(0x71); // i32.and
    code.push(OP_LOCAL_SET);
    uleb(code, cx.off_l as u64);
}

/// Push the confined physical linear-memory address `(pte_l & addr_mask) | off_l` (`i32`).
#[inline]
pub(crate) fn emit_softmmu_paddr(cx: &FnCtx, code: &mut Vec<u8>, helpers: &SoftMmuPool) {
    code.push(OP_LOCAL_GET);
    uleb(code, cx.pte_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, helpers.addr_mask());
    code.push(0x71); // i32.and
    code.push(OP_LOCAL_GET);
    uleb(code, cx.off_l as u64);
    code.push(0x72); // i32.or
}

/// Lazily set [`SOFTMMU_PTE_DIRTY`] on the PTE for `cx.ea32_l` (`#3547`).
///
/// Cold-guarded by `(cx.pte_l & SOFTMMU_PTE_DIRTY) == 0` so already-dirty pages incur zero memory
/// stores. Uses `i32.atomic.rmw.or` when `helpers.shared` is true (parallel workers) and a plain
/// `i32.store` on single-threaded linear memory.
pub(crate) fn emit_softmmu_mark_dirty_inline(
    cx: &FnCtx,
    code: &mut Vec<u8>,
    helpers: &SoftMmuPool,
) {
    code.push(OP_LOCAL_GET);
    uleb(code, cx.pte_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, SOFTMMU_PTE_DIRTY as i32);
    code.push(0x71); // i32.and
    code.push(0x45); // i32.eqz
    code.push(OP_IF);
    code.push(BLOCKTYPE_VOID);
    code.push(OP_LOCAL_GET);
    uleb(code, cx.ea32_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, helpers.page_log2 as i32);
    code.push(0x76); // i32.shr_u
    code.push(OP_I32_CONST);
    sleb32(code, 2);
    code.push(0x74); // i32.shl
    code.push(OP_LOCAL_GET);
    uleb(code, cx.table_l as u64);
    code.push(0x6a); // i32.add -> pte_addr
    if helpers.shared {
        code.push(OP_I32_CONST);
        sleb32(code, SOFTMMU_PTE_DIRTY as i32);
        code.extend_from_slice(&[0xfe, 0x33, 0x02, 0x00]); // i32.atomic.rmw.or align=4 offset=0
        code.push(0x1a); // drop
    } else {
        code.push(OP_LOCAL_GET);
        uleb(code, cx.pte_l as u64);
        code.push(OP_I32_CONST);
        sleb32(code, SOFTMMU_PTE_DIRTY as i32);
        code.push(0x72); // i32.or
        code.extend_from_slice(&[0x36, 0x02, 0x00]); // i32.store align=4 offset=0
    }
    code.push(OP_END);
}

/// Emit `if (pte & SOFTMMU_PTE_DIRTY) == 0 { mark_dirty(pte_addr) }` inside a standalone SoftMMU
/// helper where `emit_pte_addr` pushes `pte_addr: i32` and `pte_local` holds the loaded PTE.
fn emit_helper_mark_pte_dirty(
    body: &mut Vec<u8>,
    pte_local: u32,
    shared: bool,
    mut emit_pte_addr: impl FnMut(&mut Vec<u8>),
) {
    push_u32_local_get(body, pte_local);
    push_i32_const(body, SOFTMMU_PTE_DIRTY as i32);
    body.push(0x71); // i32.and
    body.push(0x45); // i32.eqz
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    emit_pte_addr(body);
    if shared {
        push_i32_const(body, SOFTMMU_PTE_DIRTY as i32);
        body.extend_from_slice(&[0xfe, 0x33, 0x02, 0x00]); // i32.atomic.rmw.or align=4 offset=0
        body.push(0x1a); // drop
    } else {
        push_u32_local_get(body, pte_local);
        push_i32_const(body, SOFTMMU_PTE_DIRTY as i32);
        body.push(0x72); // i32.or
        body.extend_from_slice(&[0x36, 0x02, 0x00]); // i32.store align=4 offset=0
    }
    body.push(OP_END);
}

/// Emit a dirty-bit marking loop over `[addr_local, addr_local + len_local)` in `memfill`/`memcopy`
/// after all fault checks have succeeded (preserving fault-before-mutation semantics, `#2677`).
#[allow(clippy::too_many_arguments)]
fn emit_helper_mark_span_dirty(
    body: &mut Vec<u8>,
    pt_local: u32,
    addr_local: u32,
    len_local: u32,
    pg_local: u32,
    last_pg_local: u32,
    page_log2: u8,
    shared: bool,
) {
    // pg = (addr as i32) >>> page_log2
    push_u32_local_get(body, addr_local);
    body.push(0xa7);
    push_i32_const(body, page_log2 as i32);
    body.push(0x76);
    push_u32_local_set(body, pg_local);
    // last_pg = ((addr + len - 1) as i32) >>> page_log2
    push_u32_local_get(body, addr_local);
    push_u32_local_get(body, len_local);
    body.push(0x7c);
    body.push(OP_I64_CONST);
    sleb64(body, 1);
    body.push(0x7d);
    body.push(0xa7);
    push_i32_const(body, page_log2 as i32);
    body.push(0x76);
    push_u32_local_set(body, last_pg_local);

    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID);
    body.push(OP_LOOP);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(body, pg_local);
    push_u32_local_get(body, last_pg_local);
    body.push(0x4b); // pg > last_pg
    body.push(OP_BR_IF);
    uleb(body, 1);

    // Load PTE; if (pte & SOFTMMU_PTE_DIRTY) == 0, set SOFTMMU_PTE_DIRTY.
    push_u32_local_get(body, pt_local);
    push_u32_local_get(body, pg_local);
    push_i32_const(body, 2);
    body.push(0x74);
    body.push(0x6a);
    body.extend_from_slice(&[0x28, 0x02, 0x00]); // i32.load
    push_i32_const(body, SOFTMMU_PTE_DIRTY as i32);
    body.push(0x71);
    body.push(0x45); // (pte & DIRTY) == 0
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(body, pt_local);
    push_u32_local_get(body, pg_local);
    push_i32_const(body, 2);
    body.push(0x74);
    body.push(0x6a);
    if shared {
        push_i32_const(body, SOFTMMU_PTE_DIRTY as i32);
        body.extend_from_slice(&[0xfe, 0x33, 0x02, 0x00]); // i32.atomic.rmw.or
        body.push(0x1a);
    } else {
        push_u32_local_get(body, pt_local);
        push_u32_local_get(body, pg_local);
        push_i32_const(body, 2);
        body.push(0x74);
        body.push(0x6a);
        body.extend_from_slice(&[0x28, 0x02, 0x00]);
        push_i32_const(body, SOFTMMU_PTE_DIRTY as i32);
        body.push(0x72);
        body.extend_from_slice(&[0x36, 0x02, 0x00]); // i32.store
    }
    body.push(OP_END);

    push_u32_local_get(body, pg_local);
    push_i32_const(body, 1);
    body.push(0x6a);
    push_u32_local_set(body, pg_local);
    body.push(OP_BR);
    uleb(body, 0);
    body.push(OP_END);
    body.push(OP_END);
}

/// Compute `ea = addr + offset` when `offset != 0`, trapping via the caller's fault block with
/// `ENV_FAULT_OFF = ea` on `u64` wrap, and push `(env, ea)` onto the wasm stack.
#[inline]
fn emit_scalar_env_ea(cx: &FnCtx, code: &mut Vec<u8>, addr_local: u32, offset: u64) {
    if offset == 0 {
        code.push(OP_LOCAL_GET);
        uleb(code, 1); // env
        code.push(OP_LOCAL_GET);
        uleb(code, addr_local as u64);
    } else {
        code.push(OP_LOCAL_GET);
        uleb(code, addr_local as u64);
        code.push(OP_I64_CONST);
        sleb64(code, offset as i64);
        code.push(0x7c); // i64.add
        code.push(OP_LOCAL_TEE);
        uleb(code, cx.ea_l as u64);
        code.push(OP_LOCAL_GET);
        uleb(code, addr_local as u64);
        code.push(0x54); // i64.lt_u
        emit_trap_if(cx, code);
        code.push(OP_LOCAL_GET);
        uleb(code, 1); // env
        code.push(OP_LOCAL_GET);
        uleb(code, cx.ea_l as u64);
    }
}

/// Emit a complete SoftMMU scalar `Inst::Load`, pushing the loaded value onto the wasm stack.
///
/// `#3534`: delegates translation, bounds/PTE/permission checks, and cross-page splitting to the
/// compact module-internal `$softmmu_ld_{8,16,32,64}` helpers (~7–18 B per access instead of
/// ~110–140 B inline), keeping emitted wasm ~5–8× smaller while preserving exact `#3446`
/// confinement and `ENV_FAULT_OFF` semantics.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_softmmu_load(
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    op: temen_ir::LoadOp,
    addr_local: u32,
    offset: u64,
    provably_aligned: bool,
    helpers: &mut SoftMmuPool,
) -> Result<(), Error> {
    emit_scalar_env_ea(cx, code, addr_local, offset);
    let width = match op {
        temen_ir::LoadOp::I32_8U
        | temen_ir::LoadOp::I32_8S
        | temen_ir::LoadOp::I64_8U
        | temen_ir::LoadOp::I64_8S => 1,
        temen_ir::LoadOp::I32_16U
        | temen_ir::LoadOp::I32_16S
        | temen_ir::LoadOp::I64_16U
        | temen_ir::LoadOp::I64_16S => 2,
        temen_ir::LoadOp::I32
        | temen_ir::LoadOp::I64_32U
        | temen_ir::LoadOp::I64_32S
        | temen_ir::LoadOp::F32 => 4,
        temen_ir::LoadOp::I64 | temen_ir::LoadOp::F64 => 8,
        temen_ir::LoadOp::V128 => {
            return Err(Error::Unsupported("v128 load in scalar softmmu helper"));
        }
    };
    let helper = helpers.scalar_load(width, provably_aligned);
    code.push(OP_CALL);
    uleb(code, helper as u64);
    match op {
        temen_ir::LoadOp::I32_8U
        | temen_ir::LoadOp::I32_16U
        | temen_ir::LoadOp::I32
        | temen_ir::LoadOp::I64 => {}
        temen_ir::LoadOp::I32_8S => code.push(0xc0), // i32.extend8_s
        temen_ir::LoadOp::I32_16S => code.push(0xc1), // i32.extend16_s
        temen_ir::LoadOp::I64_8U | temen_ir::LoadOp::I64_16U | temen_ir::LoadOp::I64_32U => {
            code.push(0xad); // i64.extend_i32_u
        }
        temen_ir::LoadOp::I64_8S => {
            code.push(0xc0); // i32.extend8_s
            code.push(0xac); // i64.extend_i32_s
        }
        temen_ir::LoadOp::I64_16S => {
            code.push(0xc1); // i32.extend16_s
            code.push(0xac); // i64.extend_i32_s
        }
        temen_ir::LoadOp::I64_32S => code.push(0xac), // i64.extend_i32_s
        temen_ir::LoadOp::F32 => code.push(0xbe),     // f32.reinterpret_i32
        temen_ir::LoadOp::F64 => code.push(0xbf),     // f64.reinterpret_i64
        temen_ir::LoadOp::V128 => unreachable!(),
    }
    Ok(())
}

/// Emit a complete SoftMMU scalar `Inst::Store`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_softmmu_store(
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    op: temen_ir::StoreOp,
    addr_local: u32,
    val_local: u32,
    offset: u64,
    provably_aligned: bool,
    helpers: &mut SoftMmuPool,
) -> Result<(), Error> {
    emit_scalar_env_ea(cx, code, addr_local, offset);
    code.push(OP_LOCAL_GET);
    uleb(code, val_local as u64);
    let width = match op {
        temen_ir::StoreOp::I32_8 => 1,
        temen_ir::StoreOp::I32_16 => 2,
        temen_ir::StoreOp::I32 => 4,
        temen_ir::StoreOp::I64_8 => {
            code.push(0xa7); // i32.wrap_i64
            1
        }
        temen_ir::StoreOp::I64_16 => {
            code.push(0xa7); // i32.wrap_i64
            2
        }
        temen_ir::StoreOp::I64_32 => {
            code.push(0xa7); // i32.wrap_i64
            4
        }
        temen_ir::StoreOp::I64 => 8,
        temen_ir::StoreOp::F32 => {
            code.push(0xbc); // i32.reinterpret_f32
            4
        }
        temen_ir::StoreOp::F64 => {
            code.push(0xbd); // i64.reinterpret_f64
            8
        }
        temen_ir::StoreOp::V128 => {
            return Err(Error::Unsupported("v128 store in scalar softmmu helper"));
        }
    };
    let helper = helpers.scalar_store(width, provably_aligned);
    code.push(OP_CALL);
    uleb(code, helper as u64);
    Ok(())
}

/// Emit compact scalar SoftMMU load helper `(env: i32, ea: i64) -> (i32 | i64)` (`#3534`).
fn emit_softmmu_scalar_load_body(
    page_log2: u8,
    width: u64,
    load_opcode: u8,
    load_split_widx: u32,
    fault_widx: u32,
    aligned: bool,
) -> Vec<u8> {
    let page_size = 1u64 << page_log2;
    let page_mask = (page_size - 1) as i32;
    let addr_mask = softmmu_pte_addr_mask(page_log2) as i32;
    const ENV: u32 = 0;
    const EA: u32 = 1;
    const VA_LIM: u32 = 2;
    const EA32: u32 = 3;
    const PTE: u32 = 4;
    const OFF: u32 = 5;

    let mut body = Vec::new();
    uleb(&mut body, 2); // 2 local groups
    uleb(&mut body, 1);
    body.push(0x7e); // i64: va_lim
    uleb(&mut body, 3);
    body.push(0x7f); // i32: ea32, pte, off

    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID); // label 0 = $fault

    body.push(OP_GLOBAL_GET);
    uleb(&mut body, MAPPED_GLOBAL_IDX as u64);
    push_u32_local_set(&mut body, VA_LIM);
    push_u32_local_get(&mut body, EA);
    push_u32_local_get(&mut body, VA_LIM);
    body.push(0x5a); // i64.ge_u
    body.push(OP_BR_IF);
    uleb(&mut body, 0);

    if width > 1 {
        push_u32_local_get(&mut body, VA_LIM);
        push_u32_local_get(&mut body, EA);
        body.push(0x7d); // i64.sub
        body.push(OP_I64_CONST);
        sleb64(&mut body, width as i64);
        body.push(0x54); // i64.lt_u
        body.push(OP_BR_IF);
        uleb(&mut body, 0);
    }

    push_u32_local_get(&mut body, EA);
    body.push(0xa7); // i32.wrap_i64
    push_u32_local_tee(&mut body, EA32);
    push_i32_const(&mut body, page_log2 as i32);
    body.push(0x76); // i32.shr_u
    push_i32_const(&mut body, 2);
    body.push(0x74); // i32.shl
    body.push(OP_GLOBAL_GET);
    uleb(&mut body, PAGESTATE_GLOBAL_IDX as u64);
    body.push(0x6a); // i32.add
    body.extend_from_slice(&[0x28, 0x02, 0x00]); // i32.load align=4 offset=0
    push_u32_local_tee(&mut body, PTE);
    body.push(0x45); // i32.eqz
    body.push(OP_BR_IF);
    uleb(&mut body, 0);

    push_u32_local_get(&mut body, EA32);
    push_i32_const(&mut body, page_mask);
    body.push(0x71); // i32.and
    if width > 1 && !aligned {
        push_u32_local_tee(&mut body, OFF);
        push_i32_const(&mut body, (page_size - width) as i32);
        body.push(0x4b); // i32.gt_u
        body.push(OP_IF);
        body.push(BLOCKTYPE_VOID);
        push_u32_local_get(&mut body, ENV);
        push_u32_local_get(&mut body, EA);
        push_i32_const(&mut body, width as i32);
        body.push(OP_CALL);
        uleb(&mut body, load_split_widx as u64);
        if width < 8 {
            body.push(0xa7); // i32.wrap_i64
        }
        body.push(0x0f); // return
        body.push(OP_END);
        push_u32_local_get(&mut body, OFF);
    }

    push_u32_local_get(&mut body, PTE);
    push_i32_const(&mut body, addr_mask);
    body.push(0x71); // i32.and
    body.push(0x72); // i32.or
    body.extend_from_slice(&[load_opcode, 0x00, 0x00]);
    body.push(0x0f); // return

    body.push(OP_END); // end $fault
    emit_call_softmmu_fault(&mut body, ENV, EA, fault_widx);
    body.push(OP_END);
    body
}

/// Emit compact scalar SoftMMU store helper `(env: i32, ea: i64, val: i32 | i64) -> ()` (`#3534`).
fn emit_softmmu_scalar_store_body(
    page_log2: u8,
    width: u64,
    store_opcode: u8,
    store_split_widx: u32,
    fault_widx: u32,
    aligned: bool,
    shared: bool,
) -> Vec<u8> {
    let page_size = 1u64 << page_log2;
    let page_mask = (page_size - 1) as i32;
    let addr_mask = softmmu_pte_addr_mask(page_log2) as i32;
    const ENV: u32 = 0;
    const EA: u32 = 1;
    const VAL: u32 = 2;
    const VA_LIM: u32 = 3;
    const EA32: u32 = 4;
    const PTE: u32 = 5;
    const OFF: u32 = 6;

    let mut body = Vec::new();
    uleb(&mut body, 2); // 2 local groups
    uleb(&mut body, 1);
    body.push(0x7e); // i64: va_lim
    uleb(&mut body, 3);
    body.push(0x7f); // i32: ea32, pte, off

    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID); // label 0 = $fault

    body.push(OP_GLOBAL_GET);
    uleb(&mut body, MAPPED_GLOBAL_IDX as u64);
    push_u32_local_set(&mut body, VA_LIM);
    push_u32_local_get(&mut body, EA);
    push_u32_local_get(&mut body, VA_LIM);
    body.push(0x5a); // i64.ge_u
    body.push(OP_BR_IF);
    uleb(&mut body, 0);

    if width > 1 {
        push_u32_local_get(&mut body, VA_LIM);
        push_u32_local_get(&mut body, EA);
        body.push(0x7d); // i64.sub
        body.push(OP_I64_CONST);
        sleb64(&mut body, width as i64);
        body.push(0x54); // i64.lt_u
        body.push(OP_BR_IF);
        uleb(&mut body, 0);
    }

    push_u32_local_get(&mut body, EA);
    body.push(0xa7); // i32.wrap_i64
    push_u32_local_tee(&mut body, EA32);
    push_i32_const(&mut body, page_log2 as i32);
    body.push(0x76); // i32.shr_u
    push_i32_const(&mut body, 2);
    body.push(0x74); // i32.shl
    body.push(OP_GLOBAL_GET);
    uleb(&mut body, PAGESTATE_GLOBAL_IDX as u64);
    body.push(0x6a); // i32.add
    body.extend_from_slice(&[0x28, 0x02, 0x00]); // i32.load align=4 offset=0
    push_u32_local_tee(&mut body, PTE);
    push_i32_const(&mut body, SOFTMMU_PTE_WRITE as i32);
    body.push(0x71); // i32.and
    body.push(0x45); // i32.eqz
    body.push(OP_BR_IF);
    uleb(&mut body, 0);

    push_u32_local_get(&mut body, EA32);
    push_i32_const(&mut body, page_mask);
    body.push(0x71); // i32.and
    if width > 1 && !aligned {
        push_u32_local_tee(&mut body, OFF);
        push_i32_const(&mut body, (page_size - width) as i32);
        body.push(0x4b); // i32.gt_u
        body.push(OP_IF);
        body.push(BLOCKTYPE_VOID);
        push_u32_local_get(&mut body, ENV);
        push_u32_local_get(&mut body, EA);
        push_u32_local_get(&mut body, VAL);
        if width < 8 {
            body.push(0xad); // i64.extend_i32_u
        }
        push_i32_const(&mut body, width as i32);
        body.push(OP_CALL);
        uleb(&mut body, store_split_widx as u64);
        body.push(0x0f); // return
        body.push(OP_END);
        push_u32_local_get(&mut body, OFF);
    }

    // Mark PTE dirty lazily on first write to a clean page (#3547).
    // Stack currently holds `off: i32`; stash in OFF around the cold dirty check.
    push_u32_local_set(&mut body, OFF);
    emit_helper_mark_pte_dirty(&mut body, PTE, shared, |b| {
        push_u32_local_get(b, EA32);
        push_i32_const(b, page_log2 as i32);
        b.push(0x76); // i32.shr_u
        push_i32_const(b, 2);
        b.push(0x74); // i32.shl
        b.push(OP_GLOBAL_GET);
        uleb(b, PAGESTATE_GLOBAL_IDX as u64);
        b.push(0x6a); // i32.add
    });
    push_u32_local_get(&mut body, OFF);

    push_u32_local_get(&mut body, PTE);
    push_i32_const(&mut body, addr_mask);
    body.push(0x71); // i32.and
    body.push(0x72); // i32.or
    push_u32_local_get(&mut body, VAL);
    body.extend_from_slice(&[store_opcode, 0x00, 0x00]);
    body.push(0x0f); // return

    body.push(OP_END); // end $fault
    emit_call_softmmu_fault(&mut body, ENV, EA, fault_widx);
    body.push(OP_END);
    body
}

/// Verify permission on the second page (`vpn + 1`) of a page-straddling access inside the caller's
/// fault block so `ENV_FAULT_OFF` reports `ea` (not `ea + 8`) and a straddling `V128Store` never
/// mutates page 0 when page 1 is `PROT_NONE`/`PROT_RO`.
///
/// Precondition: `emit_softmmu_translate_prefix` has already proven `ea + width - 1 < va_limit`,
/// and the caller is inside the `off > page_size - width` branch, so `vpn + 1` is strictly within
/// the PTE table.
fn emit_softmmu_check_next_page_pte(
    cx: &FnCtx,
    code: &mut Vec<u8>,
    write: bool,
    helpers: &SoftMmuPool,
) {
    code.push(OP_LOCAL_GET);
    uleb(code, cx.ea32_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, helpers.page_log2 as i32);
    code.push(0x76); // i32.shr_u -> vpn0
    code.push(OP_I32_CONST);
    sleb32(code, 1);
    code.push(0x6a); // i32.add -> vpn1
    code.push(OP_I32_CONST);
    sleb32(code, 2);
    code.push(0x74); // i32.shl -> byte offset
    code.push(OP_LOCAL_GET);
    uleb(code, cx.table_l as u64);
    code.push(0x6a); // i32.add
    code.push(0x28); // i32.load
    uleb(code, 2); // align=4
    uleb(code, 0); // offset=0
    if write {
        code.push(OP_I32_CONST);
        sleb32(code, SOFTMMU_PTE_WRITE as i32);
        code.push(0x71); // i32.and
    }
    code.push(0x45); // i32.eqz
    emit_trap_if(cx, code);
}

/// Emit a complete SoftMMU `Inst::V128Load`, pushing the loaded `v128` onto the stack.
pub(crate) fn emit_softmmu_v128_load(
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    addr_local: u32,
    offset: u64,
    provably_aligned: bool,
    helpers: &mut SoftMmuPool,
) {
    emit_softmmu_translate_prefix(cx, code, addr_local, offset, 16, false, false, helpers);
    if provably_aligned || helpers.assume_aligned {
        emit_softmmu_paddr(cx, code, helpers);
        emit_simd(code, 0); // v128.load
        code.extend_from_slice(&[0x00, 0x00]);
        return;
    }
    let load_split = helpers.load_split();
    code.push(OP_LOCAL_GET);
    uleb(code, cx.off_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, (helpers.page_size() - 16) as i32);
    code.push(0x4b); // i32.gt_u
    code.push(OP_IF);
    code.push(0x7b); // v128
    cx.depth += 1;
    // Check page 1 PTE before calling $load_split(ea + 8) so a fault reports `ea`, not `ea + 8`.
    emit_softmmu_check_next_page_pte(cx, code, false, helpers);
    // Cold split: load low 8 bytes via $load_split(env, ea, 8), splat into i64x2, replace lane 1
    // with $load_split(env, ea + 8, 8).
    code.push(OP_LOCAL_GET);
    uleb(code, 1);
    code.push(OP_LOCAL_GET);
    uleb(code, cx.ea_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, 8);
    code.push(OP_CALL);
    uleb(code, load_split as u64);
    emit_simd(code, 18); // i64x2.splat
    code.push(OP_LOCAL_GET);
    uleb(code, 1);
    code.push(OP_LOCAL_GET);
    uleb(code, cx.ea_l as u64);
    code.push(OP_I64_CONST);
    sleb64(code, 8);
    code.push(0x7c); // i64.add
    code.push(OP_I32_CONST);
    sleb32(code, 8);
    code.push(OP_CALL);
    uleb(code, load_split as u64);
    emit_simd(code, 30); // i64x2.replace_lane
    code.push(1);
    code.push(OP_ELSE);
    emit_softmmu_paddr(cx, code, helpers);
    emit_simd(code, 0); // v128.load
    code.extend_from_slice(&[0x00, 0x00]);
    code.push(OP_END);
    cx.depth -= 1;
}

/// Emit a complete SoftMMU `Inst::V128Store`.
pub(crate) fn emit_softmmu_v128_store(
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    addr_local: u32,
    val_local: u32,
    offset: u64,
    provably_aligned: bool,
    helpers: &mut SoftMmuPool,
) {
    emit_softmmu_translate_prefix(cx, code, addr_local, offset, 16, false, true, helpers);
    if provably_aligned || helpers.assume_aligned {
        emit_softmmu_mark_dirty_inline(cx, code, helpers);
        emit_softmmu_paddr(cx, code, helpers);
        code.push(OP_LOCAL_GET);
        uleb(code, val_local as u64);
        emit_simd(code, 11); // v128.store
        code.extend_from_slice(&[0x00, 0x00]);
        return;
    }
    let store_split = helpers.store_split();
    code.push(OP_LOCAL_GET);
    uleb(code, cx.off_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, (helpers.page_size() - 16) as i32);
    code.push(0x4b); // i32.gt_u
    code.push(OP_IF);
    code.push(BLOCKTYPE_VOID);
    cx.depth += 1;
    // Check page 1 writability before mutating page 0 so a fault reports `ea` with zero partial writes.
    emit_softmmu_check_next_page_pte(cx, code, true, helpers);
    code.push(OP_LOCAL_GET);
    uleb(code, 1);
    code.push(OP_LOCAL_GET);
    uleb(code, cx.ea_l as u64);
    code.push(OP_I64_CONST);
    sleb64(code, 8);
    code.push(0x7c); // i64.add
    code.push(OP_LOCAL_GET);
    uleb(code, val_local as u64);
    emit_simd(code, 29); // i64x2.extract_lane
    code.push(1);
    code.push(OP_I32_CONST);
    sleb32(code, 8);
    code.push(OP_CALL);
    uleb(code, store_split as u64);

    code.push(OP_LOCAL_GET);
    uleb(code, 1);
    code.push(OP_LOCAL_GET);
    uleb(code, cx.ea_l as u64);
    code.push(OP_LOCAL_GET);
    uleb(code, val_local as u64);
    emit_simd(code, 29); // i64x2.extract_lane
    code.push(0);
    code.push(OP_I32_CONST);
    sleb32(code, 8);
    code.push(OP_CALL);
    uleb(code, store_split as u64);
    code.push(OP_ELSE);
    emit_softmmu_mark_dirty_inline(cx, code, helpers);
    emit_softmmu_paddr(cx, code, helpers);
    code.push(OP_LOCAL_GET);
    uleb(code, val_local as u64);
    emit_simd(code, 11); // v128.store
    code.extend_from_slice(&[0x00, 0x00]);
    code.push(OP_END);
    cx.depth -= 1;
}

// =================================================================================================
// Module-internal helper bodies (emitted once per SoftMMU module)
// =================================================================================================

fn push_u32_local_get(c: &mut Vec<u8>, l: u32) {
    c.push(OP_LOCAL_GET);
    uleb(c, l as u64);
}
fn push_u32_local_set(c: &mut Vec<u8>, l: u32) {
    c.push(OP_LOCAL_SET);
    uleb(c, l as u64);
}
fn push_u32_local_tee(c: &mut Vec<u8>, l: u32) {
    c.push(OP_LOCAL_TEE);
    uleb(c, l as u64);
}
fn push_i32_const(c: &mut Vec<u8>, v: i32) {
    c.push(OP_I32_CONST);
    sleb32(c, v);
}
fn push_i64_const(c: &mut Vec<u8>, v: i64) {
    c.push(OP_I64_CONST);
    sleb64(c, v);
}

/// Emit `$softmmu_load_split(env: i32, ea: i64, width: i32) -> (i64)`.
///
/// Works for any access width `1..=8` (both page-crossing and intra-page, so `V128Load` can call
/// it for `ea` and `ea + 8`). Traps `MemoryFault` with `ENV_FAULT_OFF = ea` on OOB or `PROT_NONE`.
fn emit_softmmu_load_split_body(page_log2: u8, fault_widx: u32) -> Vec<u8> {
    let page_size = 1i32 << page_log2;
    let page_mask = page_size - 1;
    let addr_mask = softmmu_pte_addr_mask(page_log2) as i32;
    // Params: 0 = env(i32), 1 = ea(i64), 2 = width(i32)
    // Locals: 2 × i64 (3: va_limit, 4: acc), 8 × i32 (5: pt_base, 6: ea32, 7: off, 8: first_n,
    //         9: p0, 10: p1, 11: i, 12: vpn)
    const ENV: u32 = 0;
    const EA: u32 = 1;
    const WIDTH: u32 = 2;
    const VA_LIM: u32 = 3;
    const ACC: u32 = 4;
    const PT: u32 = 5;
    const EA32: u32 = 6;
    const OFF: u32 = 7;
    const FIRST_N: u32 = 8;
    const P0: u32 = 9;
    const P1: u32 = 10;
    const I: u32 = 11;
    const VPN: u32 = 12;

    let mut body = Vec::new();
    uleb(&mut body, 2); // 2 local groups
    uleb(&mut body, 2);
    body.push(0x7e); // i64
    uleb(&mut body, 8);
    body.push(0x7f); // i32

    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID); // label 0 = $fault

    // va_limit = global.get MAPPED; pt_base = global.get PAGESTATE
    body.push(OP_GLOBAL_GET);
    uleb(&mut body, MAPPED_GLOBAL_IDX as u64);
    push_u32_local_set(&mut body, VA_LIM);
    body.push(OP_GLOBAL_GET);
    uleb(&mut body, PAGESTATE_GLOBAL_IDX as u64);
    push_u32_local_set(&mut body, PT);

    // if ea >= va_limit || (va_limit - ea) < (width as u64) -> br $fault
    push_u32_local_get(&mut body, EA);
    push_u32_local_get(&mut body, VA_LIM);
    body.push(0x5a); // i64.ge_u
    body.push(OP_BR_IF);
    uleb(&mut body, 0);

    push_u32_local_get(&mut body, VA_LIM);
    push_u32_local_get(&mut body, EA);
    body.push(0x7d); // i64.sub
    push_u32_local_get(&mut body, WIDTH);
    body.push(0xad); // i64.extend_i32_u
    body.push(0x54); // i64.lt_u
    body.push(OP_BR_IF);
    uleb(&mut body, 0);

    // ea32 = i32.wrap_i64(ea); vpn = ea32 >>> page_log2; off = ea32 & page_mask; first_n = page_size - off
    push_u32_local_get(&mut body, EA);
    body.push(0xa7);
    push_u32_local_tee(&mut body, EA32);
    push_i32_const(&mut body, page_log2 as i32);
    body.push(0x76); // i32.shr_u
    push_u32_local_set(&mut body, VPN);

    push_u32_local_get(&mut body, EA32);
    push_i32_const(&mut body, page_mask);
    body.push(0x71); // i32.and
    push_u32_local_tee(&mut body, OFF);
    push_i32_const(&mut body, page_size);
    push_u32_local_get(&mut body, OFF);
    body.push(0x6b); // i32.sub
    push_u32_local_set(&mut body, FIRST_N);
    body.push(0x1a); // drop tee OFF

    // p0 = i32.load(pt + (vpn << 2)); if p0 == 0 -> $fault; p0 &= addr_mask
    push_u32_local_get(&mut body, PT);
    push_u32_local_get(&mut body, VPN);
    push_i32_const(&mut body, 2);
    body.push(0x74);
    body.push(0x6a);
    body.extend_from_slice(&[0x28, 0x02, 0x00]);
    push_u32_local_tee(&mut body, P0);
    body.push(0x45); // i32.eqz
    body.push(OP_BR_IF);
    uleb(&mut body, 0);
    push_u32_local_get(&mut body, P0);
    push_i32_const(&mut body, addr_mask);
    body.push(0x71);
    push_u32_local_set(&mut body, P0);

    // Only look up p1 if width > first_n (supports intra-page calls from V128Load too!).
    push_u32_local_get(&mut body, WIDTH);
    push_u32_local_get(&mut body, FIRST_N);
    body.push(0x4b); // i32.gt_u
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, PT);
    push_u32_local_get(&mut body, VPN);
    push_i32_const(&mut body, 1);
    body.push(0x6a);
    push_i32_const(&mut body, 2);
    body.push(0x74);
    body.push(0x6a);
    body.extend_from_slice(&[0x28, 0x02, 0x00]);
    push_u32_local_tee(&mut body, P1);
    body.push(0x45); // i32.eqz
    body.push(OP_BR_IF);
    uleb(&mut body, 1); // $fault
    push_u32_local_get(&mut body, P1);
    push_i32_const(&mut body, addr_mask);
    body.push(0x71);
    push_u32_local_set(&mut body, P1);
    body.push(OP_END);

    // acc = 0; i = 0; loop while i < width
    push_i64_const(&mut body, 0);
    push_u32_local_set(&mut body, ACC);
    push_i32_const(&mut body, 0);
    push_u32_local_set(&mut body, I);

    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID);
    body.push(OP_LOOP);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, I);
    push_u32_local_get(&mut body, WIDTH);
    body.push(0x4f); // i32.ge_u
    body.push(OP_BR_IF);
    uleb(&mut body, 1); // exit loop

    // addr = if i < first_n { p0 + off + i } else { p1 + (i - first_n) }
    push_u32_local_get(&mut body, I);
    push_u32_local_get(&mut body, FIRST_N);
    body.push(0x49); // i32.lt_u
    body.push(OP_IF);
    body.push(0x7f); // i32
    push_u32_local_get(&mut body, P0);
    push_u32_local_get(&mut body, OFF);
    body.push(0x6a);
    push_u32_local_get(&mut body, I);
    body.push(0x6a);
    body.push(OP_ELSE);
    push_u32_local_get(&mut body, P1);
    push_u32_local_get(&mut body, I);
    push_u32_local_get(&mut body, FIRST_N);
    body.push(0x6b);
    body.push(0x6a);
    body.push(OP_END);

    // byte = i32.load8_u(addr); acc |= (byte as i64) << (i * 8)
    body.extend_from_slice(&[0x2d, 0x00, 0x00]); // i32.load8_u
    body.push(0xad); // i64.extend_i32_u
    push_u32_local_get(&mut body, I);
    push_i32_const(&mut body, 3);
    body.push(0x74); // i32.shl (* 8)
    body.push(0xad); // i64.extend_i32_u
    body.push(0x86); // i64.shl
    push_u32_local_get(&mut body, ACC);
    body.push(0x84); // i64.or
    push_u32_local_set(&mut body, ACC);

    push_u32_local_get(&mut body, I);
    push_i32_const(&mut body, 1);
    body.push(0x6a);
    push_u32_local_set(&mut body, I);
    body.push(OP_BR);
    uleb(&mut body, 0);
    body.push(OP_END); // end loop
    body.push(OP_END); // end block

    push_u32_local_get(&mut body, ACC);
    body.push(0x0f); // return

    body.push(OP_END); // end $fault
    emit_call_softmmu_fault(&mut body, ENV, EA, fault_widx);
    body.push(OP_END);
    body
}

/// Emit `$softmmu_store_split(env: i32, ea: i64, val: i64, width: i32) -> ()`.
fn emit_softmmu_store_split_body(page_log2: u8, fault_widx: u32, shared: bool) -> Vec<u8> {
    let page_size = 1i32 << page_log2;
    let page_mask = page_size - 1;
    let addr_mask = softmmu_pte_addr_mask(page_log2) as i32;
    // Params: 0 = env(i32), 1 = ea(i64), 2 = val(i64), 3 = width(i32)
    // Locals: 1 × i64 (4: va_limit), 10 × i32 (5: pt_base, 6: ea32, 7: off, 8: first_n,
    //         9: p0, 10: p1, 11: i, 12: vpn, 13: pte0_raw, 14: pte1_raw)
    const ENV: u32 = 0;
    const EA: u32 = 1;
    const VAL: u32 = 2;
    const WIDTH: u32 = 3;
    const VA_LIM: u32 = 4;
    const PT: u32 = 5;
    const EA32: u32 = 6;
    const OFF: u32 = 7;
    const FIRST_N: u32 = 8;
    const P0: u32 = 9;
    const P1: u32 = 10;
    const I: u32 = 11;
    const VPN: u32 = 12;
    const PTE0_RAW: u32 = 13;
    const PTE1_RAW: u32 = 14;

    let mut body = Vec::new();
    uleb(&mut body, 2);
    uleb(&mut body, 1);
    body.push(0x7e); // i64
    uleb(&mut body, 10);
    body.push(0x7f); // i32

    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID); // $fault

    body.push(OP_GLOBAL_GET);
    uleb(&mut body, MAPPED_GLOBAL_IDX as u64);
    push_u32_local_set(&mut body, VA_LIM);
    body.push(OP_GLOBAL_GET);
    uleb(&mut body, PAGESTATE_GLOBAL_IDX as u64);
    push_u32_local_set(&mut body, PT);

    // Bounds check: ea < va_limit && (va_limit - ea) >= width
    push_u32_local_get(&mut body, EA);
    push_u32_local_get(&mut body, VA_LIM);
    body.push(0x5a);
    body.push(OP_BR_IF);
    uleb(&mut body, 0);

    push_u32_local_get(&mut body, VA_LIM);
    push_u32_local_get(&mut body, EA);
    body.push(0x7d);
    push_u32_local_get(&mut body, WIDTH);
    body.push(0xad);
    body.push(0x54);
    body.push(OP_BR_IF);
    uleb(&mut body, 0);

    push_u32_local_get(&mut body, EA);
    body.push(0xa7);
    push_u32_local_tee(&mut body, EA32);
    push_i32_const(&mut body, page_log2 as i32);
    body.push(0x76);
    push_u32_local_set(&mut body, VPN);

    push_u32_local_get(&mut body, EA32);
    push_i32_const(&mut body, page_mask);
    body.push(0x71);
    push_u32_local_set(&mut body, OFF);

    push_i32_const(&mut body, page_size);
    push_u32_local_get(&mut body, OFF);
    body.push(0x6b);
    push_u32_local_set(&mut body, FIRST_N);

    // Validate p0 write permission BEFORE any byte write.
    push_u32_local_get(&mut body, PT);
    push_u32_local_get(&mut body, VPN);
    push_i32_const(&mut body, 2);
    body.push(0x74);
    body.push(0x6a);
    body.extend_from_slice(&[0x28, 0x02, 0x00]);
    push_u32_local_tee(&mut body, PTE0_RAW);
    push_i32_const(&mut body, SOFTMMU_PTE_WRITE as i32);
    body.push(0x71);
    body.push(0x45);
    body.push(OP_BR_IF);
    uleb(&mut body, 0);
    push_u32_local_get(&mut body, PTE0_RAW);
    push_i32_const(&mut body, addr_mask);
    body.push(0x71);
    push_u32_local_set(&mut body, P0);

    // Validate p1 write permission if crossing.
    push_u32_local_get(&mut body, WIDTH);
    push_u32_local_get(&mut body, FIRST_N);
    body.push(0x4b);
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, PT);
    push_u32_local_get(&mut body, VPN);
    push_i32_const(&mut body, 1);
    body.push(0x6a);
    push_i32_const(&mut body, 2);
    body.push(0x74);
    body.push(0x6a);
    body.extend_from_slice(&[0x28, 0x02, 0x00]);
    push_u32_local_tee(&mut body, PTE1_RAW);
    push_i32_const(&mut body, SOFTMMU_PTE_WRITE as i32);
    body.push(0x71);
    body.push(0x45);
    body.push(OP_BR_IF);
    uleb(&mut body, 1); // $fault
    push_u32_local_get(&mut body, PTE1_RAW);
    push_i32_const(&mut body, addr_mask);
    body.push(0x71);
    push_u32_local_set(&mut body, P1);
    body.push(OP_END);

    // Both pages validated: mark p0 (and p1 when crossing) dirty before storing bytes (#3547).
    emit_helper_mark_pte_dirty(&mut body, PTE0_RAW, shared, |b| {
        push_u32_local_get(b, PT);
        push_u32_local_get(b, VPN);
        push_i32_const(b, 2);
        b.push(0x74);
        b.push(0x6a);
    });
    push_u32_local_get(&mut body, WIDTH);
    push_u32_local_get(&mut body, FIRST_N);
    body.push(0x4b);
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    emit_helper_mark_pte_dirty(&mut body, PTE1_RAW, shared, |b| {
        push_u32_local_get(b, PT);
        push_u32_local_get(b, VPN);
        push_i32_const(b, 1);
        b.push(0x6a);
        push_i32_const(b, 2);
        b.push(0x74);
        b.push(0x6a);
    });
    body.push(OP_END);

    // Store width little-endian bytes.
    push_i32_const(&mut body, 0);
    push_u32_local_set(&mut body, I);
    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID);
    body.push(OP_LOOP);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, I);
    push_u32_local_get(&mut body, WIDTH);
    body.push(0x4f);
    body.push(OP_BR_IF);
    uleb(&mut body, 1);

    push_u32_local_get(&mut body, I);
    push_u32_local_get(&mut body, FIRST_N);
    body.push(0x49);
    body.push(OP_IF);
    body.push(0x7f);
    push_u32_local_get(&mut body, P0);
    push_u32_local_get(&mut body, OFF);
    body.push(0x6a);
    push_u32_local_get(&mut body, I);
    body.push(0x6a);
    body.push(OP_ELSE);
    push_u32_local_get(&mut body, P1);
    push_u32_local_get(&mut body, I);
    push_u32_local_get(&mut body, FIRST_N);
    body.push(0x6b);
    body.push(0x6a);
    body.push(OP_END);

    push_u32_local_get(&mut body, VAL);
    push_u32_local_get(&mut body, I);
    push_i32_const(&mut body, 3);
    body.push(0x74);
    body.push(0xad);
    body.push(0x88); // i64.shr_u
    body.push(0xa7); // i32.wrap_i64
    body.extend_from_slice(&[0x3a, 0x00, 0x00]); // i32.store8

    push_u32_local_get(&mut body, I);
    push_i32_const(&mut body, 1);
    body.push(0x6a);
    push_u32_local_set(&mut body, I);
    body.push(OP_BR);
    uleb(&mut body, 0);
    body.push(OP_END);
    body.push(OP_END);

    body.push(0x0f); // return

    body.push(OP_END); // end $fault
    emit_call_softmmu_fault(&mut body, ENV, EA, fault_widx);
    body.push(OP_END);
    body
}

/// Emit `$softmmu_memfill(env: i32, dst: i64, val: i32, len: i64) -> ()`.
///
/// Validates bounds + write permission on every touched 64 KiB page before mutating any byte, then
/// fills up to 64 KiB per iteration using native wasm `memory.fill`.
fn emit_softmmu_memfill_body(page_log2: u8, fault_widx: u32, shared: bool) -> Vec<u8> {
    let page_size = 1i32 << page_log2;
    let page_mask = page_size - 1;
    let addr_mask = softmmu_pte_addr_mask(page_log2) as i32;
    // Params: 0 = env(i32), 1 = dst(i64), 2 = val(i32), 3 = len(i64)
    // Locals: 1 × i64 (4: va_lim), 7 × i32 (5: pt, 6: pg, 7: last_pg, 8: cur, 9: rem, 10: off, 11: chunk)
    const ENV: u32 = 0;
    const DST: u32 = 1;
    const VAL: u32 = 2;
    const LEN: u32 = 3;
    const VA_LIM: u32 = 4;
    const PT: u32 = 5;
    const PG: u32 = 6;
    const LAST_PG: u32 = 7;
    const CUR: u32 = 8;
    const REM: u32 = 9;
    const OFF: u32 = 10;
    const CHUNK: u32 = 11;

    let mut body = Vec::new();
    uleb(&mut body, 2);
    uleb(&mut body, 1);
    body.push(0x7e);
    uleb(&mut body, 7);
    body.push(0x7f);

    // Early return if len == 0.
    push_u32_local_get(&mut body, LEN);
    body.push(0x50); // i64.eqz
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    body.push(0x0f);
    body.push(OP_END);

    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID); // $fault

    body.push(OP_GLOBAL_GET);
    uleb(&mut body, MAPPED_GLOBAL_IDX as u64);
    push_u32_local_set(&mut body, VA_LIM);
    body.push(OP_GLOBAL_GET);
    uleb(&mut body, PAGESTATE_GLOBAL_IDX as u64);
    push_u32_local_set(&mut body, PT);

    // dst > va_lim || len > va_lim - dst -> $fault
    push_u32_local_get(&mut body, DST);
    push_u32_local_get(&mut body, VA_LIM);
    body.push(0x56); // i64.gt_u
    body.push(OP_BR_IF);
    uleb(&mut body, 0);

    push_u32_local_get(&mut body, LEN);
    push_u32_local_get(&mut body, VA_LIM);
    push_u32_local_get(&mut body, DST);
    body.push(0x7d);
    body.push(0x56);
    body.push(OP_BR_IF);
    uleb(&mut body, 0);

    // Pass 1: validate every touched page has PTE_WRITE.
    push_u32_local_get(&mut body, DST);
    body.push(0xa7);
    push_u32_local_tee(&mut body, CUR);
    push_i32_const(&mut body, page_log2 as i32);
    body.push(0x76);
    push_u32_local_set(&mut body, PG);

    push_u32_local_get(&mut body, DST);
    push_u32_local_get(&mut body, LEN);
    body.push(0x7c);
    push_i64_const(&mut body, 1);
    body.push(0x7d);
    body.push(0xa7);
    push_i32_const(&mut body, page_log2 as i32);
    body.push(0x76);
    push_u32_local_set(&mut body, LAST_PG);

    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID);
    body.push(OP_LOOP);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, PG);
    push_u32_local_get(&mut body, LAST_PG);
    body.push(0x4b); // i32.gt_u
    body.push(OP_BR_IF);
    uleb(&mut body, 1);

    push_u32_local_get(&mut body, PT);
    push_u32_local_get(&mut body, PG);
    push_i32_const(&mut body, 2);
    body.push(0x74);
    body.push(0x6a);
    body.extend_from_slice(&[0x28, 0x02, 0x00]);
    push_i32_const(&mut body, SOFTMMU_PTE_WRITE as i32);
    body.push(0x71);
    body.push(0x45);
    body.push(OP_BR_IF);
    uleb(&mut body, 2); // $fault

    push_u32_local_get(&mut body, PG);
    push_i32_const(&mut body, 1);
    body.push(0x6a);
    push_u32_local_set(&mut body, PG);
    body.push(OP_BR);
    uleb(&mut body, 0);
    body.push(OP_END);
    body.push(OP_END);

    // All destination pages validated writable: mark their PTEs dirty (#3547).
    emit_helper_mark_span_dirty(&mut body, PT, DST, LEN, PG, LAST_PG, page_log2, shared);

    // Pass 2: page-chunked native `memory.fill`.
    push_u32_local_get(&mut body, LEN);
    body.push(0xa7);
    push_u32_local_set(&mut body, REM);

    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID);
    body.push(OP_LOOP);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, REM);
    body.push(0x45); // i32.eqz
    body.push(OP_BR_IF);
    uleb(&mut body, 1);

    // off = cur & 0xFFFF; room = 65536 - off; chunk = min(rem, room)
    push_u32_local_get(&mut body, CUR);
    push_i32_const(&mut body, page_mask);
    body.push(0x71);
    push_u32_local_set(&mut body, OFF);

    push_i32_const(&mut body, page_size);
    push_u32_local_get(&mut body, OFF);
    body.push(0x6b);
    push_u32_local_set(&mut body, CHUNK);
    push_u32_local_get(&mut body, REM);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x49); // rem < room
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, REM);
    push_u32_local_set(&mut body, CHUNK);
    body.push(OP_END);

    // paddr = (pte(cur >>> 16) & 0xFFFF0000) | off
    push_u32_local_get(&mut body, PT);
    push_u32_local_get(&mut body, CUR);
    push_i32_const(&mut body, page_log2 as i32);
    body.push(0x76);
    push_i32_const(&mut body, 2);
    body.push(0x74);
    body.push(0x6a);
    body.extend_from_slice(&[0x28, 0x02, 0x00]);
    push_i32_const(&mut body, addr_mask);
    body.push(0x71);
    push_u32_local_get(&mut body, OFF);
    body.push(0x72);
    push_u32_local_get(&mut body, VAL);
    push_u32_local_get(&mut body, CHUNK);
    body.extend_from_slice(&[0xFC, 0x0B, 0x00]); // memory.fill

    push_u32_local_get(&mut body, CUR);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x6a);
    push_u32_local_set(&mut body, CUR);
    push_u32_local_get(&mut body, REM);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x6b);
    push_u32_local_set(&mut body, REM);
    body.push(OP_BR);
    uleb(&mut body, 0);
    body.push(OP_END);
    body.push(OP_END);

    body.push(0x0f); // return

    body.push(OP_END); // $fault
    emit_call_softmmu_fault(&mut body, ENV, DST, fault_widx);
    body.push(OP_END);
    body
}

/// Emit `$softmmu_memcopy(env: i32, dst: i64, src: i64, len: i64) -> ()`.
///
/// Validates `src` (bounds + read perm) then `dst` (bounds + write perm) before mutating any byte,
/// then copies page-chunk by page-chunk using native wasm `memory.copy` (handling backward overlap
/// cleanly for `MemMove` too).
fn emit_softmmu_memcopy_body(page_log2: u8, fault_widx: u32, shared: bool) -> Vec<u8> {
    let page_size = 1i32 << page_log2;
    let page_mask = page_size - 1;
    let addr_mask = softmmu_pte_addr_mask(page_log2) as i32;
    // Params: 0 = env(i32), 1 = dst(i64), 2 = src(i64), 3 = len(i64)
    // Locals: 2 × i64 (4: va_lim, 5: fault_addr),
    //         10 × i32 (6: pt, 7: pg, 8: last_pg, 9: d_cur, 10: s_cur, 11: rem, 12: d_off, 13: s_off, 14: chunk, 15: tmp)
    const ENV: u32 = 0;
    const DST: u32 = 1;
    const SRC: u32 = 2;
    const LEN: u32 = 3;
    const VA_LIM: u32 = 4;
    const FAULT_ADDR: u32 = 5;
    const PT: u32 = 6;
    const PG: u32 = 7;
    const LAST_PG: u32 = 8;
    const D_CUR: u32 = 9;
    const S_CUR: u32 = 10;
    const REM: u32 = 11;
    const D_OFF: u32 = 12;
    const S_OFF: u32 = 13;
    const CHUNK: u32 = 14;
    const TMP: u32 = 15;

    let mut body = Vec::new();
    uleb(&mut body, 2);
    uleb(&mut body, 2);
    body.push(0x7e);
    uleb(&mut body, 10);
    body.push(0x7f);

    // Early return if len == 0.
    push_u32_local_get(&mut body, LEN);
    body.push(0x50);
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    body.push(0x0f);
    body.push(OP_END);

    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID); // $fault

    body.push(OP_GLOBAL_GET);
    uleb(&mut body, MAPPED_GLOBAL_IDX as u64);
    push_u32_local_set(&mut body, VA_LIM);
    body.push(OP_GLOBAL_GET);
    uleb(&mut body, PAGESTATE_GLOBAL_IDX as u64);
    push_u32_local_set(&mut body, PT);

    // Helper closure to emit span bounds + page-table walk check.
    let emit_check_span = |b: &mut Vec<u8>, base_l: u32, write: bool| {
        push_u32_local_get(b, base_l);
        push_u32_local_set(b, FAULT_ADDR);

        push_u32_local_get(b, base_l);
        push_u32_local_get(b, VA_LIM);
        b.push(0x56);
        b.push(OP_BR_IF);
        uleb(b, 0);

        push_u32_local_get(b, LEN);
        push_u32_local_get(b, VA_LIM);
        push_u32_local_get(b, base_l);
        b.push(0x7d);
        b.push(0x56);
        b.push(OP_BR_IF);
        uleb(b, 0);

        push_u32_local_get(b, base_l);
        b.push(0xa7);
        push_i32_const(b, page_log2 as i32);
        b.push(0x76);
        push_u32_local_set(b, PG);

        push_u32_local_get(b, base_l);
        push_u32_local_get(b, LEN);
        b.push(0x7c);
        push_i64_const(b, 1);
        b.push(0x7d);
        b.push(0xa7);
        push_i32_const(b, page_log2 as i32);
        b.push(0x76);
        push_u32_local_set(b, LAST_PG);

        b.push(OP_BLOCK);
        b.push(BLOCKTYPE_VOID);
        b.push(OP_LOOP);
        b.push(BLOCKTYPE_VOID);
        push_u32_local_get(b, PG);
        push_u32_local_get(b, LAST_PG);
        b.push(0x4b);
        b.push(OP_BR_IF);
        uleb(b, 1);

        push_u32_local_get(b, PT);
        push_u32_local_get(b, PG);
        push_i32_const(b, 2);
        b.push(0x74);
        b.push(0x6a);
        b.extend_from_slice(&[0x28, 0x02, 0x00]);
        if write {
            push_i32_const(b, SOFTMMU_PTE_WRITE as i32);
            b.push(0x71);
        }
        b.push(0x45);
        b.push(OP_BR_IF);
        uleb(b, 2); // $fault

        push_u32_local_get(b, PG);
        push_i32_const(b, 1);
        b.push(0x6a);
        push_u32_local_set(b, PG);
        b.push(OP_BR);
        uleb(b, 0);
        b.push(OP_END);
        b.push(OP_END);
    };

    // #2677: check src first, then dst.
    emit_check_span(&mut body, SRC, false);
    emit_check_span(&mut body, DST, true);

    // Both src and dst validated: mark destination PTEs dirty before copying (#3547).
    emit_helper_mark_span_dirty(&mut body, PT, DST, LEN, PG, LAST_PG, page_log2, shared);

    push_u32_local_get(&mut body, LEN);
    body.push(0xa7);
    push_u32_local_set(&mut body, REM);

    // Direction check: backward if dst > src && (dst - src) < len.
    push_u32_local_get(&mut body, DST);
    push_u32_local_get(&mut body, SRC);
    body.push(0x56); // dst > src
    push_u32_local_get(&mut body, DST);
    push_u32_local_get(&mut body, SRC);
    body.push(0x7d); // dst - src
    push_u32_local_get(&mut body, LEN);
    body.push(0x54); // (dst - src) < len
    body.push(0x71); // i32.and
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);

    // Backward chunked copy (d_cur = dst + len, s_cur = src + len).
    push_u32_local_get(&mut body, DST);
    push_u32_local_get(&mut body, LEN);
    body.push(0x7c);
    body.push(0xa7);
    push_u32_local_set(&mut body, D_CUR);

    push_u32_local_get(&mut body, SRC);
    push_u32_local_get(&mut body, LEN);
    body.push(0x7c);
    body.push(0xa7);
    push_u32_local_set(&mut body, S_CUR);

    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID);
    body.push(OP_LOOP);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, REM);
    body.push(0x45);
    body.push(OP_BR_IF);
    uleb(&mut body, 1);

    // d_avail = (d_cur & 0xFFFF) == 0 ? 65536 : (d_cur & 0xFFFF)
    push_u32_local_get(&mut body, D_CUR);
    push_i32_const(&mut body, page_mask);
    body.push(0x71);
    push_u32_local_tee(&mut body, D_OFF);
    body.push(0x45);
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    push_i32_const(&mut body, page_size);
    push_u32_local_set(&mut body, D_OFF);
    body.push(OP_END);

    push_u32_local_get(&mut body, S_CUR);
    push_i32_const(&mut body, page_mask);
    body.push(0x71);
    push_u32_local_tee(&mut body, S_OFF);
    body.push(0x45);
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    push_i32_const(&mut body, page_size);
    push_u32_local_set(&mut body, S_OFF);
    body.push(OP_END);

    // chunk = min(rem, min(d_off, s_off))
    push_u32_local_get(&mut body, D_OFF);
    push_u32_local_set(&mut body, CHUNK);
    push_u32_local_get(&mut body, S_OFF);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x49);
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, S_OFF);
    push_u32_local_set(&mut body, CHUNK);
    body.push(OP_END);
    push_u32_local_get(&mut body, REM);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x49);
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, REM);
    push_u32_local_set(&mut body, CHUNK);
    body.push(OP_END);

    push_u32_local_get(&mut body, D_CUR);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x6b);
    push_u32_local_set(&mut body, D_CUR);
    push_u32_local_get(&mut body, S_CUR);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x6b);
    push_u32_local_set(&mut body, S_CUR);

    // memory.copy(paddr(d_cur), paddr(s_cur), chunk)
    push_u32_local_get(&mut body, PT);
    push_u32_local_get(&mut body, D_CUR);
    push_i32_const(&mut body, page_log2 as i32);
    body.push(0x76);
    push_i32_const(&mut body, 2);
    body.push(0x74);
    body.push(0x6a);
    body.extend_from_slice(&[0x28, 0x02, 0x00]);
    push_i32_const(&mut body, addr_mask);
    body.push(0x71);
    push_u32_local_get(&mut body, D_CUR);
    push_i32_const(&mut body, page_mask);
    body.push(0x71);
    body.push(0x72);

    push_u32_local_get(&mut body, PT);
    push_u32_local_get(&mut body, S_CUR);
    push_i32_const(&mut body, page_log2 as i32);
    body.push(0x76);
    push_i32_const(&mut body, 2);
    body.push(0x74);
    body.push(0x6a);
    body.extend_from_slice(&[0x28, 0x02, 0x00]);
    push_i32_const(&mut body, addr_mask);
    body.push(0x71);
    push_u32_local_get(&mut body, S_CUR);
    push_i32_const(&mut body, page_mask);
    body.push(0x71);
    body.push(0x72);

    push_u32_local_get(&mut body, CHUNK);
    body.extend_from_slice(&[0xFC, 0x0A, 0x00, 0x00]); // memory.copy

    push_u32_local_get(&mut body, REM);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x6b);
    push_u32_local_set(&mut body, REM);
    body.push(OP_BR);
    uleb(&mut body, 0);
    body.push(OP_END);
    body.push(OP_END);

    body.push(OP_ELSE);

    // Forward chunked copy.
    push_u32_local_get(&mut body, DST);
    body.push(0xa7);
    push_u32_local_set(&mut body, D_CUR);
    push_u32_local_get(&mut body, SRC);
    body.push(0xa7);
    push_u32_local_set(&mut body, S_CUR);

    body.push(OP_BLOCK);
    body.push(BLOCKTYPE_VOID);
    body.push(OP_LOOP);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, REM);
    body.push(0x45);
    body.push(OP_BR_IF);
    uleb(&mut body, 1);

    push_u32_local_get(&mut body, D_CUR);
    push_i32_const(&mut body, page_mask);
    body.push(0x71);
    push_u32_local_set(&mut body, D_OFF);

    push_u32_local_get(&mut body, S_CUR);
    push_i32_const(&mut body, page_mask);
    body.push(0x71);
    push_u32_local_set(&mut body, S_OFF);

    // chunk = min(rem, min(65536 - d_off, 65536 - s_off))
    push_i32_const(&mut body, page_size);
    push_u32_local_get(&mut body, D_OFF);
    body.push(0x6b);
    push_u32_local_set(&mut body, CHUNK);

    push_i32_const(&mut body, page_size);
    push_u32_local_get(&mut body, S_OFF);
    body.push(0x6b);
    push_u32_local_tee(&mut body, TMP);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x49);
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, TMP);
    push_u32_local_set(&mut body, CHUNK);
    body.push(OP_END);

    push_u32_local_get(&mut body, REM);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x49);
    body.push(OP_IF);
    body.push(BLOCKTYPE_VOID);
    push_u32_local_get(&mut body, REM);
    push_u32_local_set(&mut body, CHUNK);
    body.push(OP_END);

    // memory.copy(paddr(d_cur), paddr(s_cur), chunk)
    push_u32_local_get(&mut body, PT);
    push_u32_local_get(&mut body, D_CUR);
    push_i32_const(&mut body, page_log2 as i32);
    body.push(0x76);
    push_i32_const(&mut body, 2);
    body.push(0x74);
    body.push(0x6a);
    body.extend_from_slice(&[0x28, 0x02, 0x00]);
    push_i32_const(&mut body, addr_mask);
    body.push(0x71);
    push_u32_local_get(&mut body, D_OFF);
    body.push(0x72);

    push_u32_local_get(&mut body, PT);
    push_u32_local_get(&mut body, S_CUR);
    push_i32_const(&mut body, page_log2 as i32);
    body.push(0x76);
    push_i32_const(&mut body, 2);
    body.push(0x74);
    body.push(0x6a);
    body.extend_from_slice(&[0x28, 0x02, 0x00]);
    push_i32_const(&mut body, addr_mask);
    body.push(0x71);
    push_u32_local_get(&mut body, S_OFF);
    body.push(0x72);

    push_u32_local_get(&mut body, CHUNK);
    body.extend_from_slice(&[0xFC, 0x0A, 0x00, 0x00]);

    push_u32_local_get(&mut body, D_CUR);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x6a);
    push_u32_local_set(&mut body, D_CUR);
    push_u32_local_get(&mut body, S_CUR);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x6a);
    push_u32_local_set(&mut body, S_CUR);
    push_u32_local_get(&mut body, REM);
    push_u32_local_get(&mut body, CHUNK);
    body.push(0x6b);
    push_u32_local_set(&mut body, REM);
    body.push(OP_BR);
    uleb(&mut body, 0);
    body.push(OP_END);
    body.push(OP_END);

    body.push(OP_END); // end direction if
    body.push(0x0f); // return

    body.push(OP_END); // $fault
    emit_call_softmmu_fault(&mut body, ENV, FAULT_ADDR, fault_widx);
    body.push(OP_END);
    body
}
