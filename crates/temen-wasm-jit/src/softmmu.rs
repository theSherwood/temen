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
/// Default 64 KiB PTE physical-frame base mask.
pub const SOFTMMU_PTE_ADDR_MASK: u32 = 0xFFFF_0000;

/// Physical-frame base mask for a given `page_log2` (`12..=16`).
#[inline]
pub const fn softmmu_pte_addr_mask(page_log2: u8) -> u32 {
    !((1u32 << page_log2) - 1)
}

/// Default SoftMMU page size exponent matching `temen_mem::host_page_size()` for this target:
/// `14` (16 KiB) on `wasm32`/`wasm64` and Apple Silicon macOS, `12` (4 KiB) elsewhere.
#[inline]
pub const fn default_softmmu_page_log2() -> u8 {
    if cfg!(any(
        target_arch = "wasm32",
        target_arch = "wasm64",
        all(target_os = "macos", target_arch = "aarch64")
    )) {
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

/// Module-internal wasm function indices for the 4 SoftMMU cold/bulk helpers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SoftMmuHelpers {
    /// `(env: i32, ea: i64, width: i32) -> (i64)`
    pub load_split: u32,
    /// `(env: i32, ea: i64, val: i64, width: i32) -> ()`
    pub store_split: u32,
    /// `(env: i32, dst: i64, val: i32, len: i64) -> ()`
    pub memfill: u32,
    /// `(env: i32, dst: i64, src: i64, len: i64) -> ()`
    pub memcopy: u32,
    /// Page size exponent (`12` = 4 KiB, `14` = 16 KiB, `16` = 64 KiB).
    pub page_log2: u8,
    /// Spike tuning knob: when `true`, elide the per-access page-crossing split check.
    /// Production always sets `false` and elides only provably aligned accesses via [`tz_of`].
    pub assume_aligned: bool,
}

impl SoftMmuHelpers {
    #[inline]
    pub(crate) fn page_size(self) -> u64 {
        1u64 << self.page_log2
    }

    #[inline]
    pub(crate) fn page_mask(self) -> i32 {
        ((1u32 << self.page_log2) - 1) as i32
    }

    #[inline]
    pub(crate) fn addr_mask(self) -> i32 {
        softmmu_pte_addr_mask(self.page_log2) as i32
    }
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

/// Append the 4 SoftMMU helper functions to `extra_type_idx` / `extra_bodies` and return their
/// assigned wasm function indices.
pub(crate) fn append_softmmu_helpers(
    types: &mut Vec<(Vec<u8>, Vec<u8>)>,
    extra_type_idx: &mut Vec<u32>,
    extra_bodies: &mut Vec<Vec<u8>>,
    next_widx: u32,
    page_log2: u8,
    assume_aligned: bool,
) -> SoftMmuHelpers {
    debug_assert!((12..=16).contains(&page_log2));
    // 0: load_split(env: i32, ea: i64, width: i32) -> (i64)
    let ti_load = intern_type(types, (vec![0x7f, 0x7e, 0x7f], vec![0x7e]));
    extra_type_idx.push(ti_load);
    extra_bodies.push(emit_softmmu_load_split_body(page_log2));

    // 1: store_split(env: i32, ea: i64, val: i64, width: i32) -> ()
    let ti_store = intern_type(types, (vec![0x7f, 0x7e, 0x7e, 0x7f], vec![]));
    extra_type_idx.push(ti_store);
    extra_bodies.push(emit_softmmu_store_split_body(page_log2));

    // 2: memfill(env: i32, dst: i64, val: i32, len: i64) -> ()
    let ti_fill = intern_type(types, (vec![0x7f, 0x7e, 0x7f, 0x7e], vec![]));
    extra_type_idx.push(ti_fill);
    extra_bodies.push(emit_softmmu_memfill_body(page_log2));

    // 3: memcopy(env: i32, dst: i64, src: i64, len: i64) -> ()
    let ti_copy = intern_type(types, (vec![0x7f, 0x7e, 0x7e, 0x7e], vec![]));
    extra_type_idx.push(ti_copy);
    extra_bodies.push(emit_softmmu_memcopy_body(page_log2));

    SoftMmuHelpers {
        load_split: next_widx,
        store_split: next_widx + 1,
        memfill: next_widx + 2,
        memcopy: next_widx + 3,
        page_log2,
        assume_aligned,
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
    helpers: SoftMmuHelpers,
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
pub(crate) fn emit_softmmu_paddr(cx: &FnCtx, code: &mut Vec<u8>, helpers: SoftMmuHelpers) {
    code.push(OP_LOCAL_GET);
    uleb(code, cx.pte_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, helpers.addr_mask());
    code.push(0x71); // i32.and
    code.push(OP_LOCAL_GET);
    uleb(code, cx.off_l as u64);
    code.push(0x72); // i32.or
}

/// Emit a complete SoftMMU scalar `Inst::Load`, pushing the loaded value onto the wasm stack.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_softmmu_load(
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    op: temen_ir::LoadOp,
    addr_local: u32,
    offset: u64,
    provably_aligned: bool,
    helpers: SoftMmuHelpers,
) -> Result<(), Error> {
    let (opcode, width, res_ty) = load_op(op)?;
    emit_softmmu_translate_prefix(cx, code, addr_local, offset, width, false, false, helpers);
    if width == 1 || provably_aligned || helpers.assume_aligned {
        emit_softmmu_paddr(cx, code, helpers);
        code.extend_from_slice(&[opcode, 0x00, 0x00]);
        return Ok(());
    }
    // Cold page-crossing branch (`off > page_size - width`): calls shared `$softmmu_load_split`.
    code.push(OP_LOCAL_GET);
    uleb(code, cx.off_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, (helpers.page_size() - width) as i32);
    code.push(0x4b); // i32.gt_u
    code.push(OP_IF);
    code.push(valtype_byte(res_ty)?);
    cx.depth += 1;
    // Cold arm: call $load_split(env, ea, width) -> i64, then narrow/extend/reinterpret.
    code.push(OP_LOCAL_GET);
    uleb(code, 1); // env
    code.push(OP_LOCAL_GET);
    uleb(code, cx.ea_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, width as i32);
    code.push(OP_CALL);
    uleb(code, helpers.load_split as u64);
    match op {
        temen_ir::LoadOp::I64 | temen_ir::LoadOp::I64_16U | temen_ir::LoadOp::I64_32U => {}
        temen_ir::LoadOp::I64_16S => code.push(0xc3), // i64.extend16_s
        temen_ir::LoadOp::I64_32S => code.push(0xc4), // i64.extend32_s
        temen_ir::LoadOp::I32 | temen_ir::LoadOp::I32_16U => code.push(0xa7), // i32.wrap_i64
        temen_ir::LoadOp::I32_16S => {
            code.push(0xa7); // i32.wrap_i64
            code.push(0xc1); // i32.extend16_s
        }
        temen_ir::LoadOp::F32 => {
            code.push(0xa7); // i32.wrap_i64
            code.push(0xbe); // f32.reinterpret_i32
        }
        temen_ir::LoadOp::F64 => code.push(0xbf), // f64.reinterpret_i64
        _ => unreachable!("width==1 handled above"),
    }
    code.push(OP_ELSE);
    emit_softmmu_paddr(cx, code, helpers);
    code.extend_from_slice(&[opcode, 0x00, 0x00]);
    code.push(OP_END);
    cx.depth -= 1;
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
    helpers: SoftMmuHelpers,
) -> Result<(), Error> {
    let (opcode, width) = store_op(op)?;
    emit_softmmu_translate_prefix(cx, code, addr_local, offset, width, false, true, helpers);
    if width == 1 || provably_aligned || helpers.assume_aligned {
        emit_softmmu_paddr(cx, code, helpers);
        code.push(OP_LOCAL_GET);
        uleb(code, val_local as u64);
        code.extend_from_slice(&[opcode, 0x00, 0x00]);
        return Ok(());
    }
    code.push(OP_LOCAL_GET);
    uleb(code, cx.off_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, (helpers.page_size() - width) as i32);
    code.push(0x4b); // i32.gt_u
    code.push(OP_IF);
    code.push(BLOCKTYPE_VOID);
    cx.depth += 1;
    // Cold arm: call $store_split(env, ea, val64, width).
    code.push(OP_LOCAL_GET);
    uleb(code, 1); // env
    code.push(OP_LOCAL_GET);
    uleb(code, cx.ea_l as u64);
    code.push(OP_LOCAL_GET);
    uleb(code, val_local as u64);
    match op {
        temen_ir::StoreOp::I64 | temen_ir::StoreOp::I64_16 | temen_ir::StoreOp::I64_32 => {}
        temen_ir::StoreOp::I32 | temen_ir::StoreOp::I32_16 => code.push(0xad), // i64.extend_i32_u
        temen_ir::StoreOp::F32 => {
            code.push(0xbc); // i32.reinterpret_f32
            code.push(0xad); // i64.extend_i32_u
        }
        temen_ir::StoreOp::F64 => code.push(0xbd), // i64.reinterpret_f64
        _ => unreachable!("width==1 handled above"),
    }
    code.push(OP_I32_CONST);
    sleb32(code, width as i32);
    code.push(OP_CALL);
    uleb(code, helpers.store_split as u64);
    code.push(OP_ELSE);
    emit_softmmu_paddr(cx, code, helpers);
    code.push(OP_LOCAL_GET);
    uleb(code, val_local as u64);
    code.extend_from_slice(&[opcode, 0x00, 0x00]);
    code.push(OP_END);
    cx.depth -= 1;
    Ok(())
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
    helpers: SoftMmuHelpers,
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
    helpers: SoftMmuHelpers,
) {
    emit_softmmu_translate_prefix(cx, code, addr_local, offset, 16, false, false, helpers);
    if provably_aligned || helpers.assume_aligned {
        emit_softmmu_paddr(cx, code, helpers);
        emit_simd(code, 0); // v128.load
        code.extend_from_slice(&[0x00, 0x00]);
        return;
    }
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
    uleb(code, helpers.load_split as u64);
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
    uleb(code, helpers.load_split as u64);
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
    helpers: SoftMmuHelpers,
) {
    emit_softmmu_translate_prefix(cx, code, addr_local, offset, 16, false, true, helpers);
    if provably_aligned || helpers.assume_aligned {
        emit_softmmu_paddr(cx, code, helpers);
        code.push(OP_LOCAL_GET);
        uleb(code, val_local as u64);
        emit_simd(code, 11); // v128.store
        code.extend_from_slice(&[0x00, 0x00]);
        return;
    }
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
    uleb(code, helpers.store_split as u64);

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
    uleb(code, helpers.store_split as u64);
    code.push(OP_ELSE);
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
fn emit_softmmu_load_split_body(page_log2: u8) -> Vec<u8> {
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
    push_u32_local_get(&mut body, ENV);
    push_u32_local_get(&mut body, EA);
    body.push(0x37); // i64.store
    uleb(&mut body, 3);
    uleb(&mut body, ENV_FAULT_OFF as u64);
    emit_trap(&mut body, TRAP_MEMORY_FAULT);
    body.push(OP_END);
    body
}

/// Emit `$softmmu_store_split(env: i32, ea: i64, val: i64, width: i32) -> ()`.
fn emit_softmmu_store_split_body(page_log2: u8) -> Vec<u8> {
    let page_size = 1i32 << page_log2;
    let page_mask = page_size - 1;
    let addr_mask = softmmu_pte_addr_mask(page_log2) as i32;
    // Params: 0 = env(i32), 1 = ea(i64), 2 = val(i64), 3 = width(i32)
    // Locals: 1 × i64 (4: va_limit), 8 × i32 (5: pt_base, 6: ea32, 7: off, 8: first_n,
    //         9: p0, 10: p1, 11: i, 12: vpn)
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

    let mut body = Vec::new();
    uleb(&mut body, 2);
    uleb(&mut body, 1);
    body.push(0x7e); // i64
    uleb(&mut body, 8);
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
    push_u32_local_tee(&mut body, P0);
    push_i32_const(&mut body, SOFTMMU_PTE_WRITE as i32);
    body.push(0x71);
    body.push(0x45);
    body.push(OP_BR_IF);
    uleb(&mut body, 0);
    push_u32_local_get(&mut body, P0);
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
    push_u32_local_tee(&mut body, P1);
    push_i32_const(&mut body, SOFTMMU_PTE_WRITE as i32);
    body.push(0x71);
    body.push(0x45);
    body.push(OP_BR_IF);
    uleb(&mut body, 1); // $fault
    push_u32_local_get(&mut body, P1);
    push_i32_const(&mut body, addr_mask);
    body.push(0x71);
    push_u32_local_set(&mut body, P1);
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
    push_u32_local_get(&mut body, ENV);
    push_u32_local_get(&mut body, EA);
    body.push(0x37);
    uleb(&mut body, 3);
    uleb(&mut body, ENV_FAULT_OFF as u64);
    emit_trap(&mut body, TRAP_MEMORY_FAULT);
    body.push(OP_END);
    body
}

/// Emit `$softmmu_memfill(env: i32, dst: i64, val: i32, len: i64) -> ()`.
///
/// Validates bounds + write permission on every touched 64 KiB page before mutating any byte, then
/// fills up to 64 KiB per iteration using native wasm `memory.fill`.
fn emit_softmmu_memfill_body(page_log2: u8) -> Vec<u8> {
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
    push_u32_local_get(&mut body, ENV);
    push_u32_local_get(&mut body, DST);
    body.push(0x37);
    uleb(&mut body, 3);
    uleb(&mut body, ENV_FAULT_OFF as u64);
    emit_trap(&mut body, TRAP_MEMORY_FAULT);
    body.push(OP_END);
    body
}

/// Emit `$softmmu_memcopy(env: i32, dst: i64, src: i64, len: i64) -> ()`.
///
/// Validates `src` (bounds + read perm) then `dst` (bounds + write perm) before mutating any byte,
/// then copies page-chunk by page-chunk using native wasm `memory.copy` (handling backward overlap
/// cleanly for `MemMove` too).
fn emit_softmmu_memcopy_body(page_log2: u8) -> Vec<u8> {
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
    push_u32_local_get(&mut body, ENV);
    push_u32_local_get(&mut body, FAULT_ADDR);
    body.push(0x37);
    uleb(&mut body, 3);
    uleb(&mut body, ENV_FAULT_OFF as u64);
    emit_trap(&mut body, TRAP_MEMORY_FAULT);
    body.push(OP_END);
    body
}
