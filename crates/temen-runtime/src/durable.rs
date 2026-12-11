//! Uniform `temen-durable` freeze/thaw & `PageMap` snapshot/restore on `temen-runtime`
//! (`#3203`, closing `#2804`, `#2628`, `#2533`).
//!
//! Pure `#![forbid(unsafe_code)]`, wasm32-clean, zero `temen-interp` dependency.
//! Operates uniformly over `&dyn GuestMem` so `Engine::Bytecode` (Cooperative & Parallel) and
//! `Engine::Cranelift` produce and consume the exact same canonical `temen-snapshot`
//! `FORMAT_VERSION = 56` artifact — including cross-engine freeze-on-Bytecode → thaw-on-Cranelift
//! and vice versa.

use std::collections::BTreeMap;
use std::sync::Arc;

use temen_encode::{digest256, encode_module};
use temen_ir::durable_abi::{ShadowArena, REISSUE_IN_REGION_OFF, STATE_NORMAL, STATE_UNWINDING};
use temen_ir::Module;
use temen_kernel::{
    BudgetId, BudgetSnapshot, BudgetTree, GuestMem, Limits, PageProt, SharedBacking, Trap,
};
use temen_snapshot::runtime::{
    decode_runtime_artifact, encode_runtime_artifact, BudgetNodeSnap, DetachedChildSnap,
    DurableHandleKind, DurableHandleSnap, FiberSnap, PageSnap, PageSnapState, RegionSnap,
    RuntimeArtifact, RuntimeSnapshotError, ServeHandlerSnap, ThreadSnap, TwinSnap,
};
use temen_snapshot::PAGE;

use crate::driver::{run_thawed_entry, DomainWorld, RunOutput};
use crate::powerbox::CapKind;
use crate::region::RuntimeSharedRegion;
use crate::{Engine, RunConfig};

/// Canonical 32-byte digest of a verified/instrumented [`Module`], bound into durable snapshot
/// artifacts so thaw fails closed on any module mismatch.
pub fn module_digest(m: &Module) -> [u8; 32] {
    digest256(&encode_module(m))
}

/// Guest page span backed by a cut-internal `SharedRegion` (`#2628` / `#2533`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackedMapping {
    /// First 4 KiB page index inside the domain's guest linear window.
    pub start_page: u64,
    /// Number of consecutive 4 KiB pages mapped.
    pub num_pages: u64,
    /// Index into `RuntimeArtifact::regions`.
    pub region_idx: u32,
    /// Byte offset inside the backing `SharedRegion`.
    pub region_offset: u64,
    pub writable: bool,
}

// ---- Uniform in-window shadow-arena helpers over `&dyn GuestMem` -------------------------------

/// Initialize shadow context slot `slot` (`sp = frame_base(slot)`, `thaw_state = NORMAL`,
/// `reissue = 0`).
pub fn init_shadow_slot_mem(
    mem: &dyn GuestMem,
    shadow: ShadowArena,
    slot: usize,
) -> Result<(), Trap> {
    let base = shadow.region_base(slot);
    let sp = shadow.frame_base(slot);
    mem.write_bytes(base, &sp.to_le_bytes())?;
    mem.write_bytes(shadow.thaw_state_off(slot), &STATE_NORMAL.to_le_bytes())?;
    mem.write_bytes(base + REISSUE_IN_REGION_OFF, &0i32.to_le_bytes())?;
    Ok(())
}

/// Initialize the root durable shadow arena header (slot 0 + global control words in ctx 0).
pub fn init_durable_window_mem(mem: &dyn GuestMem, shadow: ShadowArena) -> Result<(), Trap> {
    init_shadow_slot_mem(mem, shadow, 0)?;
    if let Some(off) = shadow.freeze_word() {
        mem.write_bytes(off, &STATE_NORMAL.to_le_bytes())?;
    }
    if let Some(off) = shadow.quiesce_flag() {
        mem.write_bytes(off, &[0u8])?;
    }
    if let Some(off) = shadow.fiber_countdown() {
        mem.write_bytes(off, &0i64.to_le_bytes())?;
    }
    if let Some(off) = shadow.backedge_countdown() {
        mem.write_bytes(off, &0i64.to_le_bytes())?;
    }
    Ok(())
}

/// Write the arena-wide freeze control word (`STATE_NORMAL` / `STATE_UNWINDING`).
pub fn write_freeze_state(mem: &dyn GuestMem, shadow: ShadowArena, state: i32) -> Result<(), Trap> {
    if let Some(off) = shadow.freeze_word() {
        mem.write_bytes(off, &state.to_le_bytes())?;
    }
    Ok(())
}

/// Read the arena-wide freeze control word (`STATE_NORMAL` if absent/unreadable).
pub fn read_freeze_state(mem: &dyn GuestMem, shadow: ShadowArena) -> i32 {
    let Some(off) = shadow.freeze_word() else {
        return STATE_NORMAL;
    };
    let mut buf = [0u8; 4];
    if mem.read_bytes(off, &mut buf).is_ok() {
        i32::from_le_bytes(buf)
    } else {
        STATE_NORMAL
    }
}

/// True if `world`'s durable shadow arena has the one-shot `quiesce_flag` armed (`!= 0`) under a
/// host-authorized freeze (`#2940`).
pub(crate) fn is_quiesce_armed(world: &DomainWorld) -> bool {
    if !world.is_freeze_authorized() {
        return false;
    }
    let Some(shadow) = world.domain.shadow_arena() else {
        return false;
    };
    let Some(off) = shadow.quiesce_flag() else {
        return false;
    };
    let Some(mem) = world.guest_mem_arc() else {
        return false;
    };
    let mut b = [0u8; 1];
    mem.read_bytes(off, &mut b).is_ok() && b[0] != 0
}

/// Write per-context thaw state (`STATE_NORMAL` / `STATE_REWINDING`) for shadow slot `slot`.
pub fn write_thaw_state(
    mem: &dyn GuestMem,
    shadow: ShadowArena,
    slot: usize,
    state: i32,
) -> Result<(), Trap> {
    mem.write_bytes(shadow.thaw_state_off(slot), &state.to_le_bytes())
}

/// Read per-context thaw state (`STATE_NORMAL` / `STATE_REWINDING`) for shadow slot `slot`.
pub fn read_thaw_state(mem: &dyn GuestMem, shadow: ShadowArena, slot: usize) -> i32 {
    let mut buf = [0u8; 4];
    match mem.read_bytes(shadow.thaw_state_off(slot), &mut buf) {
        Ok(()) => i32::from_le_bytes(buf),
        Err(_) => temen_ir::durable_abi::STATE_NORMAL,
    }
}

/// Mark per-context `REISSUE = 1` when a parked context wakes for freeze so thaw re-issues the
/// abandoned wait (Invariant 7).
pub fn write_reissue_flag(
    mem: &dyn GuestMem,
    shadow: ShadowArena,
    slot: usize,
) -> Result<(), Trap> {
    let off = shadow.region_base(slot) + REISSUE_IN_REGION_OFF;
    mem.write_bytes(off, &1i32.to_le_bytes())
}

/// Read the current shadow stack pointer for slot `slot`.
pub fn read_shadow_sp(mem: &dyn GuestMem, shadow: ShadowArena, slot: usize) -> u64 {
    let mut buf = [0u8; 8];
    if mem.read_bytes(shadow.region_base(slot), &mut buf).is_ok() {
        u64::from_le_bytes(buf)
    } else {
        shadow.frame_base(slot)
    }
}

/// Write an `i64` reply directly into slot `slot`'s deepest leaf shadow frame (used by Cranelift
/// durable `fork()` to deliver `child_pid` in parent and `0` in child).
pub fn inject_leaf_reply_mem(
    mem: &dyn GuestMem,
    shadow: ShadowArena,
    slot: usize,
    reply: i64,
) -> Result<(), Trap> {
    mem.write_bytes(shadow.leaf_reply(slot), &reply.to_le_bytes())
}

/// Arm a freeze after `count` loop back-edges in a durable window.
pub fn arm_freeze_after_backedges_mem(
    mem: &dyn GuestMem,
    shadow: ShadowArena,
    count: i64,
) -> Result<(), Trap> {
    if let Some(off) = shadow.backedge_countdown() {
        mem.write_bytes(off, &count.to_le_bytes())?;
    }
    Ok(())
}

/// Arm a freeze after `count` fiber safepoints in a durable window.
pub fn arm_freeze_after_mem(
    mem: &dyn GuestMem,
    shadow: ShadowArena,
    count: i64,
) -> Result<(), Trap> {
    if let Some(off) = shadow.fiber_countdown() {
        mem.write_bytes(off, &count.to_le_bytes())?;
    }
    Ok(())
}

/// Tick the mid-run fiber-safepoint freeze countdown (`cont.resume` / `suspend`), mirroring
/// `temen_interp::Mem::durable_tick_arm`. No-op unless the durable state word is `STATE_ARMED`.
#[cold]
#[inline(never)]
pub(crate) fn tick_fiber_countdown(world: &DomainWorld) {
    if !world.is_freeze_authorized() {
        return;
    }
    let Some(shadow) = world.domain.shadow_arena() else {
        return;
    };
    let (Some(state_off), Some(cd_off)) = (shadow.freeze_word(), shadow.fiber_countdown()) else {
        return;
    };
    let Some(mem) = world.guest_mem_arc() else {
        return;
    };
    let mut sbuf = [0u8; 4];
    if mem.read_bytes(state_off, &mut sbuf).is_err() {
        return;
    }
    if i32::from_le_bytes(sbuf) != temen_ir::durable_abi::STATE_ARMED {
        return;
    }
    let mut cbuf = [0u8; 8];
    if mem.read_bytes(cd_off, &mut cbuf).is_err() {
        return;
    }
    let n = i64::from_le_bytes(cbuf);
    let next = n - 1;
    let _ = mem.write_bytes(cd_off, &next.to_le_bytes());
    if next <= 0 {
        let _ = world.trigger_window_freeze();
    }
}

// ---- Uniform sparse `PageMap` snapshot & restore (`#2628`) -------------------------------------

/// Lookup the `PageProt` of a 4 KiB page at `offset` from `page_runs`.
fn prot_at(runs: &[temen_kernel::PageRun], offset: u64) -> PageProt {
    for r in runs {
        if offset >= r.start && offset < r.start.saturating_add(r.len) {
            return r.prot;
        }
    }
    PageProt::None
}

/// Snapshot any [`GuestMem`] (`BytecodeMem` or `KernelMemory`) at canonical 4 KiB granularity,
/// preserving grown extent, `ReadWrite` (zero-elided), `ReadOnly`, `Unmapped`, and `Backed`
/// `SharedRegion` pages (`#2628`).
pub fn snapshot_guest_mem(mem: &dyn GuestMem, backed: &[BackedMapping]) -> (u64, Vec<PageSnap>) {
    let mapped = mem.window_size();
    let runs = mem.page_runs();
    let page = PAGE as u64;
    let npages = mapped.div_ceil(page);
    let mut pages = Vec::new();
    let mut buf = vec![0u8; PAGE];

    for idx in 0..npages {
        let off = idx * page;
        let span = (mapped - off).min(page) as usize;
        if let Some(bm) = backed
            .iter()
            .find(|b| idx >= b.start_page && idx < b.start_page + b.num_pages)
        {
            let delta = (idx - bm.start_page) * page;
            pages.push(PageSnap {
                page_idx: idx,
                state: PageSnapState::Backed {
                    region_idx: bm.region_idx,
                    offset: bm.region_offset + delta,
                    writable: bm.writable,
                },
            });
            continue;
        }
        buf[span..].fill(0);
        match prot_at(&runs, off) {
            PageProt::None => {
                pages.push(PageSnap {
                    page_idx: idx,
                    state: PageSnapState::Unmapped,
                });
            }
            PageProt::Ro => {
                if mem.read_bytes(off, &mut buf[..span]).is_ok() {
                    let payload = if buf.iter().all(|&b| b == 0) {
                        None
                    } else {
                        Some(buf.clone())
                    };
                    pages.push(PageSnap {
                        page_idx: idx,
                        state: PageSnapState::ReadOnly(payload),
                    });
                } else {
                    pages.push(PageSnap {
                        page_idx: idx,
                        state: PageSnapState::Unmapped,
                    });
                }
            }
            PageProt::Rw => {
                if mem.read_bytes(off, &mut buf[..span]).is_ok() && buf.iter().any(|&b| b != 0) {
                    pages.push(PageSnap {
                        page_idx: idx,
                        state: PageSnapState::ReadWrite(Some(buf.clone())),
                    });
                }
            }
        }
    }

    (mapped, pages)
}

/// Restore a canonical 4 KiB sparse `PageMap` onto any fresh [`GuestMem`] (`BytecodeMem` or
/// `KernelMemory`), growing past declared initial memory and re-establishing `ReadWrite`,
/// `ReadOnly`, `Unmapped`, and `Backed` pages cleanly on both 4 KiB (Linux/Windows) and 16 KiB
/// (Apple Silicon macOS) host pages (`#2628`).
pub fn restore_guest_mem(
    mem: &dyn GuestMem,
    mapped_bytes: u64,
    pages: &[PageSnap],
    regions: &[RegionSnap],
) -> Result<(), RuntimeSnapshotError> {
    restore_guest_mem_with_regions(mem, mapped_bytes, pages, regions, None)
}

/// Like [`restore_guest_mem`], but when `live_regions` is `Some`, re-aliases every contiguous
/// `PageSnapState::Backed` run directly onto the live [`RuntimeSharedRegion`] via
/// [`GuestMem::map_region`] so cross-mapping and cross-domain aliasing survives thaw (`#3191`).
pub fn restore_guest_mem_with_regions(
    mem: &dyn GuestMem,
    mapped_bytes: u64,
    pages: &[PageSnap],
    regions: &[RegionSnap],
    live_regions: Option<&[Arc<RuntimeSharedRegion>]>,
) -> Result<(), RuntimeSnapshotError> {
    let page = PAGE as u64;
    if mapped_bytes > mem.reserved_size() {
        return Err(RuntimeSnapshotError::Malformed(
            "snapshot mapped_bytes exceeds window reservation",
        ));
    }
    if mapped_bytes > mem.window_size() {
        mem.grow(mapped_bytes)
            .map_err(|_| RuntimeSnapshotError::Malformed("failed to grow restored window"))?;
    }

    let host_page = mem.page_size().max(page);
    let host_pages = (mapped_bytes.div_ceil(host_page)) as usize;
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

    let total_4k = mapped_bytes.div_ceil(page) as usize;
    let mut explicit_4k = vec![false; total_4k];
    // `(win_off, region_idx, region_off, writable)` for live re-aliasing.
    let mut live_backed_pages: Vec<(u64, u32, u64, bool)> = Vec::new();

    for p in pages {
        let off = p
            .page_idx
            .checked_mul(page)
            .ok_or(RuntimeSnapshotError::Malformed("page_idx overflow"))?;
        if off >= mapped_bytes || (p.page_idx as usize) >= total_4k {
            return Err(RuntimeSnapshotError::Malformed(
                "page_idx past mapped_bytes",
            ));
        }
        let write_len = (mapped_bytes - off).min(page) as usize;
        explicit_4k[p.page_idx as usize] = true;
        let hp = (off / host_page) as usize;
        match &p.state {
            PageSnapState::ReadWrite(opt_bytes) => {
                saw_rw[hp] = true;
                if let Some(bytes) = opt_bytes {
                    if bytes.len() != PAGE {
                        return Err(RuntimeSnapshotError::Malformed("bad RW page payload len"));
                    }
                    if off >= null_guard {
                        mem.write_bytes(off, &bytes[..write_len]).map_err(|_| {
                            RuntimeSnapshotError::Malformed("write_bytes failed on RW page")
                        })?;
                    }
                }
            }
            PageSnapState::ReadOnly(opt_bytes) => {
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
            PageSnapState::Unmapped => {
                saw_none[hp] = true;
            }
            PageSnapState::Backed {
                region_idx,
                offset,
                writable,
            } => {
                if off.checked_add(page).is_none_or(|e| e > mapped_bytes) {
                    return Err(RuntimeSnapshotError::Malformed(
                        "backed page past mapped_bytes",
                    ));
                }
                let reg = regions
                    .get(*region_idx as usize)
                    .ok_or(RuntimeSnapshotError::Malformed("backed region_idx OOB"))?;
                let end = offset
                    .checked_add(page)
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
                                RuntimeSnapshotError::Malformed("write_bytes failed on Backed page")
                            })?;
                    }
                }
            }
        }
    }

    // Any unmentioned 4 KiB page is an elided zero RW page!
    for (i, &ex) in explicit_4k.iter().enumerate() {
        if !ex {
            let off = (i as u64) * page;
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
            mem.protect(off, host_page, final_prots[hp])
                .map_err(|_| RuntimeSnapshotError::Malformed("protect failed on restored page"))?;
        }
    }

    // Re-alias contiguous `PageSnapState::Backed` runs onto live `RuntimeSharedRegion`s.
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
                    last.3 += page;
                    continue;
                }
            }
            runs.push((win_off, ridx, roff, page, writable));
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

// ---- `BudgetTree` <-> `BudgetNodeSnap` conversion (`#2533`, Invariant 3 `#3100`) ---------------

pub fn snapshot_budget_tree(budgets: &BudgetTree) -> Vec<BudgetNodeSnap> {
    budgets
        .snapshot()
        .into_iter()
        .map(|s| BudgetNodeSnap {
            id: s.id.0,
            parent: s.parent.map(|p| p.0),
            mem_cap: s.limits.mem,
            mem_used: s.used_mem,
            channel_cap: s.limits.mem,
            channel_used: 0,
            spawn_cap: s.limits.tasks.min(u64::from(u32::MAX)) as u32,
            spawn_used: s.used_tasks.min(u64::from(u32::MAX)) as u32,
            fuel_cap: s.limits.fuel,
            fuel_used: s.used_fuel,
            lane_cap: s.limits.lanes,
        })
        .collect()
}

pub fn restore_budget_tree(
    snaps: &[BudgetNodeSnap],
    host_limits: Limits,
) -> Result<Arc<BudgetTree>, RuntimeSnapshotError> {
    let kernel_snaps: Vec<BudgetSnapshot> = snaps
        .iter()
        .map(|n| BudgetSnapshot {
            id: BudgetId(n.id),
            parent: n.parent.map(BudgetId),
            limits: Limits {
                mem: n.mem_cap,
                fuel: n.fuel_cap,
                tasks: u64::from(n.spawn_cap),
                lanes: n.lane_cap,
            },
            used_mem: n.mem_used,
            used_fuel: n.fuel_used,
            used_tasks: u64::from(n.spawn_used),
            used_lanes: 0,
            closed: false,
        })
        .collect();
    BudgetTree::restore_from_snapshots(&kernel_snaps, host_limits)
        .map(Arc::new)
        .map_err(RuntimeSnapshotError::BudgetRefused)
}

/// Validate R4 cut-closure and durability preconditions before encoding a durable snapshot:
/// - refuses if any domain in the cut holds a live non-durable `cap_id::BLOCKING` handle;
/// - refuses if any `SharedRegion` in the cut has `outside_writers()` (`OutsideWriters`);
/// - refuses if any `SharedRegion` in the cut has an external `Arc` holder outside the cut
///   (`HolderOutsideCut`, Invariant 14 R4).
pub fn validate_durable_cut(world: &DomainWorld) -> Result<(), RuntimeSnapshotError> {
    let mut regions: BTreeMap<u64, (Arc<RuntimeSharedRegion>, usize)> = BTreeMap::new();
    let mut pipes: BTreeMap<u64, (Arc<crate::region::PipeState>, usize)> = BTreeMap::new();
    let mut stack: Vec<Arc<DomainWorld>> = Vec::new();

    #[allow(clippy::type_complexity)]
    let inspect_one = |w: &DomainWorld,
                       regs: &mut BTreeMap<u64, (Arc<RuntimeSharedRegion>, usize)>,
                       pipe_map: &mut BTreeMap<u64, (Arc<crate::region::PipeState>, usize)>,
                       children_out: &mut Vec<Arc<DomainWorld>>|
     -> Result<(), RuntimeSnapshotError> {
        if w.serve.has_notifier() {
            return Err(RuntimeSnapshotError::NonDurable("live svc_notify hook"));
        }
        let pb = w.powerbox.lock_read();
        for (_, entry) in pb.caps.live() {
            match &entry.kind {
                CapKind::ModuleLoader => {
                    return Err(RuntimeSnapshotError::NonDurable("live ModuleLoader handle"));
                }
                CapKind::Attester(_) => {
                    return Err(RuntimeSnapshotError::NonDurable("live Attester handle"));
                }
                CapKind::Code(crate::powerbox::CodeCap::Module {
                    durable_attested: false,
                    ..
                }) => {
                    return Err(RuntimeSnapshotError::NonDurable(
                        "live un-attested Code handle",
                    ));
                }
                CapKind::Code(crate::powerbox::CodeCap::CompiledLibrary(_)) => {
                    return Err(RuntimeSnapshotError::NonDurable(
                        "live CompiledLibrary handle",
                    ));
                }
                CapKind::PureOffer(_) | CapKind::AnimatedOffer(_) | CapKind::LiveOffer(_) => {
                    return Err(RuntimeSnapshotError::NonDurable(
                        "live Offer/LiveImpl handle",
                    ));
                }
                CapKind::Host { type_id, .. }
                    if temen_ir::is_non_builtin_iface(*type_id)
                        && entry.label.as_deref().is_none_or(str::is_empty) =>
                {
                    return Err(RuntimeSnapshotError::NonDurable(
                        "unnamed host capability handle",
                    ));
                }
                CapKind::PipeEnd(end) => {
                    let p = end.pipe();
                    let e = pipe_map.entry(p.id).or_insert_with(|| (Arc::clone(p), 0));
                    e.1 += 1;
                }
                CapKind::SharedRegion { region: r, .. } | CapKind::RegionPost { region: r, .. } => {
                    if r.outside_writers() {
                        return Err(RuntimeSnapshotError::NonDurable(
                            "SharedRegion has outside writers",
                        ));
                    }
                    let e = regs
                        .entry(r.region_id())
                        .or_insert_with(|| (Arc::clone(r), 0));
                    e.1 += 1;
                }
                _ => {}
            }
        }
        if let Some(mem) = w.guest_mem_arc() {
            let page = mem.page_size().max(1);
            for run in mem.backed_runs() {
                let npages = (run.len / page) as usize;
                if let Some(e) = regs.get_mut(&run.region_id) {
                    e.1 += npages;
                }
            }
        }
        drop(pb);
        for c in w.live_child_domains() {
            children_out.push(c);
        }
        Ok(())
    };

    inspect_one(world, &mut regions, &mut pipes, &mut stack)?;
    while let Some(child) = stack.pop() {
        inspect_one(&child, &mut regions, &mut pipes, &mut stack)?;
    }

    for (reg, cut_refs) in regions.values() {
        // `+ 1` accounts for our own temporary `Arc` stored inside `regions`.
        if Arc::strong_count(reg) > cut_refs + 1 {
            return Err(RuntimeSnapshotError::NonDurable(
                "SharedRegion held outside snapshot cut",
            ));
        }
    }
    for (pipe, cut_refs) in pipes.values() {
        // `+ 1` accounts for our own temporary `Arc` stored inside `pipes`.
        if Arc::strong_count(pipe) > cut_refs + 1 {
            return Err(RuntimeSnapshotError::NonDurable(
                "Pipe held outside snapshot cut",
            ));
        }
    }
    Ok(())
}

/// Capture a quiesced durable [`DomainWorld`] into canonical `FORMAT_VERSION = 56` wire bytes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn capture_domain_artifact(
    world: &DomainWorld,
    root_tls: i64,
    threads: Vec<ThreadSnap>,
    fibers: Vec<FiberSnap>,
    serve_handlers: Vec<ServeHandlerSnap>,
    detached_children: Vec<DetachedChildSnap>,
    twins: Vec<TwinSnap>,
) -> RuntimeArtifact {
    let shadow = world.domain.shadow_arena();
    let (mut regions, mut pipes) = world.snapshot_cut_resources();
    let mut region_id_to_idx: BTreeMap<u64, u32> = BTreeMap::new();
    for (idx, r) in regions.iter().enumerate() {
        region_id_to_idx.insert(r.id, idx as u32);
    }
    let mut pipe_id_to_idx: BTreeMap<u64, u32> = BTreeMap::new();
    for (idx, p) in pipes.iter().enumerate() {
        pipe_id_to_idx.insert(p.id, idx as u32);
    }

    // Capture JIT state first so `JitCode` handles remap cleanly across `compact()` `None` holes
    // (`#2327`).
    let (jit_table_log2, jit_tables, jit_unit_remap) = world
        .jit
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .capture_snapshot_with_remap();

    // Snapshot durable powerbox handles, collecting any live `RuntimeSharedRegion`s & `PipeState`s.
    let handles: Vec<DurableHandleSnap> = {
        let pb = world.powerbox.lock_read();
        let mut out = Vec::new();
        for (slot, entry) in pb.caps.live() {
            let handle = pb.caps.handle(slot);
            let kind = match &entry.kind {
                CapKind::AddressSpace { base, size } => DurableHandleKind::AddressSpace {
                    base: *base,
                    size: *size,
                },
                CapKind::SharedRegion {
                    region: r,
                    writable,
                } => {
                    let ridx = *region_id_to_idx.entry(r.region_id()).or_insert_with(|| {
                        let idx = regions.len() as u32;
                        regions.push(RegionSnap {
                            id: r.region_id(),
                            bytes: r.snapshot_bytes(),
                            sealed_write: r.is_write_sealed(),
                        });
                        idx
                    });
                    DurableHandleKind::SharedRegion {
                        region_idx: ridx,
                        writable: *writable,
                    }
                }
                CapKind::RegionPost {
                    region, off, badge, ..
                } => {
                    let ridx = *region_id_to_idx
                        .entry(region.region_id())
                        .or_insert_with(|| {
                            let idx = regions.len() as u32;
                            regions.push(RegionSnap {
                                id: region.region_id(),
                                bytes: region.snapshot_bytes(),
                                sealed_write: region.is_write_sealed(),
                            });
                            idx
                        });
                    DurableHandleKind::RegionPost {
                        region_idx: ridx,
                        off: *off,
                        badge: *badge,
                    }
                }
                CapKind::FreezeAuthority => DurableHandleKind::FreezeAuthority,
                CapKind::Budget(bid) => DurableHandleKind::Budget { budget_id: bid.0 },
                CapKind::PipeEnd(end) => {
                    let pipe = end.pipe();
                    let pidx = *pipe_id_to_idx.entry(pipe.id).or_insert_with(|| {
                        let idx = pipes.len() as u32;
                        pipes.push(pipe.snapshot());
                        idx
                    });
                    DurableHandleKind::PipeEnd {
                        pipe_idx: pidx,
                        is_write: end.is_write(),
                    }
                }
                CapKind::Jit { table_idx, .. } => DurableHandleKind::Jit {
                    table_idx: *table_idx,
                },
                CapKind::Code(crate::powerbox::CodeCap::JitUnit {
                    table_idx,
                    unit_idx,
                }) => {
                    let Some(&remapped_unit_idx) = jit_unit_remap.get(&(*table_idx, *unit_idx))
                    else {
                        continue;
                    };
                    DurableHandleKind::JitCode {
                        table_idx: *table_idx,
                        unit_idx: remapped_unit_idx,
                    }
                }
                _ => continue,
            };
            out.push(DurableHandleSnap {
                handle,
                name: entry.label.clone(),
                kind,
            });
        }
        out
    };

    let mut backed = world.backed_mappings_snapshot();
    if let Some(mem) = world.guest_mem_arc() {
        let snap_page = PAGE as u64;
        for run in mem.backed_runs() {
            if let Some(&ridx) = region_id_to_idx.get(&run.region_id) {
                backed.push(BackedMapping {
                    start_page: run.win_start / snap_page,
                    num_pages: run.len / snap_page,
                    region_idx: ridx,
                    region_offset: run.region_off,
                    writable: run.writable,
                });
            }
        }
    }

    let (mapped_bytes, pages, reserved_log2, root_sp) = match world.guest_mem_arc() {
        Some(mem) => {
            let (m, p) = snapshot_guest_mem(mem.as_ref(), &backed);
            let res_log2 = mem.reserved_size().trailing_zeros() as u8;
            let sp = shadow.map_or(0, |sh| read_shadow_sp(mem.as_ref(), sh, 0));
            (m, p, res_log2, sp)
        }
        None => (0, Vec::new(), 0, 0),
    };
    let budgets = snapshot_budget_tree(&world.budgets);
    RuntimeArtifact {
        module_digest: world.module_digest.unwrap_or([0u8; 32]),
        reserved_log2,
        mapped_bytes,
        shadow,
        root_sp,
        root_tls,
        attestation: world.domain.attestation().packed(),
        pages,
        threads,
        fibers,
        serve_handlers,
        budgets,
        regions,
        pipes,
        detached_children,
        twins,
        handles,
        jit_table_log2,
        jit_tables,
        host_caps: Vec::new(),
    }
}

/// Encode a captured [`RuntimeArtifact`] into canonical `FORMAT_VERSION = 56` bytes.
pub(crate) fn encode_captured(art: &RuntimeArtifact) -> Vec<u8> {
    encode_runtime_artifact(art)
}

/// True if `world` is durable AND a host-authorized freeze has transitioned its freeze control
/// word to `STATE_UNWINDING` (`#2940`). Once triggered, the host latches the verdict so a guest
/// store cannot flip it back to `STATE_NORMAL` mid-teardown.
#[inline]
pub(crate) fn is_window_unwinding(world: &DomainWorld) -> bool {
    if !world.is_freeze_authorized() {
        return false;
    }
    if world.is_freeze_triggered() {
        return true;
    }
    let Some(shadow) = world.domain.shadow_arena() else {
        return false;
    };
    let Some(mem) = world.guest_mem_arc() else {
        return false;
    };
    if read_freeze_state(mem.as_ref(), shadow) == STATE_UNWINDING {
        world.latch_freeze_triggered();
        true
    } else {
        false
    }
}

/// True if `world` is durable AND a host-authorized freeze is active (`STATE_UNWINDING` or
/// `STATE_ARMED`, both of which defer `thread.spawn` until a join/freeze drain, `#1655`, `#2940`).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) fn is_window_unwinding_or_armed(world: &DomainWorld) -> bool {
    if !world.is_freeze_authorized() {
        return false;
    }
    if world.is_freeze_triggered() {
        return true;
    }
    let Some(shadow) = world.domain.shadow_arena() else {
        return false;
    };
    let Some(mem) = world.guest_mem_arc() else {
        return false;
    };
    let state = read_freeze_state(mem.as_ref(), shadow);
    if state == STATE_UNWINDING {
        world.latch_freeze_triggered();
        true
    } else {
        state == temen_ir::durable_abi::STATE_ARMED
    }
}

/// Cut-wide resource totals derived purely from an untrusted [`RuntimeArtifact`]'s contents,
/// independent of any self-reported `used_*` counters in `TAG_BUDGETS` (`#3149`, `#3160`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CutAccount {
    /// Minimum root `mem` usage: root window growth past declared size + live nested windows +
    /// cut `SharedRegion` bytes + pipe capacities (`p.cap`) + live fibers (`FIBER_STACK` each).
    pub min_root_mem: u64,
    /// Minimum root `tasks` usage: root task (1) + live threads + live nested domains & threads.
    pub min_root_tasks: u64,
}

/// Walk the entire snapshot cut (root + recursive detached children + fork twins) and sum every
/// memory-bearing and task-bearing object that thaw will rebuild, without trusting `TAG_BUDGETS`
/// `used_*` counters (`#3034`, `#3149`, `#3160`).
pub(crate) fn account_snapshot_cut(
    art: &RuntimeArtifact,
    root_declared_bytes: u64,
) -> Result<CutAccount, RuntimeSnapshotError> {
    fn walk(
        art: &RuntimeArtifact,
        depth: usize,
        root_declared_bytes: u64,
        acc: &mut CutAccount,
    ) -> Result<(), RuntimeSnapshotError> {
        if depth > temen_snapshot::runtime::MAX_DETACHED_DEPTH {
            return Err(RuntimeSnapshotError::DepthExceeded);
        }
        let add_mem = |acc: &mut CutAccount, n: u64| -> Result<(), RuntimeSnapshotError> {
            acc.min_root_mem = acc
                .min_root_mem
                .checked_add(n)
                .ok_or(RuntimeSnapshotError::BudgetRefused("cut mem size overflow"))?;
            Ok(())
        };
        let add_tasks =
            |acc: &mut CutAccount, n: u64| -> Result<(), RuntimeSnapshotError> {
                acc.min_root_tasks = acc.min_root_tasks.checked_add(n).ok_or(
                    RuntimeSnapshotError::BudgetRefused("cut task count overflow"),
                )?;
                Ok(())
            };

        // Root's declared window is what the embedder chose to run (Invariant 3 `#3100`); its
        // growth past declared size and every nested domain's full window are charged to `mem`.
        let win_charge = if depth == 0 {
            art.mapped_bytes.saturating_sub(root_declared_bytes)
        } else {
            art.mapped_bytes
        };
        add_mem(acc, win_charge)?;

        // Every domain in the cut carries 1 main task plus 1 per live (uncompleted) thread.
        add_tasks(acc, 1)?;
        let live_threads = art.threads.iter().filter(|t| t.completed.is_none()).count() as u64;
        add_tasks(acc, live_threads)?;

        // Every live fiber holds `FIBER_STACK` bytes of `mem` (`#2112`, `#3160`).
        let fiber_mem = (art.fibers.len() as u64)
            .checked_mul(temen_ir::FIBER_STACK)
            .ok_or(RuntimeSnapshotError::BudgetRefused(
                "cut fiber mem overflow",
            ))?;
        add_mem(acc, fiber_mem)?;

        // Cut-internal SharedRegions (root depth only).
        if depth == 0 {
            for r in &art.regions {
                add_mem(acc, r.bytes.len() as u64)?;
            }
        }

        // Pipes are charged their worst-case FIFO capacity (`p.cap`), never just `buffered.len()`
        // (`#3160` — prevents a 0-buffered `cap = 4 GiB` pipe from bypassing the memory ceiling).
        for p in &art.pipes {
            add_mem(acc, u64::from(p.cap))?;
        }

        for ch in &art.detached_children {
            if let Some(ref child_art) = ch.artifact {
                walk(child_art, depth + 1, root_declared_bytes, acc)?;
            }
        }
        for tw in &art.twins {
            walk(&tw.artifact, depth + 1, root_declared_bytes, acc)?;
        }
        Ok(())
    }

    let mut acc = CutAccount {
        min_root_mem: 0,
        min_root_tasks: 0,
    };
    walk(art, 0, root_declared_bytes, &mut acc)?;
    Ok(acc)
}

/// Thaw a canonical `FORMAT_VERSION = 56` durable snapshot artifact onto `engine` (either
/// `Engine::Bytecode` or `Engine::Cranelift` — cross-engine thaw is supported!) and resume
/// execution from the captured safepoints.
pub fn thaw(
    engine: Engine,
    expected_digest: [u8; 32],
    entry_func: u32,
    artifact: &[u8],
    cfg: RunConfig,
) -> Result<RunOutput, RuntimeSnapshotError> {
    thaw_with_args(engine, expected_digest, entry_func, &[], artifact, cfg)
}

/// Thaw an already-decoded [`RuntimeArtifact`] onto `engine` without redundant re-encoding.
pub fn thaw_artifact(
    engine: Engine,
    entry_func: u32,
    entry_args: &[i64],
    art: RuntimeArtifact,
    cfg: RunConfig,
) -> Result<RunOutput, RuntimeSnapshotError> {
    if engine.shadow().is_none() {
        return Err(RuntimeSnapshotError::Malformed(
            "cannot thaw durable artifact onto non-durable engine",
        ));
    }
    run_thawed_entry(engine, entry_func, entry_args, art, cfg)
}

/// Like [`thaw`], supplying placeholder entry arguments when the entry function takes parameters.
pub fn thaw_with_args(
    engine: Engine,
    expected_digest: [u8; 32],
    entry_func: u32,
    entry_args: &[i64],
    artifact: &[u8],
    cfg: RunConfig,
) -> Result<RunOutput, RuntimeSnapshotError> {
    let art = decode_runtime_artifact(artifact)?;
    if art.module_digest != [0u8; 32]
        && expected_digest != [0u8; 32]
        && art.module_digest != expected_digest
    {
        return Err(RuntimeSnapshotError::DigestMismatch);
    }
    if engine.shadow().is_none() {
        return Err(RuntimeSnapshotError::Malformed(
            "cannot thaw durable artifact onto non-durable engine",
        ));
    }
    run_thawed_entry(engine, entry_func, entry_args, art, cfg)
}
