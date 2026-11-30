//! Uniform `temen-durable` freeze/thaw & `PageMap` snapshot/restore on `temen-runtime`
//! (`#3203`, closing `#2804`, `#2628`, `#2533`).
//!
//! Pure `#![forbid(unsafe_code)]`, wasm32-clean, zero `temen-interp` dependency.
//! Operates uniformly over `&dyn GuestMem` so `Engine::Bytecode` (Cooperative & Parallel) and
//! `Engine::Cranelift` produce and consume the exact same canonical `temen-snapshot`
//! `FORMAT_VERSION = 56` artifact — including cross-engine freeze-on-Bytecode → thaw-on-Cranelift
//! and vice versa.

use std::sync::Arc;

use temen_encode::{digest256, encode_module};
use temen_ir::durable_abi::{ShadowArena, REISSUE_IN_REGION_OFF, STATE_NORMAL, STATE_UNWINDING};
use temen_ir::Module;
use temen_kernel::{BudgetId, BudgetSnapshot, BudgetTree, GuestMem, Limits, PageProt, Trap};
use temen_snapshot::runtime::{
    decode_runtime_artifact, encode_runtime_artifact, BudgetNodeSnap, DetachedChildSnap, FiberSnap,
    PageSnap, PageSnapState, RegionSnap, RuntimeArtifact, RuntimeSnapshotError, ServeHandlerSnap,
    ThreadSnap, TwinSnap,
};
use temen_snapshot::PAGE;

use crate::driver::{run_thawed_entry, DomainWorld, RunOutput};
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

/// Write per-context thaw state (`STATE_NORMAL` / `STATE_REWINDING`) for shadow slot `slot`.
pub fn write_thaw_state(
    mem: &dyn GuestMem,
    shadow: ShadowArena,
    slot: usize,
    state: i32,
) -> Result<(), Trap> {
    mem.write_bytes(shadow.thaw_state_off(slot), &state.to_le_bytes())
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
    let npages = mapped / page;
    let mut pages = Vec::new();
    let mut buf = vec![0u8; PAGE];

    for idx in 0..npages {
        let off = idx * page;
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
        match prot_at(&runs, off) {
            PageProt::None => {
                pages.push(PageSnap {
                    page_idx: idx,
                    state: PageSnapState::Unmapped,
                });
            }
            PageProt::Ro => {
                if mem.read_bytes(off, &mut buf).is_ok() {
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
                if mem.read_bytes(off, &mut buf).is_ok() && buf.iter().any(|&b| b != 0) {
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
    // Start with every non-NULL-guard host page RW so we can write restored bytes before applying
    // final ReadOnly / None protections.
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

    // Track per-host-page desired protection when 4 KiB snapshot pages coalesce onto 16 KiB host
    // pages: any writable 4 KiB sub-page keeps the host page RW; all-None => None; else Ro.
    let mut saw_rw = vec![false; host_pages];
    let mut saw_ro = vec![false; host_pages];
    let mut saw_none = vec![false; host_pages];

    // Ensure all non-guard host pages are temporarily RW before populating bytes.
    if mapped_bytes > null_guard {
        let rw_start = null_guard.div_ceil(host_page) * host_page;
        let rw_end = (mapped_bytes / host_page) * host_page;
        if rw_end > rw_start {
            let _ = mem.protect(rw_start, rw_end - rw_start, PageProt::Rw);
        }
    }

    let total_4k = (mapped_bytes / page) as usize;
    let mut explicit_4k = vec![false; total_4k];

    for p in pages {
        let off = p
            .page_idx
            .checked_mul(page)
            .ok_or(RuntimeSnapshotError::Malformed("page_idx overflow"))?;
        if off + page > mapped_bytes {
            return Err(RuntimeSnapshotError::Malformed(
                "page_idx past mapped_bytes",
            ));
        }
        explicit_4k[p.page_idx as usize] = true;
        let hp = (off / host_page) as usize;
        match &p.state {
            PageSnapState::ReadWrite(opt_bytes) => {
                saw_rw[hp] = true;
                if let Some(bytes) = opt_bytes {
                    if off >= null_guard {
                        mem.write_bytes(off, bytes).map_err(|_| {
                            RuntimeSnapshotError::Malformed("write_bytes failed on RW page")
                        })?;
                    }
                }
            }
            PageSnapState::ReadOnly(opt_bytes) => {
                saw_ro[hp] = true;
                if let Some(bytes) = opt_bytes {
                    if off >= null_guard {
                        mem.write_bytes(off, bytes).map_err(|_| {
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

    // Any unmentioned 4 KiB page is an elided zero RW page!
    for (i, &ex) in explicit_4k.iter().enumerate() {
        if !ex {
            let off = (i as u64) * page;
            let hp = (off / host_page) as usize;
            saw_rw[hp] = true;
        }
    }

    // Apply final host-page protections.
    for hp in 0..host_pages {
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
    let backed = world.backed_mappings_snapshot();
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
    let (regions, pipes) = world.snapshot_cut_resources();
    RuntimeArtifact {
        module_digest: world.module_digest.unwrap_or([0u8; 32]),
        reserved_log2,
        mapped_bytes,
        shadow,
        root_sp,
        root_tls,
        pages,
        threads,
        fibers,
        serve_handlers,
        budgets,
        regions,
        pipes,
        detached_children,
        twins,
    }
}

/// Encode a captured [`RuntimeArtifact`] into canonical `FORMAT_VERSION = 56` bytes.
pub(crate) fn encode_captured(art: &RuntimeArtifact) -> Vec<u8> {
    encode_runtime_artifact(art)
}

/// True if `world` is durable AND its in-window freeze control word is `STATE_UNWINDING`.
pub(crate) fn is_window_unwinding(world: &DomainWorld) -> bool {
    let Some(shadow) = world.domain.shadow_arena() else {
        return false;
    };
    let Some(mem) = world.guest_mem_arc() else {
        return false;
    };
    read_freeze_state(mem.as_ref(), shadow) == STATE_UNWINDING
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
    // Invariant 3 (`#3100`): the artifact is untrusted — refuse before rebuilding memory/regions
    // if the cut's regions + pipes + window extent exceed the restoring host's `mem` ceiling.
    let mut cut_bytes: u64 = art.mapped_bytes;
    for reg in &art.regions {
        cut_bytes = cut_bytes.saturating_add(reg.bytes.len() as u64);
    }
    for pipe in &art.pipes {
        cut_bytes = cut_bytes.saturating_add(pipe.buffered.len() as u64);
    }
    if cut_bytes > cfg.limits.mem {
        return Err(RuntimeSnapshotError::BudgetRefused(
            "cut windows/regions exceed restoring host mem ceiling",
        ));
    }
    run_thawed_entry(engine, entry_func, entry_args, art, cfg)
}
