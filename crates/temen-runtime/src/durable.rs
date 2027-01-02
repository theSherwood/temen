//! Uniform freeze/thaw & `PageMap` snapshot/restore on `temen-runtime`
//! (`#3203`, `#3319`).
//!
//! Pure `#![forbid(unsafe_code)]`, wasm32-clean, zero `temen-interp` dependency.
//! Operates uniformly over `&dyn GuestMem` so `Engine::Bytecode` (Cooperative & Parallel) and
//! `Engine::Cranelift` produce and consume the exact same canonical `temen-snapshot`
//! `FORMAT_VERSION = 61` artifact — including cross-engine freeze-on-Bytecode → thaw-on-Cranelift
//! and vice versa.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use temen_encode::{digest256, encode_module};
use temen_ir::Module;
use temen_kernel::{
    BudgetId, BudgetSnapshot, BudgetTree, DomainId, GuestMem, Limits, SharedBacking, SvcReply,
};
use temen_snapshot::runtime::{
    decode_runtime_artifact, encode_runtime_artifact, BudgetNodeSnap, ContextFramesKind,
    ContextFramesSnap, DetachedChildSnap, DurableHandleKind, DurableHandleSnap, FiberSnap,
    PageSnap, PassiveDomainSnap, PendingLiveCallSnap, PendingPassiveCallSnap, PendingSvcReqSnap,
    RegionSnap, RuntimeArtifact, RuntimeSnapshotError, ServeHandlerSnap, SettledSvcReplySnap,
    SvcNotifySnap, ThreadSnap, TwinSnap, OFFER_POLICY_SINGLE, OFFER_POLICY_THREADED,
};
use temen_snapshot::PAGE;

use crate::driver::{run_thawed_entry, DomainWorld, InlineParkKind, RunOutput};
use crate::page_image::PageImage;
use crate::powerbox::{CapKind, LiveOffer, OfferPolicy, PendingLiveCall};
use crate::region::RuntimeSharedRegion;
use crate::{Engine, RunConfig};

/// Returns `true` when `lo`'s target domain has already permanently ended or closed its
/// `ServeQueue` (Invariant #5: death is permanent revocation; calls return `-EBADF` forever).
#[inline]
fn live_offer_is_revoked(lo: &LiveOffer) -> bool {
    lo.target.domain.terminal_exit().is_some() || lo.target.serve.is_closed()
}

#[inline]
pub(crate) fn offer_policy_to_u8(p: OfferPolicy) -> u8 {
    match p {
        OfferPolicy::Single => OFFER_POLICY_SINGLE,
        OfferPolicy::Threaded => OFFER_POLICY_THREADED,
    }
}

#[inline]
pub(crate) fn offer_policy_from_u8(b: u8) -> Result<OfferPolicy, RuntimeSnapshotError> {
    match b {
        OFFER_POLICY_SINGLE => Ok(OfferPolicy::Single),
        OFFER_POLICY_THREADED => Ok(OfferPolicy::Threaded),
        _ => Err(RuntimeSnapshotError::Malformed("bad passive offer policy")),
    }
}

/// Globally unique domain identity across distinct `Runtime` instances (`#3373`): two separate
/// `Runtime`s both allocate `DomainId(0)` for their roots, so `(runtime_ptr, domain_id)` prevents
/// an external `LiveOffer` targeting another runtime's root from colliding with `Cut` index 0.
pub(crate) type WorldKey = (usize, DomainId);

#[inline]
pub(crate) fn world_key(w: &DomainWorld) -> WorldKey {
    (Arc::as_ptr(&w.runtime) as usize, w.domain.id)
}

/// Options governing cut validation (`#3548`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CutValidateOptions {
    /// When `true`, `SharedRegion`s held outside the snapshot cut (or with `outside_writers()`)
    /// are recorded in [`CutPlan::revoked_region_ids`] instead of refusing the cut: their handles
    /// thaw as spent (`-EBADF`) and their mapped VA pages serialize as `PageSnapState::Unmapped`.
    /// (`self.svc_notify` on an external region still fails closed.)
    pub revoke_external_regions: bool,
}

/// Deterministic cut-wide index map produced by [`validate_durable_cut_with_options`]
/// and consumed by [`capture_domain_artifact`] (`#3373`, `#3375`, `#3548`).
pub(crate) struct CutPlan {
    /// Deterministic cut-wide domain index map:
    /// - `0..active_count`: root + live detached children + fork twins in DFS pre-order;
    /// - `active_count..`: exclusive cut-internal passive domains in first-encounter order.
    pub domain_indices: HashMap<WorldKey, u32>,
    /// Exclusive cut-internal passive domains `(world, policy)` in deterministic first-encounter
    /// order, matching `RuntimeArtifact::passive_domains`.
    pub passive_domains: Vec<(Arc<DomainWorld>, OfferPolicy)>,
    /// Cut-external `SharedRegion` ids revoked at the cut boundary (`#3548`).
    pub revoked_region_ids: HashSet<u64>,
    /// Compacted, topologically sorted budget snapshots (`0..K`, `#2391`).
    pub budget_snaps: Vec<BudgetNodeSnap>,
    /// Mapping from live generational [`BudgetId`]s to dense `0..K` snapshot IDs (`#2391`).
    pub budget_remap: HashMap<BudgetId, BudgetId>,
}

impl CutPlan {
    #[inline]
    pub(crate) fn remap_budget(&self, id: BudgetId) -> u32 {
        self.budget_remap
            .get(&id)
            .copied()
            .unwrap_or(BudgetId::ROOT)
            .0
    }
}

/// Canonical 32-byte digest of a verified [`Module`], bound into durable snapshot artifacts so
/// thaw fails closed on any module mismatch.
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

// ---- Uniform sparse `PageMap` snapshot & restore (`#2628`, `#3317`) ----------------------------

/// Snapshot any [`GuestMem`] (`BytecodeMem` or `KernelMemory`) at canonical 4 KiB granularity via
/// [`PageImage`], preserving grown extent, `ReadWrite` (zero-elided), `ReadOnly`, `Unmapped`, and
/// `Backed` `SharedRegion` pages (`#2628`).
pub fn snapshot_guest_mem(mem: &dyn GuestMem, backed: &[BackedMapping]) -> (u64, Vec<PageSnap>) {
    let img = PageImage::capture_guest_mem(mem, backed);
    (img.mapped_bytes(), img.to_page_snaps())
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
    let img = PageImage::from_page_snaps(mapped_bytes, pages)?;
    img.restore_guest_mem_with_regions(mem, regions, live_regions)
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

/// Re-root a captured child [`RuntimeArtifact`]'s `BudgetTree` so `root_budget` becomes node `0`
/// (with `parent: None`) and only `root_budget`'s subtree is retained, remapping every
/// `DurableHandleKind::Budget` and `DetachedChildSnap::budget_id` recursively (`#3548`,
/// Invariants #3, #12, #13).
pub(crate) fn reroot_artifact_budgets(art: &mut RuntimeArtifact, root_budget: BudgetId) {
    let old_root = root_budget.0;
    let by_id: HashMap<u32, &BudgetNodeSnap> = art.budgets.iter().map(|n| (n.id, n)).collect();
    if !by_id.contains_key(&old_root) {
        art.budgets.clear();
        return;
    }
    let mut children_of: HashMap<u32, Vec<u32>> = HashMap::new();
    for n in &art.budgets {
        if let Some(p) = n.parent {
            children_of.entry(p).or_default().push(n.id);
        }
    }
    for kids in children_of.values_mut() {
        kids.sort_unstable();
    }
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut queue = std::collections::VecDeque::new();
    let mut new_nodes = Vec::new();
    remap.insert(old_root, 0);
    queue.push_back(old_root);
    while let Some(old_id) = queue.pop_front() {
        let new_id = remap[&old_id];
        let src = by_id[&old_id];
        let new_parent = if old_id == old_root {
            None
        } else {
            src.parent.and_then(|p| remap.get(&p).copied())
        };
        let mut cloned = src.clone();
        cloned.id = new_id;
        cloned.parent = new_parent;
        new_nodes.push(cloned);
        if let Some(kids) = children_of.get(&old_id) {
            for &kid in kids {
                if let std::collections::hash_map::Entry::Vacant(e) = remap.entry(kid) {
                    let next_id = new_nodes.len() as u32 + queue.len() as u32;
                    e.insert(next_id);
                    queue.push_back(kid);
                }
            }
        }
    }
    art.budgets = new_nodes;

    fn remap_art(a: &mut RuntimeArtifact, remap: &HashMap<u32, u32>) {
        a.handles.retain_mut(|h| match &mut h.kind {
            DurableHandleKind::Budget { budget_id } => {
                if let Some(&new_id) = remap.get(budget_id) {
                    *budget_id = new_id;
                    true
                } else {
                    false
                }
            }
            _ => true,
        });
        for ch in &mut a.detached_children {
            if let Some(&new_id) = remap.get(&ch.budget_id) {
                ch.budget_id = new_id;
            }
            if let Some(ref mut sub) = ch.artifact {
                remap_art(sub, remap);
            }
        }
        for tw in &mut a.twins {
            remap_art(&mut tw.artifact, remap);
        }
        for pd in &mut a.passive_domains {
            remap_art(&mut pd.artifact, remap);
        }
    }
    remap_art(art, &remap);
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
/// - refuses non-durable handles (`Attester`, un-attested `Code`, `HostObj`,
///   unnamed external offers, live `svc_notify`);
/// - refuses un-drained external or in-flight cut-internal offer RPCs;
/// - refuses if any `SharedRegion` in the cut has `outside_writers()` (`OutsideWriters`);
/// - refuses if any `SharedRegion` or `Pipe` in the cut has an external `Arc` holder outside the
///   cut (`HolderOutsideCut`, Invariant 14 R4).
pub fn validate_durable_cut(world: &DomainWorld) -> Result<(), RuntimeSnapshotError> {
    let _ = validate_durable_cut_with_internal_powerboxes(world, &[])?;
    Ok(())
}

/// Like [`validate_durable_cut`], additionally crediting read-only internal [`Powerbox`] copies
/// (such as [`crate::debug::RuntimeDebugSession`]'s internal checkpoint ladder) that hold cloned
/// `Arc` references to cut-local `SharedRegion`/`PipeEnd`/`LiveOffer` handles without
/// exposing them outside the session, and returning the deterministic [`CutPlan`].
pub(crate) fn validate_durable_cut_with_internal_powerboxes(
    world: &DomainWorld,
    extra_pbs: &[&crate::powerbox::Powerbox],
) -> Result<CutPlan, RuntimeSnapshotError> {
    validate_durable_cut_with_options(world, extra_pbs, CutValidateOptions::default())
}

pub(crate) fn validate_durable_cut_with_options(
    world: &DomainWorld,
    extra_pbs: &[&crate::powerbox::Powerbox],
    opts: CutValidateOptions,
) -> Result<CutPlan, RuntimeSnapshotError> {
    // Pass 1: enumerate the exact DFS pre-order of live active domains in `Cut` (root = 0),
    // matching `DomainWorld::capture_world_artifact_with_frames` 1-to-1.
    let mut domain_indices: HashMap<WorldKey, u32> = HashMap::new();
    let mut child_worlds: Vec<Arc<DomainWorld>> = Vec::new();
    let mut visited: HashSet<WorldKey> = HashSet::new();

    fn collect_dfs(
        w: &DomainWorld,
        visited: &mut HashSet<WorldKey>,
        domain_indices: &mut HashMap<WorldKey, u32>,
        out: &mut Vec<Arc<DomainWorld>>,
    ) {
        let idx = domain_indices.len() as u32;
        domain_indices.insert(world_key(w), idx);
        for ch in w.ordered_live_cut_children() {
            if visited.insert(world_key(&ch)) {
                out.push(Arc::clone(&ch));
                collect_dfs(&ch, visited, domain_indices, out);
            }
        }
    }

    visited.insert(world_key(world));
    collect_dfs(world, &mut visited, &mut domain_indices, &mut child_worlds);

    let mut regions: BTreeMap<u64, (Arc<RuntimeSharedRegion>, usize)> = BTreeMap::new();
    let mut svc_notify_regions: HashSet<u64> = HashSet::new();
    let mut unowned_backed_regions: HashSet<u64> = HashSet::new();
    let mut pipes: BTreeMap<u64, (Arc<crate::region::PipeState>, usize)> = BTreeMap::new();
    // Passive domains referenced by cut `LiveOffer` handles or `PendingPassiveCall`s:
    // keyed by `WorldKey` -> `(world, policy, cut_world_refs, all_handles_named)`.
    let mut passive_worlds: HashMap<WorldKey, (Arc<DomainWorld>, OfferPolicy, usize, bool)> =
        HashMap::new();
    let mut passive_order: Vec<WorldKey> = Vec::new();
    // Unique `Arc<LiveOffer>` instances targeting passive domains:
    // keyed by `Arc::as_ptr(lo) as usize` -> `(lo, target_wk, cut_lo_refs)`.
    // Each unique `LiveOffer` owns exactly one `Arc<DomainWorld>` on its target; crediting
    // `cut_world_refs` once per unique `LiveOffer` and checking `Arc::strong_count(lo)` per
    // `LiveOffer` handles both cloned handles and distinct handles targeting the same passive
    // domain accurately (`#3375`).
    let mut passive_lo_refs: HashMap<usize, (Arc<LiveOffer>, WorldKey, usize)> = HashMap::new();
    let mut seen_msg_bindings: HashSet<usize> = HashSet::new();

    #[allow(clippy::type_complexity)]
    let inspect_world = |w: &DomainWorld,
                         is_passive_inner: bool,
                         regs: &mut BTreeMap<u64, (Arc<RuntimeSharedRegion>, usize)>,
                         svc_regs: &mut HashSet<u64>,
                         unowned_backed: &mut HashSet<u64>,
                         pipe_map: &mut BTreeMap<u64, (Arc<crate::region::PipeState>, usize)>,
                         pw_map: &mut HashMap<
        WorldKey,
        (Arc<DomainWorld>, OfferPolicy, usize, bool),
    >,
                         pw_order: &mut Vec<WorldKey>,
                         lo_map: &mut HashMap<usize, (Arc<LiveOffer>, WorldKey, usize)>,
                         msg_bindings: &mut HashSet<usize>|
     -> Result<(), RuntimeSnapshotError> {
        w.check_host_caps_durable()
            .map_err(RuntimeSnapshotError::NonDurable)?;
        let w_rt = Arc::as_ptr(&w.runtime) as usize;
        // Cut-internal `self.svc_notify` doorbell (`#3374`): allowed when backed by a
        // cut-internal, non-sealed `RegionPostNotifier` whose `SharedRegion` has no outside
        // writers; external or opaque hooks still fail closed.
        if w.serve.has_notifier() {
            if is_passive_inner {
                return Err(RuntimeSnapshotError::NonDurable(
                    "live svc_notify hook inside passive domain",
                ));
            }
            let post_guard = w.svc_notify_post.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref notifier) = *post_guard else {
                return Err(RuntimeSnapshotError::NonDurable("live svc_notify hook"));
            };
            if notifier.region.outside_writers() {
                return Err(RuntimeSnapshotError::NonDurable(
                    "SharedRegion has outside writers",
                ));
            }
            if notifier.region.is_write_sealed() {
                return Err(RuntimeSnapshotError::NonDurable(
                    "svc_notify on sealed region",
                ));
            }
            // `w.svc_notify_post` and `w.serve` share the single `Arc<RegionPostNotifier>`
            // which owns one `Arc<RuntimeSharedRegion>`.
            let rid = notifier.region.region_id();
            svc_regs.insert(rid);
            let e = regs
                .entry(rid)
                .or_insert_with(|| (Arc::clone(&notifier.region), 0));
            e.1 += 1;
        }
        // Cut-internal `self.fiber_notify` doorbell (`#2497`): same R4 closure rule as `svc_notify`.
        {
            let post_guard = w
                .fiber_notify_post
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ref notifier) = *post_guard {
                if is_passive_inner {
                    return Err(RuntimeSnapshotError::NonDurable(
                        "live fiber_notify hook inside passive domain",
                    ));
                }
                if notifier.region.outside_writers() {
                    return Err(RuntimeSnapshotError::NonDurable(
                        "SharedRegion has outside writers",
                    ));
                }
                if notifier.region.is_write_sealed() {
                    return Err(RuntimeSnapshotError::NonDurable(
                        "fiber_notify on sealed region",
                    ));
                }
                // `w.fiber_notify_post` and `w.domain` share the single `Arc<RegionPostNotifier>`
                // which owns one `Arc<RuntimeSharedRegion>`.
                let e = regs
                    .entry(notifier.region.region_id())
                    .or_insert_with(|| (Arc::clone(&notifier.region), 0));
                e.1 += 1;
            }
        }
        // Check caller-side `pending_live_calls`: cut-internal `AwaitingReply` with a live
        // `ServeQueue` `CallId` is durable (`#3374`); external targets, held-domain deferred
        // calls, and fork-twin handoffs/reaps fail closed.
        {
            let pending = w
                .pending_live_calls
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if is_passive_inner && !pending.is_empty() {
                return Err(RuntimeSnapshotError::NonDurable(
                    "in-flight Offer call inside passive domain",
                ));
            }
            for plc in pending.values() {
                match plc {
                    PendingLiveCall::AwaitingReply {
                        target_world,
                        call_id,
                        reply_slot,
                        ..
                    } => {
                        if !domain_indices.contains_key(&world_key(target_world)) {
                            return Err(RuntimeSnapshotError::NonDurable(
                                "in-flight external Offer call did not drain",
                            ));
                        }
                        if call_id.0 == 0 {
                            return Err(RuntimeSnapshotError::NonDurable(
                                "in-flight held-domain Offer call",
                            ));
                        }
                        if matches!(
                            reply_slot.take(),
                            Some(SvcReply::CloneCaller { .. } | SvcReply::WaitTwin { .. })
                        ) {
                            return Err(RuntimeSnapshotError::NonDurable(
                                "in-flight fork twin handoff",
                            ));
                        }
                    }
                    PendingLiveCall::WaitingTwin { .. } => {
                        return Err(RuntimeSnapshotError::NonDurable("in-flight fork twin reap"));
                    }
                }
            }
        }
        // Check server-side `active_serve_reqs`: cut-internal callers are durable (`#3374`);
        // external callers fail closed.
        {
            let active = w
                .active_serve_reqs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if is_passive_inner && !active.is_empty() {
                return Err(RuntimeSnapshotError::NonDurable(
                    "in-flight Offer call inside passive domain",
                ));
            }
            for req in active.values() {
                if !req.replied {
                    if let Some(cid) = req.caller_domain {
                        if !domain_indices.contains_key(&(w_rt, cid)) {
                            return Err(RuntimeSnapshotError::NonDurable(
                                "in-flight external Offer call did not drain",
                            ));
                        }
                    }
                }
            }
        }
        if let Some((pager_world, _)) = w.pager_target() {
            if is_passive_inner {
                return Err(RuntimeSnapshotError::NonDurable(
                    "demand pager attached to passive domain",
                ));
            }
            if !domain_indices.contains_key(&world_key(&pager_world)) {
                return Err(RuntimeSnapshotError::NonDurable(
                    "demand-paged child pager outside cut",
                ));
            }
        }
        // Check `ServeQueue` in-flight & unread queued requests: cut-internal RPCs are durable
        // (`#3374`); external, cross-runtime, and demand-pager requests fail closed.
        {
            let (has_page_sink, in_flight) = w.serve.in_flight_summary();
            if has_page_sink {
                return Err(RuntimeSnapshotError::NonDurable(
                    "in-flight demand-pager fault in ServeQueue",
                ));
            }
            if is_passive_inner && !in_flight.is_empty() {
                return Err(RuntimeSnapshotError::NonDurable(
                    "in-flight Offer call inside passive domain",
                ));
            }
            for (_, caller_dom, is_cross_runtime) in in_flight {
                if is_cross_runtime {
                    return Err(RuntimeSnapshotError::NonDurable(
                        "in-flight cross-runtime Offer call",
                    ));
                }
                if let Some(cid) = caller_dom {
                    if !domain_indices.contains_key(&(w_rt, cid)) {
                        return Err(RuntimeSnapshotError::NonDurable(
                            "in-flight external Offer call did not drain",
                        ));
                    }
                }
            }
            let queued = w.serve.snapshot_queued();
            if is_passive_inner && !queued.is_empty() {
                return Err(RuntimeSnapshotError::NonDurable(
                    "queued Offer call inside passive domain",
                ));
            }
            for q in queued {
                if q.has_page_sink {
                    return Err(RuntimeSnapshotError::NonDurable(
                        "queued demand-pager fault in ServeQueue",
                    ));
                }
                if q.is_cross_runtime {
                    return Err(RuntimeSnapshotError::NonDurable(
                        "in-flight cross-runtime Offer call",
                    ));
                }
                if let Some(cid) = q.caller_domain {
                    if !domain_indices.contains_key(&(w_rt, cid)) {
                        return Err(RuntimeSnapshotError::NonDurable(
                            "in-flight external Offer call did not drain",
                        ));
                    }
                }
            }
        }
        // Credit cut-internal `PendingPassiveCall` `Arc<DomainWorld>` references so Pass 4
        // accurately classifies exclusive passive domains; Pass 4b verifies every parked
        // passive call targets an exclusive cut-internal passive domain (`#3374`, `#3375`).
        {
            let pa_map = w.pending_passive.lock().unwrap_or_else(|e| e.into_inner());
            if is_passive_inner && !pa_map.is_empty() {
                return Err(RuntimeSnapshotError::NonDurable(
                    "nested parked passive offer inside passive domain",
                ));
            }
            for pa in pa_map.values() {
                let Some(passive) = pa.target.passive.get() else {
                    return Err(RuntimeSnapshotError::NonDurable(
                        "pending passive call targets non-passive domain",
                    ));
                };
                let wk = world_key(&pa.target);
                let rec = pw_map.entry(wk).or_insert_with(|| {
                    pw_order.push(wk);
                    (Arc::clone(&pa.target), passive.policy, 0, true)
                });
                rec.2 += 1;
            }
        }

        let pb = w.powerbox.lock_read();
        for (_, entry) in pb.caps.live() {
            match &entry.kind {
                CapKind::ModuleLoader => {}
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
                CapKind::PureOffer(_) => {
                    if entry.label.as_deref().is_none_or(str::is_empty) {
                        return Err(RuntimeSnapshotError::NonDurable(
                            "unnamed external Offer handle",
                        ));
                    }
                }
                CapKind::LiveOffer(lo) => {
                    if live_offer_is_revoked(lo) {
                        // Permanently dead/trapped target returns `-EBADF` forever
                        // (Invariant #5); serializes as `DurableHandleKind::RevokedOffer`.
                    } else if let Some(passive) = lo.target.passive.get() {
                        if is_passive_inner {
                            return Err(RuntimeSnapshotError::NonDurable(
                                "nested passive LiveOffer inside passive domain",
                            ));
                        }
                        let wk = world_key(&lo.target);
                        let named = entry.label.as_deref().is_some_and(|s| !s.is_empty());
                        let pw = pw_map.entry(wk).or_insert_with(|| {
                            pw_order.push(wk);
                            (Arc::clone(&lo.target), passive.policy, 0, true)
                        });
                        pw.3 &= named;
                        let lo_ptr = Arc::as_ptr(lo) as usize;
                        match lo_map.get_mut(&lo_ptr) {
                            Some(rec) => rec.2 += 1,
                            None => {
                                lo_map.insert(lo_ptr, (Arc::clone(lo), wk, 1));
                                pw.2 += 1;
                            }
                        }
                    } else if !domain_indices.contains_key(&world_key(&lo.target))
                        && entry.label.as_deref().is_none_or(str::is_empty)
                    {
                        return Err(RuntimeSnapshotError::NonDurable(
                            "unnamed external Offer handle",
                        ));
                    }
                }
                CapKind::RevokedOffer(_) => {}
                CapKind::Host { type_id, msg, .. } => {
                    if temen_ir::is_non_builtin_iface(*type_id)
                        && entry.label.as_deref().is_none_or(str::is_empty)
                    {
                        return Err(RuntimeSnapshotError::NonDurable(
                            "unnamed host capability handle",
                        ));
                    }
                    // Universal B (`#3568`): each unique `HostMsgBinding` owns two internal `Arc`s
                    // to its companion `RuntimeSharedRegion` (`binding.region` + `binding.handler`).
                    if let Some(b) = msg {
                        if msg_bindings.insert(Arc::as_ptr(b) as usize) {
                            let e = regs
                                .entry(b.region.region_id())
                                .or_insert_with(|| (Arc::clone(&b.region), 0));
                            e.1 += 2;
                        }
                    }
                }
                CapKind::HostObj(_) => {
                    return Err(RuntimeSnapshotError::NonDurable(
                        "live host capability object handle",
                    ));
                }
                CapKind::PipeEnd(end) => {
                    let p = end.pipe();
                    let e = pipe_map.entry(p.id).or_insert_with(|| (Arc::clone(p), 0));
                    e.1 += 1;
                }
                CapKind::SharedRegion { region: r, .. } | CapKind::RegionPost { region: r, .. } => {
                    if r.outside_writers() && !opts.revoke_external_regions {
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
                } else if opts.revoke_external_regions {
                    unowned_backed.insert(run.region_id);
                }
            }
        }
        Ok(())
    };

    // Pass 2: inspect root + all live active descendant domains in DFS pre-order.
    inspect_world(
        world,
        false,
        &mut regions,
        &mut svc_notify_regions,
        &mut unowned_backed_regions,
        &mut pipes,
        &mut passive_worlds,
        &mut passive_order,
        &mut passive_lo_refs,
        &mut seen_msg_bindings,
    )?;
    for ch in &child_worlds {
        inspect_world(
            ch,
            false,
            &mut regions,
            &mut svc_notify_regions,
            &mut unowned_backed_regions,
            &mut pipes,
            &mut passive_worlds,
            &mut passive_order,
            &mut passive_lo_refs,
            &mut seen_msg_bindings,
        )?;
    }

    // Pass 3: credit internal checkpoint Powerboxes (`RuntimeDebugSession`).
    for extra_pb in extra_pbs {
        for (_, entry) in extra_pb.caps.live() {
            match &entry.kind {
                CapKind::SharedRegion { region: r, .. } | CapKind::RegionPost { region: r, .. } => {
                    if let Some(e) = regions.get_mut(&r.region_id()) {
                        e.1 += 1;
                    }
                }
                CapKind::Host { msg: Some(b), .. } => {
                    if seen_msg_bindings.insert(Arc::as_ptr(b) as usize) {
                        if let Some(e) = regions.get_mut(&b.region.region_id()) {
                            e.1 += 2;
                        }
                    }
                }
                CapKind::PipeEnd(end) => {
                    if let Some(e) = pipes.get_mut(&end.pipe().id) {
                        e.1 += 1;
                    }
                }
                CapKind::LiveOffer(lo)
                    if !live_offer_is_revoked(lo) && lo.target.passive.get().is_some() =>
                {
                    let wk = world_key(&lo.target);
                    if let Some(pw) = passive_worlds.get_mut(&wk) {
                        let lo_ptr = Arc::as_ptr(lo) as usize;
                        match passive_lo_refs.get_mut(&lo_ptr) {
                            Some(rec) => rec.2 += 1,
                            None => {
                                passive_lo_refs.insert(lo_ptr, (Arc::clone(lo), wk, 1));
                                pw.2 += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Pass 4: classify passive domains as exclusive (Cut-Internal, appended to `domain_indices`
    // at `active_count..`) vs shared (Cut-External, serialized as `ExternalOffer`).
    let mut shared_outside_lo: HashSet<WorldKey> = HashSet::new();
    for (lo, wk, cut_lo_refs) in passive_lo_refs.values() {
        // `+ 1` accounts for our own temporary `Arc` stored inside `passive_lo_refs`.
        if Arc::strong_count(lo) > *cut_lo_refs + 1 {
            shared_outside_lo.insert(*wk);
        }
    }

    let mut passive_domains = Vec::new();
    let mut exclusive_passive_keys: HashSet<WorldKey> = HashSet::new();
    for wk in passive_order {
        let (pw_world, policy, cut_world_refs, all_named) = &passive_worlds[&wk];
        // `+ 1` accounts for our own temporary `Arc` stored inside `passive_worlds`.
        let is_exclusive =
            !shared_outside_lo.contains(&wk) && Arc::strong_count(pw_world) <= *cut_world_refs + 1;
        if is_exclusive {
            // Exclusive to `Cut` — verify its inner idle passive `DomainWorld` is durable & closed.
            if pw_world
                .passive
                .get()
                .is_some_and(|p| p.busy.load(std::sync::atomic::Ordering::Acquire))
            {
                return Err(RuntimeSnapshotError::NonDurable(
                    "in-flight passive LiveOffer call",
                ));
            }
            if !pw_world.ordered_live_cut_children().is_empty() {
                return Err(RuntimeSnapshotError::NonDurable(
                    "passive domain owns live child domains",
                ));
            }
            inspect_world(
                pw_world,
                true,
                &mut regions,
                &mut svc_notify_regions,
                &mut unowned_backed_regions,
                &mut pipes,
                &mut HashMap::new(),
                &mut Vec::new(),
                &mut HashMap::new(),
                &mut seen_msg_bindings,
            )?;
            exclusive_passive_keys.insert(wk);
            passive_domains.push((Arc::clone(pw_world), *policy));
        } else if !*all_named {
            // Shared outside `Cut` -> serialized as `ExternalOffer`, which requires a grant name.
            return Err(RuntimeSnapshotError::NonDurable(
                "unnamed external Offer handle",
            ));
        }
    }
    for (pw_world, _) in &passive_domains {
        let idx = domain_indices.len() as u32;
        domain_indices.insert(world_key(pw_world), idx);
    }

    // Pass 4b: verify every parked `PendingPassiveCall` in `Cut` targets an exclusive
    // cut-internal passive domain (externally shared passive domains fail closed, `#3374`).
    for w in std::iter::once(world).chain(child_worlds.iter().map(Arc::as_ref)) {
        let pa_map = w.pending_passive.lock().unwrap_or_else(|e| e.into_inner());
        for pa in pa_map.values() {
            if !exclusive_passive_keys.contains(&world_key(&pa.target)) {
                return Err(RuntimeSnapshotError::NonDurable(
                    "in-flight external passive Offer call",
                ));
            }
        }
    }

    // Pass 5: verify SharedRegion and Pipe cut-closure.
    let mut revoked_region_ids: HashSet<u64> = unowned_backed_regions;
    for (&rid, (reg, cut_refs)) in &regions {
        // `+ 1` accounts for our own temporary `Arc` stored inside `regions`.
        let held_outside = Arc::strong_count(reg) > cut_refs + 1;
        let ext_writers = reg.outside_writers();
        if held_outside || ext_writers {
            if opts.revoke_external_regions && !svc_notify_regions.contains(&rid) {
                revoked_region_ids.insert(rid);
            } else if ext_writers {
                return Err(RuntimeSnapshotError::NonDurable(
                    "SharedRegion has outside writers",
                ));
            } else {
                return Err(RuntimeSnapshotError::NonDurable(
                    "SharedRegion held outside snapshot cut",
                ));
            }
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
    let (raw_snaps, budget_remap) = world.budgets.snapshot_compacted();
    let budget_snaps = raw_snaps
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
        .collect();
    Ok(CutPlan {
        domain_indices,
        passive_domains,
        revoked_region_ids,
        budget_snaps,
        budget_remap,
    })
}

/// Register all cut-internal [`RuntimeSharedRegion`]s referenced by `world` (either from prior
/// `cut_regions`, live `SharedRegion`/`RegionPost` handles, or armed `svc_notify`/`fiber_notify`)
/// into the single cut-wide table, skipping any region ids in `revoked`.
pub(crate) fn collect_world_regions(
    world: &DomainWorld,
    cut_regions: &mut Vec<RegionSnap>,
    region_id_to_idx: &mut BTreeMap<u64, u32>,
    revoked: &HashSet<u64>,
) {
    let (prior_regions, _) = world.snapshot_cut_resources();
    for r in prior_regions {
        if revoked.contains(&r.id) {
            continue;
        }
        region_id_to_idx.entry(r.id).or_insert_with(|| {
            let idx = cut_regions.len() as u32;
            cut_regions.push(r);
            idx
        });
    }
    for post_slot in [&world.svc_notify_post, &world.fiber_notify_post] {
        if let Some(ref notifier) = *post_slot.lock().unwrap_or_else(|e| e.into_inner()) {
            let r = &notifier.region;
            if !revoked.contains(&r.region_id()) {
                region_id_to_idx.entry(r.region_id()).or_insert_with(|| {
                    let idx = cut_regions.len() as u32;
                    cut_regions.push(RegionSnap {
                        id: r.region_id(),
                        bytes: r.snapshot_bytes(),
                        sealed_write: r.is_write_sealed(),
                    });
                    idx
                });
            }
        }
    }
    let pb = world.powerbox.lock_read();
    for (_, entry) in pb.caps.live() {
        match &entry.kind {
            CapKind::SharedRegion { region: r, .. } | CapKind::RegionPost { region: r, .. } => {
                if revoked.contains(&r.region_id()) {
                    continue;
                }
                region_id_to_idx.entry(r.region_id()).or_insert_with(|| {
                    let idx = cut_regions.len() as u32;
                    cut_regions.push(RegionSnap {
                        id: r.region_id(),
                        bytes: r.snapshot_bytes(),
                        sealed_write: r.is_write_sealed(),
                    });
                    idx
                });
            }
            _ => {}
        }
    }
}

/// Capture a quiesced durable [`DomainWorld`] into a canonical [`RuntimeArtifact`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn capture_domain_artifact(
    world: &DomainWorld,
    root_tls: i64,
    threads: Vec<ThreadSnap>,
    fibers: Vec<FiberSnap>,
    serve_handlers: Vec<ServeHandlerSnap>,
    detached_children: Vec<DetachedChildSnap>,
    twins: Vec<TwinSnap>,
    context_frames: Vec<ContextFramesSnap>,
    cut_regions: &mut Vec<RegionSnap>,
    region_id_to_idx: &mut BTreeMap<u64, u32>,
    cut_plan: &CutPlan,
    is_root: bool,
) -> RuntimeArtifact {
    collect_world_regions(
        world,
        cut_regions,
        region_id_to_idx,
        &cut_plan.revoked_region_ids,
    );
    let (_, mut pipes) = world.snapshot_cut_resources();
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

    // Snapshot durable powerbox handles, indexing into the cut-wide `cut_regions` & per-domain `pipes`.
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
                    if cut_plan.revoked_region_ids.contains(&r.region_id()) {
                        DurableHandleKind::Spent
                    } else {
                        let ridx = *region_id_to_idx.entry(r.region_id()).or_insert_with(|| {
                            let idx = cut_regions.len() as u32;
                            cut_regions.push(RegionSnap {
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
                }
                CapKind::RegionPost {
                    region, off, badge, ..
                } => {
                    if cut_plan.revoked_region_ids.contains(&region.region_id()) {
                        DurableHandleKind::Spent
                    } else {
                        let ridx =
                            *region_id_to_idx
                                .entry(region.region_id())
                                .or_insert_with(|| {
                                    let idx = cut_regions.len() as u32;
                                    cut_regions.push(RegionSnap {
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
                }
                CapKind::FreezeAuthority => DurableHandleKind::FreezeAuthority,
                CapKind::Budget(bid) => DurableHandleKind::Budget {
                    budget_id: cut_plan.remap_budget(bid.id()),
                },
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
                CapKind::ModuleLoader => DurableHandleKind::ModuleLoader,
                CapKind::Code(crate::powerbox::CodeCap::Module {
                    engine: mod_eng,
                    durable_attested: true,
                    loader_minted,
                    ..
                }) => {
                    let digest = mod_eng
                        .source_module()
                        .map(module_digest)
                        .unwrap_or([0u8; 32]);
                    let module_ir = if *loader_minted {
                        mod_eng.source_module().map(encode_module)
                    } else {
                        None
                    };
                    DurableHandleKind::Module { digest, module_ir }
                }
                CapKind::Code(crate::powerbox::CodeCap::CompiledLibrary(lib)) => {
                    DurableHandleKind::CompiledLibrary {
                        digest: lib.digest(),
                    }
                }
                CapKind::Code(crate::powerbox::CodeCap::LinkedProgram(prog)) => {
                    DurableHandleKind::LinkedProgram {
                        digest: prog.digest(),
                    }
                }
                CapKind::PureOffer(po) => DurableHandleKind::ExternalOffer {
                    ops: po.ops.clone(),
                },
                CapKind::LiveOffer(lo) => {
                    if live_offer_is_revoked(lo) {
                        DurableHandleKind::RevokedOffer {
                            ops: lo.ops.clone(),
                        }
                    } else if let Some(&target_domain_idx) =
                        cut_plan.domain_indices.get(&world_key(&lo.target))
                    {
                        DurableHandleKind::LiveOffer {
                            target_domain_idx,
                            export_idx: lo.export_idx,
                            inline_self: lo.inline_self,
                        }
                    } else {
                        DurableHandleKind::ExternalOffer {
                            ops: lo.ops.clone(),
                        }
                    }
                }
                CapKind::RevokedOffer(ops) => DurableHandleKind::RevokedOffer { ops: ops.to_vec() },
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
    let mut revoked_va_pages: Vec<(u64, u64)> = Vec::new();
    if let Some(mem) = world.guest_mem_arc() {
        let snap_page = PAGE as u64;
        for run in mem.backed_runs() {
            if cut_plan.revoked_region_ids.contains(&run.region_id) {
                revoked_va_pages.push((run.win_start / snap_page, run.len / snap_page));
            } else if let Some(&ridx) = region_id_to_idx.get(&run.region_id) {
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

    let (mapped_bytes, pages, reserved_log2, va_reservations) = match world.guest_mem_arc() {
        Some(mem) => {
            let (m, mut p) = snapshot_guest_mem(mem.as_ref(), &backed);
            if !revoked_va_pages.is_empty() {
                let mut page_map: BTreeMap<u64, PageSnap> =
                    p.into_iter().map(|ps| (ps.page_idx, ps)).collect();
                for (start_pg, num_pg) in revoked_va_pages {
                    for pg in start_pg..start_pg.saturating_add(num_pg) {
                        page_map.insert(
                            pg,
                            PageSnap {
                                page_idx: pg,
                                state: temen_snapshot::runtime::PageSnapState::Unmapped,
                            },
                        );
                    }
                }
                p = page_map.into_values().collect();
            }
            let res_log2 = mem.reserved_size().trailing_zeros() as u8;
            let res: Vec<temen_snapshot::runtime::VaReservationSnap> = mem
                .va_reservations()
                .into_iter()
                .map(|r| temen_snapshot::runtime::VaReservationSnap {
                    start: r.start,
                    len: r.len,
                })
                .collect();
            (m, p, res_log2, res)
        }
        None => (0, Vec::new(), 0, Vec::new()),
    };
    let budgets = if is_root {
        cut_plan.budget_snaps.clone()
    } else {
        Vec::new()
    };
    let mut host_caps = if is_root {
        world.snapshot_all_host_caps()
    } else {
        Vec::new()
    };
    host_caps.sort_by(|a, b| a.0.cmp(&b.0));

    let root_digest = world
        .module_digest
        .or_else(|| world.image().engine.source_module().map(module_digest))
        .unwrap_or([0u8; 32]);
    let passive_domains = if is_root && !cut_plan.passive_domains.is_empty() {
        let mut snaps = Vec::with_capacity(cut_plan.passive_domains.len());
        for (pw_world, policy) in &cut_plan.passive_domains {
            let pd_art = capture_domain_artifact(
                pw_world,
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                cut_regions,
                region_id_to_idx,
                cut_plan,
                false,
            );
            let module_ir = if pd_art.module_digest != root_digest {
                pw_world.image().engine.source_module().map(encode_module)
            } else {
                None
            };
            snaps.push(PassiveDomainSnap {
                policy: offer_policy_to_u8(*policy),
                artifact: Box::new(pd_art),
                module_ir,
            });
        }
        snaps
    } else {
        Vec::new()
    };

    // Capture cut-internal `self.svc_notify` doorbell, unread queued `ServeQueue` requests,
    // caller-side `PendingLiveCall` links, and parked `PendingPassiveCall` frames (`#3374`, `#3375`).
    let svc_notify = world
        .svc_notify_post
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|notifier| {
            region_id_to_idx
                .get(&notifier.region.region_id())
                .map(|&region_idx| SvcNotifySnap {
                    region_idx,
                    off: notifier.off,
                    badge: notifier.badge,
                })
        });
    let fiber_notify = world
        .fiber_notify_post
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|notifier| {
            region_id_to_idx
                .get(&notifier.region.region_id())
                .map(|&region_idx| SvcNotifySnap {
                    region_idx,
                    off: notifier.off,
                    badge: notifier.badge,
                })
        });

    let w_rt = Arc::as_ptr(&world.runtime) as usize;
    let pending_svc_reqs: Vec<PendingSvcReqSnap> = world
        .serve
        .snapshot_queued()
        .into_iter()
        .map(|q| PendingSvcReqSnap {
            call_id: q.call_id.0,
            export_idx: q.export_idx,
            op: q.op,
            args: q.args,
            caller_domain_idx: q
                .caller_domain
                .and_then(|cid| cut_plan.domain_indices.get(&(w_rt, cid)).copied()),
        })
        .collect();

    let mut pending_calls: Vec<PendingLiveCallSnap> = {
        let pending = world
            .pending_live_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(pending.len());
        for (&ctx, plc) in pending.iter() {
            if let PendingLiveCall::AwaitingReply {
                target_world,
                call_id,
                reply_slot,
                ..
            } = plc
            {
                let Some(ctx_kind) = world.ctx_to_frames_kind(ctx) else {
                    continue;
                };
                let Some(&target_domain_idx) =
                    cut_plan.domain_indices.get(&world_key(target_world))
                else {
                    continue;
                };
                let settled_reply = match reply_slot.take() {
                    None => None,
                    Some(SvcReply::Ok(vals)) => Some(SettledSvcReplySnap::Ok(vals)),
                    Some(SvcReply::Err(e)) => Some(SettledSvcReplySnap::Err(e)),
                    Some(SvcReply::Trapped(t)) => Some(SettledSvcReplySnap::Trapped(t.code())),
                    Some(SvcReply::CloneCaller { .. } | SvcReply::WaitTwin { .. }) => continue,
                };
                out.push(PendingLiveCallSnap {
                    ctx_kind,
                    target_domain_idx,
                    call_id: call_id.0,
                    settled_reply,
                });
            }
        }
        out
    };
    pending_calls.sort_by_key(|pc| pc.ctx_kind);

    let mut pending_passive: Vec<PendingPassiveCallSnap> = {
        let pa_map = world
            .pending_passive
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(pa_map.len());
        for (&ctx, pa) in pa_map.iter() {
            let Some(caller_ctx_kind) = world.ctx_to_frames_kind(ctx) else {
                continue;
            };
            let Some(&target_domain_idx) = cut_plan.domain_indices.get(&world_key(&pa.target))
            else {
                continue;
            };
            let mut exec_clone = pa.exec.clone();
            if matches!(pa.park_kind, InlineParkKind::Futex) {
                exec_clone.rewind_for_reexec();
            }
            let img = pa.target.image();
            if let Some(code) = img.thaw_bytecode_code() {
                if let Ok(frames) = exec_clone.capture_frames(code, ContextFramesKind::Root) {
                    out.push(PendingPassiveCallSnap {
                        caller_ctx_kind,
                        target_domain_idx,
                        frames,
                    });
                }
            }
        }
        out
    };
    pending_passive.sort_by_key(|pa| pa.caller_ctx_kind);

    // Clone `cut_regions` AFTER capturing `passive_domains` so any regions referenced by
    // exclusive passive domains are included in the root `TAG_REGIONS` table!
    let regions = if is_root {
        cut_regions.clone()
    } else {
        Vec::new()
    };
    RuntimeArtifact {
        module_digest: root_digest,
        reserved_log2,
        mapped_bytes,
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
        host_caps,
        context_frames,
        delta_base: None,
        passive_domains,
        svc_notify,
        pending_svc_reqs,
        pending_calls,
        pending_passive,
        va_reservations,
        fiber_notify,
        demand_pager: world.pager_target().and_then(|(_, pager_export)| {
            let demand_limit = world.demand_limit();
            (demand_limit > 0).then_some(temen_snapshot::runtime::DemandPagerSnap {
                pager_export,
                demand_limit,
            })
        }),
    }
}

/// Encode a captured [`RuntimeArtifact`] into canonical `FORMAT_VERSION = 62` bytes.
pub(crate) fn encode_captured(art: &RuntimeArtifact) -> Vec<u8> {
    encode_runtime_artifact(art)
}

/// Cut-wide resource totals derived purely from an untrusted [`RuntimeArtifact`]'s contents,
/// independent of any self-reported `used_*` counters in `TAG_BUDGETS` (`#3149`, `#3160`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CutAccount {
    /// Minimum root `mem` usage: root window growth past declared size + live nested windows +
    /// animated provider windows + cut `SharedRegion` bytes + pipe capacities (`p.cap`) + live
    /// fibers (`FIBER_STACK` each).
    pub min_root_mem: u64,
    /// Minimum root `tasks` usage: root task (1) + live threads + live nested domains & threads.
    pub min_root_tasks: u64,
}

/// Walk the entire snapshot cut (root + recursive detached children + fork twins + animated
/// providers) and sum every memory-bearing and task-bearing object that thaw will rebuild, without
/// trusting `TAG_BUDGETS` `used_*` counters (`#3034`, `#3149`, `#3160`, `#3373`).
pub(crate) fn account_snapshot_cut(
    art: &RuntimeArtifact,
    root_declared_bytes: u64,
) -> Result<CutAccount, RuntimeSnapshotError> {
    fn walk(
        art: &RuntimeArtifact,
        depth: usize,
        root_declared_bytes: u64,
        count_domain_task: bool,
        seen_regions: &mut HashSet<u64>,
        seen_pipes: &mut HashSet<u64>,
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
        // growth past declared size and every nested domain's / animated provider's full window
        // are charged to `mem`.
        let win_charge = if depth == 0 {
            art.mapped_bytes.saturating_sub(root_declared_bytes)
        } else {
            art.mapped_bytes
        };
        add_mem(acc, win_charge)?;

        // Every active domain in the cut carries 1 main task plus 1 per live (uncompleted) thread;
        // idle `AnimatedProvider`s carry 0 active tasks.
        if count_domain_task {
            add_tasks(acc, 1)?;
        }
        let live_threads = art.threads.iter().filter(|t| t.completed.is_none()).count() as u64;
        add_tasks(acc, live_threads)?;

        // Every live fiber holds `FIBER_STACK` bytes of `mem` (`#2112`, `#3160`).
        let fiber_mem = (art.fibers.len() as u64)
            .checked_mul(temen_ir::FIBER_STACK)
            .ok_or(RuntimeSnapshotError::BudgetRefused(
                "cut fiber mem overflow",
            ))?;
        add_mem(acc, fiber_mem)?;

        // Cut-internal SharedRegions (deduplicated across parent/child/twin by non-zero id).
        for r in &art.regions {
            if r.id == 0 || seen_regions.insert(r.id) {
                add_mem(acc, r.bytes.len() as u64)?;
            }
        }

        // Pipes are charged their worst-case FIFO capacity (`p.cap`), never just `buffered.len()`
        // (`#3160` — prevents a 0-buffered `cap = 4 GiB` pipe from bypassing the memory ceiling),
        // deduplicated across parent/child/twin by non-zero id.
        for p in &art.pipes {
            if p.id == 0 || seen_pipes.insert(p.id) {
                add_mem(acc, u64::from(p.cap))?;
            }
        }

        for ch in &art.detached_children {
            if let Some(ref child_art) = ch.artifact {
                walk(
                    child_art,
                    depth + 1,
                    root_declared_bytes,
                    true,
                    seen_regions,
                    seen_pipes,
                    acc,
                )?;
            }
        }
        for tw in &art.twins {
            walk(
                &tw.artifact,
                depth + 1,
                root_declared_bytes,
                true,
                seen_regions,
                seen_pipes,
                acc,
            )?;
        }
        for pd in &art.passive_domains {
            walk(
                &pd.artifact,
                depth + 1,
                root_declared_bytes,
                false,
                seen_regions,
                seen_pipes,
                acc,
            )?;
        }
        Ok(())
    }

    let mut acc = CutAccount {
        min_root_mem: 0,
        min_root_tasks: 0,
    };
    let mut seen_regions = HashSet::new();
    let mut seen_pipes = HashSet::new();
    walk(
        art,
        0,
        root_declared_bytes,
        true,
        &mut seen_regions,
        &mut seen_pipes,
        &mut acc,
    )?;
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

fn check_thaw_engine_compat(
    engine: &Engine,
    art: &RuntimeArtifact,
) -> Result<(), RuntimeSnapshotError> {
    if art.has_frames() {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Engine::Cranelift(ref compiled) = engine {
            if compiled.source_module.is_none() {
                return Err(RuntimeSnapshotError::Malformed(
                    "Cranelift module lacks verified source IR for FrameSnap thaw",
                ));
            }
        }
    }
    #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
    let _ = (engine, art);
    Ok(())
}

/// Thaw an already-decoded [`RuntimeArtifact`] onto `engine` without redundant re-encoding.
pub fn thaw_artifact(
    engine: Engine,
    entry_func: u32,
    entry_args: &[i64],
    art: RuntimeArtifact,
    cfg: RunConfig,
) -> Result<RunOutput, RuntimeSnapshotError> {
    check_thaw_engine_compat(&engine, &art)?;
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
    check_thaw_engine_compat(&engine, &art)?;
    run_thawed_entry(engine, entry_func, entry_args, art, cfg)
}
