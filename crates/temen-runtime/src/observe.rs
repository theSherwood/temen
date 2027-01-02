//! Opt-in runtime domain-tree and telemetry observer (`#3407`, `INVARIANTS.md` #1 & #15).
//!
//! When [`crate::RunConfig::observe_domains`] is `false` (the default), no [`DomainObserver`] is
//! allocated and every hot path pays a single predicted-not-taken `Option::is_some()` check.
//! When enabled, the observer captures a complete [`DomainTreeReport`] across root and every
//! §14 detached child / fork twin — including domains that finished and released their powerboxes
//! before the root completed, bounded opt-in pipe-tap byte previews, `SharedRegion` endpoints
//! (RW/RO), `Offer` call counts, `BudgetTree` limits/usage, and regular per-domain counters.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use temen_ir::cap_id;
use temen_kernel::{BudgetId, BudgetTree, ContextExit, Limits, SharedBacking};

use crate::driver::{DomainWorld, TrapFrameLoc};
use crate::powerbox::{CapEntry, CapKind};
use crate::region::PipeState;

/// Default bounded byte preview captured per tapped `PipeState` when `observe_domains` is enabled.
pub const PIPE_TAP_LIMIT: usize = 16 * 1024;
/// Default bounded byte preview captured per domain's host `stdout`/`stderr` stream (`#3423`).
pub const DOMAIN_IO_TAP_LIMIT: usize = 16 * 1024;

/// Lock-free per-domain telemetry counters attached to [`DomainWorld`] only when `observe_domains`
/// is enabled (`#3407`).
#[derive(Default)]
pub(crate) struct DomainStats {
    pub cap_calls: AtomicU64,
    pub tierups: AtomicU64,
    pub bounces: AtomicU64,
    pub fibers_created: AtomicU64,
    pub fuel_burned: AtomicU64,
}

impl DomainStats {
    #[inline]
    pub fn add_cap_call(&self) {
        self.cap_calls.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_tierup(&self) {
        self.tierups.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_bounce(&self) {
        self.bounces.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_fiber(&self) {
        self.fibers_created.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_fuel(&self, n: u64) {
        self.fuel_burned.fetch_add(n, Ordering::Relaxed);
    }
}

/// Lifecycle state of one domain in [`DomainTreeReport`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DomainStateReport {
    Running,
    Paused,
    Returned(Vec<i64>),
    Exited(i32),
    Trapped {
        trap: String,
        code: i64,
        fault_addr: Option<u64>,
        backtrace: Vec<TrapFrameLoc>,
    },
}

/// One live (or pre-teardown) capability grant in a domain's powerbox.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrantReport {
    pub slot: u32,
    pub generation: u32,
    pub name: String,
    pub type_id: u32,
    pub kind: String,
    pub detail: String,
}

/// One interface export declared by a domain's module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportedOfferReport {
    pub export_idx: u32,
    pub name: String,
    pub ops: Vec<String>,
}

/// Budget ceilings and live/final usage for one domain's `BudgetTree` node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BudgetNodeReport {
    pub id: u32,
    pub limits: Limits,
    pub used: Limits,
}

/// Per-domain entry in [`DomainTreeReport`].
#[derive(Clone, Debug)]
pub struct DomainReport {
    pub id: u32,
    pub parent_id: Option<u32>,
    pub name: String,
    pub state: DomainStateReport,
    pub argv: Vec<String>,
    pub env_count: usize,
    pub grants: Vec<GrantReport>,
    pub exported_offers: Vec<ExportedOfferReport>,
    pub budget: BudgetNodeReport,
    pub window_mapped: u64,
    pub window_reserved: u64,
    pub fuel_burned: u64,
    pub vcpus_spawned: u64,
    pub fibers_created: u64,
    pub cap_calls: u64,
    pub tierups: u64,
    pub bounces: u64,
    pub has_visual: bool,
    pub stdout_bytes: u64,
    pub stdout_preview: Vec<u8>,
    pub stdout_truncated: bool,
    pub stderr_bytes: u64,
    pub stderr_preview: Vec<u8>,
    pub stderr_truncated: bool,
}

/// Inter-domain `Pipe` edge with opt-in tapped byte preview.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipeEdgeReport {
    pub id: u64,
    pub writers: Vec<(u32, String)>,
    pub readers: Vec<(u32, String)>,
    pub bytes_written: u64,
    pub tap_preview: Vec<u8>,
    pub tap_truncated: bool,
}

/// Inter-domain `SharedRegion` edge (including per-endpoint RW/RO attenuation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionEdgeReport {
    pub id: u64,
    pub size_bytes: u64,
    pub endpoints: Vec<(u32, String, bool)>,
}

/// Inter-domain `Offer` provider → consumer edge with call counter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OfferEdgeReport {
    pub provider_domain: u32,
    pub export_idx: u32,
    pub consumer_domain: u32,
    pub grant_name: String,
    pub ops: Vec<String>,
    pub calls: u64,
    pub revoked: bool,
}

/// Canonical domain-tree and telemetry snapshot (`version: 1`, `#3407`).
#[derive(Clone, Debug, Default)]
pub struct DomainTreeReport {
    pub domains: Vec<DomainReport>,
    pub pipes: Vec<PipeEdgeReport>,
    pub regions: Vec<RegionEdgeReport>,
    pub offers: Vec<OfferEdgeReport>,
}

struct ObservedDomain {
    id: u32,
    parent_id: Option<u32>,
    name: String,
    argv: Vec<String>,
    env_count: usize,
    budget_id: BudgetId,
    weak: Weak<DomainWorld>,
    stats: Arc<DomainStats>,
    /// Snapshot updated at spawn and right before `finish_domain` retires capabilities.
    last_grants: Vec<GrantReport>,
    exported_offers: Vec<ExportedOfferReport>,
    has_visual: bool,
    final_state: Option<DomainStateReport>,
    final_budget: Option<BudgetNodeReport>,
    final_window: (u64, u64),
    final_vcpus: u64,
    stdout_bytes: u64,
    stdout_preview: Vec<u8>,
    stdout_truncated: bool,
    stderr_bytes: u64,
    stderr_preview: Vec<u8>,
    stderr_truncated: bool,
}

struct ObservedPipe {
    state: Arc<PipeState>,
    writers: BTreeSet<(u32, String)>,
    readers: BTreeSet<(u32, String)>,
}

struct ObservedRegion {
    size_bytes: u64,
    endpoints: BTreeSet<(u32, String, bool)>,
}

struct ObservedOffer {
    ops: Vec<String>,
    calls: u64,
    revoked: bool,
}

#[derive(Default)]
struct ObserverState {
    domains: BTreeMap<u32, ObservedDomain>,
    pipes: BTreeMap<u64, ObservedPipe>,
    regions: BTreeMap<u64, ObservedRegion>,
    /// Keyed by `(provider_domain, export_idx, consumer_domain, grant_name)`.
    offers: BTreeMap<(u32, u32, u32, String), ObservedOffer>,
}

/// Thread-safe opt-in observer owned by [`crate::powerbox::Runtime`].
pub(crate) struct DomainObserver {
    state: Mutex<ObserverState>,
}

impl DomainObserver {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ObserverState::default()),
        })
    }

    /// Enable byte tapping on `pipe` and track it so finished pipes retain their tapped preview.
    pub fn register_pipe(&self, pipe: &Arc<PipeState>) {
        pipe.enable_tap(PIPE_TAP_LIMIT);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.pipes.entry(pipe.id).or_insert_with(|| ObservedPipe {
            state: Arc::clone(pipe),
            writers: BTreeSet::new(),
            readers: BTreeSet::new(),
        });
    }

    /// Register a newly constructed [`DomainWorld`] and snapshot its initial grants & edges.
    pub fn register_domain(
        &self,
        world: &Arc<DomainWorld>,
        parent_id: Option<u32>,
        args_blob: Option<&[u8]>,
    ) {
        let id = world.domain.id.0;
        let (argv, env_count) = args_blob.map(decode_args_blob).unwrap_or_default();
        let name = if id == 0 {
            argv.first().cloned().unwrap_or_else(|| "root".to_string())
        } else {
            argv.first()
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| format!("domain-{id}"))
        };
        let stats = world
            .observe_stats
            .clone()
            .unwrap_or_else(|| Arc::new(DomainStats::default()));
        let exported_offers = collect_exported_offers(world);
        let (grants, has_visual, pipes, regions, offers) = collect_powerbox_and_edges(world);
        let window = collect_window_extents(world);
        let vcpus = u64::from(world.next_carrier.load(Ordering::Relaxed)).max(1);

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        merge_edges(&mut st, id, pipes, regions, offers);
        st.domains.insert(
            id,
            ObservedDomain {
                id,
                parent_id,
                name,
                argv,
                env_count,
                budget_id: world.domain.budget,
                weak: Arc::downgrade(world),
                stats,
                last_grants: grants,
                exported_offers,
                has_visual,
                final_state: None,
                final_budget: None,
                final_window: window,
                final_vcpus: vcpus,
                stdout_bytes: 0,
                stdout_preview: Vec::new(),
                stdout_truncated: false,
                stderr_bytes: 0,
                stderr_preview: Vec::new(),
                stderr_truncated: false,
            },
        );
    }

    /// Record bytes written by `domain_id` to its host `stdout` (`is_stderr = false`) or
    /// `stderr` (`is_stderr = true`) stream (`#3423`). Bounded by [`DOMAIN_IO_TAP_LIMIT`].
    pub fn record_stream_write(&self, domain_id: u32, is_stderr: bool, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(dom) = st.domains.get_mut(&domain_id) else {
            return;
        };
        let (total, buf, truncated) = if is_stderr {
            (
                &mut dom.stderr_bytes,
                &mut dom.stderr_preview,
                &mut dom.stderr_truncated,
            )
        } else {
            (
                &mut dom.stdout_bytes,
                &mut dom.stdout_preview,
                &mut dom.stdout_truncated,
            )
        };
        *total = total.saturating_add(bytes.len() as u64);
        let rem = DOMAIN_IO_TAP_LIMIT.saturating_sub(buf.len());
        if rem >= bytes.len() {
            buf.extend_from_slice(bytes);
        } else {
            if rem > 0 {
                buf.extend_from_slice(&bytes[..rem]);
            }
            *truncated = true;
        }
    }

    /// Snapshot final grants, edges, budget, memory, and exit/trap right before `finish_domain`
    /// retires `PipeEnd`/`LiveOffer`/`SharedRegion` slots and refunds budgets.
    pub fn record_domain_finish(&self, world: &DomainWorld, exit: &ContextExit) {
        let id = world.domain.id.0;
        let (grants, has_visual, pipes, regions, offers) = collect_powerbox_and_edges(world);
        let window = collect_window_extents(world);
        let budget = snapshot_budget(&world.budgets, world.domain.budget);
        let final_state = exit_to_report(world, exit);
        let vcpus = u64::from(world.next_carrier.load(Ordering::Relaxed)).max(1);

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        merge_edges(&mut st, id, pipes, regions, offers);
        if let Some(dom) = st.domains.get_mut(&id) {
            if !grants.is_empty() || dom.last_grants.is_empty() {
                dom.last_grants = grants;
            }
            dom.has_visual |= has_visual;
            dom.final_window = window;
            dom.final_budget = Some(budget);
            dom.final_vcpus = dom.final_vcpus.max(vcpus);
            // First terminal state wins (matching `Domain::end` latch).
            if dom.final_state.is_none() {
                dom.final_state = Some(final_state);
            }
        }
    }

    /// Increment the call count on a live `Offer` edge (`provider_domain`, `export_idx`,
    /// `consumer_domain`).
    pub fn record_offer_call(&self, provider_domain: u32, export_idx: u32, consumer_domain: u32) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut bumped = false;
        for ((p, e, c, _), entry) in st.offers.iter_mut() {
            if *p == provider_domain && *e == export_idx && *c == consumer_domain {
                entry.calls = entry.calls.saturating_add(1);
                bumped = true;
            }
        }
        if !bumped {
            st.offers.insert(
                (provider_domain, export_idx, consumer_domain, String::new()),
                ObservedOffer {
                    ops: Vec::new(),
                    calls: 1,
                    revoked: false,
                },
            );
        }
    }

    /// Reconcile observer state after a time-travel debug rewind (`#3409`): prune domains/edges
    /// created after the restored checkpoint and clear `final_state` on revived domains so
    /// subsequent `snapshot()` queries reflect their live restored powerbox/budget/memory.
    pub fn rewind_to_domains(&self, alive_ids: &[u32]) {
        let alive: BTreeSet<u32> = alive_ids.iter().copied().collect();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.domains.retain(|id, _| alive.contains(id));
        for dom in st.domains.values_mut() {
            dom.final_state = None;
            dom.final_budget = None;
        }
        st.pipes.retain(|_, p| {
            p.writers.retain(|(d, _)| alive.contains(d));
            p.readers.retain(|(d, _)| alive.contains(d));
            !p.writers.is_empty() || !p.readers.is_empty()
        });
        st.regions.retain(|_, r| {
            r.endpoints.retain(|(d, _, _)| alive.contains(d));
            !r.endpoints.is_empty()
        });
        st.offers
            .retain(|(p, _, c, _), _| alive.contains(p) && alive.contains(c));
    }

    /// Build a point-in-time [`DomainTreeReport`] across all finished and live domains.
    pub fn snapshot(&self, budgets: &BudgetTree) -> DomainTreeReport {
        // First collect live worlds without holding the observer lock while locking powerboxes
        // (strict lock ordering: never hold `observer.state` while acquiring `world.powerbox`).
        let live_worlds: Vec<(u32, Arc<DomainWorld>)> = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.domains
                .values()
                .filter(|d| d.final_state.is_none())
                .filter_map(|d| d.weak.upgrade().map(|w| (d.id, w)))
                .collect()
        };

        let mut live_snapshots = BTreeMap::new();
        for (id, w) in live_worlds {
            let (grants, has_visual, pipes, regions, offers) = collect_powerbox_and_edges(&w);
            let window = collect_window_extents(&w);
            let state = live_state_report(&w);
            let budget = snapshot_budget(budgets, w.domain.budget);
            let vcpus = u64::from(w.next_carrier.load(Ordering::Relaxed)).max(1);
            live_snapshots.insert(
                id,
                (
                    grants, has_visual, pipes, regions, offers, window, state, budget, vcpus,
                ),
            );
        }

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for (id, (_, _, pipes, regions, offers, _, _, _, _)) in &live_snapshots {
            merge_edges(&mut st, *id, pipes.clone(), regions.clone(), offers.clone());
        }

        let mut domains = Vec::with_capacity(st.domains.len());
        for dom in st.domains.values() {
            let (grants, has_visual, window, state, budget, vcpus_spawned) =
                if let Some((g, vis, _, _, _, win, s, b, vc)) = live_snapshots.get(&dom.id) {
                    (g.clone(), dom.has_visual || *vis, *win, s.clone(), *b, *vc)
                } else {
                    let s = dom
                        .final_state
                        .clone()
                        .unwrap_or(DomainStateReport::Running);
                    let b = dom
                        .final_budget
                        .unwrap_or_else(|| snapshot_budget(budgets, dom.budget_id));
                    (
                        dom.last_grants.clone(),
                        dom.has_visual,
                        dom.final_window,
                        s,
                        b,
                        dom.final_vcpus,
                    )
                };
            domains.push(DomainReport {
                id: dom.id,
                parent_id: dom.parent_id,
                name: dom.name.clone(),
                state,
                argv: dom.argv.clone(),
                env_count: dom.env_count,
                grants,
                exported_offers: dom.exported_offers.clone(),
                budget,
                window_mapped: window.0,
                window_reserved: window.1,
                fuel_burned: dom.stats.fuel_burned.load(Ordering::Relaxed),
                vcpus_spawned,
                fibers_created: dom.stats.fibers_created.load(Ordering::Relaxed),
                cap_calls: dom.stats.cap_calls.load(Ordering::Relaxed),
                tierups: dom.stats.tierups.load(Ordering::Relaxed),
                bounces: dom.stats.bounces.load(Ordering::Relaxed),
                has_visual,
                stdout_bytes: dom.stdout_bytes,
                stdout_preview: dom.stdout_preview.clone(),
                stdout_truncated: dom.stdout_truncated,
                stderr_bytes: dom.stderr_bytes,
                stderr_preview: dom.stderr_preview.clone(),
                stderr_truncated: dom.stderr_truncated,
            });
        }

        let pipes = st
            .pipes
            .iter()
            .map(|(&id, p)| {
                let (bytes_written, tap_preview, tap_truncated) = p.state.tap_snapshot();
                PipeEdgeReport {
                    id,
                    writers: p.writers.iter().cloned().collect(),
                    readers: p.readers.iter().cloned().collect(),
                    bytes_written,
                    tap_preview,
                    tap_truncated,
                }
            })
            .collect();

        let regions = st
            .regions
            .iter()
            .map(|(&id, r)| RegionEdgeReport {
                id,
                size_bytes: r.size_bytes,
                endpoints: r.endpoints.iter().cloned().collect(),
            })
            .collect();

        let offers = st
            .offers
            .iter()
            .map(
                |((provider_domain, export_idx, consumer_domain, grant_name), o)| OfferEdgeReport {
                    provider_domain: *provider_domain,
                    export_idx: *export_idx,
                    consumer_domain: *consumer_domain,
                    grant_name: grant_name.clone(),
                    ops: o.ops.clone(),
                    calls: o.calls,
                    revoked: o.revoked,
                },
            )
            .collect();

        DomainTreeReport {
            domains,
            pipes,
            regions,
            offers,
        }
    }
}

fn snapshot_budget(budgets: &BudgetTree, id: BudgetId) -> BudgetNodeReport {
    let (limits, used) = budgets.node_snapshot(id).unwrap_or_default();
    BudgetNodeReport {
        id: id.0,
        limits,
        used,
    }
}

fn collect_window_extents(world: &DomainWorld) -> (u64, u64) {
    let img = world.image();
    if let Some(bm) = img.bytecode_mem.as_ref() {
        return (
            bm.mapped(),
            1u64.checked_shl(u32::from(bm.reserved_log2())).unwrap_or(0),
        );
    }
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    if let Some(km) = img.kernel_mem.as_ref() {
        use temen_kernel::GuestMem;
        return (km.mapped(), km.reserved_size());
    }
    (0, 0)
}

fn collect_exported_offers(world: &DomainWorld) -> Vec<ExportedOfferReport> {
    let img = world.image();
    let types = img.types();
    img.engine
        .impl_exports()
        .iter()
        .enumerate()
        .map(|(idx, exp)| {
            let ops = match types.get(exp.interface as usize) {
                Some(temen_ir::TypeEntry::Interface(iface_ops)) => {
                    iface_ops.iter().map(|op| op.name.clone()).collect()
                }
                _ => Vec::new(),
            };
            ExportedOfferReport {
                export_idx: idx as u32,
                name: exp.name.clone(),
                ops,
            }
        })
        .collect()
}

type PipeEdgeObs = (Arc<PipeState>, String, bool);
type RegionEdgeObs = (u64, u64, String, bool);
type OfferEdgeObs = (u32, u32, String, Vec<String>, bool);

#[allow(clippy::type_complexity)]
fn collect_powerbox_and_edges(
    world: &DomainWorld,
) -> (
    Vec<GrantReport>,
    bool,
    Vec<PipeEdgeObs>,
    Vec<RegionEdgeObs>,
    Vec<OfferEdgeObs>,
) {
    let pb = world.powerbox.lock_read();
    let gens = pb.caps.generations();
    let mut grants = Vec::new();
    let mut has_visual = false;
    let mut pipes = Vec::new();
    let mut regions = Vec::new();
    let mut offers = Vec::new();

    for (slot, entry) in pb.caps.live() {
        let name = entry.label.clone().unwrap_or_default();
        if name == "display" || name == "webgpu" {
            has_visual = true;
        }
        let (kind, detail) =
            describe_cap_entry(entry, &name, &mut pipes, &mut regions, &mut offers);
        grants.push(GrantReport {
            slot: slot as u32,
            generation: gens.get(slot).copied().unwrap_or(1),
            name,
            type_id: entry.type_id,
            kind,
            detail,
        });
    }
    (grants, has_visual, pipes, regions, offers)
}

fn describe_cap_entry(
    entry: &CapEntry,
    name: &str,
    pipes: &mut Vec<PipeEdgeObs>,
    regions: &mut Vec<RegionEdgeObs>,
    offers: &mut Vec<OfferEdgeObs>,
) -> (String, String) {
    match &entry.kind {
        CapKind::Instantiator => ("Instantiator".into(), String::new()),
        CapKind::DomainExit => ("Exit".into(), String::new()),
        CapKind::ModuleLoader => ("ModuleLoader".into(), String::new()),
        CapKind::Code(_) => ("Code".into(), String::new()),
        CapKind::Budget(b) => ("Budget".into(), format!("node#{}", b.id().0)),
        CapKind::AddressSpace { base, size } => {
            ("AddressSpace".into(), format!("{base:#x}..+{size:#x}"))
        }
        CapKind::SharedRegion { region, writable } => {
            let rid = region.region_id();
            let sz = region.len();
            regions.push((rid, sz, name.to_string(), *writable));
            (
                "SharedRegion".into(),
                format!(
                    "region#{rid} {} ({sz} B)",
                    if *writable { "RW" } else { "RO" }
                ),
            )
        }
        CapKind::RegionPost { region, off, .. } => (
            "RegionPost".into(),
            format!("region#{} +{off:#x}", region.region_id()),
        ),
        CapKind::FreezeAuthority => ("FreezeAuthority".into(), String::new()),
        CapKind::Attester(_) => ("Attester".into(), String::new()),
        CapKind::Jit { config, .. } => ("Jit".into(), format!("table 2^{}", config.table_log2)),
        CapKind::PipeEnd(end) => {
            pipes.push((Arc::clone(end.pipe()), name.to_string(), end.is_write()));
            (
                "PipeEnd".into(),
                format!(
                    "pipe#{} ({})",
                    end.pipe().id,
                    if end.is_write() { "write" } else { "read" }
                ),
            )
        }
        CapKind::PureOffer(po) => ("PureOffer".into(), format!("{} op(s)", po.ops.len())),
        CapKind::LiveOffer(lo) => {
            let ops: Vec<String> = lo.ops.iter().map(|(n, _)| n.clone()).collect();
            let provider = lo.target.domain.id.0;
            let revoked = lo.target.domain.terminal_exit().is_some();
            offers.push((provider, lo.export_idx, name.to_string(), ops, revoked));
            (
                "LiveOffer".into(),
                format!("domain#{provider} export#{}", lo.export_idx),
            )
        }
        CapKind::RevokedOffer(ops) => (
            "RevokedOffer".into(),
            format!("{} op(s) revoked", ops.len()),
        ),
        CapKind::Host {
            type_id,
            inner_handle,
            ..
        } => {
            let kind = match *type_id {
                cap_id::STREAM => "Stream",
                cap_id::EXIT => "Exit",
                cap_id::CLOCK => "Clock",
                cap_id::ADDRESS_SPACE => "AddressSpace",
                _ if name == "fs" => "MemFs",
                _ if name == "display" => "Display",
                _ if name == "webgpu" => "WebGPU",
                _ => "Host",
            };
            (kind.into(), format!("h={inner_handle}"))
        }
        CapKind::HostObj(_) => ("HostObj".into(), String::new()),
    }
}

fn merge_edges(
    st: &mut ObserverState,
    dom_id: u32,
    pipes: Vec<PipeEdgeObs>,
    regions: Vec<RegionEdgeObs>,
    offers: Vec<OfferEdgeObs>,
) {
    for (pipe, label, is_write) in pipes {
        let entry = st.pipes.entry(pipe.id).or_insert_with(|| ObservedPipe {
            state: pipe,
            writers: BTreeSet::new(),
            readers: BTreeSet::new(),
        });
        if is_write {
            entry.writers.insert((dom_id, label));
        } else {
            entry.readers.insert((dom_id, label));
        }
    }
    for (rid, size_bytes, label, writable) in regions {
        let entry = st.regions.entry(rid).or_insert_with(|| ObservedRegion {
            size_bytes,
            endpoints: BTreeSet::new(),
        });
        entry.size_bytes = entry.size_bytes.max(size_bytes);
        entry.endpoints.insert((dom_id, label, writable));
    }
    for (provider, export_idx, label, ops, revoked) in offers {
        let entry = st
            .offers
            .entry((provider, export_idx, dom_id, label))
            .or_insert_with(|| ObservedOffer {
                ops: ops.clone(),
                calls: 0,
                revoked,
            });
        if entry.ops.is_empty() && !ops.is_empty() {
            entry.ops = ops;
        }
        entry.revoked |= revoked;
    }
}

fn exit_to_report(world: &DomainWorld, exit: &ContextExit) -> DomainStateReport {
    match exit {
        ContextExit::Returned(vals) => DomainStateReport::Returned(vals.clone()),
        ContextExit::Exited(code) => DomainStateReport::Exited(*code),
        ContextExit::Trapped(t) => DomainStateReport::Trapped {
            trap: format!("{t:?}"),
            code: t.code(),
            fault_addr: *world.fault_addr.lock().unwrap_or_else(|e| e.into_inner()),
            backtrace: world
                .trap_backtrace
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        },
    }
}

fn live_state_report(world: &DomainWorld) -> DomainStateReport {
    if let Some(exit) = world.domain.terminal_exit() {
        return exit_to_report(world, &exit);
    }
    if world.domain.is_paused() {
        DomainStateReport::Paused
    } else {
        DomainStateReport::Running
    }
}

/// Decode a §3e `[argc: u32][envc: u32][NUL-terminated args...][NUL-terminated env...]` blob.
pub(crate) fn decode_args_blob(blob: &[u8]) -> (Vec<String>, usize) {
    if blob.len() < 8 {
        return (Vec::new(), 0);
    }
    let argc = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
    let envc = u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]) as usize;
    let mut pos = 8usize;
    let mut argv = Vec::with_capacity(argc.min(64));
    for _ in 0..argc.min(256) {
        if pos >= blob.len() {
            break;
        }
        let end = blob[pos..]
            .iter()
            .position(|&b| b == 0)
            .map_or(blob.len(), |i| pos + i);
        argv.push(String::from_utf8_lossy(&blob[pos..end]).into_owned());
        pos = end.saturating_add(1);
    }
    (argv, envc)
}

// ---- Canonical zero-dependency JSON serialization ----------------------------------------------

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_limits(out: &mut String, lim: &Limits) {
    let _ = write!(
        out,
        "{{\"mem\":{},\"fuel\":{},\"tasks\":{},\"lanes\":{}}}",
        lim.mem, lim.fuel, lim.tasks, lim.lanes
    );
}

impl DomainTreeReport {
    /// Serialize to canonical `version: 1` JSON consumed by the browser Domain-Tree Workbench
    /// (`temen_run_report_*` and `temen-dap`'s `temen/domainTree`, `#3407`).
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("{\"version\":1,\"domains\":[");
        for (i, d) in self.domains.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            let _ = write!(out, "{},\"parent_id\":", d.id);
            match d.parent_id {
                Some(p) => {
                    let _ = write!(out, "{p}");
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"name\":");
            push_json_str(&mut out, &d.name);
            out.push_str(",\"state\":");
            match &d.state {
                DomainStateReport::Running => out.push_str("{\"kind\":\"running\"}"),
                DomainStateReport::Paused => out.push_str("{\"kind\":\"paused\"}"),
                DomainStateReport::Returned(vals) => {
                    out.push_str("{\"kind\":\"returned\",\"values\":[");
                    for (vi, v) in vals.iter().enumerate() {
                        if vi > 0 {
                            out.push(',');
                        }
                        let _ = write!(out, "{v}");
                    }
                    out.push_str("]}");
                }
                DomainStateReport::Exited(code) => {
                    let _ = write!(out, "{{\"kind\":\"exited\",\"code\":{code}}}");
                }
                DomainStateReport::Trapped {
                    trap,
                    code,
                    fault_addr,
                    backtrace,
                } => {
                    out.push_str("{\"kind\":\"trapped\",\"trap\":");
                    push_json_str(&mut out, trap);
                    let _ = write!(out, ",\"code\":{code},\"fault_addr\":");
                    match fault_addr {
                        Some(a) => {
                            let _ = write!(out, "{a}");
                        }
                        None => out.push_str("null"),
                    }
                    out.push_str(",\"backtrace\":[");
                    for (bi, f) in backtrace.iter().enumerate() {
                        if bi > 0 {
                            out.push(',');
                        }
                        out.push_str("{\"func\":");
                        push_json_str(&mut out, f.func_name.as_deref().unwrap_or(""));
                        out.push_str(",\"file\":");
                        push_json_str(&mut out, &f.file);
                        let _ = write!(out, ",\"line\":{},\"col\":{}}}", f.line, f.col);
                    }
                    out.push_str("]}");
                }
            }
            out.push_str(",\"argv\":[");
            for (ai, a) in d.argv.iter().enumerate() {
                if ai > 0 {
                    out.push(',');
                }
                push_json_str(&mut out, a);
            }
            let _ = write!(out, "],\"env_count\":{},\"grants\":[", d.env_count);
            for (gi, g) in d.grants.iter().enumerate() {
                if gi > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"slot\":{},\"generation\":{},\"name\":",
                    g.slot, g.generation
                );
                push_json_str(&mut out, &g.name);
                let _ = write!(out, ",\"type_id\":{},\"kind\":", g.type_id);
                push_json_str(&mut out, &g.kind);
                out.push_str(",\"detail\":");
                push_json_str(&mut out, &g.detail);
                out.push('}');
            }
            out.push_str("],\"exported_offers\":[");
            for (ei, e) in d.exported_offers.iter().enumerate() {
                if ei > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{{\"export_idx\":{},\"name\":", e.export_idx);
                push_json_str(&mut out, &e.name);
                out.push_str(",\"ops\":[");
                for (oi, op) in e.ops.iter().enumerate() {
                    if oi > 0 {
                        out.push(',');
                    }
                    push_json_str(&mut out, op);
                }
                out.push_str("]}");
            }
            let _ = write!(out, "],\"budget\":{{\"id\":{},\"limits\":", d.budget.id);
            push_limits(&mut out, &d.budget.limits);
            out.push_str(",\"used\":");
            push_limits(&mut out, &d.budget.used);
            let _ = write!(
                out,
                "}},\"window_mapped\":{},\"window_reserved\":{},\"fuel_burned\":{},\
                 \"vcpus_spawned\":{},\"fibers_created\":{},\"cap_calls\":{},\
                 \"tierups\":{},\"bounces\":{},\"has_visual\":{},\"stdout_bytes\":{},\"stdout_preview\":",
                d.window_mapped,
                d.window_reserved,
                d.fuel_burned,
                d.vcpus_spawned,
                d.fibers_created,
                d.cap_calls,
                d.tierups,
                d.bounces,
                d.has_visual,
                d.stdout_bytes,
            );
            let stdout_str = String::from_utf8_lossy(&d.stdout_preview);
            push_json_str(&mut out, &stdout_str);
            let _ = write!(
                out,
                ",\"stdout_truncated\":{},\"stderr_bytes\":{},\"stderr_preview\":",
                d.stdout_truncated, d.stderr_bytes
            );
            let stderr_str = String::from_utf8_lossy(&d.stderr_preview);
            push_json_str(&mut out, &stderr_str);
            let _ = write!(out, ",\"stderr_truncated\":{}}}", d.stderr_truncated);
        }

        out.push_str("],\"pipes\":[");
        for (i, p) in self.pipes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"id\":{},\"writers\":[", p.id);
            for (wi, (dom, label)) in p.writers.iter().enumerate() {
                if wi > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{{\"domain\":{dom},\"name\":");
                push_json_str(&mut out, label);
                out.push('}');
            }
            out.push_str("],\"readers\":[");
            for (ri, (dom, label)) in p.readers.iter().enumerate() {
                if ri > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{{\"domain\":{dom},\"name\":");
                push_json_str(&mut out, label);
                out.push('}');
            }
            let preview_str = String::from_utf8_lossy(&p.tap_preview);
            let _ = write!(
                out,
                "],\"bytes_written\":{},\"tap_preview\":",
                p.bytes_written
            );
            push_json_str(&mut out, &preview_str);
            let _ = write!(out, ",\"tap_truncated\":{}}}", p.tap_truncated);
        }

        out.push_str("],\"regions\":[");
        for (i, r) in self.regions.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"id\":{},\"size_bytes\":{},\"endpoints\":[",
                r.id, r.size_bytes
            );
            for (ei, (dom, label, writable)) in r.endpoints.iter().enumerate() {
                if ei > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{{\"domain\":{dom},\"name\":");
                push_json_str(&mut out, label);
                let _ = write!(out, ",\"writable\":{writable}}}");
            }
            out.push_str("]}");
        }

        out.push_str("],\"offers\":[");
        for (i, o) in self.offers.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"provider_domain\":{},\"export_idx\":{},\"consumer_domain\":{},\"grant_name\":",
                o.provider_domain, o.export_idx, o.consumer_domain
            );
            push_json_str(&mut out, &o.grant_name);
            out.push_str(",\"ops\":[");
            for (oi, op) in o.ops.iter().enumerate() {
                if oi > 0 {
                    out.push(',');
                }
                push_json_str(&mut out, op);
            }
            let _ = write!(out, "],\"calls\":{},\"revoked\":{}}}", o.calls, o.revoked);
        }

        out.push_str("]}");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compile_bytecode, run, GrantKind, InitialGrant, RunConfig, StdPowerbox};
    use temen_ir::cap_id;

    fn parse_and_compile(src: &str) -> crate::Engine {
        let m = temen_text::parse_module(src).expect("parse module");
        temen_verify::verify_module(&m).expect("verify module");
        compile_bytecode(&m).expect("compile bytecode")
    }

    #[test]
    fn observe_domains_disabled_by_default_returns_none() {
        let eng = parse_and_compile(
            "func () -> (i64) {\nblock 0 () {\n  v = i64.const 42\n  return v\n}\n}\n",
        );
        let out = run(eng, 0, &[], RunConfig::default());
        assert_eq!(out.exit, ContextExit::Returned(vec![42]));
        assert!(
            out.domain_tree.is_none(),
            "observer must be disabled by default for zero hot-path overhead"
        );
    }

    #[test]
    fn observe_domains_captures_grants_budget_fuel_and_valid_json() {
        let eng = parse_and_compile(
            r#"memory 16
data 16384 "stdout"
data 16400 "hi\n"
func () -> (i64) {
block 0 () {
  vnp = i64.const 16384
  vnl = i64.const 6
  vh = self.resolve vnp vnl
  vp = i64.const 16400
  vl = i64.const 3
  vn = call.cap 0 1 (i64, i64) -> (i64) vh (vp, vl)
  return vn
}
}
"#,
        );
        let pb = StdPowerbox::new(Vec::new());
        let mut cfg = RunConfig {
            limits: Limits {
                fuel: 100_000,
                ..Limits::default()
            },
            observe_domains: true,
            ..RunConfig::default()
        };
        pb.configure_run(&mut cfg);
        let out = run(eng, 0, &[], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![3]));
        assert_eq!(pb.take_stdout(), b"hi\n");

        let report = out.domain_tree.expect("domain_tree must be present");
        assert_eq!(report.domains.len(), 1);
        let root = &report.domains[0];
        assert_eq!(root.id, 0);
        assert_eq!(root.parent_id, None);
        assert_eq!(root.state, DomainStateReport::Returned(vec![3]));
        assert!(root.fuel_burned > 0, "fuel_burned must be tracked");
        assert_eq!(root.fuel_burned, out.fuel_used);
        assert!(root.cap_calls >= 1, "stdout cap call must be counted");
        assert!(root.window_mapped >= 65536);
        assert!(
            root.grants.iter().any(|g| g.name == "stdout"),
            "grants should include stdout: {:?}",
            root.grants
        );

        let json = report.to_json_string();
        assert!(json.starts_with("{\"version\":1,\"domains\":["));
        assert!(json.contains("\"stdout\""));
        assert!(json.contains("\"kind\":\"returned\""));
        assert!(json.contains("\"values\":[3]"));
        assert!(json.contains("\"pipes\":[]"));
        assert!(json.contains("\"regions\":[]"));
        assert!(json.contains("\"offers\":[]"));
    }

    #[test]
    fn observe_domains_tracks_shared_region_and_live_offer_calls() {
        let provider_src = r#"memory 16
type 0 (i64, i64) -> (i64)
type 1 interface { add: 0 }
export 0 interface "adder" 1 { 0 }
func (i64, i64) -> (i64) {
block 0 (a: i64, b: i64) {
  s = i64.add a b
  return s
}
}
"#;
        let caller_src = r#"memory 16
type 0 (i64, i64) -> (i64)
type 1 interface { add: 0 }
import 0 interface "adder" 1
func () -> (i64) {
block 0 () {
  va = i64.const 19
  vb = i64.const 23
  vr = call.import 0.add (va, vb)
  return vr
}
}
"#;
        let provider_eng = parse_and_compile(provider_src);
        let caller_eng = parse_and_compile(caller_src);
        let region = crate::RuntimeSharedRegion::from_bytes(
            &vec![0u8; 4096],
            77,
            temen_kernel::MemSpaceId(77),
            false,
        )
        .expect("mint region");
        let cfg = RunConfig {
            observe_domains: true,
            initial_grants: vec![
                InitialGrant {
                    name: "adder".into(),
                    kind: GrantKind::PassiveOffer {
                        engine: provider_eng,
                        export_idx: 0,
                        policy: None,
                        limits: None,
                    },
                },
                InitialGrant {
                    name: "buf".into(),
                    kind: GrantKind::SharedRegionReadOnly(region),
                },
            ],
            ..RunConfig::default()
        };
        let out = run(caller_eng, 0, &[], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![42]));
        let report = out.domain_tree.expect("domain_tree");
        assert!(
            report.domains.len() >= 2,
            "root + passive offer provider domain must both be recorded: {:?}",
            report.domains
        );
        assert_eq!(report.regions.len(), 1);
        assert_eq!(report.regions[0].size_bytes, 4096);
        assert_eq!(report.regions[0].endpoints, vec![(0, "buf".into(), false)]);
        assert!(
            report
                .offers
                .iter()
                .any(|o| o.consumer_domain == 0 && o.grant_name == "adder" && o.calls >= 1),
            "LiveOffer call must be counted: {:?}",
            report.offers
        );
        let json = report.to_json_string();
        assert!(json.contains("\"adder\""));
        assert!(json.contains("\"calls\":1"));
        assert!(json.contains("\"writable\":false"));
        let _ = cap_id::STREAM;
    }

    #[test]
    fn observe_domains_attributes_stdout_and_stderr_per_domain() {
        let eng = parse_and_compile(
            r#"memory 16
data 16384 "stdout"
data 16400 "stderr"
data 16416 "root-out\n"
data 16432 "root-err\n"
func () -> (i64) {
block 0 () {
  vso_p = i64.const 16384
  vso_l = i64.const 6
  h_out = self.resolve vso_p vso_l
  vse_p = i64.const 16400
  vse_l = i64.const 6
  h_err = self.resolve vse_p vse_l
  p1 = i64.const 16416
  l1 = i64.const 9
  n1 = call.cap 0 1 (i64, i64) -> (i64) h_out (p1, l1)
  p2 = i64.const 16432
  l2 = i64.const 9
  n2 = call.cap 0 1 (i64, i64) -> (i64) h_err (p2, l2)
  sum = i64.add n1 n2
  return sum
}
}
"#,
        );
        let pb = StdPowerbox::new(Vec::new());
        let mut cfg = RunConfig {
            observe_domains: true,
            ..RunConfig::default()
        };
        pb.configure_run(&mut cfg);
        let out = run(eng, 0, &[], cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![18]));
        let report = out.domain_tree.expect("domain_tree");
        let root = &report.domains[0];
        assert_eq!(root.stdout_preview, b"root-out\n");
        assert_eq!(root.stdout_bytes, 9);
        assert!(!root.stdout_truncated);
        assert_eq!(root.stderr_preview, b"root-err\n");
        assert_eq!(root.stderr_bytes, 9);
        assert!(!root.stderr_truncated);
        let json = report.to_json_string();
        assert!(json.contains("\"stdout_preview\":\"root-out\\n\""));
        assert!(json.contains("\"stderr_preview\":\"root-err\\n\""));
    }
}
