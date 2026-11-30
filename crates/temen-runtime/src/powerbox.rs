//! Stage 2b (`#3201`): Unified powerbox, §14 detached children, animated library offers
//! (`OFFER_TRANSPORT.md`), and live-callee serving (`svc.poll` / `svc.wait`).
//!
//! One `#![forbid(unsafe_code)]` dispatch path serves ALL execution engines (`Engine::Bytecode`
//! Cooperative & Parallel, and `Engine::Cranelift`) per Invariant 15. Reuses
//! `temen_ir::handles::Table` for generational handle tracking on both capabilities and children.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use temen_bytecode::ExecState;
use temen_encode::decode_module as decode_ir;
use temen_ir::handles::{Named, Table};
use temen_ir::{
    cap_id, errno, FuncType, ImplExport, Import, ImportMode, ImportShape, SpawnRec, TypeEntry,
    CAP_DYN_TYPE_ID, CAP_IMPORT_ATTACH_TYPE_ID, CAP_IMPORT_TYPE_ID, CAP_SELF_TYPE_ID,
    GRANT_SERVE_LIVE_TAG, SPAWN_REC_LEN,
};
use temen_kernel::{
    BudgetId, BudgetTree, CapOutcome, CarrierId, ContextExit, ContextId, ContextKind, Domain,
    DomainId, FuelCell, LaneGuard, Limits, MemSpaceId, ServeQueue, SvcReply, SvcReplySlot,
    SvcRequest, Trap, WaitIndex, WaitKey, WaitableId, WaiterSpec, WakeReason,
};

use crate::driver::{
    run_inline_func, spawn_child_domain, DomainWorld, InlineOutcome, InlineParkKind,
};
use crate::{compile_bytecode, BuildError, Engine, RunConfig, RunMode};

/// Bounded spawn grant record count & name length (matching `temen-interp` `#2349`).
pub const MAX_SPAWN_GRANTS: u64 = 64;
pub const MAX_GRANT_NAME: usize = 256;

/// Base ID for structurally interned interface types (kept well above `cap_id::*` 1..32).
const IFACE_ID_BASE: u32 = 1000;

/// High-bit namespace reserved for `temen-runtime`-owned waitables (`ChildExit`, `ServeInbox`,
/// `ServeReply`, `FutexEq`) so they cannot collide with embedder `CapHandler` `WaitableId`s.
const RUNTIME_WAITABLE_BASE: u64 = 1u64 << 62;

/// Concurrency admission policy for an animated library offer (`OFFER_TRANSPORT.md`, D58/7.4).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OfferPolicy {
    /// Run-to-park atomicity: admissions are serialized via a `busy` gate; a concurrent caller
    /// while a handler is actively running receives `-EAGAIN`.
    Single,
    /// Concurrent admission with no gate; the provider synchronizes its own window with atomics /
    /// futexes.
    Threaded,
}

/// Initial capability grant configured on [`RunConfig::initial_grants`].
#[derive(Clone)]
pub struct InitialGrant {
    pub name: String,
    pub kind: GrantKind,
}

/// Kind of capability granted into a domain's powerbox.
#[derive(Clone)]
pub enum GrantKind {
    /// §14 child spawner (`cap_id::INSTANTIATOR`).
    Instantiator,
    /// Runtime module decoder/verifier/compiler (`cap_id::MODULE_LOADER`).
    ModuleLoader,
    /// Pre-compiled verified module (`cap_id::MODULE`).
    Module(Engine),
    /// Explicit budget handle (`cap_id::BUDGET`).
    Budget(BudgetId),
    /// Stateless pure guest offer (`OFFER_TRANSPORT.md` row 1): fresh empty world per call.
    PureOffer { engine: Engine, export_idx: u32 },
    /// Stateful animated library offer (`OFFER_TRANSPORT.md` row 2): persistent `DomainWorld`,
    /// animated on the caller's Carrier with caller-pays fuel.
    AnimatedOffer {
        engine: Engine,
        export_idx: u32,
        /// Overrides `ImplExport::threaded` if `Some`; `None` honors the module's declaration.
        policy: Option<OfferPolicy>,
        /// Optional budget ceiling for the provider's persistent window (clamped to root).
        limits: Option<Limits>,
    },
    /// Named host capability forwarded to `RunConfig::caps`.
    Host { type_id: u32, inner_handle: i32 },
}

/// Pure stateless guest offer (`OfferEntry.state = None` in `OFFER_TRANSPORT.md`).
pub struct PureOffer {
    pub engine: Engine,
    pub export_idx: u32,
    pub type_id: u32,
    pub ops: Vec<(String, FuncType)>,
    pub func_indices: Vec<u32>,
}

/// Stateful animated library provider (`ProviderState` in `OFFER_TRANSPORT.md`).
pub struct AnimatedProvider {
    pub world: Arc<DomainWorld>,
    pub export_idx: u32,
    pub type_id: u32,
    pub policy: OfferPolicy,
    pub ops: Vec<(String, FuncType)>,
    pub func_indices: Vec<u32>,
    /// Admission gate for `OfferPolicy::Single` (`false` = idle / parked, `true` = actively running).
    pub busy: Arc<AtomicBool>,
    /// Set to `true` if a handler trapped (Invariant 5: subsequent calls observe `-EPIPE`).
    pub poisoned: AtomicBool,
}

/// Live-callee offer pointing at a running domain's `impl_export` (`OFFER_TRANSPORT.md` row 3).
pub struct LiveOffer {
    pub target: Arc<DomainWorld>,
    pub export_idx: u32,
    pub type_id: u32,
    pub ops: Vec<(String, FuncType)>,
    pub func_indices: Vec<u32>,
}

/// One live entry in a domain's capability powerbox (`temen_ir::handles::Table<CapEntry>`).
#[derive(Clone)]
pub struct CapEntry {
    pub type_id: u32,
    pub label: Option<String>,
    pub kind: CapKind,
}

#[derive(Clone)]
pub enum CapKind {
    Instantiator,
    ModuleLoader,
    Module(Engine),
    Budget(BudgetId),
    PureOffer(Arc<PureOffer>),
    AnimatedOffer(Arc<AnimatedProvider>),
    LiveOffer(Arc<LiveOffer>),
    Host { type_id: u32, inner_handle: i32 },
}

/// One live §14 child domain tracked in a parent's child table (`temen_ir::handles::Table`).
pub struct ChildEntry {
    pub world: Arc<DomainWorld>,
    pub join_waitable: WaitableId,
}

/// In-flight cross-domain live-offer call awaiting reply across a `CapOutcome::Park` re-execution.
pub(crate) struct PendingLiveCall {
    pub reply_waitable: WaitableId,
    pub reply_slot: Arc<SvcReplySlot>,
}

/// Paused animated-offer invocation handed back on mid-run park (`OfferParked`, Bytecode).
pub(crate) struct PendingAnimatedCall {
    pub exec: ExecState,
    pub key: WaitKey,
    pub park_kind: InlineParkKind,
}

/// Deferred cooperative child task queued for `drive_cooperative` (single-threaded / wasm64-clean).
pub(crate) struct CoopSpawn {
    pub world: Arc<DomainWorld>,
    pub exec: ExecState,
}

/// Wait-predicate target registered with [`Runtime`] so `still_waiting(key)` prevents lost wakes
/// identically across `Engine::Bytecode` and `Engine::Cranelift`.
#[derive(Clone)]
pub(crate) enum WaitCheck {
    ChildExit(Arc<Domain>),
    ServeInbox(Arc<ServeQueue>),
    ServeReply(Arc<SvcReplySlot>),
    FutexEq {
        world: Arc<DomainWorld>,
        addr: u64,
        expected: i64,
        width64: bool,
    },
}

impl WaitCheck {
    pub(crate) fn still_waiting(&self) -> bool {
        match self {
            WaitCheck::ChildExit(dom) => dom.terminal_exit().is_none(),
            WaitCheck::ServeInbox(q) => q.should_wait_inbox(),
            WaitCheck::ServeReply(slot) => slot.is_pending(),
            WaitCheck::FutexEq {
                world,
                addr,
                expected,
                width64,
            } => world.check_futex_eq(*addr, *expected, *width64),
        }
    }
}

/// Structural interface type interner shared across all domains in a [`Runtime`].
#[derive(Default)]
struct IfaceInterner {
    by_key: HashMap<Vec<(String, FuncType)>, u32>,
    by_id: Vec<Vec<(String, FuncType)>>,
}

impl IfaceInterner {
    fn intern(&mut self, ops: &[(String, FuncType)]) -> u32 {
        if let Some(&id) = self.by_key.get(ops) {
            return id;
        }
        let id = IFACE_ID_BASE + self.by_id.len() as u32;
        let key = ops.to_vec();
        self.by_id.push(key.clone());
        self.by_key.insert(key, id);
        id
    }
}

/// Structural interface coverage check (`req` covered by `prov`?): returns the op-index remap
/// `remap[consumer_op] = provider_op` when every required `(name, FuncType)` is present in `prov`.
pub fn coverage_remap(req: &[(String, FuncType)], prov: &[(String, FuncType)]) -> Option<Vec<u32>> {
    let mut remap = Vec::with_capacity(req.len());
    for (rname, rsig) in req {
        let pos = prov
            .iter()
            .position(|(pname, psig)| pname == rname && psig == rsig)?;
        remap.push(pos as u32);
    }
    Some(remap)
}

/// Shared multi-domain runtime backing a root domain and all its spawned children / providers.
pub struct Runtime {
    pub budgets: Arc<BudgetTree>,
    pub waits: Arc<WaitIndex>,
    pub mode: RunMode,
    domains: Arc<Mutex<HashMap<DomainId, Weak<Domain>>>>,
    ifaces: Mutex<IfaceInterner>,
    next_domain: AtomicU32,
    next_waitable: AtomicU64,
    next_mem_space: AtomicU64,
    pub(crate) coop_inbox: Mutex<VecDeque<CoopSpawn>>,
    wait_checks: Mutex<HashMap<WaitKey, WaitCheck>>,
}

impl Runtime {
    pub fn new(limits: Limits, mode: RunMode) -> Arc<Runtime> {
        let budgets = Arc::new(BudgetTree::new(limits));
        let domains: Arc<Mutex<HashMap<DomainId, Weak<Domain>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let doms_for_wake = Arc::clone(&domains);
        let on_wake = Arc::new(move |spec: WaiterSpec, reason: WakeReason| {
            if spec.kind == ContextKind::GuestFiber {
                let dom = doms_for_wake
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&spec.domain)
                    .and_then(Weak::upgrade);
                if let Some(d) = dom {
                    d.wake_fiber_by_ctx(spec.ctx, reason);
                }
            }
        });
        let waits = Arc::new(WaitIndex::new(Some(on_wake)));
        Arc::new(Runtime {
            budgets,
            waits,
            mode,
            domains,
            ifaces: Mutex::new(IfaceInterner::default()),
            next_domain: AtomicU32::new(0),
            next_waitable: AtomicU64::new(RUNTIME_WAITABLE_BASE),
            next_mem_space: AtomicU64::new(1),
            coop_inbox: Mutex::new(VecDeque::new()),
            wait_checks: Mutex::new(HashMap::new()),
        })
    }

    pub fn alloc_domain_id(&self) -> DomainId {
        DomainId(self.next_domain.fetch_add(1, Ordering::Relaxed))
    }

    pub fn alloc_waitable(&self) -> WaitableId {
        WaitableId(self.next_waitable.fetch_add(1, Ordering::Relaxed))
    }

    pub fn alloc_mem_space(&self) -> MemSpaceId {
        MemSpaceId(self.next_mem_space.fetch_add(1, Ordering::Relaxed))
    }

    pub fn register_domain(&self, dom: &Arc<Domain>) {
        self.domains
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(dom.id, Arc::downgrade(dom));
    }

    pub fn unregister_domain(&self, id: DomainId) {
        self.domains
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id);
    }

    pub fn intern_iface(&self, ops: &[(String, FuncType)]) -> u32 {
        self.ifaces
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .intern(ops)
    }

    pub(crate) fn register_wait_check(&self, key: WaitKey, check: WaitCheck) {
        self.wait_checks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, check);
    }

    pub(crate) fn unregister_wait_check(&self, key: WaitKey) {
        self.wait_checks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
    }

    pub(crate) fn still_waiting(&self, key: WaitKey) -> Option<bool> {
        let check = self
            .wait_checks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned();
        if let Some(c) = check {
            return Some(c.still_waiting());
        }
        // Any `WaitableId` in the runtime-owned high namespace that has already been unregistered
        // belonged to an ended child or closed/completed serve waitable — never wait on it and
        // never fall through to an embedder's `CapHandler::still_waiting`.
        if matches!(key, WaitKey::Object(w) if w.0 >= RUNTIME_WAITABLE_BASE) {
            return Some(false);
        }
        None
    }
}

/// Per-domain capability powerbox, import bindings, and §14 child table.
pub struct Powerbox {
    pub caps: Table<CapEntry>,
    pub names: HashMap<String, i32>,
    pub import_bindings: Vec<Option<(i32, Vec<u32>)>>,
    pub children: Table<ChildEntry>,
    /// Non-detached children killed automatically when this domain ends (Invariant 6).
    pub owned_children: Vec<Arc<DomainWorld>>,
    /// Cached `ExportHandle` handles per `impl_exports` index.
    pub self_export_handles: HashMap<u32, i32>,
    /// True if any initial grant or runtime grant has populated this powerbox.
    pub active: bool,
}

impl Powerbox {
    pub fn new(n_imports: usize) -> Powerbox {
        Powerbox {
            caps: Table::new(),
            names: HashMap::new(),
            import_bindings: vec![None; n_imports],
            children: Table::new(),
            owned_children: Vec::new(),
            self_export_handles: HashMap::new(),
            active: false,
        }
    }

    /// Issue a capability into this powerbox, optionally registering a lookup `name`.
    pub fn insert(&mut self, entry: CapEntry, name: Option<&str>) -> Result<i32, i64> {
        let handle = self.caps.issue(entry).map_err(|_| errno::EMFILE)?;
        self.active = true;
        if let Some(n) = name {
            self.names.insert(n.to_string(), handle);
        }
        Ok(handle)
    }

    /// Auto-bind all declared module `imports` from named grants already in this powerbox.
    /// Returns `Err(unbound_name)` if any `ImportMode::Required` import lacks a covering grant.
    pub fn bind_imports(&mut self, engine: &Engine) -> Result<(), String> {
        let imports = engine.imports();
        self.import_bindings.resize(imports.len(), None);
        for (i, im) in imports.iter().enumerate() {
            let Some(req_ops) = engine.import_named_ops(i as u32) else {
                return Err(im.name.clone());
            };
            let bound = self.names.get(&im.name).copied().and_then(|h| {
                let (_, entry) = self.caps.get_live(h)?;
                let remap = entry_covers_ops(entry, &req_ops)?;
                Some((h, remap))
            });
            if let Some(b) = bound {
                self.import_bindings[i] = Some(b);
            } else if im.mode == ImportMode::Required {
                return Err(im.name.clone());
            }
        }
        Ok(())
    }
}

/// Extract named `(op_name, FuncType)` list from a `CapEntry` if it is a guest offer.
fn entry_offer_ops(entry: &CapEntry) -> Option<&[(String, FuncType)]> {
    match &entry.kind {
        CapKind::PureOffer(p) => Some(&p.ops),
        CapKind::AnimatedOffer(a) => Some(&a.ops),
        CapKind::LiveOffer(l) => Some(&l.ops),
        _ => None,
    }
}

/// Check if `entry` structurally covers `req_ops`, returning the consumer->provider op remap.
fn entry_covers_ops(entry: &CapEntry, req_ops: &[(String, FuncType)]) -> Option<Vec<u32>> {
    if let Some(prov_ops) = entry_offer_ops(entry) {
        return coverage_remap(req_ops, prov_ops);
    }
    None
}

// ---- Engine metadata helpers (uniform across Bytecode and Cranelift) ---------------------------

impl Engine {
    pub fn types(&self) -> &[TypeEntry] {
        match self {
            Engine::Bytecode(c) => &c.types,
            #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
            Engine::Cranelift(c) => &c.types,
        }
    }

    pub fn imports(&self) -> &[Import] {
        match self {
            Engine::Bytecode(c) => &c.imports,
            #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
            Engine::Cranelift(c) => &c.imports,
        }
    }

    pub fn impl_exports(&self) -> &[ImplExport] {
        match self {
            Engine::Bytecode(c) => &c.impl_exports,
            #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
            Engine::Cranelift(c) => &c.impl_exports,
        }
    }

    pub fn memory_size_log2(&self) -> Option<u8> {
        match self {
            Engine::Bytecode(c) => c.memory_size_log2,
            #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
            Engine::Cranelift(c) => c.memory_size_log2,
        }
    }

    pub fn export_func(&self, name: &str) -> Option<u32> {
        match self {
            Engine::Bytecode(c) => c.export_func(name),
            #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
            Engine::Cranelift(c) => c
                .exports
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, idx)| *idx),
        }
    }

    /// Default entry function when spawned as a §14 child: `"main"`, else `"_start"`, else `0`.
    pub fn child_entry_func(&self) -> u32 {
        self.export_func("main")
            .or_else(|| self.export_func("_start"))
            .unwrap_or(0)
    }

    /// Resolve `TypeEntry::Interface(ty_idx)` into its `(name, FuncType)` op list.
    pub fn interface_named_ops(&self, ty_idx: u32) -> Option<Vec<(String, FuncType)>> {
        let types = self.types();
        match types.get(ty_idx as usize)? {
            TypeEntry::Interface(iface) => {
                let mut out = Vec::with_capacity(iface.len());
                for op in iface {
                    match types.get(op.ty as usize)? {
                        TypeEntry::Func(ft) => out.push((op.name.clone(), ft.clone())),
                        TypeEntry::Interface(_) => return None,
                    }
                }
                Some(out)
            }
            TypeEntry::Func(_) => None,
        }
    }

    /// Resolve declared `imports[import_idx]` into its required `(name, FuncType)` op list.
    pub fn import_named_ops(&self, import_idx: u32) -> Option<Vec<(String, FuncType)>> {
        let im = self.imports().get(import_idx as usize)?;
        match im.shape {
            ImportShape::Func(t) => match self.types().get(t as usize)? {
                TypeEntry::Func(ft) => Some(vec![(im.name.clone(), ft.clone())]),
                TypeEntry::Interface(_) => None,
            },
            ImportShape::Interface(t) => self.interface_named_ops(t),
        }
    }

    /// Compile `module` using the same backend flavor as `self` (used by `ModuleLoader.from_bytes`).
    pub fn compile_same(&self, module: &temen_ir::Module) -> Result<Engine, BuildError> {
        match self {
            Engine::Bytecode(_) => compile_bytecode(module),
            #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
            Engine::Cranelift(c) => crate::compile_cranelift_with_mode(module, c.bound_mode),
        }
    }
}

/// Build a [`CapEntry`] from an [`InitialGrant`] inside `runtime` under `parent_budget`.
pub(crate) fn materialize_grant(
    runtime: &Arc<Runtime>,
    parent_budget: BudgetId,
    grant: &InitialGrant,
    default_cfg: &RunConfig,
) -> Result<CapEntry, Trap> {
    let label = Some(grant.name.clone());
    match &grant.kind {
        GrantKind::Instantiator => Ok(CapEntry {
            type_id: cap_id::INSTANTIATOR,
            label,
            kind: CapKind::Instantiator,
        }),
        GrantKind::ModuleLoader => Ok(CapEntry {
            type_id: cap_id::MODULE_LOADER,
            label,
            kind: CapKind::ModuleLoader,
        }),
        GrantKind::Module(engine) => Ok(CapEntry {
            type_id: cap_id::MODULE,
            label,
            kind: CapKind::Module(engine.clone()),
        }),
        GrantKind::Budget(bid) => Ok(CapEntry {
            type_id: cap_id::BUDGET,
            label,
            kind: CapKind::Budget(*bid),
        }),
        GrantKind::Host {
            type_id,
            inner_handle,
        } => Ok(CapEntry {
            type_id: *type_id,
            label,
            kind: CapKind::Host {
                type_id: *type_id,
                inner_handle: *inner_handle,
            },
        }),
        GrantKind::PureOffer { engine, export_idx } => {
            let imp = engine
                .impl_exports()
                .get(*export_idx as usize)
                .ok_or(Trap::CapFault)?;
            let ops = engine
                .interface_named_ops(imp.interface)
                .ok_or(Trap::CapFault)?;
            let type_id = runtime.intern_iface(&ops);
            Ok(CapEntry {
                type_id,
                label,
                kind: CapKind::PureOffer(Arc::new(PureOffer {
                    engine: engine.clone(),
                    export_idx: *export_idx,
                    type_id,
                    ops,
                    func_indices: imp.ops.clone(),
                })),
            })
        }
        GrantKind::AnimatedOffer {
            engine,
            export_idx,
            policy,
            limits,
        } => {
            let imp = engine
                .impl_exports()
                .get(*export_idx as usize)
                .ok_or(Trap::CapFault)?;
            let ops = engine
                .interface_named_ops(imp.interface)
                .ok_or(Trap::CapFault)?;
            let type_id = runtime.intern_iface(&ops);
            let resolved_policy = policy.unwrap_or(if imp.threaded {
                OfferPolicy::Threaded
            } else {
                OfferPolicy::Single
            });
            let prov_budget = if let Some(lim) = limits {
                runtime
                    .budgets
                    .split(parent_budget, *lim)
                    .ok_or(Trap::MemoryFault)?
            } else {
                parent_budget
            };
            let prov_world = DomainWorld::new_in_runtime(
                Arc::clone(runtime),
                engine.clone(),
                prov_budget,
                None,
                default_cfg.fuel_chunk,
                default_cfg.quantum,
                default_cfg.reserved_size_log2,
                Arc::clone(&default_cfg.hooks),
                Arc::clone(&default_cfg.caps),
                Vec::new(),
            )?;
            Ok(CapEntry {
                type_id,
                label,
                kind: CapKind::AnimatedOffer(Arc::new(AnimatedProvider {
                    world: prov_world,
                    export_idx: *export_idx,
                    type_id,
                    policy: resolved_policy,
                    ops,
                    func_indices: imp.ops.clone(),
                    busy: Arc::new(AtomicBool::new(false)),
                    poisoned: AtomicBool::new(false),
                })),
            })
        }
    }
}

/// Build a [`CapEntry`] representing a `LiveOffer` over `target`'s `impl_exports[export_idx]`.
fn make_live_offer_entry(
    runtime: &Arc<Runtime>,
    target: &Arc<DomainWorld>,
    export_idx: u32,
    label: Option<String>,
) -> Result<CapEntry, i64> {
    let imp = target
        .engine
        .impl_exports()
        .get(export_idx as usize)
        .ok_or(errno::EINVAL)?;
    let ops = target
        .engine
        .interface_named_ops(imp.interface)
        .ok_or(errno::EINVAL)?;
    let type_id = runtime.intern_iface(&ops);
    Ok(CapEntry {
        type_id,
        label,
        kind: CapKind::LiveOffer(Arc::new(LiveOffer {
            target: Arc::clone(target),
            export_idx,
            type_id,
            ops,
            func_indices: imp.ops.clone(),
        })),
    })
}

/// Unified capability dispatch entry point shared by BOTH `Engine::Bytecode` (`driver.rs`) and
/// `Engine::Cranelift` (`cranelift.rs`) (Invariant 15).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_cap_call(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    handle: i32,
    type_id: u32,
    op: u32,
    args: &[i64],
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
) -> CapOutcome {
    // 1. Reflection & self-service (`CAP_SELF_TYPE_ID`).
    if type_id == CAP_SELF_TYPE_ID {
        return dispatch_self(world, carrier_id, ctx, op, args, fuel, tls, parallel);
    }

    // 2. Runtime rebind (`Inst::ImportAttach`).
    if type_id == CAP_IMPORT_ATTACH_TYPE_ID {
        return dispatch_import_attach(world, op, args);
    }

    // 3. Bound import call (`Inst::CallImport` / `Inst::CallSym`).
    if type_id == CAP_IMPORT_TYPE_ID {
        let import_idx = (op & 0xFFFF) as usize;
        let op_idx = (op >> 16) as usize;
        let binding = {
            let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
            pb.import_bindings
                .get(import_idx)
                .and_then(|b| b.as_ref())
                .and_then(|(h, remap)| {
                    let &mapped = remap.get(op_idx)?;
                    let (_, entry) = pb.caps.get_live(*h)?;
                    Some((entry.clone(), mapped))
                })
        };
        let Some((entry, mapped_op)) = binding else {
            return CapOutcome::Trap(Trap::CapFault);
        };
        return invoke_offer_entry(
            world, carrier_id, ctx, kind, &entry, mapped_op, args, fuel, tls, parallel,
        );
    }

    // 4. Dynamic handle call (`Inst::CallImportDyn`).
    if type_id == CAP_DYN_TYPE_ID {
        let ty_idx = op & 0xFFFF;
        let op_idx = (op >> 16) as usize;
        let Some(req_ops) = world.engine.interface_named_ops(ty_idx) else {
            return CapOutcome::Trap(Trap::CapFault);
        };
        let resolved = {
            let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
            match pb.caps.name(handle) {
                Named::Live(slot) => {
                    let entry = pb.caps.get(slot).unwrap().clone();
                    entry_covers_ops(&entry, &req_ops)
                        .and_then(|remap| remap.get(op_idx).copied().map(|m| (entry, m)))
                }
                Named::Spent | Named::Forged => None,
            }
        };
        let Some((entry, mapped_op)) = resolved else {
            return CapOutcome::Trap(Trap::CapFault);
        };
        return invoke_offer_entry(
            world, carrier_id, ctx, kind, &entry, mapped_op, args, fuel, tls, parallel,
        );
    }

    // 5. Powerbox lookup for explicit `call.cap` handles.
    let lookup = {
        let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
        let active = pb.active;
        let named = pb.caps.name(handle);
        let entry = match named {
            Named::Live(slot) => pb.caps.get(slot).cloned(),
            _ => None,
        };
        (active, named, entry)
    };

    match lookup {
        (_, Named::Live(_), Some(entry)) => {
            if entry.type_id != type_id {
                return CapOutcome::Trap(Trap::CapFault);
            }
            dispatch_powerbox_entry(
                world, carrier_id, ctx, kind, handle, &entry, op, args, fuel, tls, parallel,
            )
        }
        (_, Named::Spent, _) => CapOutcome::Ready(vec![errno::EBADF]),
        (active, Named::Forged, _) => {
            let is_builtin = matches!(
                type_id,
                cap_id::INSTANTIATOR | cap_id::MODULE_LOADER | cap_id::MODULE | cap_id::BUDGET
            );
            if active && is_builtin {
                return CapOutcome::Trap(Trap::CapFault);
            }
            // Fall through to embedder-provided `RunConfig::caps` (preserves all direct-CapHandler
            // tests and custom host capabilities).
            world.caps.call(
                world.domain.id,
                ctx,
                handle,
                type_id,
                op,
                args,
                world.guest_mem(),
            )
        }
        _ => CapOutcome::Trap(Trap::CapFault),
    }
}

// ---- `CAP_SELF_TYPE_ID` reflection & live-callee serving (`svc.poll` / `svc.wait`) -------------

#[allow(clippy::too_many_arguments)]
fn dispatch_self(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    op: u32,
    args: &[i64],
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
) -> CapOutcome {
    match op {
        // op 0: `self.count() -> i32`
        0 => {
            let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
            let count = pb.caps.live().count() as i64;
            CapOutcome::Ready(vec![count])
        }
        // op 1: `self.get(idx) -> (handle, type_id)`
        1 => {
            let idx = *args.first().unwrap_or(&-1);
            if idx < 0 {
                return CapOutcome::Ready(vec![errno::EINVAL, 0]);
            }
            let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
            let res = if let Some((slot, entry)) = pb.caps.live().nth(idx as usize) {
                let h = pb.caps.handle(slot);
                CapOutcome::Ready(vec![i64::from(h), i64::from(entry.type_id)])
            } else {
                CapOutcome::Ready(vec![errno::EINVAL, 0])
            };
            res
        }
        // op 2: `self.resolve(ptr, len) -> handle | -EINVAL | -EFAULT`
        2 => {
            let Some(mem) = world.guest_mem() else {
                return CapOutcome::Ready(vec![errno::EFAULT]);
            };
            let ptr = *args.first().unwrap_or(&0) as u64;
            let len = *args.get(1).unwrap_or(&0) as u64;
            if len > MAX_GRANT_NAME as u64 {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let mut buf = vec![0u8; len as usize];
            if mem.read_bytes(ptr, &mut buf).is_err() {
                return CapOutcome::Ready(vec![errno::EFAULT]);
            }
            let Ok(name) = std::str::from_utf8(&buf) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
            let res = pb
                .names
                .get(name)
                .copied()
                .filter(|&h| pb.caps.get_live(h).is_some())
                .map_or(errno::EINVAL, i64::from);
            CapOutcome::Ready(vec![res])
        }
        // op 3: `self.label(h, ptr, cap) -> len | 0 | -EFAULT`
        3 => {
            let h = *args.first().unwrap_or(&0) as i32;
            let ptr = *args.get(1).unwrap_or(&0) as u64;
            let cap = *args.get(2).unwrap_or(&0) as u64;
            let label = {
                let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
                pb.caps.get_live(h).and_then(|(_, e)| e.label.clone())
            };
            let Some(label) = label else {
                return CapOutcome::Ready(vec![0]);
            };
            let len = label.len() as u64;
            if len <= cap {
                let Some(mem) = world.guest_mem() else {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                };
                if mem.write_bytes(ptr, label.as_bytes()).is_err() {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                }
            }
            CapOutcome::Ready(vec![len as i64])
        }
        // op 9: `svc.poll() -> 1 | 0 | -EPIPE`
        9 => match world.serve.try_pop() {
            Ok(Some(req)) => run_serve_request(world, carrier_id, req, fuel, tls, parallel),
            Ok(None) => CapOutcome::Ready(vec![0]),
            Err(e) => CapOutcome::Ready(vec![e]),
        },
        // op 10: `svc.wait([timeout_ns]) -> 1 | 0 | -EPIPE`
        10 => match world.serve.try_pop() {
            Ok(Some(req)) => run_serve_request(world, carrier_id, req, fuel, tls, parallel),
            Err(e) => CapOutcome::Ready(vec![e]),
            Ok(None) => {
                let timeout_ns = args.first().copied();
                if timeout_ns == Some(0) {
                    return CapOutcome::Ready(vec![0]);
                }
                let deadline = timeout_ns.and_then(|ns| (ns > 0).then_some(ns as u64));
                let key = WaitKey::Object(world.serve.inbox_waitable());
                world
                    .runtime
                    .register_wait_check(key, WaitCheck::ServeInbox(Arc::clone(&world.serve)));
                CapOutcome::Park {
                    key,
                    deadline,
                    interruptible: true,
                }
            }
        },
        // op 13: `fuel.remaining() -> i64`
        13 => {
            if !world.metered {
                return CapOutcome::Ready(vec![i64::MAX]);
            }
            let budget_rem = world
                .budgets
                .remaining(world.domain.budget)
                .map_or(0, |l| l.fuel);
            let total = budget_rem.saturating_add(fuel.remaining);
            CapOutcome::Ready(vec![total.min(i64::MAX as u64) as i64])
        }
        // op 17: `self.list(ptr, cap) -> len | -EFAULT` (packed `{h:i32, tid:u32, len:u32, bytes}`)
        17 => {
            let ptr = *args.first().unwrap_or(&0) as u64;
            let cap = *args.get(1).unwrap_or(&0) as u64;
            let mut rows: Vec<(i32, u32, String)> = {
                let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
                pb.names
                    .iter()
                    .filter_map(|(name, &h)| {
                        let (_, entry) = pb.caps.get_live(h)?;
                        Some((h, entry.type_id, name.clone()))
                    })
                    .collect()
            };
            rows.sort_by(|a, b| a.2.cmp(&b.2));
            let mut buf = Vec::new();
            for (h, tid, name) in &rows {
                buf.extend_from_slice(&h.to_le_bytes());
                buf.extend_from_slice(&tid.to_le_bytes());
                buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
                buf.extend_from_slice(name.as_bytes());
            }
            let len = buf.len() as u64;
            if len <= cap {
                let Some(mem) = world.guest_mem() else {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                };
                if mem.write_bytes(ptr, &buf).is_err() {
                    return CapOutcome::Ready(vec![errno::EFAULT]);
                }
            }
            CapOutcome::Ready(vec![len as i64])
        }
        // op 19: `self.parallelism() -> i64` (D66 ceiling)
        19 => {
            let cap = world.budgets.lanes_cap(world.domain.budget);
            CapOutcome::Ready(vec![i64::from(cap)])
        }
        // Packed reflection ops: low byte 6 (`type_id`), 7 (`covers`), 8 (`export.handle`)
        packed => match packed & 0xFF {
            6 => {
                let ty = packed >> 8;
                let Some(ops) = world.engine.interface_named_ops(ty) else {
                    return CapOutcome::Trap(Trap::CapFault);
                };
                let id = world.runtime.intern_iface(&ops);
                CapOutcome::Ready(vec![i64::from(id)])
            }
            7 => {
                let ty = packed >> 8;
                let h = *args.first().unwrap_or(&0) as i32;
                let Some(req_ops) = world.engine.interface_named_ops(ty) else {
                    return CapOutcome::Trap(Trap::CapFault);
                };
                let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
                let covers = match pb.caps.name(h) {
                    Named::Live(slot) => {
                        let entry = pb.caps.get(slot).unwrap();
                        i64::from(entry_covers_ops(entry, &req_ops).is_some())
                    }
                    Named::Spent | Named::Forged => 0,
                };
                CapOutcome::Ready(vec![covers])
            }
            8 => {
                let export_idx = packed >> 8;
                let mut pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(&h) = pb.self_export_handles.get(&export_idx) {
                    if pb.caps.get_live(h).is_some() {
                        return CapOutcome::Ready(vec![i64::from(h)]);
                    }
                }
                let entry = match make_live_offer_entry(&world.runtime, world, export_idx, None) {
                    Ok(e) => e,
                    Err(e) => return CapOutcome::Ready(vec![e]),
                };
                match pb.insert(entry, None) {
                    Ok(h) => {
                        pb.self_export_handles.insert(export_idx, h);
                        CapOutcome::Ready(vec![i64::from(h)])
                    }
                    Err(e) => CapOutcome::Ready(vec![e]),
                }
            }
            _ => {
                let _ = ctx;
                CapOutcome::Trap(Trap::CapFault)
            }
        },
    }
}

/// Execute one popped [`SvcRequest`] inside `world` as `ContextKind::ServeHandler(req.call_id)`
/// and deliver its [`SvcReply`] back to the parked caller.
fn run_serve_request(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    req: SvcRequest,
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
) -> CapOutcome {
    let func_idx = world
        .engine
        .impl_exports()
        .get(req.export_idx as usize)
        .and_then(|ie| ie.ops.get(req.op as usize).copied());
    let Some(func_idx) = func_idx else {
        world
            .serve
            .complete(&world.waits, &req, SvcReply::Err(errno::EINVAL));
        return CapOutcome::Ready(vec![1]);
    };

    let ctx_kind = ContextKind::ServeHandler(req.call_id);
    match run_inline_func(
        world, world, func_idx, &req.args, fuel, tls, carrier_id, parallel, None, ctx_kind, false,
    ) {
        InlineOutcome::Returned(vals) => {
            world.serve.complete(&world.waits, &req, SvcReply::Ok(vals));
            CapOutcome::Ready(vec![1])
        }
        InlineOutcome::Trapped(t) => {
            world
                .serve
                .complete(&world.waits, &req, SvcReply::Trapped(t));
            // Invariant 6: a trap inside a ServeHandler ends the server domain (caller gets -EPIPE).
            world.finish_domain(ContextExit::Trapped(t));
            CapOutcome::Trap(t)
        }
        InlineOutcome::Parked { .. } => {
            // `allow_park_handback = false` for ServeHandler.
            unreachable!("ServeHandler ran with allow_park_handback = false")
        }
    }
}

// ---- `CAP_IMPORT_ATTACH_TYPE_ID` ---------------------------------------------------------------

fn dispatch_import_attach(world: &Arc<DomainWorld>, import_idx: u32, args: &[i64]) -> CapOutcome {
    let slot = import_idx as usize;
    let Some(im) = world.engine.imports().get(slot) else {
        return CapOutcome::Trap(Trap::CapFault);
    };
    if im.mode != ImportMode::Rebindable {
        return CapOutcome::Trap(Trap::CapFault);
    }
    let Some(req_ops) = world.engine.import_named_ops(import_idx) else {
        return CapOutcome::Trap(Trap::CapFault);
    };
    let new_handle = *args.first().unwrap_or(&0) as i32;
    let mut pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
    let Some((_, entry)) = pb.caps.get_live(new_handle) else {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    };
    let Some(remap) = entry_covers_ops(entry, &req_ops) else {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    };
    if pb.import_bindings.len() <= slot {
        pb.import_bindings.resize(slot + 1, None);
    }
    pb.import_bindings[slot] = Some((new_handle, remap));
    CapOutcome::Ready(vec![0])
}

// ---- Built-in capability dispatch (`Instantiator`, `ModuleLoader`, `Module`, `Budget`, `Host`) -

#[allow(clippy::too_many_arguments)]
fn dispatch_powerbox_entry(
    world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    handle: i32,
    entry: &CapEntry,
    op: u32,
    args: &[i64],
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
) -> CapOutcome {
    match &entry.kind {
        CapKind::Instantiator => dispatch_instantiator(world, op, args),
        CapKind::ModuleLoader => dispatch_module_loader(world, op, args),
        CapKind::Module(engine) => dispatch_module_cap(engine, op),
        CapKind::Budget(bid) => dispatch_budget(world, handle, *bid, op, args),
        CapKind::Host {
            type_id,
            inner_handle,
        } => world.caps.call(
            world.domain.id,
            ctx,
            *inner_handle,
            *type_id,
            op,
            args,
            world.guest_mem(),
        ),
        CapKind::PureOffer(_) | CapKind::AnimatedOffer(_) | CapKind::LiveOffer(_) => {
            invoke_offer_entry(
                world, carrier_id, ctx, kind, entry, op, args, fuel, tls, parallel,
            )
        }
    }
}

// ---- `ModuleLoader` (cap_id 7) & `Module` (cap_id 8) -------------------------------------------

fn dispatch_module_loader(world: &Arc<DomainWorld>, op: u32, args: &[i64]) -> CapOutcome {
    if op != 0 {
        return CapOutcome::Trap(Trap::CapFault);
    }
    let Some(mem) = world.guest_mem() else {
        return CapOutcome::Ready(vec![errno::EFAULT]);
    };
    let ptr = *args.first().unwrap_or(&0) as u64;
    let len = *args.get(1).unwrap_or(&0) as u64;
    if len == 0 || len > 16 * 1024 * 1024 {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    }
    let mut bytes = vec![0u8; len as usize];
    if mem.read_bytes(ptr, &mut bytes).is_err() {
        return CapOutcome::Ready(vec![errno::EFAULT]);
    }
    let Ok(module) = decode_ir(&bytes) else {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    };
    let Ok(compiled) = world.engine.compile_same(&module) else {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    };
    let mut pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
    let entry = CapEntry {
        type_id: cap_id::MODULE,
        label: None,
        kind: CapKind::Module(compiled),
    };
    match pb.insert(entry, None) {
        Ok(h) => CapOutcome::Ready(vec![i64::from(h)]),
        Err(e) => CapOutcome::Ready(vec![e]),
    }
}

fn dispatch_module_cap(engine: &Engine, op: u32) -> CapOutcome {
    match op {
        // op 1: `window() -> size_log2 | -EINVAL`
        1 => CapOutcome::Ready(vec![engine
            .memory_size_log2()
            .map_or(errno::EINVAL, i64::from)]),
        _ => CapOutcome::Trap(Trap::CapFault),
    }
}

// ---- `Budget` (cap_id 14) ----------------------------------------------------------------------

fn dispatch_budget(
    world: &Arc<DomainWorld>,
    handle: i32,
    bid: BudgetId,
    op: u32,
    args: &[i64],
) -> CapOutcome {
    match op {
        // op 0: `split(fuel, mem, tasks[, _ch[, lanes]]) -> handle | -errno`
        0 => {
            let opt_u64 = |i: usize| -> u64 {
                let v = *args.get(i).unwrap_or(&-1);
                if v < 0 {
                    u64::MAX
                } else {
                    v as u64
                }
            };
            let lanes = args.get(4).copied().map_or(u32::MAX, |v| {
                if v < 0 {
                    u32::MAX
                } else {
                    (v as u64).min(u64::from(u32::MAX)) as u32
                }
            });
            let req = Limits {
                fuel: opt_u64(0),
                mem: opt_u64(1),
                tasks: opt_u64(2),
                lanes,
            };
            let Some(child_bid) = world.budgets.split(bid, req) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let mut pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
            let entry = CapEntry {
                type_id: cap_id::BUDGET,
                label: None,
                kind: CapKind::Budget(child_bid),
            };
            match pb.insert(entry, None) {
                Ok(h) => CapOutcome::Ready(vec![i64::from(h)]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }
        // op 1: `read(field) -> room | -EINVAL` (`0` fuel, `1` mem, `2` tasks, `4` lanes)
        1 => {
            let field = *args.first().unwrap_or(&-1);
            let Some(room) = world.budgets.read_guest(bid) else {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            };
            let val = match field {
                0 => room.fuel.min(i64::MAX as u64) as i64,
                1 => room.mem.min(i64::MAX as u64) as i64,
                2 => room.tasks.min(i64::MAX as u64) as i64,
                4 => i64::from(room.lanes),
                _ => errno::EINVAL,
            };
            CapOutcome::Ready(vec![val])
        }
        // op 2: `transfer(dst_h, fuel, mem, tasks[, lanes]) -> 0 | -errno`
        2 => {
            let dst_h = *args.first().unwrap_or(&0) as i32;
            let target_bid = {
                let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
                match pb.caps.name(dst_h) {
                    Named::Live(slot) => match pb.caps.get(slot).unwrap().kind {
                        CapKind::Budget(b) => Some(b),
                        _ => return CapOutcome::Ready(vec![errno::EINVAL]),
                    },
                    Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
                    Named::Forged => return CapOutcome::Trap(Trap::CapFault),
                }
            };
            let target_bid = target_bid.unwrap();
            let opt_u64 = |i: usize| -> u64 {
                let v = *args.get(i).unwrap_or(&0);
                if v < 0 {
                    u64::MAX
                } else {
                    v as u64
                }
            };
            let lanes = args.get(4).copied().map_or(0, |v| {
                if v < 0 {
                    u32::MAX
                } else {
                    (v as u64).min(u64::from(u32::MAX)) as u32
                }
            });
            let lim = Limits {
                fuel: opt_u64(1),
                mem: opt_u64(2),
                tasks: opt_u64(3),
                lanes,
            };
            if world.budgets.transfer(bid, target_bid, lim) {
                CapOutcome::Ready(vec![0])
            } else {
                CapOutcome::Ready(vec![errno::EINVAL])
            }
        }
        // op 3: `close() -> 0 | -EINVAL`
        3 => {
            if !world.budgets.close(bid) {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let mut pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
            if let Named::Live(slot) = pb.caps.name(handle) {
                pb.caps.retire(slot);
            }
            CapOutcome::Ready(vec![0])
        }
        _ => CapOutcome::Trap(Trap::CapFault),
    }
}

// ---- `Instantiator` (cap_id 6 — §14 detached children) -----------------------------------------

fn dispatch_instantiator(world: &Arc<DomainWorld>, op: u32, args: &[i64]) -> CapOutcome {
    match op {
        // op 17: `instantiate_rec(rec_ptr) -> child_handle | -errno`
        17 => dispatch_instantiate_rec(world, *args.first().unwrap_or(&0) as u64),

        // op 1: `join(child) -> (status, value)`
        1 => {
            let child_h = *args.first().unwrap_or(&0) as i32;
            let (slot, child_world, join_waitable) = {
                let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
                match pb.children.name(child_h) {
                    Named::Forged => return CapOutcome::Trap(Trap::ThreadFault),
                    Named::Spent => return CapOutcome::Ready(vec![errno::EBADF, 0]),
                    Named::Live(slot) => {
                        let c = pb.children.get(slot).unwrap();
                        (slot, Arc::clone(&c.world), c.join_waitable)
                    }
                }
            };
            if let Some(exit) = child_world.domain.terminal_exit() {
                // Retire handle and remove from owned_children.
                let mut pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
                let _ = pb.children.retire(slot);
                pb.owned_children
                    .retain(|c| c.domain.id != child_world.domain.id);
                let (status, val) = match exit {
                    ContextExit::Returned(v) => (0i64, v.first().copied().unwrap_or(0)),
                    ContextExit::Trapped(t) => (t.code(), 0),
                    ContextExit::Exited(code) => (Trap::Exit(code).code(), 0),
                };
                return CapOutcome::Ready(vec![status, val]);
            }
            let key = WaitKey::Object(join_waitable);
            world
                .runtime
                .register_wait_check(key, WaitCheck::ChildExit(Arc::clone(&child_world.domain)));
            CapOutcome::Park {
                key,
                deadline: None,
                interruptible: true,
            }
        }

        // op 9: `poll(child) -> 0 (running) | 1 (returned) | 2 (trapped) | -EBADF`
        9 => {
            let child_h = *args.first().unwrap_or(&0) as i32;
            let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
            match pb.children.name(child_h) {
                Named::Forged => CapOutcome::Trap(Trap::ThreadFault),
                Named::Spent => CapOutcome::Ready(vec![errno::EBADF]),
                Named::Live(slot) => {
                    let c = pb.children.get(slot).unwrap();
                    let status = match c.world.domain.terminal_exit() {
                        None => 0,
                        Some(ContextExit::Returned(_)) => 1,
                        Some(ContextExit::Trapped(_) | ContextExit::Exited(_)) => 2,
                    };
                    CapOutcome::Ready(vec![status])
                }
            }
        }

        // op 10: `detach(child) -> 0 | -EBADF`
        10 => {
            let child_h = *args.first().unwrap_or(&0) as i32;
            let mut pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
            match pb.children.name(child_h) {
                Named::Forged => CapOutcome::Trap(Trap::ThreadFault),
                Named::Spent => CapOutcome::Ready(vec![errno::EBADF]),
                Named::Live(slot) => {
                    if let Some(c) = pb.children.retire(slot) {
                        pb.owned_children
                            .retain(|ch| ch.domain.id != c.world.domain.id);
                    }
                    CapOutcome::Ready(vec![0])
                }
            }
        }

        // op 12: `kill(child) -> 0 | -EBADF`
        12 => {
            let child_h = *args.first().unwrap_or(&0) as i32;
            let child_world = {
                let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
                match pb.children.name(child_h) {
                    Named::Forged => return CapOutcome::Trap(Trap::ThreadFault),
                    Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
                    Named::Live(slot) => Arc::clone(&pb.children.get(slot).unwrap().world),
                }
            };
            child_world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
            CapOutcome::Ready(vec![0])
        }

        // op 14: `child_offer(child, export_idx) -> handle | -errno`
        14 => {
            let child_h = *args.first().unwrap_or(&0) as i32;
            let export_idx = *args.get(1).unwrap_or(&-1);
            if export_idx < 0 || export_idx > i64::from(u32::MAX) {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let child_world = {
                let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
                match pb.children.name(child_h) {
                    Named::Forged => return CapOutcome::Trap(Trap::ThreadFault),
                    Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
                    Named::Live(slot) => Arc::clone(&pb.children.get(slot).unwrap().world),
                }
            };
            if child_world.domain.terminal_exit().is_some() {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let entry = match make_live_offer_entry(
                &world.runtime,
                &child_world,
                export_idx as u32,
                None,
            ) {
                Ok(e) => e,
                Err(e) => return CapOutcome::Ready(vec![e]),
            };
            let mut pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
            match pb.insert(entry, None) {
                Ok(h) => CapOutcome::Ready(vec![i64::from(h)]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }

        // op 19: `grant(child, handle) -> child_handle | -errno` (Invariant 3 subset attenuation)
        19 => {
            let child_h = *args.first().unwrap_or(&0) as i32;
            let cap_h = *args.get(1).unwrap_or(&0) as i32;
            let (child_world, cap_entry) = {
                let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
                let cw = match pb.children.name(child_h) {
                    Named::Forged => return CapOutcome::Trap(Trap::ThreadFault),
                    Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
                    Named::Live(slot) => Arc::clone(&pb.children.get(slot).unwrap().world),
                };
                let ce = match pb.caps.name(cap_h) {
                    Named::Forged => return CapOutcome::Trap(Trap::CapFault),
                    Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
                    Named::Live(slot) => pb.caps.get(slot).unwrap().clone(),
                };
                (cw, ce)
            };
            if child_world.domain.terminal_exit().is_some() {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
            let mut child_pb = child_world
                .powerbox
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match child_pb.insert(cap_entry, None) {
                Ok(h) => CapOutcome::Ready(vec![i64::from(h)]),
                Err(e) => CapOutcome::Ready(vec![e]),
            }
        }

        _ => CapOutcome::Trap(Trap::CapFault),
    }
}

fn dispatch_instantiate_rec(world: &Arc<DomainWorld>, rec_ptr: u64) -> CapOutcome {
    let Some(mem) = world.guest_mem() else {
        return CapOutcome::Ready(vec![errno::EFAULT]);
    };
    let mut rec_bytes = [0u8; SPAWN_REC_LEN];
    if mem.read_bytes(rec_ptr, &mut rec_bytes).is_err() {
        return CapOutcome::Ready(vec![errno::EFAULT]);
    }
    let Some(rec) = SpawnRec::parse(&rec_bytes) else {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    };
    if rec.grants_n > MAX_SPAWN_GRANTS {
        return CapOutcome::Trap(Trap::CapFault);
    }

    // 1. Resolve module handle and optional budget handle from caller's powerbox.
    let (child_engine, child_budget) = {
        let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
        let eng = match pb.caps.name(rec.modh) {
            Named::Forged => return CapOutcome::Trap(Trap::CapFault),
            Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
            Named::Live(slot) => match &pb.caps.get(slot).unwrap().kind {
                CapKind::Module(e) => e.clone(),
                _ => return CapOutcome::Ready(vec![errno::EINVAL]),
            },
        };
        let bid = if rec.budget == 0 {
            world.domain.budget
        } else {
            match pb.caps.name(rec.budget) {
                Named::Forged => return CapOutcome::Trap(Trap::CapFault),
                Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
                Named::Live(slot) => match pb.caps.get(slot).unwrap().kind {
                    CapKind::Budget(b) => b,
                    _ => return CapOutcome::Ready(vec![errno::EINVAL]),
                },
            }
        };
        (eng, bid)
    };

    // 2. Validate window size override.
    let size_override = if rec.size_log2 == 0 {
        None
    } else if (12..=32).contains(&rec.size_log2) {
        let req_log2 = rec.size_log2 as u8;
        if let Some(decl) = child_engine.memory_size_log2() {
            if req_log2 < decl {
                return CapOutcome::Ready(vec![errno::EINVAL]);
            }
        }
        Some(req_log2)
    } else {
        return CapOutcome::Ready(vec![errno::EINVAL]);
    };

    // 3. Parse named grant records from caller's guest memory (16 bytes each).
    let mut child_grants: Vec<(String, CapEntry)> = Vec::with_capacity(rec.grants_n as usize);
    for i in 0..rec.grants_n {
        let Some(off) = i
            .checked_mul(16)
            .and_then(|d| rec.grants_ptr.checked_add(d))
        else {
            return CapOutcome::Ready(vec![errno::EFAULT]);
        };
        let mut raw = [0u8; 16];
        if mem.read_bytes(off, &mut raw).is_err() {
            return CapOutcome::Ready(vec![errno::EFAULT]);
        }
        let name_off = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as u64;
        let name_len = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
        if name_len > MAX_GRANT_NAME {
            return CapOutcome::Trap(Trap::CapFault);
        }
        let g_handle = i32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let mut name_buf = vec![0u8; name_len];
        if mem.read_bytes(name_off, &mut name_buf).is_err() {
            return CapOutcome::Ready(vec![errno::EFAULT]);
        }
        let Ok(name) = String::from_utf8(name_buf) else {
            return CapOutcome::Trap(Trap::CapFault);
        };

        let entry = if (g_handle as u32) & GRANT_SERVE_LIVE_TAG != 0 {
            let export_idx = (g_handle as u32) & !GRANT_SERVE_LIVE_TAG;
            match make_live_offer_entry(&world.runtime, world, export_idx, Some(name.clone())) {
                Ok(e) => e,
                Err(e) => return CapOutcome::Ready(vec![e]),
            }
        } else {
            let pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
            match pb.caps.name(g_handle) {
                Named::Forged => return CapOutcome::Trap(Trap::CapFault),
                Named::Spent => return CapOutcome::Ready(vec![errno::EBADF]),
                Named::Live(slot) => {
                    let mut cloned = pb.caps.get(slot).unwrap().clone();
                    cloned.label = Some(name.clone());
                    cloned
                }
            }
        };
        child_grants.push((name, entry));
    }

    // 4. Validate optional spawn args buffer bounds.
    if rec.args.1 > 0 {
        let mut tmp = vec![0u8; rec.args.1.min(64 * 1024) as usize];
        if mem.read_bytes(rec.args.0, &mut tmp).is_err() {
            return CapOutcome::Ready(vec![errno::EFAULT]);
        }
    }

    // 5. Enforce D66 parallelism lane before spawning concurrent OS-thread child.
    let is_parallel_child = match &child_engine {
        Engine::Bytecode(_) => !matches!(world.runtime.mode, RunMode::Cooperative),
        #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
        Engine::Cranelift(_) => true,
    };
    let lane_guard = if is_parallel_child {
        match LaneGuard::acquire(&world.runtime.budgets, child_budget) {
            Some(g) => Some(g),
            None => return CapOutcome::Ready(vec![errno::EAGAIN]),
        }
    } else if world.runtime.budgets.lanes_cap(child_budget) == 0 {
        return CapOutcome::Ready(vec![errno::EAGAIN]);
    } else {
        None
    };

    // 6. Construct child DomainWorld sharing this Runtime & BudgetTree.
    let join_waitable = world.runtime.alloc_waitable();
    let child_world = match DomainWorld::new_in_runtime(
        Arc::clone(&world.runtime),
        child_engine,
        child_budget,
        size_override,
        world.fuel_chunk,
        world.quantum,
        world.reserved_size_log2,
        Arc::clone(world.domain.hooks()),
        Arc::clone(&world.caps),
        child_grants,
    ) {
        Ok(w) => w,
        Err(Trap::MemoryFault) => return CapOutcome::Ready(vec![errno::ENOMEM]),
        Err(Trap::ThreadFault) => return CapOutcome::Ready(vec![errno::EAGAIN]),
        Err(Trap::CapFault) => return CapOutcome::Ready(vec![errno::ENOENT]),
        Err(_) => return CapOutcome::Ready(vec![errno::EINVAL]),
    };
    child_world.set_join_waitable(join_waitable);

    // 7. Register child handle in parent's table before launching execution.
    let child_handle = {
        let mut pb = world.powerbox.lock().unwrap_or_else(|e| e.into_inner());
        let res = pb.children.issue(ChildEntry {
            world: Arc::clone(&child_world),
            join_waitable,
        });
        match res {
            Ok(h) => {
                pb.owned_children.push(Arc::clone(&child_world));
                h
            }
            Err(_) => {
                child_world.finish_domain(ContextExit::Trapped(Trap::ThreadFault));
                return CapOutcome::Ready(vec![errno::EMFILE]);
            }
        }
    };

    // 8. Launch child domain (cooperative queue or OS thread with D66 LaneGuard).
    spawn_child_domain(world, child_world, lane_guard);
    CapOutcome::Ready(vec![i64::from(child_handle)])
}

// ---- Offer Invocation (`PureOffer`, `AnimatedOffer`, `LiveOffer`) ------------------------------

/// RAII release guard for `OfferPolicy::Single`'s `busy` gate.
struct SingleBusyGuard {
    busy: Arc<AtomicBool>,
    armed: bool,
}

impl SingleBusyGuard {
    fn try_enter(busy: &Arc<AtomicBool>) -> Option<SingleBusyGuard> {
        if busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            Some(SingleBusyGuard {
                busy: Arc::clone(busy),
                armed: true,
            })
        } else {
            None
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for SingleBusyGuard {
    fn drop(&mut self) {
        if self.armed {
            self.busy.store(false, Ordering::Release);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn invoke_offer_entry(
    caller_world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    entry: &CapEntry,
    mapped_op: u32,
    args: &[i64],
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
) -> CapOutcome {
    match &entry.kind {
        CapKind::PureOffer(pure) => {
            let Some(&func_idx) = pure.func_indices.get(mapped_op as usize) else {
                return CapOutcome::Trap(Trap::CapFault);
            };
            // Pure offer: stateless fresh domain world per call, caller pays fuel.
            let pure_world = match DomainWorld::new_in_runtime(
                Arc::clone(&caller_world.runtime),
                pure.engine.clone(),
                caller_world.domain.budget,
                None,
                caller_world.fuel_chunk,
                caller_world.quantum,
                caller_world.reserved_size_log2,
                Arc::clone(caller_world.domain.hooks()),
                Arc::clone(&caller_world.caps),
                Vec::new(),
            ) {
                Ok(w) => w,
                Err(_) => return CapOutcome::Ready(vec![errno::ENOMEM]),
            };
            let out = run_inline_func(
                &pure_world,
                caller_world,
                func_idx,
                args,
                fuel,
                tls,
                carrier_id,
                parallel,
                None,
                kind,
                false,
            );
            pure_world.finish_domain(ContextExit::Returned(Vec::new()));
            match out {
                InlineOutcome::Returned(vals) => CapOutcome::Ready(vals),
                InlineOutcome::Trapped(Trap::OutOfFuel) => CapOutcome::Trap(Trap::OutOfFuel),
                InlineOutcome::Trapped(_) => CapOutcome::Ready(vec![errno::EPIPE]),
                InlineOutcome::Parked { .. } => CapOutcome::Ready(vec![errno::EAGAIN]),
            }
        }

        CapKind::AnimatedOffer(provider) => invoke_animated_offer(
            caller_world,
            carrier_id,
            ctx,
            kind,
            provider,
            mapped_op,
            args,
            fuel,
            tls,
            parallel,
        ),

        CapKind::LiveOffer(live) => invoke_live_offer(
            caller_world,
            carrier_id,
            ctx,
            kind,
            live,
            mapped_op,
            args,
            fuel,
            tls,
            parallel,
        ),

        _ => CapOutcome::Trap(Trap::CapFault),
    }
}

#[allow(clippy::too_many_arguments)]
fn invoke_animated_offer(
    caller_world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    provider: &Arc<AnimatedProvider>,
    mapped_op: u32,
    args: &[i64],
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
) -> CapOutcome {
    if provider.poisoned.load(Ordering::Acquire) {
        return CapOutcome::Ready(vec![errno::EPIPE]);
    }
    let Some(&func_idx) = provider.func_indices.get(mapped_op as usize) else {
        return CapOutcome::Trap(Trap::CapFault);
    };

    // Check if this context is resuming a previously parked animated call (`OfferParked`).
    let resumed_exec = caller_world
        .pending_animated
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&ctx);

    let mut busy_guard = if provider.policy == OfferPolicy::Single {
        match SingleBusyGuard::try_enter(&provider.busy) {
            Some(g) => Some(g),
            None => {
                // Put paused execution back if we were resuming an OfferParked call.
                if let Some(pa) = resumed_exec {
                    caller_world
                        .pending_animated
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(ctx, pa);
                }
                return CapOutcome::Ready(vec![errno::EAGAIN]);
            }
        }
    } else {
        None
    };

    let single_busy =
        (provider.policy == OfferPolicy::Single).then_some(Arc::clone(&provider.busy));
    let allow_park_handback = !parallel || kind == ContextKind::GuestFiber;

    let outcome = if let Some(mut pa) = resumed_exec {
        caller_world.runtime.unregister_wait_check(pa.key);
        // Resume the paused Bytecode ExecState from where it parked.
        match pa.park_kind {
            InlineParkKind::Futex => {
                // Deliver WAIT_OK (`0`) as the woken futex status before continuing.
                pa.exec.deliver_i32(temen_kernel::WAIT_OK);
            }
            InlineParkKind::Reexec => {}
        }
        crate::driver::resume_inline_bytecode(
            &provider.world,
            caller_world,
            pa.exec,
            fuel,
            tls,
            carrier_id,
            parallel,
            single_busy.as_ref(),
            kind,
            allow_park_handback,
        )
    } else {
        run_inline_func(
            &provider.world,
            caller_world,
            func_idx,
            args,
            fuel,
            tls,
            carrier_id,
            parallel,
            single_busy.as_ref(),
            kind,
            allow_park_handback,
        )
    };

    match outcome {
        InlineOutcome::Returned(vals) => CapOutcome::Ready(vals),
        InlineOutcome::Trapped(Trap::OutOfFuel) => {
            // Caller ran out of its own fuel (caller-pays): do not poison provider; trap caller.
            CapOutcome::Trap(Trap::OutOfFuel)
        }
        InlineOutcome::Trapped(t) => {
            // Provider trapped (e.g. MemoryFault / DivByZero): poison provider and isolate caller
            // with `-EPIPE` (Invariant 5 / #3158).
            provider.poisoned.store(true, Ordering::Release);
            provider.world.finish_domain(ContextExit::Trapped(t));
            CapOutcome::Ready(vec![errno::EPIPE])
        }
        InlineOutcome::Parked {
            exec,
            key,
            deadline,
            interruptible,
            park_kind,
        } => {
            // Mid-run `OfferParked` handback: release `Single` busy gate while parked so another
            // caller/thread can wake the provider's futex without deadlocking!
            if let Some(ref mut g) = busy_guard {
                provider.busy.store(false, Ordering::Release);
                g.disarm();
            }
            caller_world
                .pending_animated
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(
                    ctx,
                    PendingAnimatedCall {
                        exec,
                        key,
                        park_kind,
                    },
                );
            CapOutcome::Park {
                key,
                deadline,
                interruptible,
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn invoke_live_offer(
    caller_world: &Arc<DomainWorld>,
    carrier_id: CarrierId,
    ctx: ContextId,
    kind: ContextKind,
    live: &Arc<LiveOffer>,
    mapped_op: u32,
    args: &[i64],
    fuel: &mut FuelCell,
    tls: &mut i64,
    parallel: bool,
) -> CapOutcome {
    let Some(&func_idx) = live.func_indices.get(mapped_op as usize) else {
        return CapOutcome::Trap(Trap::CapFault);
    };

    // Re-entrant self-call (#2742 / #2842): target is our own domain -> execute synchronously
    // inline rather than deadlocking on our own ServeQueue!
    if live.target.domain.id == caller_world.domain.id {
        return match run_inline_func(
            caller_world,
            caller_world,
            func_idx,
            args,
            fuel,
            tls,
            carrier_id,
            parallel,
            None,
            kind,
            false,
        ) {
            InlineOutcome::Returned(vals) => CapOutcome::Ready(vals),
            InlineOutcome::Trapped(t) => CapOutcome::Trap(t),
            InlineOutcome::Parked { .. } => CapOutcome::Ready(vec![errno::EAGAIN]),
        };
    }

    // Cross-domain live call: check if we already have an in-flight call (Invariant 7 re-exec).
    let existing = caller_world
        .pending_live_calls
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&ctx)
        .map(|p| (p.reply_waitable, Arc::clone(&p.reply_slot)));

    let (reply_waitable, reply_slot) = if let Some(pair) = existing {
        pair
    } else {
        let reply_w = caller_world.runtime.alloc_waitable();
        match live.target.serve.enqueue(
            &caller_world.waits,
            live.export_idx,
            mapped_op,
            args.to_vec(),
            reply_w,
        ) {
            Ok((_cid, slot)) => {
                caller_world
                    .pending_live_calls
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(
                        ctx,
                        PendingLiveCall {
                            reply_waitable: reply_w,
                            reply_slot: Arc::clone(&slot),
                        },
                    );
                (reply_w, slot)
            }
            Err(e) => return CapOutcome::Ready(vec![e]),
        }
    };

    if let Some(reply) = reply_slot.take() {
        caller_world
            .pending_live_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&ctx);
        caller_world
            .runtime
            .unregister_wait_check(WaitKey::Object(reply_waitable));
        return match reply {
            SvcReply::Ok(vals) => CapOutcome::Ready(vals),
            SvcReply::Err(e) => CapOutcome::Ready(vec![e]),
            SvcReply::Trapped(_) => CapOutcome::Ready(vec![errno::EPIPE]),
        };
    }

    let key = WaitKey::Object(reply_waitable);
    caller_world
        .runtime
        .register_wait_check(key, WaitCheck::ServeReply(reply_slot));
    CapOutcome::Park {
        key,
        deadline: None,
        interruptible: true,
    }
}
