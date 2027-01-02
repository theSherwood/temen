//! §22 Guest-JIT capability (`cap_id::JIT` / `cap_id::JIT_CODE`) on `temen-runtime` (`#3191`,
//! Decision 31 `#3155`, `#2680`).
//!
//! Pure `#![forbid(unsafe_code)]`, wasm32-clean, zero `temen-interp` dependency.
//! One unified validation + linking + durable-instrumentation + compile path serves BOTH
//! `Engine::Bytecode` (Cooperative & Parallel) and `Engine::Cranelift` (Invariant 15).

use std::collections::BTreeMap;
use std::sync::Arc;

use temen_bytecode::{
    compile_module_with_ref_slots, BytecodeFnTable, BytecodeGot, BytecodeGotCall, Code,
};
use temen_ir::{
    errno, DataImage, DataPtrTarget, Func, ImportShape, Inst, LinkUnit, LoadError, Module,
    PicLayout, Resolved, TypeEntry, MAX_TABLE_LOG2,
};
use temen_kernel::{GuestMem, TypeId};
use temen_snapshot::runtime::{JitTableSnap, JitUnitSnap, RuntimeSnapshotError};

use crate::pic_link::CompiledLibrary;
use crate::{CodeCache, Engine};

/// Default maximum compiled units per `Jit` grant (matching §22 quota defaults).
pub const DEFAULT_JIT_MAX_UNITS: u32 = 4096;
/// Default cumulative IR byte budget per `Jit` grant (64 MiB).
pub const DEFAULT_JIT_MAX_BLOB_BYTES: u64 = 1 << 26;

/// Durability policy for a §22 `Jit` grant on a freeze-authorized or thawed domain (`#3319`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum JitDurableMode {
    /// Freeze-authorized domains and snapshot thaw fail closed on guest-JIT compilation/units.
    #[default]
    Disabled = 0,
    /// Allow verified guest-JIT units to freeze and thaw natively via canonical `FrameSnap`.
    Strict = 1,
    /// Alias of [`Self::Strict`] preserved for snapshot/config wire compatibility.
    AssumeConfined = 2,
}

impl JitDurableMode {
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Disabled),
            1 => Some(Self::Strict),
            2 => Some(Self::AssumeConfined),
            _ => None,
        }
    }

    /// Attenuate an untrusted artifact's durable JIT mode against the restoring host's grant:
    /// never relaxes `Disabled -> Strict/AssumeConfined` or `Strict -> AssumeConfined` (`#3096`).
    pub fn attenuate(self, ceiling: Self) -> Self {
        match (self, ceiling) {
            (Self::Disabled, _) | (_, Self::Disabled) => Self::Disabled,
            (Self::Strict, _) | (_, Self::Strict) => Self::Strict,
            (Self::AssumeConfined, Self::AssumeConfined) => Self::AssumeConfined,
        }
    }
}

/// Configuration for a §22 `GrantKind::Jit` capability grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JitGrantConfig {
    /// Log2 dispatch-table slot reservation (`0` = no `install` room, `<= MAX_TABLE_LOG2`).
    pub table_log2: u8,
    pub max_units: u32,
    pub max_blob_bytes: u64,
    pub durable_mode: JitDurableMode,
    /// Whether submitted units may use `thread.spawn` (`grant_jit_threads`).
    pub hosts_threads: bool,
}

impl JitGrantConfig {
    /// Standard `Jit` grant with `table_log2` dispatch-table reservation (`<= MAX_TABLE_LOG2`).
    ///
    /// Verified §22 units freeze and thaw natively via canonical `FrameSnap` (`JitDurableMode::Strict`);
    /// pass `.with_durable_mode(JitDurableMode::Disabled)` to forbid durable JIT units.
    pub fn new(table_log2: u8) -> Self {
        assert!(
            table_log2 <= MAX_TABLE_LOG2,
            "a `Jit` grant reserves at most 2^MAX_TABLE_LOG2 dispatch-table slots"
        );
        Self {
            table_log2,
            max_units: DEFAULT_JIT_MAX_UNITS,
            max_blob_bytes: DEFAULT_JIT_MAX_BLOB_BYTES,
            durable_mode: JitDurableMode::Strict,
            hosts_threads: true,
        }
    }

    pub fn with_durable_mode(mut self, mode: JitDurableMode) -> Self {
        self.durable_mode = mode;
        self
    }

    pub fn with_quota(mut self, max_units: u32, max_blob_bytes: u64) -> Self {
        self.max_units = max_units;
        self.max_blob_bytes = max_blob_bytes;
        self
    }

    pub fn with_hosts_threads(mut self, hosts_threads: bool) -> Self {
        self.hosts_threads = hosts_threads;
        self
    }
}

/// Compiled engine-specific code artifact for one §22 guest-JIT unit.
#[derive(Clone)]
pub enum CompiledJitCode {
    Bytecode(Arc<Code>),
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    Cranelift(Arc<temen_jit::kernel_engine::CompiledKernelModule>),
}

impl CompiledJitCode {
    /// Entry function (func 0) arity `(nparams, nresults)`.
    pub fn entry_arity(&self) -> (u16, u8) {
        match self {
            CompiledJitCode::Bytecode(c) => {
                let f = &c.funcs[0];
                (f.num_params, f.num_results)
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledJitCode::Cranelift(c) => c.entry_arity().unwrap_or((0, 0)),
        }
    }

    pub fn as_bytecode(&self) -> Option<&Arc<Code>> {
        match self {
            CompiledJitCode::Bytecode(c) => Some(c),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledJitCode::Cranelift(_) => None,
        }
    }

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn as_cranelift(&self) -> Option<&Arc<temen_jit::kernel_engine::CompiledKernelModule>> {
        match self {
            CompiledJitCode::Cranelift(c) => Some(c),
            CompiledJitCode::Bytecode(_) => None,
        }
    }

    /// Compiled code footprint in bytes (emitted machine code for Cranelift; bytecode ops buffer
    /// for Bytecode).
    pub fn code_bytes(&self) -> usize {
        match self {
            CompiledJitCode::Bytecode(c) => c
                .funcs
                .iter()
                .map(|f| core::mem::size_of_val(f.ops.as_slice()))
                .sum(),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledJitCode::Cranelift(c) => c.code_bytes(),
        }
    }

    /// Virtual address space / commit size of the underlying native JIT code arena (`#3006`,
    /// `0` for `Bytecode`).
    pub fn code_arena_bytes(&self) -> u64 {
        match self {
            CompiledJitCode::Bytecode(_) => 0,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledJitCode::Cranelift(c) => c.code_arena_bytes(),
        }
    }
}

/// Domain-independent GOT blueprint + lazy snapshot inputs for a dynamic Stage 4 PIC
/// `Jit.compile_linked` unit (`#3192`). Contains zero raw host pointers so `Arc<RuntimeJitUnit>`
/// can be replayed cleanly into a forked child's fresh dispatch table (`clone_for_fork`).
#[derive(Clone)]
pub struct DynamicPicBind {
    /// Bytecode GOT (used when `Engine::Bytecode`).
    pub bytecode_got: Option<BytecodeGot>,
    /// Cranelift `LibraryGot` word template (call_syms words patched at `register_pic_unit` time).
    pub cranelift_got_words: Vec<u64>,
    /// Immutable dispatch-table slots (`< n_own`) backing each `PicLayout::call_syms[i]`.
    pub call_sym_slots: Vec<u32>,
    /// Original `.temeno` IR bytes + guest symbol table + domain memory log2 for lazy post-link
    /// IR materialization on snapshot / child spawn (`RuntimeJitUnit::snapshot_ir`).
    pub raw_ir: Vec<u8>,
    pub symtab: Vec<u8>,
    pub mem_log2: Option<u8>,
}

/// One compiled, verified §22 guest-JIT unit owned by a domain's [`DomainJitState`].
///
/// Immutable after creation; stays alive in `DomainJitState` even after `Jit.release(code_h)`
/// revokes the guest handle so live/suspended frames or installed dispatch slots remain valid.
pub struct RuntimeJitUnit {
    /// Domain-wide unit ID (`>= base_unit_count`; `0..base_unit_count` are base / static-linked).
    pub unit_id: u32,
    /// Canonical post-link, post-transform IR bytes (persisted in `TAG_JIT` for re-verification
    /// and cross-engine thaw; empty for lazy dynamic PIC units — use [`Self::snapshot_ir`]).
    pub unit_ir: Vec<u8>,
    /// Reserved per-function `ref.func` / `thread.spawn` dispatch slots (`slots[fi]`), if any.
    pub ref_slots: Option<Vec<u32>>,
    /// Entry function (`funcs[0]`) parameter types for browser wasm-JIT marshalling.
    pub entry_params: Box<[temen_ir::ValType]>,
    /// Entry function (`funcs[0]`) result types for browser wasm-JIT marshalling.
    pub entry_results: Box<[temen_ir::ValType]>,
    /// Per-function signatures (`funcs[fi]`) for browser wasm-JIT dispatch-table shims (`#2326`).
    pub func_sigs: Box<[crate::UnitSig]>,
    /// Optional browser wasm-JIT emitted module bytes (`RunConfig::jit_wasm_emitter`).
    pub wasm: Option<Arc<[u8]>>,
    /// Dynamic Stage 4 PIC GOT binding (`#3192`), if compiled via `CodeCache` PIC path.
    pub pic_bind: Option<DynamicPicBind>,
    /// Compiled code for the owning domain's execution engine.
    pub code: CompiledJitCode,
}

impl RuntimeJitUnit {
    pub fn new(
        unit_id: u32,
        unit_ir: Vec<u8>,
        ref_slots: Option<Vec<u32>>,
        module: &Module,
        code: CompiledJitCode,
        wasm_emitter: Option<&crate::JitWasmEmitter>,
        geom: crate::JitEmitGeometry,
    ) -> Self {
        let entry_params = module
            .funcs
            .first()
            .map(|f| f.params.clone().into_boxed_slice())
            .unwrap_or_default();
        let entry_results = module
            .funcs
            .first()
            .map(|f| f.results.clone().into_boxed_slice())
            .unwrap_or_default();
        let func_sigs: Box<[crate::UnitSig]> = module
            .funcs
            .iter()
            .map(|f| {
                (
                    f.params.clone().into_boxed_slice(),
                    f.results.clone().into_boxed_slice(),
                )
            })
            .collect();
        let wasm = wasm_emitter.and_then(|emit| emit(module, ref_slots.as_deref(), geom));
        Self {
            unit_id,
            unit_ir,
            ref_slots,
            entry_params,
            entry_results,
            func_sigs,
            wasm,
            pic_bind: None,
            code,
        }
    }

    /// Construct a compile-once Stage 4 PIC [`RuntimeJitUnit`] (`#3192`) without eagerly running
    /// `load_unit` / `encode_module` on the hot `Jit.compile_linked` path.
    pub fn new_pic(
        unit_id: u32,
        ref_slots: Option<Vec<u32>>,
        module: &Module,
        code: CompiledJitCode,
        pic_bind: DynamicPicBind,
    ) -> Self {
        let entry_params = module
            .funcs
            .first()
            .map(|f| f.params.clone().into_boxed_slice())
            .unwrap_or_default();
        let entry_results = module
            .funcs
            .first()
            .map(|f| f.results.clone().into_boxed_slice())
            .unwrap_or_default();
        let func_sigs: Box<[crate::UnitSig]> = module
            .funcs
            .iter()
            .map(|f| {
                (
                    f.params.clone().into_boxed_slice(),
                    f.results.clone().into_boxed_slice(),
                )
            })
            .collect();
        Self {
            unit_id,
            unit_ir: Vec::new(),
            ref_slots,
            entry_params,
            entry_results,
            func_sigs,
            wasm: None,
            pic_bind: Some(pic_bind),
            code,
        }
    }

    /// Construct a Stage 4 PIC [`RuntimeJitUnit`] directly from pre-scanned entry signature types
    /// (`#3273` — linking an already-compiled `CompiledLibrary` handle with zero IR decode).
    pub fn new_pic_from_sig(
        unit_id: u32,
        ref_slots: Option<Vec<u32>>,
        entry_params: Box<[temen_ir::ValType]>,
        entry_results: Box<[temen_ir::ValType]>,
        code: CompiledJitCode,
        pic_bind: DynamicPicBind,
    ) -> Self {
        let func_sigs = vec![(entry_params.clone(), entry_results.clone())].into_boxed_slice();
        Self {
            unit_id,
            unit_ir: Vec::new(),
            ref_slots,
            entry_params,
            entry_results,
            func_sigs,
            wasm: None,
            pic_bind: Some(pic_bind),
            code,
        }
    }

    /// Signature `(params, results)` for function `func_idx` within this unit.
    pub fn func_sig(&self, func_idx: u32) -> Option<crate::UnitSig> {
        self.func_sigs.get(func_idx as usize).cloned()
    }

    /// Canonical post-link runnable `Module` IR bytes for `TAG_JIT` snapshots and child spawns.
    /// Returns `self.unit_ir` directly for non-PIC units; lazily materializes `load_unit` for
    /// dynamic PIC units so the hot `Jit.compile_linked` path pays zero IR rewrite cost.
    pub fn snapshot_ir(&self) -> Vec<u8> {
        if !self.unit_ir.is_empty() {
            return self.unit_ir.clone();
        }
        if let Some(ref bind) = self.pic_bind {
            if let (Some(table), Ok(m)) = (
                temen_encode::decode_symbol_table(&bind.symtab),
                temen_encode::decode_unit(&bind.raw_ir),
            ) {
                if let Ok((linked, _)) = temen_ir::load_unit(&m, true, &table, bind.mem_log2) {
                    return temen_encode::encode_module(&linked);
                }
            }
        }
        Vec::new()
    }

    /// Encoded IR bytes charged to the table's byte quota when this unit was compiled.
    pub fn ir_bytes(&self) -> u64 {
        if !self.unit_ir.is_empty() {
            self.unit_ir.len() as u64
        } else if let Some(ref bind) = self.pic_bind {
            bind.raw_ir.len() as u64
        } else {
            0
        }
    }
}

/// One `Jit` capability table (quota + memory-match binding + units + installed slot tracking).
pub struct RuntimeJitTable {
    pub mem_log2: Option<u8>,
    pub max_units: u32,
    pub max_blob_bytes: u64,
    pub units_left: u32,
    pub bytes_left: u64,
    pub durable_mode: JitDurableMode,
    pub hosts_threads: bool,
    /// Append-only per-table unit slots (`None` after quiescent compaction drops a dead unit).
    pub units: Vec<Option<Arc<RuntimeJitUnit>>>,
    /// Live `Jit.install` occupancy (`slot -> unit_idx` within `self.units`).
    pub installed: BTreeMap<u32, u32>,
    /// Live unit-own `ref.func` dispatch slots (`slot -> unit_idx` within `self.units`) that can
    /// be reclaimed individually via `Jit.uninstall(slot)` once unreachable.
    pub ref_slots: BTreeMap<u32, u32>,
}

impl RuntimeJitTable {
    pub fn new(mem_log2: Option<u8>, cfg: JitGrantConfig) -> Self {
        Self {
            mem_log2,
            max_units: cfg.max_units,
            max_blob_bytes: cfg.max_blob_bytes,
            units_left: cfg.max_units,
            bytes_left: cfg.max_blob_bytes,
            durable_mode: cfg.durable_mode,
            hosts_threads: cfg.hosts_threads,
            units: Vec::new(),
            installed: BTreeMap::new(),
            ref_slots: BTreeMap::new(),
        }
    }
}

/// Per-domain §22 Guest-JIT state & mutable dispatch table (`#2680`).
pub struct DomainJitState {
    pub table_log2: u8,
    /// Number of static base / linked-library `unit_id`s (`1` for a single base module,
    /// `linked_count` for a Stage 4 `LinkedProgram` domain). Dynamic §22 units start at this ID.
    pub base_unit_count: u32,
    /// Monotonic generation bumped on every `install`/`uninstall`/reserved-slot publish.
    pub table_gen: u32,
    pub tables: Vec<RuntimeJitTable>,
    /// Append-only registry mapping `unit_id >= base_unit_count` (`index = unit_id - base_unit_count`)
    /// to compiled unit (`None` after quiescent compaction frees a dead unit's compiled artifact).
    pub unit_registry: Vec<Option<Arc<RuntimeJitUnit>>>,
    pub bytecode_fn_table: Option<Arc<BytecodeFnTable>>,
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub kernel_fn_table: Option<Arc<temen_jit::kernel_engine::KernelFnTable>>,
    /// Lazily-compiled bytecode mirror of Cranelift §22 guest-JIT units keyed by `table_gen`,
    /// used only when restoring/stepping a thawed Cranelift `FrameSnap` stack (`#3319`).
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub thaw_bytecode_fn_table: Option<(u32, Arc<BytecodeFnTable>)>,
    /// Per-unit RAII budget/VA/map charges for Cranelift code arenas (`#3006`), keyed by
    /// `unit_id`. Cleared on quiescent `compact()` and on `finish_domain_with_release()` (strictly
    /// before waking parent `join`) while `unit_registry` keeps machine code mapped until every
    /// sibling thread drops `Arc<DomainWorld>`.
    pub unit_leases: BTreeMap<u32, Arc<crate::region::BudgetRefund>>,
}

impl DomainJitState {
    pub fn empty() -> Self {
        Self {
            table_log2: 0,
            base_unit_count: 1,
            table_gen: 0,
            tables: Vec::new(),
            unit_registry: Vec::new(),
            bytecode_fn_table: None,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            kernel_fn_table: None,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            thaw_bytecode_fn_table: None,
            unit_leases: BTreeMap::new(),
        }
    }

    pub(crate) fn record_code_lease(
        &mut self,
        unit_id: u32,
        lease: Arc<crate::region::BudgetRefund>,
    ) {
        self.unit_leases.insert(unit_id, lease);
    }

    pub(crate) fn release_code_leases(&mut self) {
        self.unit_leases.clear();
    }

    /// Build or return the cached bytecode mirror of this Cranelift domain's §22 guest-JIT
    /// dispatch table and units (`#3319`), without touching `self.bytecode_fn_table`.
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub fn ensure_thaw_bytecode_fn_table(
        &mut self,
        base_code: &Arc<temen_bytecode::Code>,
    ) -> Option<Arc<BytecodeFnTable>> {
        if self.table_log2 == 0 && self.unit_registry.is_empty() {
            return None;
        }
        if let Some((gen, ref tbl)) = self.thaw_bytecode_fn_table {
            if gen == self.table_gen {
                return Some(Arc::clone(tbl));
            }
        }
        let bft = BytecodeFnTable::new(Arc::clone(base_code), self.table_log2);
        for slot in &self.unit_registry {
            let Some(unit) = slot.as_ref() else {
                let _ = bft.register_unit(Arc::clone(base_code));
                continue;
            };
            let bc_code = if let Some(m) = unit
                .code
                .as_cranelift()
                .and_then(|c| c.source_module.as_ref())
            {
                match temen_bytecode::compile_module_with_ref_slots(m, unit.ref_slots.as_deref()) {
                    Ok(c) => Arc::new(c),
                    Err(_) => Arc::clone(base_code),
                }
            } else if !unit.unit_ir.is_empty() {
                match temen_encode::decode_module(&unit.unit_ir)
                    .ok()
                    .and_then(|m| {
                        temen_bytecode::compile_module_with_ref_slots(&m, unit.ref_slots.as_deref())
                            .ok()
                    }) {
                    Some(c) => Arc::new(c),
                    None => Arc::clone(base_code),
                }
            } else {
                Arc::clone(base_code)
            };
            let uid = bft.register_unit(bc_code);
            debug_assert_eq!(uid, unit.unit_id);
        }
        for tbl in &self.tables {
            for (&slot, &unit_idx) in &tbl.ref_slots {
                if let Some(Some(unit)) = tbl.units.get(unit_idx as usize) {
                    if let Some(func_idx) = unit
                        .ref_slots
                        .as_ref()
                        .and_then(|rs| rs.iter().position(|&s| s == slot))
                    {
                        let _ = bft.install_at(slot, unit.unit_id, func_idx as u32);
                    }
                }
            }
            for (&slot, &unit_idx) in &tbl.installed {
                if let Some(Some(unit)) = tbl.units.get(unit_idx as usize) {
                    let _ = bft.install_at(slot, unit.unit_id, 0);
                }
            }
        }
        self.thaw_bytecode_fn_table = Some((self.table_gen, Arc::clone(&bft)));
        Some(bft)
    }

    /// Initialize the domain's mutable dispatch table (`BytecodeFnTable` or `KernelFnTable`) for
    /// `engine` with `table_log2` slot reservation (no-op if `table_log2 == 0` and already empty).
    pub fn init_fn_table(&mut self, engine: &Engine, table_log2: u8) {
        let clamped = table_log2.min(MAX_TABLE_LOG2);
        self.table_log2 = self.table_log2.max(clamped);
        if self.table_log2 == 0 {
            return;
        }
        self.ensure_fn_table(engine);
    }

    /// Ensure the domain's dispatch/GOT table (`BytecodeFnTable` or `KernelFnTable`) exists for
    /// `engine` even when `table_log2 == 0` (used for domains with a `Jit` grant so dynamic Stage 4
    /// PIC `Jit.compile_linked` units always have a per-domain GOT table while preserving `-ENOSPC`
    /// on `Jit.install` when `table_log2 == 0`).
    pub fn ensure_fn_table(&mut self, engine: &Engine) {
        match engine {
            Engine::Bytecode(code) => {
                if self.bytecode_fn_table.is_none() {
                    self.bytecode_fn_table =
                        Some(BytecodeFnTable::new(Arc::clone(code), self.table_log2));
                }
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            Engine::Cranelift(compiled) => {
                if self.kernel_fn_table.is_none() {
                    self.kernel_fn_table = Some(temen_jit::kernel_engine::KernelFnTable::new(
                        Arc::clone(compiled),
                        self.table_log2,
                    ));
                }
            }
        }
    }

    /// Look up compiled unit by `unit_id >= base_unit_count`.
    pub fn get_unit_by_id(&self, unit_id: u32) -> Option<Arc<RuntimeJitUnit>> {
        let idx = unit_id.checked_sub(self.base_unit_count)? as usize;
        self.unit_registry.get(idx)?.clone()
    }

    /// Resolve a compiled guest-JIT unit's `(unit_id, func_idx)` to its canonical dispatch-table
    /// slot (from persisted `ref_slots` or an installed entry slot) so durable `thread.spawn`
    /// records a cross-engine-thawable slot (`#3108`).
    pub fn unit_func_slot(&self, unit_id: u32, func_idx: u32) -> Option<u32> {
        let unit = self.get_unit_by_id(unit_id)?;
        if let Some(ref slots) = unit.ref_slots {
            if let Some(&slot) = slots.get(func_idx as usize) {
                return Some(slot);
            }
        }
        if func_idx == 0 {
            for tbl in &self.tables {
                for (&slot, &uidx) in &tbl.installed {
                    if tbl
                        .units
                        .get(uidx as usize)
                        .and_then(|u| u.as_ref())
                        .is_some_and(|u| u.unit_id == unit_id)
                    {
                        return Some(slot);
                    }
                }
            }
        }
        None
    }

    /// Next domain-wide `unit_id` (`>= base_unit_count`) that will be assigned to a newly compiled
    /// unit.
    pub fn next_unit_id(&self) -> u32 {
        self.base_unit_count + (self.unit_registry.len() as u32)
    }

    /// Total compiled code bytes currently retained across all non-compacted §22 guest-JIT units.
    pub fn live_code_bytes(&self) -> usize {
        self.unit_registry
            .iter()
            .flatten()
            .map(|u| u.code.code_bytes())
            .sum()
    }

    /// Quiescent §22 compaction: drop every compiled unit that is neither held by a live
    /// `CapKind::JitCode` handle (`live_handles`) nor occupying a live `Jit.install` dispatch slot.
    ///
    /// Because each unit owns its own `Arc<CompiledKernelModule>` / `Arc<Code>`, dropping dead
    /// entries reclaims their executable memory immediately without relocating live units or
    /// invalidating suspended fibers. Returns the number of reclaimed units.
    pub fn compact(&mut self, live_handles: &std::collections::BTreeSet<(usize, u32)>) -> usize {
        let mut freed = 0usize;
        for (ti, tbl) in self.tables.iter_mut().enumerate() {
            let installed: std::collections::BTreeSet<u32> =
                tbl.installed.values().copied().collect();
            let live_ref_units: std::collections::BTreeSet<u32> =
                tbl.ref_slots.values().copied().collect();
            for (ui, slot) in tbl.units.iter_mut().enumerate() {
                let ui32 = ui as u32;
                if live_handles.contains(&(ti, ui32))
                    || installed.contains(&ui32)
                    || live_ref_units.contains(&ui32)
                {
                    continue;
                }
                if let Some(unit) = slot.take() {
                    self.unit_leases.remove(&unit.unit_id);
                    if let Some(reg_idx) = unit.unit_id.checked_sub(self.base_unit_count) {
                        if let Some(reg_slot) = self.unit_registry.get_mut(reg_idx as usize) {
                            *reg_slot = None;
                        }
                    }
                    tbl.units_left = tbl.units_left.saturating_add(1).min(tbl.max_units);
                    tbl.bytes_left = tbl
                        .bytes_left
                        .saturating_add(unit.ir_bytes())
                        .min(tbl.max_blob_bytes);
                    freed += 1;
                }
            }
        }
        freed
    }

    /// Reserve `count` free padding slots in the active engine's dispatch table (`-ENOSPC` if none).
    pub fn reserve_ref_slots(&self, count: usize) -> Option<Vec<u32>> {
        if let Some(ref tbl) = self.bytecode_fn_table {
            return tbl.reserve_slots(count);
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some(ref tbl) = self.kernel_fn_table {
            return tbl.reserve_slots(count);
        }
        None
    }

    /// Reserve a **contiguous** run of `count` free padding slots for a dynamic Stage 4 PIC unit.
    pub fn reserve_contiguous_ref_slots(&self, count: usize) -> Option<Vec<u32>> {
        if let Some(ref tbl) = self.bytecode_fn_table {
            return tbl.reserve_contiguous_slots(count);
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some(ref tbl) = self.kernel_fn_table {
            return tbl.reserve_contiguous_slots(count);
        }
        None
    }

    /// Return the structural [`TypeId`] of `slot` if and only if `slot < n_own` (an immutable base
    /// or static-linked dispatch slot that can never be uninstalled or overwritten).
    pub fn immutable_slot_type_id(&self, slot: u32) -> Option<TypeId> {
        if let Some(ref tbl) = self.bytecode_fn_table {
            if (slot as usize) < tbl.n_own() {
                return tbl.slot_type_id(slot);
            }
            return None;
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some(ref tbl) = self.kernel_fn_table {
            if (slot as usize) < tbl.n_own() {
                return tbl.slot_type_id(slot);
            }
            return None;
        }
        None
    }

    /// Resolve a live bytecode dispatch slot to `(unit_id, func_idx)` (for dynamic PIC `BytecodeGot`).
    pub fn resolve_bytecode_slot(&self, slot: u32) -> Option<(u32, u32)> {
        let tbl = self.bytecode_fn_table.as_ref()?;
        let (_code, unit_id, func_idx) = tbl.resolve_slot(slot)?;
        Some((unit_id, func_idx))
    }

    /// Reserve explicit slot indices (used on thaw to reproduce persisted `ref_slots`).
    pub fn reserve_exact_ref_slots(&self, slots: &[u32]) -> bool {
        if let Some(ref tbl) = self.bytecode_fn_table {
            return tbl.reserve_exact_slots(slots);
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some(ref tbl) = self.kernel_fn_table {
            return tbl.reserve_exact_slots(slots);
        }
        false
    }

    /// Cancel reserved slots if compilation or data-image write fails.
    pub fn cancel_ref_slots(&self, slots: &[u32]) {
        if let Some(ref tbl) = self.bytecode_fn_table {
            tbl.cancel_reserved_slots(slots);
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let Some(ref tbl) = self.kernel_fn_table {
            tbl.cancel_reserved_slots(slots);
        }
    }

    /// Register `unit` in `unit_registry` (and `BytecodeFnTable`/`KernelFnTable` if present),
    /// bind any dynamic PIC GOT, publish any `ref_slots`, and push into `tables[table_idx]`.
    /// Returns `unit_idx` within that table.
    pub fn commit_unit(&mut self, table_idx: usize, unit: Arc<RuntimeJitUnit>) -> u32 {
        self.commit_unit_inner(table_idx, unit, true)
    }

    fn commit_unit_inner(
        &mut self,
        table_idx: usize,
        unit: Arc<RuntimeJitUnit>,
        publish_ref_slots: bool,
    ) -> u32 {
        let expected_id = self.next_unit_id();
        debug_assert_eq!(unit.unit_id, expected_id);
        let has_ref_slots = publish_ref_slots && unit.ref_slots.is_some();
        if let (Some(ref tbl), CompiledJitCode::Bytecode(ref code)) =
            (&self.bytecode_fn_table, &unit.code)
        {
            let bc_id = if let Some(ref bind) = unit.pic_bind {
                if let Some(ref got) = bind.bytecode_got {
                    tbl.register_pic_unit(Arc::clone(code), got.clone())
                } else {
                    tbl.register_unit(Arc::clone(code))
                }
            } else {
                tbl.register_unit(Arc::clone(code))
            };
            debug_assert_eq!(bc_id, expected_id);
            if publish_ref_slots {
                if let Some(ref slots) = unit.ref_slots {
                    tbl.publish_reserved_slots(slots, bc_id);
                }
            }
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        if let (Some(ref tbl), CompiledJitCode::Cranelift(ref compiled)) =
            (&self.kernel_fn_table, &unit.code)
        {
            let got = if let Some(ref bind) = unit.pic_bind {
                tbl.register_pic_unit(
                    unit.unit_id,
                    compiled,
                    bind.cranelift_got_words.clone(),
                    &bind.call_sym_slots,
                )
                .unwrap_or(temen_jit::kernel_engine::KernelGotHandle::NULL)
            } else {
                temen_jit::kernel_engine::KernelGotHandle::NULL
            };
            if publish_ref_slots {
                if let Some(ref slots) = unit.ref_slots {
                    tbl.publish_reserved_slots_with_got(slots, Arc::clone(compiled), got);
                }
            }
        }
        if has_ref_slots {
            self.table_gen = self.table_gen.wrapping_add(1);
        }
        self.unit_registry.push(Some(Arc::clone(&unit)));
        let tbl = &mut self.tables[table_idx];
        let unit_idx = tbl.units.len() as u32;
        if publish_ref_slots {
            if let Some(ref slots) = unit.ref_slots {
                for &s in slots {
                    tbl.ref_slots.insert(s, unit_idx);
                }
            }
        }
        tbl.units.push(Some(unit));
        unit_idx
    }

    /// Install entry function 0 of `(table_idx, unit_idx)` into a free dispatch slot `>= n_own`.
    pub fn install_unit(&mut self, table_idx: usize, unit_idx: u32) -> Option<u32> {
        let unit = self
            .tables
            .get(table_idx)?
            .units
            .get(unit_idx as usize)?
            .clone()?;
        let slot = match &unit.code {
            CompiledJitCode::Bytecode(_) => {
                self.bytecode_fn_table.as_ref()?.install(unit.unit_id, 0)
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledJitCode::Cranelift(compiled) => {
                let ktbl = self.kernel_fn_table.as_ref()?;
                let got = ktbl.unit_got(unit.unit_id);
                ktbl.install_with_got(Arc::clone(compiled), 0, got)
            }
        }?;
        self.tables[table_idx].installed.insert(slot, unit_idx);
        self.table_gen = self.table_gen.wrapping_add(1);
        Some(slot)
    }

    /// Install entry function 0 of `(table_idx, unit_idx)` at an explicit slot (thaw restore).
    pub fn install_unit_at(&mut self, table_idx: usize, slot: u32, unit_idx: u32) -> bool {
        let Some(unit) = self
            .tables
            .get(table_idx)
            .and_then(|t| t.units.get(unit_idx as usize))
            .and_then(|u| u.as_ref())
            .cloned()
        else {
            return false;
        };
        let ok = match &unit.code {
            CompiledJitCode::Bytecode(_) => self
                .bytecode_fn_table
                .as_ref()
                .is_some_and(|t| t.install_at(slot, unit.unit_id, 0)),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledJitCode::Cranelift(compiled) => {
                self.kernel_fn_table.as_ref().is_some_and(|t| {
                    let got = t.unit_got(unit.unit_id);
                    t.install_at_with_got(slot, Arc::clone(compiled), 0, got)
                })
            }
        };
        if ok {
            self.tables[table_idx].installed.insert(slot, unit_idx);
            self.table_gen = self.table_gen.wrapping_add(1);
        }
        ok
    }

    /// Install a unit-own `ref.func` function `func_idx` of `(table_idx, unit_idx)` at explicit
    /// `slot` (thaw / fork restore of still-live `ref_slots`, `#2327`).
    pub fn install_ref_slot_at(
        &mut self,
        table_idx: usize,
        slot: u32,
        unit_idx: u32,
        func_idx: u32,
    ) -> bool {
        let Some(unit) = self
            .tables
            .get(table_idx)
            .and_then(|t| t.units.get(unit_idx as usize))
            .and_then(|u| u.as_ref())
            .cloned()
        else {
            return false;
        };
        if unit
            .ref_slots
            .as_ref()
            .is_none_or(|rs| (func_idx as usize) >= rs.len())
        {
            return false;
        }
        let ok = match &unit.code {
            CompiledJitCode::Bytecode(_) => self
                .bytecode_fn_table
                .as_ref()
                .is_some_and(|t| t.install_at(slot, unit.unit_id, func_idx)),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledJitCode::Cranelift(compiled) => {
                self.kernel_fn_table.as_ref().is_some_and(|t| {
                    let got = t.unit_got(unit.unit_id);
                    t.install_at_with_got(slot, Arc::clone(compiled), func_idx, got)
                })
            }
        };
        if ok {
            self.tables[table_idx].ref_slots.insert(slot, unit_idx);
            self.table_gen = self.table_gen.wrapping_add(1);
        }
        ok
    }

    /// Uninstall `slot` owned by `table_idx` (either a `Jit.install` entry slot or a unit-own
    /// `ref.func` slot). Returns `true` if `slot` was occupied by this table.
    pub fn uninstall_slot(&mut self, table_idx: usize, slot: u32) -> bool {
        let Some(tbl) = self.tables.get_mut(table_idx) else {
            return false;
        };
        if tbl.installed.remove(&slot).is_none() && tbl.ref_slots.remove(&slot).is_none() {
            return false;
        }
        let removed = if let Some(ref btbl) = self.bytecode_fn_table {
            btbl.uninstall(slot)
        } else {
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            if let Some(ref ktbl) = self.kernel_fn_table {
                ktbl.uninstall(slot)
            } else {
                false
            }
            #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
            {
                false
            }
        };
        if removed {
            self.table_gen = self.table_gen.wrapping_add(1);
        }
        removed
    }

    /// Resolve a §22 installed or `ref.func` dispatch-table `slot` to `(unit_id, func_idx)`.
    /// Returns `None` for base-module/linked-library slots (`unit_id < base_unit_count`) or empty
    /// slots.
    pub fn slot_unit(&self, slot: u32) -> Option<(u32, u32)> {
        let tbl = self.bytecode_fn_table.as_ref()?;
        let (_code, unit_id, func_idx) = tbl.resolve_slot(slot)?;
        (unit_id >= self.base_unit_count).then_some((unit_id, func_idx))
    }

    /// Emitted browser wasm-JIT bytes for compiled unit `unit_id >= base_unit_count`, if any.
    pub fn unit_wasm(&self, unit_id: u32) -> Option<Arc<[u8]>> {
        self.get_unit_by_id(unit_id)?.wasm.clone()
    }

    /// Clone this domain's JIT state for a `fork()` twin (sharing immutable compiled unit code
    /// while allocating an independent mutable dispatch table so parent/child installs never race).
    pub fn clone_for_fork(&self, engine: &Engine) -> Self {
        let mut next = Self::empty();
        next.base_unit_count = self.base_unit_count;
        next.table_log2 = self.table_log2;
        next.unit_leases = self.unit_leases.clone();
        if self.table_log2 > 0 || !self.tables.is_empty() {
            next.ensure_fn_table(engine);
        }
        // Build all tables preserving quotas and exact `unit_idx` slots (including any `None`
        // holes left by `compact()` so forked powerbox `JitCode` handles remain valid).
        for t in &self.tables {
            next.tables.push(RuntimeJitTable {
                mem_log2: t.mem_log2,
                max_units: t.max_units,
                max_blob_bytes: t.max_blob_bytes,
                units_left: t.units_left,
                bytes_left: t.bytes_left,
                durable_mode: t.durable_mode,
                hosts_threads: t.hosts_threads,
                units: Vec::with_capacity(t.units.len()),
                installed: BTreeMap::new(),
                ref_slots: BTreeMap::new(),
            });
        }
        // Replay units in `unit_id` order (preserving `None` holes in `unit_registry` so
        // `BytecodeFnTable`/`KernelFnTable` assign identical `unit_id`s), re-registering fresh
        // per-domain PIC GOTs without publishing slots yet so uninstalled-and-reused `ref_slots`
        // cannot collide.
        for reg_slot in &self.unit_registry {
            let Some(u) = reg_slot else {
                next.unit_registry.push(None);
                if let (Some(ref btbl), Engine::Bytecode(base_code)) =
                    (&next.bytecode_fn_table, engine)
                {
                    let _ = btbl.register_unit(Arc::clone(base_code));
                }
                continue;
            };
            let (owner, owner_u_idx) = self
                .tables
                .iter()
                .enumerate()
                .find_map(|(ti, t)| {
                    t.units.iter().enumerate().find_map(|(ui, tu)| {
                        (tu.as_ref()?.unit_id == u.unit_id).then_some((ti, ui as u32))
                    })
                })
                .unwrap_or((0, 0));
            let target_units = &mut next.tables[owner].units;
            while target_units.len() < owner_u_idx as usize {
                target_units.push(None);
            }
            next.commit_unit_inner(owner, Arc::clone(u), false);
        }
        // Pad any trailing `None` holes in table unit vectors.
        for (ti, t) in self.tables.iter().enumerate() {
            while next.tables[ti].units.len() < t.units.len() {
                next.tables[ti].units.push(None);
            }
        }
        // Re-install only the still-live `ref_slots` and `installed` slots.
        for (ti, t) in self.tables.iter().enumerate() {
            for (&slot, &unit_idx) in &t.ref_slots {
                if let Some(func_idx) = t
                    .units
                    .get(unit_idx as usize)
                    .and_then(|u| u.as_ref())
                    .and_then(|u| u.ref_slots.as_ref())
                    .and_then(|rs| rs.iter().position(|&s| s == slot))
                {
                    let _ = next.install_ref_slot_at(ti, slot, unit_idx, func_idx as u32);
                }
            }
            for (&slot, &unit_idx) in &t.installed {
                let _ = next.install_unit_at(ti, slot, unit_idx);
            }
        }
        next
    }

    /// Capture canonical `TAG_JIT` snapshot representation plus a `(table_idx, old_unit_idx) ->
    /// new_unit_idx` remap for surviving units after `compact()` `None` holes are collapsed
    /// (`#2327`).
    pub fn capture_snapshot_with_remap(
        &self,
    ) -> (u8, Vec<JitTableSnap>, BTreeMap<(u32, u32), u32>) {
        let mut unit_remap = BTreeMap::new();
        let tables = self
            .tables
            .iter()
            .enumerate()
            .map(|(ti, t)| {
                let mut local_remap: BTreeMap<u32, u32> = BTreeMap::new();
                let mut units = Vec::new();
                for (old_idx, slot) in t.units.iter().enumerate() {
                    if let Some(u) = slot {
                        let new_idx = units.len() as u32;
                        local_remap.insert(old_idx as u32, new_idx);
                        unit_remap.insert((ti as u32, old_idx as u32), new_idx);
                        units.push(JitUnitSnap {
                            unit_ir: u.snapshot_ir(),
                            ref_slots: u.ref_slots.clone(),
                        });
                    }
                }
                let installed = t
                    .installed
                    .iter()
                    .filter_map(|(&s, &old_u)| local_remap.get(&old_u).map(|&new_u| (s, new_u)))
                    .collect();
                let live_ref_slots = t
                    .ref_slots
                    .iter()
                    .filter_map(|(&s, &old_u)| local_remap.get(&old_u).map(|&new_u| (s, new_u)))
                    .collect();
                JitTableSnap {
                    mem_log2: t.mem_log2,
                    units_left: t.units_left,
                    bytes_left: t.bytes_left,
                    durable_mode: t.durable_mode.as_u8(),
                    units,
                    installed,
                    live_ref_slots,
                }
            })
            .collect();
        (self.table_log2, tables, unit_remap)
    }

    /// Capture canonical `TAG_JIT` snapshot representation for `temen-snapshot`.
    pub fn capture_snapshot(&self) -> (u8, Vec<JitTableSnap>) {
        let (log2, tables, _) = self.capture_snapshot_with_remap();
        (log2, tables)
    }

    /// Reconstruct `DomainJitState` from an untrusted `TAG_JIT` snapshot section on thaw:
    /// attenuates table reservation, quotas, durable mode, and thread-hosting against `host_grant`
    /// (`#3096` A1), re-decodes and re-verifies every unit IR, enforces memory-match and durable
    /// install fence, recompiles for `engine` (supporting Bytecode <-> Cranelift cross-engine
    /// thaw), and re-applies persisted still-live `live_ref_slots` and `installed` slots (`#2327`).
    pub fn restore_from_snapshot(
        engine: &Engine,
        jit_table_log2: u8,
        snaps: &[JitTableSnap],
        host_grant: Option<JitGrantConfig>,
    ) -> Result<Self, RuntimeSnapshotError> {
        if jit_table_log2 > MAX_TABLE_LOG2 {
            return Err(RuntimeSnapshotError::Malformed(
                "jit_table_log2 exceeds MAX_TABLE_LOG2",
            ));
        }
        if let Some(grant) = host_grant {
            if jit_table_log2 > grant.table_log2 {
                return Err(RuntimeSnapshotError::BudgetRefused(
                    "snapshot jit_table_log2 exceeds host Jit grant",
                ));
            }
        }
        let domain_mem_log2 = engine.memory_size_log2();
        let mut state = Self::empty();
        state.table_log2 = jit_table_log2;
        if jit_table_log2 > 0 || !snaps.is_empty() {
            state.ensure_fn_table(engine);
        }
        // Pass 1: verify, compile, and commit all units while dynamic dispatch slots are still
        // untouched so historical uninstalled `ref_slots` that were later reused by another unit
        // pass bounds/uniqueness validation without colliding.
        for tsnap in snaps {
            let Some(mut durable_mode) = JitDurableMode::from_u8(tsnap.durable_mode) else {
                return Err(RuntimeSnapshotError::Malformed("bad jit durable_mode"));
            };
            let mut units_left = tsnap.units_left;
            let mut bytes_left = tsnap.bytes_left;
            let mut hosts_threads = true;
            if let Some(grant) = host_grant {
                durable_mode = durable_mode.attenuate(grant.durable_mode);
                units_left = units_left.min(grant.max_units);
                bytes_left = bytes_left.min(grant.max_blob_bytes);
                hosts_threads = grant.hosts_threads;
            }
            if tsnap.mem_log2 != domain_mem_log2 && !tsnap.units.is_empty() {
                return Err(RuntimeSnapshotError::Malformed(
                    "jit table mem_log2 mismatches restoring domain",
                ));
            }
            if durable_mode == JitDurableMode::Disabled && !tsnap.units.is_empty() {
                return Err(RuntimeSnapshotError::Malformed(
                    "durable snapshot carries non-durable jit units",
                ));
            }
            let max_units = host_grant
                .map(|g| g.max_units)
                .unwrap_or_else(|| units_left.saturating_add(tsnap.units.len() as u32));
            let snap_bytes: u64 = tsnap.units.iter().map(|u| u.unit_ir.len() as u64).sum();
            let max_blob_bytes = host_grant
                .map(|g| g.max_blob_bytes)
                .unwrap_or_else(|| bytes_left.saturating_add(snap_bytes));
            let table_idx = state.tables.len();
            state.tables.push(RuntimeJitTable {
                mem_log2: domain_mem_log2,
                max_units,
                max_blob_bytes,
                units_left,
                bytes_left,
                durable_mode,
                hosts_threads,
                units: Vec::with_capacity(tsnap.units.len()),
                installed: BTreeMap::new(),
                ref_slots: BTreeMap::new(),
            });
            for usnap in &tsnap.units {
                let m = temen_encode::decode_module(&usnap.unit_ir).map_err(|_| {
                    RuntimeSnapshotError::Malformed("jit unit IR failed decode on thaw")
                })?;
                temen_verify::verify_module(&m).map_err(|_| {
                    RuntimeSnapshotError::Malformed("jit unit IR failed verify on thaw")
                })?;
                if m.memory.map(|mc| mc.size_log2) != domain_mem_log2 {
                    return Err(RuntimeSnapshotError::Malformed(
                        "jit unit memory size mismatch on thaw",
                    ));
                }
                if m.funcs.is_empty() {
                    return Err(RuntimeSnapshotError::Malformed("empty jit unit on thaw"));
                }
                if !hosts_threads && unit_uses_threads(&m.funcs) {
                    return Err(RuntimeSnapshotError::BudgetRefused(
                        "jit unit spawns threads without host threads grant",
                    ));
                }
                let uses_ref = unit_uses_ref_func(&m.funcs);
                let ref_slots = match &usnap.ref_slots {
                    Some(slots) => {
                        if slots.len() != m.funcs.len() || !state.reserve_exact_ref_slots(slots) {
                            return Err(RuntimeSnapshotError::Malformed(
                                "jit unit ref_slots invalid on thaw",
                            ));
                        }
                        state.cancel_ref_slots(slots);
                        Some(slots.clone())
                    }
                    None => {
                        if uses_ref {
                            return Err(RuntimeSnapshotError::Malformed(
                                "jit unit uses ref.func without persisted ref_slots",
                            ));
                        }
                        None
                    }
                };
                let unit_id = state.next_unit_id();
                let code = compile_unit_for_engine(engine, &m, unit_id, ref_slots.as_deref())
                    .map_err(|_| {
                        RuntimeSnapshotError::Malformed("jit unit failed compilation on thaw")
                    })?;
                let unit = Arc::new(RuntimeJitUnit::new(
                    unit_id,
                    usnap.unit_ir.clone(),
                    ref_slots,
                    &m,
                    code,
                    None,
                    crate::JitEmitGeometry::default(),
                ));
                state.commit_unit_inner(table_idx, unit, false);
            }
        }
        // Pass 2: publish the exact still-live `ref_slots` and `installed` dispatch slots across
        // all tables, rejecting any slot that does not match its unit or collides with another.
        for (table_idx, tsnap) in snaps.iter().enumerate() {
            for &(slot, unit_idx) in &tsnap.live_ref_slots {
                let func_idx = state
                    .tables
                    .get(table_idx)
                    .and_then(|t| t.units.get(unit_idx as usize))
                    .and_then(|u| u.as_ref())
                    .and_then(|u| u.ref_slots.as_ref())
                    .and_then(|rs| rs.iter().position(|&s| s == slot))
                    .map(|i| i as u32);
                let Some(func_idx) = func_idx else {
                    return Err(RuntimeSnapshotError::Malformed(
                        "jit live_ref_slot does not match unit ref_slots on thaw",
                    ));
                };
                if !state.install_ref_slot_at(table_idx, slot, unit_idx, func_idx) {
                    return Err(RuntimeSnapshotError::Malformed(
                        "jit live_ref_slot invalid or collides on thaw",
                    ));
                }
            }
            for &(slot, unit_idx) in &tsnap.installed {
                if !state.install_unit_at(table_idx, slot, unit_idx) {
                    return Err(RuntimeSnapshotError::Malformed(
                        "jit installed slot invalid or collides on thaw",
                    ));
                }
            }
        }
        Ok(state)
    }
}

/// Outcome of attempting the Stage 4 compile-once PIC fast path in `Jit.compile_linked` (`#3192`).
pub(crate) enum PicCompileAttempt {
    /// Compiled once (or hit `CodeCache`), relocated data, attached per-domain GOT, and committed.
    Compiled(u32),
    /// Unit is outside the PIC compile-once subset (e.g. mutable/late-filled `Resolved::Slot`,
    /// `Resolved::Cap`, `KIND_MODULE`, TLS, or fragmented slot table); fall back to eager link.
    Fallback,
}

fn unit_uses_tls_self(funcs: &[Func]) -> bool {
    funcs.iter().any(|f| {
        f.blocks.iter().any(|b| {
            f.insts_of(b)
                .iter()
                .any(|i| matches!(i, Inst::DataSelf { tls: true, .. }))
        })
    })
}

/// Link an already-compiled Stage 4 PIC [`CompiledLibrary`] into `jit_lock`'s `table_idx` with a
/// fresh per-domain GOT and own-data relocation (`#3273`), performing **zero** IR parsing,
/// verification, or code compilation.
///
/// Used both by `Jit.link_library` / direct `CompiledLibrary` invocation and by
/// [`try_compile_linked_pic`] (Invariant 15: one dynamic PIC binding path).
#[allow(clippy::too_many_arguments)]
pub(crate) fn link_compiled_library_into_jit(
    jit_lock: &std::sync::RwLock<DomainJitState>,
    table_idx: usize,
    engine: &Engine,
    mem_arc: Option<&dyn GuestMem>,
    compiled_lib: &CompiledLibrary,
    table: &temen_ir::SymbolTable,
    raw_ir: Vec<u8>,
    symtab: Vec<u8>,
    mem_log2: Option<u8>,
    hosts_threads: bool,
) -> Result<PicCompileAttempt, i64> {
    // Engine kind must match the running domain (no silent cross-engine execution).
    let engine_matches = match engine {
        Engine::Bytecode(_) => compiled_lib.is_bytecode(),
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        Engine::Cranelift(_) => compiled_lib.is_cranelift(),
    };
    if !engine_matches {
        return Err(errno::EINVAL);
    }

    let Some(view) = compiled_lib.pic_view() else {
        return Err(errno::EINVAL);
    };
    let n_funcs = compiled_lib.func_count();
    if n_funcs == 0 || view.memory_size_log2 > mem_log2 {
        return Err(errno::EINVAL);
    }
    let flags = view.unit_flags;
    let uses_threads = (flags & temen_ir::pic_flag::USES_THREADS) != 0;
    let uses_ref_func = (flags & temen_ir::pic_flag::USES_REF_FUNC) != 0;
    let uses_data_self = (flags & temen_ir::pic_flag::USES_DATA_SELF) != 0;
    let uses_tls_self = (flags & temen_ir::pic_flag::USES_TLS_SELF) != 0;

    if !hosts_threads && uses_threads {
        return Err(errno::EINVAL);
    }
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let uses_fibers = (flags & temen_ir::pic_flag::USES_FIBERS) != 0;
        let uses_setjmp = (flags & temen_ir::pic_flag::USES_SETJMP) != 0;
        if matches!(engine, Engine::Cranelift(_)) && uses_setjmp && (uses_fibers || uses_threads) {
            return Err(errno::EINVAL);
        }
    }
    let layout = view.layout;
    if !view.raw_tls.is_empty()
        || !view.data_funcrefs.is_empty()
        || uses_tls_self
        || layout.uses_data_top
        || layout.data_syms.iter().any(|(_, tls)| *tls)
    {
        return Ok(PicCompileAttempt::Fallback);
    }

    // Resolve declared imports (`ImportShape::Func` -> `Resolved::Slot`).
    let mut import_slots: Vec<(u32, TypeId)> = Vec::with_capacity(view.imports.len());
    for imp in view.imports {
        let ImportShape::Func(ty_idx) = imp.shape else {
            return Ok(PicCompileAttempt::Fallback);
        };
        let Some(TypeEntry::Func(ft)) = view.types.get(ty_idx as usize) else {
            return Err(errno::EINVAL);
        };
        let Some(resolved) = table.funcs.get(&imp.name) else {
            return Err(errno::EINVAL);
        };
        let Resolved::Slot(slot) = *resolved else {
            return Ok(PicCompileAttempt::Fallback);
        };
        import_slots.push((slot, TypeId::of_func_type(ft)));
    }

    // Resolve `ref.sym` targets from `table.funcs` (must be `Resolved::Slot`).
    let mut ref_sym_slots: Vec<u32> = Vec::with_capacity(layout.ref_syms.len());
    for name in &layout.ref_syms {
        match table.funcs.get(name) {
            Some(Resolved::Slot(slot)) => ref_sym_slots.push(*slot),
            Some(_) => return Ok(PicCompileAttempt::Fallback),
            None => return Err(errno::EINVAL),
        }
    }

    // Validate own-data placement and `data.sym` addresses.
    let span = view.data_span;
    let own_data = span > 0
        || !view.data_exports.is_empty()
        || view
            .data_ptrs
            .iter()
            .any(|p| matches!(p.target, DataPtrTarget::SelfOff(_)))
        || uses_data_self;
    let dbase = match table.place {
        Some(base) => base,
        None if !own_data => 0,
        None => return Err(errno::EINVAL),
    };
    if dbase.checked_add(span).is_none() {
        return Err(errno::EFAULT);
    }
    let mut data_sym_addrs: Vec<u64> = Vec::with_capacity(layout.data_syms.len());
    for (name, _) in &layout.data_syms {
        let Some(&addr) = table.data.get(name) else {
            return Err(errno::EINVAL);
        };
        data_sym_addrs.push(addr);
    }

    let mut call_sym_slots: Vec<u32> = Vec::with_capacity(layout.call_syms.len());
    let mut bc_call_syms: Vec<BytecodeGotCall> = Vec::with_capacity(layout.call_syms.len());
    let needs_ref_slots = uses_ref_func || !view.data_funcref_slots.is_empty();

    let mut jit = jit_lock.write().unwrap_or_else(|e| e.into_inner());
    if jit.tables.get(table_idx).is_none_or(|t| t.units_left == 0) {
        return Err(errno::ENOMEM);
    }
    jit.ensure_fn_table(engine);
    for &(slot, expected_tid) in &import_slots {
        if jit.immutable_slot_type_id(slot) != Some(expected_tid) {
            return Ok(PicCompileAttempt::Fallback);
        }
    }
    for &imp_idx in &layout.call_syms {
        let Some(&(slot, _)) = import_slots.get(imp_idx as usize) else {
            return Err(errno::EINVAL);
        };
        call_sym_slots.push(slot);
        if matches!(engine, Engine::Bytecode(_)) {
            let Some((target_uid, target_fidx)) = jit.resolve_bytecode_slot(slot) else {
                return Ok(PicCompileAttempt::Fallback);
            };
            bc_call_syms.push(BytecodeGotCall::LibFunc {
                lib_idx: target_uid,
                func_idx: target_fidx,
            });
        }
    }

    let ref_slots = if needs_ref_slots {
        let Some(slots) = jit.reserve_contiguous_ref_slots(n_funcs) else {
            return Ok(PicCompileAttempt::Fallback);
        };
        Some(slots)
    } else {
        None
    };
    let ref_func_base = ref_slots
        .as_ref()
        .and_then(|s| s.first().copied())
        .unwrap_or(0);

    if span > 0 {
        let empty_tls = BTreeMap::new();
        let empty_funcs = BTreeMap::new();
        let relocated = match temen_ir::relocate_pic_data(
            view.raw_data,
            &[],
            view.data_ptrs,
            &[],
            view.data_funcref_slots,
            dbase,
            ref_func_base,
            &table.data,
            &empty_tls,
            &empty_funcs,
        ) {
            Ok((data, _)) => data,
            Err(_) => {
                if let Some(ref slots) = ref_slots {
                    jit.cancel_ref_slots(slots);
                }
                return Err(errno::EINVAL);
            }
        };
        let image = DataImage {
            base: dbase,
            span,
            data: relocated,
        };
        let ok = mem_arc.is_some_and(|mem| write_data_image(mem, &image).is_ok());
        if !ok {
            if let Some(ref slots) = ref_slots {
                jit.cancel_ref_slots(slots);
            }
            return Err(errno::EFAULT);
        }
    }

    let unit_id = jit.next_unit_id();
    let mut got_words = vec![0u64; layout.total_words()];
    got_words[0] = dbase;
    got_words[1] = 0;
    got_words[2] = 0;
    got_words[3] = u64::from(ref_func_base);
    got_words[4] = 0;
    got_words[5] = u64::from(unit_id);
    for (i, &addr) in data_sym_addrs.iter().enumerate() {
        got_words[layout.data_sym_word(i)] = addr;
    }
    for (i, &slot) in ref_sym_slots.iter().enumerate() {
        got_words[layout.ref_sym_word(i)] = u64::from(slot);
    }

    let bytecode_got = matches!(engine, Engine::Bytecode(_)).then(|| BytecodeGot {
        data_base: dbase,
        tls_base: 0,
        data_top: 0,
        ref_func_base,
        type_base: 0,
        data_syms: data_sym_addrs.into_boxed_slice(),
        ref_syms: ref_sym_slots.into_boxed_slice(),
        call_syms: bc_call_syms.into_boxed_slice(),
        import_slots: Box::new([]),
    });

    let code = match compiled_lib {
        CompiledLibrary::Bytecode(c) => CompiledJitCode::Bytecode(Arc::clone(c)),
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        CompiledLibrary::Cranelift(c) => CompiledJitCode::Cranelift(Arc::clone(c)),
    };

    let pic_bind = DynamicPicBind {
        bytecode_got,
        cranelift_got_words: got_words,
        call_sym_slots,
        raw_ir,
        symtab,
        mem_log2,
    };

    jit.tables[table_idx].units_left -= 1;
    let unit = Arc::new(RuntimeJitUnit::new_pic_from_sig(
        unit_id,
        ref_slots,
        view.entry_params.to_vec().into_boxed_slice(),
        view.entry_results.to_vec().into_boxed_slice(),
        code,
        pic_bind,
    ));
    let unit_idx = jit.commit_unit(table_idx, unit);
    Ok(PicCompileAttempt::Compiled(unit_idx))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_compile_linked_pic(
    jit_lock: &std::sync::RwLock<DomainJitState>,
    table_idx: usize,
    engine: &Engine,
    code_cache: &CodeCache,
    mem_arc: Option<&dyn GuestMem>,
    ir: &[u8],
    sym: &[u8],
    mem_log2: Option<u8>,
    hosts_threads: bool,
) -> Result<PicCompileAttempt, i64> {
    if temen_encode::wire::sniff_kind(ir) != Some(temen_encode::wire::KIND_OBJECT) {
        return Ok(PicCompileAttempt::Fallback);
    }
    let Some(table) = temen_encode::decode_symbol_table(sym) else {
        return Err(errno::EINVAL);
    };
    let Ok(m) = temen_encode::decode_unit(ir) else {
        return Err(errno::EINVAL);
    };
    if m.funcs.is_empty() || m.memory.map(|mc| mc.size_log2) > mem_log2 {
        return Err(errno::EINVAL);
    }
    if !hosts_threads && unit_uses_threads(&m.funcs) {
        return Err(errno::EINVAL);
    }
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    if matches!(engine, Engine::Cranelift(_))
        && unit_uses_setjmp(&m.funcs)
        && (unit_uses_fibers(&m.funcs) || unit_uses_threads(&m.funcs))
    {
        return Err(errno::EINVAL);
    }
    if !m.tls.is_empty() || !m.data_funcrefs.is_empty() || unit_uses_tls_self(&m.funcs) {
        return Ok(PicCompileAttempt::Fallback);
    }
    let layout = PicLayout::from_module(&m);
    if layout.uses_data_top || layout.data_syms.iter().any(|(_, tls)| *tls) {
        return Ok(PicCompileAttempt::Fallback);
    }

    // Pre-check that every import and `ref.sym` binds to an immutable `Resolved::Slot` before
    // compiling a PIC library into `CodeCache` (avoids wasted compiles when falling back).
    let mut import_slots: Vec<(u32, TypeId)> = Vec::with_capacity(m.imports.len());
    for imp in &m.imports {
        let ImportShape::Func(ty_idx) = imp.shape else {
            return Ok(PicCompileAttempt::Fallback);
        };
        let Some(TypeEntry::Func(ft)) = m.types.get(ty_idx as usize) else {
            return Err(errno::EINVAL);
        };
        let Some(resolved) = table.funcs.get(&imp.name) else {
            return Err(errno::EINVAL);
        };
        let Resolved::Slot(slot) = *resolved else {
            return Ok(PicCompileAttempt::Fallback);
        };
        import_slots.push((slot, TypeId::of_func_type(ft)));
    }
    for name in &layout.ref_syms {
        match table.funcs.get(name) {
            Some(Resolved::Slot(_)) => {}
            Some(_) => return Ok(PicCompileAttempt::Fallback),
            None => return Err(errno::EINVAL),
        }
    }
    {
        let mut jit = jit_lock.write().unwrap_or_else(|e| e.into_inner());
        jit.ensure_fn_table(engine);
        for &(slot, expected_tid) in &import_slots {
            if jit.immutable_slot_type_id(slot) != Some(expected_tid) {
                return Ok(PicCompileAttempt::Fallback);
            }
        }
        if matches!(engine, Engine::Bytecode(_)) {
            for &imp_idx in &layout.call_syms {
                let Some(&(slot, _)) = import_slots.get(imp_idx as usize) else {
                    return Err(errno::EINVAL);
                };
                if jit.resolve_bytecode_slot(slot).is_none() {
                    return Ok(PicCompileAttempt::Fallback);
                }
            }
        }
    }

    // Compile once (or hit shared `CodeCache`) OUTSIDE the domain JIT lock!
    let link_unit = LinkUnit {
        exports: m.exports.iter().map(|e| (e.name.clone(), e.func)).collect(),
        data_exports: m.data_exports.clone(),
        module: m,
    };
    let compiled_lib = match engine {
        Engine::Bytecode(_) => code_cache
            .get_or_compile_library_bytecode(&link_unit)
            .map_err(|_| errno::EINVAL)?,
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        Engine::Cranelift(_) => code_cache
            .get_or_compile_library_cranelift(&link_unit)
            .map_err(|_| errno::EINVAL)?,
    };

    link_compiled_library_into_jit(
        jit_lock,
        table_idx,
        engine,
        mem_arc,
        &compiled_lib,
        &table,
        ir.to_vec(),
        sym.to_vec(),
        mem_log2,
        hosts_threads,
    )
}

/// Whether any function in a §22 unit takes a function address via `Inst::RefFunc` or spawns
/// one of its own functions via `Inst::ThreadSpawn` (`#2314`).
pub fn unit_uses_ref_func(funcs: &[Func]) -> bool {
    funcs.iter().any(|f| {
        f.blocks.iter().any(|b| {
            f.insts_of(b)
                .iter()
                .any(|i| matches!(i, Inst::RefFunc { .. } | Inst::ThreadSpawn { .. }))
        })
    })
}

/// Whether any function in a §22 unit spawns a vCPU via `Inst::ThreadSpawn`.
pub fn unit_uses_threads(funcs: &[Func]) -> bool {
    funcs.iter().any(|f| {
        f.blocks.iter().any(|b| {
            f.insts_of(b)
                .iter()
                .any(|i| matches!(i, Inst::ThreadSpawn { .. }))
        })
    })
}

/// Whether any function in a §22 unit uses guest fiber ops (`ContNew`, `ContResume`, `Suspend`).
pub fn unit_uses_fibers(funcs: &[Func]) -> bool {
    funcs.iter().any(|f| {
        f.blocks.iter().any(|b| {
            f.insts_of(b).iter().any(|i| {
                matches!(
                    i,
                    Inst::ContNew { .. } | Inst::ContResume { .. } | Inst::Suspend { .. }
                )
            })
        })
    })
}

/// Whether any function in a §22 unit uses `Inst::SetJmp` or `Terminator::LongJmp`.
pub fn unit_uses_setjmp(funcs: &[Func]) -> bool {
    funcs.iter().any(Func::uses_setjmp)
}

/// Write a placed §22 link unit's data image into guest linear memory via the checked [`GuestMem`]
/// interface (zeroes `[base, base + span)` in 64 KiB chunks, then writes each segment).
pub fn write_data_image(mem: &dyn GuestMem, image: &DataImage) -> Result<(), i64> {
    static ZEROS: [u8; 64 * 1024] = [0; 64 * 1024];
    let end = image.base.checked_add(image.span).ok_or(errno::EFAULT)?;
    let mut at = image.base;
    while at < end {
        let n = (end - at).min(ZEROS.len() as u64);
        mem.write_bytes(at, &ZEROS[..n as usize])
            .map_err(|_| errno::EFAULT)?;
        at += n;
    }
    for d in &image.data {
        mem.write_bytes(d.offset, &d.bytes)
            .map_err(|_| errno::EFAULT)?;
    }
    Ok(())
}

/// §22 validation security hinge: decode unit (runnable module or `KIND_OBJECT` link unit), link
/// against guest symbol table (`temen_ir::load_unit`), verify (`temen_verify::verify_module`),
/// and check the memory-match precondition.
pub fn validate_and_link_unit(
    bytes: &[u8],
    mem_log2: Option<u8>,
    symtab: &[u8],
) -> Result<(Module, Option<DataImage>), i64> {
    let Some(table) = temen_encode::decode_symbol_table(symtab) else {
        return Err(errno::EINVAL);
    };
    let object = temen_encode::wire::sniff_kind(bytes) == Some(temen_encode::wire::KIND_OBJECT);
    let Ok(m) = temen_encode::decode_unit(bytes) else {
        return Err(errno::EINVAL);
    };
    let (m, data) = match temen_ir::load_unit(&m, object, &table, mem_log2) {
        Ok(linked) => linked,
        Err(LoadError::OutOfWindow) => return Err(errno::EFAULT),
        Err(_) => return Err(errno::EINVAL),
    };
    if temen_verify::verify_module(&m).is_err() {
        return Err(errno::EINVAL);
    }
    if m.memory.map(|mc| mc.size_log2) != mem_log2 {
        return Err(errno::EINVAL);
    }
    if m.funcs.is_empty() {
        return Err(errno::EINVAL);
    }
    Ok((m, data))
}

/// Compile a verified §22 unit [`Module`] for `engine` with domain-wide `unit_id >= 1` and
/// optional reserved `ref_slots`.
pub fn compile_unit_for_engine(
    engine: &Engine,
    module: &Module,
    unit_id: u32,
    ref_slots: Option<&[u32]>,
) -> Result<CompiledJitCode, i64> {
    #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
    let _ = unit_id;
    match engine {
        Engine::Bytecode(_) => {
            let code =
                compile_module_with_ref_slots(module, ref_slots).map_err(|_| errno::EINVAL)?;
            Ok(CompiledJitCode::Bytecode(Arc::new(code)))
        }
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        Engine::Cranelift(base) => {
            let compiled = temen_jit::kernel_engine::compile_kernel_unit(
                module,
                base.bound_mode,
                unit_id,
                ref_slots,
            )
            .map_err(|_| errno::EINVAL)?;
            Ok(CompiledJitCode::Cranelift(Arc::new(compiled)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_hole_remaps_snapshot_indices_and_preserves_fork_unit_indices() {
        let base_m = temen_text::parse_module(
            r#"
memory 16
func () -> (i64) {
block 0 () {
  z = i64.const 0
  return z
}
}
"#,
        )
        .expect("parse base");
        let unit_m = temen_text::parse_module(
            r#"
memory 16
func (i64) -> (i64) {
block 0 (x: i64) {
  s = ref.func 0
  _s = i64.extend_i32_u s
  return x
}
}
"#,
        )
        .expect("parse unit");
        let unit_ir = temen_encode::encode_module(&unit_m);
        let eng = crate::compile_bytecode(&base_m).expect("compile base");

        let mut st = DomainJitState::empty();
        st.table_log2 = 4;
        st.ensure_fn_table(&eng);
        let tbl_idx = 0usize;
        st.tables.push(RuntimeJitTable {
            mem_log2: Some(16),
            units_left: 8,
            bytes_left: 1 << 20,
            max_units: 8,
            max_blob_bytes: 1 << 20,
            durable_mode: JitDurableMode::AssumeConfined,
            hosts_threads: true,
            units: Vec::new(),
            installed: BTreeMap::new(),
            ref_slots: BTreeMap::new(),
        });

        // Commit unit 0 (will be compacted away) and unit 1 (will survive).
        let rs0 = st.reserve_ref_slots(1).expect("rs0");
        let u0_id = st.next_unit_id();
        let u0_code = compile_unit_for_engine(&eng, &unit_m, u0_id, Some(&rs0)).expect("u0");
        let u0_idx = st.commit_unit(
            tbl_idx,
            Arc::new(RuntimeJitUnit::new(
                u0_id,
                unit_ir.clone(),
                Some(rs0.clone()),
                &unit_m,
                u0_code,
                None,
                crate::JitEmitGeometry::default(),
            )),
        );
        assert_eq!(u0_idx, 0);

        let rs1 = st.reserve_ref_slots(1).expect("rs1");
        let u1_id = st.next_unit_id();
        let u1_code = compile_unit_for_engine(&eng, &unit_m, u1_id, Some(&rs1)).expect("u1");
        let u1_idx = st.commit_unit(
            tbl_idx,
            Arc::new(RuntimeJitUnit::new(
                u1_id,
                unit_ir,
                Some(rs1.clone()),
                &unit_m,
                u1_code,
                None,
                crate::JitEmitGeometry::default(),
            )),
        );
        assert_eq!(u1_idx, 1);
        let inst1 = st.install_unit(tbl_idx, u1_idx).expect("install u1");

        // Uninstall unit 0's ref_slot and compact with only `(tbl_idx, 1)` live -> creates None hole at 0!
        assert!(st.uninstall_slot(tbl_idx, rs0[0]));
        let mut live = std::collections::BTreeSet::new();
        live.insert((tbl_idx, u1_idx));
        assert_eq!(st.compact(&live), 1);
        assert!(st.tables[tbl_idx].units[0].is_none());
        assert!(st.tables[tbl_idx].units[1].is_some());

        // 1. `capture_snapshot_with_remap()` collapses the hole and remaps unit 1 -> 0 everywhere!
        let (log2, snaps, remap) = st.capture_snapshot_with_remap();
        assert_eq!(snaps[0].units.len(), 1);
        assert_eq!(remap.get(&(tbl_idx as u32, 1)), Some(&0));
        assert_eq!(snaps[0].installed, vec![(inst1, 0)]);
        assert_eq!(snaps[0].live_ref_slots, vec![(rs1[0], 0)]);

        // Round-trip restore must succeed cleanly.
        let restored = DomainJitState::restore_from_snapshot(&eng, log2, &snaps, None)
            .expect("restore compacted snapshot");
        assert_eq!(restored.tables[0].units.len(), 1);
        assert_eq!(restored.tables[0].installed.get(&inst1), Some(&0));
        assert_eq!(restored.tables[0].ref_slots.get(&rs1[0]), Some(&0));

        // 2. `clone_for_fork()` preserves exact unit_idx (1) across the None hole at 0!
        let forked = st.clone_for_fork(&eng);
        assert!(forked.tables[tbl_idx].units[0].is_none());
        assert!(forked.tables[tbl_idx].units[1].is_some());
        assert_eq!(forked.tables[tbl_idx].installed.get(&inst1), Some(&1));
        assert_eq!(forked.tables[tbl_idx].ref_slots.get(&rs1[0]), Some(&1));
    }
}
