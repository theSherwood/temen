//! Browser wasm-JIT tier-up configuration, leaf/module eligibility analysis, and footprint
//! accounting for [`crate::CoopPump`] (`#926`, `#1896`, `#2248`, `#3191`).
//!
//! Pure, `#![forbid(unsafe_code)]`, wasm32/wasm64-clean.

use std::sync::Arc;

use temen_ir::handles::Named;
use temen_ir::{cap_id, Inst, Module};
use temen_kernel::GuestMem;

pub use temen_bytecode::{Hotness, ProgramEmit};

use crate::mem::BytecodeMem;
use crate::powerbox::{CapKind, Powerbox};
use crate::CapHandler;

/// How a capability op may park during leaf-process tier-up (`#1896`, `#1954`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpParks {
    /// Answers synchronously; never parks.
    Never,
    /// Parks only waiting on children / process pipes (suspendable when host supports JSPI).
    OnChildren,
    /// Parks waiting on an embedder-completed async host cap (`DeclaredCapHub`).
    OnHost,
    /// May park arbitrarily (fork, exec, threads, fibers, live offers, etc.).
    Otherwise,
}

impl OpParks {
    /// Conservative lattice join of two parking classifications.
    #[inline]
    pub fn join(self, other: OpParks) -> OpParks {
        match (self, other) {
            (OpParks::Otherwise, _) | (_, OpParks::Otherwise) => OpParks::Otherwise,
            (OpParks::Never, x) | (x, OpParks::Never) => x,
            (OpParks::OnHost, OpParks::OnHost) => OpParks::OnHost,
            (OpParks::OnChildren, OpParks::OnChildren) => OpParks::OnChildren,
            (OpParks::OnHost, OpParks::OnChildren) | (OpParks::OnChildren, OpParks::OnHost) => {
                OpParks::OnChildren
            }
        }
    }
}

/// Host's emitter for granted child modules (`#2248`).
pub type ModuleEmitter = Arc<dyn Fn(&ModuleOffer<'_>) -> Option<ProgramEmit> + Send + Sync>;

/// A granted module offered to [`ModuleEmitter`] the first time a §14 child runs it.
pub struct ModuleOffer<'a> {
    /// Program index named by child [`crate::PumpStep::TierUp`] events (`>= 1`).
    pub module: u32,
    pub image: &'a Module,
    pub digest: [u8; 32],
}

/// Host's emitter for whole-process leaf images (`#1896`).
pub type LeafEmitter = Arc<dyn Fn(&LeafOffer<'_>) -> bool + Send + Sync>;

/// A leaf image offered to [`LeafEmitter`] to run whole from `entry`.
pub struct LeafOffer<'a> {
    /// Program index named by [`crate::PumpStep::TierUp`] (`0` for root, `>= 1` for exec/child).
    pub module: usize,
    pub image: &'a Module,
    pub digest: [u8; 32],
    pub entry: u32,
    /// True if the image can mutate or start with non-flat page protections (`#750`).
    pub paged: bool,
    /// True if the image can park in a stream/child/host-cap/futex-wait bounce (requires host
    /// frame suspension such as JSPI).
    pub parks: bool,
}

/// Host's emitter for Stage 4 compile-once PIC [`crate::LinkedProgram`] domains (`#3515` Slice 2).
pub type LinkedEmitter = Arc<dyn Fn(&LinkedOffer<'_>) -> Option<ProgramEmit> + Send + Sync>;

/// A Stage 4 PIC linked domain offered to [`LinkedEmitter`] the first time a root or §14 child
/// executes it in [`crate::CoopPump`].
pub struct LinkedOffer<'a> {
    /// Program index named by [`crate::PumpStep::TierUp`] events (`0` for root, `>= 1` for child).
    pub module: u32,
    pub digest: [u8; 32],
    /// Live per-domain [`temen_bytecode::BytecodeFnTable`] carrying `linked_codes()` and
    /// `linked_gots()` for all linked libraries.
    pub fn_table: &'a temen_bytecode::BytecodeFnTable,
    /// Merged powerbox manifest imports retained across all linked libraries.
    pub merged_imports: &'a [temen_ir::Import],
    /// Merged type section across all linked libraries.
    pub merged_types: &'a [temen_ir::TypeEntry],
    /// True if this domain holds a `GrantKind::Jit` capability (dynamic §22 slots may be installed).
    pub holds_jit: bool,
    /// Aligned 1:1 with `merged_imports`: true iff the domain's live powerbox binding for that
    /// import is guaranteed synchronous (`OpParks::Never`, non-rebindable, non-pipe).
    pub import_sync: Vec<bool>,
}

/// Configuration for browser wasm-JIT tier-up on [`crate::CoopPump`] and [`crate::ParallelRun`].
#[derive(Clone, Default)]
pub struct TierUpConfig {
    /// Root program emit (module 0).
    pub root: ProgramEmit,
    /// Optional lazy root-region emitter invoked only if `root` is empty and `leaf` declines
    /// the root (`#2589`).
    pub root_fallback: Option<ModuleEmitter>,
    /// Optional emitter for whole-process leaf images (`#1896`, `#1954`).
    pub leaf: Option<LeafEmitter>,
    /// Optional emitter for granted §14 child modules (`#2248`).
    pub modules: Option<ModuleEmitter>,
    /// Optional emitter for Stage 4 compile-once PIC linked programs (`#3515` Slice 2).
    pub linked: Option<LinkedEmitter>,
}

/// Memory footprint of a cooperative process tree (`CoopPump::footprint`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    /// Live process windows (root + unfinished children/twins).
    pub windows: usize,
    /// Compiled/registered programs in the run.
    pub units: usize,
}

/// Accepted leaf start flags.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LeafStart {
    pub(crate) paged: bool,
    pub(crate) parks: bool,
}

/// Static instruction census over a verified [`Module`] for leaf-tier-up classification.
#[derive(Default)]
struct ImageCensus {
    host_call: bool,
    host_ops: Vec<(u32, u32)>,
    parks: bool,
    import_attach: bool,
    concurrency: bool,
    futex: bool,
    stream_read: bool,
    stream_write: bool,
    inst_join: bool,
    page_op: bool,
    ro_data: bool,
}

impl ImageCensus {
    fn of(m: &Module) -> Self {
        let mut c = Self {
            concurrency: m
                .funcs
                .iter()
                .any(temen_ir::Func::uses_concurrency_besides_wait),
            futex: m.funcs.iter().any(temen_ir::Func::uses_futex),
            ro_data: m.data.iter().any(|d| d.readonly && !d.bytes.is_empty()),
            ..Self::default()
        };
        for f in &m.funcs {
            for b in &f.blocks {
                for i in f.insts_of(b) {
                    c.parks |= Self::may_park(f, i);
                    if matches!(i, Inst::ImportAttach { .. }) {
                        c.import_attach = true;
                    }
                    if let Inst::CapCall { idx, .. } = i {
                        let call = f.cap_call(*idx);
                        let (type_id, op) = (call.type_id, call.op);
                        if temen_ir::is_non_builtin_iface(type_id) {
                            c.host_call = true;
                            if !c.host_ops.contains(&(type_id, op)) {
                                c.host_ops.push((type_id, op));
                            }
                        }
                        c.stream_read |= type_id == cap_id::STREAM && op == 0;
                        c.stream_write |= type_id == cap_id::STREAM && op == 1;
                        c.inst_join |= type_id == cap_id::INSTANTIATOR && op == 1;
                        c.page_op |= type_id == cap_id::ADDRESS_SPACE && (op <= 2 || op == 5);
                    }
                }
            }
        }
        c
    }

    fn may_park(f: &temen_ir::Func, i: &Inst) -> bool {
        match i {
            Inst::CapCall { idx, .. } => {
                let c = f.cap_call(*idx);
                match c.type_id {
                    cap_id::STREAM => c.op > 2,
                    cap_id::SHARED_REGION => c.op == 8 || c.op > 9,
                    cap_id::INSTANTIATOR => c.op > 6,
                    cap_id::BUDGET => c.op > 3,
                    cap_id::ADDRESS_SPACE
                    | cap_id::EXIT
                    | cap_id::CLOCK
                    | cap_id::POST
                    | cap_id::CODE
                    | cap_id::ATTESTER
                    | temen_ir::CAP_ATTEST_TYPE_ID => false,
                    t if temen_ir::is_non_builtin_iface(t) => false,
                    temen_ir::CAP_SELF_TYPE_ID => matches!(
                        c.op & 0xFF,
                        temen_ir::self_op::SVC_WAIT
                            | temen_ir::self_op::CLONE_CALLER
                            | temen_ir::self_op::EXEC_MODULE
                            | temen_ir::self_op::REAP
                    ),
                    _ => true,
                }
            }
            Inst::CallImportDyn { .. } => true,
            _ => false,
        }
    }
}

enum Parks {
    Never,
    Suspendably,
    Otherwise,
}

fn holds_pipe(pb: &Powerbox) -> bool {
    pb.caps
        .live()
        .any(|(_, e)| matches!(e.kind, CapKind::PipeEnd(_)))
}

fn stream_op_parks(pb: &Powerbox, caps: &dyn CapHandler, op: u32) -> bool {
    let pipe = holds_pipe(pb);
    (op == 0 && (caps.stdin_blocking() || pipe)) || (op == 1 && pipe)
}

fn resolve_cap(pb: &Powerbox, handle: i32) -> Option<&crate::powerbox::CapEntry> {
    match pb.caps.name(handle) {
        Named::Live(slot) => pb.caps.get(slot),
        _ => None,
    }
}

fn image_parks(pb: &Powerbox, caps: &dyn CapHandler, m: &Module, census: &ImageCensus) -> Parks {
    let mut has_suspendable = false;
    let mut import_streams = false;

    if m.imports.len() != pb.import_bindings.len() {
        return Parks::Otherwise;
    }
    for (imp, slot) in m.imports.iter().zip(pb.import_bindings.iter()) {
        if imp.mode == temen_ir::ImportMode::Rebindable && census.import_attach {
            return Parks::Otherwise;
        }
        let Some((handle, ops)) = slot.as_ref() else {
            continue;
        };
        let Some(entry) = resolve_cap(pb, *handle) else {
            continue;
        };
        let op_parks = match &entry.kind {
            CapKind::AddressSpace { .. }
            | CapKind::PureOffer(_)
            | CapKind::Code(_)
            | CapKind::Attester(_) => OpParks::Never,
            CapKind::Budget(_) => {
                if ops.iter().all(|&op| op <= 3) {
                    OpParks::Never
                } else {
                    OpParks::Otherwise
                }
            }
            CapKind::PipeEnd(_) => {
                if ops.iter().any(|&op| op > 2) {
                    OpParks::Otherwise
                } else {
                    if ops.iter().any(|&op| op == 0 || op == 1) {
                        import_streams = true;
                    }
                    OpParks::Never
                }
            }
            CapKind::Host {
                type_id,
                inner_handle,
                msg,
                ..
            } => match *type_id {
                cap_id::ADDRESS_SPACE
                | cap_id::EXIT
                | cap_id::CLOCK
                | cap_id::POST
                | cap_id::CODE
                | cap_id::ATTESTER
                | temen_ir::CAP_ATTEST_TYPE_ID => OpParks::Never,
                cap_id::BUDGET => {
                    if ops.iter().all(|&op| op <= 3) {
                        OpParks::Never
                    } else {
                        OpParks::Otherwise
                    }
                }
                cap_id::STREAM => {
                    if ops.iter().any(|&op| op > 2) {
                        OpParks::Otherwise
                    } else {
                        if ops.iter().any(|&op| stream_op_parks(pb, caps, op)) {
                            import_streams = true;
                        }
                        OpParks::Never
                    }
                }
                _ => {
                    let h: &dyn CapHandler = match msg {
                        Some(b) => b.handler.as_ref(),
                        None => caps,
                    };
                    h.import_parks(*inner_handle, *type_id, &imp.name)
                        .unwrap_or_else(|| h.handler_parks(*inner_handle, *type_id))
                }
            },
            _ => OpParks::Otherwise,
        };
        match op_parks {
            OpParks::Never => {}
            OpParks::OnChildren | OpParks::OnHost => has_suspendable = true,
            OpParks::Otherwise => return Parks::Otherwise,
        }
    }

    if census.host_call {
        if pb
            .caps
            .live()
            .any(|(_, e)| matches!(e.kind, CapKind::LiveOffer(_)))
        {
            return Parks::Otherwise;
        }
        for &(type_id, op) in &census.host_ops {
            let p = caps
                .cap_op_parks(type_id, op)
                .unwrap_or_else(|| caps.host_procs_park());
            match p {
                OpParks::Never => {}
                OpParks::OnChildren | OpParks::OnHost => has_suspendable = true,
                OpParks::Otherwise => return Parks::Otherwise,
            }
        }
    }

    if census.concurrency || census.parks {
        return Parks::Otherwise;
    }

    let inline_streams = (census.stream_read && stream_op_parks(pb, caps, 0))
        || (census.stream_write && stream_op_parks(pb, caps, 1));
    if has_suspendable || census.futex || census.inst_join || import_streams || inline_streams {
        Parks::Suspendably
    } else {
        Parks::Never
    }
}

/// Classify each retained domain import as strictly synchronous (`true`) or potentially parking /
/// rebindable / unserviceable inside a non-JSPI `call_interp` bounce (`false`).
pub(crate) fn import_sync_flags(
    pb: &Powerbox,
    caps: &dyn CapHandler,
    imports: &[temen_ir::Import],
) -> Vec<bool> {
    if imports.len() != pb.import_bindings.len() {
        return vec![false; imports.len()];
    }
    imports
        .iter()
        .zip(pb.import_bindings.iter())
        .map(|(imp, slot)| {
            if imp.mode == temen_ir::ImportMode::Rebindable {
                return false;
            }
            let Some((handle, ops)) = slot.as_ref() else {
                return false;
            };
            let Some(entry) = resolve_cap(pb, *handle) else {
                return false;
            };
            match &entry.kind {
                CapKind::AddressSpace { .. }
                | CapKind::PureOffer(_)
                | CapKind::Code(_)
                | CapKind::Attester(_) => true,
                CapKind::Budget(_) => ops.iter().all(|&op| op <= 3),
                CapKind::Host {
                    type_id,
                    inner_handle,
                    msg,
                    ..
                } => match *type_id {
                    cap_id::ADDRESS_SPACE
                    | cap_id::EXIT
                    | cap_id::CLOCK
                    | cap_id::POST
                    | cap_id::CODE
                    | cap_id::ATTESTER
                    | temen_ir::CAP_ATTEST_TYPE_ID => true,
                    cap_id::BUDGET => ops.iter().all(|&op| op <= 3),
                    cap_id::STREAM => ops
                        .iter()
                        .all(|&op| op <= 2 && !stream_op_parks(pb, caps, op)),
                    _ => {
                        let h: &dyn CapHandler = match msg {
                            Some(b) => b.handler.as_ref(),
                            None => caps,
                        };
                        let p = h
                            .import_parks(*inner_handle, *type_id, &imp.name)
                            .unwrap_or_else(|| h.handler_parks(*inner_handle, *type_id));
                        p == OpParks::Never
                    }
                },
                _ => false,
            }
        })
        .collect()
}

fn image_pages(pb: &Powerbox, census: &ImageCensus) -> bool {
    census.ro_data
        || census.page_op
        || pb.import_bindings.iter().flatten().any(|(h, ops)| {
            resolve_cap(pb, *h).is_some_and(|e| {
                (matches!(e.kind, CapKind::AddressSpace { .. })
                    || matches!(
                        e.kind,
                        CapKind::Host {
                            type_id: cap_id::ADDRESS_SPACE,
                            ..
                        }
                    ))
                    && ops.iter().any(|&op| op <= 2)
            })
        })
}

/// Page-map descriptor `(page_size, initial_mapped, reserved, entries)` where each entry is
/// `(byte_offset, kind)` with `0 = Ro, 1 = Rw, 2 = Unmapped, 3 = Backed`.
pub type PageMapInfo = (u64, u64, u64, Vec<(u64, u8)>);

/// Entry signature `(params, results)` for a compiled §22 guest-JIT unit.
pub type UnitSig = (Box<[temen_ir::ValType]>, Box<[temen_ir::ValType]>);

/// True if `mem` is backed by a separate `Region::Foreign` `WebAssembly.Memory` AND `m` maps or
/// already aliases a `SharedRegion` (`cap_id::SHARED_REGION` op `0`/`1`/`9` or `vm_region_map*`
/// import). Because a `SharedRegion` lives in the engine's `SharedArrayBuffer`, its frames cannot
/// be addressed from inside a separate foreign `WebAssembly.Memory`'s SoftMMU PTE table — an
/// emitted frame that bounces to `SharedRegion.map` and then accesses the mapped VA would fault.
/// In-process `Region::Sparse` (`FramePool`) domains share the engine's linear memory and translate
/// `SharedRegion` pages directly in SoftMMU PTEs (`false`).
pub(crate) fn foreign_blocks_shared_region_emit(mem: Option<&BytecodeMem>, m: &Module) -> bool {
    let Some(mem) = mem else {
        return false;
    };
    if !mem.region().is_foreign() {
        return false;
    }
    if mem.has_untranslatable_alias() {
        return true;
    }
    m.imports.iter().any(|im| {
        matches!(
            im.name.as_str(),
            "vm_region_map" | "vm_region_unmap" | "vm_region_map_any"
        )
    }) || m.funcs.iter().any(|f| {
        f.blocks.iter().any(|b| {
            f.insts_of(b).iter().any(|i| {
                matches!(
                    i,
                    Inst::CapCall { idx, .. }
                        if {
                            let c = f.cap_call(*idx);
                            c.type_id == cap_id::SHARED_REGION && matches!(c.op, 0 | 1 | 9)
                        }
                )
            })
        })
    })
}

/// Offer `m` (program index `module`) to `emit` for whole-process leaf execution from `entry`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn offer_leaf(
    emit: &LeafEmitter,
    pb: &Powerbox,
    caps: &dyn CapHandler,
    mem: Option<&BytecodeMem>,
    durable: bool,
    m: &Module,
    module: usize,
    digest: [u8; 32],
    entry: u32,
) -> Option<LeafStart> {
    if durable || mem.is_some_and(|w| !w.one_span()) || foreign_blocks_shared_region_emit(mem, m) {
        return None;
    }
    let census = ImageCensus::of(m);
    let parks = match image_parks(pb, caps, m, &census) {
        Parks::Never => false,
        Parks::Suspendably => true,
        Parks::Otherwise => return None,
    };
    let paged = image_pages(pb, &census);
    let offer = LeafOffer {
        module,
        image: m,
        digest,
        entry,
        paged,
        parks,
    };
    // #3446: every emitted wasm module uses the unified SoftMMU PTE table, so accepted leaves
    // always expose live SoftMMU PTEs (`paged: true`) while `offer.paged` preserves the census.
    emit(&offer).then_some(LeafStart { paged: true, parks })
}

/// Compute the `"mapped"` global value for an emitted tier-up call over `mem` (`None` declines).
pub(crate) fn tierup_extent(mem: Option<&BytecodeMem>, page_checked: bool) -> Option<u64> {
    match mem {
        None => Some(0),
        Some(m) if !m.one_span() => None,
        Some(m) if page_checked => (!m.has_untranslatable_alias()).then(|| m.reserved_size()),
        Some(m) => m.scalar_extent(),
    }
}

/// Build the legacy compact per-page state byte table (`0 = unmapped/backed, 1 = Rw, 2 = Ro`) and
/// its covered byte span. Kept for existing unit tests; SoftMMU callers use
/// [`BytecodeMem::build_pte_table`] or [`build_pte_table_from_info`].
pub fn build_pagestate_table(info: &PageMapInfo, backed: u64) -> (Vec<u8>, u64) {
    let (page, mapped, _reserved, entries) = info;
    if *page == 0 {
        return (Vec::new(), 0);
    }
    let top = entries
        .iter()
        .map(|(off, _)| off / page + 1)
        .max()
        .unwrap_or(0)
        .max(mapped / page)
        .min(backed / page);
    let mut t = vec![0u8; top as usize];
    for (i, b) in t.iter_mut().enumerate() {
        if (i as u64) * page < *mapped {
            *b = 1; // Rw default inside the mapped prefix
        }
    }
    for (off, kind) in entries {
        let Some(state) = t.get_mut((off / page) as usize) else {
            continue;
        };
        // `map_info` kinds: 0 = Ro, 1 = Rw, 2 = Unmapped, 3 = Backed (§13 alias).
        *state = match kind {
            0 => 2,
            1 => 1,
            _ => 0,
        };
    }
    let coverage = t.len() as u64 * page;
    (t, coverage)
}

/// Build a little-endian `u32` SoftMMU PTE table (`0 = PROT_NONE`, `phys_base | 1 = PROT_RO`,
/// `phys_base | 3 = PROT_RW`) over an identity-mapped flat backing starting at linear address
/// `win_base` (`#3446`). Returns `(pte_bytes, va_limit_bytes)`.
pub fn build_pte_table_from_info(info: &PageMapInfo, backed: u64, win_base: u32) -> (Vec<u8>, u64) {
    let (page, mapped, _reserved, entries) = info;
    if *page == 0 {
        return (Vec::new(), 0);
    }
    let top = entries
        .iter()
        .map(|(off, _)| off / page + 1)
        .max()
        .unwrap_or(0)
        .max(mapped / page)
        .min(backed / page);
    let page_u32 = *page as u32;
    let mask = page_u32.saturating_sub(1);
    let mut ptes = vec![0u32; top as usize];
    for (i, slot) in ptes.iter_mut().enumerate() {
        if (i as u64) * page < *mapped {
            if let Some(phys) = win_base.checked_add((i as u32).saturating_mul(page_u32)) {
                if (phys & mask) == 0 {
                    *slot = phys | crate::mem::SOFTMMU_PTE_RW;
                }
            }
        }
    }
    for (off, kind) in entries {
        let idx = (off / page) as usize;
        let Some(slot) = ptes.get_mut(idx) else {
            continue;
        };
        let flags = match kind {
            0 => crate::mem::SOFTMMU_PTE_READ,
            1 => crate::mem::SOFTMMU_PTE_RW,
            _ => 0,
        };
        if flags == 0 {
            *slot = 0;
        } else if let Some(phys) = win_base.checked_add(*off as u32) {
            if (phys & mask) == 0 {
                *slot = phys | flags;
            } else {
                *slot = 0;
            }
        } else {
            *slot = 0;
        }
    }
    let mut bytes = Vec::with_capacity(ptes.len() * 4);
    for pte in &ptes {
        bytes.extend_from_slice(&pte.to_le_bytes());
    }
    let coverage = ptes.len() as u64 * page;
    (bytes, coverage)
}
